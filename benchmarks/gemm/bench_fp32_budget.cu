// D2 cost budget benchmark for FP32 GEMM via 6x INT8 slices (b = 8).
// Row-major continuous matrices, alpha = 1, beta = 0, NN and NT.
// Measures per shape:
//   - Native FP32 SGEMM (CUBLAS_DEFAULT_MATH, TF32/emulation disabled)
//   - Single-pass TF32 SGEMM (CUBLAS_TF32_TENSOR_OP_MATH, diagnostic reference)
//   - Row-wise scan + 3-slice INT8 pack for A (and B in NT)
//   - Col-wise scan + transpose 3-slice INT8 pack for B in NN
//   - Single pre-packed INT8 GEMM (CUDA_R_8I -> CUDA_R_32I, CUBLAS_COMPUTE_32I)
//   - 6x INT8 GEMMs accumulating into 3 level buffers P0, P1, P2 (beta=0/1)
//   - Exact int64 merge + ldexpf to FP32 output C
//
// Usage:
//   bench_fp32_budget --check
//   bench_fp32_budget [--quick] [--shapes path.csv]
//
// Custom CSV format (header skipped): name,op,M,N,K,source
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(call)                                                            \
  do {                                                                         \
    int err_ = int(call);                                                      \
    if (err_) {                                                                \
      fprintf(stderr, "%s:%d %s failed: %d\n", __FILE__, __LINE__, #call,      \
              err_);                                                           \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

namespace {

constexpr double kMost = 127.0 * 65536.0 + 127.0 * 256.0 + 127.0; // 8355711

__device__ __forceinline__ int compute_scale_from_max(float big) {
  if (big <= 0.0f)
    return 0;
  int exp = 0;
  // Scalar once per row/col; frexpf matches double frexp for normal floats.
  frexpf(big / float(kMost), &exp);
  return exp;
}

__device__ __forceinline__ void split_3x8(float v, int neg_scale, int8_t &d0,
                                          int8_t &d1, int8_t &d2) {
  int32_t n = __float2int_rn(ldexpf(v, neg_scale));
  int32_t r2 = ((n + 128) & 255) - 128;
  n = (n - r2) >> 8;
  int32_t r1 = ((n + 128) & 255) - 128;
  int32_t r0 = (n - r1) >> 8;
  d0 = int8_t(r0);
  d1 = int8_t(r1);
  d2 = int8_t(r2);
}

// Fast single-pass row pack for K <= 256: 1 warp per row, 8 warps per block.
__global__ void pack_rows_small_k(const float *__restrict__ src, int8_t *__restrict__ s0,
                                  int8_t *__restrict__ s1, int8_t *__restrict__ s2,
                                  int32_t *__restrict__ exp_out, int rows, int K) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp_in_block;
  if (row >= rows)
    return;

  const float *rptr = src + size_t(row) * K;
  float vals[8];
  float rmax = 0.0f;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    int idx = lane + c * 32;
    float v = idx < K ? rptr[idx] : 0.0f;
    vals[c] = v;
    rmax = fmaxf(rmax, fabsf(v));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));

  const int scale = compute_scale_from_max(rmax);
  if (lane == 0)
    exp_out[row] = scale + 16;

  const int neg_scale = -scale;
  const size_t base = size_t(row) * K;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    int idx = lane + c * 32;
    if (idx < K) {
      int8_t d0, d1, d2;
      split_3x8(vals[c], neg_scale, d0, d1, d2);
      s0[base + idx] = d0;
      s1[base + idx] = d1;
      s2[base + idx] = d2;
    }
  }
}

// General row pack for K > 256: 1 block of 256 threads per row (two passes over row).
__global__ void pack_rows_large_k(const float *__restrict__ src, int8_t *__restrict__ s0,
                                  int8_t *__restrict__ s1, int8_t *__restrict__ s2,
                                  int32_t *__restrict__ exp_out, int rows, int K) {
  const int row = blockIdx.x;
  if (row >= rows)
    return;
  const float *rptr = src + size_t(row) * K;

  float rmax = 0.0f;
  for (int idx = threadIdx.x; idx < K; idx += blockDim.x)
    rmax = fmaxf(rmax, fabsf(rptr[idx]));

  __shared__ float smax[8];
  for (int off = 16; off > 0; off >>= 1)
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
  if ((threadIdx.x & 31) == 0)
    smax[threadIdx.x >> 5] = rmax;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < 8 ? smax[threadIdx.x] : 0.0f;
    for (int off = 4; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (threadIdx.x == 0)
      smax[0] = v;
  }
  __syncthreads();

  const int scale = compute_scale_from_max(smax[0]);
  if (threadIdx.x == 0)
    exp_out[row] = scale + 16;

  const int neg_scale = -scale;
  const size_t base = size_t(row) * K;
  for (int idx = threadIdx.x; idx < K; idx += blockDim.x) {
    int8_t d0, d1, d2;
    split_3x8(rptr[idx], neg_scale, d0, d1, d2);
    s0[base + idx] = d0;
    s1[base + idx] = d1;
    s2[base + idx] = d2;
  }
}

// Column max for row-major B(K, N) -> unsigned int max bits per column.
__global__ void col_max_kernel(const float *__restrict__ src,
                               uint32_t *__restrict__ col_max_bits, int K,
                               int N) {
  const int n = blockIdx.x * 32 + threadIdx.x;
  const int k_start = blockIdx.y * 256 + threadIdx.y;
  const int k_end = min(K, (blockIdx.y + 1) * 256);
  float cmax = 0.0f;
  if (n < N) {
    for (int k = k_start; k < k_end; k += blockDim.y)
      cmax = fmaxf(cmax, fabsf(src[size_t(k) * N + n]));
  }

  __shared__ float smem[8][33];
  smem[threadIdx.y][threadIdx.x] = cmax;
  __syncthreads();
  if (threadIdx.y == 0 && n < N) {
    float m = smem[0][threadIdx.x];
#pragma unroll
    for (int i = 1; i < 8; ++i)
      m = fmaxf(m, smem[i][threadIdx.x]);
    atomicMax(&col_max_bits[n], __float_as_uint(m));
  }
}

__global__ void finalize_col_scales(const uint32_t *__restrict__ col_max_bits,
                                    int32_t *__restrict__ exp_out, int N) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N)
    return;
  float big = __uint_as_float(col_max_bits[n]);
  exp_out[n] = compute_scale_from_max(big) + 16;
}

// Transpose + pack row-major B(K, N) into 3 row-major slices (N, K).
__global__ void transpose_pack_kernel(const float *__restrict__ src,
                                      const int32_t *__restrict__ exp_in,
                                      int8_t *__restrict__ s0,
                                      int8_t *__restrict__ s1,
                                      int8_t *__restrict__ s2, int K, int N) {
  __shared__ int8_t t0[32][33];
  __shared__ int8_t t1[32][33];
  __shared__ int8_t t2[32][33];

  const int n_in = blockIdx.x * 32 + threadIdx.x;
  const int k_base = blockIdx.y * 32;
  const int neg_scale = n_in < N ? -(exp_in[n_in] - 16) : 0;

#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    int k = k_base + threadIdx.y + j;
    int8_t d0 = 0, d1 = 0, d2 = 0;
    if (k < K && n_in < N)
      split_3x8(src[size_t(k) * N + n_in], neg_scale, d0, d1, d2);
    t0[threadIdx.y + j][threadIdx.x] = d0;
    t1[threadIdx.y + j][threadIdx.x] = d1;
    t2[threadIdx.y + j][threadIdx.x] = d2;
  }
  __syncthreads();

  const int k_out = blockIdx.y * 32 + threadIdx.x;
  const int n_base = blockIdx.x * 32;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    int n = n_base + threadIdx.y + j;
    if (n < N && k_out < K) {
      size_t dst = size_t(n) * K + k_out;
      s0[dst] = t0[threadIdx.x][threadIdx.y + j];
      s1[dst] = t1[threadIdx.x][threadIdx.y + j];
      s2[dst] = t2[threadIdx.x][threadIdx.y + j];
    }
  }
}

// Merge 3 int32 level buffers P0, P1, P2 (row-major M x N) into FP32 C.
__global__ void merge_3levels_kernel(const int32_t *__restrict__ p0,
                                     const int32_t *__restrict__ p1,
                                     const int32_t *__restrict__ p2,
                                     const int32_t *__restrict__ ea,
                                     const int32_t *__restrict__ eb,
                                     float *__restrict__ out, int M, int N) {
  const size_t total_elems = size_t(M) * N;
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems)
    return;
  const int m = int(idx / N);
  const int n = int(idx - size_t(m) * N);
  int64_t acc = (int64_t(p0[idx]) << 8) + int64_t(p1[idx]);
  acc = (acc << 8) + int64_t(p2[idx]);
  const int shift = ea[m] + eb[n] - 16;
  out[idx] = ldexpf(float(acc), shift);
}

void launch_pack_rows(const float *src, int8_t *s0, int8_t *s1, int8_t *s2,
                      int32_t *exp_out, int rows, int K) {
  if (K <= 256) {
    int blocks = (rows + 7) / 8;
    pack_rows_small_k<<<blocks, 256>>>(src, s0, s1, s2, exp_out, rows, K);
  } else {
    pack_rows_large_k<<<rows, 256>>>(src, s0, s1, s2, exp_out, rows, K);
  }
}

void launch_pack_cols_transpose(const float *src, uint32_t *col_max_bits,
                                int8_t *s0, int8_t *s1, int8_t *s2,
                                int32_t *exp_out, int K, int N) {
  CHECK(cudaMemsetAsync(col_max_bits, 0, size_t(N) * sizeof(uint32_t)));
  dim3 grid_max((N + 31) / 32, (K + 255) / 256);
  dim3 block_max(32, 8);
  col_max_kernel<<<grid_max, block_max>>>(src, col_max_bits, K, N);
  finalize_col_scales<<<(N + 255) / 256, 256>>>(col_max_bits, exp_out, N);
  dim3 grid_tp((N + 31) / 32, (K + 31) / 32);
  dim3 block_tp(32, 8);
  transpose_pack_kernel<<<grid_tp, block_tp>>>(src, exp_out, s0, s1, s2, K, N);
}

struct Shape {
  std::string name;
  std::string op; // "NT" (Y = X W^T) or "NN" (dX = G W)
  int M, N, K;
  std::string source;
};

std::vector<Shape> default_shapes() {
  std::vector<Shape> s;
  for (int n : {2048, 4096, 8192}) {
    s.push_back({"sq" + std::to_string(n) + "_nt", "NT", n, n, n, "synthetic"});
    s.push_back({"sq" + std::to_string(n) + "_nn", "NN", n, n, n, "synthetic"});
  }
  for (int m : {4096, 32768}) {
    for (int n : {128, 256}) {
      for (int k : {128, 256}) {
        std::string base = "m" + std::to_string(m) + "_n" + std::to_string(n) +
                           "_k" + std::to_string(k);
        s.push_back({base + "_nt", "NT", m, n, k, "synthetic"});
        s.push_back({base + "_nn", "NN", m, n, k, "synthetic"});
      }
    }
  }
  return s;
}

std::vector<Shape> load_shapes_csv(const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    fprintf(stderr, "cannot open shapes csv: %s\n", path.c_str());
    exit(2);
  }
  std::vector<Shape> out;
  std::string line;
  std::getline(in, line); // skip header
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::stringstream ss(line);
    Shape sh;
    std::string m_s, n_s, k_s;
    std::getline(ss, sh.name, ',');
    std::getline(ss, sh.op, ',');
    std::getline(ss, m_s, ',');
    std::getline(ss, n_s, ',');
    std::getline(ss, k_s, ',');
    std::getline(ss, sh.source, ',');
    if (sh.source.empty())
      sh.source = "custom";
    sh.M = std::stoi(m_s);
    sh.N = std::stoi(n_s);
    sh.K = std::stoi(k_s);
    out.push_back(sh);
  }
  return out;
}

struct Buffers {
  float *A = nullptr, *B = nullptr, *C = nullptr, *C_ref = nullptr;
  int8_t *As[3] = {}, *Bs[3] = {};
  int32_t *ea = nullptr, *eb = nullptr;
  uint32_t *col_max = nullptr;
  int32_t *P[3] = {};

  void alloc(size_t max_A, size_t max_B, size_t max_C, size_t max_M,
             size_t max_N) {
    CHECK(cudaMalloc(&A, max_A * sizeof(float)));
    CHECK(cudaMalloc(&B, max_B * sizeof(float)));
    CHECK(cudaMalloc(&C, max_C * sizeof(float)));
    CHECK(cudaMalloc(&C_ref, max_C * sizeof(float)));
    for (int i = 0; i < 3; ++i) {
      CHECK(cudaMalloc(&As[i], max_A * sizeof(int8_t)));
      CHECK(cudaMalloc(&Bs[i], max_B * sizeof(int8_t)));
      CHECK(cudaMalloc(&P[i], max_C * sizeof(int32_t)));
    }
    CHECK(cudaMalloc(&ea, max_M * sizeof(int32_t)));
    CHECK(cudaMalloc(&eb, max_N * sizeof(int32_t)));
    CHECK(cudaMalloc(&col_max, max_N * sizeof(uint32_t)));
  }

  void free_all() {
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    cudaFree(C_ref);
    for (int i = 0; i < 3; ++i) {
      cudaFree(As[i]);
      cudaFree(Bs[i]);
      cudaFree(P[i]);
    }
    cudaFree(ea);
    cudaFree(eb);
    cudaFree(col_max);
  }
};

void run_sgemm(cublasHandle_t handle, const Shape &sh, const float *A,
               const float *B, float *C) {
  const float one = 1.0f, zero = 0.0f;
  if (sh.op == "NT") {
    // Row-major Y(M,N) = X(M,K) * W(N,K)^T -> col-major Y^T(N,M) = W_cm^T * X_cm
    CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, sh.N, sh.M, sh.K, &one,
                      B, sh.K, A, sh.K, &zero, C, sh.N));
  } else {
    // Row-major C(M,N) = A(M,K) * B(K,N) -> col-major C^T(N,M) = B_cm * A_cm
    CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, sh.N, sh.M, sh.K, &one,
                      B, sh.N, A, sh.K, &zero, C, sh.N));
  }
}

void run_int8_gemm(cublasHandle_t handle, const Shape &sh, const int8_t *As,
                   const int8_t *Bs, int32_t *P, int32_t beta) {
  const int32_t alpha = 1;
  // Both As(M,K) and Bs(N,K) are packed K-contiguous (row-major).
  // Col-major P^T(N,M) = Bs_cm(K,N)^T * As_cm(K,M).
  CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, sh.N, sh.M, sh.K, &alpha,
                     Bs, CUDA_R_8I, sh.K, As, CUDA_R_8I, sh.K, &beta, P,
                     CUDA_R_32I, sh.N, CUBLAS_COMPUTE_32I,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void run_6x_int8(cublasHandle_t handle, const Shape &sh, const Buffers &buf) {
  // Level 0: A0 B0
  run_int8_gemm(handle, sh, buf.As[0], buf.Bs[0], buf.P[0], 0);
  // Level 1: A0 B1 + A1 B0
  run_int8_gemm(handle, sh, buf.As[0], buf.Bs[1], buf.P[1], 0);
  run_int8_gemm(handle, sh, buf.As[1], buf.Bs[0], buf.P[1], 1);
  // Level 2: A0 B2 + A1 B1 + A2 B0
  run_int8_gemm(handle, sh, buf.As[0], buf.Bs[2], buf.P[2], 0);
  run_int8_gemm(handle, sh, buf.As[1], buf.Bs[1], buf.P[2], 1);
  run_int8_gemm(handle, sh, buf.As[2], buf.Bs[0], buf.P[2], 1);
}

void run_pack_B(const Shape &sh, const Buffers &buf) {
  if (sh.op == "NT") {
    launch_pack_rows(buf.B, buf.Bs[0], buf.Bs[1], buf.Bs[2], buf.eb, sh.N, sh.K);
  } else {
    launch_pack_cols_transpose(buf.B, buf.col_max, buf.Bs[0], buf.Bs[1],
                               buf.Bs[2], buf.eb, sh.K, sh.N);
  }
}

void run_merge(const Shape &sh, const Buffers &buf) {
  size_t elems = size_t(sh.M) * sh.N;
  int blocks = int((elems + 255) / 256);
  merge_3levels_kernel<<<blocks, 256>>>(buf.P[0], buf.P[1], buf.P[2], buf.ea,
                                        buf.eb, buf.C, sh.M, sh.N);
}

template <typename Fn>
double time_kernel_ms(cudaEvent_t start, cudaEvent_t stop, Fn &&fn, int reps) {
  CHECK(cudaEventRecord(start));
  for (int i = 0; i < reps; ++i)
    fn();
  CHECK(cudaEventRecord(stop));
  CHECK(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CHECK(cudaEventElapsedTime(&ms, start, stop));
  return double(ms) / reps;
}

template <typename Fn>
int calibrate_reps(cudaEvent_t start, cudaEvent_t stop, Fn &&fn,
                   double target_ms = 25.0) {
  // Warmup
  fn();
  CHECK(cudaDeviceSynchronize());
  double ms = time_kernel_ms(start, stop, fn, 1);
  if (ms <= 0.0)
    return 10;
  int reps = std::max(1, int(std::ceil(target_ms / ms)));
  reps = std::min(reps, 500);
  // Second calibration pass at chosen reps
  ms = time_kernel_ms(start, stop, fn, reps);
  if (ms > 0.0)
    reps = std::clamp(int(std::ceil(target_ms / ms)), 1, 500);
  return reps;
}

int run_checks(cublasHandle_t handle) {
  std::vector<Shape> tests = {
      {"chk_nt_small", "NT", 64, 48, 128, "check"},
      {"chk_nn_small", "NN", 64, 48, 128, "check"},
      {"chk_nt_med", "NT", 128, 96, 512, "check"},
      {"chk_nn_med", "NN", 128, 96, 512, "check"},
  };
  std::mt19937 gen(181);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  for (const auto &sh : tests) {
    size_t szA = size_t(sh.M) * sh.K;
    size_t szB = size_t(sh.N) * sh.K;
    size_t szC = size_t(sh.M) * sh.N;
    std::vector<float> hA(szA), hB(szB), hC(szC), hRef(szC);
    for (auto &v : hA)
      v = dist(gen);
    for (auto &v : hB)
      v = dist(gen);

    Buffers buf;
    buf.alloc(szA, szB, szC, sh.M, sh.N);
    CHECK(cudaMemcpy(buf.A, hA.data(), szA * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(buf.B, hB.data(), szB * 4, cudaMemcpyHostToDevice));

    CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
    run_sgemm(handle, sh, buf.A, buf.B, buf.C_ref);
    launch_pack_rows(buf.A, buf.As[0], buf.As[1], buf.As[2], buf.ea, sh.M, sh.K);
    run_pack_B(sh, buf);
    run_6x_int8(handle, sh, buf);
    run_merge(sh, buf);
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(hC.data(), buf.C, szC * 4, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hRef.data(), buf.C_ref, szC * 4, cudaMemcpyDeviceToHost));
    buf.free_all();

    double err2_6x = 0.0, err2_nat = 0.0, ref2 = 0.0;
    for (int m = 0; m < sh.M; ++m) {
      for (int n = 0; n < sh.N; ++n) {
        double exact = 0.0;
        for (int k = 0; k < sh.K; ++k) {
          double a = double(hA[size_t(m) * sh.K + k]);
          double b = (sh.op == "NT") ? double(hB[size_t(n) * sh.K + k])
                                     : double(hB[size_t(k) * sh.N + n]);
          exact += a * b;
        }
        double d6 = double(hC[size_t(m) * sh.N + n]) - exact;
        double dn = double(hRef[size_t(m) * sh.N + n]) - exact;
        err2_6x += d6 * d6;
        err2_nat += dn * dn;
        ref2 += exact * exact;
      }
    }
    double rms_6x = std::sqrt(err2_6x / ref2);
    double rms_nat = std::sqrt(err2_nat / ref2);
    printf("check %s (%s %dx%dx%d): rms_6x=%.3e rms_native=%.3e\n",
           sh.name.c_str(), sh.op.c_str(), sh.M, sh.N, sh.K, rms_6x, rms_nat);
    if (!(rms_6x < 2e-6 && rms_nat < 2e-6)) {
      fprintf(stderr, "FAIL %s\n", sh.name.c_str());
      return 3;
    }
  }
  printf("ALL CHECKS PASS\n");
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  bool check_only = false;
  bool quick = false;
  std::string shapes_csv;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--check"))
      check_only = true;
    else if (!strcmp(argv[i], "--quick"))
      quick = true;
    else if (!strcmp(argv[i], "--shapes") && i + 1 < argc)
      shapes_csv = argv[++i];
  }

  cublasHandle_t handle;
  CHECK(cublasCreate(&handle));
  int cublas_ver = 0;
  CHECK(cublasGetVersion(handle, &cublas_ver));

  if (check_only) {
    int rc = run_checks(handle);
    cublasDestroy(handle);
    return rc;
  }

  std::vector<Shape> shapes =
      shapes_csv.empty() ? default_shapes() : load_shapes_csv(shapes_csv);

  size_t max_A = 0, max_B = 0, max_C = 0, max_M = 0, max_N = 0;
  for (const auto &sh : shapes) {
    max_A = std::max(max_A, size_t(sh.M) * sh.K);
    max_B = std::max(max_B, size_t(sh.N) * sh.K);
    max_C = std::max(max_C, size_t(sh.M) * sh.N);
    max_M = std::max(max_M, size_t(sh.M));
    max_N = std::max(max_N, size_t(sh.N));
  }

  Buffers buf;
  buf.alloc(max_A, max_B, max_C, max_M, max_N);

  // Fill A and B with uniform [-1, 1] floats.
  {
    std::mt19937 gen(181);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    size_t max_in = std::max(max_A, max_B);
    std::vector<float> host(max_in);
    for (auto &v : host)
      v = dist(gen);
    CHECK(cudaMemcpy(buf.A, host.data(), max_A * 4, cudaMemcpyHostToDevice));
    for (auto &v : host)
      v = dist(gen);
    CHECK(cudaMemcpy(buf.B, host.data(), max_B * 4, cudaMemcpyHostToDevice));
  }

  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));

  const int rounds = quick ? 3 : 11;
  puts("cublas,name,source,op,M,N,K,stage,round,reps,ms");

  for (const auto &sh : shapes) {
    // Prepare packed slices once so INT8 GEMM and merge operate on valid data.
    launch_pack_rows(buf.A, buf.As[0], buf.As[1], buf.As[2], buf.ea, sh.M, sh.K);
    run_pack_B(sh, buf);
    run_6x_int8(handle, sh, buf);
    CHECK(cudaDeviceSynchronize());

    auto measure_stage = [&](const char *stage, auto &&fn) {
      int reps = calibrate_reps(start, stop, fn, quick ? 10.0 : 25.0);
      for (int r = 0; r < rounds; ++r) {
        double ms = time_kernel_ms(start, stop, fn, reps);
        printf("%d,%s,%s,%s,%d,%d,%d,%s,%d,%d,%.6f\n", cublas_ver,
               sh.name.c_str(), sh.source.c_str(), sh.op.c_str(), sh.M, sh.N,
               sh.K, stage, r, reps, ms);
      }
      fflush(stdout);
    };

    CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
    measure_stage("fp32_native",
                  [&]() { run_sgemm(handle, sh, buf.A, buf.B, buf.C_ref); });

    CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
    measure_stage("tf32_single",
                  [&]() { run_sgemm(handle, sh, buf.A, buf.B, buf.C_ref); });
    CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    measure_stage("pack_A", [&]() {
      launch_pack_rows(buf.A, buf.As[0], buf.As[1], buf.As[2], buf.ea, sh.M,
                       sh.K);
    });
    measure_stage("pack_B", [&]() { run_pack_B(sh, buf); });
    measure_stage("int8_1x", [&]() {
      run_int8_gemm(handle, sh, buf.As[0], buf.Bs[0], buf.P[0], 0);
    });
    measure_stage("int8_6x", [&]() { run_6x_int8(handle, sh, buf); });
    measure_stage("merge", [&]() { run_merge(sh, buf); });
    measure_stage("e2e_prepared", [&]() {
      launch_pack_rows(buf.A, buf.As[0], buf.As[1], buf.As[2], buf.ea, sh.M,
                       sh.K);
      run_6x_int8(handle, sh, buf);
      run_merge(sh, buf);
    });
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  buf.free_all();
  cublasDestroy(handle);
  return 0;
}
