/* A plain C11 program against libresiduum.so: every function once with a NULL handle
 * and once for real. */
#include <cuda_runtime_api.h>
#include <residuum/blas.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(c)                                                               \
  do {                                                                         \
    if (!(c)) {                                                                \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define OK(x) CHECK((x) == RESIDUUM_STATUS_SUCCESS)
#define NOINIT(x) CHECK((x) == RESIDUUM_STATUS_NOT_INITIALIZED)
enum { N = 96 };
int residuum_layout_checked(void);

static void null_handles(void) {
  residuum_contract c = RESIDUUM_CONTRACT_INIT;
  residuum_plan_info info;
  residuum_diagnostics d;
  residuum_plan plan;
  residuum_prepared p;
  cudaStream_t s;
  residuum_pointer_mode mode;
  const double one = 1;
  double x = 0;
  int i;
  const char *msg;
  NOINIT(residuum_destroy(NULL));
  NOINIT(residuum_set_stream(NULL, NULL));
  NOINIT(residuum_get_stream(NULL, &s));
  NOINIT(residuum_set_contract(NULL, &c));
  NOINIT(residuum_get_contract(NULL, &c));
  NOINIT(residuum_set_pointer_mode(NULL, RESIDUUM_POINTER_MODE_HOST));
  NOINIT(residuum_get_pointer_mode(NULL, &mode));
  NOINIT(residuum_get_last_error(NULL, &i, &msg));
  NOINIT(residuum_get_plan_info(NULL, &info));
  NOINIT(residuum_get_diagnostics(NULL, &d));
  NOINIT(residuum_get_plan(NULL, &plan));
  NOINIT(residuum_set_plan(NULL, NULL));
  NOINIT(residuum_reserve(NULL));
  NOINIT(residuum_prepare(NULL, RESIDUUM_ROLE_A, RESIDUUM_OP_N, 1, 1, &x, 1, &p));
  NOINIT(residuum_prepared_validate(NULL, NULL, &i));
  NOINIT(residuum_release(NULL, NULL));
  NOINIT(residuum_dgemm(NULL, RESIDUUM_OP_N, RESIDUUM_OP_N, 1, 1, 1, &one, &x, 1, &x, 1, &one,
                        &x, 1));
  NOINIT(residuum_dgemm_prepared(NULL, RESIDUUM_OP_N, RESIDUUM_OP_N, 1, 1, 1, &one, NULL, &x,
                                 1, NULL, &x, 1, &one, &x, 1));
  NOINIT(residuum_dgemm_strided_batched(NULL, RESIDUUM_OP_N, RESIDUUM_OP_N, 1, 1, 1, &one, &x,
                                        1, 1, &x, 1, 1, &one, &x, 1, 1, 1));
  NOINIT(residuum_dgemm_batched(NULL, RESIDUUM_OP_N, RESIDUUM_OP_N, 1, 1, 1, &one, NULL, 1,
                                NULL, 1, &one, NULL, 1, 1));
  CHECK(residuum_create(NULL, 0) == RESIDUUM_STATUS_INVALID_VALUE);
}

int main(void) {
  static double a[N * N], c[N * N];
  double *A, *B, *C;
  const double one = 1, zero = 0;
  residuum_handle h;
  residuum_contract k = RESIDUUM_CONTRACT_INIT;
  residuum_plan_info info;
  residuum_diagnostics d;
  residuum_plan plan;
  residuum_prepared p;
  residuum_pointer_mode mode;
  cudaStream_t s, t;
  int i, j, v[3], same = 0;
  const char *msg;
  CHECK(residuum_layout_checked());
  residuum_get_version(&v[0], &v[1], &v[2]);
  CHECK(v[0] == RESIDUUM_VERSION_MAJOR && v[1] == RESIDUUM_VERSION_MINOR &&
        v[2] == RESIDUUM_VERSION_PATCH);
  CHECK(!strcmp(residuum_status_string(RESIDUUM_STATUS_SUCCESS), "success"));
  null_handles();
  CHECK(residuum_create(&h, 9999) == RESIDUUM_STATUS_INVALID_VALUE && !h);
  OK(residuum_create(&h, 0));
  CHECK(cudaStreamCreate(&s) == cudaSuccess);
  OK(residuum_set_stream(h, s));
  OK(residuum_get_stream(h, &t));
  CHECK(s == t);
  k.accuracy = RESIDUUM_ACCURACY_FAST_FP64;
  OK(residuum_set_contract(h, &k));
  memset(&k, 0, sizeof k);
  k.struct_size = sizeof k;
  OK(residuum_get_contract(h, &k));
  CHECK(k.accuracy == RESIDUUM_ACCURACY_FAST_FP64 && k.allow_native_fallback == 1);
  OK(residuum_set_pointer_mode(h, RESIDUUM_POINTER_MODE_HOST));
  OK(residuum_get_pointer_mode(h, &mode));
  CHECK(mode == RESIDUUM_POINTER_MODE_HOST);
  for (i = 0; i < N * N; ++i)
    a[i] = (i * 7919 % 2003 - 1001) / 1024.0;
  CHECK(cudaMalloc((void **)&A, sizeof a) == cudaSuccess);
  CHECK(cudaMalloc((void **)&B, sizeof a) == cudaSuccess);
  CHECK(cudaMalloc((void **)&C, sizeof a) == cudaSuccess);
  CHECK(cudaMemcpy(A, a, sizeof a, cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(B, a, sizeof a, cudaMemcpyHostToDevice) == cudaSuccess);
  OK(residuum_dgemm(h, RESIDUUM_OP_N, RESIDUUM_OP_T, N, N, N, &one, A, N, B, N, &zero, C, N));
  info.struct_size = sizeof info;
  OK(residuum_get_plan_info(h, &info));
  CHECK(info.path == RESIDUUM_PATH_EMULATED && info.moduli >= 2 && info.block_m == N);
  d.struct_size = sizeof d;
  OK(residuum_get_diagnostics(h, &d));
  CHECK(d.contract_proved == 1 && d.total_ms > 0);
  CHECK(cudaMemcpy(c, C, sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess);
  /* These products are sums of N multiples of 2^-20 below 2: exact in binary64. */
  for (i = 0; i < N; ++i)
    for (j = 0; j < N; ++j) {
      double sum = 0;
      int l;
      for (l = 0; l < N; ++l)
        sum += a[i + l * N] * a[j + l * N];
      CHECK(sum == c[i + j * N]);
    }
  OK(residuum_get_plan(h, &plan));
  OK(residuum_set_plan(h, plan));
  OK(residuum_reserve(h));
  OK(residuum_set_plan(h, NULL));
  OK(residuum_plan_destroy(plan));
  OK(residuum_prepare(h, RESIDUUM_ROLE_A, RESIDUUM_OP_N, N, N, A, N, &p));
  OK(residuum_prepared_validate(h, p, &same));
  CHECK(same == 1);
  OK(residuum_dgemm_prepared(h, RESIDUUM_OP_N, RESIDUUM_OP_T, N, N, N, &one, p, NULL, 0, NULL,
                             B, N, &zero, C, N));
  OK(residuum_release(h, p));
  /* Two members of half the columns, then the same through pointer arrays. */
  OK(residuum_dgemm_strided_batched(h, RESIDUUM_OP_N, RESIDUUM_OP_T, N, N, N / 2, &one, A, N,
                                    N * N / 2, B, N, N * N / 2, &zero, C, N, N * N, 1));
  {
    double *host[3], **device;
    host[0] = A, host[1] = B, host[2] = C;
    CHECK(cudaMalloc((void **)&device, sizeof host) == cudaSuccess);
    CHECK(cudaMemcpy(device, host, sizeof host, cudaMemcpyHostToDevice) == cudaSuccess);
    OK(residuum_dgemm_batched(h, RESIDUUM_OP_N, RESIDUUM_OP_T, N, N, N, &one,
                              (const double *const *)device, N,
                              (const double *const *)(device + 1), N, &zero, device + 2, N, 1));
    CHECK(cudaStreamSynchronize(s) == cudaSuccess);
    cudaFree(device);
  }
  CHECK(residuum_dgemm(h, RESIDUUM_OP_N, RESIDUUM_OP_T, N, N, N, &one, A, N - 1, B, N, &zero, C,
                       N) == RESIDUUM_STATUS_INVALID_VALUE);
  OK(residuum_get_last_error(h, &i, &msg));
  CHECK(i == 8 && strlen(msg) > 0);
  OK(residuum_destroy(h));
  cudaFree(A), cudaFree(B), cudaFree(C);
  cudaStreamDestroy(s);
  printf("C11 CLIENT PASSED\n");
  return 0;
}
