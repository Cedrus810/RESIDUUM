#pragma once
// Periodic convolution with an even Green function on an N^3 mesh through folded Hartley transforms.
//
// cas(2 pi m j/N) = cos + sin for modes -C..C. Folding the nodes about N/2 and N/4 splits one axis
// into four independent products of about N/4 x C/2: cosine or sine, even or odd m. Each belongs to one
// warp. All coefficients are immediates, so that an FMA reads only two registers. A block handles 32
// lines, one per lane. Needs N % 4 == 0 and C < N/2.
//
// Modes are stored by group, highest first: the low modes dominate and are added last.
// Compiles with nvcc and, without the host functions, with NVRTC (CuPy).
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <vector>
#endif
namespace hartley {
template <int... I> struct Seq {};
template <int N, int... I> struct Make : Make<N - 1, N - 1, I...> {};
template <int... I> struct Make<0, I...> {
  using type = Seq<I...>;
};
template <int N> using Range = typename Make<N>::type; // 0 .. N-1
template <int I> struct Index {
  static constexpr int value = I;
  __host__ __device__ constexpr operator int() const { return I; }
};

constexpr double pi = 3.14159265358979323846;
__host__ __device__ constexpr double taylor(double x, bool sine) { // |x| <= pi/4
  double term = sine ? x : 1, sum = term;
  for (int k = sine ? 2 : 1; k < 24; k += 2) {
    term *= -x * x / (k * (k + 1));
    sum += term;
  }
  return sum;
}
// cos(2 pi i/n), exact at multiples of a quarter turn.
__host__ __device__ constexpr double cosine(int i, int n) {
  i = (i % n + n) % n;
  if (2 * i > n)
    i = n - i;
  const bool minus = 4 * i > n;
  if (minus)
    i = n / 2 - i;
  if (4 * i == n)
    return 0;
  const double v = 8 * i <= n ? taylor(2 * pi * i / n, false)
                              : taylor(2 * pi * (n / 4. - i) / n, true);
  return minus ? -v : v;
}

enum Group { CosEven, CosOdd, SinEven, SinOdd };
template <int N_, int C_> struct Shape {
  static constexpr int N = N_, C = C_, H = N / 2, Q = N / 4, M = 2 * C + 1;
  static_assert(N % 4 == 0 && C > 1 && C < H);
#define FN __host__ __device__ static constexpr int
  FN modes(int g) { return g == CosEven ? C / 2 + 1 : g == SinEven ? C / 2 : (C + 1) / 2; }
  FN row(int g) { // first row of the group
    int r = 0;
    for (int k = 0; k < g; ++k)
      r += modes(k);
    return r;
  }
  FN mode(int g, int i) { return (g & 1 ? C - (C + 1) % 2 : C - C % 2) - 2 * i; }
  FN mode(int r) {
    int g = 0;
    while (g < 3 && r >= row(g + 1))
      ++g;
    return mode(g, r - row(g));
  }
  FN first(int g) { return g >= SinEven; }
  FN nodes(int g) { return g == CosEven ? Q + 1 : g == SinEven ? Q - 1 : Q; }
  // The four folded values of node j sit where the mesh values of j, H-j, H+j and N-j sat.
  FN slot(int g, int j) { return g == CosEven ? j : g == CosOdd ? H - j : g == SinEven ? H + j : N - j; }
#undef FN
  __host__ __device__ static constexpr float value(int g, int i, int k) {
    const int angle = mode(g, i) * (first(g) + k);
    return float(cosine(g < SinEven ? angle : angle - Q, N));
  }
};
template <class S, int G, int I, int K> inline constexpr float coefficient = S::value(G, I, K);

// WIDE results at a time, so that a warp is not held up by the latency of a single chain.
constexpr int WIDE = 4;
template <class S, int G, bool BACK, int R, int K, int... W>
__device__ __forceinline__ void column(float (&a)[WIDE], float v, Seq<W...>) {
  constexpr int rows = BACK ? S::nodes(G) : S::modes(G);
  ((R + W < rows ? void(a[W] = __fmaf_rn(v, coefficient<S, G, BACK ? K : (R + W < rows ? R + W : 0),
                                                       BACK ? (R + W < rows ? R + W : 0) : K>, a[W]))
                 : void()), ...);
}
template <class S, int G, bool BACK, int R, class V, int... K>
__device__ __forceinline__ void rows(float (&a)[WIDE], const V &v, Seq<K...>) {
  (column<S, G, BACK, R, K>(a, v[K], Range<WIDE>()), ...);
}
// out(i, value) receives every result of the group.
template <class S, int G, bool BACK, int R = 0, class V, class F>
__device__ __forceinline__ void product(const V &v, F &&out) {
  constexpr int count = BACK ? S::nodes(G) : S::modes(G), inner = BACK ? S::modes(G) : S::nodes(G);
  if constexpr (R < count) {
    float a[WIDE] = {};
    rows<S, G, BACK, R>(a, v, Range<inner>());
#pragma unroll
    for (int w = 0; w < WIDE; ++w)
      if (R + w < count)
        out(R + w, a[w]);
    product<S, G, BACK, R + WIDE>(v, out);
  }
}
// The same product as a loop over WIDE results with the coefficients in constant memory. The straight
// code above takes 130 to 280 KiB for N = 192, more than the instruction caches hold.
// Coefficients lie in the order of use, WIDE = 4 to an aligned vector: one uniform load serves four FMAs.
template <class S> struct Table {
#define FN __host__ __device__ static constexpr int
  FN count(int g, bool back) { return back ? S::nodes(g) : S::modes(g); }
  FN strips(int g, bool back) { return (count(g, back) + WIDE - 1) / WIDE; }
  FN begin(int g, bool back) {
    int n = 0;
    for (int k = 0; k < 4 * back + g; ++k)
      n += strips(k % 4, k / 4) * count(k % 4, !(k / 4));
    return n;
  }
#undef FN
  static constexpr int size = begin(4, true);
  static_assert(size * sizeof(float4) <= 65536, "constant memory");
};
template <class S> __constant__ float4 table[Table<S>::size];
#ifndef __CUDACC_RTC__
// Fills the table of the current device. Once before the first LOOP kernel.
template <class S> cudaError_t prepare() {
  std::vector<float> v;
  for (int back = 0; back < 2; ++back)
    for (int g = 0; g < 4; ++g)
      for (int r = 0; r < Table<S>::strips(g, back); ++r)
        for (int k = 0; k < Table<S>::count(g, !back); ++k)
          for (int i = r * WIDE; i < (r + 1) * WIDE; ++i)
            v.push_back(i < Table<S>::count(g, back) ? S::value(g, back ? k : i, back ? i : k) : 0.f);
  return cudaMemcpyToSymbol(table<S>, v.data(), v.size() * sizeof(float));
}
#endif
template <class V, int... K>
__device__ __forceinline__ void strip(float (&a)[WIDE], const V &v, const float4 *t,
                                      Seq<K...>) {
  auto one = [&](float x, float4 c) {
    a[0] = __fmaf_rn(x, c.x, a[0]);
    a[1] = __fmaf_rn(x, c.y, a[1]);
    a[2] = __fmaf_rn(x, c.z, a[2]);
    a[3] = __fmaf_rn(x, c.w, a[3]);
  };
  (one(v[K], t[K]), ...);
}
template <class S, int G, bool BACK, class V, class F>
__device__ __forceinline__ void loop(const V &v, F &&out) {
  constexpr int count = Table<S>::count(G, BACK), inner = Table<S>::count(G, !BACK);
  constexpr int begin = Table<S>::begin(G, BACK);
#pragma unroll 1
  for (int r = 0; r < Table<S>::strips(G, BACK); ++r) {
    float a[WIDE] = {};
    strip(a, v, table<S> + begin + r * inner, Range<inner>());
#pragma unroll
    for (int w = 0; w < WIDE; ++w)
      if (r * WIDE + w < count)
        out(r * WIDE + w, a[w]);
  }
}
template <bool LOOP, class S, int G, bool BACK, class V, class F>
__device__ __forceinline__ void apply(const V &v, F &&out) {
  if constexpr (LOOP)
    loop<S, G, BACK>(v, out);
  else
    product<S, G, BACK>(v, out);
}
template <class F> __device__ __forceinline__ void dispatch(int g, F &&f) {
  switch (g) {
  case 0: f(Index<0>()); break;
  case 1: f(Index<1>()); break;
  case 2: f(Index<2>()); break;
  default: f(Index<3>()); break;
  }
}

// Mesh values of the nodes j, H-j, H+j, N-j to the four folded values, and the transpose.
struct Four {
  float a, b, c, d;
};
__device__ __forceinline__ Four fold(Four x) {
  const float e = x.a + x.d, o = x.a - x.d, f = x.b + x.c, p = x.b - x.c;
  return {e + f, e - f, o - p, o + p};
}
__device__ __forceinline__ Four unfold(Four y) {
  const float c = y.a + y.b, k = y.a - y.b, s = y.d + y.c, t = y.d - y.c;
  return {c + s, k + t, k - t, c - s};
}

// One axis with stride Z of an array [lines/Z][N][Z], to [lines/Z][M][Z].
template <class S, bool LOOP = false>
__global__ void forward(const float *in, float *out, int lines, int Z) {
  __shared__ float s[S::N][32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int line = 32 * blockIdx.x + lane;
  const bool live = line < lines;
  const float *x = in + line / Z * (S::N * Z) + line % Z;
  float *y = out + line / Z * (S::M * Z) + line % Z;
  constexpr int STEPS = S::Q / 4 + 1;
  Four v[STEPS];
#pragma unroll
  for (int i = 0; i < STEPS; ++i) {
    const int j = warp + 4 * i;
    const bool in = live && j <= S::Q, low = in && j > 0, high = in && j < S::Q;
    v[i] = {in ? x[j * Z] : 0.f, high ? x[(S::H - j) * Z] : 0.f, low && high ? x[(S::H + j) * Z] : 0.f,
            low ? x[(S::N - j) * Z] : 0.f};
  }
#pragma unroll
  for (int i = 0; i < STEPS; ++i) {
    const int j = warp + 4 * i;
    if (j > S::Q)
      continue;
    const Four f = fold(v[i]);
    s[j][lane] = f.a;
    if (j < S::Q)
      s[S::H - j][lane] = f.b;
    if (j > 0 && j < S::Q)
      s[S::H + j][lane] = f.c;
    if (j > 0)
      s[S::N - j][lane] = f.d;
  }
  __syncthreads();
  if (live)
    dispatch(warp, [&](auto tag) {
      constexpr int G = decltype(tag)::value;
      float v[S::nodes(G)];
#pragma unroll
      for (int k = 0; k < S::nodes(G); ++k)
        v[k] = s[S::slot(G, S::first(G) + k)][lane];
      apply<LOOP, S, G, false>(v, [&](int i, float a) { y[(S::row(G) + i) * Z] = a; });
    });
}

template <class S, bool LOOP = false>
__global__ void backward(const float *in, float *out, int lines, int Z) {
  __shared__ float s[S::N][32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int line = 32 * blockIdx.x + lane;
  const bool live = line < lines;
  const float *y = in + line / Z * (S::M * Z) + line % Z;
  float *x = out + line / Z * (S::N * Z) + line % Z;
  if (live)
    dispatch(warp, [&](auto tag) {
      constexpr int G = decltype(tag)::value;
      float v[S::modes(G)];
#pragma unroll
      for (int i = 0; i < S::modes(G); ++i)
        v[i] = y[(S::row(G) + i) * Z];
      apply<LOOP, S, G, true>(v, [&](int k, float a) { s[S::slot(G, S::first(G) + k)][lane] = a; });
    });
  __syncthreads();
  if (live)
#pragma unroll 4
    for (int j = warp; j <= S::Q; j += 4) {
      const bool low = j > 0, high = j < S::Q;
      const Four v = unfold({s[j][lane], high ? s[S::H - j][lane] : 0.f,
                             low && high ? s[S::H + j][lane] : 0.f,
                             low ? s[S::N - j][lane] : 0.f});
      x[j * Z] = v.a;
      if (high)
        x[(S::H - j) * Z] = v.b;
      if (low && high)
        x[(S::H + j) * Z] = v.c;
      if (low)
        x[(S::N - j) * Z] = v.d;
    }
}

// The contiguous axis of [M][M][N]: forward, Green function, backward. May run in place.
// S is the contiguous axis, X and Y are the other two. green[mx][mz][my] for modes 0..C, each axis weighted by 1 for m = 0 and 2 otherwise.
template <class S, bool LOOP = false, class X = S, class Y = S>
__global__ void middle(const float *in, float *out, const float *green) {
  // The odd pitch keeps both rows and columns free of bank conflicts.
  __shared__ float s[S::N][33];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int start = 32 * blockIdx.x, line = start + lane, lines = X::M * Y::M;
  // All loads go out before the first is needed. Load, store, load, store waits for memory each time.
  constexpr int ROWS = (S::N + 31) / 32;
  float t[8][ROWS];
#pragma unroll
  for (int l = 0; l < 8; ++l)
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const int at = start + warp + 4 * l, row = lane + 32 * r;
      t[l][r] = at < lines && row < S::N ? in[at * S::N + row] : 0.f;
    }
#pragma unroll
  for (int l = 0; l < 8; ++l)
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
      if (lane + 32 * r < S::N)
        s[lane + 32 * r][warp + 4 * l] = t[l][r];
  __syncthreads();
  // Barriers stay outside of all branches: the lanes of the last block without a line would never meet
  // the others of their warp there.
  const int mx = X::mode(line / Y::M), my = Y::mode(line % Y::M);
  const float *g = green + mx * (S::C + 1) * (Y::C + 1) + my;
  float u[S::Q + 1]; // folded nodes, then modes, then folded results of this warp's group
  auto group = [&](auto &&f) {
    if (line < lines)
      dispatch(warp, f);
  };
  group([&](auto tag) {
    constexpr int G = decltype(tag)::value;
#pragma unroll
    for (int k = 0; k < S::nodes(G); ++k) {
      const int j = S::first(G) + k;
      const bool low = j > 0, high = j < S::Q;
      const Four f = fold({s[j][lane], high ? s[S::H - j][lane] : 0.f,
                           low && high ? s[S::H + j][lane] : 0.f,
                           low ? s[S::N - j][lane] : 0.f});
      u[k] = G == 0 ? f.a : G == 1 ? f.b : G == 2 ? f.c : f.d;
    }
    if constexpr (!LOOP) {
      float x[S::modes(G)];
      product<S, G, false>(u, [&](int i, float a) { x[i] = a * g[S::mode(G, i) * (Y::C + 1)]; });
      product<S, G, true>(x, [&](int k, float a) { u[k] = a; });
    }
  });
  __syncthreads();
  if constexpr (LOOP) {
    group([&](auto tag) {
      constexpr int G = decltype(tag)::value;
      loop<S, G, false>(u, [&](int i, float a) {
        s[S::row(G) + i][lane] = a * g[S::mode(G, i) * (Y::C + 1)];
      });
#pragma unroll
      for (int i = 0; i < S::modes(G); ++i)
        u[i] = s[S::row(G) + i][lane];
    });
    __syncthreads();
  }
  group([&](auto tag) {
    constexpr int G = decltype(tag)::value;
    if constexpr (LOOP)
      loop<S, G, true>(u, [&](int k, float a) { s[S::slot(G, S::first(G) + k)][lane] = a; });
    else
#pragma unroll
      for (int k = 0; k < S::nodes(G); ++k)
        s[S::slot(G, S::first(G) + k)][lane] = u[k];
  });
  __syncthreads();
#pragma unroll 4
  for (int j = warp; j <= S::Q; j += 4) {
    const bool low = j > 0, high = j < S::Q;
    const Four v = unfold({s[j][lane], high ? s[S::H - j][lane] : 0.f,
                           low && high ? s[S::H + j][lane] : 0.f,
                           low ? s[S::N - j][lane] : 0.f});
    s[j][lane] = v.a;
    if (high)
      s[S::H - j][lane] = v.b;
    if (low && high)
      s[S::H + j][lane] = v.c;
    if (low)
      s[S::N - j][lane] = v.d;
  }
  __syncthreads();
  for (int l = warp; l < 32 && start + l < lines; l += 4)
    for (int r = lane; r < S::N; r += 32)
      out[(start + l) * S::N + r] = s[r][l];
}

#ifndef __CUDACC_RTC__
// work holds [M][N][N] and [M][M][N] floats.
template <class S, bool LOOP = false>
void convolve(const float *in, float *out, float *work, const float *green, cudaStream_t stream = 0) {
  constexpr int N = S::N, M = S::M;
  float *a = work, *b = work + size_t(M) * N * N;
  auto blocks = [](int lines) { return (lines + 31) / 32; };
  forward<S, LOOP><<<blocks(N * N), 128, 0, stream>>>(in, a, N * N, N * N);
  forward<S, LOOP><<<blocks(M * N), 128, 0, stream>>>(a, b, M * N, N);
  middle<S, LOOP><<<blocks(M * M), 128, 0, stream>>>(b, b, green);
  backward<S, LOOP><<<blocks(M * N), 128, 0, stream>>>(b, a, M * N, N);
  backward<S, LOOP><<<blocks(N * N), 128, 0, stream>>>(a, out, N * N, N * N);
}
#endif
} // namespace hartley
