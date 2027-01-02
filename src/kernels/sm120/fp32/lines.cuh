#pragma once
// The convolution of hartley.cuh with each line transform factored into two short ones, N = A * B.
//
// A lane packs two real lines into one complex line. Four warps share a block: stage one does B
// transforms of length A, one exchange through shared memory follows, stage two does A of length B. Only
// the modes 0..C are stored, as cosine sums in rows 0..C and sine sums in rows C+1..2C, so that the data
// between the axes stay real and nothing is transposed. The contiguous axis goes forth and back in one
// kernel. Two lines with the same |mx| and |my| share its Green function and form its complex lines.
#include "hartley.cuh"
namespace lines {
using hartley::cosine, hartley::Index, hartley::Range, hartley::Seq;

struct Cx {
  float x, y;
};
__device__ __forceinline__ Cx operator+(Cx a, Cx b) { return {a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ Cx operator-(Cx a, Cx b) { return {a.x - b.x, a.y - b.y}; }
__device__ __forceinline__ Cx operator*(Cx a, Cx w) {
  return {__fmaf_rn(a.x, w.x, -(a.y * w.y)), __fmaf_rn(a.x, w.y, a.y * w.x)};
}
template <class F, int... I>
__device__ __forceinline__ void each(F &&f, Seq<I...>) {
  (f(Index<I>()), ...);
}
template <int N, class F> __device__ __forceinline__ void each(F &&f) {
  each(f, Range<N>());
}
template <int K, int N> inline constexpr float wx = float(cosine(K, N));
template <int K, int N> inline constexpr float wy = float(cosine(4 * K + N, 4 * N)); // -sin
// a * exp(-2 pi i K/N)
template <int K, int N> __device__ __forceinline__ Cx turn(Cx a) {
  if constexpr (K % N == 0)
    return a;
  else if constexpr (4 * K == N)
    return {a.y, -a.x};
  else if constexpr (2 * K == N)
    return {-a.x, -a.y};
  else
    return a * Cx{wx<K, N>, wy<K, N>};
}

// Forward transforms in natural order.
template <int R> __device__ __forceinline__ void dft(Cx (&v)[R]);
template <int A, int B> __device__ __forceinline__ void composite(Cx (&v)[A * B]) {
  Cx t[B][A];
  each<B>([&](auto q) {
    Cx u[A];
    each<A>([&](auto p) { u[p] = v[B * p + q]; });
    dft<A>(u);
    each<A>([&](auto k) { t[q][k] = turn<decltype(q)::value * decltype(k)::value, A * B>(u[k]); });
  });
  each<A>([&](auto k) {
    Cx u[B];
    each<B>([&](auto q) { u[q] = t[q][k]; });
    dft<B>(u);
    each<B>([&](auto l) { v[k + A * l] = u[l]; });
  });
}
template <int R> __device__ __forceinline__ void dft(Cx (&v)[R]) {
  if constexpr (R == 2) {
    const Cx a = v[0];
    v[0] = a + v[1];
    v[1] = a - v[1];
  } else if constexpr (R == 3) {
    constexpr float h = .866025403784438647f;
    const Cx s = v[1] + v[2], d = v[1] - v[2], c = v[0];
    const Cx m = {__fmaf_rn(s.x, -.5f, c.x), __fmaf_rn(s.y, -.5f, c.y)};
    v[0] = c + s;
    v[1] = {__fmaf_rn(d.y, h, m.x), __fmaf_rn(d.x, -h, m.y)};
    v[2] = {__fmaf_rn(d.y, -h, m.x), __fmaf_rn(d.x, h, m.y)};
  } else if constexpr (R == 4) {
    const Cx a = v[0] + v[2], b = v[0] - v[2], c = v[1] + v[3], d = v[1] - v[3];
    v[0] = a + c;
    v[1] = {b.x + d.y, b.y - d.x};
    v[2] = a - c;
    v[3] = {b.x - d.y, b.y + d.x};
  } else if constexpr (R % 4 == 0) {
    composite<R / 4, 4>(v);
  } else {
    static_assert(R == 4, "length");
  }
}

// N = 32, 64, 96 and 128, 192, 256.
template <int N_, int C_> struct Shape {
  static constexpr int N = N_, C = C_, M = 2 * C + 1, H = N / 2;
  static constexpr int P = N >= 128 ? 16 : 8, R = N / P; // P is the paired factor
  static_assert(N % 32 == 0 && P * R == N && R % 4 == 0 && R <= 16 && C > 0 && C < H);
};
#ifndef LINES_BATCH
#define LINES_BATCH 8
#endif
constexpr int BATCH = LINES_BATCH; // lines that a warp of the contiguous axis loads at once
template <int N> struct Wave { // exp(-2 pi i k/N)
  float2 v[N];
  __host__ __device__ constexpr Wave() : v{} {
    for (int k = 0; k < N; ++k) {
      v[k].x = float(cosine(k, N));
      v[k].y = float(cosine(4 * k + N, 4 * N));
    }
  }
};
template <int N> __constant__ Wave<N> wave;
// The u-th of the P/4 indices of a warp. 0 and P/2 are their own partners, the others come as (k, P-k).
template <int P> __device__ __forceinline__ int own(int warp, int u) {
  const int k = (P / 8) * warp + u / 2;
  if (k == 0)
    return u ? P / 2 : 0;
  return u & 1 ? P - k : k;
}
template <class S> __device__ __forceinline__ Cx twiddle(Cx a, int k) {
  const float2 w = wave<S::N>.v[k];
  return a * Cx{w.x, w.y};
}

// One complex line per lane, distributed over four warps. first(q) gives the index of the warp's n-th
// column in stage one, second(n) that of its n-th row in stage two.
template <class S, int A, int B, class First, class Second>
__device__ __forceinline__ void transform(Cx (&v)[S::N / 4], float (*s)[33], int lane, First first,
                                          Second second) {
  // In: v[n * A + p] is entry B p + first(n). Out: v[n * B + l] is entry second(n) + A l.
  each<B / 4>([&](auto n) {
    Cx u[A];
    each<A>([&](auto p) { u[p] = v[n * A + p]; });
    dft<A>(u);
    const int q = first(n);
    v[n * A] = u[0];
    each<A - 1>([&](auto p) { v[n * A + p + 1] = twiddle<S>(u[p + 1], q * (p + 1)); });
  });
  for (int part = 0; part < 2; ++part) {
    __syncthreads();
    each<B / 4>([&](auto n) {
      const int q = first(n);
      each<A>([&](auto p) { s[p * B + q][lane] = part ? v[n * A + p].y : v[n * A + p].x; });
    });
    __syncthreads();
    // The real parts overwrite registers whose imaginary parts are still to be sent: only .x changes.
    float t[S::N / 4];
    each<A / 4>([&](auto n) {
      const int k = second(n);
      each<B>([&](auto q) { t[n * B + q] = s[k * B + q][lane]; });
    });
    each<S::N / 4>([&](auto i) { (part ? v[i].y : v[i].x) = t[i]; });
  }
  each<A / 4>([&](auto n) {
    Cx u[B];
    each<B>([&](auto q) { u[q] = v[n * B + q]; });
    dft<B>(u);
    each<B>([&](auto l) { v[n * B + l] = u[l]; });
  });
}

// One axis with stride Z of [lines/Z][N][Z] to [lines/Z][M][Z]. Sums come out doubled.
template <class S>
__global__ void forward(const float *in, float *out, int count, int Z) {
  __shared__ float s[S::N][33];
  constexpr int P = S::P, R = S::R, C = S::C;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int a = 64 * blockIdx.x + lane, b = a + 32;
  const float *xa = in + a / Z * (S::N * Z) + a % Z, *xb = in + b / Z * (S::N * Z) + b % Z;
  float *ya = out + a / Z * (S::M * Z) + a % Z, *yb = out + b / Z * (S::M * Z) + b % Z;
  const bool la = a < count, lb = b < count;
  Cx v[S::N / 4];
  each<R / 4>([&](auto n) {
    each<P>([&](auto p) {
      const int j = (R * p + warp + 4 * n) * Z;
      v[n * P + p] = {la ? xa[j] : 0.f, lb ? xb[j] : 0.f};
    });
  });
  transform<S, P, R>(v, s, lane, [&](int n) { return warp + 4 * n; }, [&](int n) { return own<P>(warp, n); });
  auto put = [&](int m, Cx x, Cx y) { // x at mode m, y at -m
    if (m > C)
      return;
    if (la)
      ya[m * Z] = x.x + y.x;
    if (lb)
      yb[m * Z] = x.y + y.y;
    if (m) {
      if (la)
        ya[(C + m) * Z] = y.y - x.y;
      if (lb)
        yb[(C + m) * Z] = x.x - y.x;
    }
  };
  each<P / 8>([&](auto h) {
    constexpr int n = 2 * h;
    if (h == 0 && warp == 0) { // the rows 0 and P/2 are each their own partner
      each<R / 2 + 1>([&](auto l) { put(P * l, v[l], v[(R - l) % R]); });
      each<R / 2>([&](auto l) { put(P / 2 + P * l, v[R + l], v[R + R - 1 - l]); });
    } else {
      const int k = own<P>(warp, n);
      each<R / 2>([&](auto l) {
        put(k + P * l, v[n * R + l], v[(n + 1) * R + R - 1 - l]);
        put(P - k + P * l, v[(n + 1) * R + l], v[n * R + R - 1 - l]);
      });
    }
  });
}

// Transpose of forward: coefficients of cosines and sines to twice the mesh values.
template <class S>
__global__ void backward(const float *in, float *out, int count, int Z) {
  __shared__ float s[S::N][33];
  constexpr int P = S::P, R = S::R, C = S::C;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int a = 64 * blockIdx.x + lane, b = a + 32;
  const float *ya = in + a / Z * (S::M * Z) + a % Z, *yb = in + b / Z * (S::M * Z) + b % Z;
  float *xa = out + a / Z * (S::N * Z) + a % Z, *xb = out + b / Z * (S::N * Z) + b % Z;
  const bool la = a < count, lb = b < count;
  Cx v[S::N / 4];
  auto get = [&](int m, Cx &x, Cx &y) {
    float ea = 0, eb = 0, oa = 0, ob = 0;
    if (m <= C) {
      if (la)
        ea = ya[m * Z];
      if (lb)
        eb = yb[m * Z];
      if (m) {
        if (la)
          oa = ya[(C + m) * Z];
        if (lb)
          ob = yb[(C + m) * Z];
      }
    }
    x = {ea - ob, oa + eb};
    y = {ea + ob, eb - oa};
  };
  each<P / 8>([&](auto h) {
    constexpr int n = 2 * h;
    if (h == 0 && warp == 0) {
      Cx dummy;
      each<R / 2 + 1>([&](auto l) {
        if constexpr (l == 0 || 2 * l == R) {
          get(P * l, v[l], dummy);
          if constexpr (l == 0)
            v[0] = v[0] + v[0];
          else // m = N/2 is never kept
            v[l] = {0, 0};
        } else
          get(P * l, v[l], v[R - l]);
      });
      each<R / 2>([&](auto l) { get(P / 2 + P * l, v[R + l], v[R + R - 1 - l]); });
    } else {
      const int k = own<P>(warp, n);
      each<R / 2>([&](auto l) {
        get(k + P * l, v[n * R + l], v[(n + 1) * R + R - 1 - l]);
        get(P - k + P * l, v[(n + 1) * R + l], v[n * R + R - 1 - l]);
      });
    }
  });
  transform<S, R, P>(v, s, lane, [&](int n) { return own<P>(warp, n); }, [&](int n) { return warp + 4 * n; });
  each<R / 4>([&](auto n) {
    each<P>([&](auto l) {
      const int j = (warp + 4 * n + R * l) * Z;
      if (la)
        xa[j] = v[n * P + l].x;
      if (lb)
        xb[j] = v[n * P + l].y;
    });
  });
}

// The contiguous axis S of [M][M][N], forth and back; X and Y are the other two. green[mx][mz][my] has mz = 0..N/2 with zeros above C.
template <class S, class X = S, class Y = S>
__global__ void middle(const float *in, float *out, const float *green) {
  __shared__ float s[S::N][33];
  constexpr int N = S::N, P = S::P, R = S::R, C = Y::C;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int start = 32 * blockIdx.x, count = X::M * (C + 1);
  // The l-th pair: row mx, and my with its cosine line and, except for my = 0, its sine line.
  auto offset = [&](int pair, int part) {
    const int row = pair / (C + 1), my = pair % (C + 1);
    return pair < count && (!part || my) ? (row * Y::M + (part ? C + my : my)) * N : -1;
  };
  Cx v[N / 4];
  each<2>([&](auto part) {
    // Many loads go out before the first is needed. Load, store, load, store waits for memory each time.
    if (part)
      __syncthreads();
    each<8 / BATCH>([&](auto h) {
      float t[BATCH * N / 32];
      each<BATCH>([&](auto l) {
        const int at = offset(start + warp + 4 * (h * BATCH + l), part);
        each<N / 32>([&](auto r) { t[l * (N / 32) + r] = at < 0 ? 0.f : in[at + lane + 32 * r]; });
      });
      each<BATCH>([&](auto l) {
        each<N / 32>([&](auto r) { s[lane + 32 * r][warp + 4 * (h * BATCH + l)] = t[l * (N / 32) + r]; });
      });
    });
    __syncthreads();
    each<R / 4>([&](auto n) {
      each<P>([&](auto p) {
        const float t = s[R * p + warp + 4 * n][lane];
        (part ? v[n * P + p].y : v[n * P + p].x) = t;
      });
    });
  });
  auto mesh = [&](int n) { return warp + 4 * n; };
  auto mode = [&](int n) { return own<P>(warp, n); };
  transform<S, P, R>(v, s, lane, mesh, mode);
  const int pair = min(start + lane, count - 1), row = pair / (C + 1), my = pair % (C + 1);
  const float *g = green + size_t(row > X::C ? row - X::C : row) * (N / 2 + 1) * (C + 1) + my;
  // Swapped parts turn the forward transform into the backward one.
  each<P / 4>([&](auto n) {
    const int k = mode(n);
    each<R>([&](auto l) {
      const int m = k + P * l;
      const float w = g[(m > N / 2 ? N - m : m) * (C + 1)];
      v[n * R + l] = {v[n * R + l].y * w, v[n * R + l].x * w};
    });
  });
  transform<S, R, P>(v, s, lane, mode, mesh);
  each<2>([&](auto part) {
    __syncthreads();
    each<R / 4>([&](auto n) {
      each<P>([&](auto l) { s[warp + 4 * n + R * l][lane] = part ? v[n * P + l].x : v[n * P + l].y; });
    });
    __syncthreads();
    // Rolled: unrolled, the compiler keeps all addresses from the loads above in registers.
#pragma unroll 1
    for (int l = warp; l < 32; l += 4) {
      const int at = offset(start + l, part);
#pragma unroll 1
      for (int r = lane; r < N; r += 32) {
        const float t = s[r][l];
        if (at >= 0)
          out[at + r] = t;
      }
    }
  });
}

#ifndef __CUDACC_RTC__
// Along x and y the kernels carry factors of two on both ways and lines with m > 0 count twice:
// green[mx][mz][my] = (mx ? 2 : 1) (my ? 2 : 1) / 16 times the Green function.
template <class S>
void convolve(const float *in, float *out, float *work, const float *green, cudaStream_t stream = 0) {
  constexpr int N = S::N, M = S::M;
  float *a = work, *b = work + size_t(M) * N * N;
  forward<S><<<(N * N + 63) / 64, 128, 0, stream>>>(in, a, N * N, N * N);
  forward<S><<<(M * N + 63) / 64, 128, 0, stream>>>(a, b, M * N, N);
  middle<S><<<(M * (S::C + 1) + 31) / 32, 128, 0, stream>>>(b, b, green);
  backward<S><<<(M * N + 63) / 64, 128, 0, stream>>>(b, a, M * N, N);
  backward<S><<<(N * N + 63) / 64, 128, 0, stream>>>(a, out, N * N, N * N);
}
#endif
} // namespace lines
