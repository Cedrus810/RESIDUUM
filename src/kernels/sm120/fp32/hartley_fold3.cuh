#pragma once
// Non-FFT 3-stage folded + frequency-paired Hartley convolution (N % 8 == 0).
//
// Exploits two exact trigonometric symmetries on top of hartley.cuh's 2-stage folding:
//   1. Spatial 3rd fold about N/8 (Q = N/4, E = N/8) for even modes (CosEven, SinEven),
//      splitting m % 4 == 0 and m % 4 == 2 into half-length products.
//   2. Frequency pairing m <-> H - m (H = N/2) for all 4 groups, using
//      cos(2 pi (H-m) j / N) = (-1)^j cos(2 pi m j / N),
//      sin(2 pi (H-m) j / N) = -(-1)^j sin(2 pi m j / N).
//
// Cuts total FMA count by 2.2x-2.45x (e.g. 192^3: 7633 -> 3481 FMAs/line), halves code size,
// and balances all 6 warps (192 threads/block) to ~576 FMAs/warp each.
// Exact same intermediate layout and Green table as hartley.cuh; NVRTC compatible.
#include "hartley.cuh"

namespace hartley_fold3 {
using hartley::Four, hartley::Index, hartley::Range, hartley::Seq, hartley::Shape, hartley::cosine,
    hartley::fold, hartley::unfold;

// Compile-time helpers for a frequency-paired group.
// Sub-groups:
//   0: CosEven, m % 4 == 0 (j = 0..E, len = E+1)
//   1: CosEven, m % 4 == 2 (j = 0..E-1, len = E)
//   2: SinEven, m % 4 == 0 (j = 1..E-1, len = E-1)
//   3: SinEven, m % 4 == 2 (j = 1..E, len = E)
//   4: CosOdd,  m odd      (j = 0..Q-1, len = Q)
//   5: SinOdd,  m odd      (j = 1..Q, len = Q)
template <class S, int SG> struct Sub {
  static constexpr int N = S::N, C = S::C, H = S::H, Q = S::Q, E = N / 8;
  static_assert(N % 8 == 0 && C > 1 && C < H);

  static constexpr int G = SG < 2 ? 0 : SG < 4 ? 2 : SG == 4 ? 1 : 3; // hartley::Group
  static constexpr bool IS_SIN = (SG == 2 || SG == 3 || SG == 5);

#define HD __host__ __device__ static constexpr
  HD int k_first() { return IS_SIN ? 1 : 0; }
  HD int k_len() {
    if constexpr (SG == 0) return E + 1;
    else if constexpr (SG == 1) return E;
    else if constexpr (SG == 2) return E - 1;
    else if constexpr (SG == 3) return E;
    else return Q;
  }
  HD int m_first() {
    if constexpr (SG == 0) return 0;
    else if constexpr (SG == 1) return 2;
    else if constexpr (SG == 2) return 4;
    else if constexpr (SG == 3) return 2;
    else return 1;
  }
  HD int m_step() { return SG < 4 ? 4 : 2; }

  // A mode m in [m_first .. C] with step m_step is a "primary" mode if either:
  //   - it is unpaired (H - m > C or H - m == m or (IS_SIN && H - m == 0)), OR
  //   - it is the smaller member of a pair (m < H - m <= C).
  HD bool has_partner(int m) {
    const int mp = H - m;
    if (mp <= m || mp > C) return false;
    if constexpr (IS_SIN) return mp > 0 && m > 0;
    else return true;
  }
  HD bool is_secondary(int m) {
    const int mp = H - m;
    if (mp >= m || mp < m_first()) return false;
    if constexpr (IS_SIN) return mp > 0;
    else return true;
  }

  // Count primary entries (each produces 1 or 2 modes).
  HD int num_primaries() {
    int cnt = 0;
    for (int m = m_first(); m <= C; m += m_step())
      if (!is_secondary(m)) ++cnt;
    return cnt;
  }
  // Return the idx-th primary mode (ordered high-to-low like hartley.cuh for best FP accuracy).
  HD int primary_mode(int idx) {
    int cnt = 0;
    // Iterate from highest valid m down to m_first
    const int last = m_first() + ((C - m_first()) / m_step()) * m_step();
    for (int m = last; m >= m_first(); m -= m_step()) {
      if (!is_secondary(m)) {
        if (cnt == idx) return m;
        ++cnt;
      }
    }
    return m_first();
  }
  // Row index in hartley::Shape<N, C> output array for mode m of group G.
  HD int row_of(int m) {
    const int top = (G & 1) ? (C - (C + 1) % 2) : (C - C % 2);
    return S::row(G) + (top - m) / 2;
  }
  // Coefficient cos/sin(2 pi m j / N) for actual node index j.
  HD float coeff(int m, int j) {
    const int angle = m * j;
    return float(cosine(IS_SIN ? angle - Q : angle, N));
  }
  // Count even/odd j indices in [k_first .. k_first + k_len - 1].
  HD int count_parity(int parity) {
    int cnt = 0;
    for (int k = 0; k < k_len(); ++k)
      if (((k_first() + k) & 1) == parity) ++cnt;
    return cnt;
  }
  // Actual node index j of the idx-th entry with given parity (0=even, 1=odd).
  HD int j_of_parity(int parity, int idx) {
    int cnt = 0;
    for (int k = 0; k < k_len(); ++k) {
      const int j = k_first() + k;
      if ((j & 1) == parity) {
        if (cnt == idx) return j;
        ++cnt;
      }
    }
    return 0;
  }
#undef HD
};

// Accumulate 1 term if coefficient is non-zero; compile-time zero skip avoids wasted FFMAs.
template <class S, int SG, int M_VAL, int J_VAL>
__device__ __forceinline__ void fma_const(float &acc, float v) {
  constexpr float C_VAL = Sub<S, SG>::coeff(M_VAL, J_VAL);
  if constexpr (C_VAL == 0.f) {
    // skip
  } else if constexpr (C_VAL == 1.f) {
    acc += v;
  } else if constexpr (C_VAL == -1.f) {
    acc -= v;
  } else {
    acc = __fmaf_rn(v, C_VAL, acc);
  }
}

// Forward product helpers (C++17 / NVRTC compatible, no template lambdas).
constexpr int WIDE = 4;

template <class S, int SG, int P_CUR, int J, int B, int... W>
__device__ __forceinline__ void fwd_col_ev(float (&ev)[B], float v, Seq<W...>) {
  (fma_const<S, SG, Sub<S, SG>::primary_mode(P_CUR + W), J>(ev[W], v), ...);
}

template <class S, int SG, int P_CUR, int J, int B, int... W>
__device__ __forceinline__ void fwd_col_od(float (&ev)[B], float (&od)[B], float v, Seq<W...>) {
  auto one = [&](auto w_tag) {
    constexpr int w = decltype(w_tag)::value;
    constexpr int m = Sub<S, SG>::primary_mode(P_CUR + w);
    if constexpr (Sub<S, SG>::has_partner(m))
      fma_const<S, SG, m, J>(od[w], v);
    else
      fma_const<S, SG, m, J>(ev[w], v);
  };
  (one(Index<W>()), ...);
}

template <class S, int SG, int P_CUR, int B, class VEv, int... K>
__device__ __forceinline__ void fwd_rows_ev(float (&ev)[B], const VEv &v_ev, Seq<K...>) {
  (fwd_col_ev<S, SG, P_CUR, Sub<S, SG>::j_of_parity(0, K), B>(ev, v_ev[K], Range<B>()), ...);
}

template <class S, int SG, int P_CUR, int B, class VOd, int... K>
__device__ __forceinline__ void fwd_rows_od(float (&ev)[B], float (&od)[B], const VOd &v_od, Seq<K...>) {
  (fwd_col_od<S, SG, P_CUR, Sub<S, SG>::j_of_parity(1, K), B>(ev, od, v_od[K], Range<B>()), ...);
}

template <class S, int SG, int P_CUR, int B, class OutFn, int... W>
__device__ __forceinline__ void fwd_emit(const float (&ev)[B], const float (&od)[B], OutFn &&out, Seq<W...>) {
  using U = Sub<S, SG>;
  auto one = [&](auto w_tag) {
    constexpr int w = decltype(w_tag)::value;
    constexpr int m = U::primary_mode(P_CUR + w);
    if constexpr (U::has_partner(m)) {
      constexpr int mp = S::H - m;
      out(Index<m>(), ev[w] + od[w]);
      if constexpr (U::IS_SIN)
        out(Index<mp>(), od[w] - ev[w]);
      else
        out(Index<mp>(), ev[w] - od[w]);
    } else {
      out(Index<m>(), ev[w]);
    }
  };
  (one(Index<W>()), ...);
}

template <class S, int SG, int P_BEGIN, int P_END, int P_CUR = P_BEGIN, class VEv, class VOd, class OutFn>
__device__ __forceinline__ void forward_range(const VEv &v_ev, const VOd &v_od, OutFn &&out) {
  using U = Sub<S, SG>;
  if constexpr (P_CUR < P_END) {
    constexpr int B = (P_END - P_CUR) < WIDE ? (P_END - P_CUR) : WIDE;
    float ev[B] = {};
    float od[B] = {};
    fwd_rows_ev<S, SG, P_CUR, B>(ev, v_ev, Range<U::count_parity(0)>());
    fwd_rows_od<S, SG, P_CUR, B>(ev, od, v_od, Range<U::count_parity(1)>());
    fwd_emit<S, SG, P_CUR, B>(ev, od, out, Range<B>());
    forward_range<S, SG, P_BEGIN, P_END, P_CUR + B>(v_ev, v_od, out);
  }
}

// Backward product helpers (C++17 / NVRTC compatible).
template <class S, int SG, int PARITY, int K_CUR, int M_VAL, int B, int... W>
__device__ __forceinline__ void bwd_col(float (&acc)[B], float v, Seq<W...>) {
  (fma_const<S, SG, M_VAL, Sub<S, SG>::j_of_parity(PARITY, K_CUR + W)>(acc[W], v), ...);
}

template <class S, int SG, int PARITY, int K_CUR, int B, class Vp, int... P>
__device__ __forceinline__ void bwd_rows(float (&acc)[B], const Vp &vp, Seq<P...>) {
  (bwd_col<S, SG, PARITY, K_CUR, Sub<S, SG>::primary_mode(P), B>(acc, vp[P], Range<B>()), ...);
}

template <class S, int SG, int PARITY, int K_CUR, int B, class OutFn, int... W>
__device__ __forceinline__ void bwd_emit(const float (&acc)[B], OutFn &&out, Seq<W...>) {
  (out(Index<Sub<S, SG>::j_of_parity(PARITY, K_CUR + W)>(), acc[W]), ...);
}

template <class S, int SG, int PARITY, int K_CUR = 0, class Vp, class OutFn>
__device__ __forceinline__ void backward_parity(const Vp &vp, OutFn &&out) {
  using U = Sub<S, SG>;
  constexpr int N_K = U::count_parity(PARITY);
  constexpr int NP = U::num_primaries();
  if constexpr (K_CUR < N_K) {
    constexpr int B = (N_K - K_CUR) < WIDE ? (N_K - K_CUR) : WIDE;
    float acc[B] = {};
    bwd_rows<S, SG, PARITY, K_CUR, B>(acc, vp, Range<NP>());
    bwd_emit<S, SG, PARITY, K_CUR, B>(acc, out, Range<B>());
    backward_parity<S, SG, PARITY, K_CUR + B>(vp, out);
  }
}

template <class S, int SG, int PARITY, class Vp, class ReadMode, int... P>
__device__ __forceinline__ void load_bwd_primaries_impl(Vp &vp, ReadMode &&read_m, Seq<P...>) {
  using U = Sub<S, SG>;
  auto one = [&](auto p_tag) {
    constexpr int p = decltype(p_tag)::value;
    constexpr int m = U::primary_mode(p);
    const float ym = read_m(Index<m>());
    if constexpr (U::has_partner(m)) {
      constexpr int mp = S::H - m;
      const float ymp = read_m(Index<mp>());
      if constexpr (U::IS_SIN)
        vp[p] = (PARITY == 0) ? (ym - ymp) : (ym + ymp);
      else
        vp[p] = (PARITY == 0) ? (ym + ymp) : (ym - ymp);
    } else {
      vp[p] = ym;
    }
  };
  (one(Index<P>()), ...);
}

// Helper to load combined backward primary vector vp[0..NP-1] for sub-group SG and PARITY.
template <class S, int SG, int PARITY, class Vp, class ReadMode>
__device__ __forceinline__ void load_bwd_primaries(Vp &vp, ReadMode &&read_m) {
  load_bwd_primaries_impl<S, SG, PARITY>(vp, read_m, Range<Sub<S, SG>::num_primaries()>());
}

// Forward axis: [lines/Z][N][Z] -> [lines/Z][M][Z], 6 warps (192 threads) per block, 32 lines per block.
template <class S>
__global__ __launch_bounds__(192)
void forward(const float *__restrict__ in, float *__restrict__ out, int lines, int Z) {
  __shared__ float s[S::N][32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int line = 32 * blockIdx.x + lane;
  const bool live = line < lines;
  const float *x = in + (line / Z) * (S::N * Z) + (line % Z);
  float *y = out + (line / Z) * (S::M * Z) + (line % Z);

  constexpr int STEPS = S::Q / 6 + 1;
  Four v_in[STEPS];
#pragma unroll
  for (int i = 0; i < STEPS; ++i) {
    const int j = warp + 6 * i;
    const bool in_b = live && j <= S::Q, low = in_b && j > 0, high = in_b && j < S::Q;
    v_in[i] = {in_b ? x[j * Z] : 0.f, high ? x[(S::H - j) * Z] : 0.f,
               low && high ? x[(S::H + j) * Z] : 0.f, low ? x[(S::N - j) * Z] : 0.f};
  }
#pragma unroll
  for (int i = 0; i < STEPS; ++i) {
    const int j = warp + 6 * i;
    if (j > S::Q)
      continue;
    const Four f = fold(v_in[i]);
    s[j][lane] = f.a;
    if (j < S::Q)
      s[S::H - j][lane] = f.b;
    if (j > 0 && j < S::Q)
      s[S::H + j][lane] = f.c;
    if (j > 0)
      s[S::N - j][lane] = f.d;
  }
  __syncthreads();
  if (!live)
    return;

  constexpr int Q = S::Q, E = S::N / 8;
  auto emit = [&](auto sg_tag) {
    constexpr int SG = decltype(sg_tag)::value;
    return [&](auto m_tag, float val) {
      constexpr int m = decltype(m_tag)::value;
      y[Sub<S, SG>::row_of(m) * Z] = val;
    };
  };

  if (warp == 0) {
    // CosEven: 3rd fold about E -> SG=0 (m%4==0) and SG=1 (m%4==2)
    float a0_ev[Sub<S, 0>::count_parity(0)], a0_od[Sub<S, 0>::count_parity(1)];
    float a2_ev[Sub<S, 1>::count_parity(0)], a2_od[Sub<S, 1>::count_parity(1)];
#pragma unroll
    for (int j = 0; j < E; ++j) {
      const float lo = s[j][lane], hi = s[Q - j][lane];
      if ((j & 1) == 0) {
        a0_ev[j >> 1] = lo + hi;
        a2_ev[j >> 1] = lo - hi;
      } else {
        a0_od[j >> 1] = lo + hi;
        a2_od[j >> 1] = lo - hi;
      }
    }
    // Midpoint j = E (always even since N % 8 == 0 -> E % 2 == 0? Wait: E = N/8 can be odd for N=24,40,88,104; for 96,128,192 E=12,16,24 is even!)
    if constexpr ((E & 1) == 0)
      a0_ev[E >> 1] = s[E][lane];
    else
      a0_od[E >> 1] = s[E][lane];
    forward_range<S, 0, 0, Sub<S, 0>::num_primaries()>(a0_ev, a0_od, emit(Index<0>()));
    forward_range<S, 1, 0, Sub<S, 1>::num_primaries()>(a2_ev, a2_od, emit(Index<1>()));
  } else if (warp == 1) {
    // SinEven: 3rd fold about E -> SG=2 (m%4==0) and SG=3 (m%4==2)
    float c0_ev[Sub<S, 2>::count_parity(0)], c0_od[Sub<S, 2>::count_parity(1)];
    float c2_ev[Sub<S, 3>::count_parity(0)], c2_od[Sub<S, 3>::count_parity(1)];
#pragma unroll
    for (int j = 1; j < E; ++j) {
      const float lo = s[S::H + j][lane], hi = s[S::H + (Q - j)][lane];
      if ((j & 1) == 0) {
        c0_ev[(j >> 1) - 1] = lo - hi;
        c2_ev[(j >> 1) - 1] = lo + hi;
      } else {
        c0_od[j >> 1] = lo - hi;
        c2_od[j >> 1] = lo + hi;
      }
    }
    if constexpr ((E & 1) == 0)
      c2_ev[(E >> 1) - 1] = s[S::H + E][lane];
    else
      c2_od[E >> 1] = s[S::H + E][lane];
    forward_range<S, 2, 0, Sub<S, 2>::num_primaries()>(c0_ev, c0_od, emit(Index<2>()));
    forward_range<S, 3, 0, Sub<S, 3>::num_primaries()>(c2_ev, c2_od, emit(Index<3>()));
  } else if (warp == 2 || warp == 3) {
    // CosOdd split across warps 2 & 3
    constexpr int NP = Sub<S, 4>::num_primaries();
    constexpr int HALF = NP / 2;
    float b_ev[Sub<S, 4>::count_parity(0)], b_od[Sub<S, 4>::count_parity(1)];
#pragma unroll
    for (int j = 0; j < Q; ++j) {
      const float v = s[S::H - j][lane];
      if ((j & 1) == 0) b_ev[j >> 1] = v;
      else b_od[j >> 1] = v;
    }
    if (warp == 2)
      forward_range<S, 4, 0, HALF>(b_ev, b_od, emit(Index<4>()));
    else
      forward_range<S, 4, HALF, NP>(b_ev, b_od, emit(Index<4>()));
  } else {
    // SinOdd split across warps 4 & 5
    constexpr int NP = Sub<S, 5>::num_primaries();
    constexpr int HALF = NP / 2;
    float d_ev[Sub<S, 5>::count_parity(0)], d_od[Sub<S, 5>::count_parity(1)];
#pragma unroll
    for (int j = 1; j <= Q; ++j) {
      const float v = s[S::N - j][lane];
      if ((j & 1) == 0) d_ev[(j >> 1) - 1] = v;
      else d_od[j >> 1] = v;
    }
    if (warp == 4)
      forward_range<S, 5, 0, HALF>(d_ev, d_od, emit(Index<5>()));
    else
      forward_range<S, 5, HALF, NP>(d_ev, d_od, emit(Index<5>()));
  }
}

// Backward axis: [lines/Z][M][Z] -> [lines/Z][N][Z], 6 warps (192 threads) per block.
template <class S>
__global__ __launch_bounds__(192)
void backward(const float *__restrict__ in, float *__restrict__ out, int lines, int Z) {
  __shared__ float s[S::N][32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int line = 32 * blockIdx.x + lane;
  const bool live = line < lines;
  const float *y = in + (line / Z) * (S::M * Z) + (line % Z);
  float *x = out + (line / Z) * (S::N * Z) + (line % Z);

  constexpr int Q = S::Q, E = S::N / 8;
  if (live) {
    auto read_y = [&](auto sg_tag) {
      constexpr int SG = decltype(sg_tag)::value;
      return [&](auto m_tag) {
        constexpr int m = decltype(m_tag)::value;
        return y[Sub<S, SG>::row_of(m) * Z];
      };
    };

    if (warp == 0) {
      // CosEven: compute a0[0..E] and a2[0..E-1], then 3rd unfold -> s[0..Q][lane]
      float a0[E + 1], a2[E];
      {
        float vp[Sub<S, 0>::num_primaries()];
        load_bwd_primaries<S, 0, 0>(vp, read_y(Index<0>()));
        backward_parity<S, 0, 0>(vp, [&](auto j_tag, float val) { a0[decltype(j_tag)::value] = val; });
        load_bwd_primaries<S, 0, 1>(vp, read_y(Index<0>()));
        backward_parity<S, 0, 1>(vp, [&](auto j_tag, float val) { a0[decltype(j_tag)::value] = val; });
      }
      {
        float vp[Sub<S, 1>::num_primaries()];
        load_bwd_primaries<S, 1, 0>(vp, read_y(Index<1>()));
        backward_parity<S, 1, 0>(vp, [&](auto j_tag, float val) { a2[decltype(j_tag)::value] = val; });
        load_bwd_primaries<S, 1, 1>(vp, read_y(Index<1>()));
        backward_parity<S, 1, 1>(vp, [&](auto j_tag, float val) { a2[decltype(j_tag)::value] = val; });
      }
#pragma unroll
      for (int j = 0; j < E; ++j) {
        s[j][lane] = a0[j] + a2[j];
        s[Q - j][lane] = a0[j] - a2[j];
      }
      s[E][lane] = a0[E];
    } else if (warp == 1) {
      // SinEven: compute c0[1..E-1] and c2[1..E], then 3rd unfold -> s[H+1..H+Q-1][lane]
      float c0[E], c2[E + 1];
      {
        float vp[Sub<S, 2>::num_primaries()];
        load_bwd_primaries<S, 2, 0>(vp, read_y(Index<2>()));
        backward_parity<S, 2, 0>(vp, [&](auto j_tag, float val) { c0[decltype(j_tag)::value] = val; });
        load_bwd_primaries<S, 2, 1>(vp, read_y(Index<2>()));
        backward_parity<S, 2, 1>(vp, [&](auto j_tag, float val) { c0[decltype(j_tag)::value] = val; });
      }
      {
        float vp[Sub<S, 3>::num_primaries()];
        load_bwd_primaries<S, 3, 0>(vp, read_y(Index<3>()));
        backward_parity<S, 3, 0>(vp, [&](auto j_tag, float val) { c2[decltype(j_tag)::value] = val; });
        load_bwd_primaries<S, 3, 1>(vp, read_y(Index<3>()));
        backward_parity<S, 3, 1>(vp, [&](auto j_tag, float val) { c2[decltype(j_tag)::value] = val; });
      }
#pragma unroll
      for (int j = 1; j < E; ++j) {
        s[S::H + j][lane] = c2[j] + c0[j];
        s[S::H + (Q - j)][lane] = c2[j] - c0[j];
      }
      s[S::H + E][lane] = c2[E];
    } else if (warp == 2) {
      float vp[Sub<S, 4>::num_primaries()];
      load_bwd_primaries<S, 4, 0>(vp, read_y(Index<4>()));
      backward_parity<S, 4, 0>(vp, [&](auto j_tag, float val) { s[S::H - decltype(j_tag)::value][lane] = val; });
    } else if (warp == 3) {
      float vp[Sub<S, 4>::num_primaries()];
      load_bwd_primaries<S, 4, 1>(vp, read_y(Index<4>()));
      backward_parity<S, 4, 1>(vp, [&](auto j_tag, float val) { s[S::H - decltype(j_tag)::value][lane] = val; });
    } else if (warp == 4) {
      float vp[Sub<S, 5>::num_primaries()];
      load_bwd_primaries<S, 5, 0>(vp, read_y(Index<5>()));
      backward_parity<S, 5, 0>(vp, [&](auto j_tag, float val) { s[S::N - decltype(j_tag)::value][lane] = val; });
    } else {
      float vp[Sub<S, 5>::num_primaries()];
      load_bwd_primaries<S, 5, 1>(vp, read_y(Index<5>()));
      backward_parity<S, 5, 1>(vp, [&](auto j_tag, float val) { s[S::N - decltype(j_tag)::value][lane] = val; });
    }
  }
  __syncthreads();

  if (live) {
#pragma unroll 4
    for (int j = warp; j <= S::Q; j += 6) {
      const bool low = j > 0, high = j < S::Q;
      const Four v = unfold({s[j][lane], high ? s[S::H - j][lane] : 0.f,
                             low && high ? s[S::H + j][lane] : 0.f, low ? s[S::N - j][lane] : 0.f});
      x[j * Z] = v.a;
      if (high)
        x[(S::H - j) * Z] = v.b;
      if (low && high)
        x[(S::H + j) * Z] = v.c;
      if (low)
        x[(S::N - j) * Z] = v.d;
    }
  }
}

// Contiguous z-axis: forward + Green + backward in one kernel, 6 warps (192 threads).
template <class S, class X = S, class Y = S>
__global__ __launch_bounds__(192)
void middle(const float *__restrict__ in, float *__restrict__ out, const float *__restrict__ green) {
  __shared__ float s[S::N][33];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int start = 32 * blockIdx.x, line = start + lane, lines = X::M * Y::M;

  // Batched loads: 6 warps cover 32 lines (up to 6 lines/warp)
  constexpr int ROWS = (S::N + 31) / 32;
  constexpr int LSTEPS = (32 + 5) / 6; // 6
  float t[LSTEPS][ROWS];
#pragma unroll
  for (int l = 0; l < LSTEPS; ++l) {
    const int ll = warp + 6 * l;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const int at = start + ll, row = lane + 32 * r;
      t[l][r] = (ll < 32 && at < lines && row < S::N) ? in[at * S::N + row] : 0.f;
    }
  }
#pragma unroll
  for (int l = 0; l < LSTEPS; ++l) {
    const int ll = warp + 6 * l;
    if (ll < 32) {
#pragma unroll
      for (int r = 0; r < ROWS; ++r)
        if (lane + 32 * r < S::N)
          s[lane + 32 * r][ll] = t[l][r];
    }
  }
  __syncthreads();

  // Cooperative fold in place using registers (1 SMEM pass instead of 6 redundant warp passes).
  constexpr int Q = S::Q, E = S::N / 8;
  constexpr int FSTEPS = Q / 6 + 1;
  Four ff[FSTEPS];
#pragma unroll
  for (int i = 0; i < FSTEPS; ++i) {
    const int j = warp + 6 * i;
    if (j <= Q) {
      const bool low = j > 0, high = j < Q;
      ff[i] = fold({s[j][lane], high ? s[S::H - j][lane] : 0.f,
                    low && high ? s[S::H + j][lane] : 0.f, low ? s[S::N - j][lane] : 0.f});
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < FSTEPS; ++i) {
    const int j = warp + 6 * i;
    if (j <= Q) {
      s[j][lane] = ff[i].a;
      if (j < Q) s[S::H - j][lane] = ff[i].b;
      if (j > 0 && j < Q) s[S::H + j][lane] = ff[i].c;
      if (j > 0) s[S::N - j][lane] = ff[i].d;
    }
  }
  __syncthreads();

  const int mx = line < lines ? X::mode(line / Y::M) : 0;
  const int my = line < lines ? Y::mode(line % Y::M) : 0;
  const float *g = green + mx * (S::C + 1) * (Y::C + 1) + my;

  float u_ev[Q / 2 + 1], u_od[Q / 2 + 1];
  float u2_ev[E / 2 + 1], u2_od[E / 2 + 1];

  if (line < lines) {
    if (warp == 0) {
#pragma unroll
      for (int j = 0; j < E; ++j) {
        const float lo = s[j][lane], hi = s[Q - j][lane];
        if ((j & 1) == 0) { u_ev[j >> 1] = lo + hi; u2_ev[j >> 1] = lo - hi; }
        else { u_od[j >> 1] = lo + hi; u2_od[j >> 1] = lo - hi; }
      }
      if constexpr ((E & 1) == 0) u_ev[E >> 1] = s[E][lane];
      else u_od[E >> 1] = s[E][lane];
    } else if (warp == 1) {
#pragma unroll
      for (int j = 1; j < E; ++j) {
        const float lo = s[S::H + j][lane], hi = s[S::H + (Q - j)][lane];
        if ((j & 1) == 0) { u_ev[(j >> 1) - 1] = lo - hi; u2_ev[(j >> 1) - 1] = lo + hi; }
        else { u_od[j >> 1] = lo - hi; u2_od[j >> 1] = lo + hi; }
      }
      if constexpr ((E & 1) == 0) u2_ev[(E >> 1) - 1] = s[S::H + E][lane];
      else u2_od[E >> 1] = s[S::H + E][lane];
    } else if (warp == 2 || warp == 3) {
#pragma unroll
      for (int j = 0; j < Q; ++j) {
        const float v = s[S::H - j][lane];
        if ((j & 1) == 0) u_ev[j >> 1] = v;
        else u_od[j >> 1] = v;
      }
    } else {
#pragma unroll
      for (int j = 1; j <= Q; ++j) {
        const float v = s[S::N - j][lane];
        if ((j & 1) == 0) u_ev[(j >> 1) - 1] = v;
        else u_od[j >> 1] = v;
      }
    }
  }
  __syncthreads();

  // Now s is completely free to store scaled modes (for warps 2,3,4,5) while warps 0,1 also compute forward+Green!
  if (line < lines) {
    auto emit_s = [&](auto sg_tag) {
      constexpr int SG = decltype(sg_tag)::value;
      return [&](auto m_tag, float val) {
        constexpr int m = decltype(m_tag)::value;
        s[Sub<S, SG>::row_of(m)][lane] = val * __ldg(g + m * (Y::C + 1));
      };
    };
    if (warp == 0) {
      forward_range<S, 0, 0, Sub<S, 0>::num_primaries()>(u_ev, u_od, emit_s(Index<0>()));
      forward_range<S, 1, 0, Sub<S, 1>::num_primaries()>(u2_ev, u2_od, emit_s(Index<1>()));
    } else if (warp == 1) {
      forward_range<S, 2, 0, Sub<S, 2>::num_primaries()>(u_ev, u_od, emit_s(Index<2>()));
      forward_range<S, 3, 0, Sub<S, 3>::num_primaries()>(u2_ev, u2_od, emit_s(Index<3>()));
    } else if (warp == 2) {
      constexpr int HALF = Sub<S, 4>::num_primaries() / 2;
      forward_range<S, 4, 0, HALF>(u_ev, u_od, emit_s(Index<4>()));
    } else if (warp == 3) {
      constexpr int NP = Sub<S, 4>::num_primaries();
      forward_range<S, 4, NP / 2, NP>(u_ev, u_od, emit_s(Index<4>()));
    } else if (warp == 4) {
      constexpr int HALF = Sub<S, 5>::num_primaries() / 2;
      forward_range<S, 5, 0, HALF>(u_ev, u_od, emit_s(Index<5>()));
    } else {
      constexpr int NP = Sub<S, 5>::num_primaries();
      forward_range<S, 5, NP / 2, NP>(u_ev, u_od, emit_s(Index<5>()));
    }
  }
  __syncthreads();

  // Read scaled modes into registers for backward before overwriting s with folded results!
  constexpr int MAX_P = Sub<S, 4>::num_primaries();
  constexpr int MAX_PE = Sub<S, 0>::num_primaries() > Sub<S, 1>::num_primaries()
                             ? Sub<S, 0>::num_primaries()
                             : Sub<S, 1>::num_primaries();
  float vp0[MAX_P];
  float vp1[MAX_PE], vp2[MAX_PE], vp3[MAX_PE];
  if (line < lines) {
    auto read_s = [&](auto sg_tag) {
      constexpr int SG = decltype(sg_tag)::value;
      return [&](auto m_tag) {
        constexpr int m = decltype(m_tag)::value;
        return s[Sub<S, SG>::row_of(m)][lane];
      };
    };
    if (warp == 0) {
      load_bwd_primaries<S, 0, 0>(vp0, read_s(Index<0>()));
      load_bwd_primaries<S, 0, 1>(vp1, read_s(Index<0>()));
      load_bwd_primaries<S, 1, 0>(vp2, read_s(Index<1>()));
      load_bwd_primaries<S, 1, 1>(vp3, read_s(Index<1>()));
    } else if (warp == 1) {
      load_bwd_primaries<S, 2, 0>(vp0, read_s(Index<2>()));
      load_bwd_primaries<S, 2, 1>(vp1, read_s(Index<2>()));
      load_bwd_primaries<S, 3, 0>(vp2, read_s(Index<3>()));
      load_bwd_primaries<S, 3, 1>(vp3, read_s(Index<3>()));
    } else if (warp == 2) {
      load_bwd_primaries<S, 4, 0>(vp0, read_s(Index<4>()));
    } else if (warp == 3) {
      load_bwd_primaries<S, 4, 1>(vp0, read_s(Index<4>()));
    } else if (warp == 4) {
      load_bwd_primaries<S, 5, 0>(vp0, read_s(Index<5>()));
    } else {
      load_bwd_primaries<S, 5, 1>(vp0, read_s(Index<5>()));
    }
  }
  __syncthreads();

  // Stage 2 (backward): write folded results into s[slot][lane]
  if (line < lines) {
    if (warp == 0) {
      float a0[E + 1], a2[E];
      backward_parity<S, 0, 0>(vp0, [&](auto j_tag, float val) { a0[decltype(j_tag)::value] = val; });
      backward_parity<S, 0, 1>(vp1, [&](auto j_tag, float val) { a0[decltype(j_tag)::value] = val; });
      backward_parity<S, 1, 0>(vp2, [&](auto j_tag, float val) { a2[decltype(j_tag)::value] = val; });
      backward_parity<S, 1, 1>(vp3, [&](auto j_tag, float val) { a2[decltype(j_tag)::value] = val; });
#pragma unroll
      for (int j = 0; j < E; ++j) {
        s[j][lane] = a0[j] + a2[j];
        s[Q - j][lane] = a0[j] - a2[j];
      }
      s[E][lane] = a0[E];
    } else if (warp == 1) {
      float c0[E], c2[E + 1];
      backward_parity<S, 2, 0>(vp0, [&](auto j_tag, float val) { c0[decltype(j_tag)::value] = val; });
      backward_parity<S, 2, 1>(vp1, [&](auto j_tag, float val) { c0[decltype(j_tag)::value] = val; });
      backward_parity<S, 3, 0>(vp2, [&](auto j_tag, float val) { c2[decltype(j_tag)::value] = val; });
      backward_parity<S, 3, 1>(vp3, [&](auto j_tag, float val) { c2[decltype(j_tag)::value] = val; });
#pragma unroll
      for (int j = 1; j < E; ++j) {
        s[S::H + j][lane] = c2[j] + c0[j];
        s[S::H + (Q - j)][lane] = c2[j] - c0[j];
      }
      s[S::H + E][lane] = c2[E];
    } else if (warp == 2) {
      backward_parity<S, 4, 0>(vp0, [&](auto j_tag, float val) { s[S::H - decltype(j_tag)::value][lane] = val; });
    } else if (warp == 3) {
      backward_parity<S, 4, 1>(vp0, [&](auto j_tag, float val) { s[S::H - decltype(j_tag)::value][lane] = val; });
    } else if (warp == 4) {
      backward_parity<S, 5, 0>(vp0, [&](auto j_tag, float val) { s[S::N - decltype(j_tag)::value][lane] = val; });
    } else {
      backward_parity<S, 5, 1>(vp0, [&](auto j_tag, float val) { s[S::N - decltype(j_tag)::value][lane] = val; });
    }
  }
  __syncthreads();

  // Unfold in place using registers
#pragma unroll
  for (int i = 0; i < FSTEPS; ++i) {
    const int j = warp + 6 * i;
    if (j <= Q) {
      const bool low = j > 0, high = j < Q;
      ff[i] = unfold({s[j][lane], high ? s[S::H - j][lane] : 0.f,
                      low && high ? s[S::H + j][lane] : 0.f, low ? s[S::N - j][lane] : 0.f});
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < FSTEPS; ++i) {
    const int j = warp + 6 * i;
    if (j <= Q) {
      s[j][lane] = ff[i].a;
      if (j < Q) s[S::H - j][lane] = ff[i].b;
      if (j > 0 && j < Q) s[S::H + j][lane] = ff[i].c;
      if (j > 0) s[S::N - j][lane] = ff[i].d;
    }
  }
  __syncthreads();

  for (int l = warp; l < 32 && start + l < lines; l += 6)
    for (int r = lane; r < S::N; r += 32)
      out[(start + l) * S::N + r] = s[r][l];
}

#ifndef __CUDACC_RTC__
template <class S>
void convolve(const float *in, float *out, float *work, const float *green, cudaStream_t stream = 0) {
  constexpr int N = S::N, M = S::M;
  float *a = work, *b = work + size_t(M) * N * N;
  auto blocks = [](int lines) { return (lines + 31) / 32; };
  forward<S><<<blocks(N * N), 192, 0, stream>>>(in, a, N * N, N * N);
  forward<S><<<blocks(M * N), 192, 0, stream>>>(a, b, M * N, N);
  middle<S><<<blocks(M * M), 192, 0, stream>>>(b, b, green);
  backward<S><<<blocks(M * N), 192, 0, stream>>>(b, a, M * N, N);
  backward<S><<<blocks(N * N), 192, 0, stream>>>(a, out, N * N, N * N);
}
#endif
} // namespace hartley_fold3
