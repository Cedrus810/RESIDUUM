// libresiduum_blas_lp64.so / libresiduum_blas_ilp64.so: LD_PRELOAD for programs that multiply
// binary64 matrices in host memory through CBLAS or Fortran BLAS (B-book Task 25,
// docs/host_blas.md). Does nothing unless RESIDUUM_HOST=1, and uses the GPU only for shapes
// that a measured data file says are faster there, transfers included.
//
// One source, compiled twice. The 64-bit build only defines names with a 64-bit suffix, so
// neither library can receive a call made with the other integer type.
//
// The product is computed in device memory and copied to C when it is complete. Whatever goes
// wrong before that copy leaves C untouched, and the original BLAS does the call.
#include "host_tuning.h"
#include "pipeline.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <functional>
#include <link.h>
#include <mutex>
#include <residuum/blas.h>
#include <string>
#include <unistd.h>
#include <vector>
#ifdef RESIDUUM_ILP64
using Int = int64_t;
#else
using Int = int;
#endif
namespace {
using residuum::host::HostTuning;
using Fortran = void (*)(const char *, const char *, const Int *, const Int *, const Int *,
                         const double *, const double *, const Int *, const double *, const Int *,
                         const double *, double *, const Int *, size_t, size_t);
using Cblas = void (*)(int, int, int, Int, Int, Int, double, const double *, Int, const double *,
                       Int, double, double *, Int);
constexpr int kRowMajor = 101, kColMajor = 102, kNoTrans = 111, kTrans = 112, kConjTrans = 113;

void *own_base() {
  static void *const base = [] {
    Dl_info i{};
    dladdr(reinterpret_cast<void *>(&own_base), &i);
    return i.dli_fbase;
  }();
  return base;
}
void *foreign(void *f) { // not one of our own functions
  Dl_info i{};
  return f && dladdr(f, &i) && i.dli_fbase != own_base() ? f : nullptr;
}
// The function the program would have called without the preload. RTLD_NEXT only sees the
// global scope; Python extensions bring their BLAS along in a local one, so all loaded
// libraries are asked after that.
void *original(const char *name) {
  if (const char *path = getenv("RESIDUUM_HOST_BLAS"); path && *path) {
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (void *f = h ? foreign(dlsym(h, name)) : nullptr)
      return f;
    fprintf(stderr, "residuum_blas: no %s in RESIDUUM_HOST_BLAS=%s\n", name, path);
    abort();
  }
  if (void *f = foreign(dlsym(RTLD_NEXT, name)))
    return f;
  std::vector<std::string> loaded;
  dl_iterate_phdr(
      [](dl_phdr_info *i, size_t, void *out) {
        if (i->dlpi_name && *i->dlpi_name)
          static_cast<std::vector<std::string> *>(out)->push_back(i->dlpi_name);
        return 0;
      },
      &loaded);
  for (const auto &path : loaded)
    if (void *h = dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD)) {
      void *f = foreign(dlsym(h, name));
      dlclose(h); // still loaded: the program holds it
      if (f)
        return f;
    }
  fprintf(stderr, "residuum_blas: the original %s was not found\n", name);
  abort(); // the program would have failed to start without the preload
}

bool flag(const char *name) {
  const char *v = getenv(name);
  return v && !strcmp(v, "1");
}
double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Times {
  double upload = 0, compute = 0, download = 0;
};
struct Call { // column major
  bool ta, tb;
  int64_t m, n, k;
  double alpha;
  const double *A;
  int64_t lda;
  const double *B;
  int64_t ldb;
  double beta;
  double *C;
  int64_t ldc;
};
struct State {
  const bool on = flag("RESIDUUM_HOST");
  const bool force = flag("RESIDUUM_HOST_FORCE"); // tests and measurements: no time model
  const char *const limit = getenv("RESIDUUM_WORKSPACE_MB");
  const pid_t pid = getpid(); // CUDA does not survive a fork
  FILE *const log = [] {
    const char *path = getenv("RESIDUUM_HOST_LOG");
    FILE *f = path && *path ? fopen(path, "a") : nullptr;
    if (f)
      setvbuf(f, nullptr, _IOLBF, 1 << 12);
    return f;
  }();
  std::mutex lock; // of everything below; one product at a time
  bool opened = false;
  const char *closed = nullptr; // why the GPU is out of the question
  HostTuning tuning;
  bool have_tuning = false;
  int device = 0;
  residuum_handle h = nullptr;
  cudaStream_t stream = nullptr;
  double *memory = nullptr;
  size_t capacity = 0;
  // RESIDUUM_HOST_PIPELINE=threads:columns, see on_gpu_in_blocks(). 0 = off.
  int copy_threads = 0;
  int64_t columns = 0;
  residuum::host::Lane *up = nullptr, *down = nullptr;
  std::vector<cudaEvent_t> events;
  State() {
    int t = 0;
    long long c = 0;
    if (const char *v = getenv("RESIDUUM_HOST_PIPELINE"); v && *v) {
      if (sscanf(v, "%d:%lld", &t, &c) == 2 && t >= 1 && t <= 64 && c >= 1)
        copy_threads = t, columns = c;
      else
        fprintf(stderr, "residuum_blas: RESIDUUM_HOST_PIPELINE=%s ignored, not threads:columns\n", v);
    }
  }
};
State &state() { // never destroyed: programs may multiply while they exit
  static State *s = new State;
  return *s;
}
// Set while a call is being handled: the original cblas_dgemm may call dgemm_.
thread_local bool inside = false;
struct Inside {
  const bool before = inside;
  Inside() { inside = true; }
  ~Inside() { inside = before; }
};
struct OnDevice { // the caller may use CUDA as well
  int before = -1;
  bool ok;
  explicit OnDevice(int device) {
    ok = !cudaGetDevice(&before) && (before == device || !cudaSetDevice(device));
  }
  ~OnDevice() {
    int now;
    if (before >= 0 && !cudaGetDevice(&now) && now != before)
      cudaSetDevice(before);
  }
};

// Reads the data file, without touching the GPU: a program whose products are all small never
// pays for CUDA. Lock held.
void read_tuning(State &g, void *blas) {
  static bool done = false;
  if (done)
    return;
  done = true;
  const char *path = getenv("RESIDUUM_HOST_TUNING");
  if (!path || !*path)
    return;
  const residuum::host::Fingerprint here = residuum::host::fingerprint(blas);
  std::string why;
  if (residuum::host::load(path, &g.tuning))
    why = "it cannot be read or is malformed";
  else if (g.tuning.where.cpu != here.cpu)
    why = "measured on the CPU " + g.tuning.where.cpu;
  else if (g.tuning.where.threads != here.threads)
    why = "measured with " + std::to_string(g.tuning.where.threads) + " BLAS threads, here " +
          std::to_string(here.threads);
  else if (g.tuning.where.blas != here.blas)
    why = "measured with the BLAS " + g.tuning.where.blas + ", here " + here.blas;
  g.have_tuning = why.empty();
  if (!g.have_tuning)
    fprintf(stderr, "residuum_blas: RESIDUUM_HOST_TUNING ignored: %s\n", why.c_str());
}
// The GPU side, at the first product that should go there. Lock held, device current.
const char *open_gpu(State &g, void *blas) {
  cudaDeviceProp gpu;
  int v[3];
  residuum_get_version(v, v + 1, v + 2);
  const std::string version =
      std::to_string(v[0]) + "." + std::to_string(v[1]) + "." + std::to_string(v[2]);
  if (cudaGetDeviceProperties(&gpu, g.device))
    return "no GPU";
  if (!g.force && (g.tuning.device != gpu.name || g.tuning.version != version)) {
    fprintf(stderr, "residuum_blas: RESIDUUM_HOST_TUNING ignored: measured on %s with version %s\n",
            g.tuning.device.c_str(), g.tuning.version.c_str());
    return "data file of another GPU or version";
  }
  if (residuum_create(&g.h, g.device) != RESIDUUM_STATUS_SUCCESS || cudaStreamCreate(&g.stream))
    return "no residuum handle";
  residuum_contract c = RESIDUUM_CONTRACT_INIT;
  c.accuracy = RESIDUUM_ACCURACY_NATIVE_COMPAT;
  if (const char *acc = getenv("RESIDUUM_ACCURACY"); acc && *acc) {
    if (!strcmp(acc, "compat"))
      c.accuracy = RESIDUUM_ACCURACY_NATIVE_COMPAT;
    else if (!strcmp(acc, "level"))
      c.accuracy = RESIDUUM_ACCURACY_NATIVE_LEVEL;
    else
      fprintf(stderr, "residuum_blas: RESIDUUM_ACCURACY ignored: %s\n", acc);
  }
  c.allow_native_fallback = 0; // the CPU does what cannot be proved
  if (g.limit)
    c.workspace_limit = size_t(strtoull(g.limit, nullptr, 10)) << 20;
  if (residuum_set_contract(g.h, &c) != RESIDUUM_STATUS_SUCCESS ||
      residuum_set_stream(g.h, g.stream) != RESIDUUM_STATUS_SUCCESS)
    return "no residuum handle";
  if (g.log) { // what tools/autotune/fit_host.py needs to know
    const auto f = residuum::host::fingerprint(blas);
    fprintf(g.log, "{\"device\":\"%s\",\"version\":\"%s\",\"cpu\":\"%s\",\"threads\":%d,\"blas\":\"%s\"}\n",
            gpu.name, version.c_str(), f.cpu.c_str(), f.threads, f.blas.c_str());
  }
  return nullptr;
}
bool copy(cudaStream_t s, double *to, int64_t ld_to, const double *from, int64_t ld_from,
          int64_t rows, int64_t cols, cudaMemcpyKind kind) {
  if (ld_to == rows && ld_from == rows)
    return !cudaMemcpyAsync(to, from, size_t(rows * cols) * 8, kind, s);
  return !cudaMemcpy2DAsync(to, size_t(ld_to) * 8, from, size_t(ld_from) * 8, size_t(rows) * 8,
                            size_t(cols), kind, s);
}
// C in blocks of columns, one after the other: while one is multiplied, the operands of the next
// are on their way to the GPU and the last result on its way back. Each block is proved on its
// own; those that are refused are computed by the original BLAS, `part`. Their C has not been
// touched. Null: done. Otherwise no block was computed and C is unchanged. Lock held, device
// current, memory allocated, *used = false if this way does not apply.
const char *on_gpu_in_blocks(State &g, const Call &c, double *A, double *B, double *C,
                             const std::function<void(const Call &)> &part, int *moduli, int *count,
                             bool *used) {
  using residuum::host::Lane;
  *used = false;
  if (!g.copy_threads)
    return nullptr;
  const int64_t nb = g.columns, ra = c.ta ? c.k : c.m, ca = c.ta ? c.m : c.k;
  const int blocks = int(std::min<int64_t>((c.n + nb - 1) / nb, 1 << 20));
  if (blocks < 2 || int64_t(blocks) * nb < c.n || !Lane::fits(ra) || !Lane::fits(c.m) ||
      !Lane::fits(std::max(nb, c.k)))
    return nullptr;
  if (!g.up)
    g.up = Lane::open(g.copy_threads);
  if (g.up && !g.down)
    g.down = Lane::open(g.copy_threads);
  while (g.up && g.down && int(g.events.size()) < 2 * blocks) {
    cudaEvent_t e;
    if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming))
      break;
    g.events.push_back(e);
  }
  if (!g.up || !g.down || int(g.events.size()) < 2 * blocks) {
    g.copy_threads = 0; // not again
    return nullptr;
  }
  *used = true;
  struct Block {
    Call c;
    double *B, *C; // on the device, without padding
    bool uploaded = false, computed = false, done = false, touched = false;
  };
  std::vector<Block> all;
  for (int j = 0; j < blocks; ++j) {
    const int64_t j0 = j * nb;
    Call x = c;
    x.n = std::min(nb, c.n - j0), x.B += c.tb ? j0 : j0 * c.ldb, x.C += j0 * c.ldc;
    all.push_back({x, B + j0 * c.k, C + j0 * c.m});
  }
  cudaEvent_t *const arrived = g.events.data(), *const ready = arrived + blocks;
  std::mutex m;
  std::condition_variable moved;
  int uploaded = 0, computed = 0; // blocks that went through this stage, with or without success
  const auto pass = [&](int &stage) {
    {
      std::lock_guard l(m);
      ++stage;
    }
    moved.notify_all();
  };
  const auto wait_for = [&](const int &stage, int j) {
    std::unique_lock l(m);
    moved.wait(l, [&] { return stage > j; });
  };
  const auto upload = [&] {
    bool ok = !cudaSetDevice(g.device) && g.up->up(A, c.A, c.lda, ra, ca);
    for (int j = 0; j < blocks; ++j) {
      Block &b = all[size_t(j)];
      const Call &x = b.c;
      ok = ok && g.up->up(b.B, x.B, x.ldb, x.tb ? x.n : x.k, x.tb ? x.k : x.n) &&
           (x.beta == 0 || g.up->up(b.C, x.C, x.ldc, x.m, x.n)) && !cudaEventRecord(arrived[j], g.up->stream);
      b.uploaded = ok;
      pass(uploaded);
    }
  };
  const auto download = [&] {
    const bool ok = !cudaSetDevice(g.device);
    for (int j = 0; j < blocks; ++j) {
      wait_for(computed, j);
      Block &b = all[size_t(j)];
      // The product has to be complete before anything is written to C.
      b.done = ok && b.computed && !cudaEventSynchronize(ready[j]) &&
               g.down->down(b.c.C, b.c.ldc, b.C, b.c.m, b.c.n, &b.touched);
    }
  };
  std::thread down, up;
  try {
    down = std::thread(download);
    up = std::thread(upload);
  } catch (...) { // no thread: let the first one run through without work
    if (down.joinable()) {
      for (int j = 0; j < blocks; ++j)
        pass(computed);
      down.join();
    }
    return "no threads";
  }
  const char *why = "upload failed";
  for (int j = 0; j < blocks; ++j) {
    wait_for(uploaded, j);
    Block &b = all[size_t(j)];
    const Call &x = b.c;
    if (b.uploaded && !cudaStreamWaitEvent(g.stream, arrived[j])) {
      const residuum_status s = residuum_dgemm(
          g.h, x.ta ? RESIDUUM_OP_T : RESIDUUM_OP_N, x.tb ? RESIDUUM_OP_T : RESIDUUM_OP_N, x.m, x.n, x.k,
          &x.alpha, A, ra, b.B, x.tb ? x.n : x.k, &x.beta, b.C, x.m);
      b.computed = s == RESIDUUM_STATUS_SUCCESS && !cudaEventRecord(ready[j], g.stream);
      residuum_plan_info i;
      i.struct_size = sizeof i;
      if (b.computed && residuum_get_plan_info(g.h, &i) == RESIDUUM_STATUS_SUCCESS)
        *moduli = std::max(*moduli, int(i.moduli));
      if (s != RESIDUUM_STATUS_SUCCESS)
        why = residuum_status_string(s);
      if (s == RESIDUUM_STATUS_ARCH_MISMATCH)
        why = g.closed = "GPU not supported";
    }
    pass(computed);
  }
  up.join(), down.join();
  cudaStreamSynchronize(g.up->stream), cudaStreamSynchronize(g.stream), cudaStreamSynchronize(g.down->stream);
  *count = int(std::count_if(all.begin(), all.end(), [](const Block &b) { return b.done; }));
  for (const Block &b : all)
    if (!b.done && b.touched && c.beta != 0) { // see on_gpu()
      fprintf(stderr, "residuum_blas: the GPU failed while C was being written\n");
      abort();
    }
  if (!*count)
    return why;
  for (const Block &b : all)
    if (!b.done)
      part(b.c);
  return nullptr;
}
// Null: done, C is written. Otherwise why not, and C is unchanged.
const char *on_gpu(const Call &c, void *blas, const std::function<void(const Call &)> &part, Times *t,
                   int *moduli, int *blocks) {
  State &g = state();
  if (getpid() != g.pid)
    return "forked process";
  const int64_t ra = c.ta ? c.k : c.m, ca = c.ta ? c.m : c.k, rb = c.tb ? c.n : c.k,
                cb = c.tb ? c.k : c.n;
  // Errors and empty products: the messages and semantics of the original.
  if (c.m <= 0 || c.n <= 0 || c.k <= 0 || !c.A || !c.B || !c.C || c.lda < ra || c.ldb < rb ||
      c.ldc < c.m)
    return "arguments";
  if (c.alpha == 0)
    return "alpha = 0";
  std::lock_guard guard(g.lock);
  if (g.closed)
    return g.closed;
  if (!g.force) {
    read_tuning(g, blas);
    if (!g.have_tuning)
      return "no data file";
    if (!residuum::host::gpu_is_faster(g.tuning, c.m, c.n, c.k, c.beta != 0))
      return "CPU is faster";
  }
  OnDevice here(g.device);
  if (!here.ok)
    return g.closed = "no GPU";
  if (!g.opened) {
    g.opened = true;
    if (const char *why = open_gpu(g, blas))
      return g.closed = why;
  }
  const double start = now_ms();
  const size_t a = size_t(ra * ca), b = size_t(rb * cb), all = a + b + size_t(c.m * c.n);
  if (all > g.capacity) {
    cudaFree(g.memory);
    g.memory = nullptr, g.capacity = 0;
    if (cudaMalloc(&g.memory, all * 8)) {
      g.memory = nullptr;
      return "device memory";
    }
    g.capacity = all;
  }
  double *A = g.memory, *B = A + a, *C = B + b;
  bool in_blocks;
  const char *const no = on_gpu_in_blocks(g, c, A, B, C, part, moduli, blocks, &in_blocks);
  if (in_blocks) {
    t->compute = now_ms() - start; // the stages overlap
    return no;
  }
  bool ok = copy(g.stream, A, ra, c.A, c.lda, ra, ca, cudaMemcpyHostToDevice) &&
            copy(g.stream, B, rb, c.B, c.ldb, rb, cb, cudaMemcpyHostToDevice) &&
            (c.beta == 0 || copy(g.stream, C, c.m, c.C, c.ldc, c.m, c.n, cudaMemcpyHostToDevice));
  if (cudaStreamSynchronize(g.stream) || !ok)
    return "upload failed";
  const double uploaded = now_ms();
  const residuum_status s = residuum_dgemm(
      g.h, c.ta ? RESIDUUM_OP_T : RESIDUUM_OP_N, c.tb ? RESIDUUM_OP_T : RESIDUUM_OP_N, c.m, c.n,
      c.k, &c.alpha, A, ra, B, rb, &c.beta, C, c.m);
  if (s != RESIDUUM_STATUS_SUCCESS) {
    cudaStreamSynchronize(g.stream);
    if (s == RESIDUUM_STATUS_ARCH_MISMATCH)
      return g.closed = "GPU not supported";
    return residuum_status_string(s);
  }
  if (cudaStreamSynchronize(g.stream))
    return "execution failed";
  const double computed = now_ms();
  if (!copy(g.stream, c.C, c.ldc, C, c.m, c.m, c.n, cudaMemcpyDeviceToHost) ||
      cudaStreamSynchronize(g.stream)) {
    // A part of C may be new. With beta = 0 the old values do not matter; otherwise they
    // are lost, BLAS has no way to say so, and a wrong result must not pass as a right one.
    if (c.beta == 0)
      return "download failed";
    fprintf(stderr, "residuum_blas: the GPU failed while C was being written\n");
    abort();
  }
  *t = {uploaded - start, computed - uploaded, now_ms() - computed};
  residuum_plan_info i;
  i.struct_size = sizeof i;
  if (residuum_get_plan_info(g.h, &i) == RESIDUUM_STATUS_SUCCESS)
    *moduli = i.moduli;
  return nullptr;
}
// known: the arguments could be translated into c.
// part: the original for a part of the call, column major.
template <class F>
void dispatch(const Call &c, bool known, void *blas, F &&forward,
              const std::function<void(const Call &)> &part) {
  if (inside || !state().on)
    return forward();
  Inside mark;
  Times t;
  int moduli = 0, blocks = 0;
  const char *why = "arguments";
  const double start = now_ms();
  if (known)
    why = on_gpu(c, blas, part, &t, &moduli, &blocks);
  const double asked = now_ms();
  if (why)
    forward();
  if (FILE *f = state().log)
    fprintf(f,
            "{\"m\":%lld,\"n\":%lld,\"k\":%lld,\"beta\":%d,\"path\":\"%s\",\"why\":\"%s\",\"moduli\":%d,\"blocks\":%d,"
            "\"ms\":{\"upload\":%.4f,\"compute\":%.4f,\"download\":%.4f,\"refused\":%.4f,\"total\":%.4f}}\n",
            (long long)c.m, (long long)c.n, (long long)c.k, c.beta != 0, why ? "cpu" : "gpu",
            why ? why : "", moduli, blocks, t.upload, t.compute, t.download, why ? asked - start : 0.,
            now_ms() - start);
}
bool fortran_op(const char *t, bool *out) {
  const char x = t ? *t : 0;
  *out = x == 'T' || x == 't' || x == 'C' || x == 'c';
  return *out || x == 'N' || x == 'n';
}
bool cblas_op(int t, bool *out) {
  *out = t == kTrans || t == kConjTrans;
  return *out || t == kNoTrans;
}
void fortran(Fortran f, const char *ta, const char *tb, const Int *m, const Int *n, const Int *k,
             const double *alpha, const double *A, const Int *lda, const double *B, const Int *ldb,
             const double *beta, double *C, const Int *ldc) {
  Call c{};
  const bool known = m && n && k && alpha && lda && ldb && beta && ldc && fortran_op(ta, &c.ta) &&
                     fortran_op(tb, &c.tb);
  if (known)
    c = {c.ta, c.tb, *m, *n, *k, *alpha, A, *lda, B, *ldb, *beta, C, *ldc};
  dispatch(c, known, reinterpret_cast<void *>(f),
           [&] { f(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, 1, 1); },
           [&](const Call &x) { // no wider than the call it comes from
             const Int width = Int(x.n);
             f(ta, tb, m, &width, k, alpha, A, lda, x.B, ldb, beta, x.C, ldc, 1, 1);
           });
}
void cblas(Cblas f, int order, int ta, int tb, Int m, Int n, Int k, double alpha, const double *A,
           Int lda, const double *B, Int ldb, double beta, double *C, Int ldc) {
  bool x = false, y = false;
  const bool known =
      cblas_op(ta, &x) && cblas_op(tb, &y) && (order == kRowMajor || order == kColMajor);
  // Row major: C^T = op(B)^T op(A)^T, and a row-major matrix is its transpose column by column.
  const Call c = order == kRowMajor
                     ? Call{y, x, n, m, k, alpha, B, ldb, A, lda, beta, C, ldc}
                     : Call{x, y, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc};
  dispatch(c, known, reinterpret_cast<void *>(f),
           [&] { f(order, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc); },
           [&](const Call &p) {
             f(kColMajor, p.ta ? kTrans : kNoTrans, p.tb ? kTrans : kNoTrans, Int(p.m), Int(p.n), Int(p.k),
               p.alpha, p.A, Int(p.lda), p.B, Int(p.ldb), p.beta, p.C, Int(p.ldc));
           });
}
} // namespace

// gfortran passes the lengths of the character arguments as well; nobody reads them.
#define FORTRAN(name)                                                                              \
  void name(const char *ta, const char *tb, const Int *m, const Int *n, const Int *k,              \
            const double *alpha, const double *A, const Int *lda, const double *B, const Int *ldb, \
            const double *beta, double *C, const Int *ldc) {                                       \
    static const auto f = reinterpret_cast<Fortran>(original(#name));                              \
    fortran(f, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);                              \
  }
#define CBLAS(name)                                                                                \
  void name(int order, int ta, int tb, Int m, Int n, Int k, double alpha, const double *A, Int lda, \
            const double *B, Int ldb, double beta, double *C, Int ldc) {                           \
    static const auto f = reinterpret_cast<Cblas>(original(#name));                                \
    cblas(f, order, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);                         \
  }
#pragma GCC visibility push(default)
extern "C" {
#ifdef RESIDUUM_ILP64
FORTRAN(dgemm_64_)
CBLAS(cblas_dgemm_64)  // reference BLAS
CBLAS(cblas_dgemm64_)  // OpenBLAS with the suffix 64_
FORTRAN(scipy_dgemm_64_)
CBLAS(scipy_cblas_dgemm64_) // the OpenBLAS inside the wheels of numpy
#else
FORTRAN(dgemm_)
CBLAS(cblas_dgemm)
FORTRAN(scipy_dgemm_)
CBLAS(scipy_cblas_dgemm)
#endif
}
#pragma GCC visibility pop
