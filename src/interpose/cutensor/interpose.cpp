// Contractions of binary64 tensors by cuTENSOR 2 that are matrix products (flatten.h). cuTENSOR
// has kernels of its own, so these never reach cuBLAS. The program's descriptors and plans are
// created as ever; what they mean is remembered here, and only cutensorContract is replaced.
// Everything that is not understood goes to cuTENSOR. Its headers are not needed: the few
// functions are declared here, handles are pointers.
#include "interpose/cutensor/products.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <unordered_map>
namespace {
using namespace residuum::interpose;
using Status = int; // cutensorStatus_t
constexpr Status kSuccess = 0, kExecutionFailed = 13;
constexpr int kIdentity = 1; // CUTENSOR_OP_IDENTITY
struct Operation {
  Tensor A, B, C;
};
struct Known {
  std::mutex lock;
  std::unordered_map<const void *, Tensor> tensors; // without modes
  std::unordered_map<const void *, std::shared_ptr<const Operation>> operations, plans;
};
Known &known() { // never destroyed, like the state of the cuBLAS part
  static Known *k = new Known;
  return *k;
}
// The library that the program loaded, perhaps out of the global scope (a Python module).
void *symbol(const char *name, const char *version) {
  if (void *f = version ? dlvsym(RTLD_NEXT, name, version) : dlsym(RTLD_NEXT, name))
    return f;
  static void *const lib = dlopen("libcutensor.so.2", RTLD_LAZY | RTLD_NOLOAD);
  return !lib ? nullptr : version ? dlvsym(lib, name, version) : dlsym(lib, name);
}
template <class F> F real(const char *name, F, const char *version = "libcutensor.2.0.0") {
  if (void *f = symbol(name, version))
    return reinterpret_cast<F>(f);
  fprintf(stderr, "residuum_interpose: %s not found\n", name);
  abort();
}
bool computes_binary64(const void *descriptor) {
  static const void *const *const want = static_cast<const void *const *>(symbol("CUTENSOR_COMPUTE_DESC_64F", nullptr));
  return want && descriptor == *want;
}
// Host memory may run out; the program must not notice.
template <class F> void quietly(F f) {
  try {
    f();
  } catch (...) {
  }
}
} // namespace

#define REAL(name, ...)                                                                             \
  static const auto original = real(#name, &name, ##__VA_ARGS__)
extern "C" {
Status cutensorCreateTensorDescriptor(const void *handle, void **desc, uint32_t modes, const int64_t *extent,
                                      const int64_t *stride, cudaDataType_t type, uint32_t alignment) {
  REAL(cutensorCreateTensorDescriptor);
  const Status s = original(handle, desc, modes, extent, stride, type, alignment);
  if (s == kSuccess && active())
    quietly([&] {
      std::lock_guard guard(known().lock);
      known().tensors.erase(*desc);
      if (type != CUDA_R_64F)
        return;
      Tensor t;
      int64_t packed = 1;
      for (uint32_t i = 0; i < modes; ++i) {
        t.len.push_back(extent[i]), t.stride.push_back(stride ? stride[i] : packed);
        packed *= extent[i];
      }
      known().tensors[*desc] = std::move(t);
    });
  return s;
}
Status cutensorDestroyTensorDescriptor(void *desc) {
  REAL(cutensorDestroyTensorDescriptor);
  {
    std::lock_guard guard(known().lock);
    known().tensors.erase(desc);
  }
  return original(desc);
}
Status cutensorCreateContraction(const void *handle, void **desc, const void *descA, const int32_t *modeA, int opA,
                                 const void *descB, const int32_t *modeB, int opB, const void *descC,
                                 const int32_t *modeC, int opC, const void *descD, const int32_t *modeD,
                                 const void *compute) {
  REAL(cutensorCreateContraction);
  const Status s = original(handle, desc, descA, modeA, opA, descB, modeB, opB, descC, modeC, opC, descD, modeD, compute);
  if (s == kSuccess && active())
    quietly([&] {
      std::lock_guard guard(known().lock);
      known().operations.erase(*desc);
      const auto &t = known().tensors;
      const auto a = t.find(descA), b = t.find(descB), c = t.find(descC), d = t.find(descD);
      if (a == t.end() || b == t.end() || c == t.end() || d == t.end() || opA != kIdentity || opB != kIdentity ||
          opC != kIdentity || !computes_binary64(compute))
        return;
      auto o = std::make_shared<Operation>(Operation{a->second, b->second, c->second});
      o->A.mode.assign(modeA, modeA + o->A.len.size());
      o->B.mode.assign(modeB, modeB + o->B.len.size());
      o->C.mode.assign(modeC, modeC + o->C.len.size());
      if (d->second.len != o->C.len || d->second.stride != o->C.stride || !std::equal(o->C.mode.begin(), o->C.mode.end(), modeD))
        return; // the old and the new C are laid out differently
      known().operations[*desc] = std::move(o);
    });
  return s;
}
Status cutensorOperationDescriptorSetAttribute(const void *handle, void *desc, int attribute, const void *buf, size_t size) {
  REAL(cutensorOperationDescriptorSetAttribute);
  { // no attribute is understood here
    std::lock_guard guard(known().lock);
    known().operations.erase(desc);
  }
  return original(handle, desc, attribute, buf, size);
}
Status cutensorDestroyOperationDescriptor(void *desc) {
  REAL(cutensorDestroyOperationDescriptor);
  {
    std::lock_guard guard(known().lock);
    known().operations.erase(desc);
  }
  return original(desc);
}
Status cutensorCreatePlan(const void *handle, void **plan, const void *desc, const void *preference, uint64_t limit) {
  REAL(cutensorCreatePlan);
  const Status s = original(handle, plan, desc, preference, limit);
  if (s == kSuccess && active())
    quietly([&] {
      std::lock_guard guard(known().lock);
      known().plans.erase(*plan);
      if (const auto o = known().operations.find(desc); o != known().operations.end())
        known().plans[*plan] = o->second;
    });
  return s;
}
Status cutensorDestroyPlan(void *plan) {
  REAL(cutensorDestroyPlan);
  {
    std::lock_guard guard(known().lock);
    known().plans.erase(plan);
  }
  return original(plan);
}
Status cutensorContract(const void *handle, const void *plan, const void *alpha, const void *A, const void *B,
                        const void *beta, const void *C, void *D, void *workspace, uint64_t bytes, cudaStream_t stream) {
  REAL(cutensorContract);
  if (active() && alpha && A && B && beta && C == D && D) {
    Outcome done = Outcome::Refused;
    quietly([&] {
      std::shared_ptr<const Operation> o;
      {
        std::lock_guard guard(known().lock);
        if (const auto it = known().plans.find(plan); it != known().plans.end())
          o = it->second;
      }
      Product p;
      if (o && flatten(o->A, o->B, o->C, &p))
        done = multiply(const_cast<void *>(handle), stream, p, static_cast<const double *>(alpha),
                        static_cast<const double *>(A), static_cast<const double *>(B),
                        static_cast<const double *>(beta), static_cast<double *>(D));
      else
        not_a_product(o ? "not one matrix product" : "not binary64");
    });
    if (done != Outcome::Refused)
      return done == Outcome::Done ? kSuccess : kExecutionFailed;
  }
  return original(handle, plan, alpha, A, B, beta, C, D, workspace, bytes, stream);
}
Status cutensorDestroy(void *handle) {
  REAL(cutensorDestroy, "libcutensor.1.7.0");
  if (active())
    forget(handle);
  return original(handle);
}
}
