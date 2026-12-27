// Our own routines alone, for comparing two versions of the library: the same source is
// compiled against each and the programs run in turn (experiments/2026-12-23_checklist/run.sh).
//   bench_versions KIND N [heat seconds] [distribution]
// KIND: dgemm (also with the fixed basis s = 16, without a contract), zgemm, prepared (both
// operands, second and later calls), batched (N x N x N, uniform, members without gaps).
// One line per case: kind,dist,n,s,note,ms median,p10,p90,scan,sync,bound,encode,modgemm,crt
#include "../common/matrices.h"
#include "../common/protocol.h"
#include "kernels/sm120/int8_gemm/modgemm_tma.cuh"
#include "runtime/runtime.h"
#include <algorithm>
#include <cstring>
using namespace residuum;
using runtime::Stage;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int rc_ = int(x)) {                                                    \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
int main(int argc, char **argv) {
  if (argc < 3)
    return fprintf(stderr, "bench_versions KIND N [heat seconds] [distribution]\n"), 2;
  const std::string kind = argv[1];
  const int64_t n = atoll(argv[2]);
  const protocol::Heater heater(argc > 3 ? atof(argv[3]) : 0);
  const int only = argc > 4 ? atoi(argv[4]) : -1;
  const bool z = kind == "zgemm", batched = kind == "batched";
  const int64_t members = !batched ? 1 : n <= 128 ? 1000 : n <= 512 ? 64 : 16;
#ifdef PROBE_GROUP // the version without this switch has no such variable
  if (const char *g = getenv("PROBE_GROUP"))
    sm120::tma::forced_group = atoi(g);
#endif
  const size_t numbers = size_t(n * n * members) * (z ? 2 : 1), bytes = numbers * 8;
  std::vector<double> host[4][2];
  for (int d = 0; d < 4; ++d)
    for (int side = 0; side < 2; ++side) {
      if ((only >= 0 && d != only) || (batched && d))
        continue;
      auto &x = host[d][side];
      if (batched || z) {
        const int64_t part = batched ? n * n * members : n * n;
        const int64_t edge = z ? n : int64_t(std::ceil(std::sqrt(double(part))));
        std::vector<double> t(size_t(edge * edge));
        x.resize(numbers);
        for (int p = 0; p < (z ? 2 : 1); ++p) {
          fill(t, edge, d, 4 * d + 2 * side + p + 1);
          for (size_t e = 0; e < size_t(part); ++e)
            x[z ? 2 * e + size_t(p) : e] = t[e];
        }
      } else {
        x.resize(numbers);
        fill(x, n, d, 2 * d + side + 1);
      }
    }
  if (!protocol::heat(heater))
    return fprintf(stderr, "heating failed\n"), 1;
  double *A, *B, *C;
  for (auto *x : {&A, &B, &C})
    OK(cudaMalloc(x, bytes));
  cudaEvent_t e0, e1;
  OK(cudaEventCreate(&e0));
  OK(cudaEventCreate(&e1));
  for (int d = 0; d < 4; ++d) {
    if (host[d][0].empty())
      continue;
    OK(cudaMemcpy(A, host[d][0].data(), bytes, cudaMemcpyHostToDevice));
    OK(cudaMemcpy(B, host[d][1].data(), bytes, cudaMemcpyHostToDevice));
    // stages(ms) after each timed call: medians per stage
    const auto measure = [&](const char *name, const std::function<int()> &call,
                             const std::function<int(float (&)[int(Stage::Count)])> &stages,
                             const std::function<std::string()> &note) {
      std::vector<float> each[int(Stage::Count)];
      auto ms = protocol::on_warm_gpu(heater, [&] {
        std::vector<float> v;
        for (auto &x : each)
          x.clear();
        for (int r = -2; r < 20; ++r) {
          float t = 0, part[int(Stage::Count)]{};
          OK(cudaEventRecord(e0));
          OK(call());
          OK(cudaEventRecord(e1));
          OK(cudaEventSynchronize(e1));
          OK(cudaEventElapsedTime(&t, e0, e1));
          OK(stages(part));
          if (r < 0)
            continue;
          v.push_back(t);
          for (int i = 0; i < int(Stage::Count); ++i)
            each[i].push_back(part[i]);
        }
        return v;
      });
      std::sort(ms.begin(), ms.end());
      printf("%s,%s,%lld,%s,%.4f,%.4f,%.4f", name, kDist[d], (long long)n, note().c_str(),
             (ms[9] + ms[10]) / 2, ms[2], ms[17]);
      for (Stage s : {Stage::Scan, Stage::Sync, Stage::Product, Stage::Encode, Stage::Modgemm, Stage::Crt}) {
        auto &x = each[int(s)];
        std::sort(x.begin(), x.end());
        printf(",%.4f", (x[9] + x[10]) / 2);
      }
      printf("\n");
      fflush(stdout);
    };
    runtime::Handle *h;
    OK(runtime::create(&h));
    const auto stages = [&](float (&ms)[int(Stage::Count)]) {
      runtime::Diagnostics g;
      if (int rc = runtime::diagnostics(h, &g))
        return rc;
      std::copy(std::begin(g.ms), std::end(g.ms), std::begin(ms));
      return 0;
    };
    const auto note = [&] {
      dispatch::KernelPlan p{};
      runtime::plan_info(h, &p);
      char t[160];
      snprintf(t, sizeof t, "%d,%s%s%s group=%d outliers=%d repaired=%lld", p.basis_s,
               p.scheme == dispatch::Scheme::Native ? "native" : "", p.gaussian ? "2M" : "",
               p.strassen ? "strassen" : "", p.modulus_group, p.outliers, (long long)p.repaired);
      return std::string(t);
    };
    if (z) {
      measure("zgemm", [&] {
        return runtime::zgemm(h, nullptr, {}, {'N', 'N', n, n, n, {1, 0}, A, n, B, n, {0, 0}, C, n});
      }, stages, note);
    } else if (batched) {
      for (const char *op : {"NN", "TN"})
        measure(op[0] == 'N' ? "batched NN" : "batched TN", [&] {
          return runtime::dgemm_batched(h, nullptr, {}, {op[0], op[1], n, n, n, 1, {A, n * n}, n, {B, n * n}, n,
                                                         0, {C, n * n}, n, members});
        }, stages, note);
    } else if (kind == "prepared") {
      runtime::Prepared *pa, *pb;
      const int rc = runtime::prepare(h, nullptr, {}, runtime::Role::A, 'N', n, n, A, n, &pa);
      if (rc == int(blas::M1Status::PlanRejected)) { // too wide a range without an outlier split
        OK(runtime::destroy(h));
        continue;
      }
      OK(rc);
      OK(runtime::prepare(h, nullptr, {}, runtime::Role::B, 'N', n, n, B, n, &pb));
      runtime::Options o;
      o.a = pa, o.b = pb;
      measure("prepared", [&] {
        return runtime::dgemm(h, nullptr, {}, 'N', 'N', n, n, n, 1, nullptr, 0, nullptr, 0, 0, C, n, o);
      }, stages, note);
      OK(runtime::release(pa));
      OK(runtime::release(pb));
    } else {
      measure("dgemm", [&] {
        return runtime::dgemm(h, nullptr, {}, 'N', 'N', n, n, n, 1, A, n, B, n, 0, C, n);
      }, stages, note);
      if (d == 0 && n <= 8192) {
        blas::M1Workspace ws;
        runtime::CallTrace trace;
        blas::DgemmPlan plan;
        plan.s = 16, plan.trace = &trace;
        measure("dgemm fixed s=16", [&] {
          return blas::dgemm(nullptr, plan, 'N', 'N', n, n, n, 1, A, n, B, n, 0, C, n, nullptr, &ws);
        }, [&](float (&ms)[int(Stage::Count)]) { return trace.resolve(ms) ? 0 : 1; },
                [] { return std::string("16,no contract"); });
      }
    }
    OK(runtime::destroy(h));
  }
}
