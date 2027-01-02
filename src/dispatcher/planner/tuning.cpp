#include "dispatcher/planner/tuning.h"
#include <charconv>
#include <cmath>
#include <fstream>
namespace residuum::dispatch {
namespace {
// Exactly n nonnegative finite numbers separated by single blanks.
bool numbers(const std::string &s, double *x, int n) {
  const char *p = s.data(), *end = p + s.size();
  for (int i = 0; i < n; ++i) {
    if (i && (p == end || *p++ != ' '))
      return false;
    const auto [next, error] = std::from_chars(p, end, x[i]);
    if (error != std::errc{} || !std::isfinite(x[i]) || x[i] < 0)
      return false;
    p = next;
  }
  return p == end;
}
} // namespace
int tuning_load(const char *path, Tuning *out) {
  std::ifstream in(path);
  if (!in)
    return 1;
  Tuning t{};
  int seen = 0;
  std::string line;
  if (!std::getline(in, line) || line != "residuum-tuning 1")
    return 2;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    const size_t cut = line.find(' ');
    if (cut == std::string::npos)
      return 2;
    const std::string key = line.substr(0, cut), value = line.substr(cut + 1);
    if (key == "device")
      t.device = value, seen |= 1;
    else if (key == "version")
      t.version = value, seen |= 2;
    else if (key == "ours_ms" && numbers(value, t.ours, 3))
      seen |= 4;
    else if (key == "native_ms" && numbers(value, t.native, 2))
      seen |= 8;
    else
      return 2;
  }
  if (seen != 15)
    return 2;
  *out = t;
  return 0;
}
bool small_problem(const Tuning &t, const ProblemDesc &d, const Contract &c, int64_t batch) {
  if (proved(c).accuracy != Accuracy::NativeCompat)
    return false;
  const double m = double(d.m), n = double(d.n), k = double(d.k), b = double(batch);
  return t.native[0] + t.native[1] * b * m * n * k <
         t.ours[0] + t.ours[1] * b * (m + n) * k + t.ours[2] * b * m * n;
}
int64_t scaled_panels_worth(const Tuning &t, const ProblemDesc &d) {
  const double m = double(d.m), n = double(d.n), k = double(d.k);
  const double left = t.native[0] + t.native[1] * m * n * k - t.ours[1] * (m + n) * k,
               each = t.ours[0] + t.ours[2] * m * n;
  // One call less: the attempt in one piece, which has failed by then.
  return left <= each ? 0 : left >= each * 1e6 ? 1000000 : int64_t(left / each) - 1;
}
} // namespace residuum::dispatch
