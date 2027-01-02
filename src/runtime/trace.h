#pragma once
// Stage times of one call from events recorded on its stream. Recording never
// blocks; resolve() waits for the events of this call only. Nor does it throw: a call that has
// begun to write C must not end for want of memory for its times. The stage is then missing.
#include <cuda_runtime.h>
#include <vector>
namespace residuum::runtime {
enum class Stage { Scan, Sync, Product, Encode, Modgemm, Crt, Native, Total, Count };
class CallTrace {
public:
  CallTrace() = default;
  CallTrace(const CallTrace &) = delete;
  CallTrace &operator=(const CallTrace &) = delete;
  ~CallTrace() {
    for (auto e : events_)
      cudaEventDestroy(e);
  }
  void reset(bool enabled) {
    enabled_ = enabled;
    used_ = 0;
    marks_.clear();
  }
  int begin(cudaStream_t s, Stage stage) noexcept {
    try {
      marks_.push_back({stage, nullptr, nullptr});
    } catch (...) {
      return -1;
    }
    marks_.back().a = record(s);
    return int(marks_.size()) - 1;
  }
  void end(cudaStream_t s, int mark) noexcept {
    if (mark >= 0)
      marks_[size_t(mark)].b = record(s);
  }
  // Milliseconds per stage. Stages that did not finish count as 0.
  bool resolve(float (&ms)[int(Stage::Count)]) {
    for (auto &x : ms)
      x = 0;
    for (auto &m : marks_) {
      float t = 0;
      if (!m.a || !m.b)
        continue;
      if (cudaEventSynchronize(m.b) || cudaEventElapsedTime(&t, m.a, m.b))
        return false;
      ms[int(m.stage)] += t;
    }
    return true;
  }

private:
  struct Mark {
    Stage stage;
    cudaEvent_t a, b;
  };
  cudaEvent_t record(cudaStream_t s) noexcept {
    if (!enabled_)
      return nullptr;
    if (used_ == events_.size()) {
      try {
        events_.push_back(nullptr);
      } catch (...) {
        return nullptr;
      }
      if (cudaEventCreate(&events_.back())) {
        events_.pop_back();
        return nullptr;
      }
    }
    cudaEvent_t e = events_[used_++];
    return cudaEventRecord(e, s) ? nullptr : e;
  }
  std::vector<cudaEvent_t> events_;
  std::vector<Mark> marks_;
  size_t used_ = 0;
  bool enabled_ = false;
};
} // namespace residuum::runtime
