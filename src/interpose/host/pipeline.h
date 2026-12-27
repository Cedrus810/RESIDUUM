#pragma once
// Copies between pageable host memory and the GPU through page-locked buffers, with several CPU
// threads, so that both directions and the GPU can work at the same time (docs/host_blas.md).
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
namespace residuum::host {
// A few threads that run the same function with their numbers. Never destroyed.
class Team {
public:
  explicit Team(int size) : size_(size) {
    for (int i = 1; i < size; ++i)
      std::thread([this, i] { work(i); }).detach();
  }
  int size() const { return size_; }
  void run(const std::function<void(int)> &f) { // one caller at a time
    {
      std::lock_guard l(m_);
      f_ = &f, left_ = size_ - 1, ++round_;
    }
    start_.notify_all();
    f(0);
    std::unique_lock l(m_);
    done_.wait(l, [this] { return !left_; });
  }

private:
  void work(int i) {
    for (uint64_t seen = 0;;) {
      const std::function<void(int)> *f;
      {
        std::unique_lock l(m_);
        start_.wait(l, [&] { return round_ != seen; });
        seen = round_, f = f_;
      }
      (*f)(i);
      std::lock_guard l(m_);
      if (!--left_)
        done_.notify_one();
    }
  }
  const int size_;
  std::mutex m_;
  std::condition_variable start_, done_;
  const std::function<void(int)> *f_ = nullptr;
  int left_ = 0;
  uint64_t round_ = 0;
};

// One direction: a stream and a ring of buffers. Used by one thread at a time.
class Lane {
public:
  static constexpr size_t kPiece = size_t(16) << 20; // bytes of a buffer
  static constexpr int kBuffers = 3;
  // Null if something is missing. Never destroyed, like the state that owns it.
  static Lane *open(int threads) {
    auto *l = new Lane(threads);
    bool ok = !cudaStreamCreate(&l->stream);
    for (int i = 0; i < kBuffers; ++i)
      ok = ok && !cudaMallocHost(&l->buffer_[i], kPiece) &&
           !cudaEventCreateWithFlags(&l->event_[i], cudaEventDisableTiming);
    return ok ? l : nullptr;
  }
  // A column must fit into a buffer.
  static bool fits(int64_t rows) { return size_t(rows) <= kPiece / 8; }
  // rows x cols from host memory to device memory without padding. The host memory is free
  // again on return; the last copies are still under way on `stream`.
  bool up(double *to, const double *from, int64_t ld, int64_t rows, int64_t cols) {
    const int64_t each = columns(rows);
    for (int64_t c = 0; c < cols; c += each) {
      const int64_t n = std::min(each, cols - c);
      const int i = next();
      if (cudaEventSynchronize(event_[i]))
        return false;
      copy(buffer_[i], rows, from + c * ld, ld, rows, n);
      if (cudaMemcpyAsync(to + c * rows, buffer_[i], size_t(rows * n) * 8, cudaMemcpyHostToDevice, stream) ||
          cudaEventRecord(event_[i], stream))
        return false;
    }
    return true;
  }
  // The other way; everything is in host memory on return. *touched: some of it was written.
  bool down(double *to, int64_t ld, const double *from, int64_t rows, int64_t cols, bool *touched) {
    struct Piece {
      int64_t c, n;
      int buffer;
    };
    std::vector<Piece> open; // in order
    const int64_t each = columns(rows);
    const auto finish = [&] {
      const Piece p = open.front();
      open.erase(open.begin());
      if (cudaEventSynchronize(event_[p.buffer]))
        return false;
      *touched = true;
      copy(to + p.c * ld, ld, buffer_[p.buffer], rows, rows, p.n);
      return true;
    };
    for (int64_t c = 0; c < cols; c += each) {
      if (int(open.size()) == kBuffers && !finish())
        return false;
      const Piece p{c, std::min(each, cols - c), next()};
      if (cudaMemcpyAsync(buffer_[p.buffer], from + c * rows, size_t(rows * p.n) * 8, cudaMemcpyDeviceToHost,
                          stream) ||
          cudaEventRecord(event_[p.buffer], stream))
        return false;
      open.push_back(p);
    }
    while (!open.empty())
      if (!finish())
        return false;
    return true;
  }
  cudaStream_t stream = nullptr;

private:
  explicit Lane(int threads) : team_(threads) {}
  static int64_t columns(int64_t rows) { return int64_t(kPiece / 8) / rows; }
  int next() { return at_ = (at_ + 1) % kBuffers; }
  void copy(double *to, int64_t ld_to, const double *from, int64_t ld_from, int64_t rows, int64_t cols) {
    team_.run([&](int i) { // consecutive elements of the piece, so that long columns are shared too
      const int64_t all = rows * cols, end = all * (i + 1) / team_.size();
      for (int64_t e = all * i / team_.size(); e < end;) {
        const int64_t c = e / rows, r = e - c * rows, n = std::min(rows - r, end - e);
        std::memcpy(to + c * ld_to + r, from + c * ld_from + r, size_t(n) * 8);
        e += n;
      }
    });
  }
  Team team_;
  double *buffer_[kBuffers] = {};
  cudaEvent_t event_[kBuffers] = {};
  int at_ = 0;
};
} // namespace residuum::host
