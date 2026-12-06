#pragma once

#include "core/ring.h"
#include "h3/engine.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

namespace h3::cli {

inline bool try_preview(const char* operation, auto&& run) noexcept {
  try {
    run();
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tela: headless preview warning: %s: %s\n", operation, e.what());
  } catch (...) {
    std::fprintf(stderr, "tela: headless preview warning: %s: unknown exception\n", operation);
  }
  return false;
}

class HeadlessPreviewRelay {
 public:
  explicit HeadlessPreviewRelay(const std::filesystem::path& dir);
  ~HeadlessPreviewRelay();
  static void callback(void* ctx, const h3_progress_event* ev) noexcept;
  void finish();
  unsigned error_count() const noexcept { return errors_.load(); }

 private:
  using Clock = std::chrono::steady_clock;
  struct Scalar {
    const char* stage;
    int step, steps, block, blocks;
    double updated_at;
    bool has_latent;
  };

  void submit(const h3_progress_event& ev);
  bool prepare(const h3_progress_event& ev, bool pin);
  void capture(const h3_progress_event& ev);
  static void CUDART_CB copied(void* ctx);
  void write();

  std::filesystem::path dir_;
  std::optional<Clock::time_point> last_block_, last_sample_;
  std::unique_ptr<Pinned> slot_;
  std::array<std::uint32_t, 9> header_{};
  std::array<std::uint32_t, 3> indices_{};
  std::size_t payload_bytes_ = 0;
  std::optional<cudaStream_t> stream_;
  // The writer releases the slot and its publication timestamp together.
  std::atomic<bool> busy_{false};
  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<Scalar> queue_;
  bool ready_ = false, stopping_ = false;
  bool pin_warned_ = false, unclaimed_transfer_ = false;
  std::atomic<unsigned> errors_{0};
  std::atomic<bool> writer_failed_{false};
  std::thread writer_;
};

}  // namespace h3::cli
