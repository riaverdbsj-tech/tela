#include "headless_preview.h"

#include "core/check.h"
#include "core/os.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace h3::cli {
namespace {

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);

bool publish(const std::filesystem::path& dir, const char* name, auto write) noexcept {
  return try_preview(name, [&] {
    const auto path = dir / name;
    auto tmp = path;
    tmp += ".tmp";
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(tmp, std::ios::binary);
    write(out);
    out.flush();
    out.close();
    os::atomic_replace(tmp, path);
  });
}

void check_transfer(cudaError_t status) {
  if (status != cudaSuccess) {
    (void)cudaGetLastError();  // Consume the failed preview call's launch-thread error.
    CUDA_CHECK(status);
  }
}

const char* stage_name(h3_stage stage) {
  switch (stage) {
    case H3_STAGE_CALIBRATE: return "calibrate";
    case H3_STAGE_ENCODE_START: return "encode";
    case H3_STAGE_SAMPLE_START: case H3_STAGE_BLOCK: case H3_STAGE_STEP_X0: return "sample";
    case H3_STAGE_DECODE_START: case H3_STAGE_DECODE_DONE: return "decode";
    case H3_STAGE_DONE: return "done";
    default: return nullptr;
  }
}

}  // namespace

HeadlessPreviewRelay::HeadlessPreviewRelay(const std::filesystem::path& dir) : dir_(dir) {
  std::filesystem::create_directories(dir_);
  writer_ = std::thread([this] {
    if (!try_preview("writer", [this] { write(); })) {
      ++errors_;
      writer_failed_ = true;
    }
  });
}

HeadlessPreviewRelay::~HeadlessPreviewRelay() {
  try_preview("finish", [this] { finish(); });
}

void HeadlessPreviewRelay::callback(void* ctx, const h3_progress_event* ev) noexcept {
  if (!ctx || !ev) return;
  auto& relay = *static_cast<HeadlessPreviewRelay*>(ctx);
  if (!relay.writer_failed_ && !try_preview("progress", [&] { relay.submit(*ev); }))
    ++relay.errors_;
}

void HeadlessPreviewRelay::submit(const h3_progress_event& ev) {
  const char* stage = stage_name(ev.stage);
  if (!stage) return;
  const auto now = Clock::now();
  if (ev.stage == H3_STAGE_BLOCK) {
    if (last_block_ && now - *last_block_ < std::chrono::milliseconds(250)) return;
    last_block_ = now;
  }
  const bool x0 = ev.stage == H3_STAGE_STEP_X0;
  const int step = ev.step + int(x0), steps = ev.steps > 0 ? ev.steps : 8;
  const bool capture_now = x0 && !busy_.load() && (ev.step == 0 || step == ev.steps ||
      (ev.step % 2 == 0 && (!last_sample_ || now - *last_sample_ >= std::chrono::seconds(1))));
  bool captured = false;
  if (capture_now || (ev.stage == H3_STAGE_SAMPLE_START && !busy_.load())) {
    if (!try_preview("latent capture", [&] {
      if (!prepare(ev, x0 ? ev.is_device != 0 : ev.cuda_stream != nullptr) || !x0) return;
      if (!ev.denoised) throw std::runtime_error("missing x0");
      capture(ev);
      captured = true;
    })) ++errors_;
  }
  const double timestamp = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
  {
    std::lock_guard lock(mutex_);
    queue_.push_back({stage, step, steps, ev.block, ev.blocks, timestamp, captured});
    if (captured) {
      // Only a successfully queued sample transfers slot ownership to the writer.
      busy_ = true;
      if (!ev.is_device) ready_ = true;
      unclaimed_transfer_ = false;
    }
  }
  wake_.notify_one();
}

bool HeadlessPreviewRelay::prepare(const h3_progress_event& ev, bool pin) {
  if (unclaimed_transfer_) {
    // A failed submission can leave earlier D2H copies or a notification on the stream.
    const auto status = cudaStreamQuery(*stream_);
    if (status == cudaErrorNotReady) {
      (void)cudaGetLastError();
      return false;
    }
    check_transfer(status);
    std::lock_guard lock(mutex_);
    ready_ = false;
    unclaimed_transfer_ = false;
  }
  if (ev.video_t <= 0 || ev.video_h <= 0 || ev.video_w <= 0)
    throw std::runtime_error("headless preview: invalid latent dimensions");
  const auto t = std::uint32_t(ev.video_t), len = std::min(t, 2u), end = t - len;
  indices_ = {0, end / 2, end};
  const auto count = std::uint32_t(std::unique(indices_.begin(), indices_.end()) - indices_.begin());
  const std::size_t hw = std::size_t(ev.video_h) * ev.video_w;
  if (hw > std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) /
               sizeof(float) / 24 / std::max(t, count * len))
    throw std::runtime_error("headless preview: latent dimensions overflow");
  header_ = {1, std::uint32_t(ev.step) + 1, std::uint32_t(ev.steps > 0 ? ev.steps : 8),
             count, len, 24, std::uint32_t(ev.video_h), std::uint32_t(ev.video_w), t};
  payload_bytes_ = count * 24 * len * hw * sizeof(float);
  if (payload_bytes_ > (std::size_t(64) << 20))
    throw std::runtime_error("headless preview: latent exceeds reader's 64 MiB limit");
  if (!slot_ || slot_->size() < payload_bytes_) slot_ = Pinned::unpinned(payload_bytes_);
  if (pin && !slot_->is_pinned() && !slot_->pin(0, slot_->size(), os::host_pin_headroom_bytes())) {
    if (!pin_warned_) {
      std::fprintf(stderr, "tela: headless preview warning: unable to pin latent slot; skipping capture\n");
      pin_warned_ = true;
    }
    ++errors_;
    return false;
  }
  return true;
}

void HeadlessPreviewRelay::capture(const h3_progress_event& ev) {
  const std::size_t hw = std::size_t(ev.video_h) * ev.video_w;
  const std::size_t row = header_[4] * hw, stride = std::size_t(ev.video_t) * hw;
  if (ev.is_device) {
    stream_ = static_cast<cudaStream_t>(ev.cuda_stream);
    unclaimed_transfer_ = true;
  }
  for (std::uint32_t i = 0; i < header_[3]; ++i) {
    float* dst = reinterpret_cast<float*>(slot_->data()) + i * 24 * row;
    const float* src = ev.denoised + indices_[i] * hw;
    if (ev.is_device) {
      check_transfer(cudaMemcpy2DAsync(dst, row * sizeof(float), src, stride * sizeof(float),
                                       row * sizeof(float), 24, cudaMemcpyDeviceToHost, *stream_));
    } else {
      for (int c = 0; c < 24; ++c)
        std::memcpy(dst + c * row, src + c * stride, row * sizeof(float));
    }
  }
  if (ev.is_device) check_transfer(cudaLaunchHostFunc(*stream_, copied, this));
}

void CUDART_CB HeadlessPreviewRelay::copied(void* ctx) {
  auto& relay = *static_cast<HeadlessPreviewRelay*>(ctx);
  std::lock_guard lock(relay.mutex_);
  relay.ready_ = true;
  relay.wake_.notify_one();
}

void HeadlessPreviewRelay::write() {
  std::unique_lock lock(mutex_);
  for (;;) {
    wake_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
    if (queue_.empty()) return;
    const Scalar s = queue_.front();
    queue_.pop_front();
    lock.unlock();
    if (!publish(dir_, "scalar.json", [&](std::ostream& out) {
      out << std::format(R"({{"stage":"{}","step":{},"steps":{},"block":{},"blocks":{},"updated_at":{:.3f}}})",
                         s.stage, s.step, s.steps, s.block, s.blocks, s.updated_at);
    })) ++errors_;
    lock.lock();
    if (!s.has_latent) continue;
    wake_.wait(lock, [&] { return ready_ || stopping_; });
    const bool complete = ready_;
    ready_ = false;
    lock.unlock();
    if (publish(dir_, "latent.bin", [&](std::ostream& out) {
      if (!complete) throw std::runtime_error("incomplete latent transfer");
      out.write("TH3P", 4);
      out.write(reinterpret_cast<const char*>(header_.data()), 36);
      out.write(reinterpret_cast<const char*>(indices_.data()), header_[3] * 4);
      out.write(reinterpret_cast<const char*>(slot_->data()), std::streamsize(payload_bytes_));
    })) last_sample_ = Clock::now();
    else ++errors_;
    busy_ = false;
    lock.lock();
  }
}

void HeadlessPreviewRelay::finish() {
  if (!writer_.joinable()) return;
  const auto status = stream_ ? cudaStreamSynchronize(*stream_) : cudaSuccess;
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_one();
  writer_.join();
  if (!try_preview("CUDA stream drain", [&] { check_transfer(status); })) ++errors_;
}

}  // namespace h3::cli
