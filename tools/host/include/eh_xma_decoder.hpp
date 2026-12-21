#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace eh {

class EhXmaEngine {
 public:
  static constexpr uint32_t kContextCount = 320u;

  EhXmaEngine() = default;
  ~EhXmaEngine();

  void reset_context(uint32_t cid) noexcept;
  void lock_context(uint32_t cid) noexcept;
  void kick_context(uint8_t* membase, uint32_t context_array_va, uint32_t cid) noexcept;

  uint64_t frames_decoded() const noexcept { return frames_decoded_.load(std::memory_order_relaxed); }
  uint64_t decode_errors() const noexcept { return decode_errors_.load(std::memory_order_relaxed); }

 private:
  struct ContextState {
    std::mutex mu;
    void* ff_handle = nullptr;
    int sample_rate = 0;
    int channels = 0;
    uint8_t remaining_subframes = 0;
    uint8_t loop_output_limit = 0;
    uint8_t pending_output_limit = 0;
    uint8_t pending_start_skip = 0;
    bool carry_valid = false;
    bool loop_start_skip_pending = false;
    std::array<uint8_t, 2048> raw_frame{};
    std::array<uint8_t, 2048> carry_frame{};
    std::array<uint8_t, 2048> decoded_frame{};
  };

  std::array<ContextState, kContextCount> ctxs_{};
  std::atomic<uint64_t> frames_decoded_{0};
  std::atomic<uint64_t> decode_errors_{0};
};

}
