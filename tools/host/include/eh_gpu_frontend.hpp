#pragma once

#include <atomic>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace eh {

enum EhGpuCmdOp : uint32_t {
  kGpuCmdShader = 1u,
  kGpuCmdConstRun = 2u,
  kGpuCmdDraw = 3u,
  kGpuCmdResolve = 4u,
  kGpuCmdSwap = 5u,
};

struct alignas(64) EhGpuIpcMailbox {
  int32_t state;
  uint32_t cmd_ptr;
  uint32_t cmd_dwords;
  uint32_t front_phys;
  uint32_t width;
  uint32_t height;
  uint32_t swap_idx;
  uint32_t frame_draws;
  uint32_t frame_resolves;
  uint32_t unique_shaders;
  uint32_t reserved[6];
};

static_assert(sizeof(EhGpuIpcMailbox) == 64, "EhGpuIpcMailbox must be 64 bytes");

class EhGpuFrontend {
 public:
  static constexpr uint32_t kRegCount = 0x5200u;

  static EhGpuFrontend& instance();

  EhGpuFrontend();

  void write_reg(uint32_t reg, uint32_t val);
  uint32_t read_reg(uint32_t reg) const noexcept;
  void write_reg_range(uint32_t first, const uint32_t* vals, uint32_t count);

  void on_set_constant(const uint32_t* body, uint32_t avail);
  void on_set_constant2(const uint32_t* body, uint32_t avail);
  void on_load_alu_constant(uint8_t* base, const uint32_t* body, uint32_t avail);
  void on_im_load(uint8_t* base, const uint32_t* body, uint32_t avail);
  void on_im_load_immediate(const uint32_t* body, uint32_t avail);
  void on_draw_indx(uint8_t* base, const uint32_t* body, uint32_t avail, bool has_viz_token);
  void on_swap(uint32_t front_phys, uint32_t width, uint32_t height, uint64_t swap_idx);

  EhGpuIpcMailbox* ipc_mailbox() noexcept { return &ipc_; }
  void reset_shutdown() noexcept;

  uint64_t total_draws() const noexcept { return total_draws_; }
  uint64_t total_resolves() const noexcept { return total_resolves_; }
  uint32_t unique_vs_count() const noexcept { return unique_vs_; }
  uint32_t unique_ps_count() const noexcept { return unique_ps_; }

 private:
  void register_shader(bool is_pixel, const uint32_t* ucode, uint32_t dwords);
  void ensure_shader_queued(bool is_pixel, uint64_t hash);
  void flush_dirty_constants();
  void emit_resolve(uint8_t* base);
  void emit_draw(uint32_t initiator, uint32_t dma_base, uint32_t dma_size);

  static uint64_t fnv1a_u32(const uint32_t* data, uint32_t count) noexcept;

  uint32_t regs_[kRegCount]{};
  uint32_t dirty_alu_[64]{};
  uint64_t dirty_alu_summary_ = 0;
  uint32_t dirty_fetch_[6]{};
  uint32_t dirty_bool_ = 0;
  uint32_t dirty_loop_ = 0;
  bool any_const_dirty_ = false;

  uint64_t active_vs_hash_ = 0;
  uint64_t active_ps_hash_ = 0;
  std::unordered_map<uint64_t, std::vector<uint32_t>> shader_cache_;
  std::unordered_set<uint64_t> sent_shaders_;
  std::vector<uint64_t> pending_frame_shaders_;
  std::vector<uint64_t> inflight_shaders_;
  std::vector<uint32_t> scratch_ucode_;
  struct ImLoadCacheEntry {
    uint32_t phys = 0;
    uint32_t dwords = 0;
    uint32_t w_first = 0;
    uint32_t w_mid = 0;
    uint32_t w_last = 0;
    uint8_t is_pixel = 0;
    uint64_t hash = 0;
  };
  static constexpr uint32_t kImLoadCacheSize = 256u;
  ImLoadCacheEntry im_load_cache_[kImLoadCacheSize]{};

  std::vector<uint32_t> frame_cmds_;
  std::vector<uint32_t> inflight_cmds_;
  uint32_t frame_draws_ = 0;
  uint32_t frame_resolves_ = 0;
  uint64_t total_draws_ = 0;
  uint64_t total_resolves_ = 0;
  uint32_t unique_vs_ = 0;
  uint32_t unique_ps_ = 0;

  EhGpuIpcMailbox ipc_{};
};

}
