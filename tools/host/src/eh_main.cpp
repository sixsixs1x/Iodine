#include <eh_gpu_frontend.hpp>
#include <eh_kernel.hpp>
#include <eh_xex_loader.hpp>
#include <rex/image_info.h>
#include <rex/ppc/func.h>
#include "eh_tier_b_keys.h"
#include "eh_title_modules.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <string>
#include <unistd.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#define EH_KEEPALIVE EMSCRIPTEN_KEEPALIVE
#else
#define EH_KEEPALIVE
#endif

extern const rex::PPCImageInfo PPCImageConfig;
extern const PPCFuncMapping PPCFuncMappings[];
extern const PPCFoldedRange PPCFoldedRanges[];
extern const uint64_t PPCFoldedHash;

namespace rex::system {
class KernelState;
}
void RegisterRecompiledModules(rex::system::KernelState*) {}

namespace eh {
void xam_net_reset_state();
}

namespace {

pthread_t g_guest_main_thread{};
bool g_guest_main_started = false;
std::string g_last_telemetry_json;
std::string g_last_audio_trace_json;

void* guest_main_entry(void*) {
  auto& k = eh::EhKernel::instance();
  const uint32_t stack_sz = std::max<uint32_t>(k.xex().default_stack_size, 0x80000u);
  const uint32_t stack_base = k.mem().alloc_stack(stack_sz);
  const uint32_t kpcr_va = eh::init_guest_thread_structures(stack_base, stack_sz, 0xF8000000u);

  PPCContext ctx{};
  ctx.fpscr.InitHost();
  ctx.r1.u32 = stack_base + stack_sz - 0x100u;
  ctx.r13.u32 = kpcr_va;
  const uint32_t entry = k.xex().entry_point;
  eh::current_thread().watch_slot = eh::eh_register_thread_watch(0xF8000000u, entry);
  eh::current_thread().ctx = &ctx;

  k.telemetry().threads_created.fetch_add(1, std::memory_order_relaxed);
  k.telemetry().threads_active.fetch_add(1, std::memory_order_relaxed);
  k.telemetry().boot_stage.store(2, std::memory_order_release);

  std::printf("[eh-main] Entering guest main at 0x%08X (stack=0x%08X..0x%08X kpcr=0x%08X)\n",
              entry, stack_base, stack_base + stack_sz, kpcr_va);
  std::fflush(stdout);

  PPCFunc* fn = k.lookup_guest_func(entry);
  if (!fn) {
    std::fprintf(stderr, "[eh-main] FATAL: entry point 0x%08X not in dispatch table\n", entry);
    k.telemetry().fatal_errors.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }

  fn(ctx, k.membase());
  std::printf("[eh-main] Guest main returned cleanly (r3=0x%08X)\n", ctx.r3.u32);
  k.telemetry().threads_active.fetch_sub(1, std::memory_order_relaxed);
  return nullptr;
}

}

namespace eh {
uint32_t audio_ring_ptr() noexcept;
uint32_t save_ipc_ptr() noexcept;
void save_ipc_wake_shutdown() noexcept;
std::string audio_trace_dump(uint32_t window_ms);
void audio_set_pump_mode(int32_t mode) noexcept;
std::string eh_peek_telemetry_json();
}

extern "C" {

EH_KEEPALIVE int eh_boot_title(const uint8_t* xex_data, uint32_t xex_len,
                               const uint8_t* xexp_data, uint32_t xexp_len) {
  uintptr_t brk_now = reinterpret_cast<uintptr_t>(sbrk(0));
  std::printf("[eh-main] Host sbrk=0x%08X, loading XEX2 (%u B) + XEXP (%u B)...\n",
              static_cast<uint32_t>(brk_now), xex_len, xexp_len);
  if (brk_now >= 0x1C000000u) {
    std::fprintf(stderr, "[eh-main] Host heap collided with guest VA space!\n");
    return -10;
  }

  uint8_t* const base = nullptr;
  eh::EhLoadedXex info{};
  int rc = eh::eh_load_xex2_with_patch(xex_data, xex_len, xexp_data, xexp_len,
                                       kEhTierBRetailKey, base, nullptr, &info);
  if (rc != 0) {
    std::fprintf(stderr, "[eh-main] XEX2+XEXP load failed rc=%d\n", rc);
    return rc;
  }
  if (!info.pages_ok) {
    std::fprintf(stderr, "[eh-main] XEX2 page verification failed (%u/%u)\n",
                 info.pages_verified, info.page_count);
    return -11;
  }

  uint64_t got_fold = eh::eh_compute_folded_hash(base, info.base_address, nullptr, 0, PPCFoldedRanges);
  if (got_fold != PPCFoldedHash) {
    std::printf("[eh-main] Note: PPCFoldedHash got=0x%016llX expected=0x%016llX (%u/%u pages verified)\n",
                static_cast<unsigned long long>(got_fold),
                static_cast<unsigned long long>(PPCFoldedHash),
                info.pages_verified, info.page_count);
  }

  auto& k = eh::EhKernel::instance();
  eh::xam_net_reset_state();
  k.init(info, base);
  eh_register_title_modules(k);

  uint32_t patched_vars = 0;
  for (const auto& vi : info.var_imports) {
    uint32_t var_va = k.get_kernel_var_addr(vi.library, vi.ordinal);
    if (var_va != 0) {
      eh::g_st32(base, vi.slot_guest_addr, var_va);
      ++patched_vars;
    }
  }

  k.register_module_functions(PPCFuncMappings,
                              static_cast<uint32_t>(PPCImageConfig.image_base),
                              static_cast<uint32_t>(PPCImageConfig.image_size),
                              static_cast<uint32_t>(PPCImageConfig.code_base),
                              static_cast<uint32_t>(PPCImageConfig.code_size));

  k.telemetry().boot_stage.store(1, std::memory_order_release);
  std::printf("[eh-main] XEX2 verified (%u/%u pages, foldedHash=%s, patchedVars=%u). Spawning guest main...\n",
              info.pages_verified, info.page_count,
              (got_fold == PPCFoldedHash) ? "OK" : "MISMATCH", patched_vars);
  std::fflush(stdout);

  if (pthread_create(&g_guest_main_thread, nullptr, guest_main_entry, nullptr) != 0) {
    std::fprintf(stderr, "[eh-main] pthread_create for guest main failed\n");
    return -13;
  }
  g_guest_main_started = true;
  pthread_detach(g_guest_main_thread);
  return 0;
}

EH_KEEPALIVE const char* eh_poll_telemetry() {
  g_last_telemetry_json = eh::EhKernel::instance().format_telemetry_json();
  return g_last_telemetry_json.c_str();
}

EH_KEEPALIVE const char* eh_peek_telemetry() {
  static std::string s_peek_telemetry_json;
  s_peek_telemetry_json = eh::eh_peek_telemetry_json();
  return s_peek_telemetry_json.c_str();
}

EH_KEEPALIVE const char* eh_audio_trace_dump(uint32_t window_ms) {
  g_last_audio_trace_json = eh::audio_trace_dump(window_ms > 30000u ? 30000u : window_ms);
  return g_last_audio_trace_json.c_str();
}

EH_KEEPALIVE void eh_set_audio_pump_mode(int32_t mode) { eh::audio_set_pump_mode(mode); }

EH_KEEPALIVE void eh_set_trace_flags(uint32_t flags) { eh::g_export_timing.store(flags & 1u, std::memory_order_relaxed); }

EH_KEEPALIVE void eh_reset_drive_window_metrics() {
  auto& t = eh::EhKernel::instance().telemetry();
  t.cur_swaps_without_input_poll.store(0, std::memory_order_relaxed);
  t.drive_max_swaps_without_input_poll.store(0, std::memory_order_relaxed);
}

EH_KEEPALIVE void eh_set_pad_state(uint16_t buttons, uint8_t lt, uint8_t rt, int16_t lx,
                                   int16_t ly, int16_t rx, int16_t ry) {
  auto& p = eh::EhKernel::instance().pad();
  p.buttons.store(buttons, std::memory_order_relaxed);
  p.left_trigger.store(lt, std::memory_order_relaxed);
  p.right_trigger.store(rt, std::memory_order_relaxed);
  p.thumb_lx.store(lx, std::memory_order_relaxed);
  p.thumb_ly.store(ly, std::memory_order_relaxed);
  p.thumb_rx.store(rx, std::memory_order_relaxed);
  p.thumb_ry.store(ry, std::memory_order_relaxed);
  p.packet_number.fetch_add(1, std::memory_order_release);
}

EH_KEEPALIVE uint32_t eh_get_vd_swaps() {
  return static_cast<uint32_t>(eh::EhKernel::instance().telemetry().vd_swaps.load(std::memory_order_relaxed));
}

EH_KEEPALIVE uint32_t eh_get_gpu_ipc_ptr() {
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(eh::EhGpuFrontend::instance().ipc_mailbox()));
}

EH_KEEPALIVE uint32_t eh_get_audio_ring_ptr() {
  return eh::audio_ring_ptr();
}

EH_KEEPALIVE uint32_t eh_get_save_ipc_ptr() {
  return eh::save_ipc_ptr();
}

EH_KEEPALIVE void eh_shutdown() {
  eh::eh_dump_thread_watch();
  eh::EhKernel::instance().shutdown();
  eh::xam_net_reset_state();
  eh::save_ipc_wake_shutdown();
  eh::EhGpuFrontend::instance().reset_shutdown();
}

}

int main() {
  std::printf("[eh-main] Iodine WASM32 runtime initialized.\n");
  std::fflush(stdout);
  return 0;
}
