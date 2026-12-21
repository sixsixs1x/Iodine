#include "eh_xenon_fiber.hpp"
#include "eh_xenon_mem.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <emscripten/emscripten.h>

extern "C" {
void eh_shard00_tail_loop(eh::EhPpcContext& __restrict ctx, uint8_t* phys_window);
void* eh_shard00_probe_retaddr();
void eh_shard00_step_scene(eh::EhPpcContext& __restrict ctx, uint8_t* phys_window,
                           uint32_t frame_idx, float steer, float throttle, float brake,
                           uint32_t buttons);
uint32_t eh_shard01_test_exceptions_and_sjlj();
}

namespace {

alignas(64) uint8_t g_phys_window[eh::kSynthPhysWindowBytes]{};
alignas(64) uint8_t g_guest_stack[eh::kSynthStackBytes]{};
alignas(16) float g_host_uniforms[16]{};
eh::EhPpcContext g_scene_ctx{};
char g_report_json[1024]{};

std::atomic<uint32_t> g_mmio_cb_count{0};
std::atomic<uint32_t> g_mmio_last_addr{0};
std::atomic<uint32_t> g_mmio_last_val{0};

void on_mmio_store_cb(uint32_t addr, uint32_t val) {
  g_mmio_last_addr.store(addr, std::memory_order_relaxed);
  g_mmio_last_val.store(val, std::memory_order_release);
  g_mmio_cb_count.fetch_add(1u, std::memory_order_acq_rel);
}

struct FiberTestState {
  eh::EhFiber* main_fiber = nullptr;
  int hops = 0;
  uint32_t acc = 0;
};

void fiber_worker_entry(void* raw) {
  auto* st = static_cast<FiberTestState*>(raw);
  uint32_t local_guard = 0x5A3C19F0u;
  for (int i = 0; i < 4; ++i) {
    st->hops++;
    st->acc = (st->acc * 31u) ^ (local_guard + static_cast<uint32_t>(i));
    eh::eh_switch_to_fiber(st->main_fiber);
  }
}

bool test_ea_folding_and_memory() {
  using namespace eh;
  if (eh_fold_ea(0x00000000u) != 0x00000000u) return false;
  if (eh_fold_ea(0x40001234u) != 0x40001234u) return false;
  if (eh_fold_ea(0x7000FFF0u) != 0x7000FFF0u) return false;
  if (eh_fold_ea(0x7FC80000u) != 0x7FC80000u) return false;
  if (eh_fold_ea(0x82010000u) != 0x82010000u) return false;
  if (eh_fold_ea(0xA0000000u) != 0xA0000000u) return false;
  if (eh_fold_ea(0xBFFFFFFFu) != 0xBFFFFFFFu) return false;
  if (eh_fold_ea(0xC0000000u) != 0xA0000000u) return false;
  if (eh_fold_ea(0xC1234567u) != 0xA1234567u) return false;
  if (eh_fold_ea(0xDFFFFFFFu) != 0xBFFFFFFFu) return false;
  if (eh_fold_ea(0xE0000000u) != 0xA0001000u) return false;
  if (eh_fold_ea(0xE0001234u) != 0xA0002234u) return false;
  if (eh_fold_ea(0xFFFFEFFFu) != 0xBFFFFFFFu) return false;
  if (eh_fold_ea(0xFFFFF000u) != 0xA0000000u) return false;
  if (eh_fold_ea(0xFFFFFFFFu) != 0xA0000FFFu) return false;

  std::memset(g_phys_window, 0, sizeof(g_phys_window));
  eh_clear_all_dirty_pages();
  EhPpcContext ctx{};
  ctx.on_mmio_store = on_mmio_store_cb;

  eh_window_store_u32(ctx, g_phys_window, 0xE0000000u, 0xDEADBEEFu);
  if (eh_window_load_u32(g_phys_window, 0xA0001000u) != 0xDEADBEEFu) return false;
  if (eh_window_load_u32(g_phys_window, 0xC0001000u) != 0xDEADBEEFu) return false;
  eh_window_store_u32(ctx, g_phys_window, 0xFFFFF000u, 0x12345678u);
  if (eh_window_load_u32(g_phys_window, 0xA0000000u) != 0x12345678u) return false;

  uint32_t swept[16]{};
  uint32_t n = eh_sweep_dirty_pages(0u, 16u, swept, 16u);
  if (n != 2u || swept[0] != 0u || swept[1] != 1u) return false;

  eh_stack_store_u32(g_guest_stack, 0x40u, 0xCAFEBABEu);
  if (eh_stack_load_u32(g_guest_stack, 0x40u) != 0xCAFEBABEu) return false;
  if (eh_sweep_dirty_pages(0u, 16u, swept, 16u) != 0u) return false;

  eh_mark_phys_dirty_range(0xA0000000u, 0u);
  if (eh_sweep_dirty_pages(0u, 16u, swept, 16u) != 0u) return false;
  eh_mark_phys_dirty_range(0xA0000000u, 12288u);
  n = eh_sweep_dirty_pages(0u, 16u, swept, 16u);
  if (n != 3u || swept[0] != 0u || swept[1] != 1u || swept[2] != 2u) return false;

  const uint32_t before_kicks = g_mmio_cb_count.load(std::memory_order_acquire);
  eh_window_store_u32(ctx, g_phys_window, kGpuCpRbWptrMmio, 0x00000077u);
  eh_window_store_u32(ctx, g_phys_window, kXmaKickMmio, 0x00000001u);
  if (g_mmio_cb_count.load(std::memory_order_acquire) != before_kicks + 2u) return false;
  if (g_mmio_last_addr.load(std::memory_order_relaxed) != kXmaKickMmio) return false;
  if (eh_sweep_dirty_pages(0u, 16u, swept, 16u) != 0u) return false;

  return true;
}

bool test_fibers() {
  eh::EhFiber* main_f = eh::eh_convert_thread_to_fiber(nullptr);
  if (!main_f) return false;
  FiberTestState st{};
  st.main_fiber = main_f;
  eh::EhFiber* worker_f = eh::eh_create_fiber(fiber_worker_entry, &st, main_f);
  if (!worker_f) {
    eh::eh_convert_fiber_to_thread();
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    eh::eh_switch_to_fiber(worker_f);
  }
  eh::eh_delete_fiber(worker_f);
  const bool converted_back = eh::eh_convert_fiber_to_thread();
  return converted_back && st.hops == 4 && st.acc != 0u;
}

}

extern "C" {

EMSCRIPTEN_KEEPALIVE
uint32_t eh_synth_run_self_tests() {
  uint32_t fail_mask = 0u;

  const bool mem_ok = test_ea_folding_and_memory();
  if (!mem_ok) fail_mask |= (1u << 0);

  eh::EhPpcContext tail_ctx{};
  tail_ctx.ctr = 10000u;
  tail_ctx.r3 = 0x13579BDFu;
  eh_shard00_tail_loop(tail_ctx, g_phys_window);
  const bool musttail_ok = (tail_ctx.ctr == 0u && tail_ctx.r3 != 0x13579BDFu);
  if (!musttail_ok) fail_mask |= (1u << 1);

  const uint32_t ex_mask = eh_shard01_test_exceptions_and_sjlj();
  const bool ex_ok = (ex_mask == 3u);
  if (!ex_ok) fail_mask |= (1u << 2);

  const bool retaddr_ok = (eh_shard00_probe_retaddr() == nullptr);
  if (!retaddr_ok) fail_mask |= (1u << 3);

  const bool fiber_ok = test_fibers();
  if (!fiber_ok) fail_mask |= (1u << 4);

  std::snprintf(
      g_report_json, sizeof(g_report_json),
      "{\"pass\":%s,\"failMask\":%u,\"eaFoldingDirtyMmio\":%s,\"musttail10k\":%s,"
      "\"tailHash\":%u,\"wasmExceptionsSjlj\":%s,\"retAddrStripped\":%s,\"futexFibers\":%s}",
      fail_mask == 0u ? "true" : "false", fail_mask, mem_ok ? "true" : "false",
      musttail_ok ? "true" : "false", tail_ctx.r3, ex_ok ? "true" : "false",
      retaddr_ok ? "true" : "false", fiber_ok ? "true" : "false");

  return fail_mask;
}

EMSCRIPTEN_KEEPALIVE
const char* eh_synth_get_report_json() {
  return g_report_json;
}

EMSCRIPTEN_KEEPALIVE
void eh_synth_reset_scene() {
  std::memset(g_phys_window, 0, sizeof(g_phys_window));
  std::memset(g_host_uniforms, 0, sizeof(g_host_uniforms));
  eh::eh_clear_all_dirty_pages();
  g_scene_ctx = eh::EhPpcContext{};
  g_scene_ctx.on_mmio_store = on_mmio_store_cb;
}

EMSCRIPTEN_KEEPALIVE
uint32_t eh_synth_step_frame(uint32_t frame_idx, float steer, float throttle, float brake,
                          uint32_t buttons) {
  eh_shard00_step_scene(g_scene_ctx, g_phys_window, frame_idx, steer, throttle, brake, buttons);

  (void)g_mmio_last_val.load(std::memory_order_acquire);
  uint32_t swept[8]{};
  const uint32_t dirty_count = eh::eh_sweep_dirty_pages(0u, 16u, swept, 8u);
  for (uint32_t i = 0; i < 16u; ++i) {
    const uint32_t bits = eh::eh_window_load_u32(g_phys_window, 0xA0001000u + i * 4u);
    std::memcpy(&g_host_uniforms[i], &bits, 4u);
  }
  return dirty_count;
}

EMSCRIPTEN_KEEPALIVE
const float* eh_synth_get_uniform_ptr() {
  return g_host_uniforms;
}

}
