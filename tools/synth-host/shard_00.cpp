#include "eh_xenon_mem.hpp"

#include <cmath>
#include <cstdint>
#include <wasm_simd128.h>

extern "C" {
void eh_shard01_tail_bounce(eh::EhPpcContext& __restrict ctx, uint8_t* phys_window);

void eh_shard00_tail_loop(eh::EhPpcContext& __restrict ctx, uint8_t* phys_window) {
  if (ctx.ctr == 0u) {
    return;
  }
  ctx.r3 = (ctx.r3 * 1664525u + 1013904223u) ^ ctx.ctr;
  ctx.ctr--;
  [[clang::musttail]] return eh_shard01_tail_bounce(ctx, phys_window);
}

void* eh_shard00_probe_retaddr() {
  return __builtin_return_address(0);
}

void eh_shard00_step_scene(eh::EhPpcContext& __restrict ctx, uint8_t* phys_window,
                           uint32_t frame_idx, float steer, float throttle, float brake,
                           uint32_t buttons) {
  if (steer < -1.0f) steer = -1.0f;
  if (steer > 1.0f) steer = 1.0f;
  if (throttle < 0.0f) throttle = 0.0f;
  if (throttle > 1.0f) throttle = 1.0f;
  if (brake < 0.0f) brake = 0.0f;
  if (brake > 1.0f) brake = 1.0f;

  const v128_t state = wasm_f32x4_make(ctx.f1, ctx.f2, ctx.f3, ctx.f4);
  const float accel = throttle * 0.045f - brake * 0.065f - ctx.f3 * 0.015f;
  const v128_t delta = wasm_f32x4_make(
      steer * (0.025f + ctx.f3 * 0.035f),
      steer * 0.032f - ctx.f2 * 0.08f,
      accel,
      0.04f + ctx.f3 * 0.14f);
  const v128_t next = wasm_f32x4_add(state, delta);

  float pos_x = wasm_f32x4_extract_lane(next, 0);
  float yaw = wasm_f32x4_extract_lane(next, 1);
  float speed = wasm_f32x4_extract_lane(next, 2);
  float scroll = wasm_f32x4_extract_lane(next, 3);

  if (pos_x < -1.35f) pos_x = -1.35f;
  if (pos_x > 1.35f) pos_x = 1.35f;
  if (speed < 0.0f) speed = 0.0f;
  if (speed > 1.5f) speed = 1.5f;
  if (scroll >= 1000.0f) scroll -= 1000.0f;

  ctx.f1 = pos_x;
  ctx.f2 = yaw;
  ctx.f3 = speed;
  ctx.f4 = scroll;

  const float time_sec = static_cast<float>(frame_idx) / 60.0f;
  const float camera_orbit = std::sin(time_sec * 0.45f) * 0.12f + steer * 0.08f;
  const float brake_glow = (brake > 0.05f || (buttons & 0x2000u)) ? 1.0f : 0.15f;
  const float boost_glow = (buttons & 0x1000u) ? 1.0f : 0.0f;

  const float uniforms[16] = {
      pos_x,
      yaw,
      speed,
      scroll,
      steer,
      throttle,
      brake,
      brake_glow,
      boost_glow,
      camera_orbit,
      time_sec,
      static_cast<float>(frame_idx),
      std::cos(yaw),
      std::sin(yaw),
      0.5f + 0.5f * std::sin(scroll * 2.0f),
      1.0f,
  };
  for (uint32_t i = 0; i < 16u; ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &uniforms[i], 4u);
    eh::eh_window_store_u32(ctx, phys_window, 0xE0000000u + i * 4u, bits);
  }

  eh::eh_window_store_u32(ctx, phys_window, eh::kGpuCpRbWptrMmio, frame_idx + 1u);
}
}
