#include <eh_gpu_frontend.hpp>
#include <eh_kernel.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
EM_JS(double, eh_gpu_publish_time_ms, (), {
  return performance.timeOrigin + performance.now();
});
#endif
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace eh {

namespace {

constexpr uint32_t kConstTypeBase[5] = {
    0x4000u,
    0x4800u,
    0x4900u,
    0x4908u,
    0x2000u,
};

inline uint32_t bswap32(uint32_t v) noexcept {
  return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
         ((v & 0x00FF0000u) >> 8) | ((v & 0xFF000000u) >> 24);
}

inline uint32_t gpu_swap32(uint32_t v, uint32_t endian) noexcept {
  switch (endian & 3u) {
    case 1u:
      return ((v & 0x00FF00FFu) << 8) | ((v & 0xFF00FF00u) >> 8);
    case 2u:
      return bswap32(v);
    case 3u:
      return (v >> 16) | (v << 16);
    default:
      return v;
  }
}

inline int32_t sign_extend_15(uint32_t v) noexcept {
  v &= 0x7FFFu;
  return (v & 0x4000u) ? static_cast<int32_t>(v | 0xFFFF8000u) : static_cast<int32_t>(v);
}

inline int32_t sign_extend_6(uint32_t v) noexcept {
  v &= 0x3Fu;
  return (v & 0x20u) ? static_cast<int32_t>(v | 0xFFFFFFC0u) : static_cast<int32_t>(v);
}

inline int32_t sign_extend_23(uint32_t v) noexcept {
  v &= 0x7FFFFFu;
  return (v & 0x400000u) ? static_cast<int32_t>(v | 0xFF800000u) : static_cast<int32_t>(v);
}

inline float bits_to_f32(uint32_t u) noexcept {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline uint32_t f32_to_bits(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(uint32_t));
  return u;
}

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t frac = h & 0x3FFu;
  if (exp == 0u) {
    if (frac == 0u) return bits_to_f32(sign);
    float f = std::ldexp(static_cast<float>(frac), -24);
    return sign ? -f : f;
  }
  if (exp == 31u) {
    return bits_to_f32(sign | 0x7F800000u | (frac << 13));
  }
  return bits_to_f32(sign | ((exp + 112u) << 23) | (frac << 13));
}

inline uint16_t f32_to_f16(float f) noexcept {
  const uint32_t u = f32_to_bits(f);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 112;
  const uint32_t frac = u & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (frac >> 13));
}

inline float xe_mul_f32(float a, float b) noexcept {
  return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

inline float xe_add_f32(float a, float b) noexcept {
  if (a == 0.0f) return b;
  if (b == 0.0f) return a;
  return a + b;
}

inline float xe_mad_f32(float a, float b, float c) noexcept {
  const float p = xe_mul_f32(a, b);
  return (p == 0.0f) ? c : xe_add_f32(p, c);
}

inline float xe_max_f32(float a, float b) noexcept {
  if (f32_to_bits(a) == f32_to_bits(b)) return a;
  return (a >= b) ? a : b;
}

inline uint32_t alu_swiz_comp(uint32_t swiz, uint32_t comp) noexcept {
  return (((swiz >> (comp * 2u)) & 3u) + comp) & 3u;
}

inline bool is_cf_exec(uint32_t op) noexcept {
  return (op >= 1u && op <= 6u) || op == 13u || op == 14u;
}

inline bool is_cf_end(uint32_t op) noexcept {
  return op == 2u || op == 4u || op == 6u || op == 14u;
}

constexpr uint32_t kGpuCmdMemSnap = 6u;
constexpr uint32_t kGpuCmdOccBegin = 7u;
constexpr uint32_t kGpuCmdOccEnd = 8u;
constexpr uint32_t kGpuCmdSliceEnd = 9u;

enum class OccDispatchAction : uint8_t {
  None = 0,
  Begin = 1,
  End = 2,
  FlushSlice = 3,
};

struct EhGpuOccState {
  OccDispatchAction action = OccDispatchAction::None;
  uint32_t mem_byte_off = 0;
  bool occ_open = false;
  bool occ_pending_in_slice = false;
  uint32_t slice_draws = 0;
  uint64_t midframe_slices = 0;
};

static constexpr uint32_t kStreamSliceDrawThreshold = 300u;

EhGpuOccState s_occ;

inline void write_occ_fallback_pass(uint32_t mem_byte_off) noexcept {
  if (mem_byte_off == 0u) return;
  auto* sc = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mem_byte_off));
  sc[0] = 1000u;
  sc[1] = 0u;
  sc[6] = 0u;
  sc[7] = 0u;
  __atomic_store_n(&sc[2], 0u, __ATOMIC_RELEASE);
  __atomic_store_n(&sc[3], 0u, __ATOMIC_RELEASE);
  __atomic_store_n(&sc[5], 0u, __ATOMIC_RELEASE);
  __atomic_store_n(&sc[4], 1000u, __ATOMIC_RELEASE);
}

void unblock_pending_occ_in_cmds(const std::vector<uint32_t>& cmds) noexcept {
  size_t ptr = 0;
  const size_t n = cmds.size();
  while (ptr + 2u <= n) {
    const uint32_t op = cmds[ptr];
    const uint32_t len = cmds[ptr + 1u];
    if (len < 2u || ptr + len > n) break;
    if (op == kGpuCmdOccEnd && len >= 3u) {
      write_occ_fallback_pass(cmds[ptr + 2u]);
    }
    ptr += len;
  }
}

struct DynBufTrack {
  uint32_t bytes = 0;
  uint64_t last_hash = 0;
  uint32_t dynamic_ttl = 0;
  uint32_t last_snap_epoch = 0;
  uint32_t last_snap_frame = 0;
  uint32_t last_snap_bytes = 0;
  uint32_t last_check_epoch = 0;
  uint32_t last_seen_frame = 0;
};

struct PostSwapCheck {
  uint32_t phys = 0;
  uint32_t bytes = 0;
  uint64_t hash_at_draw = 0;
};

struct EhGpuDynState {
  const std::vector<uint8_t>* active_vs_vslots = nullptr;
  std::unordered_map<uint64_t, std::vector<uint8_t>> vs_vslots_cache;
  const std::vector<uint8_t>* active_vs_tslots = nullptr;
  std::unordered_map<uint64_t, std::vector<uint8_t>> vs_tslots_cache;
  bool active_vs_memexport = false;
  std::unordered_map<uint64_t, bool> vs_memexport_cache;
  uint64_t memexport_draws = 0;
  uint64_t memexport_verts = 0;
  uint64_t memexport_writes = 0;
  uint64_t memexport_bytes = 0;
  std::unordered_map<uint32_t, DynBufTrack> dyn_track;
  std::vector<PostSwapCheck> post_swap_checks;
  static constexpr uint32_t kDynRegionShift = 16u;
  static constexpr uint32_t kNumDynRegions = 0x20000000u >> kDynRegionShift;
  uint32_t dyn_region_hot_until[kNumDynRegions]{};
  uint8_t* cur_base = nullptr;
  uint32_t fence_epoch = 1;
  uint32_t frame_num = 1;
  uint32_t frame_snap_bytes = 0;
  uint32_t frame_snap_budget_skips = 0;
  uint64_t total_snap_budget_skips = 0;
};

EhGpuDynState s_dyn;

inline void mark_dyn_region_hot(uint32_t phys, uint32_t bytes, uint32_t ttl = 180u) noexcept {
  if (bytes == 0u || phys >= 0x20000000u) return;
  const uint32_t end = (phys + bytes > 0x20000000u) ? 0x20000000u : (phys + bytes);
  const uint32_t r0 = phys >> EhGpuDynState::kDynRegionShift;
  const uint32_t r1 = (end - 1u) >> EhGpuDynState::kDynRegionShift;
  const uint32_t lo = (r0 > 0u) ? (r0 - 1u) : 0u;
  const uint32_t hi = (r1 + 1u < EhGpuDynState::kNumDynRegions) ? (r1 + 1u) : (EhGpuDynState::kNumDynRegions - 1u);
  const uint32_t until = s_dyn.frame_num + ttl;
  for (uint32_t r = lo; r <= hi; ++r) {
    if (s_dyn.dyn_region_hot_until[r] < until) s_dyn.dyn_region_hot_until[r] = until;
  }
}

inline bool is_dyn_region_hot(uint32_t phys, uint32_t bytes) noexcept {
  if (bytes == 0u || phys >= 0x20000000u) return false;
  const uint32_t end = (phys + bytes > 0x20000000u) ? 0x20000000u : (phys + bytes);
  const uint32_t r0 = phys >> EhGpuDynState::kDynRegionShift;
  const uint32_t r1 = (end - 1u) >> EhGpuDynState::kDynRegionShift;
  for (uint32_t r = r0; r <= r1; ++r) {
    if (s_dyn.dyn_region_hot_until[r] >= s_dyn.frame_num) return true;
  }
  return false;
}

constexpr size_t kMaxDynTrackEntries = 16384u;
constexpr size_t kDynTrackPruneTarget = 12288u;

void prune_dyn_track_to_cap(size_t cap) {
  if (s_dyn.dyn_track.size() <= cap) return;
  for (auto it = s_dyn.dyn_track.begin(); it != s_dyn.dyn_track.end();) {
    if (s_dyn.frame_num > it->second.last_seen_frame + 300u && it->second.dynamic_ttl < 0x40000000u) {
      it = s_dyn.dyn_track.erase(it);
    } else {
      ++it;
    }
  }
  if (s_dyn.dyn_track.size() <= cap) return;
  std::vector<std::pair<uint32_t, uint32_t>> victims;
  victims.reserve(s_dyn.dyn_track.size());
  for (const auto& kv : s_dyn.dyn_track) {
    const uint32_t rank = (kv.second.dynamic_ttl >= 0x40000000u)
                              ? (0x80000000u | (kv.second.last_seen_frame & 0x7FFFFFFFu))
                              : (kv.second.last_seen_frame & 0x7FFFFFFFu);
    victims.push_back({rank, kv.first});
  }
  const size_t to_remove = s_dyn.dyn_track.size() - cap;
  std::nth_element(victims.begin(), victims.begin() + static_cast<ptrdiff_t>(to_remove), victims.end());
  for (size_t i = 0; i < to_remove; ++i) {
    s_dyn.dyn_track.erase(victims[i].second);
  }
}

uint64_t hash_guest_u32_fast(const uint32_t* data, uint32_t count) noexcept {
  uint32_t i = 0;
  uint32_t h0 = 0x811C9DC5u, h1 = 0x9E3779B9u, h2 = 0x85EBCA6Bu, h3 = 0xC2B2AE35u;
#if defined(__wasm_simd128__)
  v128_t a0 = wasm_i32x4_make(static_cast<int32_t>(h0), static_cast<int32_t>(h1),
                              static_cast<int32_t>(h2), static_cast<int32_t>(h3));
  v128_t a1 = wasm_i32x4_make(static_cast<int32_t>(0x27D4EB2Du), static_cast<int32_t>(0x165667B1u),
                              static_cast<int32_t>(0x94D049BBu), static_cast<int32_t>(0xBF58476Du));
  v128_t a2 = wasm_i32x4_make(static_cast<int32_t>(0x6C62272Eu), static_cast<int32_t>(0xA5A3564Eu),
                              static_cast<int32_t>(0x517CC1B7u), static_cast<int32_t>(0x243F6A88u));
  v128_t a3 = wasm_i32x4_make(static_cast<int32_t>(0x85A308D3u), static_cast<int32_t>(0x13198A2Eu),
                              static_cast<int32_t>(0x03707344u), static_cast<int32_t>(0xA4093822u));
  const v128_t mul = wasm_i32x4_splat(static_cast<int32_t>(0x01000193u));
  for (; i + 16u <= count; i += 16u) {
    a0 = wasm_i32x4_mul(wasm_v128_xor(a0, wasm_v128_load(data + i + 0u)), mul);
    a1 = wasm_i32x4_mul(wasm_v128_xor(a1, wasm_v128_load(data + i + 4u)), mul);
    a2 = wasm_i32x4_mul(wasm_v128_xor(a2, wasm_v128_load(data + i + 8u)), mul);
    a3 = wasm_i32x4_mul(wasm_v128_xor(a3, wasm_v128_load(data + i + 12u)), mul);
    a0 = wasm_v128_xor(a0, wasm_u32x4_shr(a0, 13));
    a1 = wasm_v128_xor(a1, wasm_u32x4_shr(a1, 13));
    a2 = wasm_v128_xor(a2, wasm_u32x4_shr(a2, 13));
    a3 = wasm_v128_xor(a3, wasm_u32x4_shr(a3, 13));
  }
  v128_t acc = wasm_v128_xor(wasm_i32x4_mul(wasm_v128_xor(a0, a1), mul),
                             wasm_i32x4_mul(wasm_v128_xor(a2, a3), mul));
  acc = wasm_v128_xor(acc, wasm_u32x4_shr(acc, 13));
  for (; i + 4u <= count; i += 4u) {
    acc = wasm_i32x4_mul(wasm_v128_xor(acc, wasm_v128_load(data + i)), mul);
    acc = wasm_v128_xor(acc, wasm_u32x4_shr(acc, 13));
  }
  h0 = static_cast<uint32_t>(wasm_i32x4_extract_lane(acc, 0));
  h1 = static_cast<uint32_t>(wasm_i32x4_extract_lane(acc, 1));
  h2 = static_cast<uint32_t>(wasm_i32x4_extract_lane(acc, 2));
  h3 = static_cast<uint32_t>(wasm_i32x4_extract_lane(acc, 3));
#else
  for (; i + 4u <= count; i += 4u) {
    h0 = (h0 ^ data[i + 0u]) * 0x01000193u;
    h0 ^= h0 >> 13;
    h1 = (h1 ^ data[i + 1u]) * 0x01000193u;
    h1 ^= h1 >> 13;
    h2 = (h2 ^ data[i + 2u]) * 0x01000193u;
    h2 ^= h2 >> 13;
    h3 = (h3 ^ data[i + 3u]) * 0x01000193u;
    h3 ^= h3 >> 13;
  }
#endif
  for (; i < count; ++i) {
    h0 = (h0 ^ data[i]) * 0x01000193u;
    h0 ^= h0 >> 13;
  }
  uint64_t lo = (static_cast<uint64_t>(h0) << 32) | static_cast<uint64_t>(h1);
  uint64_t hi = (static_cast<uint64_t>(h2) << 32) | static_cast<uint64_t>(h3);
  uint64_t out = (lo ^ (hi * 0x9E3779B97F4A7C15ull)) ^ static_cast<uint64_t>(count);
  return out ? out : 1ull;
}

std::vector<uint8_t> extract_vs_vslots(const uint32_t* ucode, uint32_t dwords) {
  std::vector<uint8_t> slots;
  if (!ucode || dwords < 3u) return slots;
  uint32_t cf_pair_bound = dwords / 3u;
  for (uint32_t i = 0; i < cf_pair_bound; ++i) {
    const uint32_t base = i * 3u;
    const uint32_t w0 = ucode[base];
    const uint32_t w1 = ucode[base + 1u];
    const uint32_t w2 = ucode[base + 2u];
    const uint32_t a_op = ((w1 & 0xFFFFu) >> 12) & 0xFu;
    const uint32_t b_d0 = (w1 >> 16) | (w2 << 16);
    const uint32_t b_op = (w2 >> 28) & 0xFu;
    if (is_cf_exec(a_op)) cf_pair_bound = std::min(cf_pair_bound, w0 & 0xFFFu);
    if (is_cf_exec(b_op)) cf_pair_bound = std::min(cf_pair_bound, b_d0 & 0xFFFu);
  }
  uint64_t mask_lo = 0;
  uint32_t mask_hi = 0;
  auto scan_cf = [&](uint32_t op, uint32_t d0) {
    if (!is_cf_exec(op)) return;
    const uint32_t exec_addr = d0 & 0xFFFu;
    const uint32_t exec_count = (d0 >> 12) & 0x7u;
    const uint32_t seq = (d0 >> 16) & 0xFFFu;
    for (uint32_t k = 0; k < exec_count; ++k) {
      if (((seq >> (k * 2u)) & 1u) == 0) continue;
      const uint32_t instr_base = (exec_addr + k) * 3u;
      if (instr_base + 2u >= dwords) break;
      const uint32_t fw0 = ucode[instr_base];
      const uint32_t fw1 = ucode[instr_base + 1u];
      if ((fw0 & 0x1Fu) == 0u && ((fw1 >> 30) & 1u) == 0u) {
        const uint32_t slot = ((fw0 >> 20) & 0x1Fu) * 3u + ((fw0 >> 25) & 0x3u);
        if (slot < 64u) mask_lo |= (1ull << slot);
        else if (slot < 96u) mask_hi |= (1u << (slot - 64u));
      }
    }
  };
  for (uint32_t i = 0; i < cf_pair_bound; ++i) {
    const uint32_t base = i * 3u;
    const uint32_t w0 = ucode[base];
    const uint32_t w1 = ucode[base + 1u];
    const uint32_t w2 = ucode[base + 2u];
    scan_cf(((w1 & 0xFFFFu) >> 12) & 0xFu, w0);
    scan_cf((w2 >> 28) & 0xFu, (w1 >> 16) | (w2 << 16));
  }
  for (uint32_t s = 0; s < 64u; ++s) {
    if ((mask_lo >> s) & 1ull) slots.push_back(static_cast<uint8_t>(s));
  }
  for (uint32_t s = 0; s < 32u; ++s) {
    if ((mask_hi >> s) & 1u) slots.push_back(static_cast<uint8_t>(64u + s));
  }
  return slots;
}

std::vector<uint8_t> extract_vs_tslots(const uint32_t* ucode, uint32_t dwords) {
  std::vector<uint8_t> slots;
  if (!ucode || dwords < 3u) return slots;
  uint32_t cf_pair_bound = dwords / 3u;
  for (uint32_t i = 0; i < cf_pair_bound; ++i) {
    const uint32_t base = i * 3u;
    const uint32_t w0 = ucode[base];
    const uint32_t w1 = ucode[base + 1u];
    const uint32_t w2 = ucode[base + 2u];
    const uint32_t a_op = ((w1 & 0xFFFFu) >> 12) & 0xFu;
    const uint32_t b_d0 = (w1 >> 16) | (w2 << 16);
    const uint32_t b_op = (w2 >> 28) & 0xFu;
    if (is_cf_exec(a_op)) cf_pair_bound = std::min(cf_pair_bound, w0 & 0xFFFu);
    if (is_cf_exec(b_op)) cf_pair_bound = std::min(cf_pair_bound, b_d0 & 0xFFFu);
  }
  uint32_t mask = 0;
  auto scan_cf = [&](uint32_t op, uint32_t d0) {
    if (!is_cf_exec(op)) return;
    const uint32_t exec_addr = d0 & 0xFFFu;
    const uint32_t exec_count = (d0 >> 12) & 0x7u;
    const uint32_t seq = (d0 >> 16) & 0xFFFu;
    for (uint32_t k = 0; k < exec_count; ++k) {
      if (((seq >> (k * 2u)) & 1u) == 0) continue;
      const uint32_t instr_base = (exec_addr + k) * 3u;
      if (instr_base + 2u >= dwords) break;
      const uint32_t fw0 = ucode[instr_base];
      if ((fw0 & 0x1Fu) == 1u) {
        const uint32_t slot = (fw0 >> 20) & 0x1Fu;
        mask |= (1u << slot);
      }
    }
  };
  for (uint32_t i = 0; i < cf_pair_bound; ++i) {
    const uint32_t base = i * 3u;
    const uint32_t w0 = ucode[base];
    const uint32_t w1 = ucode[base + 1u];
    const uint32_t w2 = ucode[base + 2u];
    scan_cf(((w1 & 0xFFFFu) >> 12) & 0xFu, w0);
    scan_cf((w2 >> 28) & 0xFu, (w1 >> 16) | (w2 << 16));
  }
  for (uint32_t s = 0; s < 32u; ++s) {
    if ((mask >> s) & 1u) slots.push_back(static_cast<uint8_t>(s));
  }
  return slots;
}

inline uint32_t linear_vs_tex_bpb(uint32_t fmt) noexcept {
  switch (fmt) {
    case 38u: return 16u;
    case 26u: case 29u: case 32u: case 37u: return 8u;
    case 10u: case 24u: case 27u: case 30u: return 2u;
    case 2u: case 8u: case 9u: return 1u;
    default: return 4u;
  }
}

bool vs_uses_memexport(const uint32_t* ucode, uint32_t dwords) {
  if (!ucode || dwords < 3u) return false;
  uint32_t cf_pair_bound = dwords / 3u;
  for (uint32_t i = 0; i < cf_pair_bound; ++i) {
    const uint32_t base = i * 3u;
    const uint32_t w0 = ucode[base];
    const uint32_t w1 = ucode[base + 1u];
    const uint32_t w2 = ucode[base + 2u];
    const uint32_t a_op = ((w1 & 0xFFFFu) >> 12) & 0xFu;
    const uint32_t b_d0 = (w1 >> 16) | (w2 << 16);
    const uint32_t b_op = (w2 >> 28) & 0xFu;
    if (is_cf_exec(a_op)) cf_pair_bound = std::min(cf_pair_bound, w0 & 0xFFFu);
    if (is_cf_exec(b_op)) cf_pair_bound = std::min(cf_pair_bound, b_d0 & 0xFFFu);
  }
  auto check_cf = [&](uint32_t op, uint32_t d0, uint32_t d1) -> bool {
    if (op == 12u && (((d1 >> 9) & 3u) == 3u)) return true;
    if (!is_cf_exec(op)) return false;
    const uint32_t exec_addr = d0 & 0xFFFu;
    const uint32_t exec_count = (d0 >> 12) & 0x7u;
    const uint32_t seq = (d0 >> 16) & 0xFFFu;
    for (uint32_t k = 0; k < exec_count; ++k) {
      if (((seq >> (k * 2u)) & 1u) != 0) continue;
      const uint32_t instr_base = (exec_addr + k) * 3u;
      if (instr_base + 2u >= dwords) break;
      const uint32_t aw0 = ucode[instr_base];
      if (((aw0 >> 15) & 1u) != 0u) {
        const uint32_t vdest = aw0 & 0x3Fu;
        if (vdest >= 32u && vdest <= 37u) return true;
      }
    }
    return false;
  };
  for (uint32_t i = 0; i < cf_pair_bound; ++i) {
    const uint32_t base = i * 3u;
    const uint32_t w0 = ucode[base];
    const uint32_t w1 = ucode[base + 1u];
    const uint32_t w2 = ucode[base + 2u];
    const uint32_t a_d1 = w1 & 0xFFFFu;
    const uint32_t b_d0 = (w1 >> 16) | (w2 << 16);
    const uint32_t b_d1 = w2 >> 16;
    if (check_cf((a_d1 >> 12) & 0xFu, w0, a_d1)) return true;
    if (check_cf((b_d1 >> 12) & 0xFu, b_d0, b_d1)) return true;
  }
  return false;
}

inline float me_unpack_sbits(uint32_t u, uint32_t bits, bool is_signed, bool is_norm) noexcept {
  const uint32_t mask = (bits >= 32u) ? 0xFFFFFFFFu : ((1u << bits) - 1u);
  const uint32_t v = u & mask;
  if (is_signed) {
    const uint32_t shift = 32u - bits;
    const int32_t s = static_cast<int32_t>(v << shift) >> shift;
    const float fs = static_cast<float>(s);
    if (!is_norm) return fs;
    const float denom = static_cast<float>((1u << (bits - 1u)) - 1u);
    return std::max(fs / denom, -1.0f);
  }
  const float fu = static_cast<float>(v);
  if (!is_norm) return fu;
  return fu / static_cast<float>(mask);
}

inline uint32_t me_pack_bits(float v, uint32_t bits, uint32_t num_fmt) noexcept {
  const uint32_t mask = (bits >= 32u) ? 0xFFFFFFFFu : ((1u << bits) - 1u);
  if (!std::isfinite(v)) v = 0.0f;
  switch (num_fmt) {
    case 0u: {
      const float c = std::clamp(v, 0.0f, 1.0f);
      return static_cast<uint32_t>(std::floor(c * static_cast<float>(mask) + 0.5f)) & mask;
    }
    case 1u: {
      const float max_s = static_cast<float>((1u << (bits - 1u)) - 1u);
      const float c = std::clamp(v, -1.0f, 1.0f);
      const int32_t iv = static_cast<int32_t>(std::round(c * max_s));
      return static_cast<uint32_t>(iv) & mask;
    }
    case 2u: {
      const float max_u = static_cast<float>(mask);
      const float c = std::clamp(v, 0.0f, max_u);
      return static_cast<uint32_t>(std::floor(c + 0.5f)) & mask;
    }
    case 3u: {
      const int32_t max_s = static_cast<int32_t>((1u << (bits - 1u)) - 1u);
      const int32_t min_s = -max_s - 1;
      const float c = std::clamp(v, static_cast<float>(min_s), static_cast<float>(max_s));
      const int32_t iv = static_cast<int32_t>(std::round(c));
      return static_cast<uint32_t>(iv) & mask;
    }
    default: {
      return static_cast<uint32_t>(std::clamp(v, 0.0f, static_cast<float>(mask))) & mask;
    }
  }
}

void flush_memexport_burst(uint8_t* base, const float eA[4], const float eM[5][4], uint32_t eM_mask) noexcept {
  if (eM_mask == 0u) return;
  const uint32_t ea0 = f32_to_bits(eA[0]);
  const uint32_t ea1 = f32_to_bits(eA[1]);
  const uint32_t ea2 = f32_to_bits(eA[2]);
  const uint32_t ea3 = f32_to_bits(eA[3]);
  if (((ea0 >> 30) & 3u) != 1u) return;
  if ((ea1 & 0xFF800000u) != 0x4B000000u) return;

  const uint32_t base_phys = ((ea0 & 0x3FFFFFFFu) << 2) & 0x1FFFFFFFu;
  const uint32_t start_elem = ea1 & 0x7FFFFFu;
  const uint32_t endian = ea2 & 7u;
  const uint32_t fmt = (ea2 >> 8) & 0x3Fu;
  const uint32_t num_fmt = (ea2 >> 16) & 7u;
  const bool rb_swap = ((ea2 >> 19) & 1u) != 0u;
  const uint32_t index_count = ea3 & 0x7FFFFFu;
  if (base_phys == 0u || index_count == 0u) return;

  uint32_t elem_bytes = 0u;
  switch (fmt) {
    case 2u: elem_bytes = 1u; break;
    case 10u: case 24u: case 30u: elem_bytes = 2u; break;
    case 6u: case 7u: case 16u: case 17u: case 25u: case 31u: case 33u: case 36u: elem_bytes = 4u; break;
    case 26u: case 32u: case 34u: case 37u: elem_bytes = 8u; break;
    case 57u: elem_bytes = 12u; break;
    case 35u: case 38u: elem_bytes = 16u; break;
    default: return;
  }

  for (uint32_t m = 0u; m < 5u; ++m) {
    if (((eM_mask >> m) & 1u) == 0u) continue;
    const uint32_t elem_idx = start_elem + m;
    if (elem_idx >= index_count) continue;
    const uint32_t dst_phys = base_phys + elem_idx * elem_bytes;
    if (dst_phys < base_phys || dst_phys + elem_bytes > 0x20000000u) continue;

    float v0 = eM[m][0], v1 = eM[m][1], v2 = eM[m][2], v3 = eM[m][3];
    if (rb_swap) std::swap(v0, v2);

    uint32_t out_w[4] = {0u, 0u, 0u, 0u};
    uint8_t out_small[4] = {0u, 0u, 0u, 0u};
    switch (fmt) {
      case 2u:
        out_small[0] = static_cast<uint8_t>(me_pack_bits(v0, 8u, num_fmt));
        break;
      case 10u: {
        const uint8_t b0 = static_cast<uint8_t>(me_pack_bits(v0, 8u, num_fmt));
        const uint8_t b1 = static_cast<uint8_t>(me_pack_bits(v1, 8u, num_fmt));
        if (endian == 1u) { out_small[0] = b1; out_small[1] = b0; }
        else { out_small[0] = b0; out_small[1] = b1; }
        break;
      }
      case 24u:
      case 30u: {
        const uint16_t h0 = (fmt == 30u || num_fmt == 7u) ? f32_to_f16(v0)
                                                          : static_cast<uint16_t>(me_pack_bits(v0, 16u, num_fmt));
        if (endian == 1u) {
          out_small[0] = static_cast<uint8_t>(h0 >> 8);
          out_small[1] = static_cast<uint8_t>(h0 & 0xFFu);
        } else {
          out_small[0] = static_cast<uint8_t>(h0 & 0xFFu);
          out_small[1] = static_cast<uint8_t>(h0 >> 8);
        }
        break;
      }
      case 6u:
        out_w[0] = me_pack_bits(v0, 8u, num_fmt) | (me_pack_bits(v1, 8u, num_fmt) << 8) |
                   (me_pack_bits(v2, 8u, num_fmt) << 16) | (me_pack_bits(v3, 8u, num_fmt) << 24);
        break;
      case 7u:
        out_w[0] = me_pack_bits(v0, 10u, num_fmt) | (me_pack_bits(v1, 10u, num_fmt) << 10) |
                   (me_pack_bits(v2, 10u, num_fmt) << 20) | (me_pack_bits(v3, 2u, num_fmt) << 30);
        break;
      case 16u:
        out_w[0] = me_pack_bits(v0, 11u, num_fmt) | (me_pack_bits(v1, 11u, num_fmt) << 11) |
                   (me_pack_bits(v2, 10u, num_fmt) << 22);
        break;
      case 17u:
        out_w[0] = me_pack_bits(v0, 10u, num_fmt) | (me_pack_bits(v1, 11u, num_fmt) << 10) |
                   (me_pack_bits(v2, 11u, num_fmt) << 21);
        break;
      case 25u:
        out_w[0] = me_pack_bits(v0, 16u, num_fmt) | (me_pack_bits(v1, 16u, num_fmt) << 16);
        break;
      case 26u:
        out_w[0] = me_pack_bits(v0, 16u, num_fmt) | (me_pack_bits(v1, 16u, num_fmt) << 16);
        out_w[1] = me_pack_bits(v2, 16u, num_fmt) | (me_pack_bits(v3, 16u, num_fmt) << 16);
        break;
      case 31u:
        out_w[0] = static_cast<uint32_t>(f32_to_f16(v0)) | (static_cast<uint32_t>(f32_to_f16(v1)) << 16);
        break;
      case 32u:
        out_w[0] = static_cast<uint32_t>(f32_to_f16(v0)) | (static_cast<uint32_t>(f32_to_f16(v1)) << 16);
        out_w[1] = static_cast<uint32_t>(f32_to_f16(v2)) | (static_cast<uint32_t>(f32_to_f16(v3)) << 16);
        break;
      case 33u:
        out_w[0] = (num_fmt == 7u) ? f32_to_bits(v0) : me_pack_bits(v0, 32u, num_fmt);
        break;
      case 34u:
        out_w[0] = (num_fmt == 7u) ? f32_to_bits(v0) : me_pack_bits(v0, 32u, num_fmt);
        out_w[1] = (num_fmt == 7u) ? f32_to_bits(v1) : me_pack_bits(v1, 32u, num_fmt);
        break;
      case 35u:
        out_w[0] = (num_fmt == 7u) ? f32_to_bits(v0) : me_pack_bits(v0, 32u, num_fmt);
        out_w[1] = (num_fmt == 7u) ? f32_to_bits(v1) : me_pack_bits(v1, 32u, num_fmt);
        out_w[2] = (num_fmt == 7u) ? f32_to_bits(v2) : me_pack_bits(v2, 32u, num_fmt);
        out_w[3] = (num_fmt == 7u) ? f32_to_bits(v3) : me_pack_bits(v3, 32u, num_fmt);
        break;
      case 36u:
        out_w[0] = f32_to_bits(v0);
        break;
      case 37u:
        out_w[0] = f32_to_bits(v0);
        out_w[1] = f32_to_bits(v1);
        break;
      case 38u:
        out_w[0] = f32_to_bits(v0);
        out_w[1] = f32_to_bits(v1);
        out_w[2] = f32_to_bits(v2);
        out_w[3] = f32_to_bits(v3);
        break;
      case 57u:
        out_w[0] = f32_to_bits(v0);
        out_w[1] = f32_to_bits(v1);
        out_w[2] = f32_to_bits(v2);
        break;
      default:
        continue;
    }

    uint8_t* dst = guest_ptr(base, kGuestPhysStart | dst_phys);
    if (elem_bytes < 4u) {
      std::memcpy(dst, out_small, elem_bytes);
    } else {
      const uint32_t nw = elem_bytes >> 2;
      if (endian >= 1u && endian <= 3u) {
        for (uint32_t k = 0u; k < nw; ++k) out_w[k] = gpu_swap32(out_w[k], endian);
      } else if (endian == 4u && (nw & 1u) == 0u) {
        for (uint32_t k = 0u; k < nw; k += 2u) {
          const uint32_t a = bswap32(out_w[k]);
          const uint32_t b = bswap32(out_w[k + 1u]);
          out_w[k] = b;
          out_w[k + 1u] = a;
        }
      } else if (endian == 5u && nw == 4u) {
        const uint32_t a = bswap32(out_w[0]), b = bswap32(out_w[1]);
        const uint32_t c = bswap32(out_w[2]), d = bswap32(out_w[3]);
        out_w[0] = d; out_w[1] = c; out_w[2] = b; out_w[3] = a;
      }
      std::memcpy(dst, out_w, elem_bytes);
    }
    ++s_dyn.memexport_writes;
    s_dyn.memexport_bytes += elem_bytes;
  }
}

void execute_memexport_vs(uint8_t* base, const uint32_t* ucode, uint32_t dwords,
                          const uint32_t* regs, uint32_t initiator,
                          uint32_t dma_base, uint32_t dma_size) {
  if (!ucode || dwords < 3u) return;
  const uint32_t num_indices = (initiator >> 16) & 0xFFFFu;
  if (num_indices == 0u) return;
  const uint32_t source_select = (initiator >> 6) & 3u;
  const bool idx_is_32 = ((initiator >> 11) & 1u) != 0u;
  const uint32_t idx_endian = (dma_size >> 30) & 3u;
  const uint32_t dma_phys = dma_base & 0x1FFFFFFFu;
  const bool reset_ena = ((regs[0x2205u] >> 21) & 1u) != 0u;
  const uint32_t reset_idx = regs[0x2103u];
  const int32_t index_offset = static_cast<int32_t>(regs[0x2102u]);

  uint32_t cf_pair_bound = dwords / 3u;
  for (uint32_t i = 0u; i < cf_pair_bound; ++i) {
    const uint32_t b = i * 3u;
    const uint32_t w0 = ucode[b], w1 = ucode[b + 1u], w2 = ucode[b + 2u];
    const uint32_t a_op = ((w1 & 0xFFFFu) >> 12) & 0xFu;
    const uint32_t b_d0 = (w1 >> 16) | (w2 << 16);
    const uint32_t b_op = (w2 >> 28) & 0xFu;
    if (is_cf_exec(a_op)) cf_pair_bound = std::min(cf_pair_bound, w0 & 0xFFFu);
    if (is_cf_exec(b_op)) cf_pair_bound = std::min(cf_pair_bound, b_d0 & 0xFFFu);
  }
  struct CfOp { uint32_t op, d0, d1; };
  std::vector<CfOp> cfs;
  cfs.reserve(cf_pair_bound * 2u);
  for (uint32_t i = 0u; i < cf_pair_bound; ++i) {
    const uint32_t b = i * 3u;
    const uint32_t w0 = ucode[b], w1 = ucode[b + 1u], w2 = ucode[b + 2u];
    const uint32_t a_d1 = w1 & 0xFFFFu;
    const uint32_t b_d0 = (w1 >> 16) | (w2 << 16);
    const uint32_t b_d1 = w2 >> 16;
    cfs.push_back(CfOp{(a_d1 >> 12) & 0xFu, w0, a_d1});
    cfs.push_back(CfOp{(b_d1 >> 12) & 0xFu, b_d0, b_d1});
  }
  if (cfs.empty()) return;

  float vc[256][4];
  for (uint32_t i = 0u; i < 256u; ++i) {
    const uint32_t rb = 0x4000u + (i << 2);
    vc[i][0] = bits_to_f32(regs[rb + 0u]);
    vc[i][1] = bits_to_f32(regs[rb + 1u]);
    vc[i][2] = bits_to_f32(regs[rb + 2u]);
    vc[i][3] = bits_to_f32(regs[rb + 3u]);
  }
  auto read_bool = [&](uint32_t bidx) -> bool {
    const uint32_t w = regs[0x4900u + ((bidx >> 5) & 7u)];
    return ((w >> (bidx & 31u)) & 1u) != 0u;
  };
  auto read_vword = [&](uint32_t slot, int32_t dword_idx) -> uint32_t {
    if (slot >= 96u || dword_idx < 0) return 0u;
    const uint32_t rb = 0x4800u + slot * 2u;
    const uint32_t vd0 = regs[rb];
    if ((vd0 & 3u) != 3u) return 0u;
    const uint32_t vd1 = regs[rb + 1u];
    const uint32_t v_dwords = (vd1 >> 2) & 0xFFFFFFu;
    if (static_cast<uint32_t>(dword_idx) >= v_dwords) return 0u;
    const uint32_t v_phys = ((vd0 & ~3u) & 0x1FFFFFFFu) + (static_cast<uint32_t>(dword_idx) << 2);
    if (v_phys + 4u > 0x20000000u) return 0u;
    uint32_t raw = 0u;
    std::memcpy(&raw, guest_ptr(base, kGuestPhysStart | v_phys), 4u);
    return gpu_swap32(raw, vd1 & 3u);
  };

  for (uint32_t vi = 0u; vi < num_indices; ++vi) {
    uint32_t raw_vid = vi;
    if (source_select == 0u) {
      if (dma_phys == 0u) break;
      if (idx_is_32) {
        const uint32_t ip = dma_phys + vi * 4u;
        if (ip + 4u > 0x20000000u) break;
        uint32_t rw = 0u;
        std::memcpy(&rw, guest_ptr(base, kGuestPhysStart | ip), 4u);
        raw_vid = gpu_swap32(rw, idx_endian);
      } else {
        const uint32_t ip = dma_phys + vi * 2u;
        if (ip + 2u > 0x20000000u) break;
        uint16_t rh = 0u;
        std::memcpy(&rh, guest_ptr(base, kGuestPhysStart | ip), 2u);
        if (idx_endian == 1u || idx_endian == 2u) {
          rh = static_cast<uint16_t>((rh >> 8) | (rh << 8));
        }
        raw_vid = rh;
      }
      if (reset_ena && raw_vid == reset_idx) continue;
    } else if (source_select != 2u) {
      break;
    }

    float r[64][4];
    std::memset(r, 0, sizeof(r));
    r[0][0] = static_cast<float>(static_cast<int32_t>(raw_vid) + index_offset);

    float eA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float eM[5][4];
    std::memset(eM, 0, sizeof(eM));
    bool eA_written = false;
    uint32_t eM_mask = 0u;

    float ps = 0.0f;
    bool p0 = false;
    int32_t a0 = 0;
    int32_t aL = 0;
    uint32_t last_vf_slot = 0u, last_vf_stride = 0u, last_vf_src_reg = 0u, last_vf_src_swiz = 0u;
    bool last_vf_round = false;

    uint32_t call_stack[4] = {};
    uint32_t call_sp = 0u;
    int32_t loop_cnt[4] = {};
    int32_t loop_aL[4] = {};
    uint32_t loop_sp = 0u;

    auto read_alu_src = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t op_idx, float out[4]) {
      const bool abs_const = ((w0 >> 7) & 1u) != 0u;
      const bool c0_rel = ((w1 >> 31) & 1u) != 0u;
      const bool c1_rel = ((w1 >> 30) & 1u) != 0u;
      const bool rel_a0 = ((w1 >> 29) & 1u) != 0u;
      const bool s1_t = ((w2 >> 31) & 1u) != 0u;
      const bool s2_t = ((w2 >> 30) & 1u) != 0u;
      const bool s3_t = ((w2 >> 29) & 1u) != 0u;
      const bool is_temp = (op_idx == 1u) ? s1_t : (op_idx == 2u ? s2_t : s3_t);
      const uint32_t raw_reg = (op_idx == 1u) ? ((w2 >> 16) & 0xFFu) : (op_idx == 2u ? ((w2 >> 8) & 0xFFu) : (w2 & 0xFFu));
      const uint32_t swiz = (op_idx == 1u) ? ((w1 >> 16) & 0xFFu) : (op_idx == 2u ? ((w1 >> 8) & 0xFFu) : (w1 & 0xFFu));
      const bool neg = (op_idx == 1u) ? (((w1 >> 26) & 1u) != 0u)
                                      : (op_idx == 2u ? (((w1 >> 25) & 1u) != 0u) : (((w1 >> 24) & 1u) != 0u));
      float base_v[4];
      if (is_temp) {
        int32_t idx = static_cast<int32_t>(raw_reg & 0x3Fu);
        if ((raw_reg & 0x40u) != 0u) idx = std::clamp(idx + aL, 0, 63);
        const bool is_abs = (raw_reg & 0x80u) != 0u;
        for (uint32_t c = 0u; c < 4u; ++c) base_v[c] = is_abs ? std::fabs(r[idx][c]) : r[idx][c];
      } else {
        const bool is_addr = (op_idx == 1u) ? c0_rel : (op_idx == 2u ? (s1_t ? c0_rel : c1_rel) : ((s1_t && s2_t) ? c0_rel : c1_rel));
        int32_t idx = static_cast<int32_t>(raw_reg);
        if (is_addr) idx = std::clamp(idx + (rel_a0 ? a0 : aL), 0, 255);
        for (uint32_t c = 0u; c < 4u; ++c) base_v[c] = abs_const ? std::fabs(vc[idx][c]) : vc[idx][c];
      }
      for (uint32_t c = 0u; c < 4u; ++c) {
        float v = base_v[alu_swiz_comp(swiz, c)];
        out[c] = neg ? -v : v;
      }
    };

    auto exec_clause = [&](const CfOp& cf) {
      const uint32_t exec_addr = cf.d0 & 0xFFFu;
      const uint32_t exec_count = (cf.d0 >> 12) & 0x7u;
      const uint32_t seq = (cf.d0 >> 16) & 0xFFFu;
      for (uint32_t k = 0u; k < exec_count; ++k) {
        const uint32_t ib = (exec_addr + k) * 3u;
        if (ib + 2u >= dwords) break;
        const uint32_t w0 = ucode[ib], w1 = ucode[ib + 1u], w2 = ucode[ib + 2u];
        const bool is_fetch = ((seq >> (k * 2u)) & 1u) != 0u;
        if (is_fetch) {
          const bool is_pred = ((w1 >> 31) & 1u) != 0u;
          const bool pred_cond = ((w2 >> 31) & 1u) != 0u;
          if (is_pred && (p0 != pred_cond)) continue;
          const uint32_t fop = w0 & 0x1Fu;
          if (fop != 0u) continue;
          const uint32_t dst_reg = (w0 >> 12) & 0x3Fu;
          const uint32_t dst_swiz = w1 & 0xFFFu;
          const bool is_mini = ((w1 >> 30) & 1u) != 0u;
          const bool is_signed = ((w1 >> 12) & 1u) != 0u;
          const bool is_norm = ((w1 >> 13) & 1u) == 0u;
          const uint32_t fmt = (w1 >> 16) & 0x3Fu;
          const int32_t exp_adj = sign_extend_6((w1 >> 24) & 0x3Fu);
          const int32_t offset = sign_extend_23((w2 >> 8) & 0x7FFFFFu);
          if (!is_mini) {
            last_vf_slot = ((w0 >> 20) & 0x1Fu) * 3u + ((w0 >> 25) & 0x3u);
            last_vf_src_reg = (w0 >> 5) & 0x3Fu;
            last_vf_src_swiz = (w0 >> 30) & 3u;
            last_vf_round = ((w1 >> 15) & 1u) != 0u;
            last_vf_stride = w2 & 0xFFu;
          }
          const float rf = r[last_vf_src_reg][last_vf_src_swiz];
          const int32_t bidx = static_cast<int32_t>(last_vf_round ? std::floor(rf + 0.5f) : std::floor(rf));
          const int32_t dw_idx = (last_vf_stride > 0u) ? (bidx * static_cast<int32_t>(last_vf_stride) + offset) : offset;

          float fv[4] = {0.0f, 0.0f, 0.0f, 1.0f};
          switch (fmt) {
            case 6u: {
              const uint32_t vw0 = read_vword(last_vf_slot, dw_idx);
              fv[0] = me_unpack_sbits(vw0, 8u, is_signed, is_norm);
              fv[1] = me_unpack_sbits(vw0 >> 8, 8u, is_signed, is_norm);
              fv[2] = me_unpack_sbits(vw0 >> 16, 8u, is_signed, is_norm);
              fv[3] = me_unpack_sbits(vw0 >> 24, 8u, is_signed, is_norm);
              break;
            }
            case 7u: {
              const uint32_t vw0 = read_vword(last_vf_slot, dw_idx);
              fv[0] = me_unpack_sbits(vw0, 10u, is_signed, is_norm);
              fv[1] = me_unpack_sbits(vw0 >> 10, 10u, is_signed, is_norm);
              fv[2] = me_unpack_sbits(vw0 >> 20, 10u, is_signed, is_norm);
              fv[3] = me_unpack_sbits(vw0 >> 30, 2u, is_signed, is_norm);
              break;
            }
            case 16u: {
              const uint32_t vw0 = read_vword(last_vf_slot, dw_idx);
              fv[0] = me_unpack_sbits(vw0, 11u, is_signed, is_norm);
              fv[1] = me_unpack_sbits(vw0 >> 11, 11u, is_signed, is_norm);
              fv[2] = me_unpack_sbits(vw0 >> 22, 10u, is_signed, is_norm);
              break;
            }
            case 17u: {
              const uint32_t vw0 = read_vword(last_vf_slot, dw_idx);
              fv[0] = me_unpack_sbits(vw0, 10u, is_signed, is_norm);
              fv[1] = me_unpack_sbits(vw0 >> 10, 11u, is_signed, is_norm);
              fv[2] = me_unpack_sbits(vw0 >> 21, 11u, is_signed, is_norm);
              break;
            }
            case 25u: {
              const uint32_t vw0 = read_vword(last_vf_slot, dw_idx);
              fv[0] = me_unpack_sbits(vw0, 16u, is_signed, is_norm);
              fv[1] = me_unpack_sbits(vw0 >> 16, 16u, is_signed, is_norm);
              break;
            }
            case 26u: {
              const uint32_t vw0 = read_vword(last_vf_slot, dw_idx);
              const uint32_t vw1 = read_vword(last_vf_slot, dw_idx + 1);
              fv[0] = me_unpack_sbits(vw0, 16u, is_signed, is_norm);
              fv[1] = me_unpack_sbits(vw0 >> 16, 16u, is_signed, is_norm);
              fv[2] = me_unpack_sbits(vw1, 16u, is_signed, is_norm);
              fv[3] = me_unpack_sbits(vw1 >> 16, 16u, is_signed, is_norm);
              break;
            }
            case 31u: {
              const uint32_t vw0 = read_vword(last_vf_slot, dw_idx);
              fv[0] = f16_to_f32(static_cast<uint16_t>(vw0 & 0xFFFFu));
              fv[1] = f16_to_f32(static_cast<uint16_t>(vw0 >> 16));
              break;
            }
            case 32u: {
              const uint32_t vw0 = read_vword(last_vf_slot, dw_idx);
              const uint32_t vw1 = read_vword(last_vf_slot, dw_idx + 1);
              fv[0] = f16_to_f32(static_cast<uint16_t>(vw0 & 0xFFFFu));
              fv[1] = f16_to_f32(static_cast<uint16_t>(vw0 >> 16));
              fv[2] = f16_to_f32(static_cast<uint16_t>(vw1 & 0xFFFFu));
              fv[3] = f16_to_f32(static_cast<uint16_t>(vw1 >> 16));
              break;
            }
            case 33u: {
              const uint32_t vw0 = read_vword(last_vf_slot, dw_idx);
              fv[0] = is_signed ? static_cast<float>(static_cast<int32_t>(vw0)) : static_cast<float>(vw0);
              break;
            }
            case 34u: {
              const uint32_t vw0 = read_vword(last_vf_slot, dw_idx);
              const uint32_t vw1 = read_vword(last_vf_slot, dw_idx + 1);
              fv[0] = is_signed ? static_cast<float>(static_cast<int32_t>(vw0)) : static_cast<float>(vw0);
              fv[1] = is_signed ? static_cast<float>(static_cast<int32_t>(vw1)) : static_cast<float>(vw1);
              break;
            }
            case 35u: {
              for (int c = 0; c < 4; ++c) {
                const uint32_t vw = read_vword(last_vf_slot, dw_idx + c);
                fv[c] = is_signed ? static_cast<float>(static_cast<int32_t>(vw)) : static_cast<float>(vw);
              }
              break;
            }
            case 36u:
              fv[0] = bits_to_f32(read_vword(last_vf_slot, dw_idx));
              break;
            case 37u:
              fv[0] = bits_to_f32(read_vword(last_vf_slot, dw_idx));
              fv[1] = bits_to_f32(read_vword(last_vf_slot, dw_idx + 1));
              break;
            case 38u:
              for (int c = 0; c < 4; ++c) fv[c] = bits_to_f32(read_vword(last_vf_slot, dw_idx + c));
              break;
            case 57u:
              for (int c = 0; c < 3; ++c) fv[c] = bits_to_f32(read_vword(last_vf_slot, dw_idx + c));
              break;
            default:
              break;
          }
          if (exp_adj != 0) {
            const float sc = std::ldexp(1.0f, exp_adj);
            for (int c = 0; c < 4; ++c) fv[c] *= sc;
          }
          for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t sel = (dst_swiz >> (c * 3u)) & 7u;
            if (sel <= 3u) r[dst_reg][c] = fv[sel];
            else if (sel == 4u) r[dst_reg][c] = 0.0f;
            else if (sel == 5u) r[dst_reg][c] = 1.0f;
          }
          continue;
        }

        const bool is_pred = ((w1 >> 28) & 1u) != 0u;
        const bool pred_cond = ((w1 >> 27) & 1u) != 0u;
        if (is_pred && (p0 != pred_cond)) continue;

        const uint32_t v_dest = w0 & 0x3Fu;
        const bool v_dest_rel = ((w0 >> 6) & 1u) != 0u;
        const bool abs_const = ((w0 >> 7) & 1u) != 0u;
        const uint32_t s_dest = (w0 >> 8) & 0x3Fu;
        const bool s_dest_rel = ((w0 >> 14) & 1u) != 0u;
        const bool is_export = ((w0 >> 15) & 1u) != 0u;
        const uint32_t raw_vmask = (w0 >> 16) & 0xFu;
        const uint32_t raw_smask = (w0 >> 20) & 0xFu;
        const bool v_clamp = ((w0 >> 24) & 1u) != 0u;
        const bool s_clamp = ((w0 >> 25) & 1u) != 0u;
        const uint32_t s_opc = (w0 >> 26) & 0x3Fu;
        const uint32_t v_opc = (w2 >> 24) & 0x1Fu;

        const uint32_t v_mask = is_export ? (raw_vmask & ~raw_smask) : raw_vmask;
        const uint32_t s_mask = is_export ? (raw_smask & ~raw_vmask) : raw_smask;
        const uint32_t c0_mask = (is_export && s_dest_rel) ? (0xFu & ~(raw_vmask | raw_smask)) : 0u;
        const uint32_t c1_mask = is_export ? (raw_vmask & raw_smask) : 0u;

        const bool v_side = (v_opc >= 20u && v_opc <= 29u && v_opc != 28u);
        const bool run_vec = (v_mask != 0u) || v_side;
        const bool run_scal = (s_mask != 0u) || (s_opc != 50u);
        if (!run_vec && !run_scal && !c0_mask && !c1_mask) continue;

        float v_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (run_vec) {
          float s0[4], s1[4] = {}, s2[4] = {};
          read_alu_src(w0, w1, w2, 1u, s0);
          const bool need_s1 = (v_opc != 8u && v_opc != 9u && v_opc != 10u && v_opc != 19u);
          const bool need_s2 = (v_opc == 11u || v_opc == 12u || v_opc == 13u || v_opc == 14u || v_opc == 17u);
          if (need_s1) read_alu_src(w0, w1, w2, 2u, s1);
          if (need_s2) read_alu_src(w0, w1, w2, 3u, s2);
          switch (v_opc) {
            case 0u: for (int c = 0; c < 4; ++c) v_res[c] = xe_add_f32(s0[c], s1[c]); break;
            case 1u: for (int c = 0; c < 4; ++c) v_res[c] = xe_mul_f32(s0[c], s1[c]); break;
            case 2u: for (int c = 0; c < 4; ++c) v_res[c] = xe_max_f32(s0[c], s1[c]); break;
            case 3u: for (int c = 0; c < 4; ++c) v_res[c] = std::min(s0[c], s1[c]); break;
            case 4u: for (int c = 0; c < 4; ++c) v_res[c] = (s0[c] == s1[c]) ? 1.0f : 0.0f; break;
            case 5u: for (int c = 0; c < 4; ++c) v_res[c] = (s0[c] > s1[c]) ? 1.0f : 0.0f; break;
            case 6u: for (int c = 0; c < 4; ++c) v_res[c] = (s0[c] >= s1[c]) ? 1.0f : 0.0f; break;
            case 7u: for (int c = 0; c < 4; ++c) v_res[c] = (s0[c] != s1[c]) ? 1.0f : 0.0f; break;
            case 8u: for (int c = 0; c < 4; ++c) v_res[c] = s0[c] - std::floor(s0[c]); break;
            case 9u: for (int c = 0; c < 4; ++c) v_res[c] = std::trunc(s0[c]); break;
            case 10u: for (int c = 0; c < 4; ++c) v_res[c] = std::floor(s0[c]); break;
            case 11u: for (int c = 0; c < 4; ++c) v_res[c] = xe_mad_f32(s0[c], s1[c], s2[c]); break;
            case 12u: for (int c = 0; c < 4; ++c) v_res[c] = (s0[c] == 0.0f) ? s1[c] : s2[c]; break;
            case 13u: for (int c = 0; c < 4; ++c) v_res[c] = (s0[c] >= 0.0f) ? s1[c] : s2[c]; break;
            case 14u: for (int c = 0; c < 4; ++c) v_res[c] = (s0[c] > 0.0f) ? s1[c] : s2[c]; break;
            case 15u: {
              const float d = xe_mul_f32(s0[0], s1[0]) + xe_mul_f32(s0[1], s1[1]) +
                              xe_mul_f32(s0[2], s1[2]) + xe_mul_f32(s0[3], s1[3]);
              v_res[0] = v_res[1] = v_res[2] = v_res[3] = d;
              break;
            }
            case 16u: {
              const float d = xe_mul_f32(s0[0], s1[0]) + xe_mul_f32(s0[1], s1[1]) + xe_mul_f32(s0[2], s1[2]);
              v_res[0] = v_res[1] = v_res[2] = v_res[3] = d;
              break;
            }
            case 17u: {
              const float d = xe_mul_f32(s0[0], s1[0]) + xe_mul_f32(s0[1], s1[1]) + s2[0];
              v_res[0] = v_res[1] = v_res[2] = v_res[3] = d;
              break;
            }
            case 19u: {
              const float m = std::max(std::max(s0[0], s0[1]), std::max(s0[2], s0[3]));
              v_res[0] = v_res[1] = v_res[2] = v_res[3] = m;
              break;
            }
            case 20u: case 21u: case 22u: case 23u: {
              auto cmp = [&](float x) -> bool {
                if (v_opc == 20u) return x == 0.0f;
                if (v_opc == 21u) return x != 0.0f;
                if (v_opc == 22u) return x > 0.0f;
                return x >= 0.0f;
              };
              p0 = (s0[3] == 0.0f) && cmp(s1[3]);
              const float rv = ((s0[0] == 0.0f) && cmp(s1[0])) ? 0.0f : (s0[0] + 1.0f);
              v_res[0] = v_res[1] = v_res[2] = v_res[3] = rv;
              break;
            }
            case 29u:
              a0 = std::clamp(static_cast<int32_t>(std::floor(s0[3] + 0.5f)), -256, 255);
              for (int c = 0; c < 4; ++c) v_res[c] = std::max(s0[c], s1[c]);
              break;
            default:
              break;
          }
          if (v_clamp) {
            for (int c = 0; c < 4; ++c) v_res[c] = std::clamp(v_res[c], 0.0f, 1.0f);
          }
        }

        float s_res = ps;
        if (run_scal) {
          float sa = 0.0f, sb = 0.0f;
          if (s_opc >= 42u && s_opc <= 47u) {
            const bool c0_rel = ((w1 >> 31) & 1u) != 0u;
            const bool c1_rel = ((w1 >> 30) & 1u) != 0u;
            const bool rel_a0 = ((w1 >> 29) & 1u) != 0u;
            const bool s1_t = ((w2 >> 31) & 1u) != 0u;
            const bool s2_t = ((w2 >> 30) & 1u) != 0u;
            const bool is_addr = (s1_t && s2_t) ? c0_rel : c1_rel;
            const uint32_t src3_reg = w2 & 0xFFu;
            const uint32_t src3_swiz = w1 & 0xFFu;
            const bool src3_neg = ((w1 >> 24) & 1u) != 0u;
            int32_t cidx = static_cast<int32_t>(src3_reg);
            if (is_addr) cidx = std::clamp(cidx + (rel_a0 ? a0 : aL), 0, 255);
            sa = vc[cidx][alu_swiz_comp(src3_swiz, 3u)];
            if (abs_const) sa = std::fabs(sa);
            if (src3_neg) sa = -sa;
            const uint32_t temp_s = ((s_opc & 1u) | (((w2 >> 29) & 1u) << 1) | (src3_swiz & 0x3Cu)) & 0x3Fu;
            sb = r[temp_s][alu_swiz_comp(src3_swiz, 0u)];
            if (src3_neg) sb = -sb;
          } else if (s_opc != 33u && s_opc != 50u) {
            float s3[4];
            read_alu_src(w0, w1, w2, 3u, s3);
            sa = s3[3];
            sb = s3[0];
          }
          switch (s_opc) {
            case 0u: s_res = xe_add_f32(sa, sb); break;
            case 1u: s_res = xe_add_f32(sa, ps); break;
            case 2u: s_res = xe_mul_f32(sa, sb); break;
            case 3u: s_res = xe_mul_f32(sa, ps); break;
            case 5u: s_res = xe_max_f32(sa, sb); break;
            case 6u: s_res = std::min(sa, sb); break;
            case 7u: s_res = (sa == 0.0f) ? 1.0f : 0.0f; break;
            case 8u: s_res = (sa > 0.0f) ? 1.0f : 0.0f; break;
            case 9u: s_res = (sa >= 0.0f) ? 1.0f : 0.0f; break;
            case 10u: s_res = (sa != 0.0f) ? 1.0f : 0.0f; break;
            case 11u: s_res = sa - std::floor(sa); break;
            case 12u: s_res = std::trunc(sa); break;
            case 13u: s_res = std::floor(sa); break;
            case 14u: s_res = std::exp2(sa); break;
            case 15u: s_res = (sa <= 0.0f) ? -3.402823466e+38f : ((sa == 1.0f) ? 0.0f : std::log2(sa)); break;
            case 16u: s_res = std::log2(std::max(sa, 1e-30f)); break;
            case 17u: s_res = (sa == 0.0f) ? 3.402823466e+38f : std::clamp(1.0f / sa, -3.402823466e+38f, 3.402823466e+38f); break;
            case 18u: s_res = (sa == 0.0f) ? 0.0f : (1.0f / sa); break;
            case 19u: s_res = (sa == 1.0f) ? 1.0f : (1.0f / sa); break;
            case 20u: s_res = (sa <= 0.0f) ? 3.402823466e+38f : std::min(1.0f / std::sqrt(sa), 3.402823466e+38f); break;
            case 21u: s_res = (sa <= 0.0f) ? 0.0f : (1.0f / std::sqrt(sa)); break;
            case 22u: s_res = (sa == 1.0f) ? 1.0f : (1.0f / std::sqrt(std::max(sa, 1e-30f))); break;
            case 23u: a0 = std::clamp(static_cast<int32_t>(std::floor(sa + 0.5f)), -256, 255); s_res = std::max(sa, sb); break;
            case 24u: a0 = std::clamp(static_cast<int32_t>(std::floor(sa)), -256, 255); s_res = std::max(sa, sb); break;
            case 25u: s_res = sa - sb; break;
            case 26u: s_res = sa - ps; break;
            case 27u: p0 = (sa == 0.0f); s_res = p0 ? 0.0f : 1.0f; break;
            case 28u: p0 = (sa != 0.0f); s_res = p0 ? 0.0f : 1.0f; break;
            case 29u: p0 = (sa > 0.0f); s_res = p0 ? 0.0f : 1.0f; break;
            case 30u: p0 = (sa >= 0.0f); s_res = p0 ? 0.0f : 1.0f; break;
            case 31u: p0 = (sa == 1.0f); s_res = p0 ? 0.0f : ((sa == 0.0f) ? 1.0f : sa); break;
            case 32u: p0 = ((sa - 1.0f) <= 0.0f); s_res = p0 ? 0.0f : (sa - 1.0f); break;
            case 33u: p0 = false; s_res = 3.402823466e+38f; break;
            case 34u: p0 = (sa == 0.0f); s_res = p0 ? 0.0f : sa; break;
            case 40u: s_res = std::sqrt(std::max(sa, 0.0f)); break;
            case 42u: case 43u: s_res = xe_mul_f32(sa, sb); break;
            case 44u: case 45u: s_res = xe_add_f32(sa, sb); break;
            case 46u: case 47u: s_res = sa - sb; break;
            case 48u: s_res = std::sin(sa); break;
            case 49u: s_res = std::cos(sa); break;
            case 50u: s_res = ps; break;
            default: break;
          }
          if (s_clamp) s_res = std::clamp(s_res, 0.0f, 1.0f);
          if (s_opc != 50u) ps = s_res;
        }

        if (is_export) {
          float* target = nullptr;
          if (v_dest == 32u) {
            if (eA_written && eM_mask != 0u) {
              flush_memexport_burst(base, eA, eM, eM_mask);
              eM_mask = 0u;
              eA_written = false;
            }
            target = eA;
            eA_written = true;
          } else if (v_dest >= 33u && v_dest <= 37u) {
            const uint32_t m = v_dest - 33u;
            target = eM[m];
            eM_mask |= (1u << m);
          }
          if (target) {
            for (uint32_t c = 0u; c < 4u; ++c) {
              const uint32_t bit = 1u << c;
              if (v_mask & bit) target[c] = v_res[c];
              else if (s_mask & bit) target[c] = s_res;
              else if (c0_mask & bit) target[c] = 0.0f;
              else if (c1_mask & bit) target[c] = 1.0f;
            }
          }
        } else {
          if (v_mask != 0u) {
            const int32_t di = v_dest_rel ? std::clamp(static_cast<int32_t>(v_dest) + aL, 0, 63)
                                          : static_cast<int32_t>(v_dest);
            for (uint32_t c = 0u; c < 4u; ++c) {
              if (v_mask & (1u << c)) r[di][c] = v_res[c];
            }
          }
          if (s_mask != 0u) {
            const int32_t di = s_dest_rel ? std::clamp(static_cast<int32_t>(s_dest) + aL, 0, 63)
                                          : static_cast<int32_t>(s_dest);
            for (uint32_t c = 0u; c < 4u; ++c) {
              if (s_mask & (1u << c)) r[di][c] = s_res;
            }
          }
        }
      }
    };

    uint32_t pc = 0u;
    uint32_t guard = 0u;
    const uint32_t n_cfs = static_cast<uint32_t>(cfs.size());
    while (pc < n_cfs && ++guard <= 2048u) {
      const CfOp& cf = cfs[pc];
      const uint32_t op = cf.op;
      if (op == 0u || op == 15u) {
        ++pc;
      } else if (op == 12u) {
        if (((cf.d1 >> 9) & 3u) == 3u && eA_written && eM_mask != 0u) {
          flush_memexport_burst(base, eA, eM, eM_mask);
          eM_mask = 0u;
          eA_written = false;
        }
        ++pc;
      } else if (op == 1u || op == 2u) {
        exec_clause(cf);
        pc = (op == 2u) ? n_cfs : (pc + 1u);
      } else if (op == 3u || op == 4u || op == 13u || op == 14u) {
        const uint32_t baddr = (cf.d1 >> 2) & 0xFFu;
        const bool cond = ((cf.d1 >> 10) & 1u) != 0u;
        if (read_bool(baddr) == cond) exec_clause(cf);
        pc = is_cf_end(op) ? n_cfs : (pc + 1u);
      } else if (op == 5u || op == 6u) {
        const bool cond = ((cf.d1 >> 10) & 1u) != 0u;
        if (p0 == cond) exec_clause(cf);
        pc = is_cf_end(op) ? n_cfs : (pc + 1u);
      } else if (op == 7u) {
        const uint32_t skip_addr = cf.d0 & 0x1FFFu;
        const bool is_repeat = ((cf.d0 >> 13) & 1u) != 0u;
        const uint32_t lw = regs[0x4908u + ((cf.d0 >> 16) & 0x1Fu)];
        const int32_t cnt = static_cast<int32_t>(lw & 0xFFu);
        if (cnt == 0) {
          pc = skip_addr;
        } else {
          if (loop_sp < 4u) {
            loop_cnt[loop_sp] = cnt;
            loop_aL[loop_sp] = aL;
            ++loop_sp;
          }
          if (!is_repeat) aL = static_cast<int32_t>((lw >> 8) & 0xFFu);
          ++pc;
        }
      } else if (op == 8u) {
        const uint32_t body_addr = cf.d0 & 0x1FFFu;
        const uint32_t lw = regs[0x4908u + ((cf.d0 >> 16) & 0x1Fu)];
        const bool pred_break = ((cf.d0 >> 21) & 1u) != 0u;
        const bool cond = ((cf.d1 >> 10) & 1u) != 0u;
        const int32_t step = static_cast<int32_t>(static_cast<int8_t>((lw >> 16) & 0xFFu));
        aL += step;
        bool keep = false;
        if (loop_sp > 0u) {
          const uint32_t top = loop_sp - 1u;
          keep = (--loop_cnt[top]) > 0;
          if (pred_break && (p0 == cond)) keep = false;
          if (!keep) {
            loop_sp = top;
            aL = loop_aL[top];
          }
        }
        pc = keep ? body_addr : (pc + 1u);
      } else if (op == 9u) {
        const uint32_t target = cf.d0 & 0x1FFFu;
        const bool uncond = ((cf.d0 >> 13) & 1u) != 0u;
        const bool is_pred = ((cf.d0 >> 14) & 1u) != 0u;
        const uint32_t baddr = (cf.d1 >> 2) & 0xFFu;
        const bool cond = ((cf.d1 >> 10) & 1u) != 0u;
        const bool take = uncond || (is_pred ? (p0 == cond) : (read_bool(baddr) == cond));
        if (take && call_sp < 4u) {
          call_stack[call_sp++] = pc + 1u;
          pc = target;
        } else {
          ++pc;
        }
      } else if (op == 10u) {
        pc = (call_sp > 0u) ? call_stack[--call_sp] : (pc + 1u);
      } else if (op == 11u) {
        const uint32_t target = cf.d0 & 0x1FFFu;
        const bool uncond = ((cf.d0 >> 13) & 1u) != 0u;
        const bool is_pred = ((cf.d0 >> 14) & 1u) != 0u;
        const uint32_t baddr = (cf.d1 >> 2) & 0xFFu;
        const bool cond = ((cf.d1 >> 10) & 1u) != 0u;
        const bool take = uncond || (is_pred ? (p0 == cond) : (read_bool(baddr) == cond));
        pc = take ? target : (pc + 1u);
      } else {
        ++pc;
      }
    }

    if (eA_written && eM_mask != 0u) {
      flush_memexport_burst(base, eA, eM, eM_mask);
    }
  }

  std::atomic_thread_fence(std::memory_order_release);
  ++s_dyn.memexport_draws;
  s_dyn.memexport_verts += num_indices;
}

static constexpr uint32_t kPostSwapWatchCap = 8u * 1024u;

void maybe_snapshot_buffer(std::vector<uint32_t>& frame_cmds, uint8_t* base,
                           uint32_t raw_phys, uint32_t raw_bytes, bool force_recheck = false) {
  static constexpr uint32_t kMaxTrackBytes = 512u * 1024u;
  static constexpr uint32_t kProbationSnapCap = 4u * 1024u;
  static constexpr uint32_t kFirstSeenSnapCap = 128u * 1024u;
  static constexpr uint32_t kMaxPostSwapChecks = 1024u;
  static constexpr uint32_t kSpeculativeSnapBudget = 3u * 1024u * 1024u;
  static constexpr uint32_t kFrameSnapBudget = 8u * 1024u * 1024u;
  static constexpr uint32_t kPermDynamicBit = 0x40000000u;

  if (raw_phys == 0u || raw_bytes == 0u || raw_bytes > kMaxTrackBytes) return;
  const uint32_t phys = raw_phys & 0x1FFFFFFCu;
  const uint32_t lead = raw_phys & 3u;
  const uint32_t bytes = (lead + raw_bytes + 3u) & ~3u;
  if (bytes == 0u || bytes > kMaxTrackBytes) return;
  if (phys + bytes > 0x20000000u) return;

  const bool region_hot = is_dyn_region_hot(phys, bytes);
  auto it_track = s_dyn.dyn_track.find(phys);
  if (it_track == s_dyn.dyn_track.end()) {
    if (s_dyn.dyn_track.size() >= kMaxDynTrackEntries) {
      prune_dyn_track_to_cap(kDynTrackPruneTarget);
    }
    it_track = s_dyn.dyn_track.emplace(phys, DynBufTrack{}).first;
  }
  auto& t = it_track->second;
  if (!force_recheck && t.last_snap_epoch == s_dyn.fence_epoch && t.bytes >= bytes) return;
  if (!force_recheck && t.dynamic_ttl == 0u && t.last_check_epoch == s_dyn.fence_epoch && t.bytes >= bytes) return;

  const uint32_t dwords = bytes >> 2;
  const uint32_t* ptr = reinterpret_cast<const uint32_t*>(guest_ptr(base, kGuestPhysStart | phys));
  const uint64_t h = hash_guest_u32_fast(ptr, dwords);

  const bool first_this_frame = (t.last_seen_frame != s_dyn.frame_num);
  bool do_snap = false;
  if (t.last_seen_frame == 0u) {
    t.bytes = bytes;
    t.last_hash = h;
    t.last_seen_frame = s_dyn.frame_num;
    t.last_check_epoch = s_dyn.fence_epoch;
    if (force_recheck) {
      t.dynamic_ttl = kPermDynamicBit;
      do_snap = true;
    } else if (region_hot) {
      t.dynamic_ttl = 8u;
      do_snap = true;
    } else if (bytes <= kFirstSeenSnapCap) {
      if (bytes <= kProbationSnapCap) t.dynamic_ttl = 8u;
      do_snap = true;
    }
  } else {
    const bool mutated = (h != t.last_hash) || (bytes > t.bytes);
    if (force_recheck) {
      t.dynamic_ttl = kPermDynamicBit;
      if (mutated) {
        t.bytes = std::max(t.bytes, bytes);
        t.last_hash = h;
      }
    } else if (mutated) {
      if (bytes <= kPostSwapWatchCap || t.dynamic_ttl > 0u) {
        t.dynamic_ttl = kPermDynamicBit;
        mark_dyn_region_hot(phys, bytes);
      } else {
        t.dynamic_ttl = 30u;
      }
      t.bytes = std::max(t.bytes, bytes);
      t.last_hash = h;
    } else if (t.dynamic_ttl > 0u && t.dynamic_ttl < kPermDynamicBit && first_this_frame) {
      --t.dynamic_ttl;
    }
    t.last_seen_frame = s_dyn.frame_num;
    t.last_check_epoch = s_dyn.fence_epoch;
    if (t.dynamic_ttl > 0u) {
      if (t.last_snap_frame != s_dyn.frame_num || mutated || bytes > t.last_snap_bytes) {
        do_snap = true;
      } else {
        t.last_snap_epoch = s_dyn.fence_epoch;
      }
    }
  }

  if (do_snap) {
    const bool high_priority = (t.dynamic_ttl > 0u) || region_hot || (bytes <= kPostSwapWatchCap);
    const uint32_t budget = high_priority ? kFrameSnapBudget : kSpeculativeSnapBudget;
    if (s_dyn.frame_snap_bytes + bytes <= budget) {
      const size_t prev_sz = frame_cmds.size();
      frame_cmds.resize(prev_sz + 4u + dwords);
      uint32_t* dst = frame_cmds.data() + prev_sz;
      dst[0] = kGpuCmdMemSnap;
      dst[1] = 4u + dwords;
      dst[2] = phys;
      dst[3] = bytes;
      std::memcpy(dst + 4, ptr, bytes);
      s_dyn.frame_snap_bytes += bytes;
      t.last_snap_epoch = s_dyn.fence_epoch;
      t.last_snap_frame = s_dyn.frame_num;
      t.last_snap_bytes = bytes;
    } else if (high_priority) {
      ++s_dyn.frame_snap_budget_skips;
      ++s_dyn.total_snap_budget_skips;
    }
  }

  if (t.dynamic_ttl < kPermDynamicBit && s_dyn.post_swap_checks.size() < kMaxPostSwapChecks &&
      ((do_snap && (bytes <= kFirstSeenSnapCap || region_hot)) || (first_this_frame && bytes <= kPostSwapWatchCap))) {
    s_dyn.post_swap_checks.push_back(PostSwapCheck{phys, bytes, h});
  }
}

}

void on_gpu_fence() noexcept {
  ++s_dyn.fence_epoch;
}

EhGpuFrontend& EhGpuFrontend::instance() {
  static EhGpuFrontend s_inst;
  return s_inst;
}

EhGpuFrontend::EhGpuFrontend() {
  std::memset(regs_, 0, sizeof(regs_));
  std::memset(dirty_alu_, 0, sizeof(dirty_alu_));
  std::memset(dirty_fetch_, 0, sizeof(dirty_fetch_));
  std::memset(&ipc_, 0, sizeof(ipc_));
  ipc_.state = -1;
  frame_cmds_.reserve(262144);
  inflight_cmds_.reserve(262144);
}

uint64_t EhGpuFrontend::fnv1a_u32(const uint32_t* data, uint32_t count) noexcept {
  uint64_t h = 0xCBF29CE484222325ull;
  for (uint32_t i = 0; i < count; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 0x100000001B3ull;
  }
  return h ? h : 1ull;
}

void EhGpuFrontend::write_reg(uint32_t reg, uint32_t val) {
  if (reg >= kRegCount) return;
  if (regs_[reg] == val) return;
  regs_[reg] = val;
  if (reg >= 0x4000u && reg < 0x4800u) {
    const uint32_t idx = reg - 0x4000u;
    const uint32_t wi = idx >> 5;
    dirty_alu_[wi] |= (1u << (idx & 31u));
    dirty_alu_summary_ |= (1ull << wi);
    any_const_dirty_ = true;
  } else if (reg >= 0x4800u && reg < 0x48C0u) {
    const uint32_t idx = reg - 0x4800u;
    dirty_fetch_[idx >> 5] |= (1u << (idx & 31u));
    any_const_dirty_ = true;
  } else if (reg >= 0x4900u && reg < 0x4908u) {
    dirty_bool_ |= (1u << (reg - 0x4900u));
    any_const_dirty_ = true;
  } else if (reg >= 0x4908u && reg < 0x4928u) {
    dirty_loop_ |= (1u << (reg - 0x4908u));
    any_const_dirty_ = true;
  }
}

uint32_t EhGpuFrontend::read_reg(uint32_t reg) const noexcept {
  return (reg < kRegCount) ? regs_[reg] : 0u;
}

void EhGpuFrontend::write_reg_range(uint32_t first, const uint32_t* vals, uint32_t count) {
  if (first >= 0x4000u && first + count <= 0x4800u) {
    uint32_t* dst = regs_ + first;
    const uint32_t base_idx = first - 0x4000u;
    bool changed = false;
    for (uint32_t j = 0; j < count; ++j) {
      const uint32_t v = vals[j];
      if (dst[j] != v) {
        dst[j] = v;
        const uint32_t idx = base_idx + j;
        const uint32_t wi = idx >> 5;
        dirty_alu_[wi] |= (1u << (idx & 31u));
        dirty_alu_summary_ |= (1ull << wi);
        changed = true;
      }
    }
    if (changed) any_const_dirty_ = true;
    return;
  }
  for (uint32_t j = 0; j < count; ++j) {
    write_reg(first + j, vals[j]);
  }
}

void EhGpuFrontend::on_set_constant(const uint32_t* body, uint32_t avail) {
  if (avail < 2) return;
  const uint32_t offset_type = body[0];
  const uint32_t type = (offset_type >> 16) & 0xFFu;
  const uint32_t index = offset_type & 0x7FFu;
  if (type >= 5u) return;
  write_reg_range(kConstTypeBase[type] + index, body + 1, avail - 1u);
}

void EhGpuFrontend::on_set_constant2(const uint32_t* body, uint32_t avail) {
  if (avail < 2) return;
  const uint32_t index = body[0] & 0xFFFFu;
  write_reg_range(index, body + 1, avail - 1u);
}

void EhGpuFrontend::on_load_alu_constant(uint8_t* base, const uint32_t* body, uint32_t avail) {
  if (avail < 3) return;
  const uint32_t phys = body[0] & 0x1FFFFFFCu;
  const uint32_t offset_type = body[1];
  const uint32_t size_dwords = body[2] & 0xFFFu;
  const uint32_t type = (offset_type >> 16) & 0xFFu;
  const uint32_t index = offset_type & 0x7FFu;
  if (type >= 5u || size_dwords == 0) return;
  const uint32_t reg_base = kConstTypeBase[type] + index;
  const uint32_t va = kGuestPhysStart | phys;
  for (uint32_t j = 0; j < size_dwords; ++j) {
    write_reg(reg_base + j, g_ld32(base, va + (j << 2)));
  }
}

void EhGpuFrontend::ensure_shader_queued(bool is_pixel, uint64_t h) {
  if (h == 0) return;
  const int32_t st = __atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE);
  if (st < 0) return;
  const uint64_t key = h ^ (is_pixel ? 0x9E3779B97F4A7C15ull : 0ull);
  if (sent_shaders_.count(key) != 0) return;
  auto it = shader_cache_.find(key);
  if (it == shader_cache_.end()) return;
  const auto& ucode = it->second;
  const uint32_t dwords = static_cast<uint32_t>(ucode.size());
  const uint32_t total = 6u + dwords;
  frame_cmds_.push_back(kGpuCmdShader);
  frame_cmds_.push_back(total);
  frame_cmds_.push_back(is_pixel ? 1u : 0u);
  frame_cmds_.push_back(static_cast<uint32_t>(h & 0xFFFFFFFFull));
  frame_cmds_.push_back(static_cast<uint32_t>(h >> 32));
  frame_cmds_.push_back(dwords);
  frame_cmds_.insert(frame_cmds_.end(), ucode.begin(), ucode.end());
  sent_shaders_.insert(key);
  pending_frame_shaders_.push_back(key);
}

void EhGpuFrontend::register_shader(bool is_pixel, const uint32_t* ucode, uint32_t dwords) {
  if (!ucode || dwords == 0 || dwords > 16384u) return;
  const uint64_t h = fnv1a_u32(ucode, dwords);
  const uint64_t key = h ^ (is_pixel ? 0x9E3779B97F4A7C15ull : 0ull);
  if (shader_cache_.find(key) == shader_cache_.end()) {
    shader_cache_.emplace(key, std::vector<uint32_t>(ucode, ucode + dwords));
    if (is_pixel) {
      ++unique_ps_;
    } else {
      ++unique_vs_;
      s_dyn.vs_vslots_cache.emplace(h, extract_vs_vslots(ucode, dwords));
      s_dyn.vs_tslots_cache.emplace(h, extract_vs_tslots(ucode, dwords));
      s_dyn.vs_memexport_cache.emplace(h, vs_uses_memexport(ucode, dwords));
    }
  }
  if (is_pixel) {
    active_ps_hash_ = h;
  } else {
    active_vs_hash_ = h;
    auto vit = s_dyn.vs_vslots_cache.find(h);
    s_dyn.active_vs_vslots = (vit != s_dyn.vs_vslots_cache.end()) ? &vit->second : nullptr;
    auto tit = s_dyn.vs_tslots_cache.find(h);
    s_dyn.active_vs_tslots = (tit != s_dyn.vs_tslots_cache.end()) ? &tit->second : nullptr;
    auto mit = s_dyn.vs_memexport_cache.find(h);
    s_dyn.active_vs_memexport = (mit != s_dyn.vs_memexport_cache.end()) && mit->second;
  }
  ensure_shader_queued(is_pixel, h);
}

void EhGpuFrontend::on_im_load(uint8_t* base, const uint32_t* body, uint32_t avail) {
  if (avail < 2) return;
  const uint32_t addr_type = body[0];
  const uint32_t shader_type = addr_type & 3u;
  if (shader_type > 1u) return;
  const uint32_t phys = addr_type & 0x1FFFFFFCu;
  const uint32_t dwords = body[1] & 0xFFFFu;
  if (dwords == 0 || dwords > 16384u) return;
  const uint32_t va = kGuestPhysStart | phys;
  scratch_ucode_.resize(dwords);
  uint64_t h = 14695981039346656037ull;
  for (uint32_t i = 0; i < dwords; ++i) {
    const uint32_t w = g_ld32(base, va + (i << 2));
    scratch_ucode_[i] = w;
    h ^= static_cast<uint64_t>(w);
    h *= 1099511628211ull;
  }
  const uint32_t slot = ((phys >> 5) ^ (dwords * 2654435761u)) & (kImLoadCacheSize - 1u);
  auto& ce = im_load_cache_[slot];
  if (ce.hash != 0 && ce.hash == h && ce.phys == phys && ce.dwords == dwords && ce.is_pixel == shader_type) {
    if (shader_type == 1u) {
      active_ps_hash_ = ce.hash;
    } else {
      active_vs_hash_ = ce.hash;
      auto vit = s_dyn.vs_vslots_cache.find(ce.hash);
      s_dyn.active_vs_vslots = (vit != s_dyn.vs_vslots_cache.end()) ? &vit->second : nullptr;
      auto tit = s_dyn.vs_tslots_cache.find(ce.hash);
      s_dyn.active_vs_tslots = (tit != s_dyn.vs_tslots_cache.end()) ? &tit->second : nullptr;
      auto mit = s_dyn.vs_memexport_cache.find(ce.hash);
      s_dyn.active_vs_memexport = (mit != s_dyn.vs_memexport_cache.end()) && mit->second;
    }
    ensure_shader_queued(shader_type == 1u, ce.hash);
    return;
  }
  register_shader(shader_type == 1u, scratch_ucode_.data(), dwords);
  ce.phys = phys;
  ce.dwords = dwords;
  ce.w_first = scratch_ucode_[0];
  ce.w_mid = scratch_ucode_[dwords >> 1];
  ce.w_last = scratch_ucode_[dwords - 1u];
  ce.is_pixel = static_cast<uint8_t>(shader_type);
  ce.hash = (shader_type == 1u) ? active_ps_hash_ : active_vs_hash_;
}

void EhGpuFrontend::on_im_load_immediate(const uint32_t* body, uint32_t avail) {
  if (avail < 3) return;
  const uint32_t shader_type = body[0] & 3u;
  if (shader_type > 1u) return;
  const uint32_t dwords = std::min<uint32_t>(body[1] & 0xFFFFu, avail - 2u);
  if (dwords == 0) return;
  register_shader(shader_type == 1u, body + 2, dwords);
}

void EhGpuFrontend::flush_dirty_constants() {
  if (!any_const_dirty_) return;
  auto emit_run = [this](uint32_t reg_base, uint32_t start, uint32_t count) {
    frame_cmds_.push_back(kGpuCmdConstRun);
    frame_cmds_.push_back(4u + count);
    frame_cmds_.push_back(reg_base + start);
    frame_cmds_.push_back(count);
    const uint32_t* src = regs_ + reg_base + start;
    frame_cmds_.insert(frame_cmds_.end(), src, src + count);
  };

  uint64_t sum = dirty_alu_summary_;
  if (sum != 0) {
    while (sum != 0) {
      const uint32_t wi = static_cast<uint32_t>(__builtin_ctzll(sum));
      uint32_t w = dirty_alu_[wi];
      if (w == 0) {
        sum &= (sum - 1ull);
        continue;
      }
      uint32_t bit = static_cast<uint32_t>(__builtin_ctz(w));
      const uint32_t start = (wi << 5) + bit;
      uint32_t cur_wi = wi;
      uint32_t cur_bit = bit;
      while (cur_wi < 64u) {
        uint32_t cw = dirty_alu_[cur_wi] >> cur_bit;
        uint32_t ones = (cw == 0xFFFFFFFFu) ? 32u : static_cast<uint32_t>(__builtin_ctz(~cw));
        const uint32_t take = std::min<uint32_t>(ones, 32u - cur_bit);
        const uint32_t clear_mask = (take == 32u) ? 0xFFFFFFFFu : (((1u << take) - 1u) << cur_bit);
        dirty_alu_[cur_wi] &= ~clear_mask;
        if (dirty_alu_[cur_wi] == 0) {
          sum &= ~(1ull << cur_wi);
        }
        cur_bit += take;
        if (cur_bit < 32u) break;
        cur_bit = 0;
        ++cur_wi;
        if (cur_wi >= 64u || (dirty_alu_[cur_wi] & 1u) == 0) break;
      }
      const uint32_t end = (cur_wi << 5) + cur_bit;
      emit_run(0x4000u, start, end - start);
    }
    dirty_alu_summary_ = 0;
  }

  auto emit_block = [&emit_run](uint32_t reg_base, uint32_t* mask_words, uint32_t num_words, uint32_t max_regs) {
    uint32_t i = 0;
    while (i < max_regs) {
      const uint32_t wi = i >> 5;
      if (wi >= num_words || mask_words[wi] == 0) {
        i = (wi + 1u) << 5;
        continue;
      }
      if ((mask_words[wi] & (1u << (i & 31u))) == 0) {
        ++i;
        continue;
      }
      const uint32_t start = i;
      while (i < max_regs && (mask_words[i >> 5] & (1u << (i & 31u))) != 0) {
        ++i;
      }
      emit_run(reg_base, start, i - start);
    }
    std::memset(mask_words, 0, num_words * sizeof(uint32_t));
  };

  emit_block(0x4800u, dirty_fetch_, 6u, 192u);
  if (dirty_bool_) emit_block(0x4900u, &dirty_bool_, 1u, 8u);
  if (dirty_loop_) emit_block(0x4908u, &dirty_loop_, 1u, 32u);
  any_const_dirty_ = false;
}

void EhGpuFrontend::emit_resolve(uint8_t* base) {
  if (!s_occ.occ_open &&
      (s_occ.occ_pending_in_slice ||
       (s_occ.slice_draws >= kStreamSliceDrawThreshold &&
        __atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE) == 0))) {
    const uint64_t next_swap =
        EhKernel::instance().telemetry().vd_swaps.load(std::memory_order_relaxed) + 1u;
    s_occ.action = OccDispatchAction::FlushSlice;
    on_swap(0u, 0u, 0u, next_swap);
  }
  ++total_resolves_;
  ++frame_resolves_;
  if (__atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE) < 0) return;

  const uint32_t vf0 = regs_[0x4800u];
  const uint32_t vf1 = regs_[0x4801u];
  const uint32_t vtx_endian = vf1 & 3u;
  const uint32_t vtx_phys = (vf0 & ~3u) & 0x1FFFFFFFu;
  const uint32_t pa_su_vtx_cntl = regs_[0x2302u];
  const float half_adj = ((pa_su_vtx_cntl & 1u) == 0) ? 0.5f : 0.0f;

  int32_t min_x = 0, min_y = 0, max_x = 1280, max_y = 720;
  if ((vf0 & 3u) == 3u && vtx_phys != 0) {
    const uint32_t va = kGuestPhysStart | vtx_phys;
    float xs[3], ys[3];
    for (uint32_t k = 0; k < 3; ++k) {
      uint32_t raw_x = 0, raw_y = 0;
      std::memcpy(&raw_x, guest_ptr(base, va + k * 8u), 4);
      std::memcpy(&raw_y, guest_ptr(base, va + k * 8u + 4u), 4);
      xs[k] = bits_to_f32(gpu_swap32(raw_x, vtx_endian)) + half_adj;
      ys[k] = bits_to_f32(gpu_swap32(raw_y, vtx_endian)) + half_adj;
    }
    float fx0 = std::min({xs[0], xs[1], xs[2]});
    float fy0 = std::min({ys[0], ys[1], ys[2]});
    float fx1 = std::max({xs[0], xs[1], xs[2]});
    float fy1 = std::max({ys[0], ys[1], ys[2]});
    if (std::isfinite(fx0) && std::isfinite(fy0) && std::isfinite(fx1) && std::isfinite(fy1)) {
      min_x = static_cast<int32_t>(std::floor(fx0 + 0.001f));
      min_y = static_cast<int32_t>(std::floor(fy0 + 0.001f));
      max_x = static_cast<int32_t>(std::ceil(fx1 - 0.001f));
      max_y = static_cast<int32_t>(std::ceil(fy1 - 0.001f));
    }
  }

  const uint32_t win_off = regs_[0x2080u];
  const uint32_t sc_tl = regs_[0x2081u];
  const uint32_t sc_br = regs_[0x2082u];
  const bool off_dis = ((sc_tl >> 31) & 1u) != 0;
  const int32_t ox = off_dis ? 0 : sign_extend_15(win_off & 0x7FFFu);
  const int32_t oy = off_dis ? 0 : sign_extend_15((win_off >> 16) & 0x7FFFu);
  const int32_t sl = static_cast<int32_t>(sc_tl & 0x3FFFu) + ox;
  const int32_t st = static_cast<int32_t>((sc_tl >> 16) & 0x3FFFu) + oy;
  const int32_t sr = static_cast<int32_t>(sc_br & 0x3FFFu) + ox;
  const int32_t sb = static_cast<int32_t>((sc_br >> 16) & 0x3FFFu) + oy;
  if (sr > sl && sb > st) {
    min_x = std::max(min_x, sl);
    min_y = std::max(min_y, st);
    max_x = std::min(max_x, sr);
    max_y = std::min(max_y, sb);
  }
  min_x = std::max<int32_t>(0, min_x);
  min_y = std::max<int32_t>(0, min_y);
  max_x = std::max<int32_t>(min_x, max_x);
  max_y = std::max<int32_t>(min_y, max_y);

  constexpr uint32_t kTotal = 25u;
  frame_cmds_.push_back(kGpuCmdResolve);
  frame_cmds_.push_back(kTotal);
  frame_cmds_.push_back(regs_[0x2000u]);
  frame_cmds_.push_back(regs_[0x2001u]);
  frame_cmds_.push_back(regs_[0x2002u]);
  frame_cmds_.push_back(regs_[0x2318u]);
  frame_cmds_.push_back(regs_[0x2319u]);
  frame_cmds_.push_back(regs_[0x231Au]);
  frame_cmds_.push_back(regs_[0x231Bu]);
  frame_cmds_.push_back(regs_[0x231Du]);
  frame_cmds_.push_back(regs_[0x231Eu]);
  frame_cmds_.push_back(regs_[0x231Fu]);
  frame_cmds_.push_back(regs_[0x2080u]);
  frame_cmds_.push_back(regs_[0x2081u]);
  frame_cmds_.push_back(regs_[0x2082u]);
  frame_cmds_.push_back(regs_[0x2302u]);
  frame_cmds_.push_back(vf0);
  frame_cmds_.push_back(vf1);
  frame_cmds_.push_back(static_cast<uint32_t>(min_x));
  frame_cmds_.push_back(static_cast<uint32_t>(min_y));
  frame_cmds_.push_back(static_cast<uint32_t>(max_x));
  frame_cmds_.push_back(static_cast<uint32_t>(max_y));
  frame_cmds_.push_back(regs_[0x2003u]);
  frame_cmds_.push_back(regs_[0x2004u]);
  frame_cmds_.push_back(regs_[0x2005u]);
}

void EhGpuFrontend::emit_draw(uint32_t initiator, uint32_t dma_base, uint32_t dma_size) {
  ++total_draws_;
  ++frame_draws_;
  ++s_occ.slice_draws;
  if (__atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE) < 0) return;

  ensure_shader_queued(false, active_vs_hash_);
  ensure_shader_queued(true, active_ps_hash_);
  flush_dirty_constants();

  uint8_t* base = s_dyn.cur_base;
  const uint32_t num_indices = (initiator >> 16) & 0xFFFFu;
  if (num_indices > 0u) {
    const uint32_t prim_type = initiator & 0x3Fu;
    const uint32_t source_select = (initiator >> 6) & 3u;
    if (source_select == 0u && prim_type != 8u && dma_base != 0u) {
      const bool is_32 = ((initiator >> 11) & 1u) != 0u;
      maybe_snapshot_buffer(frame_cmds_, base, dma_base & 0x1FFFFFFFu, num_indices * (is_32 ? 4u : 2u));
    }
    if (s_dyn.active_vs_vslots) {
      for (uint8_t slot : *s_dyn.active_vs_vslots) {
        const uint32_t r_base = 0x4800u + static_cast<uint32_t>(slot) * 2u;
        const uint32_t vd0 = regs_[r_base];
        if ((vd0 & 3u) != 3u) continue;
        const uint32_t vd1 = regs_[r_base + 1u];
        const uint32_t v_phys = (vd0 & ~3u) & 0x1FFFFFFFu;
        const uint32_t v_dwords = std::min<uint32_t>(1u << 20, (vd1 >> 2) & 0xFFFFFFu);
        if (v_phys != 0u && v_dwords != 0u) {
          maybe_snapshot_buffer(frame_cmds_, base, v_phys, v_dwords * 4u);
        }
      }
    }
    if (s_dyn.active_vs_tslots) {
      for (uint8_t slot : *s_dyn.active_vs_tslots) {
        const uint32_t r_base = 0x4800u + static_cast<uint32_t>(slot) * 6u;
        const uint32_t d0 = regs_[r_base];
        if ((d0 & 3u) != 2u || ((d0 >> 31) & 1u) != 0u) continue;
        const uint32_t d1 = regs_[r_base + 1u];
        const uint32_t d2 = regs_[r_base + 2u];
        const uint32_t d5 = regs_[r_base + 5u];
        const uint32_t base_phys = ((d1 >> 12) & 0xFFFFFu) << 12;
        const uint32_t fmt = d1 & 0x3Fu;
        const uint32_t data_dim = (d5 >> 9) & 3u;
        const uint32_t w = (data_dim == 0u) ? ((d2 & 0xFFFFFFu) + 1u) : ((d2 & 0x1FFFu) + 1u);
        const uint32_t h = (data_dim == 0u) ? 1u : (((d2 >> 13) & 0x1FFFu) + 1u);
        const uint32_t pitch_texels = ((d0 >> 22) & 0x1FFu) << 5;
        const uint32_t bpb = linear_vs_tex_bpb(fmt);
        const uint32_t row_bytes = (std::max(pitch_texels, w) * bpb + 255u) & ~255u;
        const uint32_t bytes = row_bytes * h;
        if (base_phys != 0u && bytes > 0u && bytes <= 131072u) {
          maybe_snapshot_buffer(frame_cmds_, base, base_phys, bytes, true);
        }
      }
    }
  }

  constexpr uint32_t kTotal = 56u;
  frame_cmds_.push_back(kGpuCmdDraw);
  frame_cmds_.push_back(kTotal);
  frame_cmds_.push_back(static_cast<uint32_t>(active_vs_hash_ & 0xFFFFFFFFull));
  frame_cmds_.push_back(static_cast<uint32_t>(active_vs_hash_ >> 32));
  frame_cmds_.push_back(static_cast<uint32_t>(active_ps_hash_ & 0xFFFFFFFFull));
  frame_cmds_.push_back(static_cast<uint32_t>(active_ps_hash_ >> 32));
  frame_cmds_.push_back(initiator);
  frame_cmds_.push_back(regs_[0x2102u]);
  frame_cmds_.push_back(regs_[0x2103u]);
  frame_cmds_.push_back(dma_base);
  frame_cmds_.push_back(dma_size);
  frame_cmds_.push_back(regs_[0x2000u]);
  frame_cmds_.push_back(regs_[0x2001u]);
  frame_cmds_.push_back(regs_[0x2002u]);
  frame_cmds_.push_back(regs_[0x2208u]);
  frame_cmds_.push_back(regs_[0x2202u]);
  frame_cmds_.push_back(regs_[0x2201u]);
  frame_cmds_.push_back(regs_[0x2200u]);
  frame_cmds_.push_back(regs_[0x2104u]);
  frame_cmds_.push_back(regs_[0x210Eu]);
  frame_cmds_.push_back(regs_[0x210Du]);
  frame_cmds_.push_back(regs_[0x210Cu]);
  frame_cmds_.push_back(regs_[0x2105u]);
  frame_cmds_.push_back(regs_[0x2106u]);
  frame_cmds_.push_back(regs_[0x2107u]);
  frame_cmds_.push_back(regs_[0x2108u]);
  frame_cmds_.push_back(regs_[0x2205u]);
  frame_cmds_.push_back(regs_[0x2302u]);
  frame_cmds_.push_back(regs_[0x2206u]);
  frame_cmds_.push_back(regs_[0x2204u]);
  frame_cmds_.push_back(regs_[0x210Fu]);
  frame_cmds_.push_back(regs_[0x2110u]);
  frame_cmds_.push_back(regs_[0x2111u]);
  frame_cmds_.push_back(regs_[0x2112u]);
  frame_cmds_.push_back(regs_[0x2113u]);
  frame_cmds_.push_back(regs_[0x2114u]);
  frame_cmds_.push_back(regs_[0x2080u]);
  frame_cmds_.push_back(regs_[0x2081u]);
  frame_cmds_.push_back(regs_[0x2082u]);
  frame_cmds_.push_back(regs_[0x200Eu]);
  frame_cmds_.push_back(regs_[0x200Fu]);
  frame_cmds_.push_back(regs_[0x2180u]);
  frame_cmds_.push_back(regs_[0x2181u]);
  frame_cmds_.push_back(regs_[0x2307u]);
  frame_cmds_.push_back(regs_[0x2308u]);
  frame_cmds_.push_back(regs_[0x2293u]);
  frame_cmds_.push_back(regs_[0x2003u]);
  frame_cmds_.push_back(regs_[0x2004u]);
  frame_cmds_.push_back(regs_[0x2005u]);
  frame_cmds_.push_back(regs_[0x2209u]);
  frame_cmds_.push_back(regs_[0x220Au]);
  frame_cmds_.push_back(regs_[0x220Bu]);
  frame_cmds_.push_back(regs_[0x2380u]);
  frame_cmds_.push_back(regs_[0x2381u]);
  frame_cmds_.push_back(regs_[0x2382u]);
  frame_cmds_.push_back(regs_[0x2383u]);
}

void EhGpuFrontend::on_draw_indx(uint8_t* base, const uint32_t* body, uint32_t avail, bool has_viz_token) {
  uint32_t idx = 0;
  if (has_viz_token) {
    if (avail < 2) return;
    ++idx;
  } else {
    if (avail < 1) return;
  }
  const uint32_t initiator = body[idx++];
  write_reg(0x21FCu, initiator);
  const uint32_t source_select = (initiator >> 6) & 3u;
  uint32_t dma_base = 0, dma_size = 0;
  if (source_select == 0u) {
    if (idx + 2u > avail) return;
    dma_base = body[idx++];
    dma_size = body[idx++];
    write_reg(0x21FAu, dma_base);
    write_reg(0x21FBu, dma_size);
  }

  const uint32_t viz_query = regs_[0x2293u];
  if ((viz_query & 1u) != 0 && ((viz_query >> 7) & 1u) != 0) {
    return;
  }

  const uint32_t edram_mode = regs_[0x2208u] & 7u;
  if (edram_mode == 6u) {
    emit_resolve(base);
  } else {
    if (s_dyn.active_vs_memexport) {
      auto it = shader_cache_.find(active_vs_hash_);
      if (it != shader_cache_.end()) {
        execute_memexport_vs(base, it->second.data(), static_cast<uint32_t>(it->second.size()),
                             regs_, initiator, dma_base, dma_size);
      }
    }
    if (edram_mode != 0u) {
      s_dyn.cur_base = base;
      emit_draw(initiator, dma_base, dma_size);
    }
  }
}

void EhGpuFrontend::on_swap(uint32_t front_phys, uint32_t width, uint32_t height, uint64_t swap_idx) {
  if (s_occ.action != OccDispatchAction::None) {
    const OccDispatchAction act = s_occ.action;
    const uint32_t mem_off = s_occ.mem_byte_off;
    s_occ.action = OccDispatchAction::None;
    s_occ.mem_byte_off = 0u;
    if (act == OccDispatchAction::Begin) {
      frame_cmds_.push_back(kGpuCmdOccBegin);
      frame_cmds_.push_back(3u);
      frame_cmds_.push_back(mem_off);
      s_occ.occ_open = true;
      return;
    }
    if (act == OccDispatchAction::End) {
      frame_cmds_.push_back(kGpuCmdOccEnd);
      frame_cmds_.push_back(3u);
      frame_cmds_.push_back(mem_off);
      s_occ.occ_open = false;
      s_occ.occ_pending_in_slice = true;
      return;
    }
    if (act == OccDispatchAction::FlushSlice) {
      const bool has_occ = s_occ.occ_pending_in_slice;
      if (s_occ.occ_open || frame_cmds_.empty()) return;
      if (!has_occ && s_occ.slice_draws < kStreamSliceDrawThreshold) return;
      const int32_t st = __atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE);
      if (st < 0) {
        if (has_occ) unblock_pending_occ_in_cmds(frame_cmds_);
        s_occ.occ_pending_in_slice = false;
        return;
      }
      if (!has_occ && st > 0) return;
      frame_cmds_.push_back(kGpuCmdSliceEnd);
      frame_cmds_.push_back(2u);
      bool published = false;
#if defined(__wasm_atomics__)
      auto& k = EhKernel::instance();
      int32_t cur_st = __atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE);
      if (has_occ) {
        while (!k.is_shutting_down() && cur_st > 0) {
          __builtin_wasm_memory_atomic_wait32(&ipc_.state, cur_st, 50'000'000LL );
          cur_st = __atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE);
        }
      }
      if (cur_st == 0 && !k.is_shutting_down()) {
        inflight_shaders_.clear();
        inflight_cmds_.swap(frame_cmds_);
        inflight_shaders_.swap(pending_frame_shaders_);
        ipc_.cmd_ptr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(inflight_cmds_.data()));
        ipc_.cmd_dwords = static_cast<uint32_t>(inflight_cmds_.size());
        ipc_.front_phys = 0u;
        ipc_.width = 0u;
        ipc_.height = 0u;
        ipc_.swap_idx = static_cast<uint32_t>(swap_idx);
        ipc_.frame_draws = frame_draws_;
        ipc_.frame_resolves = frame_resolves_;
        ipc_.unique_shaders = unique_vs_ + unique_ps_;
#ifdef __EMSCRIPTEN__
        if (ipc_.reserved[5] == 1u) {
          const double zero = 0.0;
          std::memcpy(ipc_.reserved, &zero, sizeof(zero));
        }
#endif
        __atomic_store_n(&ipc_.state, 1, __ATOMIC_RELEASE);
        __builtin_wasm_memory_atomic_notify(&ipc_.state, 1);
        published = true;
      } else if (!has_occ && cur_st > 0) {
        frame_cmds_.resize(frame_cmds_.size() - 2u);
        return;
      } else {
        unblock_pending_occ_in_cmds(frame_cmds_);
        for (uint64_t sk : pending_frame_shaders_) sent_shaders_.erase(sk);
      }
#else
      inflight_cmds_.swap(frame_cmds_);
      ipc_.cmd_ptr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(inflight_cmds_.data()));
      ipc_.cmd_dwords = static_cast<uint32_t>(inflight_cmds_.size());
      ipc_.front_phys = 0u;
      ipc_.width = 0u;
      ipc_.height = 0u;
      ipc_.swap_idx = static_cast<uint32_t>(swap_idx);
      ipc_.frame_draws = frame_draws_;
      ipc_.frame_resolves = frame_resolves_;
      ipc_.unique_shaders = unique_vs_ + unique_ps_;
      __atomic_store_n(&ipc_.state, 1, __ATOMIC_RELEASE);
      published = true;
#endif
      if (published) ++s_occ.midframe_slices;
      pending_frame_shaders_.clear();
      frame_cmds_.clear();
      s_occ.occ_pending_in_slice = false;
      s_occ.slice_draws = 0u;
      s_dyn.frame_snap_bytes = 0;
      ++s_dyn.fence_epoch;
      return;
    }
  }

  using clock = std::chrono::steady_clock;
  static auto s_prev_swap_end = clock::now();
  const auto t_swap_enter = clock::now();
  const double guest_cp_ms = std::chrono::duration<double, std::milli>(t_swap_enter - s_prev_swap_end).count();
  double wait_js_ms = 0.0;

  const int32_t st = __atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE);
  if (st >= 0) {
    frame_cmds_.push_back(kGpuCmdSwap);
    frame_cmds_.push_back(13u);
    frame_cmds_.push_back(front_phys);
    frame_cmds_.push_back(width);
    frame_cmds_.push_back(height);
    frame_cmds_.push_back(static_cast<uint32_t>(swap_idx & 0xFFFFFFFFull));
    frame_cmds_.push_back(static_cast<uint32_t>(swap_idx >> 32));
    for (uint32_t i = 0; i < 6u; ++i) {
      frame_cmds_.push_back(regs_[0x4800u + i]);
    }

    const auto t_wait0 = clock::now();
#if defined(__wasm_atomics__)
    auto& k = EhKernel::instance();
    int32_t cur_st = __atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE);
    while (!k.is_shutting_down() && cur_st > 0) {
      __builtin_wasm_memory_atomic_wait32(&ipc_.state, cur_st, 50'000'000LL );
      cur_st = __atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE);
    }
    if (cur_st == 0 && !k.is_shutting_down()) {
      inflight_shaders_.clear();
      inflight_cmds_.swap(frame_cmds_);
      inflight_shaders_.swap(pending_frame_shaders_);
      ipc_.cmd_ptr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(inflight_cmds_.data()));
      ipc_.cmd_dwords = static_cast<uint32_t>(inflight_cmds_.size());
      ipc_.front_phys = front_phys;
      ipc_.width = width;
      ipc_.height = height;
      ipc_.swap_idx = static_cast<uint32_t>(swap_idx);
      ipc_.frame_draws = frame_draws_;
      ipc_.frame_resolves = frame_resolves_;
      ipc_.unique_shaders = unique_vs_ + unique_ps_;
#ifdef __EMSCRIPTEN__
      if (ipc_.reserved[5] == 1u) {
        const double published = eh_gpu_publish_time_ms();
        std::memcpy(ipc_.reserved, &published, sizeof(published));
      }
#endif
      __atomic_store_n(&ipc_.state, 1, __ATOMIC_RELEASE);
      __builtin_wasm_memory_atomic_notify(&ipc_.state, 1);
    } else if (__atomic_load_n(&ipc_.state, __ATOMIC_ACQUIRE) != 0) {
      unblock_pending_occ_in_cmds(frame_cmds_);
      for (uint64_t sk : pending_frame_shaders_) sent_shaders_.erase(sk);
    }
    wait_js_ms = std::chrono::duration<double, std::milli>(clock::now() - t_wait0).count();
#else
    inflight_cmds_.swap(frame_cmds_);
    ipc_.cmd_ptr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(inflight_cmds_.data()));
    ipc_.cmd_dwords = static_cast<uint32_t>(inflight_cmds_.size());
    ipc_.front_phys = front_phys;
    ipc_.width = width;
    ipc_.height = height;
    ipc_.swap_idx = static_cast<uint32_t>(swap_idx);
    ipc_.frame_draws = frame_draws_;
    ipc_.frame_resolves = frame_resolves_;
    ipc_.unique_shaders = unique_vs_ + unique_ps_;
    __atomic_store_n(&ipc_.state, 1, __ATOMIC_RELEASE);
    wait_js_ms = std::chrono::duration<double, std::milli>(clock::now() - t_wait0).count();
#endif
  } else {
    unblock_pending_occ_in_cmds(frame_cmds_);
  }

  if (!s_dyn.post_swap_checks.empty()) {
    uint8_t* mem_base = EhKernel::instance().membase();
    for (const auto& c : s_dyn.post_swap_checks) {
      const uint32_t* p = reinterpret_cast<const uint32_t*>(guest_ptr(mem_base, kGuestPhysStart | c.phys));
      const uint64_t h_now = hash_guest_u32_fast(p, c.bytes >> 2);
      if (h_now != c.hash_at_draw) {
        mark_dyn_region_hot(c.phys, c.bytes);
        auto it = s_dyn.dyn_track.find(c.phys);
        if (it != s_dyn.dyn_track.end()) {
          it->second.dynamic_ttl =
              (c.bytes <= kPostSwapWatchCap || it->second.dynamic_ttl > 0u) ? 0x40000000u : 30u;
          it->second.last_hash = h_now;
        }
      }
    }
    s_dyn.post_swap_checks.clear();
  }
  if ((s_dyn.frame_num & 255u) == 0u) {
    for (auto it = s_dyn.dyn_track.begin(); it != s_dyn.dyn_track.end();) {
      if (s_dyn.frame_num > it->second.last_seen_frame + 300u && it->second.dynamic_ttl < 0x40000000u) {
        it = s_dyn.dyn_track.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (s_dyn.dyn_track.size() > kMaxDynTrackEntries) {
    prune_dyn_track_to_cap(kDynTrackPruneTarget);
  }

  if (swap_idx <= 5 || (swap_idx % 30) == 0 || s_dyn.frame_snap_budget_skips > 0u) {
    std::printf("[eh-gpu] Frame #%llu front=0x%08X %ux%u draws=%u/%llu resolves=%u/%llu shaders=vs:%u/ps:%u snapKiB=%u snapSkip=%u/%llu dynTrack=%zu meDraws=%llu meKiB=%llu gapMs=%.1f waitJsMs=%.1f\n",
                static_cast<unsigned long long>(swap_idx), front_phys, width, height,
                frame_draws_, static_cast<unsigned long long>(total_draws_),
                frame_resolves_, static_cast<unsigned long long>(total_resolves_),
                unique_vs_, unique_ps_, s_dyn.frame_snap_bytes >> 10,
                s_dyn.frame_snap_budget_skips, static_cast<unsigned long long>(s_dyn.total_snap_budget_skips),
                s_dyn.dyn_track.size(),
                static_cast<unsigned long long>(s_dyn.memexport_draws),
                static_cast<unsigned long long>(s_dyn.memexport_bytes >> 10),
                guest_cp_ms, wait_js_ms);
  }
  s_prev_swap_end = clock::now();

  pending_frame_shaders_.clear();
  frame_cmds_.clear();
  frame_draws_ = 0;
  frame_resolves_ = 0;
  s_occ.occ_open = false;
  s_occ.occ_pending_in_slice = false;
  s_occ.slice_draws = 0u;
  s_dyn.frame_snap_bytes = 0;
  s_dyn.frame_snap_budget_skips = 0;
  ++s_dyn.frame_num;
  ++s_dyn.fence_epoch;
}

void eh_gpu_wake_cp_for_shutdown() noexcept;
bool eh_gpu_cp_was_started() noexcept;

void eh_gpu_on_occlusion_query(uint8_t* base, uint32_t phys_va, bool is_end) {
  auto& fe = EhGpuFrontend::instance();
  auto* sc = reinterpret_cast<uint32_t*>(guest_ptr(base, phys_va));
  const int32_t st = __atomic_load_n(&fe.ipc_mailbox()->state, __ATOMIC_ACQUIRE);
  if (st < 0) {
    std::memset(sc, 0, 32u);
    if (is_end) {
      sc[0] = 1000u;
      sc[4] = 1000u;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    return;
  }
  const uint32_t mem_byte_off = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sc));
  if (!is_end) {
    std::memset(sc, 0, 32u);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    s_occ.action = OccDispatchAction::Begin;
  } else {
    s_occ.action = OccDispatchAction::End;
  }
  s_occ.mem_byte_off = mem_byte_off;
  fe.on_swap(0u, 0u, 0u, 0u);
}

void eh_gpu_flush_midframe_if_pending(uint64_t upcoming_swap_idx) {
  if (s_occ.occ_open) return;
  auto& fe = EhGpuFrontend::instance();
  if (!s_occ.occ_pending_in_slice) {
    if (s_occ.slice_draws < kStreamSliceDrawThreshold) return;
    if (__atomic_load_n(&fe.ipc_mailbox()->state, __ATOMIC_ACQUIRE) != 0) return;
  }
  s_occ.action = OccDispatchAction::FlushSlice;
  fe.on_swap(0u, 0u, 0u, upcoming_swap_idx);
}

void eh_gpu_cp_on_exit() noexcept {
  s_occ = {};
  s_dyn.active_vs_vslots = nullptr;
  s_dyn.active_vs_tslots = nullptr;
  s_dyn.active_vs_memexport = false;
  s_dyn.memexport_draws = 0;
  s_dyn.memexport_verts = 0;
  s_dyn.memexport_writes = 0;
  s_dyn.memexport_bytes = 0;
  s_dyn.cur_base = nullptr;
  s_dyn.post_swap_checks.clear();
  s_dyn.dyn_track.clear();
  std::memset(s_dyn.dyn_region_hot_until, 0, sizeof(s_dyn.dyn_region_hot_until));
  s_dyn.frame_snap_bytes = 0;
  s_dyn.frame_snap_budget_skips = 0;
  s_dyn.total_snap_budget_skips = 0;
}

void EhGpuFrontend::reset_shutdown() noexcept {
  __atomic_store_n(&ipc_.state, -1, __ATOMIC_RELEASE);
#if defined(__wasm_atomics__)
  __builtin_wasm_memory_atomic_notify(&ipc_.state, -1);
#endif
  eh_gpu_wake_cp_for_shutdown();
  if (!eh_gpu_cp_was_started()) {
    eh_gpu_cp_on_exit();
  }
}

}
