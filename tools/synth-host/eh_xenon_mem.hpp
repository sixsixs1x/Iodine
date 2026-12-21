#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>

namespace eh {

constexpr uint32_t kVirtHeapBase = 0x40000000u;
constexpr uint32_t kMmioBase = 0x7F000000u;
constexpr uint32_t kMmioEnd = 0x80000000u;
constexpr uint32_t kGpuCpRbWptrMmio = 0x7FC80714u;
constexpr uint32_t kXmaKickMmio = 0x7FEA0000u;
constexpr uint32_t kPhysBase = 0xA0000000u;
constexpr uint32_t kPhysSize = 0x20000000u;
constexpr uint32_t kPhysPageCount = kPhysSize >> 12;

inline constexpr uint32_t eh_fold_ea(uint32_t va) noexcept {
  const uint32_t bias = (va >= 0xE0000000u) ? 0x1000u : 0u;
  const uint32_t phys = kPhysBase | ((va + bias) & 0x1FFFFFFFu);
  return (va >= 0xC0000000u) ? phys : va;
}

inline constexpr bool eh_is_mmio(uint32_t va) noexcept {
  return va >= kMmioBase && va < kMmioEnd;
}

alignas(64) inline std::atomic<uint8_t> g_phys_dirty_4k[kPhysPageCount]{};

inline void eh_clear_all_dirty_pages() noexcept {
  for (uint32_t i = 0; i < kPhysPageCount; ++i) {
    g_phys_dirty_4k[i].store(0u, std::memory_order_relaxed);
  }
}

inline void eh_mark_phys_dirty_scalar(uint32_t folded_va, uint32_t byte_len) noexcept {
  if (byte_len == 0u || (folded_va >> 29) != 5u) return;
  const uint32_t off = folded_va & 0x1FFFFFFFu;
  const uint32_t max_len = kPhysSize - off;
  const uint32_t clamped = (byte_len < max_len) ? byte_len : max_len;
  const uint32_t p0 = off >> 12;
  const uint32_t p1 = (off + clamped - 1u) >> 12;
  g_phys_dirty_4k[p0].fetch_or(1u, std::memory_order_release);
  if (p1 != p0) [[unlikely]] {
    g_phys_dirty_4k[p1].fetch_or(1u, std::memory_order_release);
  }
}

inline void eh_mark_phys_dirty_range(uint32_t folded_va, uint32_t byte_len) noexcept {
  if (byte_len == 0u || (folded_va >> 29) != 5u) return;
  const uint32_t off = folded_va & 0x1FFFFFFFu;
  const uint32_t max_len = kPhysSize - off;
  const uint32_t clamped = (byte_len < max_len) ? byte_len : max_len;
  const uint32_t p0 = off >> 12;
  const uint32_t p1 = (off + clamped - 1u) >> 12;
  for (uint32_t p = p0; p <= p1; ++p) {
    g_phys_dirty_4k[p].fetch_or(1u, std::memory_order_release);
  }
}

inline uint32_t eh_sweep_dirty_pages(uint32_t first_page, uint32_t page_count, uint32_t* out_pages,
                                     uint32_t max_out) noexcept {
  uint32_t found = 0;
  const uint32_t end = (first_page + page_count <= kPhysPageCount) ? (first_page + page_count) : kPhysPageCount;
  for (uint32_t p = first_page; p < end; ++p) {
    if (g_phys_dirty_4k[p].exchange(0u, std::memory_order_acq_rel) != 0u) {
      if (out_pages && found < max_out) out_pages[found] = p;
      ++found;
    }
  }
  return found;
}

using MmioStoreFn = void (*)(uint32_t addr, uint32_t val);

struct EhPpcContext {
  uint32_t r1 = 0;
  uint32_t r3 = 0;
  uint32_t r4 = 0;
  uint32_t r5 = 0;
  uint32_t r6 = 0;
  float f1 = 0.0f;
  float f2 = 0.0f;
  float f3 = 0.0f;
  float f4 = 0.0f;
  uint32_t ctr = 0;
  uint32_t mmio_kicks = 0;
  uint32_t last_mmio_addr = 0;
  uint32_t last_mmio_val = 0;
  MmioStoreFn on_mmio_store = nullptr;
};

constexpr uint32_t kSynthPhysWindowBytes = 65536u;
constexpr uint32_t kSynthStackBytes = 4096u;

inline void eh_window_store_u32(EhPpcContext& ctx, uint8_t* phys_window, uint32_t va, uint32_t val) noexcept {
  if (eh_is_mmio(va)) {
    ctx.mmio_kicks++;
    ctx.last_mmio_addr = va;
    ctx.last_mmio_val = val;
    if (ctx.on_mmio_store) ctx.on_mmio_store(va, val);
    return;
  }
  const uint32_t folded = eh_fold_ea(va);
  if ((folded >> 29) == 5u) {
    const uint32_t off = folded & 0x1FFFFFFFu;
    if (off + 4u <= kSynthPhysWindowBytes) {
      const uint32_t be = __builtin_bswap32(val);
      std::memcpy(phys_window + off, &be, 4u);
    }
    eh_mark_phys_dirty_scalar(folded, 4u);
  }
}

inline uint32_t eh_window_load_u32(const uint8_t* phys_window, uint32_t va) noexcept {
  const uint32_t folded = eh_fold_ea(va);
  if ((folded >> 29) == 5u) {
    const uint32_t off = folded & 0x1FFFFFFFu;
    if (off + 4u <= kSynthPhysWindowBytes) {
      uint32_t be = 0;
      std::memcpy(&be, phys_window + off, 4u);
      return __builtin_bswap32(be);
    }
  }
  return 0u;
}

inline void eh_stack_store_u32(uint8_t* stack_buf, uint32_t stack_offset, uint32_t val) noexcept {
  if (stack_offset + 4u <= kSynthStackBytes) {
    const uint32_t be = __builtin_bswap32(val);
    std::memcpy(stack_buf + stack_offset, &be, 4u);
  }
}

inline uint32_t eh_stack_load_u32(const uint8_t* stack_buf, uint32_t stack_offset) noexcept {
  if (stack_offset + 4u <= kSynthStackBytes) {
    uint32_t be = 0;
    std::memcpy(&be, stack_buf + stack_offset, 4u);
    return __builtin_bswap32(be);
  }
  return 0u;
}

}
