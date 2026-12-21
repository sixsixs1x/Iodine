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

extern std::atomic<uint8_t> g_phys_dirty_4k[kPhysPageCount];

inline void eh_mark_phys_dirty_scalar(uint32_t , uint32_t ) noexcept {}

inline void eh_mark_phys_dirty_range(uint32_t , uint32_t ) noexcept {}

inline void eh_mark_phys_dirty_ptr(const void* , uint32_t ) noexcept {}

}
