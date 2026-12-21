#pragma once
#include <cstdint>
namespace rex::ppc {
inline void ProbeCall(uint64_t, uint64_t, uint32_t) noexcept {}
inline void ProbeIndirect(uint32_t, uint32_t) noexcept {}
}
