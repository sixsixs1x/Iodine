#pragma once
#include <cstddef>
#include <cstdint>
namespace rex::ppc {
template <typename T>
inline void RefStore(volatile T* p, uint32_t, T v, bool = true) noexcept { *p = v; }
inline void RefStoreBytes(void*, uint32_t, const void*, size_t) noexcept {}
}
