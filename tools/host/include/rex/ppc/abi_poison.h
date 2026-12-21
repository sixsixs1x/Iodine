#pragma once
#include <cstdint>
struct PPCContext;
namespace rex::ppc {
inline void AbiPoisonPreCall(PPCContext&, uint32_t) noexcept {}
inline void AbiPoisonPostCall(PPCContext&, uint32_t) noexcept {}
inline uint32_t AbiPoisonLrSlotValue(uint32_t) noexcept { return 0; }
inline void AbiPoisonLrSlotCheck(uint32_t, uint32_t, uint32_t) noexcept {}
}
