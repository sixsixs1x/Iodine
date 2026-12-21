#pragma once

#include <cmath>
#include <cstdint>
#include <rex/types.h>
#include <simde/x86/sse.h>

#ifndef _MM_DENORMALS_ZERO_MASK
#define _MM_DENORMALS_ZERO_MASK 0x0040
#endif

namespace rex::platform {

struct FPSCRPlatform {
  static constexpr size_t RoundShift = 13;
  static constexpr size_t RoundMaskVal = 0x6000;
  static constexpr size_t FlushMask = 0x8040;
  static constexpr u32 ExceptionMask = 0x1F80;
  static constexpr size_t GuestToHost[] = {0x0000, 0x6000, 0x4000, 0x2000};

  static inline u32& tls_csr() noexcept {
    static thread_local u32 s_csr = ExceptionMask;
    return s_csr;
  }

  static inline u32 getcsr() noexcept { return tls_csr(); }
  static inline void setcsr(u32 csr) noexcept { tls_csr() = csr; }
  static inline void InitHostExceptions(u32& csr) noexcept { csr |= ExceptionMask; }
};

}
