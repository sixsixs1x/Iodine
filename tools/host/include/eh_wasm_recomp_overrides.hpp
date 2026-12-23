#pragma once

#include <eh_wasm_mem.hpp>

#ifdef __wasm__

#undef DEFINE_REX_FUNC
#define DEFINE_REX_FUNC(name)                                                  \
  extern "C" void __imp__##name(PPCContext& __restrict, uint8_t*);             \
  __attribute__((weak, noinline)) extern "C" void name(                        \
      PPCContext& __restrict ctx, uint8_t* base) {                             \
    [[clang::musttail]] return __imp__##name(ctx, base);                       \
  }                                                                            \
  extern "C" void __imp__##name([[maybe_unused]] PPCContext& __restrict ctx,   \
                                [[maybe_unused]] uint8_t* base)

#undef DEFINE_REX_LEAF_FUNC
#define DEFINE_REX_LEAF_FUNC(name)                                                    \
  extern "C" void __imp__##name(PPCContext& __restrict, uint8_t*);                    \
  __attribute__((weak, noinline)) extern "C" void name(                               \
      PPCContext& __restrict ctx, uint8_t* base) {                                    \
    [[clang::musttail]] return __imp__##name(ctx, base);                              \
  }                                                                                   \
  extern "C" void __imp__##name([[maybe_unused]] PPCContext& __restrict _eh_ctx_ext,  \
                                [[maybe_unused]] uint8_t* base)

#undef REX_PHYS_HOST_OFFSET
#define REX_PHYS_HOST_OFFSET(addr) 0u

#undef REX_RAW_ADDR
#define REX_RAW_ADDR(x) \
  reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(base) + ::eh::eh_fold_ea(static_cast<uint32_t>(x)))

#undef REX_LOAD_U8
#define REX_LOAD_U8(x) (*reinterpret_cast<volatile uint8_t*>(REX_RAW_ADDR(x)))

#undef REX_LOAD_U16
#define REX_LOAD_U16(x) __builtin_bswap16(*reinterpret_cast<volatile uint16_t*>(REX_RAW_ADDR(x)))

#undef REX_LOAD_U32
#define REX_LOAD_U32(x) __builtin_bswap32(*reinterpret_cast<volatile uint32_t*>(REX_RAW_ADDR(x)))

#undef REX_LOAD_U64
#define REX_LOAD_U64(x) __builtin_bswap64(*reinterpret_cast<volatile uint64_t*>(REX_RAW_ADDR(x)))

#undef REX_LOAD_STRING
#define REX_LOAD_STRING(x, len) \
  std::string_view(reinterpret_cast<const char*>(REX_RAW_ADDR(x)), (len))

#undef REX_STORE_U8
#define REX_STORE_U8(x, y)                                                                    \
  do {                                                                                        \
    const uint32_t _eh_ea = ::eh::eh_fold_ea(static_cast<uint32_t>(x));                       \
    *reinterpret_cast<volatile uint8_t*>(reinterpret_cast<uintptr_t>(base) + _eh_ea) = (y);   \
    ::eh::eh_mark_phys_dirty_scalar(_eh_ea, 1u);                                              \
  } while (0)

#undef REX_STORE_U16
#define REX_STORE_U16(x, y)                                                                                   \
  do {                                                                                                        \
    const uint32_t _eh_ea = ::eh::eh_fold_ea(static_cast<uint32_t>(x));                                       \
    *reinterpret_cast<volatile uint16_t*>(reinterpret_cast<uintptr_t>(base) + _eh_ea) = __builtin_bswap16((y));\
    ::eh::eh_mark_phys_dirty_scalar(_eh_ea, 2u);                                                              \
  } while (0)

#undef REX_STORE_U32
#define REX_STORE_U32(x, y)                                                                                   \
  do {                                                                                                        \
    const uint32_t _eh_ea = ::eh::eh_fold_ea(static_cast<uint32_t>(x));                                       \
    *reinterpret_cast<volatile uint32_t*>(reinterpret_cast<uintptr_t>(base) + _eh_ea) = __builtin_bswap32((y));\
    ::eh::eh_mark_phys_dirty_scalar(_eh_ea, 4u);                                                              \
  } while (0)

#undef REX_STORE_U64
#define REX_STORE_U64(x, y)                                                                                   \
  do {                                                                                                        \
    const uint32_t _eh_ea = ::eh::eh_fold_ea(static_cast<uint32_t>(x));                                       \
    *reinterpret_cast<volatile uint64_t*>(reinterpret_cast<uintptr_t>(base) + _eh_ea) = __builtin_bswap64((y));\
    ::eh::eh_mark_phys_dirty_scalar(_eh_ea, 8u);                                                              \
  } while (0)

#undef REX_MM_STORE_U8
#define REX_MM_STORE_U8(addr, val)                                                   \
  do {                                                                               \
    const uint32_t _mmio_addr = static_cast<uint32_t>(addr);                         \
    if (REX_IS_MMIO_ADDR(_mmio_addr)) {                                              \
      rex::runtime::MMIOHandler::global_handler()->CheckStore(_mmio_addr,            \
                                                              static_cast<u32>(val));\
    } else {                                                                         \
      REX_STORE_U8(_mmio_addr, (val));                                               \
    }                                                                                \
  } while (0)

#undef REX_MM_STORE_U16
#define REX_MM_STORE_U16(addr, val)                                                  \
  do {                                                                               \
    const uint32_t _mmio_addr = static_cast<uint32_t>(addr);                         \
    if (REX_IS_MMIO_ADDR(_mmio_addr)) {                                              \
      rex::runtime::MMIOHandler::global_handler()->CheckStore(_mmio_addr,            \
                                                              static_cast<u32>(val));\
    } else {                                                                         \
      REX_STORE_U16(_mmio_addr, (val));                                              \
    }                                                                                \
  } while (0)

#undef REX_MM_STORE_U32
#define REX_MM_STORE_U32(addr, val)                                                  \
  do {                                                                               \
    const uint32_t _mmio_addr = static_cast<uint32_t>(addr);                         \
    if (REX_IS_MMIO_ADDR(_mmio_addr)) {                                              \
      rex::runtime::MMIOHandler::global_handler()->CheckStore(_mmio_addr,            \
                                                              static_cast<u32>(val));\
    } else {                                                                         \
      REX_STORE_U32(_mmio_addr, (val));                                              \
    }                                                                                \
  } while (0)

#undef REX_MM_STORE_U64
#define REX_MM_STORE_U64(addr, val)                                                   \
  do {                                                                                \
    const uint32_t _mmio_addr = static_cast<uint32_t>(addr);                          \
    if (REX_IS_MMIO_ADDR(_mmio_addr)) {                                               \
      const uint64_t _v64 = static_cast<uint64_t>(val);                               \
      rex::runtime::MMIOHandler::global_handler()->CheckStore(                        \
          _mmio_addr, static_cast<uint32_t>(_v64 >> 32));                             \
      rex::runtime::MMIOHandler::global_handler()->CheckStore(                        \
          _mmio_addr + 4u, static_cast<uint32_t>(_v64));                              \
    } else {                                                                          \
      REX_STORE_U64(_mmio_addr, (val));                                               \
    }                                                                                 \
  } while (0)

#undef REX_MM_LOAD_U8
#define REX_MM_LOAD_U8(addr)                                                        \
  (REX_IS_MMIO_ADDR(static_cast<uint32_t>(addr))                                    \
       ? ({                                                                         \
           uint32_t _v = 0;                                                         \
           rex::runtime::MMIOHandler::global_handler()->CheckLoad(                  \
               static_cast<uint32_t>(addr), &_v);                                   \
           static_cast<uint8_t>(_v);                                                \
         })                                                                         \
       : REX_LOAD_U8(addr))

#undef REX_MM_LOAD_U16
#define REX_MM_LOAD_U16(addr)                                                       \
  (REX_IS_MMIO_ADDR(static_cast<uint32_t>(addr))                                    \
       ? ({                                                                         \
           uint32_t _v = 0;                                                         \
           rex::runtime::MMIOHandler::global_handler()->CheckLoad(                  \
               static_cast<uint32_t>(addr), &_v);                                   \
           static_cast<uint16_t>(_v);                                               \
         })                                                                         \
       : REX_LOAD_U16(addr))

#undef REX_MM_LOAD_U32
#define REX_MM_LOAD_U32(addr)                                                       \
  (REX_IS_MMIO_ADDR(static_cast<uint32_t>(addr))                                    \
       ? ({                                                                         \
           uint32_t _v = 0;                                                         \
           rex::runtime::MMIOHandler::global_handler()->CheckLoad(                  \
               static_cast<uint32_t>(addr), &_v);                                   \
           _v;                                                                      \
         })                                                                         \
       : REX_LOAD_U32(addr))

#undef REX_MM_LOAD_U64
#define REX_MM_LOAD_U64(addr)                                                       \
  (REX_IS_MMIO_ADDR(static_cast<uint32_t>(addr))                                    \
       ? ({                                                                         \
           uint32_t _hi = 0, _lo = 0;                                               \
           rex::runtime::MMIOHandler::global_handler()->CheckLoad(                  \
               static_cast<uint32_t>(addr), &_hi);                                  \
           rex::runtime::MMIOHandler::global_handler()->CheckLoad(                  \
               static_cast<uint32_t>(addr) + 4u, &_lo);                             \
           (static_cast<uint64_t>(_hi) << 32) | _lo;                                \
         })                                                                         \
       : REX_LOAD_U64(addr))

static inline void eh_simde_mm_store_ps(float* p, simde__m128 v) noexcept {
  simde_mm_store_ps(p, v);
  ::eh::eh_mark_phys_dirty_ptr(p, 16u);
}
static inline void eh_simde_mm_store_si128(simde__m128i* p, simde__m128i v) noexcept {
  simde_mm_store_si128(p, v);
  ::eh::eh_mark_phys_dirty_ptr(p, 16u);
}
static inline void* eh_tracked_memset(void* dst, int ch, size_t len) noexcept {
  void* r = std::memset(dst, ch, len);
  ::eh::eh_mark_phys_dirty_ptr(dst, static_cast<uint32_t>(len));
  return r;
}
#define simde_mm_store_ps(p, v) eh_simde_mm_store_ps((p), (v))
#define simde_mm_store_si128(p, v) eh_simde_mm_store_si128((p), (v))
#define memset(dst, ch, len) eh_tracked_memset((dst), (ch), (len))

#undef REX_PPC_SYNC
#define REX_PPC_SYNC() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#undef REX_PPC_LWSYNC
#define REX_PPC_LWSYNC() __atomic_thread_fence(__ATOMIC_ACQ_REL)
#undef REX_PPC_EIEIO
#define REX_PPC_EIEIO() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#undef REX_PPC_ISYNC
#define REX_PPC_ISYNC() __atomic_thread_fence(__ATOMIC_ACQUIRE)

static_assert(sizeof(PPCFunc*) == 4, "WASM32 indirect lookup assumes 4-byte function pointers");
#undef REX_LOOKUP_FUNC
#define REX_LOOKUP_FUNC(x, y) \
  (*reinterpret_cast<PPCFunc**>(reinterpret_cast<uintptr_t>(x) + static_cast<uint32_t>(REX_IMAGE_BASE + REX_IMAGE_SIZE) + (static_cast<uint32_t>(y) - static_cast<uint32_t>(REX_CODE_BASE))))

#endif
