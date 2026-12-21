#pragma once

#include <bit>
#include <cstdint>

#if defined(__EMSCRIPTEN__) || defined(__wasm__)
#define REX_PLATFORM_WASM 1
#define REX_ARCH_WASM32 1
#else
#define REX_PLATFORM_WASM 0
#define REX_ARCH_WASM32 0
#endif

#define REX_PLATFORM_MAC 0
#define REX_PLATFORM_WIN32 0
#define REX_PLATFORM_ANDROID 0
#define REX_PLATFORM_GNU_LINUX 0
#define REX_PLATFORM_LINUX 0

#if defined(__clang__)
#define REX_COMPILER_CLANG 1
#else
#define REX_COMPILER_CLANG 0
#endif
#define REX_COMPILER_GNUC 0
#define REX_COMPILER_MSVC 0
#define REX_COMPILER_MINGW32 0
#define REX_COMPILER_INTEL 0
#define REX_COMPILER_UNKNOWN 0

#define REX_ARCH_AMD64 0
#define REX_ARCH_ARM64 0
#define REX_ARCH_PPC 0

#define _REXPACKEDSCOPE(body)    \
  _Pragma("pack(push, 1)") body; \
  _Pragma("pack(pop)");

#define REXPACKEDSTRUCT(name, value) _REXPACKEDSCOPE(struct name value)
#define REXPACKEDSTRUCTANONYMOUS(value) _REXPACKEDSCOPE(struct value)
#define REXPACKEDUNION(name, value) _REXPACKEDSCOPE(union name value)

#define REX_HAS_BUILTIN_STRLEN 1

namespace rex::platform {
inline constexpr char kPathSeparator = '/';
}
