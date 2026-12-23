import fs from "node:fs";
import path from "node:path";
import { assertInsideBuild, resolveShiftglueKit } from "./toolchain.js";

function writeIfChanged(dst, content) {
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  if (!fs.existsSync(dst) || fs.readFileSync(dst, "utf8") !== content) {
    fs.writeFileSync(dst, content, "utf8");
  }
}

const FAST_KERNEL_SOURCE = `
#if defined(__wasm__) && defined(__wasm_simd128__)
@@TABLES@@
inline simde__m128i eh_fast_perm_epi8_(simde__m128i a, simde__m128i b, simde__m128i c) {
  const v128_t k = wasm_v128_and(c, wasm_i8x16_splat(0x1F));
  const v128_t idxA = wasm_i8x16_sub(wasm_i8x16_splat(15), k);
  const v128_t idxB = wasm_i8x16_sub(wasm_i8x16_splat(31), k);
  return wasm_v128_or(wasm_i8x16_swizzle(a, idxA), wasm_i8x16_swizzle(b, idxB));
}
inline simde__m128i eh_fast_vslo(simde__m128i a, simde__m128i b) {
  const int8_t n = static_cast<int8_t>((simde_mm_extract_epi8(b, 0) >> 3) & 0xF);
  const v128_t iota = wasm_u8x16_const(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  return wasm_i8x16_swizzle(a, wasm_i8x16_sub(iota, wasm_i8x16_splat(n)));
}
inline simde__m128i eh_fast_vsro(simde__m128i a, simde__m128i b) {
  const int8_t n = static_cast<int8_t>((simde_mm_extract_epi8(b, 0) >> 3) & 0xF);
  const v128_t iota = wasm_u8x16_const(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  return wasm_i8x16_swizzle(a, wasm_i8x16_add(iota, wasm_i8x16_splat(n)));
}
inline simde__m128i eh_fast_sllv_epi16(simde__m128i a, simde__m128i count) {
  const uint32_t c0 = wasm_u16x8_extract_lane(count, 0);
  if (__builtin_constant_p(c0) && !wasm_v128_any_true(wasm_i16x8_ne(count, wasm_i16x8_splat(static_cast<int16_t>(c0))))) {
    return (c0 >= 16u) ? wasm_i16x8_splat(0) : wasm_i16x8_shl(a, c0);
  }
  const v128_t c = wasm_u16x8_min(count, wasm_i16x8_splat(16));
  const v128_t lo_lut = wasm_u8x16_const(1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0);
  const v128_t hi_lut = wasm_u8x16_const(0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16, 32, 64, 128);
  const v128_t lo = wasm_i8x16_swizzle(lo_lut, wasm_v128_or(c, wasm_i16x8_splat(0x1000)));
  const v128_t hi = wasm_i8x16_swizzle(hi_lut, wasm_i16x8_shl(c, 8));
  return wasm_i16x8_mul(a, wasm_v128_or(lo, hi));
}
inline simde__m128i eh_fast_srlv_epi16(simde__m128i a, simde__m128i count) {
  const uint32_t c0 = wasm_u16x8_extract_lane(count, 0);
  if (__builtin_constant_p(c0) && !wasm_v128_any_true(wasm_i16x8_ne(count, wasm_i16x8_splat(static_cast<int16_t>(c0))))) {
    return (c0 >= 16u) ? wasm_i16x8_splat(0) : wasm_u16x8_shr(a, c0);
  }
  const v128_t c = wasm_u16x8_min(count, wasm_i16x8_splat(16));
  const v128_t lo_lut = wasm_u8x16_const(0, 0, 0, 0, 0, 0, 0, 0, 128, 64, 32, 16, 8, 4, 2, 1);
  const v128_t hi_lut = wasm_u8x16_const(128, 64, 32, 16, 8, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0);
  const v128_t lo = wasm_i8x16_swizzle(lo_lut, c);
  const v128_t hi = wasm_i8x16_swizzle(hi_lut, wasm_v128_or(wasm_i16x8_shl(c, 8), wasm_i16x8_splat(0x0010)));
  const v128_t mul = wasm_v128_or(lo, hi);
  const v128_t lo32 = wasm_u32x4_shr(wasm_u32x4_extmul_low_u16x8(a, mul), 15);
  const v128_t hi32 = wasm_u32x4_shr(wasm_u32x4_extmul_high_u16x8(a, mul), 15);
  return wasm_i8x16_shuffle(lo32, hi32, 0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
}
inline simde__m128i eh_fast_srav_epi16(simde__m128i a, simde__m128i count) {
  const uint32_t c0 = wasm_u16x8_extract_lane(count, 0);
  if (__builtin_constant_p(c0) && !wasm_v128_any_true(wasm_i16x8_ne(count, wasm_i16x8_splat(static_cast<int16_t>(c0))))) {
    return wasm_i16x8_shr(a, c0 >= 15u ? 15u : c0);
  }
  const v128_t c = wasm_u16x8_min(count, wasm_i16x8_splat(15));
  const v128_t lo_lut = wasm_u8x16_const(0, 0, 0, 0, 0, 0, 0, 0, 128, 64, 32, 16, 8, 4, 2, 1);
  const v128_t hi_lut = wasm_u8x16_const(0, 64, 32, 16, 8, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0);
  const v128_t lo = wasm_i8x16_swizzle(lo_lut, c);
  const v128_t hi = wasm_i8x16_swizzle(hi_lut, wasm_i16x8_shl(c, 8));
  const v128_t mul = wasm_v128_or(lo, hi);
  const v128_t lo32 = wasm_i32x4_shr(wasm_i32x4_extmul_low_i16x8(a, mul), 15);
  const v128_t hi32 = wasm_i32x4_shr(wasm_i32x4_extmul_high_i16x8(a, mul), 15);
  const v128_t shifted = wasm_i8x16_shuffle(lo32, hi32, 0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
  return wasm_v128_bitselect(a, shifted, wasm_i16x8_eq(c, wasm_i16x8_splat(0)));
}
template <int Count>
inline simde__m128i eh_fast_alignr_impl(simde__m128i a, simde__m128i b) noexcept {
  static_assert(Count >= 0 && Count <= 255, "simde_mm_alignr_epi8 count must be in 0..255");
  if constexpr (Count >= 32) {
    return wasm_i8x16_splat(0);
  } else if constexpr (Count == 0) {
    return b;
  } else if constexpr (Count == 16) {
    return a;
  } else if constexpr (Count < 16) {
    return wasm_i8x16_shuffle(
        b, a,
        Count + 0, Count + 1, Count + 2, Count + 3,
        Count + 4, Count + 5, Count + 6, Count + 7,
        Count + 8, Count + 9, Count + 10, Count + 11,
        Count + 12, Count + 13, Count + 14, Count + 15);
  } else {
    constexpr int s = Count - 16;
    const v128_t z = wasm_i8x16_splat(0);
    return wasm_i8x16_shuffle(
        a, z,
        (s + 0 < 16) ? (s + 0) : 16, (s + 1 < 16) ? (s + 1) : 16,
        (s + 2 < 16) ? (s + 2) : 16, (s + 3 < 16) ? (s + 3) : 16,
        (s + 4 < 16) ? (s + 4) : 16, (s + 5 < 16) ? (s + 5) : 16,
        (s + 6 < 16) ? (s + 6) : 16, (s + 7 < 16) ? (s + 7) : 16,
        (s + 8 < 16) ? (s + 8) : 16, (s + 9 < 16) ? (s + 9) : 16,
        (s + 10 < 16) ? (s + 10) : 16, (s + 11 < 16) ? (s + 11) : 16,
        (s + 12 < 16) ? (s + 12) : 16, (s + 13 < 16) ? (s + 13) : 16,
        (s + 14 < 16) ? (s + 14) : 16, (s + 15 < 16) ? (s + 15) : 16);
  }
}
#define eh_fast_alignr_epi8(a, b, count) ::rex::ppc::eh_fast_alignr_impl<(count)>((a), (b))
#endif

`;

export function ensureWasmPpcHeaders(rootDir) {
  const kitPpcDir = path.join(resolveShiftglueKit(rootDir), "include", "rex", "ppc");
  const outRoot = assertInsideBuild(rootDir, path.join(rootDir, "build", "game", "inc-wasm"));
  const outPpcDir = assertInsideBuild(rootDir, path.join(outRoot, "rex", "ppc"));

  const ctxSrcPath = path.join(kitPpcDir, "context.h");
  let ctxSrc = fs.readFileSync(ctxSrcPath, "utf8").replace(/\r\n/g, "\n");
  const ctxTarget = `  inline void setFromMask(simde__m128 mask, int imm) noexcept {
    int m = simde_mm_movemask_ps(mask);
    lt = m == imm;
    gt = 0;
    eq = m == 0;
    so = 0;
  }

  inline void setFromMask(simde__m128i mask, int imm) noexcept {
    int m = simde_mm_movemask_epi8(mask);
    lt = m == imm;
    gt = 0;
    eq = m == 0;
    so = 0;
  }`;
  if (!ctxSrc.includes(ctxTarget)) {
    throw new Error(`Unexpected setFromMask layout in ${ctxSrcPath}`);
  }
  const ctxPatch = `#if defined(__wasm__) && defined(__wasm_simd128__)
  inline void setFromMask(simde__m128 mask, int imm) noexcept {
    int m = (imm == 0xF) ? simde_mm_movemask_ps(mask) : simde_mm_movemask_epi8(mask);
    lt = m == imm;
    gt = 0;
    eq = m == 0;
    so = 0;
  }
#else
${ctxTarget}
#endif`;
  ctxSrc = ctxSrc.replace(ctxTarget, ctxPatch);
  writeIfChanged(path.join(outPpcDir, "context.h"), ctxSrc);

  const intrSrcPath = path.join(kitPpcDir, "intrinsics.h");
  let intrSrc = fs.readFileSync(intrSrcPath, "utf8").replace(/\r\n/g, "\n");

  const patches = [
    [
      '#error "Unsupported architecture for simde_mm_vsl (only x86_64 and ARM64 supported)"',
      `simde__m128i low_shifted = simde_mm_sll_epi64(a, simde_mm_cvtsi32_si128(shift));
  simde__m128i high_carry = simde_mm_slli_si128(simde_mm_srl_epi64(a, simde_mm_cvtsi32_si128(64 - shift)), 8);
  return simde_mm_or_si128(low_shifted, high_carry);`,
    ],
    [
      '#error "Unsupported architecture for simde_mm_vslo (only x86_64 and ARM64 supported)"',
      `alignas(16) uint8_t src[16], dst[16];
  simde_mm_store_si128(reinterpret_cast<simde__m128i*>(src), a);
  std::memset(dst, 0, sizeof(dst));
  std::memcpy(dst + shift_bytes, src, 16 - shift_bytes);
  return simde_mm_load_si128(reinterpret_cast<const simde__m128i*>(dst));`,
    ],
    [
      '#error "Unsupported architecture for simde_mm_vsro (only x86_64 and ARM64 supported)"',
      `alignas(16) uint8_t src[16], dst[16];
  simde_mm_store_si128(reinterpret_cast<simde__m128i*>(src), a);
  std::memset(dst, 0, sizeof(dst));
  std::memcpy(dst, src + shift_bytes, 16 - shift_bytes);
  return simde_mm_load_si128(reinterpret_cast<const simde__m128i*>(dst));`,
    ],
  ];
  patches.push([
    "#include <simde/x86/sse4.1.h>",
    `#include <simde/x86/sse4.1.h>
#if defined(__wasm__) && defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif`,
  ]);
  for (const [needle, repl] of patches) {
    if (!intrSrc.includes(needle)) {
      throw new Error(`Expected needle not found in ${intrSrcPath}: ${needle}`);
    }
    intrSrc = intrSrc.replace(needle, repl);
  }
  const tables = ["VectorMaskL", "VectorMaskR", "VectorShiftTableL", "VectorShiftTableR"].map((name) => {
    const m = intrSrc.match(new RegExp(`inline uint8_t ${name}\\[\\] = \\{[\\s\\S]*?\\};`));
    if (!m) throw new Error(`Missing table ${name} in ${intrSrcPath}`);
    return m[0].replace(`inline uint8_t ${name}`, `alignas(16) inline constexpr uint8_t eh_fast_${name}`);
  });
  const nsEnd = intrSrc.lastIndexOf("}  // namespace rex::ppc");
  if (nsEnd < 0) throw new Error(`Missing namespace end in ${intrSrcPath}`);
  intrSrc = intrSrc.slice(0, nsEnd) + FAST_KERNEL_SOURCE.replace("@@TABLES@@", () => tables.join("\n")) + intrSrc.slice(nsEnd);
  intrSrc += [
    "",
    "#if defined(__wasm__) && defined(__wasm_simd128__)",
    ...["perm_epi8_", "vslo", "vsro", "sllv_epi16", "srlv_epi16", "srav_epi16",
      "VectorMaskL", "VectorMaskR", "VectorShiftTableL", "VectorShiftTableR"].map((n) => `using rex::ppc::eh_fast_${n};`),
    "#endif",
    "",
  ].join("\n");
  writeIfChanged(path.join(outPpcDir, "intrinsics.h"), intrSrc);

  return outRoot;
}
