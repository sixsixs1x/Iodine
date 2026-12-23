#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <utility>
#include <rex/ppc/intrinsics.h>

static_assert(std::is_const_v<std::remove_extent_t<decltype(rex::ppc::eh_fast_VectorMaskL)>>,
              "eh_fast_VectorMaskL must be const/constexpr for LLVM constant folding");
static_assert(std::is_const_v<std::remove_extent_t<decltype(rex::ppc::eh_fast_VectorMaskR)>>,
              "eh_fast_VectorMaskR must be const/constexpr for LLVM constant folding");
static_assert(std::is_const_v<std::remove_extent_t<decltype(rex::ppc::eh_fast_VectorShiftTableL)>>,
              "eh_fast_VectorShiftTableL must be const/constexpr for LLVM constant folding");
static_assert(std::is_const_v<std::remove_extent_t<decltype(rex::ppc::eh_fast_VectorShiftTableR)>>,
              "eh_fast_VectorShiftTableR must be const/constexpr for LLVM constant folding");

static inline simde__m128i ref_sllv_epi16(simde__m128i a, simde__m128i count) {
  simde__m128i zero = simde_mm_setzero_si128();
  simde__m128i r_lo = simde_mm_sllv_epi32(simde_mm_unpacklo_epi16(a, zero), simde_mm_unpacklo_epi16(count, zero));
  simde__m128i r_hi = simde_mm_sllv_epi32(simde_mm_unpackhi_epi16(a, zero), simde_mm_unpackhi_epi16(count, zero));
  simde__m128i m = simde_mm_set1_epi32(0xFFFF);
  return simde_mm_packus_epi32(simde_mm_and_si128(r_lo, m), simde_mm_and_si128(r_hi, m));
}

static inline simde__m128i ref_srlv_epi16(simde__m128i a, simde__m128i count) {
  simde__m128i zero = simde_mm_setzero_si128();
  simde__m128i r_lo = simde_mm_srlv_epi32(simde_mm_unpacklo_epi16(a, zero), simde_mm_unpacklo_epi16(count, zero));
  simde__m128i r_hi = simde_mm_srlv_epi32(simde_mm_unpackhi_epi16(a, zero), simde_mm_unpackhi_epi16(count, zero));
  return simde_mm_packus_epi32(r_lo, r_hi);
}

static inline simde__m128i ref_srav_epi16(simde__m128i a, simde__m128i count) {
  simde__m128i zero = simde_mm_setzero_si128();
  simde__m128i a_lo = simde_mm_srai_epi32(simde_mm_unpacklo_epi16(a, a), 16);
  simde__m128i a_hi = simde_mm_srai_epi32(simde_mm_unpackhi_epi16(a, a), 16);
  simde__m128i r_lo = simde_mm_srav_epi32(a_lo, simde_mm_unpacklo_epi16(count, zero));
  simde__m128i r_hi = simde_mm_srav_epi32(a_hi, simde_mm_unpackhi_epi16(count, zero));
  return simde_mm_packs_epi32(r_lo, r_hi);
}

static inline simde__m128i ref_perm_epi8(simde__m128i a, simde__m128i b, simde__m128i c) {
  simde__m128i d = simde_mm_set1_epi8(0xF);
  simde__m128i e = simde_mm_sub_epi8(d, simde_mm_and_si128(c, d));
  return simde_mm_blendv_epi8(simde_mm_shuffle_epi8(a, e), simde_mm_shuffle_epi8(b, e),
                              simde_mm_slli_epi32(c, 3));
}

static inline simde__m128i ref_vslo(simde__m128i a, simde__m128i b) {
  int s = (simde_mm_extract_epi8(b, 0) >> 3) & 0xF;
  if (s == 0) return a;
  alignas(16) uint8_t src[16], dst[16];
  simde_mm_store_si128(reinterpret_cast<simde__m128i*>(src), a);
  std::memset(dst, 0, sizeof(dst));
  std::memcpy(dst + s, src, 16 - s);
  return simde_mm_load_si128(reinterpret_cast<const simde__m128i*>(dst));
}

static inline simde__m128i ref_vsro(simde__m128i a, simde__m128i b) {
  int s = (simde_mm_extract_epi8(b, 0) >> 3) & 0xF;
  if (s == 0) return a;
  alignas(16) uint8_t src[16], dst[16];
  simde_mm_store_si128(reinterpret_cast<simde__m128i*>(src), a);
  std::memset(dst, 0, sizeof(dst));
  std::memcpy(dst, src + s, 16 - s);
  return simde_mm_load_si128(reinterpret_cast<const simde__m128i*>(dst));
}

static inline bool eq(v128_t x, v128_t y) {
  return wasm_v128_any_true(wasm_v128_xor(x, y)) == 0;
}

static inline simde__m128i ref_alignr_epi8(simde__m128i a, simde__m128i b, int count) {
  alignas(16) uint8_t ba[16], bb[16], out[16];
  simde_mm_store_si128(reinterpret_cast<simde__m128i*>(ba), a);
  simde_mm_store_si128(reinterpret_cast<simde__m128i*>(bb), b);
  for (int i = 0; i < 16; ++i) {
    const int pos = count + i;
    out[i] = (pos > 31) ? 0 : (pos > 15 ? ba[pos & 15] : bb[pos]);
  }
  return simde_mm_load_si128(reinterpret_cast<const simde__m128i*>(out));
}

template <int Count>
static int check_alignr_case(v128_t a, v128_t b, uint64_t& cases) {
  ++cases;
  return eq(ref_alignr_epi8(a, b, Count), eh_fast_alignr_epi8(a, b, Count)) ? 0 : 1;
}

template <int... Cs>
static int check_alignr_all(v128_t a, v128_t b, uint64_t& cases, std::integer_sequence<int, Cs...>) {
  return (check_alignr_case<Cs>(a, b, cases) + ...);
}

template <int K>
static int check_const_shift() {
  int fail = 0;
  const v128_t c = simde_mm_set1_epi16(static_cast<int16_t>(K));
  for (uint32_t base = 0; base < 65536; base += 8) {
    alignas(16) uint16_t av[8];
    for (int i = 0; i < 8; ++i) av[i] = static_cast<uint16_t>(base + i);
    const v128_t a = wasm_v128_load(av);
    if (!eq(ref_sllv_epi16(a, c), rex::ppc::eh_fast_sllv_epi16(a, c))) { ++fail; break; }
    if (!eq(ref_srlv_epi16(a, c), rex::ppc::eh_fast_srlv_epi16(a, c))) { ++fail; break; }
    if (!eq(ref_srav_epi16(a, c), rex::ppc::eh_fast_srav_epi16(a, c))) { ++fail; break; }
  }
  return fail;
}

int main() {
  const uint16_t shifts[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 32, 256, 65535};
  int fail = 0;
  uint64_t cases = 0;

  fail += check_const_shift<0>() + check_const_shift<1>() + check_const_shift<3>() +
          check_const_shift<7>() + check_const_shift<8>() + check_const_shift<15>() +
          check_const_shift<16>() + check_const_shift<31>();
  cases += 8ull * 8192ull * 3ull;

  for (int mode = 0; mode < 2; ++mode) {
    for (uint32_t sIdx = 0; sIdx < sizeof(shifts) / sizeof(shifts[0]); ++sIdx) {
      for (uint32_t base = 0; base < 65536; base += 8) {
        alignas(16) uint16_t av[8], cv[8];
        for (int i = 0; i < 8; ++i) {
          av[i] = static_cast<uint16_t>(base + i);
          cv[i] = (mode == 0) ? shifts[sIdx] : shifts[(sIdx + i) % (sizeof(shifts) / sizeof(shifts[0]))];
        }
        const v128_t a = wasm_v128_load(av);
        const v128_t c = wasm_v128_load(cv);
        if (!eq(ref_sllv_epi16(a, c), rex::ppc::eh_fast_sllv_epi16(a, c))) { ++fail; break; }
        if (!eq(ref_srlv_epi16(a, c), rex::ppc::eh_fast_srlv_epi16(a, c))) { ++fail; break; }
        if (!eq(ref_srav_epi16(a, c), rex::ppc::eh_fast_srav_epi16(a, c))) { ++fail; break; }
        cases += 3;
      }
    }
  }

  alignas(16) uint8_t pa[16], pb[16], pc[16];
  for (int i = 0; i < 16; ++i) { pa[i] = static_cast<uint8_t>(0x10 + i); pb[i] = static_cast<uint8_t>(0xA0 + i); }
  const v128_t va = wasm_v128_load(pa);
  const v128_t vb = wasm_v128_load(pb);
  for (int base = 0; base < 256; ++base) {
    for (int i = 0; i < 16; ++i) pc[i] = static_cast<uint8_t>((base + i * 17) & 0xFF);
    const v128_t vc = wasm_v128_load(pc);
    if (!eq(ref_perm_epi8(va, vb, vc), rex::ppc::eh_fast_perm_epi8_(va, vb, vc))) ++fail;
    if (!eq(ref_vslo(va, vc), rex::ppc::eh_fast_vslo(va, vc))) ++fail;
    if (!eq(ref_vsro(va, vc), rex::ppc::eh_fast_vsro(va, vc))) ++fail;
    cases += 3;
  }

  for (int pat = 0; pat < 16; ++pat) {
    alignas(16) uint8_t aa[16], bb[16];
    for (int i = 0; i < 16; ++i) {
      aa[i] = static_cast<uint8_t>((pat * 19 + i * 7 + 1) & 0xFF);
      bb[i] = static_cast<uint8_t>((pat * 31 + i * 13 + 0x80) & 0xFF);
    }
    const v128_t a = wasm_v128_load(aa);
    const v128_t b = wasm_v128_load(bb);
    fail += check_alignr_all(a, b, cases, std::make_integer_sequence<int, 36>{});
    fail += check_alignr_case<255>(a, b, cases);
  }

  if (std::memcmp(rex::ppc::VectorMaskL, rex::ppc::eh_fast_VectorMaskL, sizeof(rex::ppc::VectorMaskL)) ||
      std::memcmp(rex::ppc::VectorMaskR, rex::ppc::eh_fast_VectorMaskR, sizeof(rex::ppc::VectorMaskR)) ||
      std::memcmp(rex::ppc::VectorShiftTableL, rex::ppc::eh_fast_VectorShiftTableL, sizeof(rex::ppc::VectorShiftTableL)) ||
      std::memcmp(rex::ppc::VectorShiftTableR, rex::ppc::eh_fast_VectorShiftTableR, sizeof(rex::ppc::VectorShiftTableR))) {
    ++fail;
  }
  cases += 4;

  std::printf("{\"passed\":%s,\"fail\":%d,\"cases\":%llu}\n", fail == 0 ? "true" : "false", fail,
              static_cast<unsigned long long>(cases));
  return fail == 0 ? 0 : 1;
}
