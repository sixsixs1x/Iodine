import fs from "node:fs";
import path from "node:path";
import { assertInsideBuild, resolveShiftglueKit } from "./toolchain.js";

function writeIfChanged(dst, content) {
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  if (!fs.existsSync(dst) || fs.readFileSync(dst, "utf8") !== content) {
    fs.writeFileSync(dst, content, "utf8");
  }
}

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
  for (const [needle, repl] of patches) {
    if (!intrSrc.includes(needle)) {
      throw new Error(`Expected needle not found in ${intrSrcPath}: ${needle}`);
    }
    intrSrc = intrSrc.replace(needle, repl);
  }
  writeIfChanged(path.join(outPpcDir, "intrinsics.h"), intrSrc);

  return outRoot;
}
