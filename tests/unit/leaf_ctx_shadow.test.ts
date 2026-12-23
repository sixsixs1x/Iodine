import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { hotKernelPredicate, transformLeafCtxShadow } from "../../tools/leaf-ctx-shadow.js";

describe("UB-free leaf PPCContext shadowing (tools/leaf-ctx-shadow.js)", () => {
  it("shadows pure vector-store leaf functions with RAII guard over only touched fields", () => {
    const src = `
#include "pch.h"

DEFINE_REX_FUNC(vec_kernel) {
  ctx.v0.u32[0] = ctx.r3.u32;
  ctx.cr0.compare(ctx.r3.s32, 0, ctx.xer);
  ctx.fpscr.enableFlushMode();
  simde_mm_store_si128(reinterpret_cast<simde__m128i*>(REX_RAW_ADDR(ctx.r4.u32 + 0)), ctx.v0.s128);
  simde_mm_store_si128(reinterpret_cast<simde__m128i*>(REX_RAW_ADDR(ctx.r4.u32 + 16)), ctx.v1.s128);
  simde_mm_store_si128(reinterpret_cast<simde__m128i*>(REX_RAW_ADDR(ctx.r4.u32 + 32)), ctx.v0.s128);
  simde_mm_store_si128(reinterpret_cast<simde__m128i*>(REX_RAW_ADDR(ctx.r4.u32 + 48)), ctx.v1.s128);
}
`;
    const res = transformLeafCtxShadow(src);
    expect(res.shadowedCount).toBe(1);
    expect(res.shadowedNames).toEqual(["vec_kernel"]);
    expect(res.code).toContain("DEFINE_REX_LEAF_FUNC(vec_kernel)");
    expect(res.code).toContain("local.cr0=ext.cr0;");
    expect(res.code).toContain("local.fpscr=ext.fpscr;");
    expect(res.code).toContain("local.r3=ext.r3;");
    expect(res.code).toContain("local.r4=ext.r4;");
    expect(res.code).toContain("local.v0=ext.v0;");
    expect(res.code).toContain("local.v1=ext.v1;");
    expect(res.code).toContain("local.xer=ext.xer;");
    expect(res.code).toContain("ext.v0=local.v0;");
    expect(res.code).not.toContain("local.v2=");
    expect(res.code).not.toContain("local.r5=");
  });

  it("rejects non-leaf functions, address-of ctx, unknown fields, MMIO, exceptions, and preprocessor directives", () => {
    const cases = [
      `DEFINE_REX_FUNC(calls_sub) {
        ctx.v0.u32[0] = ctx.r3.u32;
        simde_mm_store_si128(0, ctx.v0.s128); simde_mm_store_si128(0, ctx.v0.s128);
        simde_mm_store_si128(0, ctx.v0.s128); simde_mm_store_si128(0, ctx.v0.s128);
        sub_12345678(ctx, base);
      }`,
      `DEFINE_REX_FUNC(indirect_call) {
        ctx.v0.u32[0] = ctx.r3.u32;
        simde_mm_store_si128(0, ctx.v0.s128); simde_mm_store_si128(0, ctx.v0.s128);
        simde_mm_store_si128(0, ctx.v0.s128); simde_mm_store_si128(0, ctx.v0.s128);
        REX_CALL_INDIRECT_FUNC(ctx.ctr.u32);
      }`,
      `DEFINE_REX_FUNC(addr_of_ctx) {
        auto* p = &ctx.v0;
        simde_mm_store_si128(0, p->s128); simde_mm_store_si128(0, p->s128);
        simde_mm_store_si128(0, p->s128); simde_mm_store_si128(0, p->s128);
      }`,
      `DEFINE_REX_FUNC(mmio_fn) {
        ctx.v0.u32[0] = ctx.r3.u32;
        REX_MM_STORE_U32(ctx.r4.u32, 1);
        simde_mm_store_si128(0, ctx.v0.s128); simde_mm_store_si128(0, ctx.v0.s128);
        simde_mm_store_si128(0, ctx.v0.s128); simde_mm_store_si128(0, ctx.v0.s128);
      }`,
      `DEFINE_REX_FUNC(unknown_member) {
        ctx.v0.u32[0] = ctx.bogus_field;
        simde_mm_store_si128(0, ctx.v0.s128); simde_mm_store_si128(0, ctx.v0.s128);
        simde_mm_store_si128(0, ctx.v0.s128); simde_mm_store_si128(0, ctx.v0.s128);
      }`,
      `DEFINE_REX_FUNC(pp_inside) {
        ctx.v0.u32[0] = ctx.r3.u32;
#ifdef FOO
        ctx.r4.u32 = 1;
#endif
        simde_mm_store_si128(0, ctx.v0.s128); simde_mm_store_si128(0, ctx.v0.s128);
        simde_mm_store_si128(0, ctx.v0.s128); simde_mm_store_si128(0, ctx.v0.s128);
      }`,
      `DEFINE_REX_FUNC(tiny_vec) {
        ctx.v0.u32[0] = ctx.r3.u32;
        simde_mm_store_si128(0, ctx.v0.s128);
        simde_mm_store_si128(0, ctx.v0.s128);
      }`,
    ];
    for (const c of cases) {
      const res = transformLeafCtxShadow(c);
      expect(res.shadowedCount).toBe(0);
      expect(res.code).toBe(c);
    }
  });

  it("ignores braces and forbidden tokens inside comments and string/char literals", () => {
    const src = `
// DEFINE_REX_FUNC(fake_commented) {
DEFINE_REX_FUNC(comment_safe_leaf) {
  /* } sub_12345678(ctx, base); &ctx */
  const char* s = "} sub_12345678(ctx, base);";
  const char c = '}';
  ctx.v3.u32[0] = ctx.r3.u32 + static_cast<uint32_t>(c) + static_cast<uint32_t>(s[0]);
  simde_mm_store_si128(0, ctx.v3.s128);
  simde_mm_store_si128(0, ctx.v3.s128);
  simde_mm_store_si128(0, ctx.v3.s128);
  simde_mm_store_si128(0, ctx.v3.s128);
}
`;
    const res = transformLeafCtxShadow(src);
    expect(res.shadowedCount).toBe(1);
    expect(res.shadowedNames).toEqual(["comment_safe_leaf"]);
    expect(res.code).toContain("DEFINE_REX_LEAF_FUNC(comment_safe_leaf)");
    expect(res.code).toContain("// DEFINE_REX_FUNC(fake_commented) {");
  });

  it("allows binary bitwise AND with ctx fields while still rejecting unary address-of &ctx", () => {
    const okSrc = `
DEFINE_REX_FUNC(bitand_leaf) {
  uint32_t m = 0xFFu & ctx.r10.u32;
  uint32_t n = (m + 1u) & ctx.r11.u32;
  ctx.v0.u32[0] = n;
  simde_mm_store_si128(0, ctx.v0.s128);
  simde_mm_store_si128(0, ctx.v0.s128);
  simde_mm_store_si128(0, ctx.v0.s128);
  simde_mm_store_si128(0, ctx.v0.s128);
}`;
    const rOk = transformLeafCtxShadow(okSrc);
    expect(rOk.shadowedCount).toBe(1);
    expect(rOk.code).toContain("DEFINE_REX_LEAF_FUNC(bitand_leaf)");

    const badSrc = `
DEFINE_REX_FUNC(unary_addr_leaf) {
  auto* p = (&ctx.v0);
  simde_mm_store_si128(0, p->s128);
  simde_mm_store_si128(0, p->s128);
  simde_mm_store_si128(0, p->s128);
  simde_mm_store_si128(0, p->s128);
}`;
    const rBad = transformLeafCtxShadow(badSrc);
    expect(rBad.shadowedCount).toBe(0);
    expect(rBad.code).toBe(badSrc);
  });

  it("preserves host NtOpenFile OpenOptions arg-5 and async CurrentByteOffset invariants", () => {
    const ioSrc = fs.readFileSync(
      path.resolve(process.cwd(), "tools", "host", "src", "eh_kernel_io_video_audio.cpp"),
      "utf8"
    );
    expect(ioSrc).toMatch(/EH_EXPORT\(NtOpenFile\)[\s\S]{0,600}open_opts\s*=\s*eh::arg_u32\(ctx,\s*base,\s*5\);/);
    expect(ioSrc).toMatch(/if\s*\(job\.file->is_synchronous\s*&&/);
    expect(ioSrc).toContain("threadWatch");
  });

  it("limits fast vector helpers and shadowing to the configured hot ranges", () => {
    const body = `
  ctx.v0.s128 = simde_mm_perm_epi8_(ctx.v1.s128, ctx.v2.s128, simde_mm_load_si128((simde__m128i*)VectorMaskL));
  simde_mm_store_si128(0, ctx.v0.s128);
  simde_mm_store_si128(0, ctx.v0.s128);
  simde_mm_store_si128(0, ctx.v0.s128);
  simde_mm_store_si128(0, ctx.v0.s128);
}`;
    const cold = `DEFINE_REX_FUNC(sub_82000000) {${body}\n`;
    const hotLeaf = `DEFINE_REX_FUNC(sub_82001000) {${body}\n`;
    const hotCaller = `DEFINE_REX_FUNC(sub_82001100) {\n  sub_82000000(ctx, base);${body}\n`;
    const isHot = hotKernelPredicate([["0x82001000", "0x82002000"]]);

    expect(transformLeafCtxShadow(cold, { isHot }).code).toBe(cold);

    const res = transformLeafCtxShadow(cold + hotLeaf + cold + hotCaller + cold, { isHot });
    expect(res.hotNames).toEqual(["sub_82001000", "sub_82001100"]);
    expect(res.shadowedNames).toEqual(["sub_82001000"]);
    expect(res.code.split(cold).length - 1).toBe(3);
    expect(res.code.match(/eh_fast_perm_epi8_/g)?.length).toBe(2);
    expect(res.code.match(/eh_fast_VectorMaskL/g)?.length).toBe(2);
  });

  it("validates the title's hot ranges and treats an empty list as no hot code", () => {
    const cfg = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), "title-config.json"), "utf8"));
    const isHot = hotKernelPredicate(cfg.hotVectorKernels);
    expect(cfg.hotVectorKernels.length).toBeGreaterThan(0);
    expect(isHot("sub_82000000")).toBe(false);
    expect(isHot("__savevmx_64")).toBe(false);
    expect(hotKernelPredicate([])("sub_82001000")).toBe(false);
    expect(() => hotKernelPredicate([["0x82002000", "0x82001000"]])).toThrow(/Invalid hotVectorKernels/);
  });
});
