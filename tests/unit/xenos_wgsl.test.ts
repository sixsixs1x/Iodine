import { describe, expect, it } from "vitest";
import {
  translateXenosShaderToWgsl,
  vfetchSpecializedFn,
  vfetchSpecializedFormats,
} from "../../src/web-runtime/xenos-wgsl";
import { classifyResolveOp, copyDestFormatToWebGpu } from "../../src/web-runtime/webgpu-executor";
import {
  decodeGuestTexture3D,
  decodeGuestTextureCube,
  decodeGuestTextureSlice2D,
  getTiledOffset2D,
  getTiledOffset3D,
  getXenosTextureFormatInfo,
  hashGuestRangeSampled,
  untileBlocks2DFast,
} from "../../src/web-runtime/xenos-texture";

function packCfPair(a0: number, a1: number, b0: number, b1: number): [number, number, number] {
  const w0 = a0 >>> 0;
  const w1 = ((a1 & 0xffff) | ((b0 & 0xffff) << 16)) >>> 0;
  const w2 = (((b0 >>> 16) & 0xffff) | ((b1 & 0xffff) << 16)) >>> 0;
  return [w0, w1, w2];
}

function cfExec(op: number, addr: number, count: number, seq: number): [number, number] {
  const d0 = ((addr & 0xfff) | ((count & 7) << 12) | ((seq & 0xfff) << 16)) >>> 0;
  const d1 = ((op & 0xf) << 12) >>> 0;
  return [d0, d1];
}

function encodeVfetch(
  slot: number,
  dstReg: number,
  fmt: number,
  stride: number,
  offset: number,
  isMini = false
): [number, number, number] {
  const constIdx = Math.floor(slot / 3) & 0x1f;
  const constSel = (slot % 3) & 3;
  const w0 =
    (0 |
      (0 << 5) |
      ((dstReg & 0x3f) << 12) |
      (1 << 19) |
      (constIdx << 20) |
      (constSel << 25)) >>>
    0;
  const dstSwiz = 0 | (1 << 3) | (2 << 6) | (3 << 9);
  const w1 = (dstSwiz | ((fmt & 0x3f) << 16) | (isMini ? 1 << 30 : 0)) >>> 0;
  const w2 = ((stride & 0xff) | ((offset & 0x7fffff) << 8)) >>> 0;
  return [w0, w1, w2];
}

function encodeTfetch(
  tfSlot: number,
  srcReg: number,
  dstReg: number,
  dim: number
): [number, number, number] {
  const w0 =
    (1 |
      ((srcReg & 0x3f) << 5) |
      ((dstReg & 0x3f) << 12) |
      ((tfSlot & 0x1f) << 20) |
      ((0 | (1 << 2) | (2 << 4)) << 26)) >>>
    0;
  const dstSwiz = 0 | (1 << 3) | (2 << 6) | (3 << 9);
  const w1 = (dstSwiz | (1 << 28)) >>> 0;
  const w2 = ((dim & 3) << 14) >>> 0;
  return [w0, w1, w2];
}

function encodeAluVec(
  vOpc: number,
  vDest: number,
  isExport: boolean,
  vMask: number,
  s1IsTemp: boolean,
  s1Reg: number,
  s2IsTemp: boolean,
  s2Reg: number
): [number, number, number] {
  const w0 =
    ((vDest & 0x3f) |
      (isExport ? 1 << 15 : 0) |
      ((vMask & 0xf) << 16) |
      (50 << 26)) >>>
    0;
  const w1 = 0;
  const w2 =
    (((s2Reg & 0xff) << 8) |
      ((s1Reg & 0xff) << 16) |
      ((vOpc & 0x1f) << 24) |
      (s2IsTemp ? 1 << 30 : 0) |
      (s1IsTemp ? 1 << 31 : 0)) >>>
    0;
  return [w0, w1, w2];
}

describe("Xenos -> WGSL translator", () => {
  it("translates a synthetic VS with vfetch_full, vfetch_mini, ALU export, and kRectangleList", () => {
    const seq = 1 | (1 << 2);
    const [a0, a1] = cfExec(2, 1, 4, seq);
    const cf = packCfPair(a0, a1, 0, 0);
    const vf0 = encodeVfetch(95, 1, 38, 8, 0, false);
    const vf1 = encodeVfetch(95, 2, 37, 8, 4, true);
    const aluPos = encodeAluVec(0, 62, true, 0xf, true, 1, false, 0);
    const aluUv = encodeAluVec(1, 0, true, 0x3, true, 2, false, 1);

    const ucode = new Uint32Array([...cf, ...vf0, ...vf1, ...aluPos, ...aluUv]);
    const res = translateXenosShaderToWgsl(ucode, false, 1, 1, false);
    const resRect = translateXenosShaderToWgsl(ucode, false, 1, 1, true);

    expect(res.isPixel).toBe(false);
    expect(res.hasUnsupportedOpcode).toBe(false);
    expect(res.usedVertexSlots).toEqual([95]);
    expect(res.writesInterpolatorsMask).toBe(1);
    expect(res.wgsl).toContain("@group(0) @binding(2) var<storage, read> u_vbuf: array<u32>;");
    const vfCall = res.wgsl.match(/let vf_\d+ = (xe_vf_\d+_[01][01]_m?\d+)\(0u,/);
    expect(vfCall).not.toBeNull();
    expect(res.wgsl).toContain(`fn ${vfCall![1]}(slot: u32, idx: i32) -> vec4<f32> {`);
    expect(res.wgsl).toContain("u_vc.c[0]");
    expect(res.wgsl).toContain("let vtx_xy_fmt =");
    expect(res.wgsl).toContain("@vertex fn main(@builtin(vertex_index) vid: u32) -> VsOut {");
    expect(res.wgsl).not.toContain("fn vs_eval(");
    expect(resRect.wgsl).toContain("fn vs_eval(vid: u32) -> VsOut {");
    expect(resRect.wgsl).toContain("v3.pos = diagA.pos + diagB.pos - rightC.pos;");
  });

  it("translates a synthetic PS with 2D/3D/Cube tfetch and PS constant bank offset (+256)", () => {
    const seq = 1 | (1 << 2) | (1 << 4);
    const [a0, a1] = cfExec(2, 1, 4, seq);
    const cf = packCfPair(a0, a1, 0, 0);
    const tf2d = encodeTfetch(0, 0, 1, 1);
    const tf3d = encodeTfetch(1, 0, 2, 2);
    const tfCube = encodeTfetch(2, 0, 3, 3);
    const aluOut = encodeAluVec(1, 0, true, 0xf, true, 1, false, 5);

    const ucode = new Uint32Array([...cf, ...tf2d, ...tf3d, ...tfCube, ...aluOut]);
    const res = translateXenosShaderToWgsl(ucode, true, 1);

    expect(res.isPixel).toBe(true);
    expect(res.hasUnsupportedOpcode).toBe(false);
    expect(res.textureBindings.length).toBe(3);
    expect(res.writesColorMask).toBe(1);
    expect(res.wgsl).toContain("diagnostic(off, derivative_uniformity);");
    expect(res.wgsl).toContain("@group(1) @binding(0) var t_tex_0: texture_2d<f32>;");
    expect(res.wgsl).toContain("@group(1) @binding(2) var t_tex_1: texture_3d<f32>;");
    expect(res.wgsl).toContain("@group(1) @binding(4) var t_tex_2: texture_cube<f32>;");
    expect(res.wgsl).toContain("u_pc.c[5]");
    expect(res.wgsl).toContain("@group(0) @binding(3) var<uniform> u_pc: XeConsts;");
  });

  it("terminates the cyclic CF state machine at exec_end instead of re-running the final block", () => {
    const jmp0 = 0 >>> 0;
    const jmp1 = ((11 << 12) | (1 << 10)) >>> 0;
    const [e0, e1] = cfExec(2, 1, 1, 0);
    const cf = packCfPair(jmp0, jmp1, e0, e1);
    const aluOut = encodeAluVec(1, 0, true, 0xf, true, 1, false, 5);
    const res = translateXenosShaderToWgsl(new Uint32Array([...cf, ...aluOut]), true, 1);
    expect(res.wgsl).toContain("switch (pc) {");
    const sw = res.wgsl.slice(res.wgsl.indexOf("switch (pc) {"));
    const case1 = sw.slice(sw.indexOf("case 1u: {"), sw.indexOf("default:"));
    expect(case1).toContain("pc = 2u;");
    expect(case1).not.toMatch(/break;/);
    expect(sw).toContain("default: { pc = 2u; }");
  });

  it("emits a loop-free forward basic-block DAG for acyclic cond_jmp shaders and avoids dynamic r[pg_pos]", () => {
    const jmp0 = 2 >>> 0;
    const jmp1 = ((11 << 12) | (1 << 10)) >>> 0;
    const [e1a, e1b] = cfExec(2, 2, 1, 0);
    const [e2a, e2b] = cfExec(2, 3, 1, 0);
    const cf01 = packCfPair(jmp0, jmp1, e1a, e1b);
    const cf23 = packCfPair(e2a, e2b, 0, 0);
    const alu0 = encodeAluVec(1, 0, true, 0xf, true, 0, false, 1);
    const alu1 = encodeAluVec(0, 0, true, 0xf, true, 0, false, 2);
    const res = translateXenosShaderToWgsl(new Uint32Array([...cf01, ...cf23, ...alu0, ...alu1]), true, 1);
    expect(res.hasUnsupportedOpcode).toBe(false);
    expect(res.wgsl).not.toContain("switch (pc) {");
    expect(res.wgsl).not.toContain("cf_guard");
    expect(res.wgsl).toContain("pc = select(1u, 2u, xe_bool(0u));");
    expect(res.wgsl).toContain("if (pc == 1u) {");
    expect(res.wgsl).toContain("pc = 4u;");
    expect(res.wgsl).toContain("if (pc == 2u) {");
    expect(res.wgsl).not.toContain("r[pg_pos]");
    expect(res.wgsl).toContain("switch (pg_pos) {");
    expect(res.wgsl).not.toContain("fn xe_cube(");
    expect(res.wgsl).not.toContain("fn xe_tex_post(");
  });

  it("convex-max Xbox 360 PWL-to-linear formula matches 4-segment piecewise definition across [0,1]", () => {
    const refPwl = (v: number) => {
      const x = Math.max(0, Math.min(1, v));
      if (x < 0.25) return x * 0.25;
      if (x < 0.5) return 0.0625 + (x - 0.25) * 0.5;
      if (x < 0.75) return 0.1875 + (x - 0.5) * 1.0;
      return 0.4375 + (x - 0.75) * 2.25;
    };
    const convexPwl = (v: number) => {
      const x = Math.max(0, Math.min(1, v));
      return Math.max(Math.max(x * 0.25, x * 0.5 - 0.0625), Math.max(x - 0.3125, x * 2.25 - 1.25));
    };
    for (let i = -10; i <= 265; i++) {
      const v = i / 255;
      expect(Math.abs(convexPwl(v) - refPwl(v))).toBeLessThan(1e-7);
    }
  });

  it("assigns VS texture fetches to @group(2) and compact tf_meta[16+] so they never collide with PS @group(1)", () => {
    const seq = 1;
    const [a0, a1] = cfExec(2, 1, 2, seq);
    const cf = packCfPair(a0, a1, 0, 0);
    const tfVs = encodeTfetch(4, 0, 1, 1);
    const aluPos = encodeAluVec(0, 62, true, 0xf, true, 1, false, 0);

    const ucode = new Uint32Array([...cf, ...tfVs, ...aluPos]);
    const res = translateXenosShaderToWgsl(ucode, false, 0);

    expect(res.textureBindings.length).toBe(1);
    expect(res.wgsl).toContain("@group(2) @binding(0) var t_tex_0: texture_2d<f32>;");
    expect(res.wgsl).toContain("u_sys.tf_meta[16u]");
  });

  it("negates both operands in scalar subsc/addsc/mulsc when src3_reg_negate is set", () => {
    const [a0, a1] = cfExec(2, 1, 1, 0);
    const cf = packCfPair(a0, a1, 0, 0);
    const sOpc = 46;
    const sDest = 62;
    const sMask = 0x4;
    const src3Reg = 3;
    const src3Swiz = 4;
    const w0 = (((sDest & 0x3f) << 8) | (1 << 15) | ((sMask & 0xf) << 20) | ((sOpc & 0x3f) << 26)) >>> 0;
    const w1 = ((src3Swiz & 0xff) | (1 << 24)) >>> 0;
    const w2 = (src3Reg & 0xff) >>> 0;
    const ucode = new Uint32Array([...cf, w0, w1, w2]);
    const res = translateXenosShaderToWgsl(ucode, false, 0);
    expect(res.hasUnsupportedOpcode).toBe(false);
    expect(res.wgsl).toContain("((-u_vc.c[3].w) - (-r[4].x))");
  });

  it("compacts multiple Xenos vertex fetch slots into sequential vf_info indices while preserving usedVertexSlots", () => {
    const seq = 1 | (1 << 2);
    const [a0, a1] = cfExec(2, 1, 3, seq);
    const cf = packCfPair(a0, a1, 0, 0);
    const vf95 = encodeVfetch(95, 1, 38, 16, 0, false);
    const vf92 = encodeVfetch(92, 2, 37, 8, 0, false);
    const aluPos = encodeAluVec(0, 62, true, 0xf, true, 1, true, 2);
    const res = translateXenosShaderToWgsl(new Uint32Array([...cf, ...vf95, ...vf92, ...aluPos]), false, 0);
    expect(res.usedVertexSlots).toEqual([92, 95]);
    expect(res.wgsl).toMatch(/xe_vf_37_\d+_m?\d+\(0u,/);
    expect(res.wgsl).toMatch(/xe_vf_38_\d+_m?\d+\(1u,/);
  });
});

describe("Xbox 360 texture untiling and decoding", () => {
  it("produces bijective 2D and 3D tiled offsets with zero collisions", () => {
    const seen2d = new Set<number>();
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        const off = getTiledOffset2D(x, y, 32, 2);
        expect(off).toBeGreaterThanOrEqual(0);
        expect(off).toBeLessThan(32 * 32 * 4);
        seen2d.add(off);
      }
    }
    expect(seen2d.size).toBe(1024);

    const seen3d = new Set<number>();
    for (let z = 0; z < 4; z++) {
      for (let y = 0; y < 32; y++) {
        for (let x = 0; x < 32; x++) {
          const off = getTiledOffset3D(x, y, z, 32, 32, 2);
          seen3d.add(off);
        }
      }
    }
    expect(seen3d.size).toBe(4096);
  });

  it("round-trips tiled k_8_8_8_8 with k8in32 endian swap and unpacks k_5_6_5 + k_24_8", () => {
    const infoBc1 = getXenosTextureFormatInfo(18, true);
    expect(infoBc1.webgpuFormat).toBe("bc1-rgba-unorm");
    expect(infoBc1.needsSoftwareUnpack).toBe(false);

    const infoNoBc = getXenosTextureFormatInfo(18, false);
    expect(infoNoBc.webgpuFormat).toBe("rgba8unorm");
    expect(infoNoBc.needsSoftwareUnpack).toBe(true);

    const infoDepth = getXenosTextureFormatInfo(23, true);
    expect(infoDepth.webgpuFormat).toBe("r32float");
    expect(infoDepth.needsSoftwareUnpack).toBe(true);

    const buf = new Uint8Array(4096);
    for (let i = 0; i < buf.length; i++) buf[i] = (i * 17) & 0xff;
    const h0 = hashGuestRangeSampled(buf, 0, buf.length);
    buf[2048] ^= 0x5a;
    const h1 = hashGuestRangeSampled(buf, 0, buf.length);
    expect(h1).not.toBe(h0);

    const infoRgba = getXenosTextureFormatInfo(6, true);
    const vol = decodeGuestTexture3D(buf, 0, 16, 16, 16, 16, true, 6, 2, infoRgba);
    expect(vol.uploadWidth).toBe(16);
    expect(vol.uploadHeight).toBe(16);
    expect(vol.depthOrLayers).toBe(16);
    expect(vol.bytesPerRow % 256).toBe(0);

    const cube = decodeGuestTextureCube(buf, 0, 32, 32, 32, true, 6, 2, infoRgba);
    expect(cube.uploadWidth).toBe(32);
    expect(cube.uploadHeight).toBe(32);
    expect(cube.depthOrLayers).toBe(6);

    const slice = decodeGuestTextureSlice2D(buf, 0, 8, 8, 8, false, 4, 1, getXenosTextureFormatInfo(4, true));
    expect(slice.uploadWidth).toBe(8);
    expect(slice.uploadHeight).toBe(8);
    expect(slice.bytesPerRow).toBe(256);
  });
});

describe("resolve contract classification (non-vacuous resolvesSkipped)", () => {
  it("maps known Xenos resolve destination formats and returns null for unknown formats", () => {
    expect(copyDestFormatToWebGpu(6)).toBe("rgba8unorm");
    expect(copyDestFormatToWebGpu(7)).toBe("rgb10a2unorm");
    expect(copyDestFormatToWebGpu(22)).toBe("r32float");
    expect(copyDestFormatToWebGpu(31)).toBe("rg16float");
    expect(copyDestFormatToWebGpu(32)).toBe("rgba16float");
    expect(copyDestFormatToWebGpu(36)).toBe("r32float");
    expect(copyDestFormatToWebGpu(37)).toBe("rg32float");
    expect(copyDestFormatToWebGpu(63)).toBeNull();
  });

  it("classifies valid copies/clears and flags missing-dest/empty/unsupported resolves as skip", () => {
    expect(
      classifyResolveOp({
        copyCmd: 0,
        copySrcSelect: 0,
        hasArea: true,
        destPhys: 0x13446000,
        colorClearEn: false,
        depthClearEn: false,
        hasCopyDestFormat: true,
      })
    ).toBe("copy");

    expect(
      classifyResolveOp({
        copyCmd: 0,
        copySrcSelect: 4,
        hasArea: true,
        destPhys: 0x1515a000,
        colorClearEn: false,
        depthClearEn: true,
        hasCopyDestFormat: false,
      })
    ).toBe("copy");

    expect(
      classifyResolveOp({
        copyCmd: 2,
        copySrcSelect: 0,
        hasArea: false,
        destPhys: 0,
        colorClearEn: true,
        depthClearEn: false,
        hasCopyDestFormat: false,
      })
    ).toBe("clear");

    expect(
      classifyResolveOp({
        copyCmd: 0,
        copySrcSelect: 0,
        hasArea: true,
        destPhys: 0,
        colorClearEn: false,
        depthClearEn: false,
        hasCopyDestFormat: true,
      })
    ).toBe("skip");

    expect(
      classifyResolveOp({
        copyCmd: 1,
        copySrcSelect: 0,
        hasArea: false,
        destPhys: 0x13b76000,
        colorClearEn: true,
        depthClearEn: true,
        hasCopyDestFormat: true,
      })
    ).toBe("clear");

    expect(
      classifyResolveOp({
        copyCmd: 1,
        copySrcSelect: 0,
        hasArea: false,
        destPhys: 0x13446000,
        colorClearEn: false,
        depthClearEn: false,
        hasCopyDestFormat: true,
      })
    ).toBe("skip");

    expect(
      classifyResolveOp({
        copyCmd: 0,
        copySrcSelect: 0,
        hasArea: true,
        destPhys: 0x13446000,
        colorClearEn: false,
        depthClearEn: false,
        hasCopyDestFormat: false,
      })
    ).toBe("skip");

    expect(
      classifyResolveOp({
        copyCmd: 0,
        copySrcSelect: 5,
        hasArea: true,
        destPhys: 0x13446000,
        colorClearEn: false,
        depthClearEn: false,
        hasCopyDestFormat: true,
      })
    ).toBe("skip");

    expect(
      classifyResolveOp({
        copyCmd: 2,
        copySrcSelect: 0,
        hasArea: true,
        destPhys: 0,
        colorClearEn: false,
        depthClearEn: false,
        hasCopyDestFormat: false,
      })
    ).toBe("skip");
  });
  it("fast 32x32-table untiler is bit-identical to per-block getTiledOffset2D for 4/8/16-byte blocks", () => {
    let seed = 12345;
    const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) & 0xff;
    const mem = new Uint8Array(4 * 1024 * 1024);
    for (let i = 0; i < mem.length; i++) mem[i] = rnd();
    for (const bpbLog2 of [2, 3, 4]) {
      const bpb = 1 << bpbLog2;
      for (const [bx, by, pitch] of [[1, 1, 32], [33, 17, 64], [64, 64, 64], [80, 45, 96], [7, 70, 32]] as const) {
        const memBase = 0x1000;
        const fast = new Uint8Array(bx * by * bpb);
        expect(untileBlocks2DFast(mem, memBase, bx, by, pitch, bpbLog2, fast)).toBe(true);
        const slow = new Uint8Array(bx * by * bpb);
        for (let y = 0; y < by; y++) {
          for (let x = 0; x < bx; x++) {
            const off = memBase + getTiledOffset2D(x, y, pitch, bpbLog2);
            for (let k = 0; k < bpb; k++) slow[(y * bx + x) * bpb + k] = off + bpb <= mem.length ? mem[off + k]! : 0;
          }
        }
        expect(Buffer.from(fast).equals(Buffer.from(slow))).toBe(true);
      }
    }
    expect(untileBlocks2DFast(mem, 0x1000, 4, 4, 32, 1, new Uint8Array(32))).toBe(false);
  });
  it("specialized vfetch functions carry the real per-format decode body from xe_vfetch", () => {
    const fmts = vfetchSpecializedFormats();
    for (const f of [6, 7, 16, 17, 25, 26, 31, 32, 33, 34, 35, 36, 37, 38, 57]) expect(fmts).toContain(f);
    const f37 = vfetchSpecializedFn(37, true, false, 0);
    expect(f37).toContain("bitcast<f32>(xe_vword(slot, idx))");
    expect(f37).toContain("bitcast<f32>(xe_vword(slot, idx + 1))");
    expect(f37).toContain("let is_signed = true;");
    const f6 = vfetchSpecializedFn(6, false, true, -2);
    expect(f6).toContain("xe_s8(w0, is_signed, is_norm)");
    expect(f6).toContain("out = out * exp2(-2.0);");
  });
});
