export interface XenosVertexBinding {
  fetchSlot: number;
}

export interface XenosTextureBinding {
  fetchSlot: number;
  dimension: number;
  bindIndex: number;
}

export interface XenosWgslOptions {
  replayInterpreter?: ReplayInterpreter;
  inspectProgram?: (input: Parameters<ReplayInterpreter["prepare"]>[0]) => void;
  replayBindings?: XenosTextureBinding[];
  enableAlphaTest?: boolean;
  paramGenPos?: number;
  vteMode?: "auto" | "clip" | "screen";
}

export interface TranslatedXenosShader {
  programOffset?: number;
  isPixel: boolean;
  wgsl: string;
  maxTempReg: number;
  constBytesNeeded: number;
  compactConstDwOffs: Uint16Array | null;
  usedVertexSlots: number[];
  textureBindings: XenosTextureBinding[];
  writesInterpolatorsMask: number;
  readsInterpolatorsCount: number;
  writesDepth: boolean;
  writesColorMask: number;
  usesKill: boolean;
  usesMemexport: boolean;
  hasUnsupportedOpcode: boolean;
  unsupportedOpcodes: string[];
}

const COMP_CHARS = ["x", "y", "z", "w"] as const;

export interface ReplayInterpreter {
  buffer: GPUBuffer;
  prepare(input: {
    ucode: Uint32Array; cfs: CfInstr[]; isPixel: boolean; interpCount: number;
    writesDepth: boolean; usedVertexSlots: number[]; textureBindings: XenosTextureBinding[];
  }): { body: string; offset: number; bindings: XenosTextureBinding[]; lanes: number; extended?: boolean };
}

export interface CfInstr {
  opcode: number;
  d0: number;
  d1: number;
}

function unpackCfPair(ucode: Uint32Array, pairIndex: number): [CfInstr, CfInstr] {
  const base = pairIndex * 3;
  const w0 = ucode[base] >>> 0;
  const w1 = ucode[base + 1] >>> 0;
  const w2 = ucode[base + 2] >>> 0;
  const a_d0 = w0;
  const a_d1 = w1 & 0xffff;
  const b_d0 = ((w1 >>> 16) | (w2 << 16)) >>> 0;
  const b_d1 = w2 >>> 16;
  return [
    { opcode: (a_d1 >>> 12) & 0xf, d0: a_d0, d1: a_d1 },
    { opcode: (b_d1 >>> 12) & 0xf, d0: b_d0, d1: b_d1 },
  ];
}

function isCfExec(op: number): boolean {
  return (op >= 1 && op <= 6) || op === 13 || op === 14;
}

function isCfEnd(op: number): boolean {
  return op === 2 || op === 4 || op === 6 || op === 14;
}

function structuredBranches(cfs: CfInstr[], blocks: { start: number; end: number }[]) {
  const byStart = new Map(blocks.map((b, i) => [b.start, i]));
  const before = blocks.map(() => [] as string[]);
  const after = blocks.map(() => "");
  const visit = (begin: number, limit: number, exit: number, depth: number): boolean => {
    if (depth > 32) return false;
    for (let i = begin; i < limit; i++) {
      const cf = cfs[blocks[i]!.end]!;
      const next = i + 1 === limit ? exit : i + 1;
      if (isCfEnd(cf.opcode)) return i === blocks.length - 1;
      if (cf.opcode !== 11) {
        if (next !== i + 1) return false;
        continue;
      }
      const target = byStart.get(cf.d0 & 0x1fff);
      if (target === undefined || target <= i) return false;
      if ((cf.d0 & 0x2000) || target === i + 1) {
        if (target !== next) return false;
        continue;
      }
      if (target >= limit) return false;
      const tail = cfs[blocks[target - 1]!.end]!;
      const join = tail.opcode === 11 && (tail.d0 & 0x2000) ? byStart.get(tail.d0 & 0x1fff) : target;
      if (join === undefined || join < target || join >= limit) return false;
      const test = cf.d0 & 0x4000 ? "p0" : `xe_bool(${(cf.d1 >>> 2) & 255}u)`;
      after[i] = `if (${cf.d1 & 0x400 ? "!" : ""}${test}) {`;
      if (!visit(i + 1, target, join, depth + 1)) return false;
      if (join !== target) {
        before[target]!.push("} else {");
        if (!visit(target, join, join, depth + 1)) return false;
      }
      before[join]!.push("}");
      i = join - 1;
    }
    return true;
  };
  return visit(0, blocks.length, blocks.length, 0) ? { before, after } : null;
}

function signExtend(val: number, bits: number): number {
  const shift = 32 - bits;
  return (val << shift) >> shift;
}

function aluSwizComp(swiz: number, comp: number): number {
  return (((swiz >>> (comp * 2)) & 3) + comp) & 3;
}

function aluSwizStr(swiz: number): string {
  return (
    COMP_CHARS[aluSwizComp(swiz, 0)] +
    COMP_CHARS[aluSwizComp(swiz, 1)] +
    COMP_CHARS[aluSwizComp(swiz, 2)] +
    COMP_CHARS[aluSwizComp(swiz, 3)]
  );
}

function maskToSwiz(mask: number): string {
  let s = "";
  if (mask & 1) s += "x";
  if (mask & 2) s += "y";
  if (mask & 4) s += "z";
  if (mask & 8) s += "w";
  return s;
}

interface WgslHelperDef {
  name: string;
  deps: readonly string[];
  code: string;
}

const WGSL_COMMON_HELPER_DEFS: readonly WgslHelperDef[] = [
  {
    name: "xe_bool",
    deps: [],
    code:  `fn xe_bool(idx: u32) -> bool {
  let w = u_sys.bools[idx >> 7u][(idx >> 5u) & 3u];
  return ((w >> (idx & 31u)) & 1u) != 0u;
}`,
  },
  {
    name: "xe_loop_word",
    deps: [],
    code:  `fn xe_loop_word(id: u32) -> u32 {
  return u_sys.loops[id >> 2u][id & 3u];
}`,
  },
  {
    name: "xe_mul",
    deps: [],
    code:  `fn xe_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  let p = a * b;
  return select(p, vec4<f32>(0.0), (a == vec4<f32>(0.0)) | (b == vec4<f32>(0.0)));
}`,
  },
  {
    name: "xe_muls",
    deps: [],
    code:  `fn xe_muls(a: f32, b: f32) -> f32 {
  return select(a * b, 0.0, a == 0.0 || b == 0.0);
}`,
  },
  {
    name: "xe_mad",
    deps: ["xe_mul"],
    code:  `fn xe_mad(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>) -> vec4<f32> {
  return xe_mul(a, b) + c;
}`,
  },
  {
    name: "xe_rcp",
    deps: [],
    code:  `fn xe_rcp(a: f32) -> f32 {
  return select(select(clamp(1.0 / a, -1e15, 1e15), 1e15, a == 0.0), 1.0, a == 1.0);
}`,
  },
  {
    name: "xe_rcpc",
    deps: ["xe_rcp"],
    code:  `fn xe_rcpc(a: f32) -> f32 {
  return select(clamp(xe_rcp(a), -3.402823466e+38, 3.402823466e+38), 3.402823466e+38, a == 0.0);
}`,
  },
  {
    name: "xe_rcpf",
    deps: ["xe_rcp"],
    code:  `fn xe_rcpf(a: f32) -> f32 {
  return select(xe_rcp(a), 0.0, a == 0.0);
}`,
  },
  {
    name: "xe_rsq",
    deps: [],
    code:  `fn xe_rsq(a: f32) -> f32 {
  return select(inverseSqrt(max(a, 1e-30)), 1.0, a == 1.0);
}`,
  },
  {
    name: "xe_rsqc",
    deps: [],
    code:  `fn xe_rsqc(a: f32) -> f32 {
  return select(min(inverseSqrt(max(a, 1e-30)), 3.402823466e+38), 3.402823466e+38, a <= 0.0);
}`,
  },
  {
    name: "xe_rsqf",
    deps: [],
    code:  `fn xe_rsqf(a: f32) -> f32 {
  return select(inverseSqrt(max(a, 1e-30)), 0.0, a <= 0.0);
}`,
  },
  {
    name: "xe_log2c",
    deps: [],
    code:  `fn xe_log2c(a: f32) -> f32 {
  return select(select(log2(max(a, 1e-30)), 0.0, a == 1.0), -3.402823466e+38, a <= 0.0);
}`,
  },
  {
    name: "xe_cube",
    deps: [],
    code:  `fn xe_cube(s0: vec4<f32>, s1: vec4<f32>) -> vec4<f32> {
  let x = s0.z;
  let y = s0.w;
  let z = s0.x;
  let ax = abs(x);
  let ay = abs(y);
  let az = abs(z);
  if (az >= ax && az >= ay) {
    return vec4<f32>(-y, select(x, -x, z < 0.0), 2.0 * z, select(4.0, 5.0, z < 0.0));
  } else if (ay >= ax) {
    return vec4<f32>(select(z, -z, y < 0.0), x, 2.0 * y, select(2.0, 3.0, y < 0.0));
  } else {
    return vec4<f32>(-y, select(-z, z, x < 0.0), 2.0 * x, select(0.0, 1.0, x < 0.0));
  }
}`,
  },
  {
    name: "xe_cube_dir",
    deps: [],
    code:  `fn xe_cube_dir(sc_tc_face: vec3<f32>) -> vec3<f32> {
  let s = (sc_tc_face.x - 1.5) * 2.0;
  let t = (sc_tc_face.y - 1.5) * 2.0;
  let face = i32(round(sc_tc_face.z));
  switch (face) {
    case 0: { return vec3<f32>( 1.0, -t, -s); }
    case 1: { return vec3<f32>(-1.0, -t,  s); }
    case 2: { return vec3<f32>( s,  1.0,  t); }
    case 3: { return vec3<f32>( s, -1.0, -t); }
    case 4: { return vec3<f32>( s, -t,  1.0); }
    default: { return vec3<f32>(-s, -t, -1.0); }
  }
}`,
  },
  {
    name: "xe_swiz_c",
    deps: [],
    code:  `fn xe_swiz_c(v: vec4<f32>, sel: u32) -> f32 {
  let lo = select(select(v.x, v.y, (sel & 1u) != 0u), select(v.z, v.w, (sel & 1u) != 0u), (sel & 2u) != 0u);
  return select(lo, select(0.0, 1.0, (sel & 1u) != 0u), (sel & 4u) != 0u);
}`,
  },
  {
    name: "xe_tex_post",
    deps: ["xe_swiz_c"],
    code:  `fn xe_tex_post(raw: vec4<f32>, meta0: u32, meta1: u32) -> vec4<f32> {
  let sg = vec4<u32>(meta0 & 3u, (meta0 >> 2u) & 3u, (meta0 >> 4u) & 3u, (meta0 >> 6u) & 3u);
  let s1 = max(fma(raw, vec4<f32>(255.0 / 127.0), select(vec4<f32>(0.0), vec4<f32>(-256.0 / 127.0), raw >= vec4<f32>(128.0 / 255.0))), vec4<f32>(-1.0));
  let s2 = fma(raw, vec4<f32>(2.0), vec4<f32>(-1.0));
  let x = clamp(raw, vec4<f32>(0.0), vec4<f32>(1.0));
  let s3 = max(max(x * 0.25, fma(x, vec4<f32>(0.5), vec4<f32>(-0.0625))), max(x - 0.3125, fma(x, vec4<f32>(2.25), vec4<f32>(-1.25))));
  let exp_scale = select(bitcast<f32>(meta1), 1.0, meta1 == 0u);
  let v = select(select(s2, s3, sg == vec4<u32>(3u)), select(raw, s1, sg == vec4<u32>(1u)), sg < vec4<u32>(2u)) * exp_scale;
  let swiz = (meta0 >> 8u) & 0xFFFu;
  return vec4<f32>(
    xe_swiz_c(v, swiz & 7u),
    xe_swiz_c(v, (swiz >> 3u) & 7u),
    xe_swiz_c(v, (swiz >> 6u) & 7u),
    xe_swiz_c(v, (swiz >> 9u) & 7u)
  );
}`,
  },
  {
    name: "xe_uv_scale",
    deps: [],
    code:  `fn xe_uv_scale(uv: vec2<f32>, tm: vec4<u32>, dims: vec2<f32>) -> vec2<f32> {
  let sc = vec2<f32>(bitcast<f32>(tm.z), bitcast<f32>(tm.w));
  let o = uv * sc;
  let half_px = vec2<f32>(0.5) / max(dims, vec2<f32>(1.0));
  let cl = clamp(o, half_px, max(sc - half_px, vec2<f32>(0.0)));
  return select(o, cl, (sc > vec2<f32>(0.0)) & (sc < vec2<f32>(1.0)));
}`,
  },
  {
    name: "xe_uv_scale_ex",
    deps: [],
    code:  `fn xe_uv_scale_ex(uv: vec2<f32>, off: vec2<f32>, tm: vec4<u32>, dims: vec2<f32>, unnorm: bool) -> vec2<f32> {
  let d = max(dims, vec2<f32>(1.0));
  let sc = vec2<f32>(bitcast<f32>(tm.z), bitcast<f32>(tm.w));
  let o = select(uv * sc, uv / d, unnorm) + off / d;
  let half_px = vec2<f32>(0.5) / d;
  let cl = clamp(o, half_px, max(sc - half_px, vec2<f32>(0.0)));
  return select(o, cl, (sc > vec2<f32>(0.0)) & (sc < vec2<f32>(1.0)));
}`,
  },
];

const WGSL_VFETCH_HELPERS =  `
fn xe_swap32(v: u32, endian: u32) -> u32 {
  let mode = endian & 3u;
  let pairs = ((v & 0x00FF00FFu) << 8u) | ((v >> 8u) & 0x00FF00FFu);
  let w = select(v, pairs, mode == 1u || mode == 2u);
  return select(w, (w >> 16u) | (w << 16u), mode >= 2u);
}
fn xe_vword(slot: u32, dword_idx: i32) -> u32 {
  let info = u_sys.vf_info[slot];
  let valid = u32(dword_idx) < info.y;
  let addr = select(0u, info.x + u32(dword_idx), valid);
  return xe_swap32(select(0u, u_vbuf[addr], valid), info.z);
}
fn xe_s8(u: u32, is_signed: bool, is_norm: bool) -> f32 {
  if (is_signed) {
    let s = f32(bitcast<i32>((u & 0xFFu) << 24u) >> 24);
    return select(s, max(s / 127.0, -1.0), is_norm);
  }
  let f = f32(u & 0xFFu);
  return select(f, f / 255.0, is_norm);
}
fn xe_s16(u: u32, is_signed: bool, is_norm: bool) -> f32 {
  if (is_signed) {
    let s = f32(bitcast<i32>((u & 0xFFFFu) << 16u) >> 16);
    return select(s, max(s / 32767.0, -1.0), is_norm);
  }
  let f = f32(u & 0xFFFFu);
  return select(f, f / 65535.0, is_norm);
}
fn xe_s10(u: u32, is_signed: bool, is_norm: bool) -> f32 {
  if (is_signed) {
    let s = f32(bitcast<i32>((u & 0x3FFu) << 22u) >> 22);
    return select(s, max(s / 511.0, -1.0), is_norm);
  }
  let f = f32(u & 0x3FFu);
  return select(f, f / 1023.0, is_norm);
}
fn xe_s11(u: u32, is_signed: bool, is_norm: bool) -> f32 {
  if (is_signed) {
    let s = f32(bitcast<i32>((u & 0x7FFu) << 21u) >> 21);
    return select(s, max(s / 1023.0, -1.0), is_norm);
  }
  let f = f32(u & 0x7FFu);
  return select(f, f / 2047.0, is_norm);
}
fn xe_s2(u: u32, is_signed: bool, is_norm: bool) -> f32 {
  if (is_signed) {
    let s = f32(bitcast<i32>((u & 0x3u) << 30u) >> 30);
    return select(s, max(s, -1.0), is_norm);
  }
  let f = f32(u & 0x3u);
  return select(f, f / 3.0, is_norm);
}
fn xe_vfetch(slot: u32, idx: i32, fmt: u32, is_signed: bool, is_norm: bool, exp_adj: i32) -> vec4<f32> {
  var out = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  switch (fmt) {
    case 6u: {
      let w0 = xe_vword(slot, idx);
      out = vec4<f32>(xe_s8(w0, is_signed, is_norm), xe_s8(w0 >> 8u, is_signed, is_norm),
                      xe_s8(w0 >> 16u, is_signed, is_norm), xe_s8(w0 >> 24u, is_signed, is_norm));
    }
    case 7u: {
      let w0 = xe_vword(slot, idx);
      out = vec4<f32>(xe_s10(w0, is_signed, is_norm), xe_s10(w0 >> 10u, is_signed, is_norm),
                      xe_s10(w0 >> 20u, is_signed, is_norm), xe_s2(w0 >> 30u, is_signed, is_norm));
    }
    case 16u: {
      let w0 = xe_vword(slot, idx);
      out = vec4<f32>(xe_s11(w0, is_signed, is_norm), xe_s11(w0 >> 11u, is_signed, is_norm),
                      xe_s10(w0 >> 22u, is_signed, is_norm), 1.0);
    }
    case 17u: {
      let w0 = xe_vword(slot, idx);
      out = vec4<f32>(xe_s10(w0, is_signed, is_norm), xe_s11(w0 >> 10u, is_signed, is_norm),
                      xe_s11(w0 >> 21u, is_signed, is_norm), 1.0);
    }
    case 25u: {
      let w0 = xe_vword(slot, idx);
      out = vec4<f32>(xe_s16(w0, is_signed, is_norm), xe_s16(w0 >> 16u, is_signed, is_norm), 0.0, 1.0);
    }
    case 26u: {
      let w0 = xe_vword(slot, idx);
      let w1 = xe_vword(slot, idx + 1);
      out = vec4<f32>(xe_s16(w0, is_signed, is_norm), xe_s16(w0 >> 16u, is_signed, is_norm),
                      xe_s16(w1, is_signed, is_norm), xe_s16(w1 >> 16u, is_signed, is_norm));
    }
    case 31u: {
      let p = unpack2x16float(xe_vword(slot, idx));
      out = vec4<f32>(p.x, p.y, 0.0, 1.0);
    }
    case 32u: {
      let p0 = unpack2x16float(xe_vword(slot, idx));
      let p1 = unpack2x16float(xe_vword(slot, idx + 1));
      out = vec4<f32>(p0.x, p0.y, p1.x, p1.y);
    }
    case 33u: {
      let w0 = xe_vword(slot, idx);
      out = vec4<f32>(select(f32(w0), f32(bitcast<i32>(w0)), is_signed), 0.0, 0.0, 1.0);
    }
    case 34u: {
      let w0 = xe_vword(slot, idx);
      let w1 = xe_vword(slot, idx + 1);
      out = vec4<f32>(select(f32(w0), f32(bitcast<i32>(w0)), is_signed),
                      select(f32(w1), f32(bitcast<i32>(w1)), is_signed), 0.0, 1.0);
    }
    case 35u: {
      let w0 = xe_vword(slot, idx);
      let w1 = xe_vword(slot, idx + 1);
      let w2 = xe_vword(slot, idx + 2);
      let w3 = xe_vword(slot, idx + 3);
      out = vec4<f32>(select(f32(w0), f32(bitcast<i32>(w0)), is_signed),
                      select(f32(w1), f32(bitcast<i32>(w1)), is_signed),
                      select(f32(w2), f32(bitcast<i32>(w2)), is_signed),
                      select(f32(w3), f32(bitcast<i32>(w3)), is_signed));
    }
    case 36u: {
      out = vec4<f32>(bitcast<f32>(xe_vword(slot, idx)), 0.0, 0.0, 1.0);
    }
    case 37u: {
      out = vec4<f32>(bitcast<f32>(xe_vword(slot, idx)), bitcast<f32>(xe_vword(slot, idx + 1)), 0.0, 1.0);
    }
    case 38u: {
      out = vec4<f32>(bitcast<f32>(xe_vword(slot, idx)), bitcast<f32>(xe_vword(slot, idx + 1)),
                      bitcast<f32>(xe_vword(slot, idx + 2)), bitcast<f32>(xe_vword(slot, idx + 3)));
    }
    case 57u: {
      out = vec4<f32>(bitcast<f32>(xe_vword(slot, idx)), bitcast<f32>(xe_vword(slot, idx + 1)),
                      bitcast<f32>(xe_vword(slot, idx + 2)), 1.0);
    }
    default: {}
  }
  if (exp_adj != 0) {
    out = out * exp2(f32(exp_adj));
  }
  return out;
}
`;

const WGSL_VFETCH_BASE_HELPERS = WGSL_VFETCH_HELPERS.slice(0, WGSL_VFETCH_HELPERS.indexOf("fn xe_vfetch("));

const WGSL_VFETCH_HELPER_DEFS: readonly WgslHelperDef[] = (() => {
  const defs: WgslHelperDef[] = [];
  const fnRe = /fn (xe_[a-z0-9_]+)\([^)]*\)[^{]*\{/g;
  let m: RegExpExecArray | null;
  while ((m = fnRe.exec(WGSL_VFETCH_BASE_HELPERS))) {
    const name = m[1]!;
    let depth = 1;
    let i = m.index + m[0].length;
    while (i < WGSL_VFETCH_BASE_HELPERS.length && depth > 0) {
      const ch = WGSL_VFETCH_BASE_HELPERS[i];
      if (ch === "{") depth++;
      else if (ch === "}") depth--;
      i++;
    }
    const code = WGSL_VFETCH_BASE_HELPERS.slice(m.index, i);
    const deps = name === "xe_vword" ? ["xe_swap32"] : [];
    defs.push({ name, deps, code });
  }
  return defs;
})();

function selectUsedHelpers(defs: readonly WgslHelperDef[], sourceText: string): string[] {
  const needed = new Set<string>();
  for (const d of defs) {
    if (sourceText.includes(`${d.name}(`)) needed.add(d.name);
  }
  for (let i = defs.length - 1; i >= 0; i--) {
    const d = defs[i]!;
    if (needed.has(d.name)) {
      for (const dep of d.deps) needed.add(dep);
    }
  }
  const out: string[] = [];
  for (const d of defs) {
    if (needed.has(d.name)) out.push(d.code);
  }
  return out;
}

const VFETCH_CASE_BODIES: Map<number, string> = (() => {
  const m = new Map<number, string>();
  const src = WGSL_VFETCH_HELPERS.slice(WGSL_VFETCH_HELPERS.indexOf("fn xe_vfetch("));
  const re = /case (\d+)u: \{/g;
  let mm: RegExpExecArray | null;
  while ((mm = re.exec(src))) {
    let depth = 1;
    let i = mm.index + mm[0].length;
    const bodyStart = i;
    while (i < src.length && depth > 0) {
      const ch = src[i];
      if (ch === "{") depth++;
      else if (ch === "}") depth--;
      i++;
    }
    m.set(Number(mm[1]), src.slice(bodyStart, i - 1));
  }
  return m;
})();

export function vfetchSpecializedName(fmt: number, isSigned: boolean, isNorm: boolean, expAdj: number): string {
  return `xe_vf_${fmt}_${isSigned ? 1 : 0}${isNorm ? 1 : 0}_${expAdj < 0 ? "m" + -expAdj : expAdj}`;
}

export function vfetchSpecializedFn(fmt: number, isSigned: boolean, isNorm: boolean, expAdj: number): string {
  const body = VFETCH_CASE_BODIES.get(fmt) ?? "";
  const lines = [
    `fn ${vfetchSpecializedName(fmt, isSigned, isNorm, expAdj)}(slot: u32, idx: i32) -> vec4<f32> {`,
    `  let is_signed = ${isSigned};`,
    `  let is_norm = ${isNorm};`,
    "  var out = vec4<f32>(0.0, 0.0, 0.0, 1.0);",
    `  {${body}}`,
  ];
  if (expAdj !== 0) lines.push(`  out = out * exp2(${expAdj}.0);`);
  lines.push("  return out;", "}");
  return lines.join("\n");
}

export function vfetchSpecializedFormats(): number[] {
  return [...VFETCH_CASE_BODIES.keys()];
}

export function translateXenosShaderToWgsl(
  ucode: Uint32Array,
  isPixel: boolean,
  interpolatorCountOverride?: number,
  mrtCount = 1,
  isRectList = false,
  options?: XenosWgslOptions
): TranslatedXenosShader {
  const usedVfetchVariants = new Map<string, string>();
  let cfPairBound = Math.floor(ucode.length / 3);
  for (let i = 0; i < cfPairBound; i++) {
    const pair = unpackCfPair(ucode, i);
    for (let j = 0; j < 2; j++) {
      const cf = pair[j];
      if (isCfExec(cf.opcode)) {
        const addr = cf.d0 & 0xfff;
        if (addr < cfPairBound) cfPairBound = addr;
      }
    }
  }

  const cfs: CfInstr[] = [];
  let hasNonLinearCf = false;
  let hasCyclicCf = false;
  let usesMemexport = false;
  for (let i = 0; i < cfPairBound; i++) {
    const pair = unpackCfPair(ucode, i);
    for (let j = 0; j < 2; j++) {
      const cfIdx = cfs.length;
      cfs.push(pair[j]);
      const op = pair[j].opcode;
      if (op === 7 || op === 8 || op === 9 || op === 10) {
        hasNonLinearCf = true;
        hasCyclicCf = true;
      } else if (op === 11) {
        hasNonLinearCf = true;
        const target = pair[j].d0 & 0x1fff;
        if (target <= cfIdx) hasCyclicCf = true;
      }
      if (op === 12) {
        const allocType = (pair[j].d1 >>> 9) & 3;
        if (allocType === 3) usesMemexport = true;
      }
    }
  }

  let maxTempReg = 0;
  let hasRelR = false;
  const vertexSlotSet = new Set<number>();
  const texSlotMap = new Map<string, XenosTextureBinding>();
  let writesInterpolatorsMask = 0;
  let writesDepth = false;
  let writesColorMask = 0;
  let usesKill = false;
  const unsupportedOpcodes = new Set<string>();

  let lastVfetchSlot = 0;
  let lastVfetchStride = 0;
  let lastVfetchSrcReg = 0;
  let lastVfetchSrcSwiz = 0;
  let lastVfetchRound = false;

  const touchReg = (r: number) => {
    const idx = r & 0x3f;
    if (idx > maxTempReg) maxTempReg = idx;
  };

  for (const cf of cfs) {
    if (!isCfExec(cf.opcode)) continue;
    const execAddr = cf.d0 & 0xfff;
    const execCount = (cf.d0 >>> 12) & 0x7;
    const seq = (cf.d0 >>> 16) & 0xfff;
    for (let k = 0; k < execCount; k++) {
      const instrBase = (execAddr + k) * 3;
      if (instrBase + 2 >= ucode.length) break;
      const w0 = ucode[instrBase] >>> 0;
      const w1 = ucode[instrBase + 1] >>> 0;
      const w2 = ucode[instrBase + 2] >>> 0;
      const isFetch = ((seq >>> (k * 2)) & 1) !== 0;

      if (isFetch) {
        const fop = w0 & 0x1f;
        const srcReg = (w0 >>> 5) & 0x3f;
        const dstReg = (w0 >>> 12) & 0x3f;
        touchReg(srcReg);
        touchReg(dstReg);
        if (fop === 0) {
          const isMini = ((w1 >>> 30) & 1) !== 0;
          if (!isMini) {
            const constIdx = (w0 >>> 20) & 0x1f;
            const constSel = (w0 >>> 25) & 0x3;
            const slot = constIdx * 3 + constSel;
            vertexSlotSet.add(slot);
          }
        } else if (fop === 1 || fop === 16 || fop === 17 || fop === 19) {
          const constIdx = (w0 >>> 20) & 0x1f;
          const dim = (w2 >>> 14) & 0x3;
          const key = `${constIdx}:${dim}`;
          if (!texSlotMap.has(key)) {
            texSlotMap.set(key, {
              fetchSlot: constIdx,
              dimension: dim,
              bindIndex: texSlotMap.size,
            });
          }
        }
      } else {
        const isExport = ((w0 >>> 15) & 1) !== 0;
        const vDest = w0 & 0x3f;
        const vDestRel = ((w0 >>> 6) & 1) !== 0;
        const sDest = (w0 >>> 8) & 0x3f;
        const sDestRel = ((w0 >>> 14) & 1) !== 0;
        const vMask = (w0 >>> 16) & 0xf;
        const sMask = (w0 >>> 20) & 0xf;
        const sOpc = (w0 >>> 26) & 0x3f;
        const vOpc = (w2 >>> 24) & 0x1f;
        const src1Sel = (w2 >>> 31) & 1;
        const src2Sel = (w2 >>> 30) & 1;
        const src3Sel = (w2 >>> 29) & 1;
        const src1Reg = (w2 >>> 16) & 0xff;
        const src2Reg = (w2 >>> 8) & 0xff;
        const src3Reg = w2 & 0xff;

        if (src1Sel) { touchReg(src1Reg & 0x3f); if ((src1Reg & 0x40) !== 0) hasRelR = true; }
        if (src2Sel) { touchReg(src2Reg & 0x3f); if ((src2Reg & 0x40) !== 0) hasRelR = true; }
        if (sOpc >= 42 && sOpc <= 47) {
          const tempS = (sOpc & 1) | (src3Sel << 1) | (w1 & 0x3c);
          touchReg(tempS & 0x3f);
        } else if (src3Sel) {
          touchReg(src3Reg & 0x3f);
          if ((src3Reg & 0x40) !== 0) hasRelR = true;
        }

        if (isExport) {
          if (vDest === 32 || (vDest >= 33 && vDest <= 36)) {
            usesMemexport = true;
          }
          if (!isPixel) {
            if (vDest < 16) writesInterpolatorsMask |= 1 << vDest;
          } else {
            if (vDest < 4) writesColorMask |= 1 << vDest;
            else if (vDest === 61) writesDepth = true;
          }
        } else {
          if (vMask) { touchReg(vDest); if (vDestRel) hasRelR = true; }
          if (sMask) { touchReg(sDest); if (sDestRel) hasRelR = true; }
        }
        if ((vOpc >= 24 && vOpc <= 27) || (sOpc >= 35 && sOpc <= 39)) {
          usesKill = true;
        }
      }
    }
  }

  const usedVertexSlots = [...vertexSlotSet].sort((a, b) => a - b);
  const vfSlotToCompact = new Map<number, number>();
  for (let i = 0; i < usedVertexSlots.length; i++) {
    vfSlotToCompact.set(usedVertexSlots[i]!, i);
  }
  let textureBindings = [...texSlotMap.values()];
  if (options?.replayBindings) {
    for (const tb of textureBindings) {
      const match = options.replayBindings.find(b => b.fetchSlot === tb.fetchSlot && b.dimension === tb.dimension);
      if (!match) throw new Error("Missing replay texture binding");
      tb.bindIndex = match.bindIndex;
    }
  }
  let highestVsInterp = -1;
  for (let i = 0; i < 16; i++) {
    if ((writesInterpolatorsMask >>> i) & 1) highestVsInterp = i;
  }
  let interpCount =
    interpolatorCountOverride !== undefined
      ? Math.min(15, Math.max(0, interpolatorCountOverride))
      : isPixel
        ? Math.min(15, maxTempReg + 1)
        : Math.min(15, Math.max(0, highestVsInterp + 1));

  options?.inspectProgram?.({ ucode, cfs, isPixel, interpCount, writesDepth, usedVertexSlots, textureBindings });
  if (options?.replayInterpreter && maxTempReg >= 32) throw new Error("Interpreter register limit");
  const program = options?.replayInterpreter?.prepare({
    ucode, cfs, isPixel, interpCount, writesDepth, usedVertexSlots, textureBindings,
  });
  if (program) {
    textureBindings = program.bindings;
    interpCount = program.lanes;
  }
  const optEnableAlphaTest = options?.enableAlphaTest ?? true;
  const optParamGenPos = options?.paramGenPos;
  const optVteMode = options?.vteMode ?? "auto";
  const pgRequiredReg = isPixel && optParamGenPos !== undefined && optParamGenPos >= 0 ? Math.min(15, optParamGenPos) + 1 : 0;

  const regArraySize = program ? 32 : hasRelR
    ? Math.max(maxTempReg + 1, isPixel ? Math.max(interpCount, pgRequiredReg, 1) : 1, 16)
    : Math.max(maxTempReg + 1, isPixel ? Math.max(interpCount, pgRequiredReg, 1) : 1);
  let maxConstReg = -1;
  let hasRelConst = false;
  const constRegSet = new Set<number>();

  const emitAluSrc = (
    w0: number,
    w1: number,
    w2: number,
    opIdx: 1 | 2 | 3
  ): string => {
    const absConst = ((w0 >>> 7) & 1) !== 0;
    const c0Rel = ((w1 >>> 31) & 1) !== 0;
    const c1Rel = ((w1 >>> 30) & 1) !== 0;
    const constRelA0 = ((w1 >>> 29) & 1) !== 0;

    const s1Temp = ((w2 >>> 31) & 1) !== 0;
    const s2Temp = ((w2 >>> 30) & 1) !== 0;
    const s3Temp = ((w2 >>> 29) & 1) !== 0;

    const isTemp = opIdx === 1 ? s1Temp : opIdx === 2 ? s2Temp : s3Temp;
    const rawReg = opIdx === 1 ? (w2 >>> 16) & 0xff : opIdx === 2 ? (w2 >>> 8) & 0xff : w2 & 0xff;
    const swiz = opIdx === 1 ? (w1 >>> 16) & 0xff : opIdx === 2 ? (w1 >>> 8) & 0xff : w1 & 0xff;
    const neg =
      opIdx === 1
        ? ((w1 >>> 26) & 1) !== 0
        : opIdx === 2
          ? ((w1 >>> 25) & 1) !== 0
          : ((w1 >>> 24) & 1) !== 0;

    let expr: string;
    if (isTemp) {
      const idx = rawReg & 0x3f;
      const isRel = (rawReg & 0x40) !== 0;
      const isAbs = (rawReg & 0x80) !== 0;
      expr = isRel
        ? `r[clamp(${idx} + aL, 0, ${regArraySize - 1})]`
        : `r[${idx}]`;
      if (isAbs) expr = `abs(${expr})`;
    } else {
      const cBank = isPixel ? "u_pc" : "u_vc";
      const isAddr =
        opIdx === 1 ? c0Rel : opIdx === 2 ? (s1Temp ? c0Rel : c1Rel) : s1Temp && s2Temp ? c0Rel : c1Rel;
      if (isAddr) {
        hasRelConst = true;
        maxConstReg = 255;
      } else {
        constRegSet.add(rawReg);
        if (rawReg > maxConstReg) maxConstReg = rawReg;
      }
      const baseExpr = isAddr
        ? `${cBank}.c[clamp(${rawReg} + ${constRelA0 ? "a0" : "aL"}, 0, 255)]`
        : `${cBank}.c[${rawReg}]`;
      expr = absConst ? `abs(${baseExpr})` : baseExpr;
    }

    const sw = aluSwizStr(swiz);
    if (sw !== "xyzw") expr = `(${expr}).${sw}`;
    if (neg) expr = `(-${expr})`;
    return expr;
  };

  const scalarStores = new Map<CfInstr, number>();
  if (!hasCyclicCf) {
    const liveIn = new Uint8Array(cfs.length + 1);
    for (let i = cfs.length - 1; i >= 0; i--) {
      const cf = cfs[i]!;
      let live = isCfEnd(cf.opcode) ? 0 : liveIn[i + 1]!;
      if (cf.opcode === 11) {
        live |= liveIn[cf.d0 & 0x1fff] ?? 0;
      } else if (isCfExec(cf.opcode)) {
        const bypass = cf.opcode > 2 ? live : 0;
        const seq = (cf.d0 >>> 16) & 0xfff;
        let stores = 0;
        for (let k = ((cf.d0 >>> 12) & 7) - 1; k >= 0; k--) {
          const base = ((cf.d0 & 0xfff) + k) * 3;
          if (base + 2 >= ucode.length || ((seq >>> (2 * k)) & 1)) continue;
          const w0 = ucode[base]!;
          const op = w0 >>> 26;
          if (op === 50) {
            if (w0 & 0xf00000) live = 1;
            continue;
          }
          if (live) stores |= 1 << k;
          if (!(ucode[base + 1]! & (1 << 28))) live = 0;
          if (op === 1 || op === 3 || op === 4 || op === 26 || op === 41 || op > 50) live = 1;
        }
        scalarStores.set(cf, stores);
        live |= bypass;
      }
      liveIn[i] = live;
    }
  }

  let tmpSeq = 0;
  const emitExecBody = (cf: CfInstr, indent: string, lines: string[]) => {
    const execAddr = cf.d0 & 0xfff;
    const execCount = (cf.d0 >>> 12) & 0x7;
    const seq = (cf.d0 >>> 16) & 0xfff;

    for (let k = 0; k < execCount; k++) {
      const id = tmpSeq++;
      const instrBase = (execAddr + k) * 3;
      if (instrBase + 2 >= ucode.length) break;
      const w0 = ucode[instrBase] >>> 0;
      const w1 = ucode[instrBase + 1] >>> 0;
      const w2 = ucode[instrBase + 2] >>> 0;
      const isFetch = ((seq >>> (k * 2)) & 1) !== 0;

      if (isFetch) {
        const fop = w0 & 0x1f;
        const srcReg = (w0 >>> 5) & 0x3f;
        const dstReg = (w0 >>> 12) & 0x3f;
        const dstSwiz = w1 & 0xfff;
        const isPred = ((w1 >>> 31) & 1) !== 0;
        const predCond = ((w2 >>> 31) & 1) !== 0;
        const pIndent = isPred ? indent + "  " : indent;
        if (isPred) {
          lines.push(`${indent}if (${predCond ? "p0" : "!p0"}) {`);
        }

        if (fop === 0) {
          const isMini = ((w1 >>> 30) & 1) !== 0;
          const isSigned = ((w1 >>> 12) & 1) !== 0;
          const isNorm = ((w1 >>> 13) & 1) === 0;
          const fmt = (w1 >>> 16) & 0x3f;
          const expAdj = signExtend((w1 >>> 24) & 0x3f, 6);
          const offset = signExtend((w2 >>> 8) & 0x7fffff, 23);

          if (!isMini) {
            const constIdx = (w0 >>> 20) & 0x1f;
            const constSel = (w0 >>> 25) & 0x3;
            lastVfetchSlot = constIdx * 3 + constSel;
            lastVfetchSrcReg = srcReg;
            lastVfetchSrcSwiz = (w0 >>> 30) & 3;
            lastVfetchRound = ((w1 >>> 15) & 1) !== 0;
            lastVfetchStride = w2 & 0xff;
          }

          const idxComp = COMP_CHARS[lastVfetchSrcSwiz];
          const baseIdxExpr = lastVfetchRound
            ? `i32(floor(r[${lastVfetchSrcReg}].${idxComp} + 0.5))`
            : `i32(floor(r[${lastVfetchSrcReg}].${idxComp}))`;
          const dwordExpr =
            lastVfetchStride > 0
              ? `(${baseIdxExpr} * ${lastVfetchStride} + ${offset})`
              : `(${offset})`;
          const compactVfSlot = vfSlotToCompact.get(lastVfetchSlot) ?? 0;
          lines.push(
            `${pIndent}let vf_${id} = ${vfetchSpecializedName(fmt, isSigned, isNorm, expAdj)}(${compactVfSlot}u, ${dwordExpr});`
          );
          usedVfetchVariants.set(vfetchSpecializedName(fmt, isSigned, isNorm, expAdj), vfetchSpecializedFn(fmt, isSigned, isNorm, expAdj));
          emitFetchDstWrite(dstReg, dstSwiz, `vf_${id}`, pIndent, lines);
        } else if (fop === 1) {
          const constIdx = (w0 >>> 20) & 0x1f;
          const unnorm = ((w0 >>> 25) & 1) !== 0;
          const srcSwiz = (w0 >>> 26) & 0x3f;
          const useCompLod = ((w1 >>> 28) & 1) !== 0;
          const useRegLod = ((w1 >>> 29) & 1) !== 0;
          const useRegGrad = (w2 & 1) !== 0;
          const lodBias = signExtend((w2 >>> 2) & 0x7f, 7) / 16.0;
          const dim = (w2 >>> 14) & 0x3;
          const offX = signExtend((w2 >>> 16) & 0x1f, 5) * 0.5;
          const offY = signExtend((w2 >>> 21) & 0x1f, 5) * 0.5;
          const offZ = signExtend((w2 >>> 26) & 0x1f, 5) * 0.5;

          const b = texSlotMap.get(`${constIdx}:${dim}`);
          if (b) {
            const c0 = COMP_CHARS[srcSwiz & 3];
            const c1 = COMP_CHARS[(srcSwiz >>> 2) & 3];
            const c2 = COMP_CHARS[(srcSwiz >>> 4) & 3];
            const bi = b.bindIndex;
            let sampleExpr = "vec4<f32>(0.0, 0.0, 0.0, 1.0)";
            if (dim === 0 || dim === 1) {
              const metaSlotUv = isPixel ? bi : 16 + bi;
              const uvBase =
                dim === 0
                  ? `vec2<f32>(r[${srcReg}].${c0}, 0.5)`
                  : `vec2<f32>(r[${srcReg}].${c0}, r[${srcReg}].${c1})`;
              const dimsExpr = `vec2<f32>(textureDimensions(t_tex_${bi}))`;
              const offExpr = `vec2<f32>(${offX.toFixed(2)}, ${offY.toFixed(2)})`;
              const uvFinal =
                dim === 1
                  ? (!unnorm && offX === 0 && offY === 0
                      ? `xe_uv_scale(${uvBase}, u_sys.tf_meta[${metaSlotUv}u], ${dimsExpr})`
                      : `xe_uv_scale_ex(${uvBase}, ${offExpr}, u_sys.tf_meta[${metaSlotUv}u], ${dimsExpr}, ${unnorm ? "true" : "false"})`)
                  : offX !== 0 || offY !== 0
                    ? `(${unnorm ? `((${uvBase}) / max(${dimsExpr}, vec2<f32>(1.0)))` : uvBase} + ${offExpr} / max(${dimsExpr}, vec2<f32>(1.0)))`
                    : (unnorm ? `((${uvBase}) / max(${dimsExpr}, vec2<f32>(1.0)))` : uvBase);
              if (!isPixel || !useCompLod || useRegLod) {
                const lodExpr = useRegLod ? `t_lod + (${lodBias.toFixed(4)})` : `${Math.max(0, lodBias).toFixed(4)}`;
                sampleExpr = `textureSampleLevel(t_tex_${bi}, t_samp_${bi}, ${uvFinal}, ${lodExpr})`;
              } else if (useRegGrad) {
                sampleExpr = `textureSampleGrad(t_tex_${bi}, t_samp_${bi}, ${uvFinal}, t_grad_h.xy, t_grad_v.xy)`;
              } else if (lodBias !== 0) {
                sampleExpr = `textureSampleBias(t_tex_${bi}, t_samp_${bi}, ${uvFinal}, clamp(${lodBias.toFixed(4)}, -16.0, 15.99))`;
              } else {
                sampleExpr = `textureSample(t_tex_${bi}, t_samp_${bi}, ${uvFinal})`;
              }
            } else if (dim === 3) {
              const dirExpr = `xe_cube_dir(vec3<f32>(r[${srcReg}].${c0}, r[${srcReg}].${c1}, r[${srcReg}].${c2}))`;
              if (!isPixel || !useCompLod || useRegLod) {
                const lodExpr = useRegLod ? `t_lod + (${lodBias.toFixed(4)})` : `${Math.max(0, lodBias).toFixed(4)}`;
                sampleExpr = `textureSampleLevel(t_tex_${bi}, t_samp_${bi}, ${dirExpr}, ${lodExpr})`;
              } else {
                sampleExpr = `textureSample(t_tex_${bi}, t_samp_${bi}, ${dirExpr})`;
              }
            } else if (dim === 2) {
              const uvwBase = `vec3<f32>(r[${srcReg}].${c0}, r[${srcReg}].${c1}, r[${srcReg}].${c2})`;
              const dims3 = `vec3<f32>(textureDimensions(t_tex_${bi}))`;
              const uvwNorm = unnorm ? `((${uvwBase}) / max(${dims3}, vec3<f32>(1.0)))` : uvwBase;
              const uvwFinal =
                offX !== 0 || offY !== 0 || offZ !== 0
                  ? `(${uvwNorm} + vec3<f32>(${offX.toFixed(2)}, ${offY.toFixed(2)}, ${offZ.toFixed(2)}) / max(${dims3}, vec3<f32>(1.0)))`
                  : uvwNorm;
              if (!isPixel || !useCompLod || useRegLod) {
                const lodExpr = useRegLod ? `t_lod + (${lodBias.toFixed(4)})` : `${Math.max(0, lodBias).toFixed(4)}`;
                sampleExpr = `textureSampleLevel(t_tex_${bi}, t_samp_${bi}, ${uvwFinal}, ${lodExpr})`;
              } else {
                sampleExpr = `textureSample(t_tex_${bi}, t_samp_${bi}, ${uvwFinal})`;
              }
            }
            const metaSlot = isPixel ? bi : 16 + bi;
            lines.push(
              `${pIndent}let tf_${id} = xe_tex_post(${sampleExpr}, u_sys.tf_meta[${metaSlot}u].x, u_sys.tf_meta[${metaSlot}u].y);`
            );
            emitFetchDstWrite(dstReg, dstSwiz, `tf_${id}`, pIndent, lines);
          }
        } else if (fop === 18) {
          if (isPixel) {
            const srcSwiz = (w0 >>> 26) & 0x3f;
            const c0 = COMP_CHARS[srcSwiz & 3];
            const c1 = COMP_CHARS[(srcSwiz >>> 2) & 3];
            lines.push(
              `${pIndent}let gx_${id} = dpdx(vec2<f32>(r[${srcReg}].${c0}, r[${srcReg}].${c1}));`
            );
            lines.push(
              `${pIndent}let gy_${id} = dpdy(vec2<f32>(r[${srcReg}].${c0}, r[${srcReg}].${c1}));`
            );
            lines.push(`${pIndent}let gg_${id} = vec4<f32>(gx_${id}.x, gy_${id}.x, gx_${id}.y, gy_${id}.y);`);
            emitFetchDstWrite(dstReg, dstSwiz, `gg_${id}`, pIndent, lines);
          }
        } else if (fop === 16 || fop === 17 || fop === 19) {
          lines.push(`${pIndent}let aux_${id} = vec4<f32>(0.0, 0.0, 0.0, 0.0);`);
          emitFetchDstWrite(dstReg, dstSwiz, `aux_${id}`, pIndent, lines);
        } else if (fop === 24) {
          const srcSwiz = (w0 >>> 26) & 0x3f;
          const c0 = COMP_CHARS[srcSwiz & 3];
          lines.push(`${pIndent}t_lod = r[${srcReg}].${c0};`);
        } else if (fop === 25) {
          const srcSwiz = (w0 >>> 26) & 0x3f;
          const c0 = COMP_CHARS[srcSwiz & 3];
          const c1 = COMP_CHARS[(srcSwiz >>> 2) & 3];
          const c2 = COMP_CHARS[(srcSwiz >>> 4) & 3];
          lines.push(`${pIndent}t_grad_h = vec3<f32>(r[${srcReg}].${c0}, r[${srcReg}].${c1}, r[${srcReg}].${c2});`);
        } else if (fop === 26) {
          const srcSwiz = (w0 >>> 26) & 0x3f;
          const c0 = COMP_CHARS[srcSwiz & 3];
          const c1 = COMP_CHARS[(srcSwiz >>> 2) & 3];
          const c2 = COMP_CHARS[(srcSwiz >>> 4) & 3];
          lines.push(`${pIndent}t_grad_v = vec3<f32>(r[${srcReg}].${c0}, r[${srcReg}].${c1}, r[${srcReg}].${c2});`);
        } else {
          unsupportedOpcodes.add(`fetch:${fop}`);
        }

        if (isPred) {
          lines.push(`${indent}}`);
        }
      } else {
        const vDest = w0 & 0x3f;
        const vDestRel = ((w0 >>> 6) & 1) !== 0;
        const absConst = ((w0 >>> 7) & 1) !== 0;
        const sDest = (w0 >>> 8) & 0x3f;
        const sDestRel = ((w0 >>> 14) & 1) !== 0;
        const isExport = ((w0 >>> 15) & 1) !== 0;
        const rawVMask = (w0 >>> 16) & 0xf;
        const rawSMask = (w0 >>> 20) & 0xf;
        const vClamp = ((w0 >>> 24) & 1) !== 0;
        const sClamp = ((w0 >>> 25) & 1) !== 0;
        const sOpc = (w0 >>> 26) & 0x3f;
        const vOpc = (w2 >>> 24) & 0x1f;
        const isPred = ((w1 >>> 28) & 1) !== 0;
        const predCond = ((w1 >>> 27) & 1) !== 0;

        const vMask = isExport ? rawVMask & ~rawSMask : rawVMask;
        const sMask = isExport ? rawSMask & ~rawVMask : rawSMask;
        const c0Mask = isExport && sDestRel ? 0xf & ~(rawVMask | rawSMask) : 0;
        const c1Mask = isExport ? rawVMask & rawSMask : 0;

        const vHasSideEffect = vOpc >= 20 && vOpc <= 29 && vOpc !== 28;
        const storePs = sOpc !== 50 && (((scalarStores.get(cf) ?? 0x7f) >>> k) & 1) !== 0;
        const runVec = vMask !== 0 || vHasSideEffect;
        const runScal = sMask !== 0 || sOpc !== 50;

        if (!runVec && !runScal && !c0Mask && !c1Mask) continue;

        const pIndent = isPred ? indent + "  " : indent;
        if (isPred) {
          lines.push(`${indent}if (${predCond ? "p0" : "!p0"}) {`);
        }

        if (runVec) {
          const s0 = emitAluSrc(w0, w1, w2, 1);
          const needS1 = vOpc !== 8 && vOpc !== 9 && vOpc !== 10 && vOpc !== 19;
          const needS2 = vOpc === 11 || vOpc === 12 || vOpc === 13 || vOpc === 14 || vOpc === 17;
          const s1 = needS1 ? emitAluSrc(w0, w1, w2, 2) : "";
          const s2 = needS2 ? emitAluSrc(w0, w1, w2, 3) : "";
          let vExpr = "vec4<f32>(0.0)";
          switch (vOpc) {
            case 0: vExpr = `(${s0} + ${s1})`; break;
            case 1: vExpr = isPixel ? `((${s0}) * (${s1}))` : `xe_mul(${s0}, ${s1})`; break;
            case 2: vExpr = `max(${s0}, ${s1})`; break;
            case 3: vExpr = `min(${s0}, ${s1})`; break;
            case 4: vExpr = `select(vec4<f32>(0.0), vec4<f32>(1.0), ${s0} == ${s1})`; break;
            case 5: vExpr = `select(vec4<f32>(0.0), vec4<f32>(1.0), ${s0} > ${s1})`; break;
            case 6: vExpr = `select(vec4<f32>(0.0), vec4<f32>(1.0), ${s0} >= ${s1})`; break;
            case 7: vExpr = `select(vec4<f32>(0.0), vec4<f32>(1.0), ${s0} != ${s1})`; break;
            case 8: vExpr = `fract(${s0})`; break;
            case 9: vExpr = `trunc(${s0})`; break;
            case 10: vExpr = `floor(${s0})`; break;
            case 11: vExpr = isPixel ? `fma(${s0}, ${s1}, ${s2})` : `xe_mad(${s0}, ${s1}, ${s2})`; break;
            case 12: vExpr = `select(${s2}, ${s1}, ${s0} == vec4<f32>(0.0))`; break;
            case 13: vExpr = `select(${s2}, ${s1}, ${s0} >= vec4<f32>(0.0))`; break;
            case 14: vExpr = `select(${s2}, ${s1}, ${s0} > vec4<f32>(0.0))`; break;
            case 15: vExpr = isPixel ? `vec4<f32>(dot(${s0}, ${s1}))` : `vec4<f32>(dot(xe_mul(${s0}, ${s1}), vec4<f32>(1.0)))`; break;
            case 16: vExpr = isPixel ? `vec4<f32>(dot((${s0}).xyz, (${s1}).xyz))` : `vec4<f32>(dot(xe_mul(${s0}, ${s1}).xyz, vec3<f32>(1.0)))`; break;
            case 17: vExpr = isPixel ? `vec4<f32>(dot((${s0}).xy, (${s1}).xy) + (${s2}).x)` : `vec4<f32>(xe_muls((${s0}).x, (${s1}).x) + xe_muls((${s0}).y, (${s1}).y) + (${s2}).x)`; break;
            case 18: vExpr = `xe_cube(${s0}, ${s1})`; break;
            case 19: {
              lines.push(`${pIndent}let m4s_${id} = ${s0};`);
              vExpr = `vec4<f32>(max(max(m4s_${id}.x, m4s_${id}.y), max(m4s_${id}.z, m4s_${id}.w)))`;
              break;
            }
            case 20:
            case 21:
            case 22:
            case 23: {
              const cmp = vOpc === 20 ? "==" : vOpc === 21 ? "!=" : vOpc === 22 ? ">" : ">=";
              lines.push(`${pIndent}let p0a_${id} = ${s0}; let p0b_${id} = ${s1};`);
              lines.push(`${pIndent}p0 = (p0a_${id}.w == 0.0) && (p0b_${id}.w ${cmp} 0.0);`);
              vExpr = `vec4<f32>(select(p0a_${id}.x + 1.0, 0.0, (p0a_${id}.x == 0.0) && (p0b_${id}.x ${cmp} 0.0)))`;
              break;
            }
            case 24:
            case 25:
            case 26:
            case 27: {
              const cmp = vOpc === 24 ? "==" : vOpc === 25 ? ">" : vOpc === 26 ? ">=" : "!=";
              lines.push(`${pIndent}let kv_${id} = any((${s0}) ${cmp} (${s1}));`);
              if (isPixel) lines.push(`${pIndent}if (kv_${id}) { discard; }`);
              vExpr = `vec4<f32>(select(0.0, 1.0, kv_${id}))`;
              break;
            }
            case 28: {
              lines.push(`${pIndent}let ds0_${id} = ${s0}; let ds1_${id} = ${s1};`);
              vExpr = isPixel
                ? `vec4<f32>(1.0, (ds0_${id}.y * ds1_${id}.y), ds0_${id}.z, ds1_${id}.w)`
                : `vec4<f32>(1.0, xe_muls(ds0_${id}.y, ds1_${id}.y), ds0_${id}.z, ds1_${id}.w)`;
              break;
            }
            case 29: {
              lines.push(`${pIndent}let ma0_${id} = ${s0}; let ma1_${id} = ${s1};`);
              lines.push(`${pIndent}a0 = i32(clamp(floor(ma0_${id}.w + 0.5), -256.0, 255.0));`);
              vExpr = `max(ma0_${id}, ma1_${id})`;
              break;
            }
            default:
              unsupportedOpcodes.add(`alu_vec:${vOpc}`);
              break;
          }
          if (vClamp) vExpr = `clamp(${vExpr}, vec4<f32>(0.0), vec4<f32>(1.0))`;
          if (vMask) lines.push(`${pIndent}let v_res_${id} = ${vExpr};`);
        }

        if (runScal) {
          let sa = "0.0";
          let sb = "0.0";
          if (sOpc >= 42 && sOpc <= 47) {
            const c0Rel = ((w1 >>> 31) & 1) !== 0;
            const c1Rel = ((w1 >>> 30) & 1) !== 0;
            const constRelA0 = ((w1 >>> 29) & 1) !== 0;
            const s1Temp = ((w2 >>> 31) & 1) !== 0;
            const s2Temp = ((w2 >>> 30) & 1) !== 0;
            const isAddr = s1Temp && s2Temp ? c0Rel : c1Rel;
            const src3Reg = w2 & 0xff;
            const src3Swiz = w1 & 0xff;
            const src3Neg = ((w1 >>> 24) & 1) !== 0;
            const compA = COMP_CHARS[aluSwizComp(src3Swiz, 3)];
            const compB = COMP_CHARS[aluSwizComp(src3Swiz, 0)];
            const cBank = isPixel ? "u_pc" : "u_vc";
            if (isAddr) {
              hasRelConst = true;
              maxConstReg = 255;
            } else {
              constRegSet.add(src3Reg);
              if (src3Reg > maxConstReg) maxConstReg = src3Reg;
            }
            const cBase = isAddr
              ? `${cBank}.c[clamp(${src3Reg} + ${constRelA0 ? "a0" : "aL"}, 0, 255)].${compA}`
              : `${cBank}.c[${src3Reg}].${compA}`;
            sa = absConst ? `abs(${cBase})` : cBase;
            if (src3Neg) sa = `(-${sa})`;
            const tempS = ((sOpc & 1) | (((w2 >>> 29) & 1) << 1) | (src3Swiz & 0x3c)) & 0x3f;
            sb = `r[${tempS}].${compB}`;
            if (src3Neg) sb = `(-${sb})`;
          } else if (sOpc !== 33 && sOpc !== 50) {
            const s3Full = emitAluSrc(w0, w1, w2, 3);
            if (storePs || sMask || sOpc === 23 || sOpc === 24 || (sOpc >= 27 && sOpc <= 39)) {
              lines.push(`${pIndent}let s3v_${id} = ${s3Full};`);
            }
            sa = `s3v_${id}.w`;
            sb = `s3v_${id}.x`;
          }

          let sExpr = "ps";
          switch (sOpc) {
            case 0: sExpr = `(${sa} + ${sb})`; break;
            case 1: sExpr = `(${sa} + ps)`; break;
            case 2: sExpr = isPixel ? `((${sa}) * (${sb}))` : `xe_muls(${sa}, ${sb})`; break;
            case 3: sExpr = isPixel ? `((${sa}) * ps)` : `xe_muls(${sa}, ps)`; break;
            case 4: sExpr = isPixel ? `select(((${sa}) * ps), -3.402823466e+38, ps <= -3.402823e+38 || ${sb} <= 0.0)` : `select(xe_muls(${sa}, ps), -3.402823466e+38, ps <= -3.402823e+38 || ${sb} <= 0.0)`; break;
            case 5: sExpr = `max(${sa}, ${sb})`; break;
            case 6: sExpr = `min(${sa}, ${sb})`; break;
            case 7: sExpr = `select(0.0, 1.0, ${sa} == 0.0)`; break;
            case 8: sExpr = `select(0.0, 1.0, ${sa} > 0.0)`; break;
            case 9: sExpr = `select(0.0, 1.0, ${sa} >= 0.0)`; break;
            case 10: sExpr = `select(0.0, 1.0, ${sa} != 0.0)`; break;
            case 11: sExpr = `fract(${sa})`; break;
            case 12: sExpr = `trunc(${sa})`; break;
            case 13: sExpr = `floor(${sa})`; break;
            case 14: sExpr = isPixel ? `exp2(min(${sa}, 60.0))` : `exp2(${sa})`; break;
            case 15: sExpr = `xe_log2c(${sa})`; break;
            case 16: sExpr = `log2(max(${sa}, 1e-30))`; break;
            case 17: sExpr = `xe_rcpc(${sa})`; break;
            case 18: sExpr = `xe_rcpf(${sa})`; break;
            case 19: sExpr = `xe_rcp(${sa})`; break;
            case 20: sExpr = `xe_rsqc(${sa})`; break;
            case 21: sExpr = `xe_rsqf(${sa})`; break;
            case 22: sExpr = `xe_rsq(${sa})`; break;
            case 23:
              lines.push(`${pIndent}a0 = i32(clamp(floor(${sa} + 0.5), -256.0, 255.0));`);
              sExpr = `max(${sa}, ${sb})`;
              break;
            case 24:
              lines.push(`${pIndent}a0 = i32(clamp(floor(${sa}), -256.0, 255.0));`);
              sExpr = `max(${sa}, ${sb})`;
              break;
            case 25: sExpr = `(${sa} - ${sb})`; break;
            case 26: sExpr = `(${sa} - ps)`; break;
            case 27:
            case 28:
            case 29:
            case 30: {
              const cmp = sOpc === 27 ? "==" : sOpc === 28 ? "!=" : sOpc === 29 ? ">" : ">=";
              lines.push(`${pIndent}p0 = (${sa} ${cmp} 0.0);`);
              sExpr = `select(1.0, 0.0, p0)`;
              break;
            }
            case 31:
              lines.push(`${pIndent}p0 = (${sa} == 1.0);`);
              sExpr = `select(select(${sa}, 1.0, ${sa} == 0.0), 0.0, p0)`;
              break;
            case 32:
              lines.push(`${pIndent}p0 = ((${sa} - 1.0) <= 0.0);`);
              sExpr = `select(${sa} - 1.0, 0.0, p0)`;
              break;
            case 33:
              lines.push(`${pIndent}p0 = false;`);
              sExpr = `3.402823466e+38`;
              break;
            case 34:
              lines.push(`${pIndent}p0 = (${sa} == 0.0);`);
              sExpr = `select(${sa}, 0.0, p0)`;
              break;
            case 35:
            case 36:
            case 37:
            case 38:
            case 39: {
              const cond =
                sOpc === 35
                  ? `(${sa} == 0.0)`
                  : sOpc === 36
                    ? `(${sa} > 0.0)`
                    : sOpc === 37
                      ? `(${sa} >= 0.0)`
                      : sOpc === 38
                        ? `(${sa} != 0.0)`
                        : `(${sa} == 1.0)`;
              lines.push(`${pIndent}let ks_${id} = ${cond};`);
              if (isPixel) lines.push(`${pIndent}if (ks_${id}) { discard; }`);
              sExpr = `select(0.0, 1.0, ks_${id})`;
              break;
            }
            case 40: sExpr = `sqrt(max(${sa}, 0.0))`; break;
            case 42:
            case 43: sExpr = isPixel ? `((${sa}) * (${sb}))` : `xe_muls(${sa}, ${sb})`; break;
            case 44:
            case 45: sExpr = `(${sa} + ${sb})`; break;
            case 46:
            case 47: sExpr = `(${sa} - ${sb})`; break;
            case 48: sExpr = `sin(${sa})`; break;
            case 49: sExpr = `cos(${sa})`; break;
            case 50: sExpr = `ps`; break;
            default:
              unsupportedOpcodes.add(`alu_scal:${sOpc}`);
              break;
          }
          if (sClamp) sExpr = `clamp(${sExpr}, 0.0, 1.0)`;
          if (storePs || sMask) lines.push(`${pIndent}let s_res_${id} = ${sExpr};`);
          if (storePs) {
            lines.push(`${pIndent}ps = s_res_${id};`);
          }
        }

        if (isExport) {
          const target = resolveExportTarget(isPixel, vDest, interpCount);
          if (target) {
            if (target === "oDepth") {
              if (vMask & 1) lines.push(`${pIndent}oDepth = v_res_${id}.x;`);
              else if (sMask & 1) lines.push(`${pIndent}oDepth = s_res_${id};`);
              else if (c0Mask & 1) lines.push(`${pIndent}oDepth = 0.0;`);
              else if (c1Mask & 1) lines.push(`${pIndent}oDepth = 1.0;`);
            } else {
              if (vMask) {
                const sw = maskToSwiz(vMask);
                lines.push(`${pIndent}${target}.${sw} = v_res_${id}.${sw};`);
              }
              if (sMask) {
                const sw = maskToSwiz(sMask);
                lines.push(`${pIndent}${target}.${sw} = ${sw.length === 1 ? `s_res_${id}` : `vec${sw.length}<f32>(s_res_${id})`};`);
              }
              if (c0Mask) {
                const sw = maskToSwiz(c0Mask);
                lines.push(`${pIndent}${target}.${sw} = ${sw.length === 1 ? "0.0" : `vec${sw.length}<f32>(0.0)`};`);
              }
              if (c1Mask) {
                const sw = maskToSwiz(c1Mask);
                lines.push(`${pIndent}${target}.${sw} = ${sw.length === 1 ? "1.0" : `vec${sw.length}<f32>(1.0)`};`);
              }
            }
          }
        } else {
          if (vMask) {
            const sw = maskToSwiz(vMask);
            const dstExpr = vDestRel
              ? `r[clamp(${vDest} + aL, 0, ${regArraySize - 1})]`
              : `r[${vDest}]`;
            lines.push(`${pIndent}${dstExpr}.${sw} = v_res_${id}.${sw};`);
          }
          if (sMask) {
            const sw = maskToSwiz(sMask);
            const dstExpr = sDestRel
              ? `r[clamp(${sDest} + aL, 0, ${regArraySize - 1})]`
              : `r[${sDest}]`;
            lines.push(`${pIndent}${dstExpr}.${sw} = ${sw.length === 1 ? `s_res_${id}` : `vec${sw.length}<f32>(s_res_${id})`};`);
          }
        }

        if (isPred) {
          lines.push(`${indent}}`);
        }
      }
    }
  };

  const out: string[] = [];
  out.push("diagnostic(off, derivative_uniformity);");
  out.push("struct XeSysUniforms {");
  out.push("  bools: array<vec4<u32>, 2>,");
  out.push("  loops: array<vec4<u32>, 8>,");
  out.push("  vport: vec4<f32>,");
  out.push("  vport_z: vec4<f32>,");
  out.push("  flags0: vec4<u32>,");
  out.push("  misc_f: vec4<f32>,");
  out.push("  vf_info: array<vec4<u32>, 16>,");
  out.push("  tf_meta: array<vec4<u32>, 20>,");
  out.push("  win_off: vec4<f32>,");
  if (program) out.push("  programs: vec4<u32>,");
  out.push("};");
  out.push("struct XeConsts { c: array<vec4<f32>, 256>, };");
  if (isPixel) {
    out.push("@group(0) @binding(3) var<uniform> u_pc: XeConsts;");
  } else {
    out.push("@group(0) @binding(0) var<uniform> u_vc: XeConsts;");
  }
  out.push("@group(0) @binding(1) var<uniform> u_sys: XeSysUniforms;");
  if (program) out.push("@group(0) @binding(4) var<storage, read> instructions: array<vec4<u32>>;");
  if (!isPixel) {
    out.push("@group(0) @binding(2) var<storage, read> u_vbuf: array<u32>;");
  }

  const texGroup = isPixel ? 1 : 2;
  for (const tb of textureBindings) {
    const tType =
      tb.dimension === 3
        ? "texture_cube<f32>"
        : tb.dimension === 2
          ? "texture_3d<f32>"
          : "texture_2d<f32>";
    out.push(`@group(${texGroup}) @binding(${tb.bindIndex * 2}) var t_tex_${tb.bindIndex}: ${tType};`);
    out.push(`@group(${texGroup}) @binding(${tb.bindIndex * 2 + 1}) var t_samp_${tb.bindIndex}: sampler;`);
  }

  const helperSlotIdx = out.length;
  out.push("");

  const psNeedsFragPos = isPixel && (optParamGenPos === undefined || optParamGenPos >= 0 || writesDepth);
  const psNeedsFrontFacing = isPixel && (optParamGenPos === undefined || optParamGenPos >= 0);

  if (!isPixel) {
    out.push("struct VsOut {");
    out.push("  @builtin(position) pos: vec4<f32>,");
    for (let i = 0; i < interpCount; i++) {
      out.push(`  @location(${i}) o${i}: vec4<f32>,`);
    }
    out.push("};");
    out.push(isRectList ? "fn vs_eval(vid: u32) -> VsOut {" : "@vertex fn main(@builtin(vertex_index) vid: u32) -> VsOut {");
  } else {
    const hasPsIn = psNeedsFragPos || psNeedsFrontFacing || interpCount > 0;
    if (hasPsIn) {
      out.push("struct PsIn {");
      if (psNeedsFragPos) out.push("  @builtin(position) fragPos: vec4<f32>,");
      if (psNeedsFrontFacing) out.push("  @builtin(front_facing) frontFacing: bool,");
      for (let i = 0; i < interpCount; i++) {
        out.push(`  @location(${i}) i${i}: vec4<f32>,`);
      }
      out.push("};");
    }
    const numRt = Math.max(0, Math.min(4, mrtCount));
    const psParam = hasPsIn ? "inp: PsIn" : "";
    if (numRt > 0 || writesDepth) {
      out.push("struct PsOut {");
      for (let rt = 0; rt < numRt; rt++) {
        out.push(`  @location(${rt}) color${rt}: vec4<f32>,`);
      }
      if (writesDepth) {
        out.push("  @builtin(frag_depth) depth: f32,");
      }
      out.push("};");
      out.push(`@fragment fn main(${psParam}) -> PsOut {`);
    } else {
      out.push(`@fragment fn main(${psParam}) {`);
    }
  }

  const cfBody: string[] = [];

  if (program) {
    cfBody.push(program.body);
    hasRelConst = true;
    maxConstReg = 255;
  } else if (!hasNonLinearCf) {
    let terminated = false;
    for (let i = 0; i < cfs.length && !terminated; i++) {
      const cf = cfs[i];
      if (!isCfExec(cf.opcode)) continue;
      if (cf.opcode === 1 || cf.opcode === 2) {
        emitExecBody(cf, "  ", cfBody);
        if (cf.opcode === 2) terminated = true;
      } else if (cf.opcode === 3 || cf.opcode === 4 || cf.opcode === 13 || cf.opcode === 14) {
        const bAddr = (cf.d1 >>> 2) & 0xff;
        const cond = ((cf.d1 >>> 10) & 1) !== 0;
        const cExpr = cond ? `xe_bool(${bAddr}u)` : `!xe_bool(${bAddr}u)`;
        cfBody.push(`  if (${cExpr}) {`);
        emitExecBody(cf, "    ", cfBody);
        cfBody.push("  }");
        if (cf.opcode === 4 || cf.opcode === 14) terminated = true;
      } else if (cf.opcode === 5 || cf.opcode === 6) {
        const cond = ((cf.d1 >>> 10) & 1) !== 0;
        cfBody.push(`  if (${cond ? "p0" : "!p0"}) {`);
        emitExecBody(cf, "    ", cfBody);
        cfBody.push("  }");
        if (cf.opcode === 6) terminated = true;
      }
    }
  } else if (!hasCyclicCf) {
    const reachable = new Uint8Array(cfs.length);
    if (cfs.length > 0) reachable[0] = 1;
    for (let i = 0; i < cfs.length; i++) {
      if (!reachable[i]) continue;
      const cf = cfs[i]!;
      const op = cf.opcode;
      if (isCfEnd(op)) continue;
      if (op === 11) {
        const target = cf.d0 & 0x1fff;
        const uncond = ((cf.d0 >>> 13) & 1) !== 0;
        if (target < cfs.length) reachable[target] = 1;
        if (!uncond && i + 1 < cfs.length) reachable[i + 1] = 1;
      } else if (i + 1 < cfs.length) {
        reachable[i + 1] = 1;
      }
    }
    const isLeader = new Uint8Array(cfs.length);
    if (cfs.length > 0) isLeader[0] = 1;
    for (let i = 0; i < cfs.length; i++) {
      if (!reachable[i]) continue;
      const cf = cfs[i]!;
      const op = cf.opcode;
      if (isCfEnd(op)) {
        if (i + 1 < cfs.length) isLeader[i + 1] = 1;
      } else if (op === 11) {
        const target = cf.d0 & 0x1fff;
        if (target < cfs.length) isLeader[target] = 1;
        if (i + 1 < cfs.length) isLeader[i + 1] = 1;
      }
    }
    const blocks: Array<{ start: number; end: number }> = [];
    for (let i = 0; i < cfs.length; ) {
      if (!reachable[i]) {
        i++;
        continue;
      }
      const start = i;
      let end = i;
      while (end + 1 < cfs.length && reachable[end + 1] && !isLeader[end + 1]) {
        end++;
      }
      blocks.push({ start, end });
      i = end + 1;
    }
    const structured = structuredBranches(cfs, blocks);
    if (!structured && blocks.length > 1) {
      cfBody.push("  var pc: u32 = 0u;");
    }
    let depth = 0;
    for (let bi = 0; bi < blocks.length; bi++) {
      const { start, end } = blocks[bi]!;
      const isFirst = bi === 0;
      const isLast = bi === blocks.length - 1;
      if (structured) {
        for (const boundary of structured.before[bi]!) {
          cfBody.push("  ".repeat(depth--) + boundary);
          if (boundary.endsWith("{")) depth++;
        }
      }
      const ind = structured ? "  ".repeat(depth + 1) : isFirst ? "  " : "    ";
      if (!structured && !isFirst) {
        cfBody.push(`  if (pc == ${start}u) {`);
      }
      for (let k = start; k <= end; k++) {
        const cf = cfs[k]!;
        const op = cf.opcode;
        if (op === 1 || op === 2) {
          emitExecBody(cf, ind, cfBody);
        } else if (op === 3 || op === 4 || op === 13 || op === 14) {
          const bAddr = (cf.d1 >>> 2) & 0xff;
          const cond = ((cf.d1 >>> 10) & 1) !== 0;
          const cExpr = cond ? `xe_bool(${bAddr}u)` : `!xe_bool(${bAddr}u)`;
          cfBody.push(`${ind}if (${cExpr}) {`);
          emitExecBody(cf, ind + "  ", cfBody);
          cfBody.push(`${ind}}`);
        } else if (op === 5 || op === 6) {
          const cond = ((cf.d1 >>> 10) & 1) !== 0;
          cfBody.push(`${ind}if (${cond ? "p0" : "!p0"}) {`);
          emitExecBody(cf, ind + "  ", cfBody);
          cfBody.push(`${ind}}`);
        }
      }
      if (structured) {
        if (structured.after[bi]) {
          cfBody.push(ind + structured.after[bi]);
          depth++;
        }
      } else if (!isLast) {
        const lastCf = cfs[end]!;
        const lastOp = lastCf.opcode;
        if (isCfEnd(lastOp)) {
          cfBody.push(`${ind}pc = ${cfs.length}u;`);
        } else if (lastOp === 11) {
          const target = lastCf.d0 & 0x1fff;
          const uncond = ((lastCf.d0 >>> 13) & 1) !== 0;
          if (uncond || target === end + 1) {
            cfBody.push(`${ind}pc = ${target}u;`);
          } else {
            const isPred = ((lastCf.d0 >>> 14) & 1) !== 0;
            const bAddr = (lastCf.d1 >>> 2) & 0xff;
            const cond = ((lastCf.d1 >>> 10) & 1) !== 0;
            const cExpr = isPred
              ? cond ? "p0" : "!p0"
              : cond ? `xe_bool(${bAddr}u)` : `!xe_bool(${bAddr}u)`;
            cfBody.push(`${ind}pc = select(${end + 1}u, ${target}u, ${cExpr});`);
          }
        } else {
          cfBody.push(`${ind}pc = ${end + 1}u;`);
        }
      }
      if (!structured && !isFirst) {
        cfBody.push("  }");
      }
    }
  } else {
    cfBody.push("  var pc: u32 = 0u;");
    cfBody.push("  var call_stack: array<u32, 4> = array<u32, 4>(0u, 0u, 0u, 0u);");
    cfBody.push("  var call_sp: u32 = 0u;");
    cfBody.push("  var loop_cnt: array<i32, 4> = array<i32, 4>(0, 0, 0, 0);");
    cfBody.push("  var loop_aL: array<i32, 4> = array<i32, 4>(0, 0, 0, 0);");
    cfBody.push("  var loop_sp: u32 = 0u;");
    cfBody.push("  var cf_guard: u32 = 0u;");
    cfBody.push("  loop {");
    cfBody.push("    cf_guard = cf_guard + 1u;");
    cfBody.push(`    if (pc >= ${cfs.length}u || cf_guard > 2048u) { break; }`);
    cfBody.push("    switch (pc) {");
    for (let i = 0; i < cfs.length; i++) {
      const cf = cfs[i];
      cfBody.push(`      case ${i}u: {`);
      const op = cf.opcode;
      if (op === 0 || op === 12 || op === 15) {
        cfBody.push(`        pc = ${i + 1}u;`);
      } else if (op === 1 || op === 2) {
        emitExecBody(cf, "        ", cfBody);
        cfBody.push(op === 2 ? `        pc = ${cfs.length}u;` : `        pc = ${i + 1}u;`);
      } else if (op === 3 || op === 4 || op === 13 || op === 14) {
        const bAddr = (cf.d1 >>> 2) & 0xff;
        const cond = ((cf.d1 >>> 10) & 1) !== 0;
        const cExpr = cond ? `xe_bool(${bAddr}u)` : `!xe_bool(${bAddr}u)`;
        cfBody.push(`        if (${cExpr}) {`);
        emitExecBody(cf, "          ", cfBody);
        cfBody.push(`        }`);
        cfBody.push(isCfEnd(op) ? `        pc = ${cfs.length}u;` : `        pc = ${i + 1}u;`);
      } else if (op === 5 || op === 6) {
        const cond = ((cf.d1 >>> 10) & 1) !== 0;
        cfBody.push(`        if (${cond ? "p0" : "!p0"}) {`);
        emitExecBody(cf, "          ", cfBody);
        cfBody.push(`        }`);
        cfBody.push(isCfEnd(op) ? `        pc = ${cfs.length}u;` : `        pc = ${i + 1}u;`);
      } else if (op === 7) {
        const skipAddr = cf.d0 & 0x1fff;
        const isRepeat = ((cf.d0 >>> 13) & 1) !== 0;
        const loopId = (cf.d0 >>> 16) & 0x1f;
        cfBody.push(`        let lw = xe_loop_word(${loopId}u);`);
        cfBody.push("        let cnt = i32(lw & 0xFFu);");
        cfBody.push("        if (cnt == 0) {");
        cfBody.push(`          pc = ${skipAddr}u;`);
        cfBody.push("        } else {");
        cfBody.push("          if (loop_sp < 4u) {");
        cfBody.push("            loop_cnt[loop_sp] = cnt;");
        cfBody.push("            loop_aL[loop_sp] = aL;");
        cfBody.push("            loop_sp = loop_sp + 1u;");
        cfBody.push("          }");
        if (!isRepeat) {
          cfBody.push("          aL = i32((lw >> 8u) & 0xFFu);");
        }
        cfBody.push(`          pc = ${i + 1}u;`);
        cfBody.push("        }");
      } else if (op === 8) {
        const bodyAddr = cf.d0 & 0x1fff;
        const loopId = (cf.d0 >>> 16) & 0x1f;
        const predBreak = ((cf.d0 >>> 21) & 1) !== 0;
        const cond = ((cf.d1 >>> 10) & 1) !== 0;
        cfBody.push(`        let lw = xe_loop_word(${loopId}u);`);
        cfBody.push("        let step = bitcast<i32>(((lw >> 16u) & 0xFFu) << 24u) >> 24;");
        cfBody.push("        aL = aL + step;");
        cfBody.push("        var keep_going = false;");
        cfBody.push("        if (loop_sp > 0u) {");
        cfBody.push("          let top = loop_sp - 1u;");
        cfBody.push("          loop_cnt[top] = loop_cnt[top] - 1;");
        cfBody.push("          keep_going = loop_cnt[top] > 0;");
        if (predBreak) {
          cfBody.push(`          if (${cond ? "p0" : "!p0"}) { keep_going = false; }`);
        }
        cfBody.push("          if (!keep_going) { loop_sp = top; aL = loop_aL[top]; }");
        cfBody.push("        }");
        cfBody.push(`        pc = select(${i + 1}u, ${bodyAddr}u, keep_going);`);
      } else if (op === 9) {
        const target = cf.d0 & 0x1fff;
        const uncond = ((cf.d0 >>> 13) & 1) !== 0;
        const isPred = ((cf.d0 >>> 14) & 1) !== 0;
        const bAddr = (cf.d1 >>> 2) & 0xff;
        const cond = ((cf.d1 >>> 10) & 1) !== 0;
        const cExpr = uncond
          ? "true"
          : isPred
            ? cond ? "p0" : "!p0"
            : cond ? `xe_bool(${bAddr}u)` : `!xe_bool(${bAddr}u)`;
        cfBody.push(`        if (${cExpr} && call_sp < 4u) {`);
        cfBody.push(`          call_stack[call_sp] = ${i + 1}u; call_sp = call_sp + 1u; pc = ${target}u;`);
        cfBody.push(`        } else { pc = ${i + 1}u; }`);
      } else if (op === 10) {
        cfBody.push(`        if (call_sp > 0u) { call_sp = call_sp - 1u; pc = call_stack[call_sp]; } else { pc = ${i + 1}u; }`);
      } else if (op === 11) {
        const target = cf.d0 & 0x1fff;
        const uncond = ((cf.d0 >>> 13) & 1) !== 0;
        const isPred = ((cf.d0 >>> 14) & 1) !== 0;
        const bAddr = (cf.d1 >>> 2) & 0xff;
        const cond = ((cf.d1 >>> 10) & 1) !== 0;
        const cExpr = uncond
          ? "true"
          : isPred
            ? cond ? "p0" : "!p0"
            : cond ? `xe_bool(${bAddr}u)` : `!xe_bool(${bAddr}u)`;
        cfBody.push(`        pc = select(${i + 1}u, ${target}u, ${cExpr});`);
      } else {
        cfBody.push(`        pc = ${i + 1}u;`);
      }
      cfBody.push("      }");
    }
    cfBody.push(`      default: { pc = ${cfs.length}u; }`);
    cfBody.push("    }");
    cfBody.push("  }");
  }

  const cfText = cfBody.join("\n");
  out.push(`  var r: array<vec4<f32>, ${regArraySize}>;`);
  if (/\bps\b/.test(cfText)) out.push("  var ps: f32 = 0.0;");
  if (/\bp0\b/.test(cfText)) out.push("  var p0: bool = false;");
  if (/\ba0\b/.test(cfText)) out.push("  var a0: i32 = 0;");
  if (/\baL\b/.test(cfText)) out.push("  var aL: i32 = 0;");
  if (/\bt_lod\b/.test(cfText)) out.push("  var t_lod: f32 = 0.0;");
  if (/\bt_grad_h\b/.test(cfText)) out.push("  var t_grad_h: vec3<f32> = vec3<f32>(0.0);");
  if (/\bt_grad_v\b/.test(cfText)) out.push("  var t_grad_v: vec3<f32> = vec3<f32>(0.0);");

  if (!isPixel) {
    out.push("  r[0] = vec4<f32>(f32(i32(vid) + i32(u_sys.misc_f.z)), 0.0, 0.0, 0.0);");
    out.push("  var oPos: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 1.0);");
    if (/\boPts\b/.test(cfText)) out.push("  var oPts: vec4<f32> = vec4<f32>(1.0, 0.0, 0.0, 0.0);");
    for (let i = 0; i < interpCount; i++) {
      out.push(`  var o${i}: vec4<f32> = vec4<f32>(0.0);`);
    }
  } else {
    for (let i = 0; i < interpCount; i++) {
      out.push(program ? `  if (u_sys.programs.z > ${i}u) { r[${i}] = inp.i${i}; }` : `  r[${i}] = inp.i${i};`);
    }
    if (optParamGenPos === undefined) {
      const pgLimit = Math.min(regArraySize, 16);
      out.push("  if (((u_sys.flags0.y >> 18u) & 1u) != 0u) {");
      out.push("    let pg_pos = (u_sys.flags0.z >> 8u) & 0xFu;");
      out.push("    let sgn = select(-1.0, 1.0, inp.frontFacing);");
      out.push("    let vpos = vec4<f32>(sgn * (floor(inp.fragPos.x) - u_sys.win_off.x), sgn * (floor(inp.fragPos.y) - u_sys.win_off.y), 0.0, 1.0);");
      out.push("    switch (pg_pos) {");
      for (let i = 0; i < pgLimit; i++) {
        out.push(`      case ${i}u: { r[${i}] = vpos; }`);
      }
      out.push("      default: {}");
      out.push("    }");
      out.push("  }");
    } else if (optParamGenPos >= 0 && optParamGenPos < regArraySize) {
      out.push("  let pg_sgn = select(-1.0, 1.0, inp.frontFacing);");
      out.push(`  r[${optParamGenPos}] = vec4<f32>(pg_sgn * (floor(inp.fragPos.x) - u_sys.win_off.x), pg_sgn * (floor(inp.fragPos.y) - u_sys.win_off.y), 0.0, 1.0);`);
    }
    const numRt = Math.max(0, Math.min(4, mrtCount));
    if (numRt > 0 || optEnableAlphaTest || /\boC0\b/.test(cfText)) {
      out.push("  var oC0: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 1.0);");
    }
    if (numRt > 1 || /\boC1\b/.test(cfText)) out.push("  var oC1: vec4<f32> = vec4<f32>(0.0);");
    if (numRt > 2 || /\boC2\b/.test(cfText)) out.push("  var oC2: vec4<f32> = vec4<f32>(0.0);");
    if (numRt > 3 || /\boC3\b/.test(cfText)) out.push("  var oC3: vec4<f32> = vec4<f32>(0.0);");
    if (writesDepth) {
      out.push("  var oDepth: f32 = inp.fragPos.z;");
    }
  }
  for (let i = 0; i < cfBody.length; i++) out.push(cfBody[i]!);

  if (!isPixel) {
    out.push("  let vte = u_sys.flags0.x;");
    out.push("  let rtW = max(u_sys.vport_z.z, 1.0);");
    out.push("  let rtH = max(u_sys.vport_z.w, 1.0);");
    if (optVteMode === "clip") {
      out.push("  let vp_xo = (vte & 2u) != 0u;");
      out.push("  let vp_yo = (vte & 8u) != 0u;");
      out.push("  let vp_zs = (vte & 16u) != 0u;");
      out.push("  let vp_zo = (vte & 32u) != 0u;");
      out.push("  let vpx = select(0.0, u_sys.vport.y, vp_xo) + u_sys.win_off.x + u_sys.misc_f.w;");
      out.push("  let vpy = select(0.0, u_sys.vport.w, vp_yo) + u_sys.win_off.y + u_sys.misc_f.w;");
      out.push("  let sx = (2.0 * u_sys.vport.x) / rtW;");
      out.push("  let ox = (2.0 * vpx) / rtW - 1.0;");
      out.push("  let sy = (-2.0 * u_sys.vport.z) / rtH;");
      out.push("  let oy = 1.0 - (2.0 * vpy) / rtH;");
      out.push("  var cz = oPos.z;");
      out.push("  if (vp_zs) { cz = cz * u_sys.vport_z.x; }");
      out.push("  if (vp_zo) { cz = cz + oPos.w * u_sys.vport_z.y; }");
      out.push("  let clipPos = vec4<f32>(oPos.x * sx + oPos.w * ox, oPos.y * sy + oPos.w * oy, cz, oPos.w);");
    } else if (optVteMode === "screen") {
      out.push("  let vtx_xy_fmt = ((vte >> 8u) & 1u) != 0u;");
      out.push("  let vtx_z_fmt = ((vte >> 9u) & 1u) != 0u;");
      out.push("  let vtx_w0_fmt = ((vte >> 10u) & 1u) != 0u;");
      out.push("  let vp_xs = (vte & 1u) != 0u;");
      out.push("  let vp_xo = (vte & 2u) != 0u;");
      out.push("  let vp_ys = (vte & 4u) != 0u;");
      out.push("  let vp_yo = (vte & 8u) != 0u;");
      out.push("  let vp_zs = (vte & 16u) != 0u;");
      out.push("  let vp_zo = (vte & 32u) != 0u;");
      out.push("  let invW = select(oPos.w, select(1.0, 1.0 / oPos.w, abs(oPos.w) > 1e-20), vtx_w0_fmt);");
      out.push("  var wx = select(oPos.x * invW, oPos.x, vtx_xy_fmt);");
      out.push("  var wy = select(oPos.y * invW, oPos.y, vtx_xy_fmt);");
      out.push("  var wz = select(oPos.z * invW, oPos.z, vtx_z_fmt);");
      out.push("  if (vp_xs) { wx = wx * u_sys.vport.x; }");
      out.push("  if (vp_xo) { wx = wx + u_sys.vport.y; }");
      out.push("  if (vp_ys) { wy = wy * u_sys.vport.z; }");
      out.push("  if (vp_yo) { wy = wy + u_sys.vport.w; }");
      out.push("  if (vp_zs) { wz = wz * u_sys.vport_z.x; }");
      out.push("  if (vp_zo) { wz = wz + u_sys.vport_z.y; }");
      out.push("  wx = wx + u_sys.win_off.x + u_sys.misc_f.w;");
      out.push("  wy = wy + u_sys.win_off.y + u_sys.misc_f.w;");
      out.push("  let clipPos = vec4<f32>(wx / rtW * 2.0 - 1.0, 1.0 - wy / rtH * 2.0, clamp(wz, 0.0, 1.0), 1.0);");
    } else {
      out.push("  var clipPos = oPos;");
      out.push("  let vtx_xy_fmt = ((vte >> 8u) & 1u) != 0u;");
      out.push("  let vtx_z_fmt = ((vte >> 9u) & 1u) != 0u;");
      out.push("  let vtx_w0_fmt = ((vte >> 10u) & 1u) != 0u;");
      out.push("  let vp_xs = (vte & 1u) != 0u;");
      out.push("  let vp_xo = (vte & 2u) != 0u;");
      out.push("  let vp_ys = (vte & 4u) != 0u;");
      out.push("  let vp_yo = (vte & 8u) != 0u;");
      out.push("  let vp_zs = (vte & 16u) != 0u;");
      out.push("  let vp_zo = (vte & 32u) != 0u;");
      out.push("  if (vtx_xy_fmt || !vp_xs || !vp_ys) {");
      out.push("    let invW = select(oPos.w, select(1.0, 1.0 / oPos.w, abs(oPos.w) > 1e-20), vtx_w0_fmt);");
      out.push("    var wx = select(oPos.x * invW, oPos.x, vtx_xy_fmt);");
      out.push("    var wy = select(oPos.y * invW, oPos.y, vtx_xy_fmt);");
      out.push("    var wz = select(oPos.z * invW, oPos.z, vtx_z_fmt);");
      out.push("    if (vp_xs) { wx = wx * u_sys.vport.x; }");
      out.push("    if (vp_xo) { wx = wx + u_sys.vport.y; }");
      out.push("    if (vp_ys) { wy = wy * u_sys.vport.z; }");
      out.push("    if (vp_yo) { wy = wy + u_sys.vport.w; }");
      out.push("    if (vp_zs) { wz = wz * u_sys.vport_z.x; }");
      out.push("    if (vp_zo) { wz = wz + u_sys.vport_z.y; }");
      out.push("    wx = wx + u_sys.win_off.x + u_sys.misc_f.w;");
      out.push("    wy = wy + u_sys.win_off.y + u_sys.misc_f.w;");
      out.push("    let sx = wx / rtW * 2.0 - 1.0;");
      out.push("    let sy = 1.0 - wy / rtH * 2.0;");
      out.push("    let sz = clamp(wz, 0.0, 1.0);");
      out.push("    clipPos = vec4<f32>(sx, sy, sz, 1.0);");
      out.push("  } else {");
      out.push("    let vpx = select(0.0, u_sys.vport.y, vp_xo) + u_sys.win_off.x + u_sys.misc_f.w;");
      out.push("    let vpy = select(0.0, u_sys.vport.w, vp_yo) + u_sys.win_off.y + u_sys.misc_f.w;");
      out.push("    let sx = (2.0 * u_sys.vport.x) / rtW;");
      out.push("    let ox = (2.0 * vpx) / rtW - 1.0;");
      out.push("    let sy = (-2.0 * u_sys.vport.z) / rtH;");
      out.push("    let oy = 1.0 - (2.0 * vpy) / rtH;");
      out.push("    var cz = oPos.z;");
      out.push("    if (vp_zs) { cz = cz * u_sys.vport_z.x; }");
      out.push("    if (vp_zo) { cz = cz + oPos.w * u_sys.vport_z.y; }");
      out.push("    clipPos = vec4<f32>(oPos.x * sx + oPos.w * ox, oPos.y * sy + oPos.w * oy, cz, oPos.w);");
      out.push("  }");
    }
    out.push("  var vs_out: VsOut;");
    out.push("  vs_out.pos = clipPos;");
    for (let i = 0; i < interpCount; i++) {
      out.push(`  vs_out.o${i} = o${i};`);
    }
    out.push("  return vs_out;");
    out.push("}");
    if (isRectList) {
      out.push("@vertex fn main(@builtin(vertex_index) vid: u32) -> VsOut {");
      out.push("  let rect = vid / 6u;");
      out.push("  let corner = vid % 6u;");
      out.push("  let base_v = rect * 3u;");
      out.push("  let v0 = vs_eval(base_v);");
      out.push("  let v1 = vs_eval(base_v + 1u);");
      out.push("  let v2 = vs_eval(base_v + 2u);");
      out.push("  let d01 = v1.pos.xy - v0.pos.xy;");
      out.push("  let d02 = v2.pos.xy - v0.pos.xy;");
      out.push("  let d12 = v2.pos.xy - v1.pos.xy;");
      out.push("  let e0 = abs(dot(d01, d02));");
      out.push("  let e1 = abs(dot(-d01, d12));");
      out.push("  let e2 = abs(dot(-d02, -d12));");
      out.push("  if (corner == 0u) { return v0; }");
      out.push("  if (corner == 1u) { return v1; }");
      out.push("  if (corner == 2u) { return v2; }");
      out.push("  var diagA: VsOut;");
      out.push("  var diagB: VsOut;");
      out.push("  var rightC: VsOut;");
      out.push("  if (e1 <= e0 && e1 <= e2) { diagA = v0; diagB = v2; rightC = v1; }");
      out.push("  else if (e2 <= e0 && e2 <= e1) { diagA = v0; diagB = v1; rightC = v2; }");
      out.push("  else { diagA = v1; diagB = v2; rightC = v0; }");
      out.push("  if (corner == 3u) { return diagA; }");
      out.push("  if (corner == 5u) { return diagB; }");
      out.push("  var v3: VsOut;");
      out.push("  v3.pos = diagA.pos + diagB.pos - rightC.pos;");
      for (let i = 0; i < interpCount; i++) {
        out.push(`  v3.o${i} = diagA.o${i} + diagB.o${i} - rightC.o${i};`);
      }
      out.push("  return v3;");
      out.push("}");
    }
  } else {
    if (optEnableAlphaTest) {
      out.push("  let at = u_sys.flags0.w;");
      out.push("  if ((at & 8u) != 0u) {");
      out.push("    let a = oC0.a;");
      out.push("    let refA = u_sys.misc_f.x;");
      out.push("    let f = at & 7u;");
      out.push("    let passA = select(select(select(false, a < refA, f == 1u), select(a == refA, a <= refA, f == 3u), f >= 2u), select(select(a > refA, a != refA, f == 5u), select(a >= refA, true, f == 7u), f >= 6u), f >= 4u);");
      out.push("    if (!passA) { discard; }");
      out.push("  }");
      out.push("  if ((at & 16u) != 0u && oC0.a < 0.5) { discard; }");
    }
    const numRt = Math.max(0, Math.min(4, mrtCount));
    if (numRt > 0 || writesDepth) {
      out.push("  var ps_out: PsOut;");
      if (numRt > 0) out.push("  ps_out.color0 = vec4<f32>(oC0.rgb * u_sys.misc_f.y, oC0.a * u_sys.win_off.z);");
      if (numRt > 1) out.push("  ps_out.color1 = oC1;");
      if (numRt > 2) out.push("  ps_out.color2 = oC2;");
      if (numRt > 3) out.push("  ps_out.color3 = oC3;");
      if (writesDepth) {
        out.push("  ps_out.depth = clamp(oDepth, 0.0, 1.0);");
      }
      out.push("  return ps_out;");
    }
    out.push("}");
  }

  const bodyText = [...out.slice(helperSlotIdx + 1), ...usedVfetchVariants.values()].join("\n");
  const helperBlocks = selectUsedHelpers(WGSL_COMMON_HELPER_DEFS, bodyText);
  if (program && !isPixel) {
    helperBlocks.push(WGSL_VFETCH_HELPERS);
  } else if (!isPixel && usedVertexSlots.length > 0) {
    helperBlocks.push(...selectUsedHelpers(WGSL_VFETCH_HELPER_DEFS, bodyText));
  }
  out[helperSlotIdx] = helperBlocks.join("\n");

  let wgsl = [...out, ...usedVfetchVariants.values()].join("\n");
  if (options?.replayBindings) {
    hasRelConst = true;
    maxConstReg = 255;
  }
  let constBytesNeeded = maxConstReg < 0 ? 0 : (((maxConstReg + 1) * 16 + 255) & ~255);
  let compactConstDwOffs: Uint16Array | null = null;
  let constSlots = hasRelConst ? 256 : Math.max(1, maxConstReg + 1);
  if (!hasRelConst && constRegSet.size > 0) {
    const compactBytes = (constRegSet.size * 16 + 255) & ~255;
    if (compactBytes < constBytesNeeded) {
      const sorted = [...constRegSet].sort((a, b) => a - b);
      const remap = new Int16Array(256).fill(-1);
      const baseDw = isPixel ? 0x4400 : 0x4000;
      const dwOffs = new Uint16Array(sorted.length);
      for (let i = 0; i < sorted.length; i++) {
        remap[sorted[i]!] = i;
        dwOffs[i] = baseDw + sorted[i]! * 4;
      }
      const re = isPixel ? /\bu_pc\.c\[(\d+)\]/g : /\bu_vc\.c\[(\d+)\]/g;
      const bank = isPixel ? "u_pc" : "u_vc";
      wgsl = wgsl.replace(re, (_, idxStr: string) => `${bank}.c[${remap[Number(idxStr)]!}]`);
      compactConstDwOffs = dwOffs;
      constBytesNeeded = compactBytes;
      constSlots = Math.max(1, sorted.length);
    }
  }
  if (constSlots < 256) {
    wgsl = wgsl.replace(
      "struct XeConsts { c: array<vec4<f32>, 256>, };",
      `struct XeConsts { c: array<vec4<f32>, ${constSlots}>, };`
    );
  }
  return {
    isPixel,
    wgsl,
    programOffset: program?.offset,
    maxTempReg,
    constBytesNeeded,
    compactConstDwOffs,
    usedVertexSlots,
    textureBindings,
    writesInterpolatorsMask,
    readsInterpolatorsCount: isPixel ? interpCount : 0,
    writesDepth,
    writesColorMask,
    usesKill,
    usesMemexport,
    hasUnsupportedOpcode: unsupportedOpcodes.size > 0,
    unsupportedOpcodes: [...unsupportedOpcodes],
  };
}

function resolveExportTarget(isPixel: boolean, dest: number, interpCount: number): string | null {
  if (!isPixel) {
    if (dest === 62) return "oPos";
    if (dest === 63) return "oPts";
    if (dest < interpCount) return `o${dest}`;
    return null;
  } else {
    if (dest === 0) return "oC0";
    if (dest === 1) return "oC1";
    if (dest === 2) return "oC2";
    if (dest === 3) return "oC3";
    if (dest === 61) return "oDepth";
    return null;
  }
}

function emitFetchDstWrite(
  dstReg: number,
  dstSwiz: number,
  srcVar: string,
  indent: string,
  lines: string[]
) {
  const s0 = dstSwiz & 7;
  const s1 = (dstSwiz >>> 3) & 7;
  const s2 = (dstSwiz >>> 6) & 7;
  const s3 = (dstSwiz >>> 9) & 7;
  if (s0 === 0 && s1 === 1 && s2 === 2 && s3 === 3) {
    lines.push(`${indent}r[${dstReg}] = ${srcVar};`);
    return;
  }
  const sels = [s0, s1, s2, s3];
  if (sels.every((sel) => sel <= 5)) {
    const exprs = sels.map((sel) => (sel <= 3 ? `${srcVar}.${COMP_CHARS[sel]}` : sel === 4 ? "0.0" : "1.0"));
    lines.push(`${indent}r[${dstReg}] = vec4<f32>(${exprs.join(", ")});`);
    return;
  }
  for (let c = 0; c < 4; c++) {
    const sel = sels[c]!;
    if (sel === 7) continue;
    const comp = COMP_CHARS[c];
    if (sel <= 3) {
      lines.push(`${indent}r[${dstReg}].${comp} = ${srcVar}.${COMP_CHARS[sel]};`);
    } else if (sel === 4) {
      lines.push(`${indent}r[${dstReg}].${comp} = 0.0;`);
    } else if (sel === 5) {
      lines.push(`${indent}r[${dstReg}].${comp} = 1.0;`);
    }
  }
}

export function lowerStaticRegisters(wgsl: string): string {
  const tokens = /\/\/[^\r\n\u0085\u2028\u2029]*|\/\*[\s\S]*?\*\/|\/\*|[^\x00-\x7f]|[{}]|\.\s*r\b|\.\s*(?=\/[*/])|\bxe_reg\d+\b|\bvar\s+r\b|\br\b/g;
  const declaration = /\s*:\s*array\s*<\s*vec4\s*<\s*f32\s*>\s*,\s*([1-9]\d*)\s*>\s*;/y;
  const access = /\s*\[\s*(0|[1-9]\d*)\s*\]/y;
  const used = new Set<number>();
  let depth = 0;
  let scope = -1;
  let size = 0;
  let start = -1;
  let cursor = 0;
  let body = "";

  for (let match; (match = tokens.exec(wgsl)); ) {
    const token = match[0];
    if (token.startsWith("//") || (token.startsWith(".") && token.endsWith("r"))) continue;
    if (token.startsWith("/*")) {
      if (token === "/*" || token.includes("/*", 2)) return wgsl;
      continue;
    }
    if (token === "{") {
      depth++;
    } else if (token === "}") {
      if (depth === scope) scope = -1;
      if (--depth < 0) return wgsl;
    } else if (token.startsWith("var")) {
      declaration.lastIndex = tokens.lastIndex;
      const type = declaration.exec(wgsl);
      if (start !== -1 || !type || !Number.isSafeInteger(Number(type[1]))) return wgsl;
      size = Number(type[1]);
      scope = depth;
      start = match.index;
      cursor = tokens.lastIndex = declaration.lastIndex;
    } else if (token === "r") {
      access.lastIndex = tokens.lastIndex;
      const element = access.exec(wgsl);
      if (scope < 0 || !element || Number(element[1]) >= size) return wgsl;
      const reg = Number(element[1]);
      used.add(reg);
      body += wgsl.slice(cursor, match.index) + `xe_reg${reg}`;
      cursor = tokens.lastIndex = access.lastIndex;
    } else {
      return wgsl;
    }
  }
  if (start < 0 || depth !== 0) return wgsl;
  const indent = wgsl.slice(wgsl.lastIndexOf("\n", start) + 1, start).match(/^[ \t]*/)![0];
  const declarations = [...used].sort((a, b) => a - b)
    .map(reg => `var xe_reg${reg}: vec4<f32> = vec4<f32>(0.0);`)
    .join("\n" + indent);
  return wgsl.slice(0, start) + declarations + body + wgsl.slice(cursor);
}
