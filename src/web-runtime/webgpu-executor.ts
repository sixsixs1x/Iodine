import {
  lowerStaticRegisters,
  translateXenosShaderToWgsl,
  type TranslatedXenosShader,
  type XenosWgslOptions,
} from "./xenos-wgsl";
import { createInterpreter, seedStages } from "./xenos-interpreter";
import { HybridPromotion, frameCadencePressure, validatedAsyncState, type Promotion } from "./hybrid-promotion";
import {
  computeGuestTexture2DFootprintBytes,
  computeGuestTexture3DFootprintBytes,
  computeGuestTextureCubeFootprintBytes,
  decodeGuestTexture3D,
  decodeGuestTextureCube,
  decodeGuestTextureSlice2D,
  getXenosTextureFormatInfo,
  isGuestIeeeFloatFormat,
  type TextureDecodeScratch,
} from "./xenos-texture";
import { computeXenosMipChain, maxWebGpuMipLevels, type XenosMipLevel } from "./xenos-mips";
import {
  ExactMemComparer,
  ExactU32Hasher,
  ParallelTexPrehasher,
  type ExactHashMode,
} from "./exact-hash";

const OP_SHADER = 1;
const OP_CONST_RUN = 2;
const OP_DRAW = 3;
const OP_RESOLVE = 4;
const OP_SWAP = 5;
const OP_MEM_SNAP = 6;
const OP_OCC_BEGIN = 7;
const OP_OCC_END = 8;
const OP_SLICE_END = 9;
const OCC_QUERY_CAP = 1024;
const OCC_PENDING_SENTINEL = 0xedfeffff;

const CANVAS_W = 1280;
const CANVAS_H = 720;

const CONSTS_BYTES = 512 * 16;
const CONST_BANK_BYTES = 4096;
const SYS_UNIFORM_BYTES = 1024;
const DRAW_UNIFORM_STRIDE = CONSTS_BYTES + SYS_UNIFORM_BYTES;

const WGSL_RESOLVE_BLIT =  `
struct BlitParams {
  uvRect: vec4<f32>,
  flags: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: BlitParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var srcSamp: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  let xy = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let uv = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0)
  );
  var o: VsOut;
  o.pos = vec4<f32>(xy[vid], 0.0, 1.0);
  o.uv = p.uvRect.xy + uv[vid] * p.uvRect.zw;
  return o;
}

fn linear_to_pwl_c(v: f32) -> f32 {
  let x = clamp(v, 0.0, 1.0);
  if (x < 0.0625) { return x * 4.0; }
  if (x < 0.1875) { return 0.25 + (x - 0.0625) * 2.0; }
  if (x < 0.4375) { return 0.5 + (x - 0.1875); }
  return 0.75 + (x - 0.4375) / 2.25;
}

fn float_to_7e3_unorm(val: f32) -> f32 {
  let v = clamp(select(0.0, val, val > 0.0), 0.0, 31.875);
  var code: f32 = 0.0;
  if (v < 0.25) {
    code = floor(v * 512.0 + 0.5);
  } else {
    let eu = floor(log2(v));
    let e = clamp(eu + 3.0, 1.0, 7.0);
    let m = floor((v * exp2(-eu) - 1.0) * 128.0 + 0.5);
    code = min(e * 128.0 + m, 1023.0);
  }
  return code / 1023.0;
}

@fragment fn fs_main(inp: VsOut) -> @location(0) vec4<f32> {
  var c = textureSampleLevel(srcTex, srcSamp, inp.uv, 0.0);
  c = c * p.flags.x;
  if (p.flags.y > 0.5) {
    c = vec4<f32>(c.bgr, c.a);
  }
  if (p.flags.z > 0.5) {
    c = vec4<f32>(linear_to_pwl_c(c.r), linear_to_pwl_c(c.g), linear_to_pwl_c(c.b), c.a);
  }
  if (p.flags.w > 1.5) {
    c = vec4<f32>(float_to_7e3_unorm(c.r), float_to_7e3_unorm(c.g), float_to_7e3_unorm(c.b), clamp(c.a, 0.0, 1.0));
  } else if (p.flags.w > 0.5) {
    c = clamp(c, vec4<f32>(0.0), vec4<f32>(1.0));
  }
  return c;
}
`;

const WGSL_RESOLVE_BLIT_MSAA =  `
struct BlitParams {
  uvRect: vec4<f32>,
  flags: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: BlitParams;
@group(0) @binding(1) var srcTex: texture_multisampled_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  let xy = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let uv = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0)
  );
  var o: VsOut;
  o.pos = vec4<f32>(xy[vid], 0.0, 1.0);
  o.uv = p.uvRect.xy + uv[vid] * p.uvRect.zw;
  return o;
}

fn linear_to_pwl_c(v: f32) -> f32 {
  let x = clamp(v, 0.0, 1.0);
  if (x < 0.0625) { return x * 4.0; }
  if (x < 0.1875) { return 0.25 + (x - 0.0625) * 2.0; }
  if (x < 0.4375) { return 0.5 + (x - 0.1875); }
  return 0.75 + (x - 0.4375) / 2.25;
}

fn float_to_7e3_unorm(val: f32) -> f32 {
  let v = clamp(select(0.0, val, val > 0.0), 0.0, 31.875);
  var code: f32 = 0.0;
  if (v < 0.25) {
    code = floor(v * 512.0 + 0.5);
  } else {
    let eu = floor(log2(v));
    let e = clamp(eu + 3.0, 1.0, 7.0);
    let m = floor((v * exp2(-eu) - 1.0) * 128.0 + 0.5);
    code = min(e * 128.0 + m, 1023.0);
  }
  return code / 1023.0;
}

@fragment fn fs_main(inp: VsOut) -> @location(0) vec4<f32> {
  let dims = vec2<f32>(textureDimensions(srcTex));
  let maxC = vec2<i32>(max(i32(dims.x) - 1, 0), max(i32(dims.y) - 1, 0));
  let coord = clamp(vec2<i32>(inp.uv * dims), vec2<i32>(0), maxC);
  var c = 0.25 * (
    textureLoad(srcTex, coord, 0) +
    textureLoad(srcTex, coord, 1) +
    textureLoad(srcTex, coord, 2) +
    textureLoad(srcTex, coord, 3)
  );
  c = c * p.flags.x;
  if (p.flags.y > 0.5) {
    c = vec4<f32>(c.bgr, c.a);
  }
  if (p.flags.z > 0.5) {
    c = vec4<f32>(linear_to_pwl_c(c.r), linear_to_pwl_c(c.g), linear_to_pwl_c(c.b), c.a);
  }
  if (p.flags.w > 1.5) {
    c = vec4<f32>(float_to_7e3_unorm(c.r), float_to_7e3_unorm(c.g), float_to_7e3_unorm(c.b), clamp(c.a, 0.0, 1.0));
  } else if (p.flags.w > 0.5) {
    c = clamp(c, vec4<f32>(0.0), vec4<f32>(1.0));
  }
  return c;
}
`;

const WGSL_DEPTH_RESOLVE_BLIT =  `
struct DepthBlitParams {
  uvRect: vec4<f32>,
  dims: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: DepthBlitParams;
@group(0) @binding(1) var srcDepth: texture_depth_2d;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  let xy = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let uv = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0)
  );
  var o: VsOut;
  o.pos = vec4<f32>(xy[vid], 0.0, 1.0);
  o.uv = p.uvRect.xy + uv[vid] * p.uvRect.zw;
  return o;
}

@fragment fn fs_main(inp: VsOut) -> @location(0) vec4<f32> {
  let maxC = vec2<i32>(max(i32(p.dims.x) - 1, 0), max(i32(p.dims.y) - 1, 0));
  let coord = clamp(vec2<i32>(inp.uv * p.dims.xy), vec2<i32>(0), maxC);
  let d = textureLoad(srcDepth, coord, 0);
  return vec4<f32>(d, d, d, 1.0);
}
`;

const WGSL_DEPTH_RESOLVE_BLIT_MSAA =  `
struct DepthBlitParams {
  uvRect: vec4<f32>,
  dims: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: DepthBlitParams;
@group(0) @binding(1) var srcDepth: texture_depth_multisampled_2d;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  let xy = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let uv = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0)
  );
  var o: VsOut;
  o.pos = vec4<f32>(xy[vid], 0.0, 1.0);
  o.uv = p.uvRect.xy + uv[vid] * p.uvRect.zw;
  return o;
}

@fragment fn fs_main(inp: VsOut) -> @location(0) vec4<f32> {
  let maxC = vec2<i32>(max(i32(p.dims.x) - 1, 0), max(i32(p.dims.y) - 1, 0));
  let coord = clamp(vec2<i32>(inp.uv * p.dims.xy), vec2<i32>(0), maxC);
  let d = textureLoad(srcDepth, coord, 0);
  return vec4<f32>(d, d, d, 1.0);
}
`;

function colorFormatSupportsMsaa(fmt: GPUTextureFormat): boolean {
  return fmt !== "r32float" && fmt !== "rg32float";
}

interface EdramColorSurface {
  key: string;
  edramBase: number;
  width: number;
  height: number;
  format: GPUTextureFormat;
  sampleCount: number;
  tex: GPUTexture;
  view: GPUTextureView;
  pendingClear: GPUColor | null;
  lastUsedSwap: number;
  vramBytes: number;
}

interface EdramDepthSurface {
  key: string;
  edramBase: number;
  width: number;
  height: number;
  sampleCount: number;
  tex: GPUTexture;
  view: GPUTextureView;
  depthView: GPUTextureView;
  pendingClearDepth: number | null;
  pendingClearStencil: number | null;
  lastUsedSwap: number;
  vramBytes: number;
}

interface ResolvedTextureEntry {
  physAddr: number;
  width: number;
  height: number;
  format: GPUTextureFormat;
  rbSwapped: boolean;
  tex: GPUTexture;
  view: GPUTextureView;
  lastSwap: number;
  vramBytes: number;
  resolveGen?: number;
}

interface GuestTextureCacheEntry {
  key: string;
  physAddr: number;
  rawWidth: number;
  rawHeight: number;
  rawDepth: number;
  pitchTexels: number;
  tiled: boolean;
  xenosFmt: number;
  endian: number;
  kind: number;
  contentHash: number;
  contentHashHi?: number;
  width: number;
  height: number;
  format: GPUTextureFormat;
  tex: GPUTexture;
  view: GPUTextureView;
  lastUsedSwap: number;
  vramBytes: number;
  mipLevels?: number;
  estBytes?: number;
  tiledSnapBytes?: number;
  mipPhys?: number;
  mipSig?: number;
  mipsExtent?: number;
  prehashSlot?: number;
  prehashSwap?: number;
  prehashListedSwap?: number;
  prehashEvicted?: boolean;
}

interface RawShaderRecord {
  interpreted?: TranslatedXenosShader;
  extended?: boolean;
  isPixel: boolean;
  hashKey: string;
  ucode: Uint32Array;
  baseAnalysis: TranslatedXenosShader;
  variants: Map<number, { translated: TranslatedXenosShader; module: GPUShaderModule }>;
  lastVarKey?: number;
  lastVar?: { translated: TranslatedXenosShader; module: GPUShaderModule };
}

export interface GpuExecutorStats {
  hybrid?: HybridPromotion["stats"];
  framesPresented: number;
  framesCompleted: number;
  drawsExecuted: number;
  drawsSkipped: number;
  resolvesExecuted: number;
  resolvesSkipped: number;
  uniqueShaders: number;
  pipelinesCreated: number;
  shaderErrors: number;
  pipelineErrors: number;
  buffersCreated: number;
  buffersDestroyed: number;
  buffersLive: number;
  texturesCreated: number;
  texturesDestroyed: number;
  guestTexturesLive: number;
  resolvedTexturesLive: number;
  rtTexturesLive: number;
  estimatedVramBytes: number;
  guestTexturesUploaded: number;
  lastFrontPhys: number;
  adapterInfo: {
    vendor: string;
    architecture: string;
    device: string;
    description: string;
    isFallbackAdapter: boolean;
  } | null;
  hasBcCompression: boolean;
  timeGuestReadMsTotal: number;
  timeEncodeMsTotal: number;
  timeGpuDoneMsTotal: number;
  timeGpuDoneSamples: number;
  timeGpuDoneMsMax: number;
  timeGpuDoneMsWindowMax: number;
  timeBetweenCompletionsMsMax: number;
  timeFrameMsMax: number;
  timeTranslateMsTotal: number;
  timePipelineCreateMsTotal: number;
  timeP2VtxMsTotal: number;
  timeP2TexMsTotal: number;
  timeP2IdxMsTotal: number;
  timeP2PipeMsTotal: number;
  timePipelineWaitMsTotal: number;
  framesWaitingForPipelines: number;
  framesPipelineWaitTimedOut: number;
  pipeFallbackCreated: number;
  pipeIntroPrepared: number;
  pipeFallbackDraws: number;
  pipeFallbackMsTotal: number;
  pipeSlowCompiler: number;
  timePipelineWaitMsMax: number;
  drawsDeferredCompile: number;
  timeTexDecodeMsTotal: number;
  vtxUploadBytesTotal: number;
  pipeQueueLen: number;
  pipeInFlight: number;
  pipeLatUnder50Ms: number;
  pipeLatUnder200Ms: number;
  pipeLatUnder1000Ms: number;
  pipeLatUnder5000Ms: number;
  pipeLatOver5000Ms: number;
  pipeLatMaxMs: number;
  pipeLatMaxFrames: number;
  pipeCompiled: number;
  pipeCompileMsTotal: number;
  pipeCompileMsMax: number;
  pipeCompileUnder5Ms: number;
  pipeThrottledPumps: number;
  pipeNeededFramesMax: number;
  pipeWarmQueued: number;
  pipeWarmHits: number;
  pipeWarmReadyAtFirstUse: number;
  pipeWarmPendingAtFirstUse: number;
  pipeWarmFailedAtFirstUse: number;
  hasherMode: ExactHashMode;
  prehashWorkers: number;
  unsupportedOpcodeShaders: number;
  unsupportedOpcodes: string[];
  memexportShaders: number;
  rtFormatCounts: Record<string, number>;
  texFormatCounts: Record<string, number>;
  resolveFormatCounts: Record<string, number>;
  occQueriesResolved: number;
  occQueriesOccluded: number;
  occMidFrameSlices: number;
}

export function colorRtFormatToWebGpu(fmt: number): GPUTextureFormat {
  switch (fmt) {
    case 0:
    case 1:
      return "rgba8unorm";
    case 2:
    case 10:
      return "rgb10a2unorm";
    case 3:
    case 12:
    case 5:
    case 7:
      return "rgba16float";
    case 4:
    case 6:
      return "rg16float";
    case 14:
      return "r32float";
    case 15:
      return "rg32float";
    default:
      return "rgba16float";
  }
}

function colorRtFormatIdx(fmt: GPUTextureFormat): number {
  switch (fmt) {
    case "rgba8unorm": return 0;
    case "rgb10a2unorm": return 1;
    case "rgba16float": return 2;
    case "rg16float": return 3;
    case "r32float": return 4;
    case "rg32float": return 5;
    default: return 6;
  }
}

export function shouldEvictResolvedTexture(
  xenosFormat: number,
  fetchW: number,
  fetchH: number,
  resolvedW: number,
  resolvedH: number
): boolean {
  return copyDestFormatToWebGpu(xenosFormat) === null || fetchW > resolvedW || fetchH > resolvedH;
}

export function shouldUseColorAttachments(
  isDepthOnly: boolean,
  hasPs: boolean,
  rbColorMask: number,
  needDepth: boolean,
  sampleCount: number,
  rbColorControl: number
): boolean {
  if (isDepthOnly || !hasPs) return false;
  const wantAlphaToCoverage = sampleCount > 1 && (rbColorControl & 16) !== 0;
  return (rbColorMask & 0xffff) !== 0 || !needDepth || wantAlphaToCoverage;
}

export function colorExpBiasAppliesToAlpha(colorFmtNum: number): boolean {
  return !(colorFmtNum === 2 || colorFmtNum === 3 || colorFmtNum === 10 || colorFmtNum === 12);
}

export function isDepthAliasedColorClearDraw(
  isUnboundedClearRect: boolean,
  isDepthOnly: boolean,
  depthFmtNum: number,
  depthBase: number,
  colorBase: number,
  rbColorMask: number,
  hasPs: boolean
): boolean {
  return (
    isUnboundedClearRect &&
    isDepthOnly &&
    depthFmtNum === 0 &&
    depthBase === colorBase &&
    (rbColorMask & 0xf) !== 0 &&
    hasPs
  );
}

export function copyDestFormatToWebGpu(fmt: number): GPUTextureFormat | null {
  switch (fmt) {
    case 2:
    case 4:
    case 5:
    case 6:
    case 8:
    case 9:
    case 14:
    case 50:
      return "rgba8unorm";
    case 7:
    case 54:
      return "rgb10a2unorm";
    case 24:
    case 25:
    case 27:
    case 28:
    case 30:
    case 31:
      return "rg16float";
    case 26:
    case 29:
    case 32:
    case 52:
    case 55:
      return "rgba16float";
    case 22:
    case 23:
    case 36:
      return "r32float";
    case 37:
      return "rg32float";
    default:
      return null;
  }
}

export interface ResolveClassificationInput {
  copyCmd: number;
  copySrcSelect: number;
  hasArea: boolean;
  destPhys: number;
  colorClearEn: boolean;
  depthClearEn: boolean;
  hasCopyDestFormat: boolean;
}

export function classifyResolveOp(input: ResolveClassificationInput): "copy" | "clear" | "skip" {
  const hasValidClear = (input.colorClearEn && input.copySrcSelect < 4) || input.depthClearEn;
  if (input.copyCmd === 2) {
    return hasValidClear ? "clear" : "skip";
  }
  if (input.copyCmd === 0 || input.copyCmd === 1) {
    if (
      input.copySrcSelect <= 4 &&
      input.hasArea &&
      input.destPhys !== 0 &&
      (input.copySrcSelect === 4 || input.hasCopyDestFormat)
    ) {
      return "copy";
    }
    if (!input.hasArea && hasValidClear) {
      return "clear";
    }
    return "skip";
  }
  return "skip";
}

function mapBlendFactor(f: number): GPUBlendFactor {
  switch (f) {
    case 0: return "zero";
    case 1: return "one";
    case 4: return "src";
    case 5: return "one-minus-src";
    case 6: return "src-alpha";
    case 7: return "one-minus-src-alpha";
    case 8: return "dst";
    case 9: return "one-minus-dst";
    case 10: return "dst-alpha";
    case 11: return "one-minus-dst-alpha";
    case 12: return "constant";
    case 13: return "one-minus-constant";
    case 14: return "constant";
    case 15: return "one-minus-constant";
    case 16: return "src-alpha-saturated";
    default: return "one";
  }
}

function mapBlendOp(op: number): GPUBlendOperation {
  switch (op) {
    case 0: return "add";
    case 1: return "subtract";
    case 2: return "min";
    case 3: return "max";
    case 4: return "reverse-subtract";
    default: return "add";
  }
}

function mapCompareFunc(fn: number): GPUCompareFunction {
  switch (fn & 7) {
    case 0: return "never";
    case 1: return "less";
    case 2: return "equal";
    case 3: return "less-equal";
    case 4: return "greater";
    case 5: return "not-equal";
    case 6: return "greater-equal";
    default: return "always";
  }
}

function mapStencilOp(op: number): GPUStencilOperation {
  switch (op & 7) {
    case 0: return "keep";
    case 1: return "zero";
    case 2: return "replace";
    case 3: return "increment-clamp";
    case 4: return "decrement-clamp";
    case 5: return "invert";
    case 6: return "increment-wrap";
    case 7: return "decrement-wrap";
    default: return "keep";
  }
}

function mapClampMode(m: number): GPUAddressMode {
  switch (m & 7) {
    case 0: return "repeat";
    case 1: return "mirror-repeat";
    default: return "clamp-to-edge";
  }
}

function unpackClearColor(colorFmt: number, hi: number, _lo: number): GPUColor {
  if (colorFmt === 0 || colorFmt === 1) {
    return {
      r: (hi & 0xff) / 255,
      g: ((hi >>> 8) & 0xff) / 255,
      b: ((hi >>> 16) & 0xff) / 255,
      a: ((hi >>> 24) & 0xff) / 255,
    };
  }
  if (colorFmt === 2 || colorFmt === 10) {
    return {
      r: (hi & 0x3ff) / 1023,
      g: ((hi >>> 10) & 0x3ff) / 1023,
      b: ((hi >>> 20) & 0x3ff) / 1023,
      a: ((hi >>> 30) & 0x3) / 3,
    };
  }
  return { r: 0, g: 0, b: 0, a: 1 };
}

function signExtend6(v: number): number {
  const x = v & 0x3f;
  return x >= 32 ? x - 64 : x;
}

function signExtend15(v: number): number {
  const x = v & 0x7fff;
  return x >= 0x4000 ? x - 0x8000 : x;
}

function decodeClearDepth(rbDepthClear: number, depthFmt: number): number {
  const d24 = (rbDepthClear >>> 8) & 0xffffff;
  if (depthFmt === 1) {
    const exp = (d24 >>> 20) & 0xf;
    const man = d24 & 0xfffff;
    const f =
      exp === 0 ? man * Math.pow(2, -34) : (1.0 + man * Math.pow(2, -20)) * Math.pow(2, exp - 15);
    return Math.min(1.0, Math.max(0.0, f));
  }
  return d24 / 16777215.0;
}

function isSingleChannelWebGpuFormat(fmt: GPUTextureFormat): boolean {
  return fmt === "r8unorm" || fmt === "bc4-r-unorm" || fmt === "r16float" || fmt === "r32float";
}

function isFloatWebGpuFormat(fmt: GPUTextureFormat): boolean {
  return (
    fmt === "r16float" ||
    fmt === "rg16float" ||
    fmt === "rgba16float" ||
    fmt === "r32float" ||
    fmt === "rg32float" ||
    fmt === "rgba32float"
  );
}

export function packTextureMeta0(
  signBits: number,
  swizzle: number,
  expAdj: number,
  webgpuFmt: GPUTextureFormat,
  guestFmt?: number
): number {
  let sb = signBits & 0xff;
  const isIeeeFloat = guestFmt !== undefined ? isGuestIeeeFloatFormat(guestFmt) : isFloatWebGpuFormat(webgpuFmt);
  if (isIeeeFloat && sb !== 0) {
    let clean = 0;
    for (let c = 0; c < 4; c++) {
      const s = (sb >>> (c * 2)) & 3;
      clean |= (s === 1 ? 0 : s) << (c * 2);
    }
    sb = clean;
  } else if (webgpuFmt === "rg8snorm" && sb !== 0) {
    let clean = sb;
    if ((clean & 3) === 1) clean &= ~3;
    if (((clean >>> 2) & 3) === 1) clean &= ~(3 << 2);
    sb = clean;
  }
  let sw = swizzle & 0xfff;
  if (isSingleChannelWebGpuFormat(webgpuFmt)) {
    let mapped = 0;
    for (let c = 0; c < 4; c++) {
      const sel = (sw >>> (c * 3)) & 7;
      mapped |= (sel <= 3 ? 0 : sel) << (c * 3);
    }
    sw = mapped;
  }
  return (sb | (sw << 8) | ((expAdj & 0x3f) << 20)) >>> 0;
}

function formatBytesPerPixel(fmt: GPUTextureFormat): number {
  if (fmt === "r8unorm") return 1;
  if (fmt === "rg8unorm" || fmt === "rg8snorm" || fmt === "r16float") return 2;
  if (fmt === "rgba16float" || fmt === "rg32float" || fmt === "depth32float-stencil8") return 8;
  if (fmt === "rgba32float") return 16;
  return 4;
}

export function estimateTextureVramBytes(
  width: number,
  height: number,
  depthOrLayers: number,
  format: GPUTextureFormat,
  mipLevels = 1,
  sampleCount = 1
): number {
  let baseBytes: number;
  if (format === "bc1-rgba-unorm" || format === "bc4-r-unorm") {
    baseBytes = Math.ceil(width / 4) * Math.ceil(height / 4) * 8;
  } else if (format === "bc2-rgba-unorm" || format === "bc3-rgba-unorm" || format === "bc5-rg-unorm") {
    baseBytes = Math.ceil(width / 4) * Math.ceil(height / 4) * 16;
  } else {
    baseBytes = width * height * formatBytesPerPixel(format);
  }
  const total = baseBytes * Math.max(1, depthOrLayers) * Math.max(1, sampleCount);
  return mipLevels > 1 ? Math.round(total * 1.3333) : total;
}

const EXP2_S6 = Float32Array.from({ length: 64 }, (_, i) => Math.pow(2, i >= 32 ? i - 64 : i));

const BITS_SCRATCH_U32 = new Uint32Array(1);
const BITS_SCRATCH_F32 = new Float32Array(BITS_SCRATCH_U32.buffer);
function bitsToF32(u: number): number {
  BITS_SCRATCH_U32[0] = u >>> 0;
  return BITS_SCRATCH_F32[0]!;
}

export interface PipeRecipe {
  key: string;
  vs: string;
  ps: string | null;
  primitive: GPURenderPipelineDescriptor["primitive"];
  targets: GPUColorTargetState[] | null;
  depthStencil: GPURenderPipelineDescriptor["depthStencil"] | null;
  multisample: GPURenderPipelineDescriptor["multisample"] | null;
  g1: GPUBindGroupLayoutEntry[] | null;
  g2: GPUBindGroupLayoutEntry[] | null;
  firstSwap?: number;
}

export function wgslHash(code: string): string {
  let a = 0x811c9dc5;
  let b = 5381;
  for (let i = 0; i < code.length; i++) {
    const c = code.charCodeAt(i);
    a = Math.imul(a ^ c, 0x01000193);
    b = (Math.imul(b, 33) + c) | 0;
  }
  return (a >>> 0).toString(16).padStart(8, "0") + ((b ^ code.length) >>> 0).toString(16).padStart(8, "0");
}

interface PipelineCompileJob {
  rec: PipelineRecord;
  desc: GPURenderPipelineDescriptor;
  resolve: () => void;
  t0: number;
  f0: number;
}

interface PipelineRecord {
  stateTiming?: { frame: number; ms: number; draws: number; state: string };
  interpreted?: boolean;
  promotion?: Promotion;
  upgraded?: boolean;
  pipeline: GPURenderPipeline | null;
  pending: Promise<void> | null;
  fallbackJob?: PipelineCompileJob;
  usingFallback?: boolean;
  failed: boolean;
  critical: boolean;
  hits: number;
  lastHitFrame: number;
  firstNeededFrame: number;
  neededFrames: number;
  frameHits: number;
  inQueue: boolean;
  waitDeadline: number;
  warm?: boolean;
  warmUsed?: boolean;
  g1Bgl: GPUBindGroupLayout | null;
  g1BglId: number;
  g2Bgl: GPUBindGroupLayout | null;
  g2BglId: number;
}

export interface PipelineCompileCandidate {
  readonly rec: {
    readonly critical: boolean;
    readonly lastHitFrame: number;
    readonly firstNeededFrame: number;
    readonly neededFrames: number;
    readonly frameHits: number;
  };
}

export function pickNextPipelineCompile(
  queue: readonly PipelineCompileCandidate[],
  currentFrame: number,
  pickCount = 0
): number {
  if (queue.length <= 1) return 0;
  const preferUniqueTier1 = (pickCount & 1) === 0;
  let bestIdx = 0;
  let bestTier = Infinity;
  let bestScore = -Infinity;
  let bestTie = Infinity;

  for (let i = 0; i < queue.length; i++) {
    const r = queue[i]!.rec;
    const isLive = r.lastHitFrame >= 0 && currentFrame - r.lastHitFrame <= 3;
    let tier: number;
    let score: number;
    let tie: number;
    if (isLive && r.critical) {
      tier = 0;
      score = 0;
      tie = r.firstNeededFrame >= 0 ? r.firstNeededFrame : i;
    } else if (isLive && preferUniqueTier1 && r.frameHits <= 4) {
      tier = 1;
      score = -(r.firstNeededFrame >= 0 ? r.firstNeededFrame : i);
      tie = r.frameHits * 1_000_000 + i;
    } else if (isLive) {
      tier = 2;
      score = r.neededFrames * 8 + Math.min(r.frameHits, 16);
      tie = r.firstNeededFrame >= 0 ? r.firstNeededFrame : i;
    } else {
      tier = 3;
      score = r.lastHitFrame >= 0 ? 1 : 0;
      tie = r.lastHitFrame >= 0 ? -r.lastHitFrame : i;
    }
    if (r.lastHitFrame !== currentFrame) tier += 4;
    if (
      tier < bestTier ||
      (tier === bestTier && (score > bestScore || (score === bestScore && tie < bestTie)))
    ) {
      bestTier = tier;
      bestScore = score;
      bestTie = tie;
      bestIdx = i;
    }
  }
  return bestIdx;
}

interface VtxEndBlock {
  startDw: number;
  endDw: number;
  dwords: number;
  gpuBaseDw: number;
  hash: number;
  pageHashes: Uint32Array | null;
  lastSwap: number;
  lastSnapByte: number;
  mutatedCount: number;
}

interface OccQueryEntry {
  memByteOff: number;
  slots: number[];
  hadSkippedDraw: boolean;
  ended: boolean;
}

interface OccReadbackSlot {
  resolveBuf: GPUBuffer;
  readbackBuf: GPUBuffer;
  inFlight: boolean;
}

interface RecordedDraw {
  vsRec: RawShaderRecord;
  psRec: RawShaderRecord;
  interpCount: number;
  sysUniformOff: number;
  vsConstOff: number;
  psConstOff: number;
  vtxBuf: GPUBuffer;
  idxBuf: GPUBuffer;
  colorSurfaces: EdramColorSurface[];
  depthSurface: EdramDepthSurface | null;
  pipeRec: PipelineRecord;
  texBindings: Array<{ view: GPUTextureView; sampler: GPUSampler }>;
  vsTexBindings: Array<{ view: GPUTextureView; sampler: GPUSampler }>;
  g1Bgl: GPUBindGroupLayout | null;
  g1BglId: number;
  g2Bgl: GPUBindGroupLayout | null;
  g2BglId: number;
  primType: number;
  numIndices: number;
  isIndexed: boolean;
  indexByteOffset: number;
  indexCount: number;
  indexFormat: GPUIndexFormat;
  vpX: number;
  vpY: number;
  vpW: number;
  vpH: number;
  scX: number;
  scY: number;
  scW: number;
  scH: number;
  blendR: number;
  blendG: number;
  blendB: number;
  blendA: number;
  stencilRef: number;
  occEntry: OccQueryEntry | null;
}

interface RecordedResolve {
  srcSurf: EdramColorSurface | null;
  srcDepthSurf: EdramDepthSurface | null;
  dstTex: ResolvedTextureEntry | null;
  dstX: number;
  dstY: number;
  dstW: number;
  dstH: number;
  isFullDst: boolean;
  uniformOff: number;
  clearColorSurf: EdramColorSurface | null;
  clearColorVal: GPUColor | null;
  clearDepthSurf: EdramDepthSurface | null;
  clearDepthVal: number;
  clearStencilVal: number;
}

type FrameOp =
  | { kind: "draw"; d: RecordedDraw }
  | { kind: "resolve"; r: RecordedResolve }
  | { kind: "cube_copy"; src: GPUTexture; dst: GPUTexture; layer: number; size: number }
  | { kind: "slice3d_copy"; src: GPUTexture; dst: GPUTexture; srcY: number; dstZ: number; w: number; h: number };

function sameColorSurfaces(a: EdramColorSurface[], b: EdramColorSurface[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function sameBindings(
  a: Array<{ view: GPUTextureView; sampler: GPUSampler }> | null,
  b: Array<{ view: GPUTextureView; sampler: GPUSampler }>
): boolean {
  if (!a || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i]!.view !== b[i]!.view || a[i]!.sampler !== b[i]!.sampler) return false;
  return true;
}

function normalizeBlendControl(bc: number, fmt: GPUTextureFormat | null): number {
  if (!fmt || fmt === "r32float" || fmt === "rg32float") return 0;
  const sRgb = bc & 0x1f;
  const oRgb = (bc >>> 5) & 7;
  const dRgb = (bc >>> 8) & 0x1f;
  const sA = (bc >>> 16) & 0x1f;
  const oA = (bc >>> 21) & 7;
  const dA = (bc >>> 24) & 0x1f;
  if (sRgb === 1 && dRgb === 0 && oRgb === 0 && sA === 1 && dA === 0 && oA === 0) return 0;
  return bc >>> 0;
}

export interface XenosDepthBias {
  depthBias: number;
  depthBiasSlopeScale: number;
}

export function computeXenosDepthBias(
  paSuScModeCntl: number,
  rbDepthInfo: number,
  frontScale: number,
  frontOffset: number,
  backScale: number,
  backOffset: number,
  isPolygonal: boolean
): XenosDepthBias {
  if (!isPolygonal) return { depthBias: 0, depthBiasSlopeScale: 0 };
  const polyFrontEn = ((paSuScModeCntl >>> 11) & 1) !== 0;
  const polyBackEn = ((paSuScModeCntl >>> 12) & 1) !== 0;
  if (!polyFrontEn && !polyBackEn) return { depthBias: 0, depthBiasSlopeScale: 0 };
  const cullFront = (paSuScModeCntl & 1) !== 0;
  const cullBack = ((paSuScModeCntl >>> 1) & 1) !== 0;
  let scale = 0;
  let offset = 0;
  if (polyFrontEn && !cullFront) {
    scale = frontScale;
    offset = frontOffset;
  }
  if (polyBackEn && !cullBack && scale === 0 && offset === 0) {
    scale = backScale;
    offset = backOffset;
  }
  if (!Number.isFinite(scale)) scale = 0;
  if (!Number.isFinite(offset)) offset = 0;
  const rawSlope = scale * (1 / 16);
  const depthBiasSlopeScale = rawSlope === 0 ? 0 : Math.round(rawSlope * 1024) / 1024;
  let depthBias = 0;
  if (offset !== 0) {
    const isFloat24 = ((rbDepthInfo >>> 16) & 1) === 1;
    const layers = Math.ceil(Math.abs(offset) * (isFloat24 ? 1 << 21 : (1 << 24) - 1));
    const ulps = isFloat24 ? layers * 8 : layers;
    const clamped = Math.min(16777216, ulps);
    depthBias = offset < 0 ? -clamped : clamped;
  }
  return { depthBias, depthBiasSlopeScale };
}

export function shouldCarryPartialResolve(
  isFullDst: boolean,
  prevLastSwap: number,
  curSwapIdx: number
): boolean {
  return !isFullDst && prevLastSwap !== curSwapIdx;
}

const CARRIED_FORMATS: GPUTextureFormat[] = ["rgba8unorm", "rgb10a2unorm", "rgba16float", "rg16float", "r32float", "rg32float"];

function appendCarriedTextures(
  base: ArrayBuffer,
  parts: Array<{ e: { physAddr: number; width: number; height: number; format: GPUTextureFormat; rbSwapped: boolean }; bpr: number; data: Uint8Array }>
): ArrayBuffer {
  const usable = parts.filter((p) => CARRIED_FORMATS.includes(p.e.format));
  let extra = 4;
  for (const p of usable) extra += 28 + ((p.data.byteLength + 3) & ~3);
  const out = new ArrayBuffer(base.byteLength + extra);
  const u8 = new Uint8Array(out);
  u8.set(new Uint8Array(base), 0);
  const u32 = new Uint32Array(out);
  u32[1] = 2;
  let dw = base.byteLength >>> 2;
  u32[dw++] = usable.length;
  for (const p of usable) {
    u32[dw++] = p.e.physAddr >>> 0;
    u32[dw++] = p.e.width;
    u32[dw++] = p.e.height;
    u32[dw++] = CARRIED_FORMATS.indexOf(p.e.format);
    u32[dw++] = p.e.rbSwapped ? 1 : 0;
    u32[dw++] = p.bpr;
    u32[dw++] = p.data.byteLength;
    u8.set(p.data, dw * 4);
    dw += (p.data.byteLength + 3) >>> 2;
  }
  return out;
}

export class WebGpuExecutor {
  private device!: GPUDevice;
  private canvasCtx: GPUCanvasContext | null = null;
  private presentTex!: GPUTexture;
  private presentView!: GPUTextureView;
  private presentFormat: GPUTextureFormat = "rgba8unorm";
  private depthFormat: GPUTextureFormat = "depth24plus-stencil8";
  private hasBc = false;
  private onLog: (msg: string) => void = (m) => console.warn(m);

  private regs = new Uint32Array(0x5200);
  private regsVs = this.regs.subarray(0x4000, 0x4400);
  private regsPs = this.regs.subarray(0x4400, 0x4800);
  private regsVsPrefix: Uint32Array[] = Array.from({ length: 17 }, (_, k) =>
    this.regs.subarray(0x4000, 0x4000 + k * 64)
  );
  private regsPsPrefix: Uint32Array[] = Array.from({ length: 17 }, (_, k) =>
    this.regs.subarray(0x4400, 0x4400 + k * 64)
  );
  private regsBools = this.regs.subarray(0x4900, 0x4908);
  private regsLoops = this.regs.subarray(0x4908, 0x4928);

  private vsShaders = new Map<string, RawShaderRecord>();
  private psShaders = new Map<string, RawShaderRecord>();
  private vsByLo = new Map<number, Map<number, RawShaderRecord>>();
  private psByLo = new Map<number, Map<number, RawShaderRecord>>();
  private pipelines = new Map<
    string,
    PipelineRecord
  >();
  private descriptorRecords = new Map<string, PipelineRecord>();
  private preparedStates = new Map<string, GPURenderPipeline>();
  private promotedStages = new Map<string, { vertex: GPUShaderModule; fragment?: GPUShaderModule }>();
  private descriptorKey(d: GPURenderPipelineDescriptor): string {
    return JSON.stringify([
      this.getGpuObjId(d.layout as GPUPipelineLayout),
      this.getGpuObjId(d.vertex.module),
      d.fragment ? this.getGpuObjId(d.fragment.module) : 0,
      d.primitive, d.fragment?.targets, d.depthStencil, d.multisample,
    ]);
  }
  private drawG0Bgl!: GPUBindGroupLayout;
  private texBglCache = new Map<string, GPUBindGroupLayout>();
  private pipeLayoutCache = new Map<string, GPUPipelineLayout>();
  private getOrCreateTexBgl(entries: GPUBindGroupLayoutEntry[]): GPUBindGroupLayout {
    let key = "";
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i]!;
      const dim = e.texture?.viewDimension ?? (e.sampler ? "S" : "?");
      key += `${e.binding}:${e.visibility}:${dim},`;
    }
    let bgl = this.texBglCache.get(key);
    if (!bgl) {
      bgl = this.device.createBindGroupLayout({ entries });
      this.texBglCache.set(key, bgl);
    }
    return bgl;
  }
  private getOrCreatePipelineLayout(bgls: GPUBindGroupLayout[]): GPUPipelineLayout {
    let key = "";
    for (let i = 0; i < bgls.length; i++) {
      key += (i ? "|" : "") + this.getGpuObjId(bgls[i]!);
    }
    let layout = this.pipeLayoutCache.get(key);
    if (!layout) {
      layout = this.device.createPipelineLayout({ bindGroupLayouts: bgls });
      this.pipeLayoutCache.set(key, layout);
    }
    return layout;
  }
  private texBindGroupCache = new Map<
    number,
    Array<{
      group: number;
      bglId: number;
      bindings: Array<{ view: GPUTextureView; sampler: GPUSampler }>;
      bg: GPUBindGroup;
    }>
  >();
  private texBindGroupCount = 0;
  private texBindGroupsByView = new WeakMap<GPUTextureView, Set<number>>();
  private g0DynOffs = new Uint32Array(3);
  private blendColorScratch = { r: 0, g: 0, b: 0, a: 0 };
  private blitBgCache = new Map<string, GPUBindGroup>();
  private depthBlitBgCache = new Map<string, GPUBindGroup>();
  private gpuObjIds = new WeakMap<object, number>();
  private nextGpuObjId = 1;
  private getGpuObjId(obj: object): number {
    let id = this.gpuObjIds.get(obj);
    if (id === undefined) {
      id = this.nextGpuObjId++;
      this.gpuObjIds.set(obj, id);
    }
    return id;
  }
  private registerTexBindGroupViews(hk: number, tbs: ReadonlyArray<{ view: GPUTextureView; sampler: GPUSampler }>): void {
    for (let i = 0; i < tbs.length; i++) {
      const v = tbs[i]!.view;
      let set = this.texBindGroupsByView.get(v);
      if (!set) {
        set = new Set<number>();
        this.texBindGroupsByView.set(v, set);
      }
      set.add(hk);
    }
  }
  private evictTexBindGroupsForView(view: GPUTextureView, checkBlits = true): void {
    const keys = this.texBindGroupsByView.get(view);
    if (keys) {
      for (const k of keys) {
        const bucket = this.texBindGroupCache.get(k);
        if (!bucket) continue;
        let write = 0;
        let removedPeers: GPUTextureView[] | null = null;
        for (let i = 0; i < bucket.length; i++) {
          const entry = bucket[i]!;
          let hit = false;
          for (let j = 0; j < entry.bindings.length; j++) {
            if (entry.bindings[j]!.view === view) {
              hit = true;
              break;
            }
          }
          if (hit) {
            this.texBindGroupCount--;
            for (let j = 0; j < entry.bindings.length; j++) {
              const peer = entry.bindings[j]!.view;
              if (peer !== view) {
                if (!removedPeers) removedPeers = [];
                removedPeers.push(peer);
              }
            }
          } else {
            bucket[write++] = entry;
          }
        }
        if (write === 0) {
          this.texBindGroupCache.delete(k);
          if (removedPeers) {
            for (let p = 0; p < removedPeers.length; p++) {
              const peer = removedPeers[p]!;
              const ps = this.texBindGroupsByView.get(peer);
              if (ps) {
                ps.delete(k);
                if (ps.size === 0) this.texBindGroupsByView.delete(peer);
              }
            }
          }
        } else {
          bucket.length = write;
          if (removedPeers) {
            for (let p = 0; p < removedPeers.length; p++) {
              const peer = removedPeers[p]!;
              let stillInBucket = false;
              for (let bi = 0; bi < write && !stillInBucket; bi++) {
                const bBindings = bucket[bi]!.bindings;
                for (let bj = 0; bj < bBindings.length; bj++) {
                  if (bBindings[bj]!.view === peer) {
                    stillInBucket = true;
                    break;
                  }
                }
              }
              if (!stillInBucket) {
                const ps = this.texBindGroupsByView.get(peer);
                if (ps) {
                  ps.delete(k);
                  if (ps.size === 0) this.texBindGroupsByView.delete(peer);
                }
              }
            }
          }
        }
      }
      this.texBindGroupsByView.delete(view);
    }
    if (!checkBlits) return;
    const id = this.gpuObjIds.get(view);
    if (id === undefined) return;
    const blitSuffix = `:${id}`;
    for (const k of this.blitBgCache.keys()) {
      if (k.endsWith(blitSuffix)) this.blitBgCache.delete(k);
    }
    for (const k of this.blitMsaaBgCache.keys()) {
      if (k.endsWith(blitSuffix)) this.blitMsaaBgCache.delete(k);
    }
    for (const k of this.depthBlitBgCache.keys()) {
      if (k.endsWith(blitSuffix)) this.depthBlitBgCache.delete(k);
    }
    for (const k of this.depthBlitMsaaBgCache.keys()) {
      if (k.endsWith(blitSuffix)) this.depthBlitMsaaBgCache.delete(k);
    }
  }
  private samplersByCode = new Map<number, GPUSampler>();
  private vfInfoScratch = new Uint32Array(96 * 4);
  private tfMetaScratch = new Uint32Array(32 * 4);
  private vtxStagingU32 = new Uint32Array(2 * 1024 * 1024);
  private idxStagingU32 = new Uint32Array(1 * 1024 * 1024);
  private idxRawScratchU32 = new Uint32Array(65536);
  private idxExpScratchU32 = new Uint32Array(65536);
  private vtxSnapRingStart = 13 * 1024 * 1024;
  private vtxSnapRingFlushed = 13 * 1024 * 1024;
  private idxSnapRingStart = 6656 * 1024;
  private idxSnapRingFlushed = 6656 * 1024;
  private batchRingUploadsActive = false;
  private snapRiskRangesScratch = new Set<number>();
  private snapRiskKeysScratch = new Set<number>();
  private snapIdxSliceByKey = new Map<
    number,
    Array<{
      numIndices: number;
      is32: boolean;
      ibSwap: number;
      indxOffset: number;
      primResetKey: number;
      primType: number;
      byteOffset: number;
      count: number;
      topology: GPUPrimitiveTopology;
    }>
  >();

  private static readonly VTX_CACHE_CAP_DWORDS = 16 * 1024 * 1024;
  private static readonly VTX_PERSISTENT_CAP_DWORDS = 13 * 1024 * 1024;
  private static readonly VTX_SNAP_SLOT_DWORDS = 1 * 1024 * 1024;
  private static readonly IDX_CACHE_CAP_DWORDS = 8 * 1024 * 1024;
  private static readonly IDX_PERSISTENT_CAP_DWORDS = 6656 * 1024;
  private static readonly IDX_SNAP_SLOT_DWORDS = 512 * 1024;
  private static readonly EMPTY_TEX_BINDINGS: Array<{ view: GPUTextureView; sampler: GPUSampler }> = [];
  private static readonly EMPTY_COLOR_SURFACES: EdramColorSurface[] = [];
  private vtxSnapRingStagingU32 = new Uint32Array(WebGpuExecutor.VTX_SNAP_SLOT_DWORDS);
  private idxSnapRingStagingU32 = new Uint32Array(WebGpuExecutor.IDX_SNAP_SLOT_DWORDS);
  private vtxCacheCapDwords = WebGpuExecutor.VTX_CACHE_CAP_DWORDS;
  private vtxPersistCapDwords = WebGpuExecutor.VTX_PERSISTENT_CAP_DWORDS;
  private vtxCacheBuf: GPUBuffer | null = null;
  private vtxCacheCursor = 4;
  private vtxSnapRingCursor = 13 * 1024 * 1024;
  private vtxSnapRingEnd = 14 * 1024 * 1024;
  private curFrameMaxSnapDw = 0;
  private idxSnapRingCursor = 6656 * 1024;
  private idxSnapRingEnd = (6656 + 512) * 1024;
  private vtxCache = new Map<
    number,
    {
      baseDw: number;
      hash: number;
      lastSwap: number;
      dwords: number;
      next?: { baseDw: number; hash: number; lastSwap: number; dwords: number; next?: unknown };
    }
  >();
  private vtxByEnd = new Map<number, VtxEndBlock>();
  private dirtyPageRunsScratch: number[] = [];
  private exactHasher = new ExactU32Hasher();
  private vtxMemComparer = new ExactMemComparer();
  private guestWasmMem: WebAssembly.Memory | null = null;
  private vtxShadowMem: WebAssembly.Memory | null = null;
  private vtxShadowU32: Uint32Array | null = null;
  private texPrehasher = new ParallelTexPrehasher();
  private lastFramePrehashList: GuestTextureCacheEntry[] = [];
  private curFramePrehashList: GuestTextureCacheEntry[] = [];
  private snapRangeList: Array<{ phys: number; end: number; cmdByte: number }> = [];
  private snapPageMask = new Uint8Array(8192);
  private snapPageBuckets: Array<Array<{ phys: number; end: number; cmdByte: number }> | undefined> = new Array(8192);
  private snapDirtyPages: number[] = [];
  private curFrameTexSnapByKey = new Map<string, GuestTextureCacheEntry>();
  private curFrameTexSnapSlotCount = new Map<string, number>();
  private snapTexPool = new Map<string, GuestTextureCacheEntry>();
  private snapTexPoolVramBytes = 0;
  private texDecodeScratch: TextureDecodeScratch = { raw: new Uint8Array(0), out: new Uint8Array(0) };
  private deferredRawArena = new Uint8Array(0);
  private deferredRawCursor = 0;
  private lastPresentFrontView: GPUTextureView | null = null;
  private lastPresentFrontTex: GPUTexture | null = null;
  private lastPresentFrontRbSwap = false;
  private presentTexStale = true;
  private capturePresentUniformBuf: GPUBuffer | null = null;
  private static readonly PRESENT_RB_SWAP_U = new Float32Array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]);
  private static readonly PRESENT_NORMAL_U = new Float32Array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
  private snapVtxSliceByKey = new Map<number, { sliceDw: number; dwords: number }>();
  private snapRangeSliceByKey = new Map<number, { sliceDw: number; dwords: number }>();
  private prevSnapEndDws = new Set<number>();
  private curSnapEndDws = new Set<number>();
  private pipeCompilePickCount = 0;
  private idxCacheBuf: GPUBuffer | null = null;
  private idxCacheCursor = 4;
  private idxShadowMem: WebAssembly.Memory | null = null;
  private idxShadowU32: Uint32Array | null = null;
  private idxShadowCursor = 0;
  private idxMemComparer = new ExactMemComparer();
  private idxCache = new Map<
    number,
    Array<{
      numIndices: number;
      is32: boolean;
      ibSwap: number;
      indxOffset: number;
      primResetKey: number;
      primType: number;
      byteOffset: number;
      count: number;
      hash: number;
      hashHi: number;
      rawShadowDw: number;
      rawDwLen: number;
      lastSwap: number;
      lastSnapByte: number;
    }>
  >();
  private quadIdxCache = new Map<number, { byteOffset: number; count: number; hash: number; lastSwap: number }>();
  private uniformRing: Array<{ buf: GPUBuffer; size: number } | null> = new Array(16).fill(null);
  private pendingRetireBuffers = new Set<GPUBuffer>();
  private submitRingSeq = 0;
  private lastSnapRingSwapIdx = -1;
  private occQuerySet: EHGPUQuerySet | null = null;
  private occReadbackPool: OccReadbackSlot[] = [];
  private activeOccQuery: OccQueryEntry | null = null;
  private curSliceOccQueries: OccQueryEntry[] = [];
  private encodingOccQueries: OccQueryEntry[] = [];
  private encodingOccSlot: OccReadbackSlot | null = null;
  private occOwners = new Map<number, OccQueryEntry>();
  private pendingOccReadbacks = new Set<{
    memU32: Uint32Array;
    memI32: Int32Array | null;
    queries: OccQueryEntry[];
  }>();
  private curSliceMemU32: Uint32Array | null = null;
  private curSliceMemI32: Int32Array | null = null;
  private cachedOccMemBuf: ArrayBufferLike | null = null;
  private cachedOccMemI32: Int32Array | null = null;
  private disposed = false;
  private g0BgCache = new Map<string, GPUBindGroup>();
  private curFrameDrawCount = 0;

  private writeOccResult(
    memU32: Uint32Array,
    memI32: Int32Array | null,
    memByteOff: number,
    passed: boolean
  ): void {
    if (memByteOff === 0) return;
    const dw = memByteOff >>> 2;
    if (dw + 8 > memU32.length) return;
    if (memU32[dw + 4] !== OCC_PENDING_SENTINEL && memU32[dw + 2] !== OCC_PENDING_SENTINEL) return;
    const val = passed ? 1000 : 0;
    memU32[dw + 0] = val;
    memU32[dw + 1] = 0;
    memU32[dw + 6] = 0;
    memU32[dw + 7] = 0;
    if (memI32) {
      Atomics.store(memI32, dw + 2, 0);
      Atomics.store(memI32, dw + 3, 0);
      Atomics.store(memI32, dw + 5, 0);
      Atomics.store(memI32, dw + 4, val);
    } else {
      memU32[dw + 2] = 0;
      memU32[dw + 3] = 0;
      memU32[dw + 5] = 0;
      memU32[dw + 4] = val;
    }
  }

  private finishOccQuery(memU32: Uint32Array, memI32: Int32Array | null, q: OccQueryEntry, passed: boolean): void {
    if (this.occOwners.get(q.memByteOff) !== q) return;
    this.occOwners.delete(q.memByteOff);
    this.writeOccResult(memU32, memI32, q.memByteOff, passed);
  }

  public abandonOcclusionQueries(memU32: Uint32Array, cmdPtrBytes: number, cmdDwords: number): void {
    const memI32 = this.curSliceMemI32;
    for (const q of this.encodingOccQueries) this.finishOccQuery(memU32, memI32, q, true);
    for (const q of this.curSliceOccQueries) this.finishOccQuery(memU32, memI32, q, true);
    this.encodingOccQueries = [];
    this.curSliceOccQueries = [];
    this.activeOccQuery = null;
    if (this.encodingOccSlot) this.encodingOccSlot.inFlight = false;
    this.encodingOccSlot = null;
    let ptr = cmdPtrBytes >>> 2;
    const end = ptr + cmdDwords;
    while (ptr + 2 <= end) {
      const len = memU32[ptr + 1]!;
      if (len < 2 || ptr + len > end) break;
      if (memU32[ptr] === OP_OCC_END && len >= 3) this.writeOccResult(memU32, memI32, memU32[ptr + 2]! >>> 0, true);
      ptr += len;
    }
  }

  private acquireOccReadbackSlot(): OccReadbackSlot | null {
    for (let i = 0; i < this.occReadbackPool.length; i++) {
      const s = this.occReadbackPool[i]!;
      if (!s.inFlight) return s;
    }
    if (this.occReadbackPool.length >= 16) return null;
    const bytes = OCC_QUERY_CAP * 8;
    const resolveBuf = this.createTrackedBuffer({
      size: bytes,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const readbackBuf = this.createTrackedBuffer({
      size: bytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const slot: OccReadbackSlot = { resolveBuf, readbackBuf, inFlight: false };
    this.occReadbackPool.push(slot);
    return slot;
  }

  private ensureUniformSpace(needBytes: number): void {
    const needTotal = this.curUniformCursor + needBytes;
    if (needTotal <= this.uniformStagingBuf.byteLength) return;
    let nextSize = this.uniformStagingBuf.byteLength;
    while (nextSize < needTotal) nextSize *= 2;
    const nextBuf = new ArrayBuffer(nextSize);
    const nextU32 = new Uint32Array(nextBuf);
    if (this.curUniformCursor > 0) {
      nextU32.set(this.curUniformU32.subarray(0, this.curUniformCursor >>> 2), 0);
    }
    this.uniformStagingBuf = nextBuf;
    this.curUniformU32 = nextU32;
    this.curUniformF32 = new Float32Array(nextBuf);
  }

  private ensureIdxShadowU32(): Uint32Array {
    if (this.idxShadowU32) return this.idxShadowU32;
    const capDw = 4 * 1024 * 1024;
    const pages = Math.ceil((capDw * 4) / 65536);
    try {
      const mem = new WebAssembly.Memory({ initial: pages, maximum: pages });
      this.idxShadowMem = mem;
      this.idxShadowU32 = new Uint32Array(mem.buffer, 0, capDw);
      if (this.guestWasmMem) {
        this.idxMemComparer.attach(this.guestWasmMem, mem);
      }
    } catch {
      this.idxShadowMem = null;
      this.idxShadowU32 = new Uint32Array(capDw);
    }
    return this.idxShadowU32;
  }

  private ensureVtxShadowU32(): Uint32Array {
    const needDw = this.vtxPersistCapDwords;
    if (this.vtxShadowU32 && this.vtxShadowU32.length >= needDw) {
      return this.vtxShadowU32;
    }
    const pages = Math.ceil((needDw * 4) / 65536);
    try {
      const mem = new WebAssembly.Memory({ initial: pages, maximum: Math.max(pages, 4096) });
      this.vtxShadowMem = mem;
      this.vtxShadowU32 = new Uint32Array(mem.buffer, 0, needDw);
      if (this.guestWasmMem) {
        this.vtxMemComparer.attach(this.guestWasmMem, mem);
      }
    } catch {
      this.vtxShadowMem = null;
      this.vtxShadowU32 = new Uint32Array(needDw);
    }
    return this.vtxShadowU32;
  }

  public attachSharedWasmMemory(memory: WebAssembly.Memory): boolean {
    this.guestWasmMem = memory;
    const ok = this.exactHasher.attachSharedMemory(memory);
    this.stats.hasherMode = this.exactHasher.mode;
    if (this.vtxShadowMem) {
      this.vtxMemComparer.attach(memory, this.vtxShadowMem);
    }
    if (this.idxShadowMem) {
      this.idxMemComparer.attach(memory, this.idxShadowMem);
    }
    this.onLog(`[webgpu] exact VB/IB hasher mode=${this.exactHasher.mode}`);
    if (ok) {
      this.texPrehasher.attach(memory, 2, (n) => {
        this.stats.prehashWorkers = n;
        this.onLog(`[webgpu] parallel exact texture prehasher ready (workers=${n})`);
      });
    }
    return ok;
  }

  public maxGuestTextures = 2560;
  public maxGuestTextureVramBytes = 768 * 1024 * 1024;
  public maxSnapTexPoolEntries = 96;
  public maxSnapTexPoolVramBytes = 16 * 1024 * 1024;
  public maxResolvedTextures = 128;
  public maxResolvedCubes = 16;
  public maxColorSurfaces = 64;
  public maxDepthSurfaces = 32;

  private trackedTexVramBytes = 0;
  private trackedBufVramBytes = 0;
  private guestTextureVramBytes = 0;
  private evictedColorClearByKey = new Map<number, GPUColor>();
  private evictedDepthClearByKey = new Map<number, { depth: number; stencil: number }>();
  private trackedBufSizes = new WeakMap<GPUBuffer, number>();
  private destroyedGpuObjs = new WeakSet<object>();

  private syncResourceStats(): void {
    this.stats.buffersLive = Math.max(0, this.stats.buffersCreated - this.stats.buffersDestroyed);
    this.stats.guestTexturesLive = this.guestTextures.size + this.snapTexPool.size;
    this.stats.resolvedTexturesLive = this.resolvedTexPoolCount + this.resolvedCubes.size + this.resolved3d.size;
    this.stats.rtTexturesLive = this.colorSurfaces.size + this.depthSurfaces.size;
    this.stats.estimatedVramBytes = this.trackedTexVramBytes + this.trackedBufVramBytes;
  }

  private createTrackedBuffer(desc: GPUBufferDescriptor): GPUBuffer {
    const buf = this.device.createBuffer(desc);
    this.stats.buffersCreated++;
    const sz = Math.max(0, desc.size | 0);
    this.trackedBufSizes.set(buf, sz);
    this.trackedBufVramBytes += sz;
    this.stats.buffersLive = Math.max(0, this.stats.buffersCreated - this.stats.buffersDestroyed);
    this.stats.estimatedVramBytes = this.trackedTexVramBytes + this.trackedBufVramBytes;
    return buf;
  }

  private destroyTrackedBuffer(buf: GPUBuffer | null | undefined): void {
    if (!buf || this.destroyedGpuObjs.has(buf)) return;
    this.destroyedGpuObjs.add(buf);
    if (typeof buf.destroy === "function") buf.destroy();
    this.stats.buffersDestroyed++;
    const sz = this.trackedBufSizes.get(buf) ?? 0;
    this.trackedBufVramBytes = Math.max(0, this.trackedBufVramBytes - sz);
    this.stats.buffersLive = Math.max(0, this.stats.buffersCreated - this.stats.buffersDestroyed);
    this.stats.estimatedVramBytes = this.trackedTexVramBytes + this.trackedBufVramBytes;
  }

  private createTrackedTexture(desc: Parameters<GPUDevice["createTexture"]>[0], vramBytes: number): GPUTexture {
    const tex = this.device.createTexture(desc);
    this.stats.texturesCreated++;
    this.trackedTexVramBytes += Math.max(0, vramBytes);
    this.stats.estimatedVramBytes = this.trackedTexVramBytes + this.trackedBufVramBytes;
    return tex;
  }

  private destroyTrackedTexture(tex: GPUTexture | null | undefined, vramBytes: number): void {
    if (!tex || this.destroyedGpuObjs.has(tex)) return;
    this.destroyedGpuObjs.add(tex);
    if (typeof tex.destroy === "function") tex.destroy();
    this.stats.texturesDestroyed++;
    this.trackedTexVramBytes = Math.max(0, this.trackedTexVramBytes - Math.max(0, vramBytes));
    this.stats.estimatedVramBytes = this.trackedTexVramBytes + this.trackedBufVramBytes;
  }

  private retireTexture(tex: GPUTexture, vramBytes: number): void {
    if (tex === this.lastPresentFrontTex) {
      this.lastPresentFrontTex = null;
      this.lastPresentFrontView = null;
    }
    this.currentFrameRetireTextures.push({ tex, bytes: vramBytes });
  }

  private evictGuestTexturesIfNeeded(swapIdx: number): void {
    while (
      this.guestTextures.size > this.maxGuestTextures ||
      this.guestTextureVramBytes > this.maxGuestTextureVramBytes
    ) {
      let oldestEntry: GuestTextureCacheEntry | null = null;
      let oldestSwap = Infinity;
      for (const v of this.guestTextures.values()) {
        if (v.lastUsedSwap === swapIdx) continue;
        if (v.lastUsedSwap < oldestSwap) {
          oldestSwap = v.lastUsedSwap;
          oldestEntry = v;
        }
      }
      if (!oldestEntry) break;
      this.retireTexture(oldestEntry.tex, oldestEntry.vramBytes);
      this.deleteGuestTexture(oldestEntry);
      this.evictTexBindGroupsForView(oldestEntry.view, false);
    }
  }

  private evictSnapTexPoolIfNeeded(swapIdx: number): void {
    while (
      this.snapTexPool.size > this.maxSnapTexPoolEntries ||
      this.snapTexPoolVramBytes > this.maxSnapTexPoolVramBytes
    ) {
      let oldestKey: string | null = null;
      let oldestEntry: GuestTextureCacheEntry | null = null;
      let oldestSwap = Infinity;
      for (const [k, v] of this.snapTexPool) {
        if (v.lastUsedSwap === swapIdx) continue;
        if (v.lastUsedSwap < oldestSwap) {
          oldestSwap = v.lastUsedSwap;
          oldestKey = k;
          oldestEntry = v;
        }
      }
      if (!oldestEntry || oldestKey === null) break;
      this.snapTexPool.delete(oldestKey);
      this.snapTexPoolVramBytes = Math.max(0, this.snapTexPoolVramBytes - Math.max(0, oldestEntry.vramBytes));
      this.retireTexture(oldestEntry.tex, oldestEntry.vramBytes);
      this.evictTexBindGroupsForView(oldestEntry.view, false);
    }
  }

  private evictResolvedCubesIfNeeded(swapIdx: number): void {
    while (this.resolvedCubes.size > this.maxResolvedCubes) {
      let oldestKey: string | null = null;
      let oldestSwap = Infinity;
      for (const [k, c] of this.resolvedCubes) {
        if (c.lastUsedSwap === swapIdx) continue;
        if (c.lastUsedSwap < oldestSwap) {
          oldestSwap = c.lastUsedSwap;
          oldestKey = k;
        }
      }
      if (oldestKey === null) break;
      const old = this.resolvedCubes.get(oldestKey)!;
      this.resolvedCubes.delete(oldestKey);
      this.retireTexture(old.tex, old.vramBytes);
      this.evictTexBindGroupsForView(old.view);
    }
  }

  private evictResolved3dIfNeeded(swapIdx: number): void {
    while (this.resolved3d.size > this.maxResolvedCubes) {
      let oldestKey: string | null = null;
      let oldestSwap = Infinity;
      for (const [k, c] of this.resolved3d) {
        if (c.lastUsedSwap === swapIdx) continue;
        if (c.lastUsedSwap < oldestSwap) {
          oldestSwap = c.lastUsedSwap;
          oldestKey = k;
        }
      }
      if (oldestKey === null) break;
      const old = this.resolved3d.get(oldestKey)!;
      this.resolved3d.delete(oldestKey);
      this.retireTexture(old.tex, old.vramBytes);
      this.evictTexBindGroupsForView(old.view);
    }
  }

  private evictColorSurfacesIfNeeded(swapIdx: number): void {
    while (this.colorSurfaces.size > this.maxColorSurfaces) {
      let oldestKey = -1;
      let oldestSwap = Infinity;
      for (const [k, s] of this.colorSurfaces) {
        if (s.lastUsedSwap === swapIdx) continue;
        if (s.pendingClear === null) continue;
        if (s.lastUsedSwap < oldestSwap) {
          oldestSwap = s.lastUsedSwap;
          oldestKey = k;
        }
      }
      if (oldestKey === -1) break;
      const old = this.colorSurfaces.get(oldestKey)!;
      if (old.pendingClear) {
        const c = old.pendingClear as { r?: number; g?: number; b?: number; a?: number };
        const isDefault = (c.r ?? 0) === 0 && (c.g ?? 0) === 0 && (c.b ?? 0) === 0 && (c.a ?? 0) === 0;
        if (isDefault) this.evictedColorClearByKey.delete(oldestKey);
        else this.evictedColorClearByKey.set(oldestKey, old.pendingClear);
      }
      this.colorSurfaces.delete(oldestKey);
      if (this.lastColorSurf === old) {
        this.lastColorSurfKey = -1;
        this.lastColorSurf = null;
      }
      if (this.lastColorSurfByBase.get(old.edramBase)?.surf === old) {
        this.lastColorSurfByBase.delete(old.edramBase);
      }
      this.retireTexture(old.tex, old.vramBytes);
      this.evictTexBindGroupsForView(old.view);
    }
  }

  private evictDepthSurfacesIfNeeded(swapIdx: number): void {
    while (this.depthSurfaces.size > this.maxDepthSurfaces) {
      let oldestKey = -1;
      let oldestSwap = Infinity;
      for (const [k, s] of this.depthSurfaces) {
        if (s.lastUsedSwap === swapIdx) continue;
        if (s.pendingClearDepth === null || s.pendingClearStencil === null) continue;
        if (s.lastUsedSwap < oldestSwap) {
          oldestSwap = s.lastUsedSwap;
          oldestKey = k;
        }
      }
      if (oldestKey === -1) break;
      const old = this.depthSurfaces.get(oldestKey)!;
      if (old.pendingClearDepth !== null && old.pendingClearStencil !== null) {
        const isDefault = old.pendingClearDepth === 1.0 && old.pendingClearStencil === 0;
        if (isDefault) {
          this.evictedDepthClearByKey.delete(oldestKey);
        } else {
          this.evictedDepthClearByKey.set(oldestKey, {
            depth: old.pendingClearDepth,
            stencil: old.pendingClearStencil,
          });
        }
      }
      this.depthSurfaces.delete(oldestKey);
      if (this.lastDepthSurf === old) {
        this.lastDepthSurfKey = -1;
        this.lastDepthSurf = null;
      }
      this.retireTexture(old.tex, old.vramBytes);
      this.evictTexBindGroupsForView(old.view);
      this.evictTexBindGroupsForView(old.depthView);
    }
  }

  private flushVtxSnapRing(): void {
    if (!this.benchLegacy && this.vtxCacheBuf && this.vtxSnapRingCursor > this.vtxSnapRingFlushed) {
      const lenDw = this.vtxSnapRingCursor - this.vtxSnapRingFlushed;
      const stagingOffDw = this.vtxSnapRingFlushed - this.vtxSnapRingStart;
      this.device.queue.writeBuffer(
        this.vtxCacheBuf,
        this.vtxSnapRingFlushed * 4,
        this.vtxSnapRingStagingU32.buffer,
        stagingOffDw * 4,
        lenDw * 4
      );
      this.vtxSnapRingFlushed = this.vtxSnapRingCursor;
    }
  }

  private flushIdxSnapRing(): void {
    if (!this.benchLegacy && this.idxCacheBuf && this.idxSnapRingCursor > this.idxSnapRingFlushed) {
      const lenDw = this.idxSnapRingCursor - this.idxSnapRingFlushed;
      const stagingOffDw = this.idxSnapRingFlushed - this.idxSnapRingStart;
      this.device.queue.writeBuffer(
        this.idxCacheBuf,
        this.idxSnapRingFlushed * 4,
        this.idxSnapRingStagingU32.buffer,
        stagingOffDw * 4,
        lenDw * 4
      );
      this.idxSnapRingFlushed = this.idxSnapRingCursor;
    }
  }

  public dispose(): void {
    this.disposed = true;
    for (const pending of this.pendingOccReadbacks) {
      for (let i = 0; i < pending.queries.length; i++) {
        this.finishOccQuery(pending.memU32, pending.memI32, pending.queries[i]!, true);
      }
    }
    this.pendingOccReadbacks.clear();
    if (this.curSliceMemU32) {
      for (let i = 0; i < this.curSliceOccQueries.length; i++) {
        this.finishOccQuery(this.curSliceMemU32, this.curSliceMemI32, this.curSliceOccQueries[i]!, true);
      }
    }
    this.curSliceOccQueries = [];
    this.occOwners.clear();
    this.activeOccQuery = null;
    this.curSliceMemU32 = null;
    this.curSliceMemI32 = null;
    this.cachedOccMemBuf = null;
    this.cachedOccMemI32 = null;
    if (this.occQuerySet) {
      if (typeof this.occQuerySet.destroy === "function") this.occQuerySet.destroy();
      this.occQuerySet = null;
    }
    for (let i = 0; i < this.occReadbackPool.length; i++) {
      const slot = this.occReadbackPool[i]!;
      this.destroyTrackedBuffer(slot.resolveBuf);
      this.destroyTrackedBuffer(slot.readbackBuf);
    }
    this.occReadbackPool.length = 0;
    this.lastSnapRingSwapIdx = -1;
    this.submitRingSeq = 0;

    this.hybrid?.dispose();
    this.promotedStages.clear();
    this.preparedStates.clear();
    this.interpreter?.buffer.destroy();
    this.texPrehasher.dispose();
    this.stats.prehashWorkers = 0;

    for (const batch of this.retireQueue) {
      for (const b of batch) this.destroyTrackedBuffer(b);
    }
    this.retireQueue.length = 0;
    for (const b of this.pendingRetireBuffers) this.destroyTrackedBuffer(b);
    this.pendingRetireBuffers.clear();
    for (const b of this.curFrameBuffers) this.destroyTrackedBuffer(b);
    this.curFrameBuffers.length = 0;
    if (this.vtxCacheBuf) {
      this.destroyTrackedBuffer(this.vtxCacheBuf);
      this.vtxCacheBuf = null;
    }
    if (this.idxCacheBuf) {
      this.destroyTrackedBuffer(this.idxCacheBuf);
      this.idxCacheBuf = null;
    }
    for (let i = 0; i < this.uniformRing.length; i++) {
      const slot = this.uniformRing[i];
      if (slot) {
        this.destroyTrackedBuffer(slot.buf);
        this.uniformRing[i] = null;
      }
    }
    if (this.roiReadBuf) {
      this.destroyTrackedBuffer(this.roiReadBuf);
      this.roiReadBuf = null;
      this.roiReadBufSize = 0;
    }

    for (const entry of this.pendingRetireTextures) {
      this.destroyTrackedTexture(entry.tex, entry.bytes);
    }
    this.pendingRetireTextures.clear();
    for (const entry of this.currentFrameRetireTextures) {
      this.destroyTrackedTexture(entry.tex, entry.bytes);
    }
    this.currentFrameRetireTextures = [];
    for (const batch of this.retireTexQueue) {
      for (const entry of batch) this.destroyTrackedTexture(entry.tex, entry.bytes);
    }
    this.retireTexQueue.length = 0;

    for (const v of this.guestTextures.values()) {
      this.destroyTrackedTexture(v.tex, v.vramBytes);
    }
    this.guestTextures.clear();
    this.guestTexturesByPhys.clear();
    this.guestTextureVramBytes = 0;
    for (const v of this.snapTexPool.values()) {
      this.destroyTrackedTexture(v.tex, v.vramBytes);
    }
    this.snapTexPool.clear();
    this.snapTexPoolVramBytes = 0;
    this.curFrameTexSnapByKey.clear();
    this.curFrameTexSnapSlotCount.clear();
    this.evictedColorClearByKey.clear();
    this.evictedDepthClearByKey.clear();

    for (const arr of this.resolvedTexPool.values()) {
      for (const e of arr) this.destroyTrackedTexture(e.tex, e.vramBytes);
    }
    this.resolvedTexPool.clear();
    this.resolvedTextures.clear();
    this.resolvedTexPoolCount = 0;

    for (const c of this.resolvedCubes.values()) {
      this.destroyTrackedTexture(c.tex, c.vramBytes);
    }
    this.resolvedCubes.clear();

    for (const c of this.resolved3d.values()) {
      this.destroyTrackedTexture(c.tex, c.vramBytes);
    }
    this.resolved3d.clear();

    for (const s of this.colorSurfaces.values()) {
      this.destroyTrackedTexture(s.tex, s.vramBytes);
    }
    this.colorSurfaces.clear();
    this.lastColorSurfKey = -1;
    this.lastColorSurf = null;
    this.lastColorSurfByBase.clear();

    for (const s of this.depthSurfaces.values()) {
      this.destroyTrackedTexture(s.tex, s.vramBytes);
    }
    this.depthSurfaces.clear();
    this.lastDepthSurfKey = -1;
    this.lastDepthSurf = null;

    if (this.capturePresentUniformBuf) {
      this.destroyTrackedBuffer(this.capturePresentUniformBuf);
      this.capturePresentUniformBuf = null;
    }
    this.lastPresentFrontView = null;
    this.lastPresentFrontTex = null;
    if (this.presentTex) this.destroyTrackedTexture(this.presentTex, CANVAS_W * CANVAS_H * 4);
    if (this.dummyTex2D) this.destroyTrackedTexture(this.dummyTex2D, 4);
    if (this.dummyTexCube) this.destroyTrackedTexture(this.dummyTexCube, 24);
    if (this.dummyTex3D) this.destroyTrackedTexture(this.dummyTex3D, 4);

    this.texBindGroupCache.clear();
    this.texBglCache.clear();
    this.pipeLayoutCache.clear();
    this.texBindGroupsByView = new WeakMap<GPUTextureView, Set<number>>();
    this.texBindGroupCount = 0;
    this.g0BgCache.clear();
    this.blitBgCache.clear();
    this.blitMsaaBgCache.clear();
    this.depthBlitBgCache.clear();
    this.depthBlitMsaaBgCache.clear();
    this.syncResourceStats();
  }

  private hashU32Fast(u32: Uint32Array, baseDw: number, countDw: number): number {
    let h = (0x811c9dc5 ^ countDw) | 0;
    const end = Math.min(u32.length, baseDw + countDw);
    if (end <= baseDw) return 0;
    for (let i = baseDw; i < end; i++) {
      h = Math.imul(h ^ u32[i]!, 0x01000193);
      h ^= h >>> 13;
    }
    return h >>> 0;
  }
  private blitPipelines = new Map<string, GPURenderPipeline>();
  private blitMsaaPipelines = new Map<string, GPURenderPipeline>();
  private blitModule!: GPUShaderModule;
  private blitMsaaModule!: GPUShaderModule;
  private blitBgl!: GPUBindGroupLayout;
  private blitMsaaBgl!: GPUBindGroupLayout;
  private blitSampler!: GPUSampler;
  private depthBlitPipelines = new Map<string, GPURenderPipeline>();
  private depthBlitMsaaPipelines = new Map<string, GPURenderPipeline>();
  private depthBlitModule!: GPUShaderModule;
  private depthBlitMsaaModule!: GPUShaderModule;
  private depthBlitBgl!: GPUBindGroupLayout;
  private depthBlitMsaaBgl!: GPUBindGroupLayout;
  private blitMsaaBgCache = new Map<string, GPUBindGroup>();
  private depthBlitMsaaBgCache = new Map<string, GPUBindGroup>();
  public maxConcurrentPipelineCompiles = 3;
  public pipeCompilePriority = true;
  public pipeAdaptive = true;
  public pipeCompileLowAudioFrames = 9216;
  public pipeCompileLowAudioCap = 1;
  public pipeCompileMenuCap = 6;
  public pipeCompileLiveExpressLanes = 2;
  public pipeCompileHighAudioFrames = 14336;
  public pipeCompileHighBaseCap = 4;
  public pipeCompileHighLiveCap = 7;
  private lastFrameDrawCount = 0;
  private audioRingHeader: Int32Array | null = null;
  public pipeRecipeSink: ((r: PipeRecipe, newShaders: Record<string, string>) => void) | null = null;
  private sentShaders = new Set<string>();

  private shaderModuleCache = new Map<string, { device: GPUDevice; module: GPUShaderModule }>();

  private getOrCreateShaderModule(code: string, hash?: string, logTag?: string): GPUShaderModule {
    const key = hash ?? wgslHash(code);
    const cached = this.shaderModuleCache.get(key);
    if (cached && cached.device === this.device) return cached.module;
    const module = this.device.createShaderModule({ code });
    if (typeof module.getCompilationInfo === "function") {
      module.getCompilationInfo().then((info) => {
        for (const m of info.messages) {
          if (m.type === "error") {
            this.stats.shaderErrors++;
            if (this.stats.shaderErrors <= 8) {
              this.onLog(
                `[webgpu] WGSL error in ${logTag ?? key} L${m.lineNum}:${m.linePos}: ${m.message}`
              );
            }
          }
        }
      });
    }
    this.shaderModuleCache.set(key, { device: this.device, module });
    return module;
  }

  private deferredWarmRecipes: PipeRecipe[] = [];
  private deferredWarmHead = 0;
  private deferredWarmShaders: Record<string, string> = {};
  private deferredWarmByKey = new Map<string, PipeRecipe>();

  private clearDeferredWarmStorage(): void {
    this.deferredWarmRecipes.length = 0;
    this.deferredWarmHead = 0;
    this.deferredWarmShaders = {};
    this.deferredWarmByKey.clear();
  }

  public warmPipelines(recipes: PipeRecipe[], shaders: Record<string, string>): number {
    if (this.exactPipelines) return 0;
    let added = 0;
    for (const r of recipes) {
      if (!r || typeof r.key !== "string" || this.pipelines.has(r.key) || this.deferredWarmByKey.has(r.key)) continue;
      if (typeof shaders[r.vs] !== "string" || (r.ps && typeof shaders[r.ps] !== "string")) continue;
      this.deferredWarmByKey.set(r.key, r);
      this.deferredWarmRecipes.push(r);
      this.deferredWarmShaders[r.vs] = shaders[r.vs]!;
      this.sentShaders.add(r.vs);
      if (r.ps) {
        this.deferredWarmShaders[r.ps] = shaders[r.ps]!;
        this.sentShaders.add(r.ps);
      }
      added++;
    }
    this.stats.pipeWarmQueued += added;
    this.pumpPipelineCompileQueue();
    return added;
  }

  public async preparePipelines(
    recipes: PipeRecipe[], shaders: Record<string, string>, progress: (ready: number) => void
  ): Promise<void> {
    const total = recipes.length;
    if (total === 0) return;
    const WINDOW = 32;
    const done = new Uint8Array(total);
    let completedHead = 0;
    let nextAdmit = 0;
    let failed = false;

    await new Promise<void>((resolve, reject) => {
      let watchdog: ReturnType<typeof setTimeout>;
      const fail = () => {
        if (failed) return;
        failed = true;
        clearTimeout(watchdog);
        reject(new Error("Cached graphics pipeline could not be prepared"));
      };
      watchdog = setTimeout(fail, 5000);
      const admit = () => {
        if (failed) return;
        while (nextAdmit < total && nextAdmit - completedHead < WINDOW) {
          const idx = nextAdmit++;
          const r = recipes[idx]!;
          if (r && typeof r.key === "string") {
            this.deferredWarmByKey.delete(r.key);
            if (typeof r.vs === "string") this.sentShaders.add(r.vs);
            if (typeof r.ps === "string") this.sentShaders.add(r.ps);
          }
          this.queueWarmPipelines([r], shaders);
          const rec = this.pipelines.get(r.key);
          if (!rec) { fail(); return; }
          const onFinish = () => {
            if (failed) return;
            if (!rec.pipeline) { fail(); return; }
            done[idx] = 1;
            let advanced = false;
            while (completedHead < total && done[completedHead] === 1) {
              completedHead++;
              advanced = true;
            }
            if (advanced) {
              clearTimeout(watchdog);
              progress(completedHead);
              if (completedHead < total) watchdog = setTimeout(fail, 5000);
            }
            if (completedHead === total) {
              resolve();
              return;
            }
            admit();
          };
          if (rec.pending) rec.pending.then(onFinish, fail);
          else onFinish();
        }
      };
      admit();
    });
  }

  private queueWarmPipelines(recipes: PipeRecipe[], shaders: Record<string, string>, pump = true): number {
    if (this.exactPipelines) return 0;
    const mod = (h: string): GPUShaderModule | null => {
      const code = shaders[h];
      if (typeof code !== "string") return null;
      return this.getOrCreateShaderModule(code, h);
    };
    let queued = 0;
    for (const r of recipes) {
      if (!r || typeof r.key !== "string" || this.pipelines.has(r.key)) continue;
      const vsMod = mod(r.vs);
      const psMod = r.ps ? mod(r.ps) : null;
      if (!vsMod || (r.ps && !psMod)) continue;
      const bgls: GPUBindGroupLayout[] = [this.drawG0Bgl];
      const g1Bgl = r.g1 ? this.getOrCreateTexBgl(r.g1) : null;
      if (g1Bgl) bgls.push(g1Bgl);
      const g2Bgl = r.g2 ? this.getOrCreateTexBgl(r.g2) : null;
      if (g2Bgl) bgls.push(g2Bgl);
      const desc: GPURenderPipelineDescriptor = {
        layout: this.getOrCreatePipelineLayout(bgls),
        vertex: { module: vsMod, entryPoint: "main" },
        primitive: r.primitive,
      };
      if (psMod && r.targets) desc.fragment = { module: psMod, entryPoint: "main", targets: r.targets };
      if (r.depthStencil) desc.depthStencil = r.depthStencil;
      if (r.multisample) desc.multisample = r.multisample;
      const isCritical = !r.depthStencil || r.key.includes("|R|");
      const rec: PipelineRecord = {
        pipeline: null,
        pending: null,
        failed: false,
        critical: isCritical,
        hits: 0,
        lastHitFrame: -1,
        firstNeededFrame: -1,
        neededFrames: 0,
        frameHits: 0,
        inQueue: true,
        waitDeadline: -1,
        warm: true,
        g1Bgl,
        g1BglId: g1Bgl ? this.getGpuObjId(g1Bgl) : 0,
        g2Bgl,
        g2BglId: g2Bgl ? this.getGpuObjId(g2Bgl) : 0,
      };
      this.enqueuePipeline(rec, desc, this.stats.framesPresented);
      this.pipelines.set(r.key, rec);
      this.descriptorRecords.set(this.descriptorKey(desc), rec);
      queued++;
    }
    if (pump) {
      this.stats.pipeWarmQueued += queued;
      this.pumpPipelineCompileQueue();
    }
    return queued;
  }
  public attachAudioRing(buf: SharedArrayBuffer, byteOffset: number): void {
    this.audioRingHeader = new Int32Array(buf, byteOffset, 4);
  }
  public pipeSlowLatencyMs = 1000;
  public simSerialCompileMs = 0;
  private pipeSlowEwmaMs = 0;
  private pipeSlowSamples = 0;
  private pipeSlowCompiler = false;
  private warmBackoffUntil = 0;
  private notePipeCompileForSerialDetect(ms: number, startInFlight: number): void {
    if (this.pipeSlowCompiler || startInFlight < 3) return;
    this.pipeSlowEwmaMs = this.pipeSlowSamples === 0 ? ms : this.pipeSlowEwmaMs * 0.8 + ms * 0.2;
    this.pipeSlowSamples++;
    if (this.pipeSlowSamples >= 8 && this.pipeSlowEwmaMs > this.pipeSlowLatencyMs) {
      this.pipeSlowCompiler = true;
      this.stats.pipeSlowCompiler = 1;
      this.onLog(`[webgpu] serialized pipeline compiler detected (avg ${Math.round(this.pipeSlowEwmaMs)} ms at >=3 in flight); limiting to 1 background + 1 live compile`);
    }
  }
  private compileCaps(): { baseCap: number; liveCap: number } {
    const caps = this.compileCapsRaw();
    if (caps.baseCap <= 0) return caps;
    if (this.pipeSlowCompiler) return { baseCap: 1, liveCap: Math.max(1, Math.min(caps.liveCap, 2)) };
    if (performance.now() < this.warmBackoffUntil) return { baseCap: 1, liveCap: caps.liveCap };
    return caps;
  }
  private compileCapsRaw(): { baseCap: number; liveCap: number } {
    const base = this.maxConcurrentPipelineCompiles;
    if (base <= 0) return { baseCap: 0, liveCap: 0 };
    const h = this.audioRingHeader;
    const audioRunning = !!(this.pipeAdaptive && h && Atomics.load(h, 3) !== 0);
    const buffered = audioRunning ? ((Atomics.load(h!, 0) - Atomics.load(h!, 1)) | 0) : 32768;

    if (audioRunning && buffered < this.pipeCompileLowAudioFrames) {
      this.stats.pipeThrottledPumps++;
      const low = Math.min(base, this.pipeCompileLowAudioCap);
      return { baseCap: low, liveCap: low };
    }

    if (this.frameNeedsPipelines && (!audioRunning || buffered >= 12288)) {
      return { baseCap: base, liveCap: Math.max(base, 8) };
    }

    if (this.waitingForCold && audioRunning) {
      const express = buffered >= 12288 ? this.pipeCompileLiveExpressLanes : 0;
      return { baseCap: base, liveCap: base + express };
    }

    if (audioRunning && this.pipeCompileQueue.length >= base) {
      return { baseCap: base, liveCap: base };
    }

    if (this.curSwapIdx >= 1 && this.curSwapIdx < 350 && this.lastFrameDrawCount >= 1 && this.lastFrameDrawCount <= 8) {
      const introBase = Math.min(base, 2);
      return { baseCap: introBase, liveCap: Math.max(base, 4) };
    }

    if (!this.traced3d && this.lastFrameDrawCount < 100) {
      if (!audioRunning) {
        const preAudioCap = Math.max(base, 8);
        return { baseCap: preAudioCap, liveCap: preAudioCap };
      }
      if (buffered >= 12288) {
        const menuCap = Math.max(base, this.pipeCompileMenuCap);
        return { baseCap: menuCap, liveCap: menuCap + 2 };
      }
    }

    if (!audioRunning || buffered >= this.pipeCompileHighAudioFrames) {
      const highBase = Math.max(base, this.pipeCompileHighBaseCap);
      const highLive = Math.max(highBase + this.pipeCompileLiveExpressLanes, this.pipeCompileHighLiveCap);
      return { baseCap: highBase, liveCap: highLive };
    }
    const express = buffered >= 10240 ? this.pipeCompileLiveExpressLanes : 0;
    return { baseCap: base, liveCap: base + express };
  }
  public enableMips = true;
  private pipeCompileInFlight = 0;
  private pipeLiveInFlight = 0;
  private frameNeedsPipelines = false;
  private frameWaitingLive = false;
  public pipeWaitBudgetMs = 45;
  private get unboundedReplay(): boolean {
    return this.exactPipelines ||
      (this.pipeWaitBudgetMs <= 0 && !this.waitForColdPipelines && !this.waitForWarmDemand);
  }
  public pipeExactFallback: boolean | "auto" = false;
  public static readonly liveWaitLimitMs = 350;
  public waitForWarmDemand = false;
  private demandDeadline = 0;
  public waitForColdPipelines = false;
  private waitingForCold = false;
  private readonly demandPending = new Set<Promise<void>>();
  private fallbackSubmission = 0;
  private nextIntroPrepMs = 0;
  private fallbackCandidate: PipelineRecord | null = null;
  public pipeWaitRefillPerMs = 0.04;
  private pipeWaitBankMs = 45;
  private pipeWaitBankT = -1;
  private curFrameWaitDeadline = 0;
  private expiredWaitThrough = 0;
  private pipeCompileQueue: PipelineCompileJob[] = [];
  private dummyTex2D!: GPUTexture;
  private dummyView2D!: GPUTextureView;
  private dummyTexCube!: GPUTexture;
  private dummyViewCube!: GPUTextureView;
  private dummyTex3D!: GPUTexture;
  private dummyView3D!: GPUTextureView;
  private dummySampler!: GPUSampler;

  private colorSurfaces = new Map<number, EdramColorSurface>();
  private depthSurfaces = new Map<number, EdramDepthSurface>();
  private lastColorSurfKey = -1;
  private lastColorSurf: EdramColorSurface | null = null;
  private lastColorSurfByBase = new Map<number, { surf: EdramColorSurface; colorFmtNum: number }>();
  private lastDepthSurfKey = -1;
  private lastDepthSurf: EdramDepthSurface | null = null;
  private resolvedTextures = new Map<number, ResolvedTextureEntry>();
  private resolvedTexPool = new Map<number, ResolvedTextureEntry[]>();
  private resolvedTexPoolCount = 0;
  private guestTextures = new Map<string, GuestTextureCacheEntry>();
  private guestTexturesByPhys = new Map<number, GuestTextureCacheEntry[]>();

  private curUniformU32 = new Uint32Array(0);
  private curUniformF32 = new Float32Array(0);
  private curUniformCursor = 0;
  private curVsConstDirty = true;
  private curPsConstDirty = true;
  private curVsConstCopiedBytes = 0;
  private curPsConstCopiedBytes = 0;
  private curVsConstRec: RawShaderRecord | null = null;
  private curPsConstRec: RawShaderRecord | null = null;
  private curVsConstOff = 0;
  private curPsConstOff = 0;
  private curOps: FrameOp[] = [];
  private curFrameBuffers: GPUBuffer[] = [];
  private curFramePending = new Set<Promise<void>>();
  private curFrontPhys = 0;
  private curSwapIdx = 0;
  private curTraceThisFrame = false;
  private curTraceDraws = 0;
  private curTraceResolves = 0;
  private vfDirtySlots: number[] = [];
  private tfDirtyPsCount = 0;
  private tfDirtyVsCount = 0;
  private stIdxIsIndexed = false;
  private stIdxByteOffset = 0;
  private stIdxCount = 0;
  private stIdxFormat: GPUIndexFormat = "uint32";
  private stIdxTopology: GPUPrimitiveTopology = "triangle-list";
  private lpVs: RawShaderRecord | undefined = undefined;
  private lpPs: RawShaderRecord | undefined = undefined;
  private lpRect = false;
  private lpInterp = -1;
  private lpMrtLen = -1;
  private lpFmt0: GPUTextureFormat | null = null;
  private lpFmt1: GPUTextureFormat | null = null;
  private lpFmt2: GPUTextureFormat | null = null;
  private lpFmt3: GPUTextureFormat | null = null;
  private lpHasDepth = false;
  private lpTopo: GPUPrimitiveTopology = "triangle-list";
  private lpStrip = "";
  private lpCull: GPUCullMode = "none";
  private lpFront: GPUFrontFace = "ccw";
  private lpB0 = -1;
  private lpB1 = -1;
  private lpB2 = -1;
  private lpB3 = -1;
  private lpCMask = -1;
  private lpZKey = -1;
  private lpStKey0 = -1;
  private lpStKey1 = -1;
  private lpSampleCount = -1;
  private lpAtc = false;
  private lpDepthBias = 0;
  private lpDepthBiasSlope = 0;
  private lpVsVte = -1;
  private lpPsSpec = -1;
  private lpRec: PipelineRecord | undefined = undefined;
  private pipesByVs = new Map<
    RawShaderRecord,
    Array<{
      psRec: RawShaderRecord | undefined;
      isRectList: boolean;
      interpCount: number;
      mrtLen: number;
      fmt0: GPUTextureFormat | null;
      fmt1: GPUTextureFormat | null;
      fmt2: GPUTextureFormat | null;
      fmt3: GPUTextureFormat | null;
      hasDepth: boolean;
      topology: GPUPrimitiveTopology;
      stripKey: string;
      cullMode: GPUCullMode;
      frontFace: GPUFrontFace;
      effB0: number;
      effB1: number;
      effB2: number;
      effB3: number;
      effColorMask: number;
      effZKey: number;
      effSt0: number;
      effSt1: number;
      sampleCount: number;
      alphaToCoverage: boolean;
      depthBias: number;
      depthBiasSlope: number;
      vsVteKey: number;
      psSpecKey: number;
      rec: PipelineRecord;
    }>
  >();

  private retireQueue: GPUBuffer[][] = [];
  private retireTexQueue: Array<Array<{ tex: GPUTexture; bytes: number }>> = [];
  private currentFrameRetireTextures: Array<{ tex: GPUTexture; bytes: number }> = [];
  private pendingRetireTextures = new Set<{ tex: GPUTexture; bytes: number }>();
  private resolvedCubes = new Map<
    string,
    { tex: GPUTexture; view: GPUTextureView; format: GPUTextureFormat; size: number; syncedSwap: number; lastUsedSwap: number; vramBytes: number }
  >();
  private pendingCubeCopies: Array<{ src: GPUTexture; dst: GPUTexture; layer: number; size: number }> = [];
  private resolved3d = new Map<
    string,
    { tex: GPUTexture; view: GPUTextureView; format: GPUTextureFormat; w: number; h: number; d: number; syncedGen: number; lastUsedSwap: number; vramBytes: number }
  >();
  private pending3dCopies: Array<{ src: GPUTexture; dst: GPUTexture; srcY: number; dstZ: number; w: number; h: number }> = [];
  private uniformStagingBuf = new ArrayBuffer(2 * 1024 * 1024);
  private traced3d = false;
  private loggedTex3d = 0;
  private loggedTexCube = 0;
  private memBaseOffset = 0xa0000000;
  private snapshotArmed = false;
  private snapshotRanges: Map<number, number> | null = null;
  private activeSnapSwapIdx = -1;
  private activeSnapPreRegs: Uint32Array | null = null;
  private activeSnapCmds: Uint32Array[] = [];
  private lastSnapshot: ArrayBuffer | null = null;
  private lastSnapshotPromise: Promise<ArrayBuffer> | null = null;
  private snapCarried: Map<number, ResolvedTextureEntry> | null = null;
  private noteCarried(e: ResolvedTextureEntry, swapIdx: number): void {
    if (this.snapCarried && e.lastSwap !== swapIdx && !this.snapCarried.has(e.physAddr)) {
      this.snapCarried.set(e.physAddr, e);
    }
  }

  public debugResolveTap:
    | ((
        encoder: ReturnType<GPUDevice["createCommandEncoder"]>,
        tex: GPUTexture,
        format: GPUTextureFormat,
        physAddr: number,
        x: number,
        y: number,
        w: number,
        h: number
      ) => void)
    | null = null;
  public debugDrawTap: ((info: Record<string, unknown>) => void) | null = null;
  public debugConstsFor: Set<string> | null = null;
  public debugSurfaceAfterDraw: Set<number> | null = null;
  public debugShaderOverride: Map<string, string> | null = null;
  public benchForceBothConstBanks = false;
  public benchLegacyVtxCache = false;
  public benchLegacy = false;
  public benchInterpreterFactory?: (device: GPUDevice) => NonNullable<XenosWgslOptions["replayInterpreter"]>;
  private interpreter?: XenosWgslOptions["replayInterpreter"];
  public benchUpgrade?: (build: () => GPURenderPipelineDescriptor, install: (p: GPURenderPipeline) => void) => void;
  public benchUpgradedDraws = 0;
  public benchHoldPromotions = false;
  private hybrid?: HybridPromotion;
  private depthRectReady = false;
  private seededVertices: GPUShaderModule[] = [];
  private seededFragments: GPUShaderModule[] = [];

  public enableHybrid() {
    if (this.device) throw new Error("Hybrid mode must be selected before GPU initialization");
    this.hybrid = new HybridPromotion();
    this.hybrid.maxPromoted = 220;
    this.stats.hybrid = this.hybrid.stats;
    this.benchInterpreterFactory = createInterpreter;
  }

  public async prepareInterpreter(extended: boolean, progress?: (ready: number, total: number) => void) {
    if (!this.interpreter) throw new Error("Interpreter is not initialized");
    const start = performance.now();
    const { vertices, fragments } = seedStages(this.interpreter, extended);
    this.seededVertices = vertices.map(s => this.getOrCreateShaderModule(s.wgsl));
    this.seededFragments = fragments.map(s => this.getOrCreateShaderModule(s.wgsl));
    const layout = (stage: TranslatedXenosShader | undefined, visibility: number) =>
      this.getOrCreateTexBgl((stage?.textureBindings ?? []).flatMap<GPUBindGroupLayoutEntry>(tb => [
        { binding: tb.bindIndex * 2, visibility, texture: { sampleType: "float",
          viewDimension: tb.dimension === 3 ? "cube" : tb.dimension === 2 ? "3d" : "2d" } },
        { binding: tb.bindIndex * 2 + 1, visibility, sampler: { type: "filtering" } },
      ]));
    let ready = 0;
    const seed = async (v: number, f?: number) => {
      const desc: GPURenderPipelineDescriptor = {
        layout: this.getOrCreatePipelineLayout([this.drawG0Bgl,
          layout(f === undefined ? undefined : fragments[f], GPUShaderStage.FRAGMENT),
          layout(vertices[v], GPUShaderStage.VERTEX)]),
        vertex: { module: this.seededVertices[v], entryPoint: "main" },
        fragment: f === undefined ? undefined : { module: this.seededFragments[f], entryPoint: "main",
          targets: f < 2 ? [] : [{ format: "rgba8unorm" }] },
        depthStencil: { format: this.depthFormat, depthWriteEnabled: true, depthCompare: "always" },
      };
      if (this.hybrid && f === 1) {
        desc.primitive = { topology: "triangle-list", cullMode: "back", frontFace: "ccw" };
        desc.depthStencil = { format: this.depthFormat, depthWriteEnabled: true,
          depthCompare: "less-equal", stencilReadMask: 0, stencilWriteMask: 0 };
        const pipeline = await validatedAsyncState(this.device, desc);
        this.preparedStates.set(this.descriptorKey(desc), pipeline);
      } else {
        await this.device.createRenderPipelineAsync(desc);
      }
      if (!this.hybrid || f !== 2) progress?.(++ready, 2 + fragments.length);
    };
    const pairs = extended ? [2, 1, 0, 3] : [0, 1, 0];
    await Promise.all([seed(0), seed(1), ...fragments.map((_, f) => seed(pairs[f], f))]);
    this.depthRectReady = true;
    if (this.hybrid && fragments.length > 2) {
      const blended = (format: GPUTextureFormat, writeMask: number, srcFactor: GPUBlendFactor,
        dstFactor: GPUBlendFactor): GPUColorTargetState => ({
        format, writeMask, blend: {
          color: { srcFactor, dstFactor, operation: "add" },
          alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
        },
      });
      const depth = { format: this.depthFormat, depthWriteEnabled: false,
        depthCompare: "greater-equal" as const, stencilReadMask: 0, stencilWriteMask: 0 };
      const additive = (["one", "src-alpha"] as const).flatMap(src =>
        [depth, undefined].map(depthStencil => ({
          target: blended("rgba16float", 15, src, "one"), depthStencil,
        })));
      const composite = (["rgba8unorm", "rgba16float"] as const).flatMap(format =>
        [7, 15].map(mask => ({
          target: blended(format, mask, "src-alpha", "one-minus-src-alpha"), depthStencil: undefined,
        })));
      const variants = [...additive, ...composite].flatMap(state => {
        const primitives: NonNullable<GPURenderPipelineDescriptor["primitive"]>[] = [
          { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
          state.depthStencil
            ? { topology: "triangle-list", cullMode: "back", frontFace: "cw" }
            : { topology: "triangle-strip", cullMode: "back", frontFace: "ccw" },
        ];
        return primitives.map(primitive => ({ ...state, primitive }));
      });
      const descriptor = (target: GPUColorTargetState, primitive: GPURenderPipelineDescriptor["primitive"],
        depthStencil?: GPURenderPipelineDescriptor["depthStencil"]): GPURenderPipelineDescriptor => ({
          layout: this.getOrCreatePipelineLayout([this.drawG0Bgl,
            layout(fragments[2], GPUShaderStage.FRAGMENT), layout(vertices[0], GPUShaderStage.VERTEX)]),
          vertex: { module: this.seededVertices[0], entryPoint: "main" },
          fragment: { module: this.seededFragments[2], entryPoint: "main", targets: [target] },
          primitive,
          depthStencil,
      });
      await Promise.all(variants.map(async ({ target, primitive, depthStencil }) => {
        const desc = descriptor(target, primitive, depthStencil);
        const pipeline = await validatedAsyncState(this.device, desc);
        this.preparedStates.set(this.descriptorKey(desc), pipeline);
      }));
      progress?.(++ready, 2 + fragments.length);
    }
    if (this.hybrid) this.hybrid.stats.preparedMs = performance.now() - start;
  }
  public debugTimestamps = false;
  public exactPipelines = false;
  public profilePhases = false;
  private tsQuery: EHGPUQuerySet | null = null;
  public lastPassTimes: Array<{ label: string; draws: number; ms: number }> | null = null;

  public armFrameSnapshot(): void {
    this.snapshotArmed = true;
    this.lastSnapshot = null;
    this.lastSnapshotPromise = null;
  }

  public hasPendingSnapshot(): boolean {
    return this.lastSnapshotPromise !== null || this.lastSnapshot !== null;
  }

  public async awaitLastSnapshot(): Promise<ArrayBuffer | null> {
    const p = this.lastSnapshotPromise;
    this.lastSnapshotPromise = null;
    if (p) {
      const buf = await p;
      this.lastSnapshot = null;
      return buf;
    }
    return this.takeLastSnapshot();
  }

  public takeLastSnapshot(): ArrayBuffer | null {
    const s = this.lastSnapshot;
    this.lastSnapshot = null;
    return s;
  }

  private touchSnapshotRange(physAddr: number, byteLen: number): void {
    if (!this.snapshotRanges || byteLen <= 0) return;
    const p = (physAddr & 0x1fffffff) >>> 0;
    const clampedLen = Math.min(byteLen, 0x20000000 - p);
    const prev = this.snapshotRanges.get(p) ?? 0;
    if (clampedLen > prev) this.snapshotRanges.set(p, clampedLen);
  }

  public stats: GpuExecutorStats = {
    framesPresented: 0,
    framesCompleted: 0,
    drawsExecuted: 0,
    drawsSkipped: 0,
    resolvesExecuted: 0,
    resolvesSkipped: 0,
    uniqueShaders: 0,
    pipelinesCreated: 0,
    shaderErrors: 0,
    pipelineErrors: 0,
    buffersCreated: 0,
    buffersDestroyed: 0,
    buffersLive: 0,
    texturesCreated: 0,
    texturesDestroyed: 0,
    guestTexturesLive: 0,
    resolvedTexturesLive: 0,
    rtTexturesLive: 0,
    estimatedVramBytes: 0,
    guestTexturesUploaded: 0,
    lastFrontPhys: 0,
    adapterInfo: null,
    hasBcCompression: false,
    timeGuestReadMsTotal: 0,
    timeEncodeMsTotal: 0,
    timeGpuDoneMsTotal: 0,
    timeGpuDoneSamples: 0,
    timeGpuDoneMsMax: 0,
    timeGpuDoneMsWindowMax: 0,
    timeBetweenCompletionsMsMax: 0,
    timeFrameMsMax: 0,
    timeTranslateMsTotal: 0,
    timePipelineCreateMsTotal: 0,
    timeP2VtxMsTotal: 0,
    timeP2TexMsTotal: 0,
    timeP2IdxMsTotal: 0,
    timeP2PipeMsTotal: 0,
    timePipelineWaitMsTotal: 0,
    framesWaitingForPipelines: 0,
    framesPipelineWaitTimedOut: 0,
    pipeFallbackCreated: 0,
    pipeIntroPrepared: 0,
    pipeFallbackDraws: 0,
    pipeFallbackMsTotal: 0,
    pipeSlowCompiler: 0,
    timePipelineWaitMsMax: 0,
    drawsDeferredCompile: 0,
    timeTexDecodeMsTotal: 0,
    vtxUploadBytesTotal: 0,
    pipeQueueLen: 0,
    pipeInFlight: 0,
    pipeLatUnder50Ms: 0,
    pipeLatUnder200Ms: 0,
    pipeLatUnder1000Ms: 0,
    pipeLatUnder5000Ms: 0,
    pipeLatOver5000Ms: 0,
    pipeLatMaxMs: 0,
    pipeLatMaxFrames: 0,
    pipeCompiled: 0,
    pipeCompileMsTotal: 0,
    pipeCompileMsMax: 0,
    pipeCompileUnder5Ms: 0,
    pipeThrottledPumps: 0,
    pipeNeededFramesMax: 0,
    pipeWarmQueued: 0,
    pipeWarmHits: 0,
    pipeWarmReadyAtFirstUse: 0,
    pipeWarmPendingAtFirstUse: 0,
    pipeWarmFailedAtFirstUse: 0,
    hasherMode: "js-4x",
    prehashWorkers: 0,
    unsupportedOpcodeShaders: 0,
    unsupportedOpcodes: [],
    memexportShaders: 0,
    rtFormatCounts: {},
    texFormatCounts: {},
    resolveFormatCounts: {},
    occQueriesResolved: 0,
    occQueriesOccluded: 0,
    occMidFrameSlices: 0,
  };
  private censusUnsupportedShaderKeys = new Set<string>();
  private censusUnsupportedOpcodeSet = new Set<string>();
  private censusMemexportShaderKeys = new Set<string>();

  private recordShaderCensus(hashKey: string, translated: TranslatedXenosShader): void {
    if (translated.usesMemexport && !this.censusMemexportShaderKeys.has(hashKey)) {
      this.censusMemexportShaderKeys.add(hashKey);
      this.stats.memexportShaders = this.censusMemexportShaderKeys.size;
    }
    if (translated.hasUnsupportedOpcode) {
      if (!this.censusUnsupportedShaderKeys.has(hashKey)) {
        this.censusUnsupportedShaderKeys.add(hashKey);
        this.stats.unsupportedOpcodeShaders = this.censusUnsupportedShaderKeys.size;
      }
      let added = false;
      for (const op of translated.unsupportedOpcodes) {
        if (!this.censusUnsupportedOpcodeSet.has(op)) {
          this.censusUnsupportedOpcodeSet.add(op);
          added = true;
        }
      }
      if (added) {
        this.stats.unsupportedOpcodes = [...this.censusUnsupportedOpcodeSet].sort();
      }
    }
  }
  private gpuDoneInFlight = 0;
  private readonly submittedFrames = new Set<Promise<void>>();

  public waitForFrameSlot(): Promise<void> | undefined {
    return this.submittedFrames.size >= 2 ? this.submittedFrames.values().next().value : undefined;
  }
  private lastCompletedAt = 0;
  private guestReadEnd = 0;
  private readonly completionTimes = new Float64Array(256);
  private readonly submitTimes = new Float64Array(256);
  public completionHistory(after: number): number[][] {
    const end = this.stats.framesCompleted;
    const events = [];
    for (let i = Math.max(0, end - this.completionTimes.length, after); i < end; i++) {
      const slot = i % this.completionTimes.length;
      events.push([i + 1, this.submitTimes[slot], this.completionTimes[slot]]);
    }
    return events;
  }
  private roiReadBuf: GPUBuffer | null = null;
  private roiReadBufSize = 0;
  private roiReadPending = false;
  private pendingRoiReq: {
    x: number;
    y: number;
    w: number;
    h: number;
    resolve: (res: { width: number; height: number; rgba: Uint8Array } | null) => void;
  } | null = null;

  async init(
    canvas: OffscreenCanvas | HTMLCanvasElement | null,
    onLog?: (msg: string) => void
  ): Promise<void> {
    if (onLog) this.onLog = onLog;
    if (!navigator.gpu) {
      throw new Error("WebGPU not available in this browser context");
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      throw new Error("Failed to acquire WebGPU adapter");
    }
    this.hasBc = adapter.features.has("texture-compression-bc");
    this.stats.hasBcCompression = this.hasBc;
    try {
      const ai = (adapter as unknown as {
        info?: { vendor?: string; architecture?: string; device?: string; description?: string };
        isFallbackAdapter?: boolean;
      });
      this.stats.adapterInfo = {
        vendor: String(ai.info?.vendor ?? ""),
        architecture: String(ai.info?.architecture ?? ""),
        device: String(ai.info?.device ?? ""),
        description: String(ai.info?.description ?? ""),
        isFallbackAdapter: Boolean(ai.isFallbackAdapter),
      };
    } catch {
      this.stats.adapterInfo = null;
    }
    const requiredFeatures: GPUFeatureName[] = [];
    if (this.hasBc) requiredFeatures.push("texture-compression-bc");
    if (adapter.features.has("depth32float-stencil8")) {
      requiredFeatures.push("depth32float-stencil8");
      this.depthFormat = "depth32float-stencil8";
    } else {
      this.depthFormat = "depth24plus-stencil8";
    }
    if (this.debugTimestamps && adapter.features.has("timestamp-query")) {
      requiredFeatures.push("timestamp-query");
    }
    if (!adapter.features.has("float32-filterable")) {
      throw new Error(
        "WebGPU adapter lacks required 'float32-filterable' feature for float32 texture bindings"
      );
    }
    requiredFeatures.push("float32-filterable");
    this.device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(
          128 * 1024 * 1024,
          adapter.limits.maxStorageBufferBindingSize
        ),
        maxBufferSize: Math.min(256 * 1024 * 1024, adapter.limits.maxBufferSize),
      },
    });
    if (this.simSerialCompileMs > 0) {
      const dev = this.device;
      const real = dev.createRenderPipelineAsync.bind(dev);
      const extraMs = this.simSerialCompileMs;
      let chain: Promise<unknown> = Promise.resolve();
      dev.createRenderPipelineAsync = (desc: GPURenderPipelineDescriptor) => {
        const job = chain.then(() => new Promise((r) => setTimeout(r, extraMs))).then(() => real(desc));
        chain = job.catch(() => undefined);
        return job;
      };
      this.onLog(`[webgpu] TEST: simulating serialized pipeline compiler (+${extraMs} ms each)`);
    }
    if (adapter.limits.maxStorageBufferBindingSize >= 112 * 1024 * 1024) {
      this.vtxCacheCapDwords = 28 * 1024 * 1024;
      this.vtxPersistCapDwords = 25 * 1024 * 1024;
      this.vtxSnapRingStart = this.vtxPersistCapDwords;
      this.vtxSnapRingFlushed = this.vtxPersistCapDwords;
      this.vtxSnapRingCursor = this.vtxPersistCapDwords;
      this.vtxSnapRingEnd = this.vtxPersistCapDwords + WebGpuExecutor.VTX_SNAP_SLOT_DWORDS;
    }

    if (requiredFeatures.includes("timestamp-query")) {
      this.tsQuery = this.device.createQuerySet({ type: "timestamp", count: 4096 });
    }
    if (typeof this.device.createQuerySet === "function") {
      this.occQuerySet = this.device.createQuerySet({ type: "occlusion", count: OCC_QUERY_CAP });
    }
    this.disposed = false;
    this.device.addEventListener("uncapturederror", (ev) => {
      this.stats.pipelineErrors++;
      if (this.stats.pipelineErrors <= 16) {
        this.onLog(`[webgpu] uncapturederror #${this.stats.pipelineErrors}: ${ev.error.message}`);
      }
    });

    if (canvas) {
      const ctx = canvas.getContext("webgpu") as GPUCanvasContext | null;
      if (ctx) {
        const fmt = navigator.gpu.getPreferredCanvasFormat();
        ctx.configure({
          device: this.device,
          format: fmt,
          alphaMode: "opaque",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        this.canvasCtx = ctx;
      }
    }

    this.presentFormat = "rgba8unorm";
    this.presentTex = this.createTrackedTexture({
      size: [CANVAS_W, CANVAS_H],
      format: this.presentFormat,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    }, CANVAS_W * CANVAS_H * 4);
    this.presentView = this.presentTex.createView();

    this.blitModule = this.device.createShaderModule({ code: WGSL_RESOLVE_BLIT });
    this.blitBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      ],
    });
    this.blitMsaaModule = this.device.createShaderModule({ code: WGSL_RESOLVE_BLIT_MSAA });
    this.blitMsaaBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float", multisampled: true } },
      ],
    });
    this.blitSampler = this.device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    this.depthBlitModule = this.device.createShaderModule({ code: WGSL_DEPTH_RESOLVE_BLIT });
    this.depthBlitBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
      ],
    });
    this.depthBlitMsaaModule = this.device.createShaderModule({ code: WGSL_DEPTH_RESOLVE_BLIT_MSAA });
    this.depthBlitMsaaBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth", multisampled: true } },
      ],
    });
    this.interpreter = this.benchInterpreterFactory?.(this.device);
    this.drawG0Bgl = this.device.createBindGroupLayout({
      entries: [
        ...(this.interpreter ? [{ binding: 4, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "read-only-storage" as const } }] : []),
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform", hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true } },
      ],
    });

    this.dummyTex2D = this.createTrackedTexture({
      size: [1, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }, 4);
    this.device.queue.writeTexture(
      { texture: this.dummyTex2D },
      new Uint8Array([0, 0, 0, 255]),
      { bytesPerRow: 4 },
      [1, 1]
    );
    this.dummyView2D = this.dummyTex2D.createView();

    this.dummyTexCube = this.createTrackedTexture({
      size: [1, 1, 6],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }, 24);
    this.dummyViewCube = this.dummyTexCube.createView({ dimension: "cube" });

    this.dummyTex3D = this.createTrackedTexture({
      size: [1, 1, 1],
      dimension: "3d",
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }, 4);
    this.dummyView3D = this.dummyTex3D.createView({ dimension: "3d" });

    this.dummySampler = this.device.createSampler({ magFilter: "linear", minFilter: "linear" });
  }

  private getBlitPipeline(targetFormat: GPUTextureFormat, sampleCount = 1): GPURenderPipeline {
    if (sampleCount > 1) {
      let p = this.blitMsaaPipelines.get(targetFormat);
      if (!p) {
        p = this.device.createRenderPipeline({
          layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.blitMsaaBgl] }),
          vertex: { module: this.blitMsaaModule, entryPoint: "vs_main" },
          fragment: {
            module: this.blitMsaaModule,
            entryPoint: "fs_main",
            targets: [{ format: targetFormat }],
          },
          primitive: { topology: "triangle-list" },
        });
        this.blitMsaaPipelines.set(targetFormat, p);
      }
      return p;
    }
    let p = this.blitPipelines.get(targetFormat);
    if (!p) {
      p = this.device.createRenderPipeline({
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.blitBgl] }),
        vertex: { module: this.blitModule, entryPoint: "vs_main" },
        fragment: {
          module: this.blitModule,
          entryPoint: "fs_main",
          targets: [{ format: targetFormat }],
        },
        primitive: { topology: "triangle-list" },
      });
      this.blitPipelines.set(targetFormat, p);
    }
    return p;
  }

  private getDepthBlitPipeline(targetFormat: GPUTextureFormat, sampleCount = 1): GPURenderPipeline {
    if (sampleCount > 1) {
      let p = this.depthBlitMsaaPipelines.get(targetFormat);
      if (!p) {
        p = this.device.createRenderPipeline({
          layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.depthBlitMsaaBgl] }),
          vertex: { module: this.depthBlitMsaaModule, entryPoint: "vs_main" },
          fragment: {
            module: this.depthBlitMsaaModule,
            entryPoint: "fs_main",
            targets: [{ format: targetFormat }],
          },
          primitive: { topology: "triangle-list" },
        });
        this.depthBlitMsaaPipelines.set(targetFormat, p);
      }
      return p;
    }
    let p = this.depthBlitPipelines.get(targetFormat);
    if (!p) {
      p = this.device.createRenderPipeline({
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.depthBlitBgl] }),
        vertex: { module: this.depthBlitModule, entryPoint: "vs_main" },
        fragment: {
          module: this.depthBlitModule,
          entryPoint: "fs_main",
          targets: [{ format: targetFormat }],
        },
        primitive: { topology: "triangle-list" },
      });
      this.depthBlitPipelines.set(targetFormat, p);
    }
    return p;
  }

  private getOrCreateColorSurface(
    edramBase: number,
    width: number,
    height: number,
    format: GPUTextureFormat,
    sampleCount = 1
  ): EdramColorSurface {
    const sc = sampleCount > 1 && colorFormatSupportsMsaa(format) ? 4 : 1;
    const numKey = (((edramBase * 4096 + width) * 4096 + height) * 8 + colorRtFormatIdx(format)) * 2 + (sc === 4 ? 1 : 0);
    if (numKey === this.lastColorSurfKey && this.lastColorSurf) {
      this.lastColorSurf.lastUsedSwap = this.curSwapIdx;
      return this.lastColorSurf;
    }
    let s = this.colorSurfaces.get(numKey);
    if (!s) {
      const vramBytes = estimateTextureVramBytes(width, height, 1, format, 1, sc);
      const tex = this.createTrackedTexture({
        size: [width, height],
        format,
        sampleCount: sc,
        usage:
          GPUTextureUsage.RENDER_ATTACHMENT |
          GPUTextureUsage.TEXTURE_BINDING |
          (sc === 1 ? GPUTextureUsage.COPY_SRC : 0),
      }, vramBytes);
      const savedClear = this.evictedColorClearByKey.get(numKey);
      if (savedClear) this.evictedColorClearByKey.delete(numKey);
      s = {
        key: `${edramBase}:${width}x${height}:${format}${sc > 1 ? ":ms4" : ""}`,
        edramBase,
        width,
        height,
        format,
        sampleCount: sc,
        tex,
        view: tex.createView(),
        pendingClear: savedClear ?? { r: 0, g: 0, b: 0, a: 1 },
        lastUsedSwap: this.curSwapIdx,
        vramBytes,
      };
      this.colorSurfaces.set(numKey, s);
      this.evictColorSurfacesIfNeeded(this.curSwapIdx);
    } else {
      s.lastUsedSwap = this.curSwapIdx;
    }
    this.lastColorSurfKey = numKey;
    this.lastColorSurf = s;
    return s;
  }

  private getOrCreateDepthSurface(
    edramBase: number,
    width: number,
    height: number,
    sampleCount = 1
  ): EdramDepthSurface {
    const sc = sampleCount > 1 ? 4 : 1;
    const numKey = ((edramBase * 4096 + width) * 4096 + height) * 2 + (sc === 4 ? 1 : 0);
    if (numKey === this.lastDepthSurfKey && this.lastDepthSurf) {
      this.lastDepthSurf.lastUsedSwap = this.curSwapIdx;
      return this.lastDepthSurf;
    }
    let s = this.depthSurfaces.get(numKey);
    if (!s) {
      const vramBytes = estimateTextureVramBytes(width, height, 1, this.depthFormat, 1, sc);
      const tex = this.createTrackedTexture({
        size: [width, height],
        format: this.depthFormat,
        sampleCount: sc,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      }, vramBytes);
      const savedDepthClear = this.evictedDepthClearByKey.get(numKey);
      if (savedDepthClear) this.evictedDepthClearByKey.delete(numKey);
      s = {
        key: `${edramBase}:${width}x${height}${sc > 1 ? ":ms4" : ""}`,
        edramBase,
        width,
        height,
        sampleCount: sc,
        tex,
        view: tex.createView(),
        depthView: tex.createView({ aspect: "depth-only" }),
        pendingClearDepth: savedDepthClear ? savedDepthClear.depth : 1.0,
        pendingClearStencil: savedDepthClear ? savedDepthClear.stencil : 0,
        lastUsedSwap: this.curSwapIdx,
        vramBytes,
      };
      this.depthSurfaces.set(numKey, s);
      this.evictDepthSurfacesIfNeeded(this.curSwapIdx);
    } else {
      s.lastUsedSwap = this.curSwapIdx;
    }
    this.lastDepthSurfKey = numKey;
    this.lastDepthSurf = s;
    return s;
  }

  private getOrCreateResolvedTexture(
    physAddr: number,
    width: number,
    height: number,
    format: GPUTextureFormat,
    rbSwapped: boolean,
    swapIdx: number,
    carryIfPartial = false
  ): ResolvedTextureEntry {
    const existing = this.resolvedTextures.get(physAddr);
    if (existing && existing.width === width && existing.height === height && existing.format === format) {
      if (carryIfPartial && shouldCarryPartialResolve(false, existing.lastSwap, swapIdx)) {
        this.noteCarried(existing, swapIdx);
      }
      existing.rbSwapped = rbSwapped;
      existing.lastSwap = swapIdx;
      return existing;
    }
    let bucket = this.resolvedTexPool.get(physAddr);
    if (bucket) {
      for (let i = 0; i < bucket.length; i++) {
        const cand = bucket[i]!;
        if (cand.width === width && cand.height === height && cand.format === format) {
          if (carryIfPartial && shouldCarryPartialResolve(false, cand.lastSwap, swapIdx)) {
            this.noteCarried(cand, swapIdx);
          }
          cand.rbSwapped = rbSwapped;
          cand.lastSwap = swapIdx;
          this.resolvedTextures.set(physAddr, cand);
          return cand;
        }
      }
    }
    const vramBytes = estimateTextureVramBytes(width, height, 1, format, 1, 1);
    const tex = this.createTrackedTexture({
      size: [width, height],
      format,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST,
    }, vramBytes);
    const entry: ResolvedTextureEntry = {
      physAddr,
      width,
      height,
      format,
      rbSwapped,
      tex,
      view: tex.createView(),
      lastSwap: swapIdx,
      vramBytes,
    };
    if (!bucket) {
      bucket = [entry];
      this.resolvedTexPool.set(physAddr, bucket);
    } else {
      bucket.push(entry);
    }
    this.resolvedTexPoolCount++;
    while (this.resolvedTexPoolCount > this.maxResolvedTextures) {
      let oldestPhys = -1;
      let oldestIdx = -1;
      let oldestSwap = Infinity;
      for (const [p, arr] of this.resolvedTexPool) {
        for (let i = 0; i < arr.length; i++) {
          const e = arr[i]!;
          if (e === entry || e.lastSwap === swapIdx) continue;
          if (e.lastSwap < oldestSwap) {
            oldestSwap = e.lastSwap;
            oldestPhys = p;
            oldestIdx = i;
          }
        }
      }
      if (oldestPhys === -1 || oldestIdx === -1) break;
      const arr = this.resolvedTexPool.get(oldestPhys)!;
      const old = arr[oldestIdx]!;
      arr.splice(oldestIdx, 1);
      if (arr.length === 0) this.resolvedTexPool.delete(oldestPhys);
      if (this.resolvedTextures.get(oldestPhys) === old) {
        this.resolvedTextures.delete(oldestPhys);
      }
      this.resolvedTexPoolCount--;
      this.retireTexture(old.tex, old.vramBytes);
      this.evictTexBindGroupsForView(old.view);
    }
    this.resolvedTextures.set(physAddr, entry);
    return entry;
  }

  private getSampler(
    clampX: number,
    clampY: number,
    clampZ: number,
    magFilter: number,
    minFilter: number,
    mipFilter: number,
    aniso = 0,
    mipMinLevel = 0,
    mipMaxLevel = 15
  ): GPUSampler {
    const ux = clampX & 7;
    const uy = clampY & 7;
    const uz = clampZ & 7;
    const uc = ux === 0 ? 0 : ux === 1 ? 1 : 2;
    const vc = uy === 0 ? 0 : uy === 1 ? 1 : 2;
    const wc = uz === 0 ? 0 : uz === 1 ? 1 : 2;
    const magB = magFilter === 0 ? 0 : 1;
    const minB = minFilter === 0 ? 0 : 1;
    const mipB = mipFilter === 0 ? 0 : mipFilter === 2 ? 2 : 1;
    const anisoMax = aniso >= 2 && aniso <= 5 && magB === 1 && minB === 1 && mipB === 1 ? 1 << (aniso - 1) : 1;
    const anisoCode = anisoMax === 1 ? 0 : aniso - 1;
    const lodMin = mipMinLevel & 15;
    const lodMax = mipB === 2 ? lodMin : Math.max(lodMin, mipMaxLevel & 15);
    const code =
      (uc |
        (vc << 2) |
        (wc << 4) |
        (magB << 6) |
        (minB << 7) |
        (mipB << 8) |
        (anisoCode << 10) |
        (lodMin << 13) |
        (lodMax << 17)) >>>
      0;
    let s = this.samplersByCode.get(code);
    if (!s) {
      s = this.device.createSampler({
        addressModeU: mapClampMode(clampX),
        addressModeV: mapClampMode(clampY),
        addressModeW: mapClampMode(clampZ),
        magFilter: magB === 0 ? "nearest" : "linear",
        minFilter: minB === 0 ? "nearest" : "linear",
        mipmapFilter: mipB === 1 ? "linear" : "nearest",
        lodMinClamp: lodMin,
        lodMaxClamp: lodMax,
        maxAnisotropy: anisoMax,
      });
      this.samplersByCode.set(code, s);
    }
    return s;
  }

  private canShareStages(vs: RawShaderRecord, ps: RawShaderRecord | undefined | null,
    rect: boolean, interpCount: number, mrtCount: number, depthOnly: boolean, fragIndex: number): boolean {
    if (!this.hybrid || !this.seededVertices[Number(rect) + (vs.extended ? 2 : 0)] || interpCount > 10 ||
        !vs.interpreted) return false;
    if (depthOnly) return true;
    if (!ps?.interpreted || !this.seededFragments[fragIndex]) return false;
    if (mrtCount === 0) return !ps.extended && (!rect || !ps.baseAnalysis.writesDepth || this.depthRectReady);
    return mrtCount === 1 && !ps.baseAnalysis.writesDepth;
  }

  private getShaderVariant(
    rec: RawShaderRecord,
    interpCount: number,
    mrtCount = 1,
    isRectList = false,
    options?: XenosWgslOptions
  ): {
    translated: TranslatedXenosShader;
    module: GPUShaderModule;
  } {
    let specBits = 0;
    if (!rec.isPixel) {
      const vm = options?.vteMode;
      specBits = vm === "clip" ? 1 : vm === "screen" ? 2 : 0;
    } else if (options) {
      const atBit = options.enableAlphaTest === false ? 0 : 1;
      const pgCode =
        options.paramGenPos === undefined
          ? 17
          : options.paramGenPos < 0
            ? 16
            : options.paramGenPos & 0xf;
      specBits = (atBit << 5) | pgCode;
    }
    const varKey =
      (interpCount & 0xff) |
      ((rec.isPixel ? mrtCount : 1) << 8) |
      (!rec.isPixel && isRectList ? 0x10000 : 0) |
      (specBits << 17);
    if (!this.benchLegacy && rec.lastVarKey === varKey && rec.lastVar) return rec.lastVar;
    let v = rec.variants.get(varKey);
    if (!v) {
      const tTr0 = performance.now();
      const translated = translateXenosShaderToWgsl(rec.ucode, rec.isPixel, interpCount, mrtCount, isRectList,
        this.interpreter && !this.hybrid ? { replayInterpreter: this.interpreter } : options);
      if (!this.interpreter || this.hybrid) translated.wgsl = lowerStaticRegisters(translated.wgsl);
      this.recordShaderCensus(rec.hashKey, translated);
      this.stats.timeTranslateMsTotal += performance.now() - tTr0;
      const override = this.debugShaderOverride?.get(rec.hashKey);
      if (override) translated.wgsl = override;
      const module = this.getOrCreateShaderModule(
        translated.wgsl,
        undefined,
        `${rec.isPixel ? "PS" : "VS"} ${rec.hashKey}`
      );
      v = { translated, module };
      rec.variants.set(varKey, v);
    }
    rec.lastVarKey = varKey;
    rec.lastVar = v;
    return v;
  }

  private texMemo: Array<
    | {
        d0: number;
        d1: number;
        d2: number;
        d3: number;
        d4: number;
        d5: number;
        basePhys: number;
        cubeEndPhys: number;
        swapIdx: number;
        valid: boolean;
        r: { view: GPUTextureView; sampler: GPUSampler; meta0: number; uvScaleX?: number; uvScaleY?: number };
      }
    | undefined
  > = new Array(128);
  private texMemoUsed: number[] = [];
  private invalidateTexMemoForPhys(destPhys: number): void {
    const used = this.texMemoUsed;
    for (let i = 0; i < used.length; i++) {
      const m = this.texMemo[used[i]!];
      if (!m || !m.valid) continue;
      if (m.basePhys === destPhys || (m.cubeEndPhys > m.basePhys && destPhys >= m.basePhys && destPhys < m.cubeEndPhys)) {
        m.valid = false;
      }
    }
  }
  private vsCacheLo = new Int32Array(64).fill(-1);
  private vsCacheHi = new Int32Array(64).fill(-1);
  private vsCacheRec: Array<RawShaderRecord | undefined> = new Array(64);
  private psCacheLo = new Int32Array(64).fill(-1);
  private psCacheHi = new Int32Array(64).fill(-1);
  private psCacheRec: Array<RawShaderRecord | undefined> = new Array(64);
  private lookupShader(isPixel: boolean, lo: number, hi: number): RawShaderRecord | undefined {
    if (!this.benchLegacy) {
      const idx = (lo ^ hi) & 63;
      const cLo = isPixel ? this.psCacheLo : this.vsCacheLo;
      const cHi = isPixel ? this.psCacheHi : this.vsCacheHi;
      const cRec = isPixel ? this.psCacheRec : this.vsCacheRec;
      const r = cRec[idx];
      if (r !== undefined && cLo[idx] === (lo | 0) && cHi[idx] === (hi | 0)) return r;
      const map = isPixel ? this.psByLo : this.vsByLo;
      const found = map.get(lo)?.get(hi);
      if (found !== undefined) {
        cLo[idx] = lo | 0;
        cHi[idx] = hi | 0;
        cRec[idx] = found;
      }
      return found;
    }
    const map = isPixel ? this.psByLo : this.vsByLo;
    return map.get(lo)?.get(hi);
  }
  private registerShaderRecord(isPixel: boolean, lo: number, hi: number, rec: RawShaderRecord): void {
    const strMap = isPixel ? this.psShaders : this.vsShaders;
    strMap.set(rec.hashKey, rec);
    const numMap = isPixel ? this.psByLo : this.vsByLo;
    let inner = numMap.get(lo);
    if (!inner) {
      inner = new Map();
      numMap.set(lo, inner);
    }
    inner.set(hi, rec);
    const idx = (lo ^ hi) & 63;
    if (isPixel) {
      this.psCacheLo[idx] = lo | 0;
      this.psCacheHi[idx] = hi | 0;
      this.psCacheRec[idx] = rec;
    } else {
      this.vsCacheLo[idx] = lo | 0;
      this.vsCacheHi[idx] = hi | 0;
      this.vsCacheRec[idx] = rec;
    }
  }
  private lastVsLo = -1;
  private lastVsHi = -1;
  private lastVsRec: RawShaderRecord | undefined = undefined;
  private lastPsLo = -1;
  private lastPsHi = -1;
  private lastPsRec: RawShaderRecord | undefined = undefined;

  private findGuestTexture(
    physAddr: number,
    kind: number,
    rawWidth: number,
    rawHeight: number,
    rawDepth: number,
    pitchTexels: number,
    tiled: boolean,
    xenosFmt: number,
    endian: number,
    wantSnorm = false
  ): GuestTextureCacheEntry | undefined {
    const bucket = this.guestTexturesByPhys.get(physAddr);
    if (!bucket) return undefined;
    for (let i = 0; i < bucket.length; i++) {
      const e = bucket[i]!;
      if (
        e.kind === kind &&
        e.rawWidth === rawWidth &&
        e.rawHeight === rawHeight &&
        e.rawDepth === rawDepth &&
        e.pitchTexels === pitchTexels &&
        e.tiled === tiled &&
        e.xenosFmt === xenosFmt &&
        e.endian === endian &&
        (e.format === "rg8snorm") === wantSnorm
      ) {
        return e;
      }
    }
    return undefined;
  }

  private addGuestTexture(entry: GuestTextureCacheEntry): void {
    this.guestTextures.set(entry.key, entry);
    this.guestTextureVramBytes += Math.max(0, entry.vramBytes);
    let bucket = this.guestTexturesByPhys.get(entry.physAddr);
    if (!bucket) {
      bucket = [entry];
      this.guestTexturesByPhys.set(entry.physAddr, bucket);
    } else {
      bucket.push(entry);
    }
  }

  private deleteGuestTexture(entry: GuestTextureCacheEntry): void {
    entry.prehashEvicted = true;
    entry.prehashSwap = -1;
    entry.prehashSlot = -1;
    if (this.guestTextures.delete(entry.key)) {
      this.guestTextureVramBytes = Math.max(0, this.guestTextureVramBytes - Math.max(0, entry.vramBytes));
    }
    const bucket = this.guestTexturesByPhys.get(entry.physAddr);
    if (bucket) {
      const idx = bucket.indexOf(entry);
      if (idx >= 0) {
        if (bucket.length === 1) this.guestTexturesByPhys.delete(entry.physAddr);
        else bucket.splice(idx, 1);
      }
    }
  }

  private resolveTextureBinding(
    guestMemU8: Uint8Array,
    guestMemU32: Uint32Array,
    fetchSlot: number,
    dimension: number,
    swapIdx: number
  ): { view: GPUTextureView; sampler: GPUSampler; meta0: number; uvScaleX?: number; uvScaleY?: number } {
    if (this.interpreter && fetchSlot === -1) {
      const view = dimension === 3 ? this.dummyViewCube : dimension === 2 ? this.dummyView3D : this.dummyView2D;
      return { view, sampler: this.dummySampler, meta0: 0 };
    }
    if (this.snapshotRanges) return this.resolveTextureBindingUncached(guestMemU8, guestMemU32, fetchSlot, dimension, swapIdx);
    const base = 0x4800 + fetchSlot * 6;
    const key = fetchSlot * 4 + (dimension & 3);
    const m = this.texMemo[key];
    const regs = this.regs;
    const d0 = regs[base]!;
    const d1 = regs[base + 1]!;
    const d2 = regs[base + 2]!;
    const d3 = regs[base + 3]!;
    const d4 = regs[base + 4]!;
    const d5 = regs[base + 5]!;
    if (
      m &&
      m.valid &&
      m.swapIdx === swapIdx &&
      m.d0 === d0 &&
      m.d1 === d1 &&
      m.d2 === d2 &&
      m.d3 === d3 &&
      m.d4 === d4 &&
      m.d5 === d5
    ) {
      return m.r;
    }
    const r = this.resolveTextureBindingUncached(guestMemU8, guestMemU32, fetchSlot, dimension, swapIdx);
    const basePhys = ((d1 >>> 12) & 0xfffff) << 12;
    const dataDim = (d5 >>> 9) & 3;
    let cubeEndPhys = 0;
    if (dimension === 3) {
      const isStacked = ((d1 >>> 10) & 1) !== 0;
      const faceCount =
        dataDim === 3
          ? 6
          : dataDim === 1 && isStacked
            ? Math.max(1, Math.min(6, ((d2 >>> 26) & 0x3f) + 1))
            : 1;
      if (faceCount > 1) {
        const w = Math.max(1, Math.min(2048, (d2 & 0x1fff) + 1));
        const h = Math.max(1, Math.min(2048, ((d2 >>> 13) & 0x1fff) + 1));
        const info = getXenosTextureFormatInfo(d1 & 0x3f, this.hasBc);
        cubeEndPhys = (basePhys + faceCount * w * h * info.guestBytesPerBlock) >>> 0;
      }
    }
    if (m) {
      m.d0 = d0; m.d1 = d1; m.d2 = d2; m.d3 = d3; m.d4 = d4; m.d5 = d5;
      m.basePhys = basePhys;
      m.cubeEndPhys = cubeEndPhys;
      m.swapIdx = swapIdx;
      m.valid = true;
      m.r = r;
    } else {
      this.texMemo[key] = { d0, d1, d2, d3, d4, d5, basePhys, cubeEndPhys, swapIdx, valid: true, r };
      this.texMemoUsed.push(key);
    }
    return r;
  }

  private resolveTextureBindingUncached(
    guestMemU8: Uint8Array,
    guestMemU32: Uint32Array,
    fetchSlot: number,
    dimension: number,
    swapIdx: number
  ): { view: GPUTextureView; sampler: GPUSampler; meta0: number; uvScaleX?: number; uvScaleY?: number } {
    const base = 0x4800 + fetchSlot * 6;
    const d0 = this.regs[base]!;
    const d1 = this.regs[base + 1]!;
    const d2 = this.regs[base + 2]!;
    const d3 = this.regs[base + 3]!;
    const d4 = this.regs[base + 4]!;
    const d5 = this.regs[base + 5]!;

    const ftype = d0 & 3;
    const signBits = (d0 >>> 2) & 0xff;
    const swizzle = (d3 >>> 1) & 0xfff;
    const expAdj = (d3 >>> 13) & 0x3f;
    const meta0 = (signBits | (swizzle << 8) | (expAdj << 20)) >>> 0;

    if (ftype !== 2) {
      const dummyView =
        dimension === 3 ? this.dummyViewCube : dimension === 2 ? this.dummyView3D : this.dummyView2D;
      return { view: dummyView, sampler: this.dummySampler, meta0 };
    }

    const clampX = (d0 >>> 10) & 7;
    const clampY = (d0 >>> 13) & 7;
    const clampZ = (d0 >>> 16) & 7;
    const pitchTexels = ((d0 >>> 22) & 0x1ff) << 5;
    const tiled = ((d0 >>> 31) & 1) !== 0;
    const format = d1 & 0x3f;
    const fmtKey = String(format);
    this.stats.texFormatCounts[fmtKey] = (this.stats.texFormatCounts[fmtKey] ?? 0) + 1;
    const endian = (d1 >>> 6) & 3;
    const basePhys = ((d1 >>> 12) & 0xfffff) << 12;
    const magF = (d3 >>> 19) & 3;
    const minF = (d3 >>> 21) & 3;
    const mipF = (d3 >>> 23) & 3;
    const dataDim = (d5 >>> 9) & 3;

    const anisoF = (d3 >>> 25) & 7;
    const mipMinF = (d4 >>> 2) & 15;
    const mipMaxF = (d4 >>> 6) & 15;
    const sampler = this.getSampler(clampX, clampY, clampZ, magF, minF, mipF, anisoF, mipMinF, mipMaxF);
    const wasmMinDw = 32;
    const wantSnorm = format === 10 && (signBits & 0x0f) === 0x05;

    if (dimension === 3) {
      const isStacked = ((d1 >>> 10) & 1) !== 0;
      const faceCount =
        dataDim === 3
          ? 6
          : dataDim === 1 && isStacked
            ? Math.max(1, Math.min(6, ((d2 >>> 26) & 0x3f) + 1))
            : 1;
      const width = Math.max(1, Math.min(2048, (d2 & 0x1fff) + 1));
      const height = Math.max(1, Math.min(2048, ((d2 >>> 13) & 0x1fff) + 1));
      const info = getXenosTextureFormatInfo(format, this.hasBc, signBits);
      if (width === height) {
        const face0 = this.resolvedTextures.get(basePhys);
        if (face0 && face0.width === width && face0.height === height) {
          const faceStride = width * height * info.guestBytesPerBlock;
          for (let f = 0; f < faceCount; f++) {
            const fe = this.resolvedTextures.get((basePhys + f * faceStride) >>> 0);
            if (fe) this.noteCarried(fe, swapIdx);
          }
          const cubeKey = `rcube:${basePhys}:${width}:${faceCount}:${face0.format}`;
          let cube = this.resolvedCubes.get(cubeKey);
          if (!cube) {
            const vramBytes = estimateTextureVramBytes(width, height, 6, face0.format, 1, 1);
            const tex = this.createTrackedTexture({
              size: [width, height, 6],
              format: face0.format,
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            }, vramBytes);
            cube = {
              tex,
              view: tex.createView({ dimension: "cube" }),
              format: face0.format,
              size: width,
              syncedSwap: -1,
              lastUsedSwap: swapIdx,
              vramBytes,
            };
            this.resolvedCubes.set(cubeKey, cube);
            this.evictResolvedCubesIfNeeded(swapIdx);
          } else {
            cube.lastUsedSwap = swapIdx;
          }
          if (cube.syncedSwap !== swapIdx) {
            cube.syncedSwap = swapIdx;
            for (let f = 0; f < 6; f++) {
              const srcFace = Math.min(f, faceCount - 1);
              const fEntry = this.resolvedTextures.get((basePhys + srcFace * faceStride) >>> 0);
              if (fEntry && fEntry.width === width && fEntry.height === height && fEntry.format === cube.format) {
                this.pendingCubeCopies.push({ src: fEntry.tex, dst: cube.tex, layer: f, size: width });
              }
            }
          }
          return { view: cube.view, sampler, meta0: packTextureMeta0(signBits, swizzle, expAdj, cube.format, format) };
        }
      }
      if (this.loggedTexCube < 4) {
        this.loggedTexCube++;
        this.onLog(
          `[webgpu] cube#${this.loggedTexCube} phys=0x${basePhys.toString(16)} ${width}x${height}x${faceCount} ddim=${dataDim} pitch=${pitchTexels} tiled=${tiled?1:0} fmt=${format}->${info.webgpuFormat} end=${endian} swiz=0x${swizzle.toString(16)}`
        );
      }
      let cached = this.findGuestTexture(basePhys, 2, width, height, faceCount, pitchTexels, tiled, format, endian, wantSnorm);
      if (cached && cached.lastUsedSwap === swapIdx && !this.snapshotRanges) {
        return { view: cached.view, sampler, meta0: packTextureMeta0(signBits, swizzle, expAdj, cached.format, format) };
      }
      const footBytes = computeGuestTextureCubeFootprintBytes(width, height, pitchTexels, tiled, info, faceCount);
      const memOff = (this.memBaseOffset + (basePhys & 0x1fffffff)) >>> 0;
      const contentHash = this.exactHasher.hashBytes(guestMemU8, memOff, footBytes, guestMemU32, wasmMinDw);
      const contentHashHi = this.exactHasher.lastHi;
      this.touchSnapshotRange(basePhys, Math.max(footBytes, faceCount > 1 ? 65536 : 4096));
      if (!cached || cached.contentHash !== contentHash || cached.contentHashHi !== contentHashHi) {
        const decoded = decodeGuestTextureCube(
          guestMemU8,
          basePhys,
          width,
          height,
          pitchTexels,
          tiled,
          format,
          endian,
          info,
          this.memBaseOffset,
          faceCount
        );
        if (!cached) {
          const cacheKey = `cube:${basePhys}:${width}x${height}x${faceCount}:${pitchTexels}:${tiled ? 1 : 0}:${format}:${endian}:${info.webgpuFormat}`;
          const vramBytes = estimateTextureVramBytes(decoded.uploadWidth, decoded.uploadHeight, 6, info.webgpuFormat, 1, 1);
          const tex = this.createTrackedTexture({
            size: [decoded.uploadWidth, decoded.uploadHeight, 6],
            format: info.webgpuFormat,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
          }, vramBytes);
          cached = {
            key: cacheKey,
            physAddr: basePhys,
            rawWidth: width,
            rawHeight: height,
            rawDepth: faceCount,
            pitchTexels,
            tiled,
            xenosFmt: format,
            endian,
            kind: 2,
            contentHash,
            contentHashHi,
            estBytes: footBytes,
            tiledSnapBytes: footBytes,
            width: decoded.uploadWidth,
            height: decoded.uploadHeight,
            format: info.webgpuFormat,
            tex,
            view: tex.createView({ dimension: "cube" }),
            lastUsedSwap: swapIdx,
            vramBytes,
          };
          this.addGuestTexture(cached);
          this.evictGuestTexturesIfNeeded(swapIdx);
        } else {
          cached.contentHash = contentHash;
          cached.contentHashHi = contentHashHi;
          cached.estBytes = footBytes;
          cached.tiledSnapBytes = footBytes;
        }
        this.device.queue.writeTexture(
          { texture: cached.tex },
          decoded.data.buffer,
          {
            offset: decoded.data.byteOffset,
            bytesPerRow: decoded.bytesPerRow,
            rowsPerImage: decoded.rowsPerImage,
          },
          [decoded.uploadWidth, decoded.uploadHeight, 6]
        );
        this.stats.guestTexturesUploaded++;
      }
      cached.lastUsedSwap = swapIdx;
      return { view: cached.view, sampler, meta0: packTextureMeta0(signBits, swizzle, expAdj, cached.format, format) };
    }
    if (dimension === 2) {
      const isStacked = ((d1 >>> 10) & 1) !== 0;
      const use2dOrStackedSize = isStacked || dataDim !== 2;
      const width = use2dOrStackedSize
        ? Math.max(1, Math.min(2048, (d2 & 0x1fff) + 1))
        : Math.max(1, Math.min(256, (d2 & 0x7ff) + 1));
      const height = use2dOrStackedSize
        ? Math.max(1, Math.min(2048, ((d2 >>> 13) & 0x1fff) + 1))
        : Math.max(1, Math.min(256, ((d2 >>> 11) & 0x7ff) + 1));
      const depth =
        dataDim === 2 && !isStacked
          ? Math.max(1, Math.min(256, ((d2 >>> 22) & 0x3ff) + 1))
          : isStacked
            ? Math.max(1, Math.min(64, ((d2 >>> 26) & 0x3f) + 1))
            : 1;
      const info = getXenosTextureFormatInfo(format, this.hasBc, signBits);
      if (this.loggedTex3d < 4) {
        this.loggedTex3d++;
        this.onLog(
          `[webgpu] tex3d#${this.loggedTex3d} phys=0x${basePhys.toString(16)} ${width}x${height}x${depth} pitch=${pitchTexels} tiled=${tiled?1:0} fmt=${format}->${info.webgpuFormat} unpack=${info.needsSoftwareUnpack?1:0} end=${endian} swiz=0x${swizzle.toString(16)} stacked=${isStacked?1:0}`
        );
      }
      const resolved2d = this.resolvedTextures.get(basePhys);
      if (resolved2d && resolved2d.width >= width && resolved2d.height >= height * depth) {
        this.noteCarried(resolved2d, swapIdx);
        const tileAlignedH = tiled ? ((height + 31) & ~31) : height;
        const sliceStrideY =
          resolved2d.height >= tileAlignedH * depth
            ? tileAlignedH
            : Math.max(height, Math.floor(resolved2d.height / depth));
        const r3dKey = `r3d:${basePhys}:${width}x${height}x${depth}:${resolved2d.format}`;
        let r3d = this.resolved3d.get(r3dKey);
        if (!r3d) {
          const vramBytes = estimateTextureVramBytes(width, height, depth, resolved2d.format, 1, 1);
          const tex = this.createTrackedTexture({
            size: [width, height, depth],
            dimension: "3d",
            format: resolved2d.format,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
          }, vramBytes);
          r3d = {
            tex,
            view: tex.createView({ dimension: "3d" }),
            format: resolved2d.format,
            w: width,
            h: height,
            d: depth,
            syncedGen: -1,
            lastUsedSwap: swapIdx,
            vramBytes,
          };
          this.resolved3d.set(r3dKey, r3d);
          this.evictResolved3dIfNeeded(swapIdx);
        } else {
          r3d.lastUsedSwap = swapIdx;
        }
        const gen = resolved2d.resolveGen ?? swapIdx;
        if (r3d.syncedGen !== gen) {
          r3d.syncedGen = gen;
          for (let z = 0; z < depth; z++) {
            const srcY = z * sliceStrideY;
            if (srcY + height <= resolved2d.height) {
              this.pending3dCopies.push({ src: resolved2d.tex, dst: r3d.tex, srcY, dstZ: z, w: width, h: height });
            }
          }
        }
        return { view: r3d.view, sampler, meta0: packTextureMeta0(signBits, swizzle, expAdj, r3d.format, format) };
      }
      if (info.needsSoftwareUnpack) {
        return { view: this.dummyView3D, sampler, meta0 };
      }
      let cached = this.findGuestTexture(basePhys, 1, width, height, depth, pitchTexels, tiled, format, endian, wantSnorm);
      if (cached && cached.lastUsedSwap === swapIdx && !this.snapshotRanges) {
        return { view: cached.view, sampler, meta0: packTextureMeta0(signBits, swizzle, expAdj, cached.format, format) };
      }
      const footBytes = computeGuestTexture3DFootprintBytes(width, height, depth, pitchTexels, tiled, info);
      const memOff = (this.memBaseOffset + (basePhys & 0x1fffffff)) >>> 0;
      const contentHash = this.exactHasher.hashBytes(guestMemU8, memOff, footBytes, guestMemU32, wasmMinDw);
      const contentHashHi = this.exactHasher.lastHi;
      this.touchSnapshotRange(basePhys, footBytes);
      if (!cached || cached.contentHash !== contentHash || cached.contentHashHi !== contentHashHi) {
        const decoded = decodeGuestTexture3D(
          guestMemU8,
          basePhys,
          width,
          height,
          depth,
          pitchTexels,
          tiled,
          format,
          endian,
          info,
          this.memBaseOffset
        );
        if (!cached) {
          const cacheKey = `3d:${basePhys}:${width}x${height}x${depth}:${pitchTexels}:${tiled ? 1 : 0}:${format}:${endian}:${info.webgpuFormat}`;
          const vramBytes = estimateTextureVramBytes(
            decoded.uploadWidth,
            decoded.uploadHeight,
            decoded.depthOrLayers,
            info.webgpuFormat,
            1,
            1
          );
          const tex = this.createTrackedTexture({
            size: [decoded.uploadWidth, decoded.uploadHeight, decoded.depthOrLayers],
            dimension: "3d",
            format: info.webgpuFormat,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
          }, vramBytes);
          cached = {
            key: cacheKey,
            physAddr: basePhys,
            rawWidth: width,
            rawHeight: height,
            rawDepth: depth,
            pitchTexels,
            tiled,
            xenosFmt: format,
            endian,
            kind: 1,
            contentHash,
            contentHashHi,
            estBytes: footBytes,
            tiledSnapBytes: footBytes,
            width: decoded.uploadWidth,
            height: decoded.uploadHeight,
            format: info.webgpuFormat,
            tex,
            view: tex.createView({ dimension: "3d" }),
            lastUsedSwap: swapIdx,
            vramBytes,
          };
          this.addGuestTexture(cached);
          this.evictGuestTexturesIfNeeded(swapIdx);
        } else {
          cached.contentHash = contentHash;
          cached.contentHashHi = contentHashHi;
          cached.estBytes = footBytes;
          cached.tiledSnapBytes = footBytes;
        }
        this.device.queue.writeTexture(
          { texture: cached.tex },
          decoded.data.buffer,
          {
            offset: decoded.data.byteOffset,
            bytesPerRow: decoded.bytesPerRow,
            rowsPerImage: decoded.rowsPerImage,
          },
          [decoded.uploadWidth, decoded.uploadHeight, decoded.depthOrLayers]
        );
        this.stats.guestTexturesUploaded++;
      }
      cached.lastUsedSwap = swapIdx;
      return { view: cached.view, sampler, meta0: packTextureMeta0(signBits, swizzle, expAdj, cached.format, format) };
    }

    const fetchW = Math.max(1, Math.min(4096, (d2 & 0x1fff) + 1));
    const fetchH = Math.max(1, Math.min(4096, ((d2 >>> 13) & 0x1fff) + 1));
    const resolved = this.resolvedTextures.get(basePhys);
    if (resolved) {
      if (shouldEvictResolvedTexture(format, fetchW, fetchH, resolved.width, resolved.height)) {
        this.resolvedTextures.delete(basePhys);
      } else {
        this.noteCarried(resolved, swapIdx);
        const uvScaleX = fetchW < resolved.width ? fetchW / resolved.width : 1.0;
        const uvScaleY = fetchH < resolved.height ? fetchH / resolved.height : 1.0;
        const useSamp =
          resolved.format === "r32float" || resolved.format === "rg32float"
            ? this.getSampler(clampX, clampY, clampZ, 0, 0, 0)
            : sampler;
        return {
          view: resolved.view,
          sampler: useSamp,
          meta0: packTextureMeta0(signBits, swizzle, expAdj, resolved.format, format),
          uvScaleX,
          uvScaleY,
        };
      }
    }

    const width = fetchW;
    const height = fetchH;
    if (!tiled && this.snapPageMask[(basePhys >>> 16) & 8191] !== 0) {
      const snapInfo = getXenosTextureFormatInfo(format, this.hasBc, signBits);
      const snapFoot = computeGuestTexture2DFootprintBytes(
        width,
        height,
        Math.max(pitchTexels, width),
        false,
        snapInfo
      );
      const texSnapHit = this.resolveSnapRange(basePhys, snapFoot);
      if (texSnapHit) {
        if (this.snapshotRanges) this.touchSnapshotRange(basePhys, snapFoot);
        const snapUseSamp =
          snapInfo.webgpuFormat === "r32float" ||
          snapInfo.webgpuFormat === "rg32float" ||
          snapInfo.webgpuFormat === "rgba32float"
            ? this.getSampler(clampX, clampY, clampZ, 0, 0, 0)
            : sampler;
        const snapDescKey = `${width}x${height}:${pitchTexels}:${format}:${endian}:${snapInfo.webgpuFormat}`;
        const frameSnapKey = `${texSnapHit.cmdByte}:${snapDescKey}`;
        let snapEntry = this.curFrameTexSnapByKey.get(frameSnapKey);
        if (!snapEntry) {
          const slotCounterKey = `${basePhys}:${snapDescKey}`;
          const slotIdx = this.curFrameTexSnapSlotCount.get(slotCounterKey) ?? 0;
          this.curFrameTexSnapSlotCount.set(slotCounterKey, slotIdx + 1);
          const uploadW = snapInfo.blockWidth > 1 ? Math.ceil(width / snapInfo.blockWidth) * snapInfo.blockWidth : width;
          const uploadH = snapInfo.blockHeight > 1 ? Math.ceil(height / snapInfo.blockHeight) * snapInfo.blockHeight : height;
          const poolKey = `${basePhys}:${slotIdx}:${snapDescKey}`;
          const snapHash = this.exactHasher.hashBytes(guestMemU8, texSnapHit.cmdByte, snapFoot, guestMemU32, wasmMinDw);
          const snapHashHi = this.exactHasher.lastHi;
          let pooled = this.snapTexPool.get(poolKey);
          if (!pooled) {
            const vramBytes = estimateTextureVramBytes(uploadW, uploadH, 1, snapInfo.webgpuFormat, 1, 1);
            const tex = this.createTrackedTexture(
              {
                size: [uploadW, uploadH],
                format: snapInfo.webgpuFormat,
                mipLevelCount: 1,
                usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
              },
              vramBytes
            );
            pooled = {
              mipLevels: 1,
              estBytes: snapFoot,
              tiledSnapBytes: snapFoot,
              key: poolKey,
              physAddr: basePhys,
              rawWidth: width,
              rawHeight: height,
              rawDepth: 1,
              pitchTexels,
              tiled: false,
              xenosFmt: format,
              endian,
              kind: 0,
              contentHash: snapHash ^ 1,
              contentHashHi: snapHashHi,
              width: uploadW,
              height: uploadH,
              format: snapInfo.webgpuFormat,
              tex,
              view: tex.createView(),
              lastUsedSwap: swapIdx,
              vramBytes,
            };
            this.snapTexPool.set(poolKey, pooled);
            this.snapTexPoolVramBytes += Math.max(0, vramBytes);
            this.evictSnapTexPoolIfNeeded(swapIdx);
          }
          if (pooled.contentHash !== snapHash || pooled.contentHashHi !== snapHashHi) {
            const rawEnd = Math.min(guestMemU8.length, texSnapHit.cmdByte + snapFoot);
            const rawLen = Math.max(0, rawEnd - texSnapHit.cmdByte);
            const raw = this.copyToDeferredRawArena(guestMemU8, texSnapHit.cmdByte, rawLen);
            pooled.contentHash = snapHash;
            pooled.contentHashHi = snapHashHi;
            this.deferredDecodes.push({
              raw,
              rawArenaOff: raw.byteOffset,
              tex: pooled.tex,
              width,
              height,
              pitchTexels,
              tiled: false,
              format,
              endian,
              info: snapInfo,
              mipLevels: null,
              mipRaw: null,
              basePhys,
              mipPhys: 0,
              uploadW,
              uploadH,
            });
            this.stats.guestTexturesUploaded++;
          }
          pooled.lastUsedSwap = swapIdx;
          snapEntry = pooled;
          this.curFrameTexSnapByKey.set(frameSnapKey, snapEntry);
        }
        return {
          view: snapEntry.view,
          sampler: snapUseSamp,
          meta0: packTextureMeta0(signBits, swizzle, expAdj, snapEntry.format, format),
        };
      }
    }
    const mipPhys = ((d5 >>> 12) & 0xfffff) << 12;
    const packedMips = ((d5 >>> 11) & 1) !== 0;
    const mipSig = this.enableMips ? ((((d4 >>> 2) & 0xff) << 1) | (packedMips ? 1 : 0)) : -1;
    let cached = this.findGuestTexture(basePhys, 0, width, height, 1, pitchTexels, tiled, format, endian, wantSnorm);
    if (cached && cached.lastUsedSwap === swapIdx && !this.snapshotRanges) {
      const useSampCached =
        cached.format === "r32float" || cached.format === "rg32float" || cached.format === "rgba32float"
          ? this.getSampler(clampX, clampY, clampZ, 0, 0, 0)
          : sampler;
      return { view: cached.view, sampler: useSampCached, meta0: packTextureMeta0(signBits, swizzle, expAdj, cached.format, format) };
    }
    const memOff = (this.memBaseOffset + (basePhys & 0x1fffffff)) >>> 0;
    const mipMemOff = (this.memBaseOffset + (mipPhys & 0x1fffffff)) >>> 0;
    if (cached && cached.estBytes !== undefined && cached.mipPhys === mipPhys && cached.mipSig === mipSig) {
      const fastFoot = cached.tiledSnapBytes ?? cached.estBytes;
      const fastMipsExt = cached.mipsExtent ?? 0;
      let fastHash: number;
      let fastHashHi: number;
      if (cached.prehashSwap === swapIdx && cached.prehashSlot !== undefined && cached.prehashSlot >= 0) {
        fastHash = this.texPrehasher.getOrComputeHash(
          cached.prehashSlot,
          this.exactHasher,
          guestMemU8,
          memOff,
          fastFoot,
          mipMemOff,
          fastMipsExt,
          guestMemU32
        );
        fastHashHi = this.exactHasher.lastHi;
      } else {
        const useHiMem = !this.benchLegacy;
        fastHash = this.exactHasher.hashBytes(guestMemU8, memOff, fastFoot, guestMemU32, wasmMinDw, useHiMem);
        fastHashHi = this.exactHasher.lastHi;
        if (fastMipsExt > 0) {
          const mLo = this.exactHasher.hashBytes(guestMemU8, mipMemOff, fastMipsExt, guestMemU32, wasmMinDw, useHiMem);
          const mHi = this.exactHasher.lastHi;
          fastHash = (Math.imul(fastHash, 31) ^ mLo) >>> 0;
          fastHashHi = (Math.imul(fastHashHi, 37) ^ mHi) >>> 0;
        }
      }
      if (this.snapshotRanges) {
        if (fastMipsExt > 0) this.touchSnapshotRange(mipPhys, fastMipsExt);
        this.touchSnapshotRange(basePhys, fastFoot);
      }
      if (cached.contentHash === fastHash && cached.contentHashHi === fastHashHi) {
        cached.lastUsedSwap = swapIdx;
        if (cached.prehashListedSwap !== swapIdx) {
          cached.prehashListedSwap = swapIdx;
          this.curFramePrehashList.push(cached);
        }
        const useSampFast =
          cached.format === "r32float" || cached.format === "rg32float" || cached.format === "rgba32float"
            ? this.getSampler(clampX, clampY, clampZ, 0, 0, 0)
            : sampler;
        return { view: cached.view, sampler: useSampFast, meta0: packTextureMeta0(signBits, swizzle, expAdj, cached.format, format) };
      }
    }
    const info = getXenosTextureFormatInfo(format, this.hasBc, signBits);
    const uploadW = info.blockWidth > 1 ? Math.ceil(width / info.blockWidth) * info.blockWidth : width;
    const uploadH = info.blockHeight > 1 ? Math.ceil(height / info.blockHeight) * info.blockHeight : height;
    let mipLevels: XenosMipLevel[] | null = null;
    let mipsExtent = 0;
    if (this.enableMips && !info.needsSoftwareUnpack && (mipPhys !== 0 || packedMips)) {
      const chain = computeXenosMipChain({
        width, height, pitchTexels, tiled, basePhys, mipPhys,
        mipMinLevel: (d4 >>> 2) & 15, mipMaxLevel: (d4 >>> 6) & 15, packedMips,
        blockWidth: info.blockWidth, blockHeight: info.blockHeight, bytesPerBlock: info.guestBytesPerBlock,
      });
      const n = Math.min(chain.levels.length, maxWebGpuMipLevels(uploadW, uploadH));
      if (n > 1 || chain.levels[0]!.packed) {
        mipLevels = chain.levels.slice(0, n);
        mipsExtent = chain.mipsExtentBytes;
        const bw = info.blockWidth;
        const bh = info.blockHeight;
        for (let i = 1; i < mipLevels.length; i++) {
          const lv = mipLevels[i]!;
          const rel = (lv.physAddr - mipPhys) >>> 0;
          const tw = Math.max(1, uploadW >> i);
          const th = Math.max(1, uploadH >> i);
          const cw = bw > 1 ? Math.ceil(tw / bw) * bw : tw;
          const ch = bh > 1 ? Math.ceil(th / bh) * bh : th;
          const regionW = lv.xBlocks * bw + cw;
          const regionH = lv.yBlocks * bh + ch;
          const need = rel + computeGuestTexture2DFootprintBytes(regionW, regionH, Math.max(lv.pitchTexels, regionW), tiled, info);
          if (need > mipsExtent) mipsExtent = need;
        }
      }
    }
    const lv0 = mipLevels ? mipLevels[0]! : null;
    const regionW0 = lv0 && lv0.packed ? lv0.xBlocks * info.blockWidth + uploadW : width;
    const regionH0 = lv0 && lv0.packed ? lv0.yBlocks * info.blockHeight + uploadH : height;
    const baseFootBytes = computeGuestTexture2DFootprintBytes(
      regionW0,
      regionH0,
      Math.max(pitchTexels, regionW0),
      tiled,
      info
    );
    if (mipLevels && mipLevels.length > 1 && mipsExtent > 0) {
      let mipHasNonZero = false;
      const mStartDw = mipMemOff >>> 2;
      const mEndDw = Math.min(guestMemU32.length, (mipMemOff + mipsExtent) >>> 2);
      for (let wi = mStartDw; wi < mEndDw; wi++) {
        if (guestMemU32[wi] !== 0) {
          mipHasNonZero = true;
          break;
        }
      }
      if (!mipHasNonZero) {
        let baseHasNonZero = false;
        const bStartDw = memOff >>> 2;
        const bEndDw = Math.min(guestMemU32.length, (memOff + baseFootBytes) >>> 2);
        for (let wi = bStartDw; wi < bEndDw; wi++) {
          if (guestMemU32[wi] !== 0) {
            baseHasNonZero = true;
            break;
          }
        }
        if (baseHasNonZero) {
          mipLevels = null;
        }
      }
    }
    const mipCount = mipLevels ? mipLevels.length : 1;
    const estBytes = baseFootBytes;
    const tiledSnapBytes = baseFootBytes;
    let contentHash = this.exactHasher.hashBytes(guestMemU8, memOff, baseFootBytes, guestMemU32, wasmMinDw);
    let contentHashHi = this.exactHasher.lastHi;
    if (mipsExtent > 0) {
      const mLo = this.exactHasher.hashBytes(guestMemU8, mipMemOff, mipsExtent, guestMemU32, wasmMinDw);
      const mHi = this.exactHasher.lastHi;
      contentHash = (Math.imul(contentHash, 31) ^ mLo) >>> 0;
      contentHashHi = (Math.imul(contentHashHi, 37) ^ mHi) >>> 0;
      this.touchSnapshotRange(mipPhys, mipsExtent);
    }
    if (cached && (cached.mipLevels ?? 1) !== mipCount) {
      this.retireTexture(cached.tex, cached.vramBytes);
      this.deleteGuestTexture(cached);
      this.evictTexBindGroupsForView(cached.view);
      cached = undefined;
    }
    this.touchSnapshotRange(basePhys, tiledSnapBytes);
    if (!cached || cached.contentHash !== contentHash || cached.contentHashHi !== contentHashHi) {
      const rawEnd = Math.min(guestMemU8.length, memOff + tiledSnapBytes);
      const rawLen = Math.max(0, rawEnd - memOff);
      const raw = this.copyToDeferredRawArena(guestMemU8, memOff, rawLen);
      if (!cached) {
        const cacheKey = `${basePhys}:${width}x${height}:${pitchTexels}:${tiled ? 1 : 0}:${format}:${endian}:${info.webgpuFormat}`;
        const vramBytes = estimateTextureVramBytes(uploadW, uploadH, 1, info.webgpuFormat, mipCount, 1);
        const tex = this.createTrackedTexture({
          size: [uploadW, uploadH],
          format: info.webgpuFormat,
          mipLevelCount: mipCount,
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        }, vramBytes);
        cached = {
          mipLevels: mipCount,
          estBytes,
          tiledSnapBytes,
          mipPhys,
          mipSig,
          mipsExtent,
          key: cacheKey,
          physAddr: basePhys,
          rawWidth: width,
          rawHeight: height,
          rawDepth: 1,
          pitchTexels,
          tiled,
          xenosFmt: format,
          endian,
          kind: 0,
          contentHash,
          contentHashHi,
          width: uploadW,
          height: uploadH,
          format: info.webgpuFormat,
          tex,
          view: tex.createView(),
          lastUsedSwap: swapIdx,
          vramBytes,
          prehashSlot: -1,
          prehashSwap: -1,
          prehashListedSwap: -1,
          prehashEvicted: false,
        };
        this.addGuestTexture(cached);
        this.evictGuestTexturesIfNeeded(swapIdx);
      } else {
        cached.contentHash = contentHash;
        cached.contentHashHi = contentHashHi;
        cached.estBytes = estBytes;
        cached.tiledSnapBytes = tiledSnapBytes;
        cached.mipPhys = mipPhys;
        cached.mipSig = mipSig;
        cached.mipsExtent = mipsExtent;
      }
      let mipRaw: Uint8Array | null = null;
      if (mipLevels && mipsExtent > 0) {
        const mEnd = Math.min(guestMemU8.length, mipMemOff + mipsExtent);
        const mLen = Math.max(0, mEnd - mipMemOff);
        mipRaw = this.copyToDeferredRawArena(guestMemU8, mipMemOff, mLen);
      }
      this.deferredDecodes.push({
        raw, rawArenaOff: raw.byteOffset, tex: cached.tex, width, height, pitchTexels, tiled, format, endian, info,
        mipLevels, mipRaw, mipArenaOff: mipRaw ? mipRaw.byteOffset : undefined, basePhys, mipPhys, uploadW, uploadH,
      });
      this.stats.guestTexturesUploaded++;
    }
    cached.lastUsedSwap = swapIdx;
    if (cached.estBytes !== undefined && cached.prehashListedSwap !== swapIdx) {
      cached.prehashListedSwap = swapIdx;
      this.curFramePrehashList.push(cached);
    }
    const useSamp =
      cached.format === "r32float" || cached.format === "rg32float" || cached.format === "rgba32float"
        ? this.getSampler(clampX, clampY, clampZ, 0, 0, 0)
        : sampler;
    return { view: cached.view, sampler: useSamp, meta0: packTextureMeta0(signBits, swizzle, expAdj, cached.format, format) };
  }

  private copyToDeferredRawArena(src: Uint8Array, offset: number, len: number): Uint8Array {
    if (len <= 0) return new Uint8Array(0);
    const start = (this.deferredRawCursor + 3) & ~3;
    const need = start + len;
    if (need > this.deferredRawArena.length) {
      let nextCap = Math.max(256 * 1024, this.deferredRawArena.length);
      while (nextCap < need) nextCap *= 2;
      const grown = new Uint8Array(nextCap);
      if (this.deferredRawCursor > 0) {
        grown.set(this.deferredRawArena.subarray(0, this.deferredRawCursor), 0);
      }
      this.deferredRawArena = grown;
      for (const j of this.deferredDecodes) {
        if (j.raw.buffer !== grown.buffer && j.raw.length > 0 && j.rawArenaOff !== undefined) {
          j.raw = grown.subarray(j.rawArenaOff, j.rawArenaOff + j.raw.length);
        }
        if (j.mipRaw && j.mipRaw.buffer !== grown.buffer && j.mipRaw.length > 0 && j.mipArenaOff !== undefined) {
          j.mipRaw = grown.subarray(j.mipArenaOff, j.mipArenaOff + j.mipRaw.length);
        }
      }
    }
    const dst = this.deferredRawArena.subarray(start, start + len);
    dst.set(src.subarray(offset, offset + len), 0);
    this.deferredRawCursor = need;
    return dst;
  }

  private deferredDecodes: Array<{
    raw: Uint8Array;
    rawArenaOff?: number;
    tex: GPUTexture;
    width: number;
    height: number;
    pitchTexels: number;
    tiled: boolean;
    format: number;
    endian: number;
    info: ReturnType<typeof getXenosTextureFormatInfo>;
    mipLevels?: XenosMipLevel[] | null;
    mipRaw?: Uint8Array | null;
    mipArenaOff?: number;
    basePhys?: number;
    mipPhys?: number;
    uploadW?: number;
    uploadH?: number;
  }> = [];

  private flushDeferredTextureDecodes(until?: number): boolean {
    try {
      return this.uploadTextureBatch(until);
    } catch (error) {
      const affected = new Set(this.deferredDecodes.map(job => job.tex));
      this.deferredDecodes.length = 0;
      this.deferredRawCursor = 0;
      for (const entry of this.guestTextures.values()) {
        if (!affected.has(entry.tex)) continue;
        this.deleteGuestTexture(entry);
        this.evictTexBindGroupsForView(entry.view);
        this.retireTexture(entry.tex, entry.vramBytes);
      }
      for (const [poolKey, entry] of this.snapTexPool) {
        if (!affected.has(entry.tex)) continue;
        this.snapTexPool.delete(poolKey);
        this.snapTexPoolVramBytes = Math.max(0, this.snapTexPoolVramBytes - Math.max(0, entry.vramBytes));
        this.evictTexBindGroupsForView(entry.view);
        this.retireTexture(entry.tex, entry.vramBytes);
      }
      this.curFrameTexSnapByKey.clear();
      this.curFrameTexSnapSlotCount.clear();
      for (let i = 0; i < this.texMemoUsed.length; i++) {
        const memo = this.texMemo[this.texMemoUsed[i]!];
        if (memo) memo.valid = false;
      }
      this.retireTexQueue.push(this.currentFrameRetireTextures);
      this.currentFrameRetireTextures = [];
      this.retireQueue.push(this.curFrameBuffers);
      this.curFrameBuffers = [];
      this.curOps.length = 0;
      throw error;
    }
  }

  private recordTextureWrite(start: number) {
    const stats = this.hybrid!.stats;
    const ms = performance.now() - start;
    stats.writeCalls++;
    stats.uploadWriteMs += ms;
    stats.longestWriteMs = Math.max(stats.longestWriteMs, ms);
  }

  private uploadTextureBatch(until?: number): boolean {
    const jobs = this.deferredDecodes;
    for (let i = 0; i < jobs.length; i++) {
      if (until !== undefined && i && performance.now() >= until) {
        jobs.splice(0, i);
        return true;
      }
      const j = jobs[i]!;
      if (j.mipLevels) {
        this.uploadMipChain(j, until !== undefined && !!this.hybrid);
        continue;
      }
      const decoded = decodeGuestTextureSlice2D(
        j.raw, 0, j.width, j.height, j.pitchTexels, j.tiled, j.format, j.endian, j.info, 0, this.texDecodeScratch
      );
      const measure = until !== undefined && !!this.hybrid;
      const start = measure ? performance.now() : 0;
      this.device.queue.writeTexture(
        { texture: j.tex },
        decoded.data.buffer,
        { offset: decoded.data.byteOffset, bytesPerRow: decoded.bytesPerRow, rowsPerImage: decoded.rowsPerImage },
        [decoded.uploadWidth, decoded.uploadHeight]
      );
      if (measure) this.recordTextureWrite(start);
    }
    jobs.length = 0;
    this.deferredRawCursor = 0;
    if (this.deferredRawArena.length > 32 * 1024 * 1024) {
      this.deferredRawArena = new Uint8Array(4 * 1024 * 1024);
    }
    return false;
  }

  private async uploadDuringValidation(): Promise<number> {
    const start = performance.now();
    let yielded = 0;
    while (this.flushDeferredTextureDecodes(performance.now() + 8)) {
      const before = performance.now();
      await new Promise<void>(resolve => setTimeout(resolve, 0));
      yielded += performance.now() - before;
    }
    const elapsed = performance.now() - start;
    this.hybrid!.stats.uploadWallMs += elapsed;
    this.hybrid!.stats.uploadYieldMs += yielded;
    this.stats.timeTexDecodeMsTotal += elapsed - yielded;
    this.stats.timeEncodeMsTotal += elapsed;
    return elapsed;
  }

  private uploadMipChain(j: (typeof this.deferredDecodes)[number], measure: boolean): void {
    const info = j.info;
    const bw = info.blockWidth;
    const bh = info.blockHeight;
    for (let i = 0; i < j.mipLevels!.length; i++) {
      const lv = j.mipLevels![i]!;
      const isBaseSlice = lv.physAddr === (j.basePhys! >>> 0) && i === 0;
      const src = isBaseSlice ? j.raw : j.mipRaw;
      if (!src) continue;
      const rel = isBaseSlice ? 0 : (lv.physAddr - j.mipPhys!) >>> 0;
      const tw = Math.max(1, j.uploadW! >> i);
      const th = Math.max(1, j.uploadH! >> i);
      const cw = bw > 1 ? Math.ceil(tw / bw) * bw : tw;
      const ch = bh > 1 ? Math.ceil(th / bh) * bh : th;
      const regionW = lv.xBlocks * bw + cw;
      const regionH = lv.yBlocks * bh + ch;
      if (rel >= src.length) continue;
      const decoded = decodeGuestTextureSlice2D(
        src, rel, regionW, regionH, Math.max(lv.pitchTexels, regionW), j.tiled, j.format, j.endian, info, 0, this.texDecodeScratch
      );
      const offset = decoded.data.byteOffset + lv.yBlocks * decoded.bytesPerRow + lv.xBlocks * info.hostBytesPerBlock;
      const start = measure ? performance.now() : 0;
      this.device.queue.writeTexture(
        { texture: j.tex, mipLevel: i },
        decoded.data.buffer,
        { offset, bytesPerRow: decoded.bytesPerRow },
        [cw, ch]
      );
      if (measure) this.recordTextureWrite(start);
    }
  }

  executeFrame(
    wasmMemU8: Uint8Array,
    wasmMemU32: Uint32Array,
    cmdPtrBytes: number,
    cmdDwords: number,
    swapIdx: number,
    onGuestReadComplete?: () => void,
    publication?: number
  ): Promise<void> | undefined {
    while (this.retireQueue.length >= 4) {
      const old = this.retireQueue.shift()!;
      for (let i = 0; i < old.length; i++) {
        this.destroyTrackedBuffer(old[i]!);
      }
    }
    while (this.retireTexQueue.length >= 4) {
      const oldTexs = this.retireTexQueue.shift()!;
      for (let i = 0; i < oldTexs.length; i++) {
        this.destroyTrackedTexture(oldTexs[i]!.tex, oldTexs[i]!.bytes);
      }
    }
    this.currentFrameRetireTextures = [];

    const tFrame0 = performance.now();
    this.curFrameBuffers = [];
    this.curOps.length = 0;
    this.pendingCubeCopies.length = 0;
    this.pending3dCopies.length = 0;
    this.curFramePending.clear();
    this.demandPending.clear();
    this.activeOccQuery = null;
    this.curSliceOccQueries = [];
    this.curSliceMemU32 = wasmMemU32;
    if (this.cachedOccMemBuf !== wasmMemU32.buffer) {
      this.cachedOccMemBuf = wasmMemU32.buffer;
      this.cachedOccMemI32 =
        typeof SharedArrayBuffer !== "undefined" && wasmMemU32.buffer instanceof SharedArrayBuffer
          ? new Int32Array(wasmMemU32.buffer)
          : null;
    }
    this.curSliceMemI32 = this.cachedOccMemI32;
    const cmdBase = cmdPtrBytes >>> 2;
    const cmdEnd = cmdBase + cmdDwords;
    const endsWithSwap = cmdDwords >= 13 && wasmMemU32[cmdEnd - 13] === OP_SWAP && wasmMemU32[cmdEnd - 12] === 13;
    const isMidFrameSlice =
      !endsWithSwap && cmdDwords >= 2 && wasmMemU32[cmdEnd - 2] === OP_SLICE_END && wasmMemU32[cmdEnd - 1] === 2;
    const isNewFrame = this.lastSnapRingSwapIdx !== swapIdx;
    const hybridDeadline = this.hybrid ? Math.max(WebGpuExecutor.liveWaitLimitMs, 1500) : WebGpuExecutor.liveWaitLimitMs;
    if (isNewFrame) {
      this.demandDeadline = tFrame0 + hybridDeadline;
      this.curFramePrehashList.length = 0;
    }
    this.fallbackCandidate = null;
    this.curFrontPhys = 0;
    this.curSwapIdx = swapIdx;

    if (this.activeSnapPreRegs && this.activeSnapSwapIdx !== swapIdx) {
      this.activeSnapSwapIdx = -1;
      this.activeSnapPreRegs = null;
      this.activeSnapCmds = [];
      this.snapshotRanges = null;
      this.snapCarried = null;
    }
    if (isNewFrame && this.snapshotArmed) {
      this.snapshotArmed = false;
      this.activeSnapSwapIdx = swapIdx;
      this.activeSnapPreRegs = new Uint32Array(this.regs);
      this.activeSnapCmds = [];
      this.snapshotRanges = new Map();
      this.snapCarried = new Map();
    }
    const recordingSnap = this.activeSnapPreRegs !== null && this.activeSnapSwapIdx === swapIdx;

    let prehashDispatched = false;
    if (
      isNewFrame &&
      !recordingSnap &&
      !this.snapshotRanges &&
      wasmMemU8.byteOffset === 0 &&
      wasmMemU8.buffer === this.texPrehasher.sharedBuffer &&
      this.texPrehasher.readyWorkers > 0 &&
      this.lastFramePrehashList.length > 0
    ) {
      let jobCount = 0;
      const list = this.lastFramePrehashList;
      const memBase = this.memBaseOffset;
      for (let i = 0; i < list.length; i++) {
        const entry = list[i]!;
        const foot = entry.tiledSnapBytes ?? entry.estBytes;
        if (entry.prehashEvicted || foot === undefined) continue;
        const memOff = (memBase + (entry.physAddr & 0x1fffffff)) >>> 0;
        const mipExt = entry.mipsExtent ?? 0;
        const mipOff = mipExt > 0 ? ((memBase + ((entry.mipPhys ?? 0) & 0x1fffffff)) >>> 0) : 0;
        if (this.texPrehasher.writeJob(jobCount, memOff, foot, mipOff, mipExt)) {
          entry.prehashSlot = jobCount;
          entry.prehashSwap = swapIdx;
          jobCount++;
        }
      }
      if (jobCount > 0) {
        prehashDispatched = this.texPrehasher.beginFrame(jobCount) !== false;
      }
    }

    try {
      if (isNewFrame) this.curFrameDrawCount = 0;
      if (this.benchLegacy) {
        let drawCount = 0;
        let resolveCount = 0;
        let ptr = cmdBase;
        while (ptr + 2 <= cmdEnd) {
          const op = wasmMemU32[ptr]!;
          const len = wasmMemU32[ptr + 1]!;
          if (len < 2 || ptr + len > cmdEnd) break;
          if (op === OP_DRAW) drawCount++;
          else if (op === OP_RESOLVE) resolveCount++;
          ptr += len;
        }
        this.lastFrameDrawCount = drawCount;
        const uniformTotalBytes = Math.max(
          256,
          drawCount * DRAW_UNIFORM_STRIDE + (resolveCount + 2) * 256
        );
        if (this.uniformStagingBuf.byteLength < uniformTotalBytes) {
          let nextSize = this.uniformStagingBuf.byteLength;
          while (nextSize < uniformTotalBytes) nextSize *= 2;
          this.uniformStagingBuf = new ArrayBuffer(nextSize);
        }
        const isFirst3d = drawCount >= 800 && !this.traced3d;
        if (isFirst3d) this.traced3d = true;
        this.curTraceThisFrame = swapIdx === 60 || swapIdx === 510 || isFirst3d;
      } else {
        this.curTraceThisFrame = swapIdx === 60 || swapIdx === 510;
      }
      if (this.curUniformU32.buffer !== this.uniformStagingBuf) {
        this.curUniformU32 = new Uint32Array(this.uniformStagingBuf);
        this.curUniformF32 = new Float32Array(this.uniformStagingBuf);
      }
      this.curUniformCursor = 0;

      if (!this.vtxCacheBuf) {
        this.vtxCacheBuf = this.createTrackedBuffer({
          size: this.vtxCacheCapDwords * 4,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.vtxCacheCursor = 4;
        this.vtxCache.clear();
        this.vtxByEnd.clear();
        this.snapVtxSliceByKey.clear();
        this.snapRangeSliceByKey.clear();
        this.prevSnapEndDws.clear();
        this.curSnapEndDws.clear();
        this.g0BgCache.clear();
        this.lastSnapRingSwapIdx = -1;
      }
      if (!this.idxCacheBuf) {
        this.idxCacheBuf = this.createTrackedBuffer({
          size: WebGpuExecutor.IDX_CACHE_CAP_DWORDS * 4,
          usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        });
        this.idxCacheCursor = 4;
        this.idxShadowCursor = 0;
        this.idxCache.clear();
        this.quadIdxCache.clear();
      }

      this.curTraceDraws = 0;
      this.curTraceResolves = 0;
      this.curVsConstDirty = true;
      this.curPsConstDirty = true;
      this.curVsConstCopiedBytes = 0;
      this.curPsConstCopiedBytes = 0;
      this.curVsConstRec = null;
      this.curPsConstRec = null;
      this.curVsConstOff = 0;
      this.curPsConstOff = 0;

      this.snapVtxSliceByKey.clear();
      this.snapRangeSliceByKey.clear();
      this.snapIdxSliceByKey.clear();
      if (this.lastSnapRingSwapIdx !== swapIdx) {
        this.lastSnapRingSwapIdx = swapIdx;
        const tmpEndDws = this.prevSnapEndDws;
        this.prevSnapEndDws = this.curSnapEndDws;
        this.curSnapEndDws = tmpEndDws;
        this.curSnapEndDws.clear();
        const frameRingSlot = (swapIdx >>> 0) % 3;
        this.vtxSnapRingStart = this.vtxPersistCapDwords + frameRingSlot * WebGpuExecutor.VTX_SNAP_SLOT_DWORDS;
        this.vtxSnapRingFlushed = this.vtxSnapRingStart;
        this.vtxSnapRingCursor = this.vtxSnapRingStart;
        this.vtxSnapRingEnd = this.vtxSnapRingStart + WebGpuExecutor.VTX_SNAP_SLOT_DWORDS;
        this.idxSnapRingStart = WebGpuExecutor.IDX_PERSISTENT_CAP_DWORDS + frameRingSlot * WebGpuExecutor.IDX_SNAP_SLOT_DWORDS;
        this.idxSnapRingFlushed = this.idxSnapRingStart;
        this.idxSnapRingCursor = this.idxSnapRingStart;
        this.idxSnapRingEnd = this.idxSnapRingStart + WebGpuExecutor.IDX_SNAP_SLOT_DWORDS;
      }
      this.curFrameMaxSnapDw = 0;
      this.batchRingUploadsActive = !this.benchLegacy;
      this.walkCommandsPass2(wasmMemU8, wasmMemU32, cmdBase, cmdEnd);
      if (!this.benchLegacy && !isMidFrameSlice) {
        this.lastFrameDrawCount = this.curFrameDrawCount;
        if (this.curFrameDrawCount >= 800 && !this.traced3d) this.traced3d = true;
      }
    } finally {
      this.batchRingUploadsActive = false;
      if (prehashDispatched) {
        this.texPrehasher.endFrame();
      }
      if (!isMidFrameSlice) {
        const prevList = this.lastFramePrehashList;
        this.lastFramePrehashList = this.curFramePrehashList;
        this.curFramePrehashList = prevList;
        this.curFramePrehashList.length = 0;
      }
    }

    let snapBase: ArrayBuffer | null = null;
    let snapCarried: ResolvedTextureEntry[] = [];
    if (recordingSnap && this.activeSnapPreRegs && this.snapshotRanges) {
      const sliceEnd = isMidFrameSlice ? cmdEnd - 2 : cmdEnd;
      if (sliceEnd > cmdBase) {
        this.activeSnapCmds.push(wasmMemU32.slice(cmdBase, sliceEnd));
      }
      if (!isMidFrameSlice) {
        let totalDwords = 0;
        for (let i = 0; i < this.activeSnapCmds.length; i++) totalDwords += this.activeSnapCmds[i]!.length;
        const fullCmds = new Uint32Array(totalDwords);
        let off = 0;
        for (let i = 0; i < this.activeSnapCmds.length; i++) {
          const part = this.activeSnapCmds[i]!;
          fullCmds.set(part, off);
          off += part.length;
        }
        snapBase = this.serializeFrameSnapshot(
          wasmMemU8,
          fullCmds,
          this.activeSnapPreRegs,
          this.snapshotRanges,
          swapIdx
        );
        snapCarried = this.snapCarried ? [...this.snapCarried.values()] : [];
        this.activeSnapSwapIdx = -1;
        this.activeSnapPreRegs = null;
        this.activeSnapCmds = [];
        this.snapshotRanges = null;
        this.snapCarried = null;
      }
    } else if (!isMidFrameSlice) {
      this.snapCarried = null;
    }
    const tGuestReadDone = this.guestReadEnd = performance.now();
    this.stats.timeGuestReadMsTotal += tGuestReadDone - tFrame0;
    if (onGuestReadComplete) onGuestReadComplete();

    const frameDeadline = this.curFrameWaitDeadline;
    this.curFrameWaitDeadline = 0;
    if (this.curFramePending.size > 0 || this.demandPending.size > 0) {
      const pending = [...this.curFramePending];
      this.curFramePending.clear();
      const demanded = this.demandPending.size ? Promise.all(this.demandPending) : null;
      this.demandPending.clear();
      const tWait0 = performance.now();
      this.stats.framesWaitingForPipelines++;
      const bounded = !this.unboundedReplay;
      this.frameWaitingLive = true;
      this.waitingForCold = demanded !== null;
      this.frameNeedsPipelines = !bounded;
      this.pumpPipelineCompileQueue();
      const allReady = Promise.all(pending);
      let waitDone: Promise<boolean> = allReady.then(() => false);
      if (bounded && pending.length) {
        const cap = this.pipeSlowCompiler ? Math.min(this.pipeWaitBudgetMs, 16) : this.pipeWaitBudgetMs;
        if (this.pipeWaitBankT < 0) this.pipeWaitBankMs = cap;
        else this.pipeWaitBankMs = Math.min(cap, this.pipeWaitBankMs + (tWait0 - this.pipeWaitBankT) * this.pipeWaitRefillPerMs);
        this.pipeWaitBankT = tWait0;
        const limitMs = Math.max(0, Math.min(this.pipeWaitBankMs, frameDeadline - tWait0,
          this.demandDeadline - tWait0));
        waitDone = this.waitUntilDeadline(allReady, tWait0 + limitMs).then((t) => {
          const end = performance.now();
          if (t) this.expiredWaitThrough = Math.max(this.expiredWaitThrough, tWait0 + limitMs);
          this.pipeWaitBankMs = Math.max(0, this.pipeWaitBankMs - (end - tWait0));
          this.pipeWaitBankT = end;
          return t;
        });
      }
      if (demanded) {
        const demand = this.waitUntilDeadline(demanded, this.demandDeadline);
        waitDone = Promise.all([waitDone, demand]).then(([a, b]) => a || b);
      }
      const resetWait = () => {
        this.frameWaitingLive = false;
        this.waitingForCold = false;
        this.frameNeedsPipelines = false;
      };
      const finish = (timedOutFrame: boolean, uploadMs = 0) => {
        resetWait();
        const tReady = performance.now();
        const wait = tReady - tWait0 - uploadMs;
        if (timedOutFrame) this.stats.framesPipelineWaitTimedOut++;
        this.stats.timePipelineWaitMsTotal += wait;
        this.stats.timePipelineWaitMsMax = Math.max(this.stats.timePipelineWaitMsMax, wait);
        this.encodeAndSubmitFrame(swapIdx, tFrame0, tReady, snapBase, snapCarried, publication, isMidFrameSlice);
        if (this.pipeCompileQueue.length || this.deferredWarmByKey.size > 0) {
          this.pumpPipelineCompileQueue();
        }
      };
      if (!this.hybrid || !demanded || !this.deferredDecodes.length) return waitDone.then(finish);
      return Promise.all([waitDone, this.uploadDuringValidation()]).then(
        ([timeout, elapsed]) => finish(timeout, elapsed),
        error => { resetWait(); throw error; }
      );
    }
    if (this.pipeCompileQueue.length > 0 || this.deferredWarmHead < this.deferredWarmRecipes.length) {
      this.pumpPipelineCompileQueue();
    }
    this.encodeAndSubmitFrame(swapIdx, tFrame0, tGuestReadDone, snapBase, snapCarried, publication, isMidFrameSlice);
    return undefined;
  }

  private async waitUntilDeadline(ready: Promise<unknown>, deadline: number): Promise<boolean> {
    const remaining = deadline - performance.now();
    if (remaining <= 0) return true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      return await Promise.race([
        ready.then(() => false),
        new Promise<boolean>(resolve => { timer = setTimeout(() => resolve(true), remaining); }),
      ]);
    } finally {
      clearTimeout(timer);
    }
  }

  private clearSnapOverrides(): void {
    const dirty = this.snapDirtyPages;
    for (let i = 0; i < dirty.length; i++) {
      const p = dirty[i]!;
      this.snapPageMask[p] = 0;
      const b = this.snapPageBuckets[p];
      if (b) b.length = 0;
    }
    dirty.length = 0;
    this.snapRangeList.length = 0;
    this.curFrameMaxSnapDw = 0;
    this.curFrameTexSnapByKey.clear();
    this.curFrameTexSnapSlotCount.clear();
  }

  private recordSnapOverride(phys: number, bytes: number, cmdDw: number): void {
    if (bytes <= 0) return;
    this.invalidateTexMemoForPhys(phys);
    const snapDw = (bytes + 3) >>> 2;
    if (snapDw > this.curFrameMaxSnapDw) this.curFrameMaxSnapDw = snapDw;
    const cmdByte = (cmdDw * 4) >>> 0;
    const end = (phys + bytes) >>> 0;
    const p0 = (phys >>> 16) & 8191;
    const p1 = ((end - 1) >>> 16) & 8191;
    const entry = { phys, end, cmdByte };
    this.snapRangeList.push(entry);
    for (let p = p0; p <= p1; p++) {
      if (this.snapPageMask[p] === 0) {
        this.snapPageMask[p] = 1;
        this.snapDirtyPages.push(p);
      }
      let bucket = this.snapPageBuckets[p];
      if (!bucket) {
        bucket = [];
        this.snapPageBuckets[p] = bucket;
      } else {
        let w = 0;
        for (let i = 0; i < bucket.length; i++) {
          const r = bucket[i]!;
          if (!(r.phys >= phys && r.end <= end)) {
            bucket[w++] = r;
          }
        }
        bucket.length = w;
      }
      bucket.push(entry);
    }
  }

  private resolveSnapRange(
    phys: number,
    bytes: number
  ): { cmdByte: number; rangeCmdByte: number; rangeBytes: number } | null {
    const page = (phys >>> 16) & 8191;
    if (this.snapPageMask[page] === 0) return null;
    const bucket = this.snapPageBuckets[page];
    if (!bucket || bucket.length === 0) return null;
    const end = (phys + bytes) >>> 0;
    for (let i = bucket.length - 1; i >= 0; i--) {
      const r = bucket[i]!;
      if (phys >= r.phys && end <= r.end) {
        return {
          cmdByte: (r.cmdByte + (phys - r.phys)) >>> 0,
          rangeCmdByte: r.cmdByte >>> 0,
          rangeBytes: (r.end - r.phys) >>> 0,
        };
      }
    }
    return null;
  }

  private resolveSnapByteOff(phys: number, bytes: number): number {
    const hit = this.resolveSnapRange(phys, bytes);
    return hit ? hit.cmdByte : -1;
  }

  private walkCommandsPass2(
    wasmMemU8: Uint8Array,
    wasmMemU32: Uint32Array,
    cmdBase: number,
    cmdEnd: number
  ): void {
    this.clearSnapOverrides();
    let ptr = cmdBase;
    while (ptr + 2 <= cmdEnd) {
      const op = wasmMemU32[ptr]!;
      const len = wasmMemU32[ptr + 1]!;
      if (len < 2 || ptr + len > cmdEnd) break;
      if (op === OP_CONST_RUN) {
        this.handleOpConstRun(wasmMemU32, ptr);
      } else if (op === OP_DRAW) {
        this.handleOpDraw(wasmMemU8, wasmMemU32, ptr, len);
      } else if (op === OP_RESOLVE) {
        this.handleOpResolve(wasmMemU32, ptr, len);
      } else if (op === OP_MEM_SNAP) {
        this.recordSnapOverride(wasmMemU32[ptr + 2]!, wasmMemU32[ptr + 3]!, ptr + 4);
      } else if (op === OP_SHADER) {
        this.handleOpShader(wasmMemU32, ptr);
      } else if (op === OP_SWAP) {
        this.curFrontPhys = wasmMemU32[ptr + 2]! & 0x1fffffff;
        this.stats.lastFrontPhys = this.curFrontPhys;
      } else if (op === OP_OCC_BEGIN && len >= 3) {
        this.activeOccQuery = { memByteOff: 0, slots: [], hadSkippedDraw: false, ended: false };
      } else if (op === OP_OCC_END && len >= 3) {
        const memByteOff = wasmMemU32[ptr + 2]! >>> 0;
        if (this.activeOccQuery) {
          this.activeOccQuery.memByteOff = memByteOff;
          this.activeOccQuery.ended = true;
          this.curSliceOccQueries.push(this.activeOccQuery);
          this.occOwners.set(memByteOff, this.activeOccQuery);
          this.activeOccQuery = null;
        } else {
          const orphan: OccQueryEntry = { memByteOff, slots: [], hadSkippedDraw: true, ended: true };
          this.curSliceOccQueries.push(orphan);
          this.occOwners.set(memByteOff, orphan);
        }
      } else if (op === OP_SLICE_END) {
      }
      ptr += len;
    }
  }

  private handleOpShader(wasmMemU32: Uint32Array, ptr: number): void {
    const isPixel = wasmMemU32[ptr + 2]! !== 0;
    const hLo = wasmMemU32[ptr + 3]!;
    const hHi = wasmMemU32[ptr + 4]!;
    const dwords = wasmMemU32[ptr + 5]!;
    if (!this.lookupShader(isPixel, hLo, hHi)) {
      const hashKey = `${hHi.toString(16).padStart(8, "0")}${hLo.toString(16).padStart(8, "0")}`;
      const ucode = new Uint32Array(dwords);
      ucode.set(wasmMemU32.subarray(ptr + 6, ptr + 6 + dwords));
      const rec = this.analyzeShader(ucode, isPixel, hashKey);
      const baseAnalysis = rec.baseAnalysis;
      this.recordShaderCensus(hashKey, baseAnalysis);
      this.registerShaderRecord(isPixel, hLo, hHi, rec);
      this.stats.uniqueShaders++;
    }
  }

  private analyzeShader(ucode: Uint32Array, isPixel: boolean, hashKey: string): RawShaderRecord {
    const interpreter = this.hybrid && this.interpreter;
    let input: Parameters<NonNullable<typeof interpreter>["prepare"]>[0] | undefined;
    const baseAnalysis = translateXenosShaderToWgsl(ucode, isPixel, undefined, 1, false, interpreter ? {
      inspectProgram: info => { input = info; },
    } : undefined);
    const rec: RawShaderRecord = { isPixel, hashKey, ucode, baseAnalysis, variants: new Map() };
    if (interpreter && input) {
      if (baseAnalysis.maxTempReg >= 32 || baseAnalysis.hasUnsupportedOpcode) {
        if (baseAnalysis.maxTempReg >= 32) this.hybrid!.stats.rejectedRegisters++;
        else this.hybrid!.stats.rejectedOpcode++;
        this.hybrid!.stats.unsupported++;
        return rec;
      }
      let program;
      try { program = interpreter.prepare({ ...input, interpCount: 0 }); }
      catch (err) {
        this.hybrid!.stats.rejectedProgram++;
        this.hybrid!.stats.rejectedProgramReason = err instanceof Error ? err.message : String(err);
        this.hybrid!.stats.unsupported++;
        return rec;
      }
      rec.extended = program.extended;
      rec.interpreted = { ...baseAnalysis, wgsl: "", textureBindings: program.bindings,
        programOffset: program.offset, compactConstDwOffs: null, constBytesNeeded: CONST_BANK_BYTES };
    }
    return rec;
  }

  private handleOpConstRun(wasmMemU32: Uint32Array, ptr: number): void {
    const regStart = wasmMemU32[ptr + 2]!;
    const cnt = wasmMemU32[ptr + 3]!;
    const regs = this.regs;
    if (regStart + cnt <= regs.length) {
      const src = ptr + 4;
      if (cnt <= 128) {
        let i = 0;
        const cnt4 = cnt & ~3;
        for (; i < cnt4; i += 4) {
          regs[regStart + i] = wasmMemU32[src + i]!;
          regs[regStart + i + 1] = wasmMemU32[src + i + 1]!;
          regs[regStart + i + 2] = wasmMemU32[src + i + 2]!;
          regs[regStart + i + 3] = wasmMemU32[src + i + 3]!;
        }
        for (; i < cnt; i++) regs[regStart + i] = wasmMemU32[src + i]!;
      } else {
        regs.set(wasmMemU32.subarray(src, src + cnt), regStart);
      }
      if (regStart < 0x4800 && regStart + cnt > 0x4000) {
        if (regStart < 0x4400) {
          this.curVsConstDirty = true;
          this.curVsConstCopiedBytes = 0;
        }
        if (regStart + cnt > 0x4400) {
          this.curPsConstDirty = true;
          this.curPsConstCopiedBytes = 0;
        }
        if (this.benchForceBothConstBanks) {
          this.curVsConstDirty = true;
          this.curPsConstDirty = true;
          this.curVsConstCopiedBytes = 0;
          this.curPsConstCopiedBytes = 0;
        }
      }
    }
  }

  private handleOpResolve(wasmMemU32: Uint32Array, ptr: number, len: number): void {
    const swapIdx = this.curSwapIdx;
    const rbSurfaceInfo = wasmMemU32[ptr + 2]!;
    const rbColorInfo0 = wasmMemU32[ptr + 3]!;
    const rbDepthInfo = wasmMemU32[ptr + 4]!;
    const rbCopyControl = wasmMemU32[ptr + 5]!;
    const rbCopyDestBase = wasmMemU32[ptr + 6]!;
    const rbCopyDestPitch = wasmMemU32[ptr + 7]!;
    const rbCopyDestInfo = wasmMemU32[ptr + 8]!;
    const rbDepthClear = wasmMemU32[ptr + 9]!;
    const rbColorClear = wasmMemU32[ptr + 10]!;
    const rbColorClearLo = wasmMemU32[ptr + 11]!;
    const rectX0 = wasmMemU32[ptr + 18]! | 0;
    const rectY0 = wasmMemU32[ptr + 19]! | 0;
    const rectX1 = wasmMemU32[ptr + 20]! | 0;
    const rectY1 = wasmMemU32[ptr + 21]! | 0;

    const copySrcSelect = rbCopyControl & 7;
    const rbColorInfo =
      copySrcSelect === 1 && len >= 25
        ? wasmMemU32[ptr + 22]!
        : copySrcSelect === 2 && len >= 25
          ? wasmMemU32[ptr + 23]!
          : copySrcSelect === 3 && len >= 25
            ? wasmMemU32[ptr + 24]!
            : rbColorInfo0;
    const pitch = Math.max(64, Math.min(2048, rbSurfaceInfo & 0x3fff));
    const rtH = pitch === 1280 ? 720 : Math.max(64, Math.min(2048, Math.max(rectY1, pitch >= 1024 ? 1024 : 720)));
    const colorBase = rbColorInfo & 0x7ff;
    const colorFmtNum = (rbColorInfo >>> 16) & 0xf;
    const colorFmt = colorRtFormatToWebGpu(colorFmtNum);
    const depthBase = rbDepthInfo & 0x7ff;
    const depthFmtNum = (rbDepthInfo >>> 16) & 1;

    const colorClearEn = ((rbCopyControl >>> 8) & 1) !== 0;
    const depthClearEn = ((rbCopyControl >>> 9) & 1) !== 0;
    const copyCmd = (rbCopyControl >>> 20) & 3;

    const destPhys = rbCopyDestBase & 0x1fffffff;
    const destFmtNum = (rbCopyDestInfo >>> 7) & 0x3f;
    const dfmtKey = String(destFmtNum);
    this.stats.resolveFormatCounts[dfmtKey] = (this.stats.resolveFormatCounts[dfmtKey] ?? 0) + 1;
    const destExpBias = signExtend6((rbCopyDestInfo >>> 16) & 0x3f);
    const destRbSwap = ((rbCopyDestInfo >>> 24) & 1) !== 0;
    const hasArea = rectX1 > rectX0 && rectY1 > rectY0;
    const rectW = Math.max(1, rectX1 - rectX0);
    const rectH = Math.max(1, rectY1 - rectY0);
    const pitchW = rbCopyDestPitch & 0x3fff;
    const pitchH = (rbCopyDestPitch >>> 16) & 0x3fff;
    const destW = Math.max(1, Math.min(2048, Math.max(rectX1, pitchW || rectW)));
    const destH = Math.max(1, Math.min(2048, Math.max(rectY1, pitchH || rectH)));
    let dstX = Math.max(0, Math.min(destW - 1, rectX0));
    let dstY = Math.max(0, Math.min(destH - 1, rectY0));
    let dstW = Math.max(1, Math.min(destW - dstX, rectW));
    let dstH = Math.max(1, Math.min(destH - dstY, rectH));
    let isFullDst = dstX === 0 && dstY === 0 && dstW === destW && dstH === destH;

    const isDepthResolve = copySrcSelect === 4;
    const resolvedColorDstFmt = isDepthResolve ? "r32float" : copyDestFormatToWebGpu(destFmtNum);
    const resolveKind = classifyResolveOp({
      copyCmd,
      copySrcSelect,
      hasArea,
      destPhys,
      colorClearEn,
      depthClearEn,
      hasCopyDestFormat: resolvedColorDstFmt !== null,
    });
    if (resolveKind === "skip") {
      this.stats.resolvesSkipped++;
      if (this.stats.resolvesSkipped <= 10) {
        this.onLog(
          `[webgpu] resolve SKIP #${this.stats.resolvesSkipped}: cmd=${copyCmd} src=${copySrcSelect} clrC=${colorClearEn ? 1 : 0} clrZ=${depthClearEn ? 1 : 0} area=${hasArea ? 1 : 0} dest=0x${destPhys.toString(16)} dfmt=${destFmtNum} rect=(${rectX0},${rectY0})-(${rectX1},${rectY1})`
        );
      }
      return;
    }

    const resMsaa = ((rbSurfaceInfo >>> 16) & 3) > 0;
    const resSampleCount = resMsaa && (isDepthResolve || colorFormatSupportsMsaa(colorFmt)) ? 4 : 1;
    let encode7e3 = false;
    let srcSurf: EdramColorSurface | null = null;
    if (resolveKind === "copy" && !isDepthResolve && copySrcSelect < 4) {
      const lastAtBase = this.lastColorSurfByBase.get(colorBase);
      if (
        (colorFmtNum === 2 || colorFmtNum === 10) &&
        lastAtBase &&
        (lastAtBase.colorFmtNum === 3 || lastAtBase.colorFmtNum === 12) &&
        lastAtBase.surf.width === pitch &&
        lastAtBase.surf.height === rtH &&
        lastAtBase.surf.sampleCount === resSampleCount
      ) {
        srcSurf = lastAtBase.surf;
        encode7e3 = true;
      } else {
        srcSurf = this.getOrCreateColorSurface(colorBase, pitch, rtH, colorFmt, resSampleCount);
      }
    }
    const srcDepthSurf =
      resolveKind === "copy" && isDepthResolve ? this.getOrCreateDepthSurface(depthBase, pitch, rtH, resSampleCount) : null;
    let dstTex: ResolvedTextureEntry | null = null;
    const uOff = this.curUniformCursor;

    if (resolveKind === "copy") {
      if (!resolvedColorDstFmt || (!srcSurf && !srcDepthSurf)) {
        this.stats.resolvesSkipped++;
        return;
      }
      const dstFmt: GPUTextureFormat = resolvedColorDstFmt;
      const bpp = formatBytesPerPixel(dstFmt);
      const rowBytes = destW * bpp;
      let parentEntry: ResolvedTextureEntry | null = null;
      let parentTileY = 0;
      if (rowBytes > 0) {
        for (const cand of this.resolvedTextures.values()) {
          if (
            cand.physAddr < destPhys &&
            cand.width === destW &&
            cand.format === dstFmt &&
            cand.lastSwap >= swapIdx - 2
          ) {
            const delta = destPhys - cand.physAddr;
            if (delta % rowBytes === 0) {
              const ty = delta / rowBytes;
              if (ty > 0 && ty + rectH <= cand.height) {
                if (!parentEntry || cand.physAddr > parentEntry.physAddr) {
                  parentEntry = cand;
                  parentTileY = ty;
                }
              }
            }
          }
        }
      }
      if (parentEntry) {
        if (shouldCarryPartialResolve(false, parentEntry.lastSwap, swapIdx)) {
          this.noteCarried(parentEntry, swapIdx);
        }
        dstTex = parentEntry;
        dstTex.lastSwap = swapIdx;
        dstY = parentTileY + rectY0;
        dstH = Math.max(1, Math.min(parentEntry.height - dstY, rectH));
        isFullDst = false;
      } else {
        dstTex = this.getOrCreateResolvedTexture(destPhys, destW, destH, dstFmt, destRbSwap, swapIdx, !isFullDst);
      }
      this.invalidateTexMemoForPhys(dstTex.physAddr);
      if (dstTex.physAddr !== destPhys) this.invalidateTexMemoForPhys(destPhys);
      dstTex.resolveGen = (dstTex.resolveGen ?? 0) + 1;

      this.ensureUniformSpace(512);
      const uniformF32 = this.curUniformF32;
      const fBase = uOff >>> 2;
      if (srcSurf) {
        uniformF32[fBase + 0] = rectX0 / srcSurf.width;
        uniformF32[fBase + 1] = rectY0 / srcSurf.height;
        uniformF32[fBase + 2] = rectW / srcSurf.width;
        uniformF32[fBase + 3] = rectH / srcSurf.height;
        uniformF32[fBase + 4] = EXP2_S6[(rbCopyDestInfo >>> 16) & 0x3f]!;
        uniformF32[fBase + 5] = destRbSwap ? 1.0 : 0.0;
        uniformF32[fBase + 6] = colorFmtNum === 1 ? 1.0 : 0.0;
        uniformF32[fBase + 7] = encode7e3 ? 2.0 : (destFmtNum === 24 || destFmtNum === 25 || destFmtNum === 26) ? 1.0 : 0.0;
      } else if (srcDepthSurf) {
        uniformF32[fBase + 0] = rectX0 / srcDepthSurf.width;
        uniformF32[fBase + 1] = rectY0 / srcDepthSurf.height;
        uniformF32[fBase + 2] = rectW / srcDepthSurf.width;
        uniformF32[fBase + 3] = rectH / srcDepthSurf.height;
        uniformF32[fBase + 4] = srcDepthSurf.width;
        uniformF32[fBase + 5] = srcDepthSurf.height;
        uniformF32[fBase + 6] = 0.0;
        uniformF32[fBase + 7] = 0.0;
      }
      this.curUniformCursor += 256;
    }

    const clearColorSurf =
      colorClearEn && copySrcSelect < 4 ? this.getOrCreateColorSurface(colorBase, pitch, rtH, colorFmt, resSampleCount) : null;
    if (clearColorSurf) {
      this.lastColorSurfByBase.set(colorBase, { surf: clearColorSurf, colorFmtNum });
    }
    const clearDepthSurf = depthClearEn ? this.getOrCreateDepthSurface(depthBase, pitch, rtH, resSampleCount) : null;
    const clearDepthVal = decodeClearDepth(rbDepthClear, depthFmtNum);
    const clearStencilVal = rbDepthClear & 0xff;

    if (!dstTex && !clearColorSurf && !clearDepthSurf) {
      this.stats.resolvesSkipped++;
      return;
    }

    this.curOps.push({
      kind: "resolve",
      r: {
        srcSurf,
        srcDepthSurf,
        dstTex,
        dstX,
        dstY,
        dstW,
        dstH,
        isFullDst,
        uniformOff: uOff,
        clearColorSurf,
        clearColorVal: clearColorSurf ? unpackClearColor(colorFmtNum, rbColorClear, rbColorClearLo) : null,
        clearDepthSurf,
        clearDepthVal,
        clearStencilVal,
      },
    });
    this.stats.resolvesExecuted++;
    if (this.debugDrawTap) {
      this.debugDrawTap({
        kind: "resolve",
        src: srcSurf ? srcSurf.key : srcDepthSurf ? "depth:" + srcDepthSurf.key : null,
        dst: dstTex ? "0x" + dstTex.physAddr.toString(16) : null,
        dfmt: destFmtNum,
        expBias: destExpBias,
        rbSwap: destRbSwap,
        rect: [rectX0, rectY0, rectX1, rectY1],
        clearColor: !!clearColorSurf,
        clearDepth: !!clearDepthSurf,
      });
    }
    if (this.curTraceThisFrame && this.curTraceResolves < 12) {
      this.curTraceResolves++;
      this.onLog(
        `[trace F${swapIdx} RES#${this.curTraceResolves}] src=${copySrcSelect} cmd=${copyCmd} clrC=${colorClearEn ? 1 : 0} clrZ=${depthClearEn ? 1 : 0} edram=0x${colorBase.toString(16)}/${pitch}x${rtH} cfmt=${colorFmtNum} dest=0x${destPhys.toString(16)} ${destW}x${destH} dfmt=${destFmtNum} rbSwap=${destRbSwap ? 1 : 0} rect=(${rectX0},${rectY0})-(${rectX1},${rectY1})`
      );
    }
  }

  private handleOpDraw(wasmMemU8: Uint8Array, wasmMemU32: Uint32Array, ptr: number, len: number): void {
    this.curFrameDrawCount++;
    this.ensureUniformSpace(DRAW_UNIFORM_STRIDE + 512);
    const swapIdx = this.curSwapIdx;
    const prof = this.profilePhases;
    const uniformU32 = this.curUniformU32;
    const uniformF32 = this.curUniformF32;
        const vsLo = wasmMemU32[ptr + 2]!;
        const vsHi = wasmMemU32[ptr + 3]!;
        const psLo = wasmMemU32[ptr + 4]!;
        const psHi = wasmMemU32[ptr + 5]!;
        const initiator = wasmMemU32[ptr + 6]!;
        const indxOffset = wasmMemU32[ptr + 7]!;
        const primResetIdx = wasmMemU32[ptr + 8]!;
        const dmaBase = wasmMemU32[ptr + 9]!;
        const dmaSize = wasmMemU32[ptr + 10]!;
        const rbSurfaceInfo = wasmMemU32[ptr + 11]!;
        const rbColorInfo = wasmMemU32[ptr + 12]!;
        const rbDepthInfo = wasmMemU32[ptr + 13]!;
        const rbModeControl = wasmMemU32[ptr + 14]!;
        const rbColorControl = wasmMemU32[ptr + 15]!;
        const rbBlendControl0 = wasmMemU32[ptr + 16]!;
        const rbDepthControl = wasmMemU32[ptr + 17]!;
        const rbColorMask = wasmMemU32[ptr + 18]!;
        const rbAlphaRef = wasmMemU32[ptr + 19]!;
        const rbStencilRefMask = wasmMemU32[ptr + 20]!;
        const rbBlendR = wasmMemU32[ptr + 22]!;
        const rbBlendG = wasmMemU32[ptr + 23]!;
        const rbBlendB = wasmMemU32[ptr + 24]!;
        const rbBlendA = wasmMemU32[ptr + 25]!;
        const paSuScModeCntl = wasmMemU32[ptr + 26]!;
        const paSuVtxCntl = wasmMemU32[ptr + 27]!;
        const paClVteCntl = wasmMemU32[ptr + 28]!;
        const vp0 = wasmMemU32[ptr + 30]!;
        const vp1 = wasmMemU32[ptr + 31]!;
        const vp2 = wasmMemU32[ptr + 32]!;
        const vp3 = wasmMemU32[ptr + 33]!;
        const vp4 = wasmMemU32[ptr + 34]!;
        const vp5 = wasmMemU32[ptr + 35]!;
        const winOff = wasmMemU32[ptr + 36]!;
        const winOffX = signExtend15(winOff & 0x7fff);
        const winOffY = signExtend15((winOff >>> 16) & 0x7fff);
        const winScTl = wasmMemU32[ptr + 37]!;
        const winScBr = wasmMemU32[ptr + 38]!;
        const sqProgramCntl = wasmMemU32[ptr + 41]!;
        const sqContextMisc = wasmMemU32[ptr + 42]!;

        if (vsLo !== this.lastVsLo || vsHi !== this.lastVsHi) {
          this.lastVsLo = vsLo;
          this.lastVsHi = vsHi;
          this.lastVsRec = this.lookupShader(false, vsLo, vsHi);
        }
        if (psLo !== this.lastPsLo || psHi !== this.lastPsHi) {
          this.lastPsLo = psLo;
          this.lastPsHi = psHi;
          this.lastPsRec = this.lookupShader(true, psLo, psHi);
        }
        const vsRec = this.lastVsRec;
        const psRec = this.lastPsRec;
        const primType = initiator & 0x3f;
        const sourceSelect = (initiator >>> 6) & 3;
        const indexSizeIs32 = ((initiator >>> 11) & 1) !== 0;
        const numIndices = (initiator >>> 16) & 0xffff;
        const edramMode = rbModeControl & 7;

        if (!vsRec || numIndices === 0) {
          if (numIndices !== 0 && this.activeOccQuery) this.activeOccQuery.hadSkippedDraw = true;
          this.stats.drawsSkipped++;
          if (this.stats.drawsSkipped <= 6) {
            this.onLog(
              `[webgpu] skip draw #${this.stats.drawsSkipped}: vs=${!!vsRec} ps=${!!psRec} n=${numIndices} em=${edramMode} prim=${primType} src=${sourceSelect}`
            );
          }
          return;
        }

        let isDepthOnly = edramMode === 5 || !psRec;
        const isRectList = primType === 8;
        const pitch = Math.max(64, Math.min(2048, rbSurfaceInfo & 0x3fff));
        const scOffDis = ((winScTl >>> 31) & 1) !== 0;
        const scTlX = (winScTl & 0x3fff) + (scOffDis ? 0 : winOffX);
        const scTlY = ((winScTl >>> 16) & 0x3fff) + (scOffDis ? 0 : winOffY);
        const scBrX = (winScBr & 0x3fff) + (scOffDis ? 0 : winOffX);
        const scBrY = ((winScBr >>> 16) & 0x3fff) + (scOffDis ? 0 : winOffY);

        const ci0 = rbColorInfo;
        const ci1 = len >= 52 ? wasmMemU32[ptr + 46]! : rbColorInfo;
        const ci2 = len >= 52 ? wasmMemU32[ptr + 47]! : rbColorInfo;
        const ci3 = len >= 52 ? wasmMemU32[ptr + 48]! : rbColorInfo;
        const bc0 = rbBlendControl0;
        const bc1 = len >= 52 ? wasmMemU32[ptr + 49]! : rbBlendControl0;
        const bc2 = len >= 52 ? wasmMemU32[ptr + 50]! : rbBlendControl0;
        const bc3 = len >= 52 ? wasmMemU32[ptr + 51]! : rbBlendControl0;

        const colorBase = rbColorInfo & 0x7ff;
        const colorFmtNum = (rbColorInfo >>> 16) & 0xf;
        const cfmtKey = String(colorFmtNum);
        this.stats.rtFormatCounts[cfmtKey] = (this.stats.rtFormatCounts[cfmtKey] ?? 0) + 1;
        const colorExpBias = signExtend6((rbColorInfo >>> 20) & 0x3f);
        const depthBase = rbDepthInfo & 0x7ff;
        const depthFmtNum = (rbDepthInfo >>> 16) & 1;

        const msaaMode = (rbSurfaceInfo >>> 16) & 3;
        const isUnboundedClearRect = isRectList && (paClVteCntl & 0x3f) === 0 && scBrY >= 2048;
        const isDepthAliasedColorClear = isDepthAliasedColorClearDraw(
          isUnboundedClearRect,
          isDepthOnly,
          depthFmtNum,
          depthBase,
          colorBase,
          rbColorMask,
          psRec !== null
        );
        if (isDepthAliasedColorClear) {
          isDepthOnly = false;
        }
        let effPitch = pitch;
        let sampleCount = msaaMode > 0 ? 4 : 1;
        let clearCoordScaleX = 1;
        let clearCoordScaleY = 1;
        if (isUnboundedClearRect && msaaMode === 2 && pitch <= 640) {
          const targetPitch = pitch * 2;
          let matchedSc = 0;
          if (!isDepthOnly) {
            for (const s of this.colorSurfaces.values()) {
              if (s.edramBase === colorBase && s.width === targetPitch) {
                matchedSc = s.sampleCount;
                if (matchedSc === 1) break;
              }
            }
          }
          if (matchedSc === 0) {
            for (const s of this.depthSurfaces.values()) {
              if (s.edramBase === depthBase && s.width === targetPitch) {
                matchedSc = s.sampleCount;
                if (matchedSc === 1) break;
              }
            }
          }
          if (matchedSc === 4) {
            effPitch = targetPitch;
            sampleCount = 4;
            clearCoordScaleX = 2;
            clearCoordScaleY = 1;
          } else if (
            matchedSc === 1 ||
            pitch === 640 ||
            Math.abs(bitsToF32(vp0)) + Math.abs(bitsToF32(vp1)) > pitch
          ) {
            effPitch = targetPitch;
            sampleCount = 1;
            clearCoordScaleX = 2;
            clearCoordScaleY = 2;
          }
        }
        const scYForRt = scBrY >= 2048 ? 0 : scBrY;
        const rtH =
          effPitch === 1280 ? 720 : Math.max(64, Math.min(2048, Math.max(scYForRt, effPitch >= 1024 ? 1024 : 720)));

        const zEnable = !isDepthAliasedColorClear && ((rbDepthControl >>> 1) & 1) !== 0;
        const zWrite = !isDepthAliasedColorClear && ((rbDepthControl >>> 2) & 1) !== 0;
        const stencilEnable = !isDepthAliasedColorClear && (rbDepthControl & 1) !== 0;
        const needDepth = !isDepthAliasedColorClear && (zEnable || zWrite || stencilEnable || isDepthOnly);

        let mrtCount = 0;
        let colorSurfaces: EdramColorSurface[] = WebGpuExecutor.EMPTY_COLOR_SURFACES;
        if (psRec && shouldUseColorAttachments(isDepthOnly, true, rbColorMask, needDepth, sampleCount, rbColorControl)) {
          const psMask = psRec.baseAnalysis.writesColorMask || 1;
          let maxRt = 0;
          if (((psMask >>> 1) & 1) !== 0 && ((rbColorMask >>> 4) & 0xf) !== 0) maxRt = 1;
          if (((psMask >>> 2) & 1) !== 0 && ((rbColorMask >>> 8) & 0xf) !== 0) maxRt = 2;
          if (((psMask >>> 3) & 1) !== 0 && ((rbColorMask >>> 12) & 0xf) !== 0) maxRt = 3;
          mrtCount = maxRt + 1;
          const cf0 = colorRtFormatToWebGpu((ci0 >>> 16) & 0xf);
          const cf1 = mrtCount > 1 ? colorRtFormatToWebGpu((ci1 >>> 16) & 0xf) : cf0;
          const cf2 = mrtCount > 2 ? colorRtFormatToWebGpu((ci2 >>> 16) & 0xf) : cf0;
          const cf3 = mrtCount > 3 ? colorRtFormatToWebGpu((ci3 >>> 16) & 0xf) : cf0;
          if (
            sampleCount === 4 &&
            (!colorFormatSupportsMsaa(cf0) ||
              (mrtCount > 1 && !colorFormatSupportsMsaa(cf1)) ||
              (mrtCount > 2 && !colorFormatSupportsMsaa(cf2)) ||
              (mrtCount > 3 && !colorFormatSupportsMsaa(cf3)))
          ) {
            sampleCount = 1;
          }
          const s0 = this.getOrCreateColorSurface(ci0 & 0x7ff, effPitch, rtH, cf0, sampleCount);
          const isDummyPointFlush = primType === 1 && numIndices === 1;
          if (!isDummyPointFlush && (rbColorMask & 0xf) !== 0) {
            this.lastColorSurfByBase.set(s0.edramBase, { surf: s0, colorFmtNum: (ci0 >>> 16) & 0xf });
          }
          if (mrtCount === 1) {
            colorSurfaces = [s0];
          } else {
            colorSurfaces = [s0];
            const s1 = this.getOrCreateColorSurface(ci1 & 0x7ff, effPitch, rtH, cf1, sampleCount);
            colorSurfaces.push(s1);
            if (!isDummyPointFlush && ((rbColorMask >>> 4) & 0xf) !== 0) {
              this.lastColorSurfByBase.set(s1.edramBase, { surf: s1, colorFmtNum: (ci1 >>> 16) & 0xf });
            }
            if (mrtCount > 2) {
              const s2 = this.getOrCreateColorSurface(ci2 & 0x7ff, effPitch, rtH, cf2, sampleCount);
              colorSurfaces.push(s2);
              if (!isDummyPointFlush && ((rbColorMask >>> 8) & 0xf) !== 0) {
                this.lastColorSurfByBase.set(s2.edramBase, { surf: s2, colorFmtNum: (ci2 >>> 16) & 0xf });
              }
            }
            if (mrtCount > 3) {
              const s3 = this.getOrCreateColorSurface(ci3 & 0x7ff, effPitch, rtH, cf3, sampleCount);
              colorSurfaces.push(s3);
              if (!isDummyPointFlush && ((rbColorMask >>> 12) & 0xf) !== 0) {
                this.lastColorSurfByBase.set(s3.edramBase, { surf: s3, colorFmtNum: (ci3 >>> 16) & 0xf });
              }
            }
          }
        }
        const depthSurface = needDepth ? this.getOrCreateDepthSurface(depthBase, effPitch, rtH, sampleCount) : null;
        const alphaToCoverage = sampleCount > 1 && colorSurfaces.length > 0 && (rbColorControl & 16) !== 0;

        const vsOutCount = ((sqProgramCntl >>> 20) & 0xf) + 1;
        const interpCount = isDepthOnly
          ? 0
          : Math.min(14, Math.max(vsOutCount, vsRec.baseAnalysis.writesInterpolatorsMask ? 1 : 0));

        const vsVteIsScreen =
          ((paClVteCntl >>> 8) & 1) !== 0 || (paClVteCntl & 1) === 0 || (paClVteCntl & 4) === 0;
        const vsVteMode: "clip" | "screen" = vsVteIsScreen ? "screen" : "clip";
        const effAlphaCtrl = alphaToCoverage ? (rbColorControl & 0x0f) : (rbColorControl & 0x1f);
        const psEnableAlphaTest = (effAlphaCtrl & 0x18) !== 0;
        const psParamGenPos = ((sqProgramCntl >>> 18) & 1) !== 0 ? ((sqContextMisc >>> 8) & 0xf) : -1;
        const vsVteKey = vsVteIsScreen ? 1 : 0;
        const psSpecKey = psRec && !isDepthOnly ? ((psEnableAlphaTest ? 32 : 0) | ((psParamGenPos + 1) & 31)) : 0;

        const fragIndex = mrtCount === 0 ? Number(psRec?.baseAnalysis.writesDepth) : psRec?.extended ? 3 : 2;
        const shared = this.hybrid && this.canShareStages(vsRec, psRec, isRectList, interpCount,
          mrtCount, isDepthOnly, fragIndex);
        const vsVar = shared ? { translated: vsRec.interpreted!, module: this.seededVertices[Number(isRectList) + (vsRec.extended ? 2 : 0)] } :
          this.getShaderVariant(vsRec, interpCount, 1, isRectList, { vteMode: vsVteMode });
        const psVar =
          psRec && !isDepthOnly
            ? shared ? { translated: psRec.interpreted!, module: this.seededFragments[fragIndex] } :
              this.getShaderVariant(psRec, interpCount, mrtCount, false, {
                enableAlphaTest: psEnableAlphaTest,
                paramGenPos: psParamGenPos,
              })
            : null;

        const regs = this.regs;
        const compactVs = vsVar.translated.compactConstDwOffs;
        if (compactVs) {
          if (this.curVsConstDirty || this.curVsConstRec !== vsRec) {
            this.curVsConstOff = this.curUniformCursor;
            let dst = this.curUniformCursor >>> 2;
            for (let ci = 0; ci < compactVs.length; ci++) {
              const s = compactVs[ci]!;
              uniformU32[dst] = regs[s]!;
              uniformU32[dst + 1] = regs[s + 1]!;
              uniformU32[dst + 2] = regs[s + 2]!;
              uniformU32[dst + 3] = regs[s + 3]!;
              dst += 4;
            }
            this.curUniformCursor += vsVar.translated.constBytesNeeded;
            this.curVsConstRec = vsRec;
            this.curVsConstCopiedBytes = 0;
            this.curVsConstDirty = false;
          }
        } else {
          const needVsBytes = this.benchForceBothConstBanks
            ? CONST_BANK_BYTES
            : vsVar.translated.constBytesNeeded;
          if (needVsBytes > 0 && (this.curVsConstDirty || this.curVsConstRec !== null || needVsBytes > this.curVsConstCopiedBytes)) {
            this.curVsConstOff = this.curUniformCursor;
            uniformU32.set(this.regsVsPrefix[needVsBytes >>> 8]!, this.curUniformCursor >>> 2);
            this.curUniformCursor += needVsBytes;
            this.curVsConstRec = null;
            this.curVsConstCopiedBytes = needVsBytes;
            this.curVsConstDirty = false;
          }
        }
        if (psVar) {
          const compactPs = psVar.translated.compactConstDwOffs;
          if (compactPs) {
            if (this.curPsConstDirty || this.curPsConstRec !== psRec) {
              this.curPsConstOff = this.curUniformCursor;
              let dst = this.curUniformCursor >>> 2;
              for (let ci = 0; ci < compactPs.length; ci++) {
                const s = compactPs[ci]!;
                uniformU32[dst] = regs[s]!;
                uniformU32[dst + 1] = regs[s + 1]!;
                uniformU32[dst + 2] = regs[s + 2]!;
                uniformU32[dst + 3] = regs[s + 3]!;
                dst += 4;
              }
              this.curUniformCursor += psVar.translated.constBytesNeeded;
              this.curPsConstRec = psRec!;
              this.curPsConstCopiedBytes = 0;
              this.curPsConstDirty = false;
            }
          } else {
            const needPsBytes = this.benchForceBothConstBanks
              ? CONST_BANK_BYTES
              : psVar.translated.constBytesNeeded;
            if (needPsBytes > 0 && (this.curPsConstDirty || this.curPsConstRec !== null || needPsBytes > this.curPsConstCopiedBytes)) {
              this.curPsConstOff = this.curUniformCursor;
              uniformU32.set(this.regsPsPrefix[needPsBytes >>> 8]!, this.curUniformCursor >>> 2);
              this.curUniformCursor += needPsBytes;
              this.curPsConstRec = null;
              this.curPsConstCopiedBytes = needPsBytes;
              this.curPsConstDirty = false;
            }
          }
        }
        const sysUniformOff = this.curUniformCursor;
        const sysBase = sysUniformOff >>> 2;
        if (this.interpreter) {
          uniformU32[sysBase + 204] = vsVar.translated.programOffset ?? 0;
          uniformU32[sysBase + 205] = psVar?.translated.programOffset ?? 0;
          uniformU32[sysBase + 206] = interpCount;
        }
        this.curUniformCursor += SYS_UNIFORM_BYTES;

        const tS0 = prof ? performance.now() : 0;
        const drawVtxBuf = this.stageVertexBuffers(
          wasmMemU32,
          vsVar.translated.usedVertexSlots,
          swapIdx,
          uniformU32,
          sysBase + 56
        );

        const tS1 = prof ? performance.now() : 0;
        if (prof) this.stats.timeP2VtxMsTotal += tS1 - tS0;
        const psTbs = psVar ? psVar.translated.textureBindings : null;
        const psTexBindings: Array<{ view: GPUTextureView; sampler: GPUSampler }> =
          psTbs && psTbs.length > 0 ? new Array(psTbs.length) : WebGpuExecutor.EMPTY_TEX_BINDINGS;
        const tfBase = sysBase + 56 + 64;
        if (psTbs && psTbs.length > 0) {
          for (let i = 0; i < psTbs.length; i++) {
            const tb = psTbs[i]!;
            const r = this.resolveTextureBinding(wasmMemU8, wasmMemU32, tb.fetchSlot, tb.dimension, swapIdx);
            psTexBindings[i] = r;
            if (tb.bindIndex < 16) {
              const o = tfBase + tb.bindIndex * 4;
              uniformU32[o] = r.meta0;
              uniformF32[o + 1] = EXP2_S6[(r.meta0 >>> 20) & 0x3f]!;
              uniformF32[o + 2] = r.uvScaleX ?? 1.0;
              uniformF32[o + 3] = r.uvScaleY ?? 1.0;
            }
          }
        }
        const vsTbs = vsVar.translated.textureBindings;
        const vsTexBindings: Array<{ view: GPUTextureView; sampler: GPUSampler }> =
          vsTbs.length > 0 ? new Array(vsTbs.length) : WebGpuExecutor.EMPTY_TEX_BINDINGS;
        if (vsTbs.length > 0) {
          for (let i = 0; i < vsTbs.length; i++) {
            const tb = vsTbs[i]!;
            const r = this.resolveTextureBinding(wasmMemU8, wasmMemU32, tb.fetchSlot, tb.dimension, swapIdx);
            vsTexBindings[i] = r;
            if (tb.bindIndex < 4) {
              const o = tfBase + (16 + tb.bindIndex) * 4;
              uniformU32[o] = r.meta0;
              uniformF32[o + 1] = EXP2_S6[(r.meta0 >>> 20) & 0x3f]!;
              uniformF32[o + 2] = r.uvScaleX ?? 1.0;
              uniformF32[o + 3] = r.uvScaleY ?? 1.0;
            }
          }
        }

        const tS2 = prof ? performance.now() : 0;
        if (prof) this.stats.timeP2TexMsTotal += tS2 - tS1;
        uniformU32[sysBase] = regs[0x4900]!;
        uniformU32[sysBase + 1] = regs[0x4901]!;
        uniformU32[sysBase + 2] = regs[0x4902]!;
        uniformU32[sysBase + 3] = regs[0x4903]!;
        uniformU32[sysBase + 4] = regs[0x4904]!;
        uniformU32[sysBase + 5] = regs[0x4905]!;
        uniformU32[sysBase + 6] = regs[0x4906]!;
        uniformU32[sysBase + 7] = regs[0x4907]!;
        for (let li = 0; li < 32; li += 4) {
          const ls = 0x4908 + li;
          const ld = sysBase + 8 + li;
          uniformU32[ld] = regs[ls]!;
          uniformU32[ld + 1] = regs[ls + 1]!;
          uniformU32[ld + 2] = regs[ls + 2]!;
          uniformU32[ld + 3] = regs[ls + 3]!;
        }
        uniformU32[sysBase + 40] = vp0;
        uniformU32[sysBase + 41] = vp1;
        uniformU32[sysBase + 42] = vp2;
        uniformU32[sysBase + 43] = vp3;
        uniformU32[sysBase + 44] = vp4;
        uniformU32[sysBase + 45] = vp5;
        uniformF32[sysBase + 46] = effPitch / clearCoordScaleX;
        uniformF32[sysBase + 47] = rtH / clearCoordScaleY;
        uniformU32[sysBase + 48] = (paClVteCntl | (isRectList ? 0x80000000 : 0)) >>> 0;
        uniformU32[sysBase + 49] = sqProgramCntl;
        uniformU32[sysBase + 50] = sqContextMisc;
        uniformU32[sysBase + 51] = alphaToCoverage ? (rbColorControl & 0x0f) : (rbColorControl & 0x1f);
        uniformU32[sysBase + 52] = rbAlphaRef;
        const colorExpScale = this.benchLegacy
          ? Math.pow(2, colorExpBias)
          : EXP2_S6[(rbColorInfo >>> 20) & 0x3f]!;
        uniformF32[sysBase + 53] = colorExpScale;
        uniformF32[sysBase + 54] = sourceSelect === 2 ? indxOffset : 0;
        uniformF32[sysBase + 55] = (paSuVtxCntl & 1) === 0 ? 0.5 : 0.0;
        uniformF32[sysBase + 56 + 64 + 80 + 0] = winOffX;
        uniformF32[sysBase + 56 + 64 + 80 + 1] = winOffY;
        uniformF32[sysBase + 56 + 64 + 80 + 2] = colorExpBiasAppliesToAlpha(colorFmtNum) ? colorExpScale : 1.0;
        uniformF32[sysBase + 56 + 64 + 80 + 3] = 0.0;

        const tS3 = prof ? performance.now() : 0;
        const multiPrimReset = ((paSuScModeCntl >>> 21) & 1) !== 0;
        const drawIdxBuf = this.stageIndexBuffer(
          wasmMemU8,
          wasmMemU32,
          primType,
          sourceSelect,
          isRectList,
          indexSizeIs32,
          numIndices,
          dmaBase,
          dmaSize,
          indxOffset,
          multiPrimReset,
          primResetIdx,
          swapIdx
        );

        const tS4 = prof ? performance.now() : 0;
        if (prof) this.stats.timeP2IdxMsTotal += tS4 - tS3;
        let depthBias = 0;
        let depthBiasSlope = 0;
        if (depthSurface && len >= 56 && (paSuScModeCntl & 0x1800) !== 0) {
          const b = computeXenosDepthBias(
            paSuScModeCntl,
            rbDepthInfo,
            bitsToF32(wasmMemU32[ptr + 52]!),
            bitsToF32(wasmMemU32[ptr + 53]!),
            bitsToF32(wasmMemU32[ptr + 54]!),
            bitsToF32(wasmMemU32[ptr + 55]!),
            this.stIdxTopology === "triangle-list" || this.stIdxTopology === "triangle-strip"
          );
          depthBias = b.depthBias;
          depthBiasSlope = b.depthBiasSlopeScale;
        }
        const pipeRec = this.lookupOrCreatePipeline(
          vsRec,
          psRec,
          vsVar,
          psVar,
          isRectList,
          interpCount,
          colorSurfaces,
          depthSurface,
          this.stIdxTopology,
          this.stIdxIsIndexed,
          this.stIdxFormat,
          paSuScModeCntl,
          rbDepthControl,
          rbStencilRefMask,
          rbColorMask,
          bc0,
          bc1,
          bc2,
          bc3,
          sampleCount,
          alphaToCoverage,
          depthBias,
          depthBiasSlope,
          vsVteKey,
          psSpecKey
        );
        if (pipeRec.pending) {
          if (this.unboundedReplay) {
            this.curFramePending.add(pipeRec.pending);
          } else if (this.pipeWaitBudgetMs <= 0 || (pipeRec.warm ? this.waitForWarmDemand : this.waitForColdPipelines)) {
            if (pipeRec.waitDeadline < 0) {
              pipeRec.waitDeadline = this.demandDeadline;
              this.demandPending.add(pipeRec.pending);
            }
          } else {
            const nowW = performance.now();
            if (pipeRec.waitDeadline < 0) pipeRec.waitDeadline = nowW + this.pipeWaitBudgetMs;
            if (nowW < pipeRec.waitDeadline && this.expiredWaitThrough < pipeRec.waitDeadline) {
              this.curFramePending.add(pipeRec.pending);
              if (pipeRec.waitDeadline > this.curFrameWaitDeadline) this.curFrameWaitDeadline = pipeRec.waitDeadline;
            }
          }
          if (!this.exactPipelines) {
            const fr = this.stats.framesPresented;
            if (pipeRec.firstNeededFrame < 0) pipeRec.firstNeededFrame = fr;
            if (pipeRec.lastHitFrame !== fr) {
              pipeRec.lastHitFrame = fr;
              pipeRec.neededFrames++;
              pipeRec.frameHits = 1;
              pipeRec.hits++;
              if (pipeRec.neededFrames > this.stats.pipeNeededFramesMax) {
                this.stats.pipeNeededFramesMax = pipeRec.neededFrames;
              }
            } else {
              pipeRec.frameHits++;
            }
            if (pipeRec.inQueue && pipeRec.frameHits === 1) this.pumpPipelineCompileQueue(true);
            if (this.pipeExactFallback === "auto" && pipeRec.fallbackJob &&
                (!this.fallbackCandidate || pipeRec.frameHits > this.fallbackCandidate.frameHits)) {
              this.fallbackCandidate = pipeRec;
            }
          }
        }

        if (prof) this.stats.timeP2PipeMsTotal += performance.now() - tS4;
        const primaryColor = colorSurfaces[0] ?? null;
        const rtW = primaryColor ? primaryColor.width : depthSurface ? depthSurface.width : CANVAS_W;
        const rtHeight = primaryColor ? primaryColor.height : depthSurface ? depthSurface.height : CANVAS_H;
        const vpX = 0, vpY = 0, vpW = rtW, vpH = rtHeight;
        let scX = 0, scY = 0, scW = rtW, scH = rtHeight;
        if (scBrX > scTlX && scBrY > scTlY) {
          scX = Math.max(0, Math.min(rtW - 1, scTlX));
          scY = Math.max(0, Math.min(rtHeight - 1, scTlY));
          scW = Math.max(1, Math.min(rtW - scX, scBrX - scX));
          scH = Math.max(1, Math.min(rtHeight - scY, scBrY - scY));
        }

        if (this.pendingCubeCopies.length > 0) {
          for (let i = 0; i < this.pendingCubeCopies.length; i++) {
            const cc = this.pendingCubeCopies[i]!;
            this.curOps.push({ kind: "cube_copy", src: cc.src, dst: cc.dst, layer: cc.layer, size: cc.size });
          }
          this.pendingCubeCopies.length = 0;
        }
        if (this.pending3dCopies.length > 0) {
          for (let i = 0; i < this.pending3dCopies.length; i++) {
            const sc = this.pending3dCopies[i]!;
            this.curOps.push({ kind: "slice3d_copy", src: sc.src, dst: sc.dst, srcY: sc.srcY, dstZ: sc.dstZ, w: sc.w, h: sc.h });
          }
          this.pending3dCopies.length = 0;
        }
        this.curOps.push({
          kind: "draw",
          d: {
            vsRec,
            psRec: psRec || vsRec,
            interpCount,
            sysUniformOff,
            vsConstOff: this.curVsConstOff,
            psConstOff: this.curPsConstOff,
            vtxBuf: drawVtxBuf,
            idxBuf: drawIdxBuf,
            colorSurfaces,
            depthSurface,
            pipeRec,
            texBindings: psTexBindings,
            vsTexBindings,
            g1Bgl: pipeRec.g1Bgl,
            g1BglId: pipeRec.g1BglId,
            g2Bgl: pipeRec.g2Bgl,
            g2BglId: pipeRec.g2BglId,
            primType,
            numIndices,
            isIndexed: this.stIdxIsIndexed,
            indexByteOffset: this.stIdxByteOffset,
            indexCount: this.stIdxCount,
            indexFormat: this.stIdxFormat,
            vpX,
            vpY,
            vpW,
            vpH,
            scX,
            scY,
            scW,
            scH,
            blendR: rbBlendR,
            blendG: rbBlendG,
            blendB: rbBlendB,
            blendA: rbBlendA,
            stencilRef: rbStencilRefMask & 0xff,
            occEntry: this.activeOccQuery,
          },
        });
        if (this.debugDrawTap) {
          const vsKey = vsRec.hashKey;
          const psKey = psRec ? psRec.hashKey : "";
          const rbBlendCtrls = [bc0, bc1, bc2, bc3];
          const texInfo = (tbs: typeof vsVar.translated.textureBindings) =>
            tbs.map((tb) => {
              const b = 0x4800 + tb.fetchSlot * 6;
              return {
                slot: tb.fetchSlot,
                dim: tb.dimension,
                phys: "0x" + (((this.regs[b + 1]! >>> 12) & 0xfffff) << 12).toString(16),
                fmt: this.regs[b + 1]! & 0x3f,
                swz: "0x" + ((this.regs[b + 3]! >>> 1) & 0xfff).toString(16),
                sign: (this.regs[b]! >>> 2) & 0xff,
                expAdj: signExtend6((this.regs[b + 3]! >>> 13) & 0x3f),
                d: [0, 1, 2, 3, 4, 5].map((k) => this.regs[b + k]! >>> 0),
              };
            });
          this.debugDrawTap({
            vs: vsKey,
            ps: psKey,
            prim: primType,
            n: numIndices,
            vte: "0x" + paClVteCntl.toString(16),
            vport: [bitsToF32(vp0), bitsToF32(vp1), bitsToF32(vp2), bitsToF32(vp3), bitsToF32(vp4), bitsToF32(vp5)],
            rts: colorSurfaces.map((s) => s.key),
            depth: depthSurface ? depthSurface.key : null,
            blend: rbBlendCtrls.slice(0, Math.max(1, colorSurfaces.length)).map((b) => "0x" + b.toString(16)),
            colorExpBias,
            psTex: psVar ? texInfo(psVar.translated.textureBindings) : [],
            vsTex: texInfo(vsVar.translated.textureBindings),
            psWgsl: psVar ? psVar.translated.wgsl : null,
            vsWgsl: vsVar.translated.wgsl,
            constsHash:
              this.debugConstsFor && (this.debugConstsFor.has(psKey) || this.debugConstsFor.has(vsKey))
                ? (() => {
                    const lo = this.exactHasher.hash(this.regs, 0x4000, 0x800);
                    return `0x${this.exactHasher.lastHi.toString(16).padStart(8, "0")}${lo.toString(16).padStart(8, "0")}`;
                  })()
                : undefined,
            constsCount:
              this.debugConstsFor && (this.debugConstsFor.has(psKey) || this.debugConstsFor.has(vsKey))
                ? 2048
                : undefined,
            boolsHash:
              this.debugConstsFor && (this.debugConstsFor.has(psKey) || this.debugConstsFor.has(vsKey))
                ? (() => {
                    const lo = this.exactHasher.hash(this.regs, 0x4900, 0x28);
                    return `0x${this.exactHasher.lastHi.toString(16).padStart(8, "0")}${lo.toString(16).padStart(8, "0")}`;
                  })()
                : undefined,
            boolsCount:
              this.debugConstsFor && (this.debugConstsFor.has(psKey) || this.debugConstsFor.has(vsKey))
                ? 40
                : undefined,
            vf:
              this.debugConstsFor && (this.debugConstsFor.has(psKey) || this.debugConstsFor.has(vsKey))
                ? vsVar.translated.usedVertexSlots.map((slot) => {
                    const vd0 = this.regs[0x4800 + slot * 2]!, vd1 = this.regs[0x4800 + slot * 2 + 1]!;
                    const ph = (vd0 & ~3) & 0x1fffffff;
                    const base = (this.memBaseOffset + ph) >>> 2;
                    const dwords = Math.min(1 << 20, (vd1 >>> 2) & 0xffffff);
                    const hash =
                      ph !== 0 && dwords > 0 && base + dwords <= wasmMemU32.length
                        ? this.exactHasher.hash(wasmMemU32, base, dwords)
                        : 0;
                    return {
                      slot,
                      phys: "0x" + ph.toString(16),
                      endian: vd1 & 3,
                      dwords,
                      hash: "0x" + hash.toString(16).padStart(8, "0"),
                      idxOff: sourceSelect === 2 ? indxOffset : 0,
                      n: numIndices,
                    };
                  })
                : undefined,
          });
        }
        if (this.curTraceThisFrame && primType !== 1 && this.curTraceDraws < 16) {
          this.curTraceDraws++;
          this.onLog(
            `[trace F${swapIdx} DRW#${this.curTraceDraws}] prim=${primType} src=${sourceSelect} n=${numIndices} em=${edramMode} rt=${rtW}x${rtHeight} cb=0x${colorBase.toString(16)} cf=${colorFmtNum} vte=0x${paClVteCntl.toString(16)} vp=(${bitsToF32(vp0).toFixed(1)},${bitsToF32(vp1).toFixed(1)},${bitsToF32(vp2).toFixed(1)},${bitsToF32(vp3).toFixed(1)}) sc=(${scX},${scY},${scW},${scH}) tex=${psTexBindings.length}/${vsTexBindings.length} vf=${vsVar.translated.usedVertexSlots.join(",")}`
          );
        }
  }

  private stageOversizedDrawSpillBuffer(
    wasmMemU32: Uint32Array,
    usedVSlots: number[],
    uniformU32: Uint32Array,
    vfBase: number
  ): GPUBuffer {
    const regs = this.regs;
    const memBaseDw = this.memBaseOffset >>> 2;
    const maxSlots = Math.min(usedVSlots.length, 16);
    const streams: Array<{ si: number; memDw: number; dwords: number; endian: number }> = [];
    let totalDw = 4;
    for (let si = 0; si < maxSlots; si++) {
      const slot = usedVSlots[si]!;
      const b = vfBase + si * 4;
      const rBase = 0x4800 + slot * 2;
      const vd0 = regs[rBase]!;
      const vd1 = regs[rBase + 1]!;
      if ((vd0 & 3) !== 3) {
        uniformU32[b + 1] = 0;
        continue;
      }
      const vPhys = (vd0 & ~3) & 0x1fffffff;
      const vEndian = vd1 & 3;
      const vDwords = Math.min(1 << 20, (vd1 >>> 2) & 0xffffff);
      if (vPhys === 0 || vDwords === 0) {
        uniformU32[b + 1] = 0;
        continue;
      }
      const byteLen = vDwords * 4;
      const vSnapByte = this.resolveSnapByteOff(vPhys, byteLen);
      const memDw = vSnapByte >= 0 ? (vSnapByte >>> 2) : (memBaseDw + (vPhys >>> 2));
      if (memDw + vDwords > wasmMemU32.length) {
        uniformU32[b + 1] = 0;
        continue;
      }
      if (this.snapshotRanges && vSnapByte < 0) this.touchSnapshotRange(vPhys, byteLen);
      streams.push({ si, memDw, dwords: vDwords, endian: vEndian });
      totalDw += vDwords;
    }
    const spillBuf = this.createTrackedBuffer({
      size: Math.max(16, totalDw * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.curFrameBuffers.push(spillBuf);
    let cursor = 4;
    for (let i = 0; i < streams.length; i++) {
      const s = streams[i]!;
      if (this.vtxStagingU32.length < s.dwords) {
        let nextLen = this.vtxStagingU32.length;
        while (nextLen < s.dwords) nextLen *= 2;
        this.vtxStagingU32 = new Uint32Array(nextLen);
      }
      this.vtxStagingU32.set(wasmMemU32.subarray(s.memDw, s.memDw + s.dwords), 0);
      const bytes = s.dwords * 4;
      this.device.queue.writeBuffer(spillBuf, cursor * 4, this.vtxStagingU32.buffer, 0, bytes);
      this.stats.vtxUploadBytesTotal += bytes;
      const b = vfBase + s.si * 4;
      uniformU32[b] = cursor;
      uniformU32[b + 1] = s.dwords;
      uniformU32[b + 2] = s.endian;
      cursor += s.dwords;
    }
    return spillBuf;
  }

  private stageVertexBuffers(
    wasmMemU32: Uint32Array,
    usedVSlots: number[],
    swapIdx: number,
    uniformU32: Uint32Array,
    vfBase: number
  ): GPUBuffer {
    if (this.benchLegacyVtxCache) {
      return this.stageVertexBuffersLegacy(wasmMemU32, usedVSlots, swapIdx, uniformU32, vfBase);
    }
    const regs = this.regs;
    const memBaseDw = this.memBaseOffset >>> 2;

    const maxDrawSlots = Math.min(usedVSlots.length, 16);
    const persistCap = this.vtxPersistCapDwords;
    const persistRisk = this.vtxCacheCursor + maxDrawSlots * (1 << 20) > persistCap;
    const maxSnapBound = this.benchLegacy ? Math.max(this.curFrameMaxSnapDw, 1 << 20) : this.curFrameMaxSnapDw;
    const snapRisk =
      this.snapRangeList.length > 0 &&
      this.vtxSnapRingCursor + maxDrawSlots * maxSnapBound > this.vtxSnapRingEnd;
    if (persistRisk || snapRisk) {
      let needPersistDw = 0;
      let needSnapDw = 0;
      let countedRanges: Set<number> | null = null;
      let countedKeys: Set<number> | null = null;
      if (snapRisk) {
        if (this.benchLegacy) {
          countedRanges = new Set<number>();
          countedKeys = new Set<number>();
        } else {
          this.snapRiskRangesScratch.clear();
          this.snapRiskKeysScratch.clear();
          countedRanges = this.snapRiskRangesScratch;
          countedKeys = this.snapRiskKeysScratch;
        }
      }
      const accountSnap = (
        snapHit: { cmdByte: number; rangeCmdByte: number; rangeBytes: number },
        reqDwords: number
      ): void => {
        const rangeDw = (snapHit.rangeBytes + 3) >>> 2;
        if (rangeDw <= WebGpuExecutor.VTX_SNAP_SLOT_DWORDS && rangeDw >= reqDwords) {
          if (
            !this.snapRangeSliceByKey.has(snapHit.rangeCmdByte) &&
            !countedRanges!.has(snapHit.rangeCmdByte)
          ) {
            countedRanges!.add(snapHit.rangeCmdByte);
            needSnapDw += rangeDw;
          }
          return;
        }
        const prev = this.snapVtxSliceByKey.get(snapHit.cmdByte);
        if ((!prev || prev.dwords < reqDwords) && !countedKeys!.has(snapHit.cmdByte)) {
          countedKeys!.add(snapHit.cmdByte);
          needSnapDw += reqDwords;
        }
      };

      for (let si = 0; si < maxDrawSlots; si++) {
        const rBase = 0x4800 + usedVSlots[si]! * 2;
        const vd0 = regs[rBase]!;
        if ((vd0 & 3) !== 3) continue;
        const vPhys = (vd0 & ~3) & 0x1fffffff;
        const vDwords = Math.min(1 << 20, (regs[rBase + 1]! >>> 2) & 0xffffff);
        if (vPhys === 0 || vDwords === 0) continue;
        const vStartDw = vPhys >>> 2;
        const vEndDw = vStartDw + vDwords;
        const blk = this.vtxByEnd.get(vEndDw);
        const snapHit = this.resolveSnapRange(vPhys, vDwords * 4);
        if (snapHit) {
          const blkSnapHit = blk ? this.resolveSnapRange(blk.startDw * 4, blk.dwords * 4) : null;
          const blkMatchesReq = Boolean(
            blk &&
              vStartDw >= blk.startDw &&
              blkSnapHit &&
              ((blkSnapHit.cmdByte + (vStartDw - blk.startDw) * 4) >>> 0) === snapHit.cmdByte
          );
          if (blkMatchesReq && blk && blkSnapHit) {
            if (snapRisk && blk.lastSwap === swapIdx && blk.lastSnapByte !== blkSnapHit.cmdByte) {
              accountSnap(blkSnapHit, blk.dwords);
            }
          } else if (this.prevSnapEndDws.has(vEndDw) && (!blk || vStartDw < blk.startDw)) {
            needPersistDw += vDwords;
          } else if (snapRisk) {
            accountSnap(snapHit, vDwords);
          }
          continue;
        }
        if (!blk || vStartDw < blk.startDw) {
          needPersistDw += vDwords;
        }
      }

      if (needSnapDw > WebGpuExecutor.VTX_SNAP_SLOT_DWORDS || needPersistDw > persistCap - 4) {
        return this.stageOversizedDrawSpillBuffer(wasmMemU32, usedVSlots, uniformU32, vfBase);
      }

      if (
        (needPersistDw > 0 && this.vtxCacheCursor + needPersistDw > persistCap) ||
        (needSnapDw > 0 && this.vtxSnapRingCursor + needSnapDw > this.vtxSnapRingEnd)
      ) {
        this.flushVtxSnapRing();
        this.curFrameBuffers.push(this.vtxCacheBuf!);
        this.vtxCacheBuf = this.createTrackedBuffer({
          size: this.vtxCacheCapDwords * 4,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.vtxCacheCursor = 4;
        const ringSlot = (swapIdx >>> 0) % 3;
        this.vtxSnapRingStart = persistCap + ringSlot * WebGpuExecutor.VTX_SNAP_SLOT_DWORDS;
        this.vtxSnapRingFlushed = this.vtxSnapRingStart;
        this.vtxSnapRingCursor = this.vtxSnapRingStart;
        this.vtxSnapRingEnd = this.vtxSnapRingStart + WebGpuExecutor.VTX_SNAP_SLOT_DWORDS;
        this.vtxCache.clear();
        this.vtxByEnd.clear();
        this.snapVtxSliceByKey.clear();
        this.snapRangeSliceByKey.clear();
        this.prevSnapEndDws.clear();
        this.curSnapEndDws.clear();
        this.g0BgCache.clear();
      }
    }

    const stageSnapTransient = (
      snapHit: { cmdByte: number; rangeCmdByte: number; rangeBytes: number },
      reqMemDw: number,
      reqDwords: number
    ): number => {
      const rangeDw = (snapHit.rangeBytes + 3) >>> 2;
      const rangeMemDw = snapHit.rangeCmdByte >>> 2;
      if (
        rangeDw <= WebGpuExecutor.VTX_SNAP_SLOT_DWORDS &&
        rangeDw >= reqDwords &&
        rangeMemDw + rangeDw <= wasmMemU32.length
      ) {
        let rangeRec = this.snapRangeSliceByKey.get(snapHit.rangeCmdByte);
        if (!rangeRec) {
          if (this.vtxSnapRingCursor + rangeDw > this.vtxSnapRingEnd) return -1;
          const sliceDw = this.vtxSnapRingCursor;
          this.vtxSnapRingCursor += rangeDw;
          if (this.batchRingUploadsActive) {
            const dst = sliceDw - this.vtxSnapRingStart;
            if (rangeDw <= 32) {
              for (let k = 0; k < rangeDw; k++) this.vtxSnapRingStagingU32[dst + k] = wasmMemU32[rangeMemDw + k]!;
            } else {
              this.vtxSnapRingStagingU32.set(wasmMemU32.subarray(rangeMemDw, rangeMemDw + rangeDw), dst);
            }
            this.stats.vtxUploadBytesTotal += rangeDw * 4;
          } else {
            this.uploadVtxSlice(wasmMemU32, rangeMemDw, sliceDw, rangeDw);
          }
          rangeRec = { sliceDw, dwords: rangeDw };
          this.snapRangeSliceByKey.set(snapHit.rangeCmdByte, rangeRec);
        }
        return rangeRec.sliceDw + ((snapHit.cmdByte - snapHit.rangeCmdByte) >>> 2);
      }
      let snapRec = this.snapVtxSliceByKey.get(snapHit.cmdByte);
      if (!snapRec || snapRec.dwords < reqDwords) {
        if (this.vtxSnapRingCursor + reqDwords > this.vtxSnapRingEnd) return -1;
        const sliceDw = this.vtxSnapRingCursor;
        this.vtxSnapRingCursor += reqDwords;
        if (this.batchRingUploadsActive) {
          const dst = sliceDw - this.vtxSnapRingStart;
          if (reqDwords <= 32) {
            for (let k = 0; k < reqDwords; k++) this.vtxSnapRingStagingU32[dst + k] = wasmMemU32[reqMemDw + k]!;
          } else {
            this.vtxSnapRingStagingU32.set(wasmMemU32.subarray(reqMemDw, reqMemDw + reqDwords), dst);
          }
          this.stats.vtxUploadBytesTotal += reqDwords * 4;
        } else {
          this.uploadVtxSlice(wasmMemU32, reqMemDw, sliceDw, reqDwords);
        }
        snapRec = { sliceDw, dwords: reqDwords };
        this.snapVtxSliceByKey.set(snapHit.cmdByte, snapRec);
      }
      return snapRec.sliceDw;
    };

    const shadowU32 = this.ensureVtxShadowU32();
    for (let si = 0; si < usedVSlots.length; si++) {
      if (si >= 16) continue;
      const slot = usedVSlots[si]!;
      const b = vfBase + si * 4;
      const rBase = 0x4800 + slot * 2;
      const vd0 = regs[rBase]!;
      const vd1 = regs[rBase + 1]!;
      if ((vd0 & 3) !== 3) {
        uniformU32[b + 1] = 0;
        continue;
      }
      const vPhys = (vd0 & ~3) & 0x1fffffff;
      const vEndian = vd1 & 3;
      const vDwords = Math.min(1 << 20, (vd1 >>> 2) & 0xffffff);
      if (vPhys === 0 || vDwords === 0) {
        uniformU32[b + 1] = 0;
        continue;
      }
      const vStartDw = vPhys >>> 2;
      const byteLen = vDwords * 4;
      const snapHit = this.resolveSnapRange(vPhys, byteLen);
      const vSnapByte = snapHit ? snapHit.cmdByte : -1;
      const memDw = vSnapByte >= 0 ? (vSnapByte >>> 2) : (memBaseDw + vStartDw);
      if (memDw + vDwords > wasmMemU32.length) {
        uniformU32[b + 1] = 0;
        continue;
      }
      if (this.snapshotRanges && vSnapByte < 0) this.touchSnapshotRange(vPhys, byteLen);

      const vEndDw = vStartDw + vDwords;
      let block = this.vtxByEnd.get(vEndDw);
      let baseDw: number;
      if (vSnapByte >= 0) this.curSnapEndDws.add(vEndDw);
      const blkSnapHit = block && vSnapByte >= 0 ? this.resolveSnapRange(block.startDw * 4, block.dwords * 4) : null;
      const blkSnapByte = blkSnapHit ? blkSnapHit.cmdByte : -1;
      const blkSnapMatchesReq =
        vSnapByte < 0 ||
        (block !== undefined &&
          blkSnapByte >= 0 &&
          ((blkSnapByte + (vStartDw - block.startDw) * 4) >>> 0) === (vSnapByte >>> 0));

      if (block && vStartDw >= block.startDw && blkSnapMatchesReq) {
        const blkMemDw = blkSnapByte >= 0 ? (blkSnapByte >>> 2) : (memBaseDw + block.startDw);
        if (block.lastSwap !== swapIdx) {
          if (block.gpuBaseDw + block.dwords <= shadowU32.length) {
            const runs = this.dirtyPageRunsScratch;
            const runCount = this.vtxMemComparer.diffDirtyPages(
              wasmMemU32,
              blkMemDw,
              block.dwords,
              shadowU32,
              block.gpuBaseDw,
              runs,
              undefined,
              !this.benchLegacy
            );
            for (let ri = 0; ri < runCount; ri++) {
              const runOff = runs[ri * 2]!;
              const runLen = runs[ri * 2 + 1]!;
              this.uploadVtxSlice(wasmMemU32, blkMemDw + runOff, block.gpuBaseDw + runOff, runLen);
            }
            if (runCount > 0) block.mutatedCount++;
          } else {
            this.uploadVtxSlice(wasmMemU32, blkMemDw, block.gpuBaseDw, block.dwords);
          }
          block.lastSwap = swapIdx;
          block.lastSnapByte = blkSnapByte;
          baseDw = block.gpuBaseDw + (vStartDw - block.startDw);
        } else if (blkSnapHit && block.lastSnapByte !== blkSnapByte) {
          const stagedDw = stageSnapTransient(blkSnapHit, blkMemDw, block.dwords);
          if (stagedDw < 0) {
            return this.stageOversizedDrawSpillBuffer(wasmMemU32, usedVSlots, uniformU32, vfBase);
          }
          baseDw = stagedDw + (vStartDw - block.startDw);
        } else {
          baseDw = block.gpuBaseDw + (vStartDw - block.startDw);
        }
      } else if (snapHit && !this.prevSnapEndDws.has(vEndDw)) {
        const stagedDw = stageSnapTransient(snapHit, memDw, vDwords);
        if (stagedDw < 0) {
          return this.stageOversizedDrawSpillBuffer(wasmMemU32, usedVSlots, uniformU32, vfBase);
        }
        baseDw = stagedDw;
      } else if (snapHit && block && vStartDw >= block.startDw) {
        const stagedDw = stageSnapTransient(snapHit, memDw, vDwords);
        if (stagedDw < 0) {
          return this.stageOversizedDrawSpillBuffer(wasmMemU32, usedVSlots, uniformU32, vfBase);
        }
        baseDw = stagedDw;
      } else {
        if (this.vtxCacheCursor + vDwords > persistCap) {
          return this.stageOversizedDrawSpillBuffer(wasmMemU32, usedVSlots, uniformU32, vfBase);
        }
        const gpuBaseDw = this.vtxCacheCursor;
        this.vtxCacheCursor += vDwords;
        this.uploadVtxSlice(wasmMemU32, memDw, gpuBaseDw, vDwords);
        if (gpuBaseDw + vDwords <= shadowU32.length) {
          shadowU32.set(wasmMemU32.subarray(memDw, memDw + vDwords), gpuBaseDw);
        }
        block = {
          startDw: vStartDw,
          endDw: vEndDw,
          dwords: vDwords,
          gpuBaseDw,
          hash: 0,
          pageHashes: null,
          lastSwap: swapIdx,
          lastSnapByte: vSnapByte,
          mutatedCount: 0,
        };
        this.vtxByEnd.set(vEndDw, block);
        baseDw = gpuBaseDw;
      }

      uniformU32[b] = baseDw;
      uniformU32[b + 1] = vDwords;
      uniformU32[b + 2] = vEndian;
    }
    return this.vtxCacheBuf!;
  }

  private uploadVtxSlice(wasmMemU32: Uint32Array, srcDw: number, dstGpuDw: number, lenDw: number): void {
    if (this.vtxStagingU32.length < lenDw) {
      let nextLen = this.vtxStagingU32.length;
      while (nextLen < lenDw) nextLen *= 2;
      this.vtxStagingU32 = new Uint32Array(nextLen);
    }
    this.vtxStagingU32.set(wasmMemU32.subarray(srcDw, srcDw + lenDw), 0);
    const bytes = lenDw * 4;
    this.device.queue.writeBuffer(this.vtxCacheBuf!, dstGpuDw * 4, this.vtxStagingU32.buffer, 0, bytes);
    this.stats.vtxUploadBytesTotal += bytes;
  }

  private stageVertexBuffersLegacy(
    wasmMemU32: Uint32Array,
    usedVSlots: number[],
    swapIdx: number,
    uniformU32: Uint32Array,
    vfBase: number
  ): GPUBuffer {
    const regs = this.regs;
    let maxDrawVtxDwords = 0;
    for (let si = 0; si < usedVSlots.length; si++) {
      const rBase = 0x4800 + usedVSlots[si]! * 2;
      if ((regs[rBase]! & 3) !== 3) continue;
      maxDrawVtxDwords += Math.min(1 << 20, (regs[rBase + 1]! >>> 2) & 0xffffff);
    }
    if (this.vtxCacheCursor + maxDrawVtxDwords > this.vtxCacheCapDwords) {
      this.curFrameBuffers.push(this.vtxCacheBuf!);
      this.vtxCacheBuf = this.createTrackedBuffer({
        size: this.vtxCacheCapDwords * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.vtxCacheCursor = 4;
      this.vtxCache.clear();
      this.vtxByEnd.clear();
      this.snapVtxSliceByKey.clear();
      this.prevSnapEndDws.clear();
      this.curSnapEndDws.clear();
      this.g0BgCache.clear();
    }
    for (let si = 0; si < usedVSlots.length; si++) {
      if (si >= 16) continue;
      const slot = usedVSlots[si]!;
      const b = vfBase + si * 4;
      const rBase = 0x4800 + slot * 2;
      const vd0 = regs[rBase]!;
      const vd1 = regs[rBase + 1]!;
      if ((vd0 & 3) !== 3) {
        uniformU32[b + 1] = 0;
        continue;
      }
      const vPhys = (vd0 & ~3) & 0x1fffffff;
      const vEndian = vd1 & 3;
      const vDwords = Math.min(1 << 20, (vd1 >>> 2) & 0xffffff);
      if (vPhys === 0 || vDwords === 0) {
        uniformU32[b + 1] = 0;
        continue;
      }
      const physKey = vPhys >>> 2;
      const headVtx = this.vtxCache.get(physKey);
      let cachedVtx:
        | { baseDw: number; hash: number; lastSwap: number; dwords: number; next?: unknown }
        | undefined = headVtx;
      while (cachedVtx && cachedVtx.dwords !== vDwords) {
        cachedVtx = cachedVtx.next as typeof cachedVtx;
      }
      let baseDw: number;
      const byteLen = vDwords * 4;
      const vSnapByte = this.resolveSnapByteOff(vPhys, byteLen);
      if (cachedVtx && cachedVtx.lastSwap === swapIdx && !this.snapshotRanges && vSnapByte < 0) {
        baseDw = cachedVtx.baseDw;
      } else {
        const memDw = vSnapByte >= 0 ? (vSnapByte >>> 2) : ((this.memBaseOffset + vPhys) >>> 2);
        if (memDw + vDwords > wasmMemU32.length) {
          uniformU32[b + 1] = 0;
          continue;
        }
        if (vSnapByte < 0) this.touchSnapshotRange(vPhys, byteLen);
        const vHash = this.hashU32Fast(wasmMemU32, memDw, vDwords);
        if (cachedVtx && cachedVtx.hash === vHash) {
          cachedVtx.lastSwap = swapIdx;
          baseDw = cachedVtx.baseDw;
        } else {
          baseDw = this.vtxCacheCursor;
          this.vtxCacheCursor += vDwords;
          this.uploadVtxSlice(wasmMemU32, memDw, baseDw, vDwords);
          if (cachedVtx) {
            cachedVtx.baseDw = baseDw;
            cachedVtx.hash = vHash;
            cachedVtx.lastSwap = swapIdx;
          } else {
            this.vtxCache.set(physKey, {
              baseDw,
              hash: vHash,
              lastSwap: swapIdx,
              dwords: vDwords,
              next: headVtx,
            });
          }
        }
      }
      uniformU32[b] = baseDw;
      uniformU32[b + 1] = vDwords;
      uniformU32[b + 2] = vEndian;
    }
    return this.vtxCacheBuf!;
  }

  private stageIndexBuffer(
    wasmMemU8: Uint8Array,
    wasmMemU32: Uint32Array,
    primType: number,
    sourceSelect: number,
    isRectList: boolean,
    indexSizeIs32: boolean,
    numIndices: number,
    dmaBase: number,
    dmaSize: number,
    indxOffset: number,
    multiPrimReset: boolean,
    primResetIdx: number,
    swapIdx: number
  ): GPUBuffer {
    let isIndexed = false;
    let indexByteOffset = 0;
    let indexCount = numIndices;
    let indexFormat: GPUIndexFormat = "uint32";
    let topology: GPUPrimitiveTopology = "triangle-list";

    if (primType === 8) {
      topology = "triangle-list";
      indexCount = Math.floor(numIndices / 3) * 6;
      isIndexed = false;
    } else if (primType === 6) {
      topology = "triangle-strip";
    } else if (primType === 2) {
      topology = "line-list";
    } else if (primType === 1) {
      topology = "point-list";
    }

    if (sourceSelect === 0 && !isRectList) {
      const ibPhys = dmaBase & 0x1fffffff;
      const ibSwap = (dmaSize >>> 30) & 3;
      const ibBytes = numIndices * (indexSizeIs32 ? 4 : 2);
      const ibSnapByte = this.resolveSnapByteOff(ibPhys, ibBytes);
      const ibMemByte = ibSnapByte >= 0 ? ibSnapByte : ((this.memBaseOffset + ibPhys) >>> 0);
      if (ibSnapByte < 0) this.touchSnapshotRange(ibPhys, ibBytes);
      const primResetKey = multiPrimReset ? ((indexSizeIs32 ? (primResetIdx & 0xffffff) : (primResetIdx & 0xffff)) | 0x1000000) : 0;

      if (!this.benchLegacy && !this.benchLegacyVtxCache && ibSnapByte >= 0) {
        const snapBucket = this.snapIdxSliceByKey.get(ibSnapByte);
        if (snapBucket) {
          for (let si = 0; si < snapBucket.length; si++) {
            const se = snapBucket[si]!;
            if (
              se.numIndices === numIndices &&
              se.is32 === indexSizeIs32 &&
              se.ibSwap === ibSwap &&
              se.indxOffset === indxOffset &&
              se.primResetKey === primResetKey &&
              se.primType === primType
            ) {
              this.stIdxIsIndexed = true;
              this.stIdxByteOffset = se.byteOffset;
              this.stIdxCount = se.count;
              this.stIdxFormat = "uint32";
              this.stIdxTopology = se.topology;
              return this.idxCacheBuf!;
            }
          }
        }
      }

      const idxBucket = this.idxCache.get(ibPhys);
      let cachedIdx:
        | {
            numIndices: number;
            is32: boolean;
            ibSwap: number;
            indxOffset: number;
            primResetKey: number;
            primType: number;
            byteOffset: number;
            count: number;
            hash: number;
            hashHi: number;
            rawShadowDw: number;
            rawDwLen: number;
            lastSwap: number;
            lastSnapByte: number;
          }
        | undefined = undefined;
      if (idxBucket) {
        for (let bi = 0; bi < idxBucket.length; bi++) {
          const e = idxBucket[bi]!;
          if (
            e.numIndices === numIndices &&
            e.is32 === indexSizeIs32 &&
            e.ibSwap === ibSwap &&
            e.indxOffset === indxOffset &&
            e.primResetKey === primResetKey &&
            e.primType === primType &&
            (ibSnapByte < 0 || e.lastSwap !== swapIdx || e.lastSnapByte === ibSnapByte)
          ) {
            cachedIdx = e;
            break;
          }
        }
      }
      if (cachedIdx && cachedIdx.lastSwap === swapIdx && !this.snapshotRanges) {
        indexByteOffset = cachedIdx.byteOffset;
        indexCount = cachedIdx.count;
        if (primType === 13 || (primType === 5 && numIndices >= 3)) topology = "triangle-list";
        isIndexed = true;
        indexFormat = "uint32";
      } else {
        const estOutCnt =
          primType === 13
            ? Math.floor(numIndices / 4) * 6
            : primType === 5 && numIndices >= 3
              ? (numIndices - 2) * 3
              : numIndices;
        const startDw = ibMemByte >>> 2;
        const endDw = (ibMemByte + ibBytes + 3) >>> 2;
        const hashDw = Math.max(1, endDw - startDw);
        const useIdxMemCmp = !this.benchLegacy && !this.benchLegacyVtxCache;
        const idxShadowU32 = useIdxMemCmp ? this.ensureIdxShadowU32() : null;
        let idxHit = false;
        let iHash = 0;
        let iHashHi = 0;
        if (
          useIdxMemCmp &&
          idxShadowU32 &&
          cachedIdx &&
          cachedIdx.rawShadowDw >= 0 &&
          cachedIdx.rawDwLen === hashDw &&
          startDw + hashDw <= wasmMemU32.length
        ) {
          idxHit = this.idxMemComparer.equals(wasmMemU32, startDw, idxShadowU32, cachedIdx.rawShadowDw, hashDw);
        } else {
          const skipSnapHash =
            useIdxMemCmp &&
            !cachedIdx &&
            ((ibSnapByte >= 0 && this.idxSnapRingCursor + estOutCnt <= this.idxSnapRingEnd) ||
              (idxShadowU32 !== null &&
                this.idxShadowCursor + hashDw <= idxShadowU32.length &&
                startDw + hashDw <= wasmMemU32.length));
          if (!skipSnapHash) {
            iHash = this.benchLegacyVtxCache
              ? this.hashU32Fast(wasmMemU32, startDw, Math.max(1, (ibBytes + 3) >>> 2))
              : this.exactHasher.hash(wasmMemU32, startDw, hashDw, 32, !this.benchLegacy);
            iHashHi = this.benchLegacyVtxCache ? 0 : this.exactHasher.lastHi;
            if (cachedIdx && cachedIdx.hash === iHash && cachedIdx.hashHi === iHashHi) {
              idxHit = true;
            }
          }
        }
        if (idxHit && cachedIdx) {
          cachedIdx.lastSwap = swapIdx;
          cachedIdx.lastSnapByte = ibSnapByte;
          indexByteOffset = cachedIdx.byteOffset;
          indexCount = cachedIdx.count;
          if (primType === 13 || (primType === 5 && numIndices >= 3)) topology = "triangle-list";
          isIndexed = true;
          indexFormat = "uint32";
        } else {
          let rawIndices: Uint32Array;
          if (this.benchLegacy) {
            rawIndices = new Uint32Array(numIndices);
          } else {
            if (this.idxRawScratchU32.length < numIndices) {
              let nextLen = this.idxRawScratchU32.length;
              while (nextLen < numIndices) nextLen *= 2;
              this.idxRawScratchU32 = new Uint32Array(nextLen);
            }
            rawIndices = this.idxRawScratchU32;
          }
          if (indexSizeIs32) {
            const reset32 = primResetIdx >>> 0;
            const reset24 = reset32 & 0xffffff;
            for (let k = 0; k < numIndices; k++) {
              const p = ibMemByte + k * 4;
              if (p + 3 < wasmMemU8.length) {
                let w = wasmMemU8[p]! | (wasmMemU8[p + 1]! << 8) | (wasmMemU8[p + 2]! << 16) | (wasmMemU8[p + 3]! << 24);
                if (ibSwap === 2) w = ((w & 0xff) << 24) | ((w & 0xff00) << 8) | ((w >>> 8) & 0xff00) | ((w >>> 24) & 0xff);
                else if (ibSwap === 1) w = ((w & 0x00ff00ff) << 8) | ((w >>> 8) & 0x00ff00ff);
                w = w >>> 0;
                const w24 = w & 0xffffff;
                rawIndices[k] =
                  multiPrimReset && (w === reset32 || w24 === reset24 || w === 0xffffffff)
                    ? 0xffffffff
                    : ((w24 + indxOffset) >>> 0);
              } else {
                rawIndices[k] = 0;
              }
            }
          } else {
            const reset16 = primResetIdx & 0xffff;
            for (let k = 0; k < numIndices; k++) {
              const p = ibMemByte + k * 2;
              if (p + 1 < wasmMemU8.length) {
                let h = wasmMemU8[p]! | (wasmMemU8[p + 1]! << 8);
                if (ibSwap === 1 || ibSwap === 2) h = ((h & 0xff) << 8) | ((h >>> 8) & 0xff);
                rawIndices[k] =
                  multiPrimReset && h === reset16
                    ? 0xffffffff
                    : ((h + indxOffset) >>> 0);
              } else {
                rawIndices[k] = 0;
              }
            }
          }
          let finalIndices = rawIndices;
          let cnt = numIndices;
          if (primType === 13) {
            const quads = Math.floor(numIndices / 4);
            cnt = quads * 6;
            if (this.benchLegacy) {
              finalIndices = new Uint32Array(cnt);
            } else {
              if (this.idxExpScratchU32.length < cnt) {
                let nextLen = this.idxExpScratchU32.length;
                while (nextLen < cnt) nextLen *= 2;
                this.idxExpScratchU32 = new Uint32Array(nextLen);
              }
              finalIndices = this.idxExpScratchU32;
            }
            for (let q = 0; q < quads; q++) {
              finalIndices[q * 6 + 0] = rawIndices[q * 4 + 0]!;
              finalIndices[q * 6 + 1] = rawIndices[q * 4 + 1]!;
              finalIndices[q * 6 + 2] = rawIndices[q * 4 + 2]!;
              finalIndices[q * 6 + 3] = rawIndices[q * 4 + 0]!;
              finalIndices[q * 6 + 4] = rawIndices[q * 4 + 2]!;
              finalIndices[q * 6 + 5] = rawIndices[q * 4 + 3]!;
            }
            topology = "triangle-list";
          } else if (primType === 5 && numIndices >= 3) {
            const tris = numIndices - 2;
            cnt = tris * 3;
            if (this.benchLegacy) {
              finalIndices = new Uint32Array(cnt);
            } else {
              if (this.idxExpScratchU32.length < cnt) {
                let nextLen = this.idxExpScratchU32.length;
                while (nextLen < cnt) nextLen *= 2;
                this.idxExpScratchU32 = new Uint32Array(nextLen);
              }
              finalIndices = this.idxExpScratchU32;
            }
            for (let t = 0; t < tris; t++) {
              finalIndices[t * 3 + 0] = rawIndices[0]!;
              finalIndices[t * 3 + 1] = rawIndices[t + 1]!;
              finalIndices[t * 3 + 2] = rawIndices[t + 2]!;
            }
            topology = "triangle-list";
          }
          if (!this.benchLegacyVtxCache && ibSnapByte >= 0 && this.idxSnapRingCursor + cnt <= this.idxSnapRingEnd) {
            const slotDw = this.idxSnapRingCursor;
            indexByteOffset = slotDw * 4;
            this.idxSnapRingCursor += cnt;
            if (this.batchRingUploadsActive) {
              const dst = slotDw - this.idxSnapRingStart;
              if (cnt <= 32) {
                for (let k = 0; k < cnt; k++) this.idxSnapRingStagingU32[dst + k] = finalIndices[k]!;
              } else {
                this.idxSnapRingStagingU32.set(finalIndices.subarray(0, cnt), dst);
              }
            } else {
              this.device.queue.writeBuffer(this.idxCacheBuf!, indexByteOffset, finalIndices.buffer, 0, cnt * 4);
            }
            if (!this.benchLegacy) {
              const rec = {
                numIndices,
                is32: indexSizeIs32,
                ibSwap,
                indxOffset,
                primResetKey,
                primType,
                byteOffset: indexByteOffset,
                count: cnt,
                topology,
              };
              const sb = this.snapIdxSliceByKey.get(ibSnapByte);
              if (sb) sb.push(rec);
              else this.snapIdxSliceByKey.set(ibSnapByte, [rec]);
            }
          } else if (!this.benchLegacyVtxCache && cachedIdx && cachedIdx.lastSwap !== swapIdx && cachedIdx.count === cnt) {
            indexByteOffset = cachedIdx.byteOffset;
            this.device.queue.writeBuffer(this.idxCacheBuf!, indexByteOffset, finalIndices.buffer, 0, cnt * 4);
            cachedIdx.hash = iHash;
            cachedIdx.hashHi = iHashHi;
            if (idxShadowU32 && cachedIdx.rawShadowDw >= 0 && cachedIdx.rawDwLen === hashDw && startDw + hashDw <= wasmMemU32.length) {
              idxShadowU32.set(wasmMemU32.subarray(startDw, startDw + hashDw), cachedIdx.rawShadowDw);
            }
            cachedIdx.lastSwap = swapIdx;
            cachedIdx.lastSnapByte = ibSnapByte;
          } else if (
            !this.benchLegacyVtxCache &&
            cachedIdx &&
            cachedIdx.lastSwap === swapIdx &&
            this.idxSnapRingCursor + cnt <= this.idxSnapRingEnd
          ) {
            const slotDw = this.idxSnapRingCursor;
            indexByteOffset = slotDw * 4;
            this.idxSnapRingCursor += cnt;
            if (this.batchRingUploadsActive) {
              const dst = slotDw - this.idxSnapRingStart;
              if (cnt <= 32) {
                for (let k = 0; k < cnt; k++) this.idxSnapRingStagingU32[dst + k] = finalIndices[k]!;
              } else {
                this.idxSnapRingStagingU32.set(finalIndices.subarray(0, cnt), dst);
              }
            } else {
              this.device.queue.writeBuffer(this.idxCacheBuf!, indexByteOffset, finalIndices.buffer, 0, cnt * 4);
            }
          } else {
            const idxCap = this.benchLegacyVtxCache
              ? WebGpuExecutor.IDX_CACHE_CAP_DWORDS
              : WebGpuExecutor.IDX_PERSISTENT_CAP_DWORDS;
            if (this.idxCacheCursor + cnt > idxCap) {
              this.flushIdxSnapRing();
              this.curFrameBuffers.push(this.idxCacheBuf!);
              this.idxCacheBuf = this.createTrackedBuffer({
                size: WebGpuExecutor.IDX_CACHE_CAP_DWORDS * 4,
                usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
              });
              this.idxCacheCursor = 4;
              this.idxShadowCursor = 0;
              const idxRingSlot = (swapIdx >>> 0) % 3;
              this.idxSnapRingStart = WebGpuExecutor.IDX_PERSISTENT_CAP_DWORDS + idxRingSlot * WebGpuExecutor.IDX_SNAP_SLOT_DWORDS;
              this.idxSnapRingFlushed = this.idxSnapRingStart;
              this.idxSnapRingCursor = this.idxSnapRingStart;
              this.idxSnapRingEnd = this.idxSnapRingStart + WebGpuExecutor.IDX_SNAP_SLOT_DWORDS;
              this.idxCache.clear();
              this.quadIdxCache.clear();
              this.snapIdxSliceByKey.clear();
              cachedIdx = undefined;
            }
            indexByteOffset = this.idxCacheCursor * 4;
            this.idxCacheCursor += cnt;
            this.device.queue.writeBuffer(this.idxCacheBuf!, indexByteOffset, finalIndices.buffer, 0, cnt * 4);
            if (cachedIdx) {
              cachedIdx.byteOffset = indexByteOffset;
              cachedIdx.count = cnt;
              cachedIdx.hash = iHash;
              cachedIdx.hashHi = iHashHi;
              if (idxShadowU32 && cachedIdx.rawShadowDw >= 0 && cachedIdx.rawDwLen === hashDw && startDw + hashDw <= wasmMemU32.length) {
                idxShadowU32.set(wasmMemU32.subarray(startDw, startDw + hashDw), cachedIdx.rawShadowDw);
              }
              cachedIdx.lastSwap = swapIdx;
              cachedIdx.lastSnapByte = ibSnapByte;
            } else {
              let rawShadowDw = -1;
              if (idxShadowU32 && this.idxShadowCursor + hashDw <= idxShadowU32.length && startDw + hashDw <= wasmMemU32.length) {
                rawShadowDw = this.idxShadowCursor;
                this.idxShadowCursor += hashDw;
                idxShadowU32.set(wasmMemU32.subarray(startDw, startDw + hashDw), rawShadowDw);
              }
              const entry = {
                numIndices,
                is32: indexSizeIs32,
                ibSwap,
                indxOffset,
                primResetKey,
                primType,
                byteOffset: indexByteOffset,
                count: cnt,
                hash: iHash,
                hashHi: iHashHi,
                rawShadowDw,
                rawDwLen: rawShadowDw >= 0 ? hashDw : 0,
                lastSwap: swapIdx,
                lastSnapByte: ibSnapByte,
              };
              const b = this.idxCache.get(ibPhys);
              if (b) b.push(entry);
              else this.idxCache.set(ibPhys, [entry]);
            }
          }
          indexCount = cnt;
          isIndexed = true;
          indexFormat = "uint32";
        }
      }
    } else if (primType === 13) {
      const quads = Math.floor(numIndices / 4);
      let cachedIdx = this.quadIdxCache.get(quads);
      if (!cachedIdx) {
        const cnt = quads * 6;
        let finalIndices: Uint32Array;
        if (this.benchLegacy) {
          finalIndices = new Uint32Array(cnt);
        } else {
          if (this.idxExpScratchU32.length < cnt) {
            let nextLen = this.idxExpScratchU32.length;
            while (nextLen < cnt) nextLen *= 2;
            this.idxExpScratchU32 = new Uint32Array(nextLen);
          }
          finalIndices = this.idxExpScratchU32;
        }
        for (let q = 0; q < quads; q++) {
          finalIndices[q * 6 + 0] = q * 4 + 0;
          finalIndices[q * 6 + 1] = q * 4 + 1;
          finalIndices[q * 6 + 2] = q * 4 + 2;
          finalIndices[q * 6 + 3] = q * 4 + 0;
          finalIndices[q * 6 + 4] = q * 4 + 2;
          finalIndices[q * 6 + 5] = q * 4 + 3;
        }
        const quadIdxCap = this.benchLegacyVtxCache
          ? WebGpuExecutor.IDX_CACHE_CAP_DWORDS
          : WebGpuExecutor.IDX_PERSISTENT_CAP_DWORDS;
        if (this.idxCacheCursor + cnt > quadIdxCap) {
          this.flushIdxSnapRing();
          this.curFrameBuffers.push(this.idxCacheBuf!);
          this.idxCacheBuf = this.createTrackedBuffer({
            size: WebGpuExecutor.IDX_CACHE_CAP_DWORDS * 4,
            usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
          });
          this.idxCacheCursor = 4;
          this.idxShadowCursor = 0;
          const qRingSlot = (swapIdx >>> 0) % 3;
          this.idxSnapRingStart = WebGpuExecutor.IDX_PERSISTENT_CAP_DWORDS + qRingSlot * WebGpuExecutor.IDX_SNAP_SLOT_DWORDS;
          this.idxSnapRingFlushed = this.idxSnapRingStart;
          this.idxSnapRingCursor = this.idxSnapRingStart;
          this.idxSnapRingEnd = this.idxSnapRingStart + WebGpuExecutor.IDX_SNAP_SLOT_DWORDS;
          this.idxCache.clear();
          this.quadIdxCache.clear();
          this.snapIdxSliceByKey.clear();
        }
        const byteOffset = this.idxCacheCursor * 4;
        this.idxCacheCursor += cnt;
        this.device.queue.writeBuffer(this.idxCacheBuf!, byteOffset, finalIndices.buffer, 0, cnt * 4);
        cachedIdx = { byteOffset, count: cnt, hash: quads, lastSwap: swapIdx };
        this.quadIdxCache.set(quads, cachedIdx);
      }
      indexByteOffset = cachedIdx.byteOffset;
      indexCount = cachedIdx.count;
      isIndexed = true;
      topology = "triangle-list";
    }

    this.stIdxIsIndexed = isIndexed;
    this.stIdxByteOffset = indexByteOffset;
    this.stIdxCount = indexCount;
    this.stIdxFormat = indexFormat;
    this.stIdxTopology = topology;
    return this.idxCacheBuf!;
  }

  private lookupOrCreatePipeline(
    vsRec: RawShaderRecord,
    psRec: RawShaderRecord | undefined,
    vsVar: { translated: TranslatedXenosShader; module: GPUShaderModule },
    psVar: { translated: TranslatedXenosShader; module: GPUShaderModule } | null,
    isRectList: boolean,
    interpCount: number,
    colorSurfaces: EdramColorSurface[],
    depthSurface: EdramDepthSurface | null,
    topology: GPUPrimitiveTopology,
    isIndexed: boolean,
    indexFormat: GPUIndexFormat,
    paSuScModeCntl: number,
    rbDepthControl: number,
    rbStencilRefMask: number,
    rbColorMask: number,
    bc0: number,
    bc1: number,
    bc2: number,
    bc3: number,
    sampleCount: number,
    alphaToCoverage: boolean,
    depthBias = 0,
    depthBiasSlope = 0,
    vsVteKey = 0,
    psSpecKey = 0
  ): PipelineRecord {
    const cullFront = (paSuScModeCntl & 1) !== 0;
    const cullBack = ((paSuScModeCntl >>> 1) & 1) !== 0;
    const frontCw = ((paSuScModeCntl >>> 2) & 1) !== 0;
    const cullMode: GPUCullMode =
      isRectList || (cullFront && cullBack) ? "none" : cullBack ? "back" : cullFront ? "front" : "none";
    const frontFace: GPUFrontFace = frontCw ? "cw" : "ccw";

    const zEnable = ((rbDepthControl >>> 1) & 1) !== 0;
    const zWrite = ((rbDepthControl >>> 2) & 1) !== 0;
    const stencilEnable = (rbDepthControl & 1) !== 0;
    const zFunc = (rbDepthControl >>> 4) & 7;
    const hasDepth = depthSurface !== null;
    const effZKey = hasDepth ? ((zEnable ? zFunc + 1 : 0) | (zWrite ? 16 : 0)) : -1;
    let effSt0 = 0;
    let effSt1 = 0;
    if (hasDepth && stencilEnable) {
      const bfEn = ((rbDepthControl >>> 7) & 1) !== 0;
      effSt0 = bfEn ? rbDepthControl >>> 7 : (rbDepthControl >>> 7) & 0x1fff;
      effSt1 = (rbStencilRefMask >>> 8) & 0xffff;
    }
    const mrtLen = colorSurfaces.length;
    const fmt0 = mrtLen > 0 ? colorSurfaces[0]!.format : null;
    const fmt1 = mrtLen > 1 ? colorSurfaces[1]!.format : null;
    const fmt2 = mrtLen > 2 ? colorSurfaces[2]!.format : null;
    const fmt3 = mrtLen > 3 ? colorSurfaces[3]!.format : null;
    const effColorMask = mrtLen > 0 ? rbColorMask & ((1 << (mrtLen * 4)) - 1) : 0;
    const effB0 = mrtLen > 0 ? normalizeBlendControl(bc0, fmt0) : 0;
    const effB1 = mrtLen > 1 ? normalizeBlendControl(bc1, fmt1) : 0;
    const effB2 = mrtLen > 2 ? normalizeBlendControl(bc2, fmt2) : 0;
    const effB3 = mrtLen > 3 ? normalizeBlendControl(bc3, fmt3) : 0;
    const stripKey = topology === "triangle-strip" && isIndexed ? indexFormat : "";

    if (
      this.lpRec !== undefined &&
      vsRec === this.lpVs &&
      psRec === this.lpPs &&
      isRectList === this.lpRect &&
      interpCount === this.lpInterp &&
      mrtLen === this.lpMrtLen &&
      fmt0 === this.lpFmt0 &&
      fmt1 === this.lpFmt1 &&
      fmt2 === this.lpFmt2 &&
      fmt3 === this.lpFmt3 &&
      hasDepth === this.lpHasDepth &&
      topology === this.lpTopo &&
      stripKey === this.lpStrip &&
      cullMode === this.lpCull &&
      frontFace === this.lpFront &&
      effB0 === this.lpB0 &&
      effB1 === this.lpB1 &&
      effB2 === this.lpB2 &&
      effB3 === this.lpB3 &&
      effColorMask === this.lpCMask &&
      effZKey === this.lpZKey &&
      effSt0 === this.lpStKey0 &&
      effSt1 === this.lpStKey1 &&
      sampleCount === this.lpSampleCount &&
      alphaToCoverage === this.lpAtc &&
      depthBias === this.lpDepthBias &&
      depthBiasSlope === this.lpDepthBiasSlope &&
      vsVteKey === this.lpVsVte &&
      psSpecKey === this.lpPsSpec
    ) {
      return this.lpRec;
    }

    let vsBucket = this.pipesByVs.get(vsRec);
    if (vsBucket) {
      for (let i = 0; i < vsBucket.length; i++) {
        const e = vsBucket[i]!;
        if (
          e.psRec === psRec &&
          e.isRectList === isRectList &&
          e.interpCount === interpCount &&
          e.mrtLen === mrtLen &&
          e.fmt0 === fmt0 &&
          e.fmt1 === fmt1 &&
          e.fmt2 === fmt2 &&
          e.fmt3 === fmt3 &&
          e.hasDepth === hasDepth &&
          e.topology === topology &&
          e.stripKey === stripKey &&
          e.cullMode === cullMode &&
          e.frontFace === frontFace &&
          e.effB0 === effB0 &&
          e.effB1 === effB1 &&
          e.effB2 === effB2 &&
          e.effB3 === effB3 &&
          e.effColorMask === effColorMask &&
          e.effZKey === effZKey &&
          e.effSt0 === effSt0 &&
          e.effSt1 === effSt1 &&
          e.sampleCount === sampleCount &&
          e.alphaToCoverage === alphaToCoverage &&
          e.depthBias === depthBias &&
          e.depthBiasSlope === depthBiasSlope &&
          e.vsVteKey === vsVteKey &&
          e.psSpecKey === psSpecKey
        ) {
          this.lpVs = vsRec; this.lpPs = psRec; this.lpRect = isRectList; this.lpInterp = interpCount;
          this.lpMrtLen = mrtLen; this.lpFmt0 = fmt0; this.lpFmt1 = fmt1; this.lpFmt2 = fmt2; this.lpFmt3 = fmt3;
          this.lpHasDepth = hasDepth; this.lpTopo = topology; this.lpStrip = stripKey;
          this.lpCull = cullMode; this.lpFront = frontFace;
          this.lpB0 = effB0; this.lpB1 = effB1; this.lpB2 = effB2; this.lpB3 = effB3;
          this.lpCMask = effColorMask; this.lpZKey = effZKey; this.lpStKey0 = effSt0; this.lpStKey1 = effSt1;
          this.lpSampleCount = sampleCount; this.lpAtc = alphaToCoverage;
          this.lpDepthBias = depthBias; this.lpDepthBiasSlope = depthBiasSlope;
          this.lpVsVte = vsVteKey; this.lpPsSpec = psSpecKey;
          this.lpRec = e.rec;
          return e.rec;
        }
      }
    }

    const stencilStateKey = hasDepth && stencilEnable ? `${effSt0.toString(16)}:${effSt1.toString(16)}` : "S0";
    const mrtKey =
      mrtLen === 0
        ? "NONE"
        : mrtLen === 1
          ? fmt0!
          : mrtLen === 2
            ? `${fmt0},${fmt1}`
            : mrtLen === 3
              ? `${fmt0},${fmt1},${fmt2}`
              : `${fmt0},${fmt1},${fmt2},${fmt3}`;
    const blendKey =
      mrtLen === 0
        ? ""
        : mrtLen === 1
          ? effB0.toString(16)
          : mrtLen === 2
            ? `${effB0.toString(16)},${effB1.toString(16)}`
            : mrtLen === 3
              ? `${effB0.toString(16)},${effB1.toString(16)},${effB2.toString(16)}`
              : `${effB0.toString(16)},${effB1.toString(16)},${effB2.toString(16)},${effB3.toString(16)}`;

    const msaaKey = sampleCount > 1 ? (alphaToCoverage ? "M4A" : "M4") : "M1";
    const biasKey = depthBias !== 0 || depthBiasSlope !== 0 ? `|B${depthBias}:${depthBiasSlope}` : "";
    const specKey = vsVteKey !== 0 || psSpecKey !== 0 ? `|V${vsVteKey}:${psSpecKey}` : "";
    const pipeKey = `${vsRec.hashKey}|${isRectList ? "R" : ""}|${psVar && psRec ? psRec.hashKey : "NONE"}|${interpCount}|${mrtKey}|${hasDepth ? this.depthFormat : "NONE"}|${topology}|${stripKey}|${cullMode}|${frontFace}|${blendKey}|${effColorMask}|${effZKey}|${stencilStateKey}|${msaaKey}${biasKey}${specKey}`;
    let pipeRec = this.pipelines.get(pipeKey);
    if (!pipeRec && !this.exactPipelines) {
      const deferred = this.deferredWarmByKey.get(pipeKey);
      if (deferred) {
        this.deferredWarmByKey.delete(pipeKey);
        this.queueWarmPipelines([deferred], this.deferredWarmShaders, false);
        if (this.deferredWarmByKey.size === 0) this.clearDeferredWarmStorage();
        pipeRec = this.pipelines.get(pipeKey);
      }
    }
    if (!pipeRec) {
      const bgls: GPUBindGroupLayout[] = [this.drawG0Bgl];
      let g1Bgl: GPUBindGroupLayout | null = null;
      let g2Bgl: GPUBindGroupLayout | null = null;
      let g1EntriesRec: GPUBindGroupLayoutEntry[] | null = null;
      let g2EntriesRec: GPUBindGroupLayoutEntry[] | null = null;
      const hasPsTex = !!(psVar && psVar.translated.textureBindings.length > 0);
      const hasVsTex = vsVar.translated.textureBindings.length > 0;
      if (hasPsTex || hasVsTex) {
        const g1Entries: GPUBindGroupLayoutEntry[] = [];
        if (psVar) {
          for (const tb of psVar.translated.textureBindings) {
            const viewDimension: GPUTextureViewDimension = tb.dimension === 3 ? "cube" : tb.dimension === 2 ? "3d" : "2d";
            g1Entries.push({ binding: tb.bindIndex * 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension } });
            g1Entries.push({ binding: tb.bindIndex * 2 + 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } });
          }
        }
        g1Bgl = this.getOrCreateTexBgl(g1Entries);
        g1EntriesRec = g1Entries;
        bgls.push(g1Bgl);
      }
      if (hasVsTex) {
        const g2Entries: GPUBindGroupLayoutEntry[] = [];
        for (const tb of vsVar.translated.textureBindings) {
          const viewDimension: GPUTextureViewDimension = tb.dimension === 3 ? "cube" : tb.dimension === 2 ? "3d" : "2d";
          g2Entries.push({ binding: tb.bindIndex * 2, visibility: GPUShaderStage.VERTEX, texture: { sampleType: "float", viewDimension } });
          g2Entries.push({ binding: tb.bindIndex * 2 + 1, visibility: GPUShaderStage.VERTEX, sampler: { type: "filtering" } });
        }
        g2Bgl = this.getOrCreateTexBgl(g2Entries);
        g2EntriesRec = g2Entries;
        bgls.push(g2Bgl);
      }

      const pipeDesc: GPURenderPipelineDescriptor = {
        layout: this.getOrCreatePipelineLayout(bgls),
        vertex: { module: vsVar.module, entryPoint: "main" },
        primitive: {
          topology,
          stripIndexFormat: topology === "triangle-strip" && isIndexed ? indexFormat : undefined,
          cullMode,
          frontFace,
        },
      };
      if (psVar && (colorSurfaces.length > 0 || depthSurface)) {
        const bcs = [bc0, bc1, bc2, bc3];
        const targets: GPUColorTargetState[] = [];
        for (let rt = 0; rt < colorSurfaces.length; rt++) {
          const surf = colorSurfaces[rt]!;
          const bc = bcs[rt]!;
          const sRgb = bc & 0x1f;
          const oRgb = (bc >>> 5) & 7;
          const dRgb = (bc >>> 8) & 0x1f;
          const sA = (bc >>> 16) & 0x1f;
          const oA = (bc >>> 21) & 7;
          const dA = (bc >>> 24) & 0x1f;
          const bEn = !(sRgb === 1 && dRgb === 0 && oRgb === 0 && sA === 1 && dA === 0 && oA === 0);
          const wMask = (rbColorMask >>> (rt * 4)) & 0xf;
          const target: GPUColorTargetState = { format: surf.format, writeMask: wMask };
          if (bEn && surf.format !== "r32float" && surf.format !== "rg32float") {
            const opRgb = mapBlendOp(oRgb);
            const opA = mapBlendOp(oA);
            const rgbMinMax = opRgb === "min" || opRgb === "max";
            const aMinMax = opA === "min" || opA === "max";
            target.blend = {
              color: {
                srcFactor: rgbMinMax ? "one" : mapBlendFactor(sRgb),
                dstFactor: rgbMinMax ? "one" : mapBlendFactor(dRgb),
                operation: opRgb,
              },
              alpha: {
                srcFactor: aMinMax ? "one" : mapBlendFactor(sA),
                dstFactor: aMinMax ? "one" : mapBlendFactor(dA),
                operation: opA,
              },
            };
          }
          targets.push(target);
        }
        pipeDesc.fragment = { module: psVar.module, entryPoint: "main", targets };
      }
      if (depthSurface) {
        const ds: NonNullable<GPURenderPipelineDescriptor["depthStencil"]> = {
          format: this.depthFormat,
          depthWriteEnabled: zWrite,
          depthCompare: zEnable ? mapCompareFunc(zFunc) : "always",
        };
        if ((depthBias !== 0 || depthBiasSlope !== 0) && (topology === "triangle-list" || topology === "triangle-strip")) {
          ds.depthBias = depthBias;
          ds.depthBiasSlopeScale = depthBiasSlope;
        }
        if (stencilEnable) {
          const bfEn = ((rbDepthControl >>> 7) & 1) !== 0;
          const frontFaceSt: GPUStencilFaceState = {
            compare: mapCompareFunc((rbDepthControl >>> 8) & 7),
            failOp: mapStencilOp((rbDepthControl >>> 11) & 7),
            passOp: mapStencilOp((rbDepthControl >>> 14) & 7),
            depthFailOp: mapStencilOp((rbDepthControl >>> 17) & 7),
          };
          const backFaceSt: GPUStencilFaceState =
            bfEn && !isRectList
              ? {
                  compare: mapCompareFunc((rbDepthControl >>> 20) & 7),
                  failOp: mapStencilOp((rbDepthControl >>> 23) & 7),
                  passOp: mapStencilOp((rbDepthControl >>> 26) & 7),
                  depthFailOp: mapStencilOp((rbDepthControl >>> 29) & 7),
                }
              : frontFaceSt;
          ds.stencilFront = frontFaceSt;
          ds.stencilBack = backFaceSt;
          ds.stencilReadMask = (rbStencilRefMask >>> 8) & 0xff;
          ds.stencilWriteMask = (rbStencilRefMask >>> 16) & 0xff;
        } else {
          ds.stencilReadMask = 0;
          ds.stencilWriteMask = 0;
        }
        pipeDesc.depthStencil = ds;
      }
      if (sampleCount > 1) {
        pipeDesc.multisample = {
          count: sampleCount,
          alphaToCoverageEnabled: alphaToCoverage,
        };
      }
      let identity = this.descriptorKey(pipeDesc);
      let shared = this.descriptorRecords.get(identity);
      const stageKey = this.hybrid && vsVar.translated.programOffset !== undefined
        ? JSON.stringify([vsRec.hashKey, psVar ? psRec?.hashKey : null, interpCount, mrtLen,
          isRectList, vsVteKey, psSpecKey, this.getGpuObjId(pipeDesc.layout as GPUPipelineLayout)])
        : undefined;
      const stages = !shared && stageKey !== undefined ? this.promotedStages.get(stageKey) : undefined;
      if (stages) {
        pipeDesc.vertex = { ...pipeDesc.vertex, module: stages.vertex };
        if (pipeDesc.fragment) pipeDesc.fragment = { ...pipeDesc.fragment, module: stages.fragment! };
        identity = this.descriptorKey(pipeDesc);
        shared = this.descriptorRecords.get(identity);
      }
      if (shared) {
        pipeRec = shared;
        pipeRec.critical ||= isRectList || !hasDepth;
        this.pipelines.set(pipeKey, pipeRec);
      } else {
        const tPc0 = performance.now();
        const frNow = this.stats.framesPresented;
        const isCritical = isRectList || !hasDepth;
        const rec: PipelineRecord = {
          pipeline: null,
          pending: null,
          failed: false,
          critical: isCritical,
          hits: 0,
          lastHitFrame: -1,
          firstNeededFrame: -1,
          neededFrames: 0,
          frameHits: 0,
          inQueue: false,
          waitDeadline: -1,
          g1Bgl,
          g1BglId: g1Bgl ? this.getGpuObjId(g1Bgl) : 0,
          g2Bgl,
          g2BglId: g2Bgl ? this.getGpuObjId(g2Bgl) : 0,
        };
        const boundedFallback = this.pipeExactFallback && this.pipeWaitBudgetMs > 0;
        const depthRect = isRectList && mrtLen === 0 && psVar && psRec?.baseAnalysis.writesDepth;
        const prepared = this.hybrid && this.preparedStates.get(identity);
        if (this.hybrid && prepared) {
          rec.pipeline = prepared;
          this.preparedStates.delete(identity);
          this.hybrid.stats.preparedHits++;
        } else if (this.hybrid && (vsVar.translated.programOffset !== undefined || depthRect)) {
          const stats = this.hybrid.stats;
          stats.states++;
          if (stages) {
            stats.reusedStagePairs++;
            rec.upgraded = true;
          }
          if (depthRect && vsVar.translated.programOffset === undefined) stats.directDepthRect++;
          const timing = rec.stateTiming = { frame: frNow, ms: 0, draws: 0,
            state: JSON.stringify([this.seededVertices.indexOf(vsVar.module),
              psVar ? this.seededFragments.indexOf(psVar.module) : -1, pipeDesc.primitive,
              pipeDesc.fragment?.targets, pipeDesc.depthStencil, sampleCount]) };
          rec.pending = validatedAsyncState(this.device, pipeDesc).then(pipeline => {
            const ms = performance.now() - tPc0;
            timing.ms = Math.round(ms);
            stats.validationMsTotal += ms;
            stats.validationsSettled++;
            if (ms >= 250) {
              if (stats.slowValidations.length >= 4) stats.slowValidations.shift();
              stats.slowValidations.push({ frame: frNow, ms: timing.ms, reused: !!stages, state: timing.state });
            }
            if (ms > stats.slowestState.ms) {
              stats.slowestState = { ms, frame: frNow,
                vertex: this.seededVertices.indexOf(vsVar.module),
                fragment: psVar ? this.seededFragments.indexOf(psVar.module) : -1,
                samples: sampleCount, depth: !!depthSurface };
            }
            rec.pipeline = pipeline;
            rec.pending = null;
          }, () => {
            rec.failed = true;
            rec.pending = null;
            stats.stateErrors++;
            this.stats.pipelineErrors++;
          });
        } else if (this.exactPipelines || vsVar.translated.programOffset !== undefined ||
            (this.maxConcurrentPipelineCompiles <= 0 && !boundedFallback)) {
          rec.pending = this.device.createRenderPipelineAsync(pipeDesc).then(
            (pl) => {
              rec.pipeline = pl;
              rec.pending = null;
            },
            (err: unknown) => {
              rec.failed = true;
              rec.pending = null;
              this.stats.pipelineErrors++;
              if (this.stats.pipelineErrors <= 16) {
                this.onLog(`[webgpu] pipeline creation failed: ${err instanceof Error ? err.message : String(err)}`);
              }
            }
          );
        } else {
          if (this.hybrid) {
            const h = this.hybrid.stats;
            if (!vsRec.interpreted || !this.seededVertices[Number(isRectList) + (vsRec.extended ? 2 : 0)]) h.directVs++;
            else if (psVar && !psRec?.interpreted) h.directPs++;
            else h.directInterface++;
          }
          rec.firstNeededFrame = frNow;
          rec.lastHitFrame = frNow;
          rec.neededFrames = 1;
          rec.frameHits = 0;
          rec.hits = 1;
          if (1 > this.stats.pipeNeededFramesMax) this.stats.pipeNeededFramesMax = 1;
          rec.inQueue = true;
          this.enqueuePipeline(rec, pipeDesc, frNow);
        }
        this.stats.timePipelineCreateMsTotal += performance.now() - tPc0;
        pipeRec = rec;
        this.pipelines.set(pipeKey, pipeRec);
        this.descriptorRecords.set(identity, rec);
        this.stats.pipelinesCreated++;
        if (this.pipeRecipeSink && !this.exactPipelines) {
          const newShaders: Record<string, string> = {};
          const vsH = wgslHash(vsVar.translated.wgsl);
          if (!this.sentShaders.has(vsH)) {
            this.sentShaders.add(vsH);
            newShaders[vsH] = vsVar.translated.wgsl;
          }
          let psH: string | null = null;
          if (pipeDesc.fragment && psVar) {
            psH = wgslHash(psVar.translated.wgsl);
            if (!this.sentShaders.has(psH)) {
              this.sentShaders.add(psH);
              newShaders[psH] = psVar.translated.wgsl;
            }
          }
          this.pipeRecipeSink(
            {
              key: pipeKey,
              vs: vsH,
              ps: psH,
              primitive: pipeDesc.primitive,
              targets: pipeDesc.fragment ? (pipeDesc.fragment.targets as GPUColorTargetState[]) : null,
              depthStencil: pipeDesc.depthStencil ?? null,
              multisample: pipeDesc.multisample ?? null,
              g1: g1EntriesRec,
              g2: g2EntriesRec,
              firstSwap: this.curSwapIdx,
            },
            newShaders
          );
        }
      }
      if (!stages && vsVar.translated.programOffset !== undefined && (this.benchUpgrade || this.hybrid)) {
        const fallback = pipeRec;
        const slot: PipelineRecord = { ...fallback, interpreted: true };
        if (fallback.pending) {
          slot.pending = fallback.pending.then(() => {
            slot.pipeline = fallback.pipeline;
            slot.failed = fallback.failed;
            if (slot.failed) slot.promotion = undefined;
            slot.pending = null;
          });
        }
        pipeRec = slot;
        this.pipelines.set(pipeKey, slot);
        let built: GPURenderPipelineDescriptor | undefined;
        const build = () => {
          const stage = (raw: RawShaderRecord, binding: TranslatedXenosShader, options: XenosWgslOptions) => {
            const tr = translateXenosShaderToWgsl(raw.ucode, raw.isPixel, interpCount,
              raw.isPixel ? mrtLen : 1, !raw.isPixel && isRectList,
              { ...options, replayBindings: binding.textureBindings });
            return this.getOrCreateShaderModule(lowerStaticRegisters(tr.wgsl));
          };
          return built = {
            ...pipeDesc,
            vertex: { ...pipeDesc.vertex, module: stage(vsRec, vsVar.translated, { vteMode: vsVteKey ? "screen" : "clip" }) },
            fragment: pipeDesc.fragment && psVar && psRec ? {
              ...pipeDesc.fragment, module: stage(psRec, psVar.translated, {
                enableAlphaTest: !!(psSpecKey & 32), paramGenPos: (psSpecKey & 31) - 1,
              }),
            } : undefined,
          };
        };
        const install = (p: GPURenderPipeline) => {
          if (stageKey !== undefined && built) {
            this.promotedStages.set(stageKey, { vertex: built.vertex.module, fragment: built.fragment?.module });
          }
          slot.pipeline = p;
          slot.upgraded = true;
          slot.promotion = undefined;
        };
        if (this.hybrid) {
          if (!fallback.failed) slot.promotion = this.hybrid.candidate(build, install, () => {
            slot.promotion = undefined;
            this.stats.pipelineErrors++;
          });
        }
        else this.benchUpgrade!(build, install);
      }
    }
    if (pipeRec.warm && !pipeRec.warmUsed) {
      pipeRec.warmUsed = true;
      this.stats.pipeWarmHits++;
      if (pipeRec.pipeline) this.stats.pipeWarmReadyAtFirstUse++;
      else if (pipeRec.failed) this.stats.pipeWarmFailedAtFirstUse++;
      else this.stats.pipeWarmPendingAtFirstUse++;
    }
    if (!vsBucket) {
      vsBucket = [];
      this.pipesByVs.set(vsRec, vsBucket);
    }
    vsBucket.push({
      psRec, isRectList, interpCount, mrtLen, fmt0, fmt1, fmt2, fmt3, hasDepth, topology, stripKey,
      cullMode, frontFace, effB0, effB1, effB2, effB3, effColorMask, effZKey, effSt0, effSt1,
      sampleCount, alphaToCoverage, depthBias, depthBiasSlope, vsVteKey, psSpecKey, rec: pipeRec,
    });

    this.lpVs = vsRec;
    this.lpPs = psRec;
    this.lpRect = isRectList;
    this.lpInterp = interpCount;
    this.lpMrtLen = mrtLen;
    this.lpFmt0 = fmt0;
    this.lpFmt1 = fmt1;
    this.lpFmt2 = fmt2;
    this.lpFmt3 = fmt3;
    this.lpHasDepth = hasDepth;
    this.lpTopo = topology;
    this.lpStrip = stripKey;
    this.lpCull = cullMode;
    this.lpFront = frontFace;
    this.lpB0 = effB0;
    this.lpB1 = effB1;
    this.lpB2 = effB2;
    this.lpB3 = effB3;
    this.lpCMask = effColorMask;
    this.lpZKey = effZKey;
    this.lpStKey0 = effSt0;
    this.lpStKey1 = effSt1;
    this.lpSampleCount = sampleCount;
    this.lpAtc = alphaToCoverage;
    this.lpDepthBias = depthBias;
    this.lpDepthBiasSlope = depthBiasSlope;
    this.lpVsVte = vsVteKey;
    this.lpPsSpec = psSpecKey;
    this.lpRec = pipeRec;
    return pipeRec;
  }

  private enqueuePipeline(rec: PipelineRecord, desc: GPURenderPipelineDescriptor, f0: number): void {
    rec.pending = new Promise<void>((resolve) => {
      const job = { rec, desc, resolve, t0: performance.now(), f0 };
      if (this.pipeExactFallback === true || (this.pipeExactFallback === "auto" && rec.warm)) {
        rec.fallbackJob = job;
      }
      this.pipeCompileQueue.push(job);
    });
  }

  private createExactFallback(rec: PipelineRecord, job: PipelineCompileJob): void {
    if (rec.inQueue) {
      const index = this.pipeCompileQueue.indexOf(job);
      if (index >= 0) this.pipeCompileQueue.splice(index, 1);
      rec.inQueue = false;
    }
    const start = performance.now();
    try {
      rec.pipeline = this.device.createRenderPipeline(job.desc);
      rec.usingFallback = true;
      this.stats.pipeFallbackCreated++;
    } catch (err) {
      rec.failed = true;
      this.reportPipelineError(err);
    } finally {
      this.stats.pipeFallbackMsTotal += performance.now() - start;
      rec.fallbackJob = undefined;
      rec.pending = null;
      job.resolve();
    }
  }

  private reportPipelineError(err: unknown): void {
    this.stats.pipelineErrors++;
    if (this.stats.pipelineErrors <= 16) {
      this.onLog(`[webgpu] pipeline creation failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  private notePipeLatency(ms: number, frames: number): void {
    const st = this.stats;
    if (ms < 50) st.pipeLatUnder50Ms++;
    else if (ms < 200) st.pipeLatUnder200Ms++;
    else if (ms < 1000) st.pipeLatUnder1000Ms++;
    else if (ms < 5000) st.pipeLatUnder5000Ms++;
    else st.pipeLatOver5000Ms++;
    if (ms > st.pipeLatMaxMs) st.pipeLatMaxMs = Math.round(ms);
    if (frames > st.pipeLatMaxFrames) st.pipeLatMaxFrames = frames;
  }

  public refreshQueueGauges(): void {
    const deferredRem = this.deferredWarmByKey.size;
    this.stats.pipeQueueLen = this.pipeCompileQueue.length + deferredRem;
    this.stats.pipeInFlight = this.pipeCompileInFlight;
    this.stats.hasherMode = this.exactHasher.mode;
    this.stats.prehashWorkers = this.texPrehasher.readyWorkers;
  }

  private admitDeferredWarmRecipe(): boolean {
    while (this.deferredWarmHead < this.deferredWarmRecipes.length) {
      const r = this.deferredWarmRecipes[this.deferredWarmHead++]!;
      if (!this.deferredWarmByKey.delete(r.key)) continue;
      if (this.pipelines.has(r.key)) continue;
      if (this.queueWarmPipelines([r], this.deferredWarmShaders, false) > 0) {
        if (this.deferredWarmByKey.size === 0) this.clearDeferredWarmStorage();
        return true;
      }
    }
    this.clearDeferredWarmStorage();
    return false;
  }

  private prepareIntroRecipe(now: number): boolean {
    if (!this.pipeSlowCompiler || this.pipeExactFallback !== "auto" || this.exactPipelines ||
        this.pipeWaitBudgetMs <= 0 || this.traced3d || this.lastFrameDrawCount > 8 ||
        this.lastFrameDrawCount < 1 || now < this.nextIntroPrepMs || this.pipeCompileQueue.length ||
        this.pipeLiveInFlight || this.fallbackCandidate || !this.deferredWarmByKey.size ||
        this.stats.framesPresented !== this.stats.framesCompleted ||
        this.stats.framesCompleted < this.fallbackSubmission) return false;
    const h = this.audioRingHeader;
    if (h && Atomics.load(h, 3) && (Atomics.load(h, 0) - Atomics.load(h, 1) | 0) < 10240) return false;
    if (!this.admitDeferredWarmRecipe()) return false;
    const job = this.pipeCompileQueue[0]!;
    this.createExactFallback(job.rec, job);
    this.fallbackSubmission = this.stats.framesPresented + 1;
    this.nextIntroPrepMs = now + 300;
    if (job.rec.pipeline) this.stats.pipeIntroPrepared++;
    return true;
  }

  private pumpPipelineCompileQueue(discoveringDraws = false): void {
    const { baseCap, liveCap } = this.compileCaps();
    const currentFrame = this.stats.framesPresented;
    for (;;) {
      const liveFenceActive = discoveringDraws || this.frameNeedsPipelines || this.frameWaitingLive;
      if (this.pipeCompileQueue.length === 0) {
        if (liveFenceActive || (baseCap > 0 && this.pipeCompileInFlight >= baseCap)) break;
        if (!this.admitDeferredWarmRecipe()) break;
      }
      const effPickCount = this.pipeSlowCompiler
        ? ((this.pipeCompilePickCount & 3) === 3 ? 0 : 1)
        : this.pipeCompilePickCount;
      let pick = this.pipeCompilePriority
        ? pickNextPipelineCompile(this.pipeCompileQueue, currentFrame, effPickCount)
        : 0;
      if (liveFenceActive && this.pipeCompileQueue[pick]!.rec.lastHitFrame !== currentFrame) {
        pick = this.pipeCompileQueue.findIndex(job => job.rec.lastHitFrame === currentFrame);
        if (pick < 0) break;
      }
      const candidate = this.pipeCompileQueue[pick]!;
      const isLive = candidate.rec.lastHitFrame >= 0 && currentFrame - candidate.rec.lastHitFrame <= 3;
      if (this.pipeSlowCompiler && isLive && this.pipeLiveInFlight >= 1) break;
      const cap = isLive ? liveCap : baseCap;
      if (cap > 0 && this.pipeCompileInFlight >= cap) break;
      if (isLive && !candidate.rec.critical) {
        this.pipeCompilePickCount = (this.pipeCompilePickCount + 1) | 0;
      }
      const { rec, desc, resolve, t0, f0 } = this.pipeCompileQueue.splice(pick, 1)[0]!;
      rec.inQueue = false;
      this.pipeCompileInFlight++;
      if (isLive) this.pipeLiveInFlight++;
      const startInFlight = this.pipeCompileInFlight;
      const tStart = performance.now();
      this.device.createRenderPipelineAsync(desc).then(
        (pl) => {
          rec.pipeline ??= pl;
          rec.failed = false;
          rec.pending = null;
          rec.fallbackJob = undefined;
          const now = performance.now();
          this.notePipeLatency(now - t0, this.stats.framesPresented - f0);
          const c = now - tStart;
          if (!isLive && rec.warm && startInFlight <= 2 && c >= this.pipeSlowLatencyMs) {
            this.warmBackoffUntil = now + this.pipeSlowLatencyMs * 2;
          }
          this.stats.pipeCompiled++;
          this.stats.pipeCompileMsTotal += c;
          if (c < 5) this.stats.pipeCompileUnder5Ms++;
          if (c > this.stats.pipeCompileMsMax) this.stats.pipeCompileMsMax = Math.round(c);
          this.notePipeCompileForSerialDetect(c, startInFlight);
        },
        (err: unknown) => {
          rec.failed = !rec.pipeline;
          rec.pending = null;
          rec.fallbackJob = undefined;
          this.reportPipelineError(err);
        }
      ).finally(() => {
        this.pipeCompileInFlight--;
        if (isLive) this.pipeLiveInFlight--;
        resolve();
        this.pumpPipelineCompileQueue();
      });
    }
  }

  private getOrCreateG0Bg(uniformBuf: GPUBuffer, uniformBufId: number, vb: GPUBuffer): GPUBindGroup {
    const g0Key = `${uniformBufId}:${this.getGpuObjId(vb)}`;
    let bg = this.g0BgCache.get(g0Key);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.drawG0Bgl,
        entries: [
          ...(this.interpreter ? [{ binding: 4, resource: { buffer: this.interpreter.buffer } }] : []),
          { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: CONST_BANK_BYTES } },
          { binding: 1, resource: { buffer: uniformBuf, offset: 0, size: SYS_UNIFORM_BYTES } },
          { binding: 2, resource: { buffer: vb } },
          { binding: 3, resource: { buffer: uniformBuf, offset: 0, size: CONST_BANK_BYTES } },
        ],
      });
      this.g0BgCache.set(g0Key, bg);
    }
    return bg;
  }

  private getOrCreateBlitBg(uniformBuf: GPUBuffer, uniformBufId: number, srcView: GPUTextureView, sampleCount = 1): GPUBindGroup {
    const k = `${uniformBufId}:${this.getGpuObjId(srcView)}`;
    if (sampleCount > 1) {
      let bg = this.blitMsaaBgCache.get(k);
      if (!bg) {
        bg = this.device.createBindGroup({
          layout: this.blitMsaaBgl,
          entries: [
            { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 32 } },
            { binding: 1, resource: srcView },
          ],
        });
        this.blitMsaaBgCache.set(k, bg);
      }
      return bg;
    }
    let bg = this.blitBgCache.get(k);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.blitBgl,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 32 } },
          { binding: 1, resource: srcView },
          { binding: 2, resource: this.blitSampler },
        ],
      });
      this.blitBgCache.set(k, bg);
    }
    return bg;
  }

  private getOrCreateDepthBlitBg(uniformBuf: GPUBuffer, uniformBufId: number, srcDepthView: GPUTextureView, sampleCount = 1): GPUBindGroup {
    const k = `${uniformBufId}:${this.getGpuObjId(srcDepthView)}`;
    if (sampleCount > 1) {
      let bg = this.depthBlitMsaaBgCache.get(k);
      if (!bg) {
        bg = this.device.createBindGroup({
          layout: this.depthBlitMsaaBgl,
          entries: [
            { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 32 } },
            { binding: 1, resource: srcDepthView },
          ],
        });
        this.depthBlitMsaaBgCache.set(k, bg);
      }
      return bg;
    }
    let bg = this.depthBlitBgCache.get(k);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.depthBlitBgl,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 32 } },
          { binding: 1, resource: srcDepthView },
        ],
      });
      this.depthBlitBgCache.set(k, bg);
    }
    return bg;
  }

  private encodeAndSubmitFrame(
    swapIdx: number,
    tFrame0: number,
    tEncodeStart: number,
    snapBase: ArrayBuffer | null,
    snapCarried: ResolvedTextureEntry[],
    publication?: number,
    isMidFrameSlice = false
  ): void {
    const sliceOccQueries = this.curSliceOccQueries;
    this.encodingOccQueries = sliceOccQueries;
    this.curSliceOccQueries = [];
    this.activeOccQuery = null;
    const occMemU32 = this.curSliceMemU32;
    const occMemI32 = this.curSliceMemI32;

    const tDec0 = performance.now();
    this.flushDeferredTextureDecodes();
    this.stats.timeTexDecodeMsTotal += performance.now() - tDec0;

    this.flushVtxSnapRing();
    this.flushIdxSnapRing();
    this.ensureUniformSpace(256);

    const frameBuffers = this.curFrameBuffers;
    const ops = this.curOps;
    const uniformStaging = this.uniformStagingBuf;
    const uniformF32 = this.curUniformF32;
    const uniformCursor = this.curUniformCursor;
    const frontPhys = this.curFrontPhys;

    const ringSlot = (this.submitRingSeq++) % this.uniformRing.length;
    const needUniformBytes = Math.max(CONST_BANK_BYTES, uniformCursor + CONST_BANK_BYTES);
    let uSlot = this.uniformRing[ringSlot];
    if (!uSlot || uSlot.size < needUniformBytes) {
      if (uSlot) frameBuffers.push(uSlot.buf);
      let allocSize = uSlot ? uSlot.size : 2 * 1024 * 1024;
      while (allocSize < needUniformBytes) allocSize *= 2;
      const buf = this.createTrackedBuffer({
        size: allocSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      uSlot = { buf, size: allocSize };
      this.uniformRing[ringSlot] = uSlot;
      this.g0BgCache.clear();
      this.blitBgCache.clear();
      this.blitMsaaBgCache.clear();
      this.depthBlitBgCache.clear();
      this.depthBlitMsaaBgCache.clear();
    }
    const uniformBuf = uSlot.buf;
    const uniformBufId = this.getGpuObjId(uniformBuf);
    const presentUniformOff = uniformCursor;
    const pBase = presentUniformOff >>> 2;
    uniformF32[pBase + 0] = 0.0;
    uniformF32[pBase + 1] = 0.0;
    uniformF32[pBase + 2] = 1.0;
    uniformF32[pBase + 3] = 1.0;
    uniformF32[pBase + 4] = 1.0;
    uniformF32[pBase + 5] = 0.0;
    uniformF32[pBase + 6] = 0.0;
    uniformF32[pBase + 7] = 0.0;
    this.device.queue.writeBuffer(uniformBuf, 0, uniformStaging, 0, Math.min(uniformStaging.byteLength, uniformCursor + 256));

    if (this.texBindGroupCount > 4096) {
      this.texBindGroupCache.clear();
      this.texBindGroupsByView = new WeakMap<GPUTextureView, Set<number>>();
      this.texBindGroupCount = 0;
    }
    if (this.blitBgCache.size > 1024) this.blitBgCache.clear();
    if (this.depthBlitBgCache.size > 512) this.depthBlitBgCache.clear();

    const encoder = this.device.createCommandEncoder();
    const tsLabels: Array<{ label: string; draws: number }> | null = !isMidFrameSlice && this.tsQuery ? [] : null;
    const carriedReads: Array<{ e: ResolvedTextureEntry; buf: GPUBuffer; bpr: number }> = [];
    if (snapBase) {
      for (const e of snapCarried) {
        const bpp = formatBytesPerPixel(e.format);
        const bpr = Math.ceil((e.width * bpp) / 256) * 256;
        const buf = this.createTrackedBuffer({ size: bpr * e.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        encoder.copyTextureToBuffer({ texture: e.tex }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: e.height }, [e.width, e.height]);
        carriedReads.push({ e, buf, bpr });
      }
    }

    let activePass: ReturnType<typeof encoder.beginRenderPass> | null = null;
    let activePassHasOcc = false;
    let occSlotCursor = 0;
    let activeColors: EdramColorSurface[] = [];
    let activeDepth: EdramDepthSurface | null = null;
    let pPipe: GPURenderPipeline | null = null;
    let pVp0 = NaN, pVp1 = NaN, pVp2 = NaN, pVp3 = NaN;
    let pSc0 = -1, pSc1 = -1, pSc2 = -1, pSc3 = -1;
    let pBcR = -1, pBcG = -1, pBcB = -1, pBcA = -1, pBcSet = false;
    let pSref = -1;
    let pG0Bg: GPUBindGroup | null = null;
    let pG0a = -1, pG0b = -1, pG0c = -1;
    let pG1: GPUBindGroup | null = null;
    let pG2: GPUBindGroup | null = null;
    let pIdxBuf: GPUBuffer | null = null;

    let cachedG0VtxBuf: GPUBuffer | null = null;
    let cachedG0Bg: GPUBindGroup | null = null;
    let lastG1Layout: GPUBindGroupLayout | null = null;
    let lastG1Tex: Array<{ view: GPUTextureView; sampler: GPUSampler }> | null = null;
    let lastG1Bg: GPUBindGroup | null = null;
    let lastG2Layout: GPUBindGroupLayout | null = null;
    let lastG2Tex: Array<{ view: GPUTextureView; sampler: GPUSampler }> | null = null;
    let lastG2Bg: GPUBindGroup | null = null;

    let drawOrdinal = -1;
    for (let oi = 0; oi < ops.length; oi++) {
      const item = ops[oi]!;
      if (item.kind === "cube_copy") {
        if (activePass) { activePass.end(); activePass = null; activeColors = []; activeDepth = null; }
        encoder.copyTextureToTexture(
          { texture: item.src },
          { texture: item.dst, origin: [0, 0, item.layer] },
          [item.size, item.size, 1]
        );
      } else if (item.kind === "slice3d_copy") {
        if (activePass) { activePass.end(); activePass = null; activeColors = []; activeDepth = null; }
        encoder.copyTextureToTexture(
          { texture: item.src, origin: [0, item.srcY, 0] },
          { texture: item.dst, origin: [0, 0, item.dstZ] },
          [item.w, item.h, 1]
        );
      } else if (item.kind === "resolve") {
        if (activePass) { activePass.end(); activePass = null; activeColors = []; activeDepth = null; }
        const r = item.r;
        if (r.srcSurf && r.dstTex) {
          const sc = r.srcSurf.sampleCount;
          const blitBg = this.getOrCreateBlitBg(uniformBuf, uniformBufId, r.srcSurf.view, sc);
          const pass = encoder.beginRenderPass({
            colorAttachments: [
              {
                view: r.dstTex.view,
                loadOp: r.isFullDst ? "clear" : "load",
                clearValue: r.isFullDst ? { r: 0, g: 0, b: 0, a: 1 } : undefined,
                storeOp: "store",
              },
            ],
          });
          pass.setViewport(r.dstX, r.dstY, r.dstW, r.dstH, 0, 1);
          pass.setPipeline(this.getBlitPipeline(r.dstTex.format, sc));
          pass.setBindGroup(0, blitBg, [r.uniformOff]);
          pass.draw(3, 1, 0, 0);
          pass.end();
        } else if (r.srcDepthSurf && r.dstTex) {
          const sc = r.srcDepthSurf.sampleCount;
          const depthBg = this.getOrCreateDepthBlitBg(uniformBuf, uniformBufId, r.srcDepthSurf.depthView, sc);
          const pass = encoder.beginRenderPass({
            colorAttachments: [
              {
                view: r.dstTex.view,
                loadOp: r.isFullDst ? "clear" : "load",
                clearValue: r.isFullDst ? { r: 0, g: 0, b: 0, a: 1 } : undefined,
                storeOp: "store",
              },
            ],
          });
          pass.setViewport(r.dstX, r.dstY, r.dstW, r.dstH, 0, 1);
          pass.setPipeline(this.getDepthBlitPipeline(r.dstTex.format, sc));
          pass.setBindGroup(0, depthBg, [r.uniformOff]);
          pass.draw(3, 1, 0, 0);
          pass.end();
        }
        if (this.debugResolveTap && r.dstTex) {
          this.debugResolveTap(encoder, r.dstTex.tex, r.dstTex.format, r.dstTex.physAddr, r.dstX, r.dstY, r.dstW, r.dstH);
        }
        if (r.clearColorSurf && r.clearColorVal) r.clearColorSurf.pendingClear = r.clearColorVal;
        if (r.clearDepthSurf) {
          r.clearDepthSurf.pendingClearDepth = r.clearDepthVal;
          r.clearDepthSurf.pendingClearStencil = r.clearStencilVal;
        }
      } else {
        const d = item.d;
        let needsClear =
          d.depthSurface !== null &&
          (d.depthSurface.pendingClearDepth !== null || d.depthSurface.pendingClearStencil !== null);
        if (!needsClear) {
          for (let ci = 0; ci < d.colorSurfaces.length; ci++) {
            if (d.colorSurfaces[ci]!.pendingClear !== null) {
              needsClear = true;
              break;
            }
          }
        }
        if (!activePass || needsClear || !sameColorSurfaces(d.colorSurfaces, activeColors) || d.depthSurface !== activeDepth) {
          if (activePass) { activePass.end(); activePass = null; }
          const colorAttachments: GPURenderPassColorAttachment[] = [];
          for (let ci = 0; ci < d.colorSurfaces.length; ci++) {
            const cs = d.colorSurfaces[ci]!;
            const clearVal = cs.pendingClear;
            colorAttachments.push({
              view: cs.view,
              loadOp: clearVal ? "clear" : "load",
              clearValue: clearVal ?? undefined,
              storeOp: "store",
            });
            cs.pendingClear = null;
          }
          let depthStencilAttachment: GPURenderPassDepthStencilAttachment | undefined;
          if (d.depthSurface) {
            const clearD = d.depthSurface.pendingClearDepth;
            const clearS = d.depthSurface.pendingClearStencil;
            depthStencilAttachment = {
              view: d.depthSurface.view,
              depthLoadOp: clearD !== null ? "clear" : "load",
              depthClearValue: clearD ?? 1.0,
              depthStoreOp: "store",
              stencilLoadOp: clearS !== null ? "clear" : "load",
              stencilClearValue: clearS ?? 0,
              stencilStoreOp: "store",
            };
            d.depthSurface.pendingClearDepth = null;
            d.depthSurface.pendingClearStencil = null;
          }
          let passHasOcc = false;
          if (this.occQuerySet && sliceOccQueries.length > 0) {
            for (let pj = oi; pj < ops.length; pj++) {
              const pItem = ops[pj]!;
              if (pItem.kind !== "draw") break;
              const pd = pItem.d;
              if (pj > oi) {
                if (!sameColorSurfaces(pd.colorSurfaces, d.colorSurfaces) || pd.depthSurface !== d.depthSurface) break;
                if (
                  pd.depthSurface &&
                  (pd.depthSurface.pendingClearDepth !== null || pd.depthSurface.pendingClearStencil !== null)
                ) {
                  break;
                }
                let hasClr = false;
                for (let ci = 0; ci < pd.colorSurfaces.length; ci++) {
                  if (pd.colorSurfaces[ci]!.pendingClear !== null) {
                    hasClr = true;
                    break;
                  }
                }
                if (hasClr) break;
              }
              if (pd.occEntry !== null && pd.occEntry.ended) {
                passHasOcc = true;
                break;
              }
            }
          }
          const occSet = passHasOcc && this.occQuerySet ? this.occQuerySet : undefined;
          activePassHasOcc = occSet !== undefined;
          if (tsLabels && this.tsQuery && tsLabels.length < 2048) {
            const qi = tsLabels.length * 2;
            tsLabels.push({ label: d.colorSurfaces.map((c) => c.key).join("+") + (d.depthSurface ? " z:" + d.depthSurface.key : ""), draws: 0 });
            activePass = encoder.beginRenderPass({
              colorAttachments,
              depthStencilAttachment,
              ...(occSet ? { occlusionQuerySet: occSet } : {}),
              timestampWrites: { querySet: this.tsQuery, beginningOfPassWriteIndex: qi, endOfPassWriteIndex: qi + 1 },
            });
          } else {
            activePass = encoder.beginRenderPass({
              colorAttachments,
              depthStencilAttachment,
              ...(occSet ? { occlusionQuerySet: occSet } : {}),
            });
          }
          pPipe = null;
          pVp0 = pVp1 = pVp2 = pVp3 = NaN;
          pSc0 = pSc1 = pSc2 = pSc3 = -1;
          pBcSet = false;
          pSref = -1;
          pG0Bg = null;
          pG0a = pG0b = pG0c = -1;
          pG1 = pG2 = null;
          pIdxBuf = null;
          activeColors = d.colorSurfaces;
          activeDepth = d.depthSurface;
        }

        const pass = activePass;
        if (tsLabels && tsLabels.length > 0) tsLabels[tsLabels.length - 1]!.draws++;
        if (!d.pipeRec.pipeline && d.pipeRec.fallbackJob && !this.exactPipelines &&
            this.pipeWaitBudgetMs > 0 && (this.pipeExactFallback === true ||
            (this.pipeExactFallback === "auto" && d.pipeRec === this.fallbackCandidate &&
             this.stats.framesCompleted >= this.fallbackSubmission))) {
          this.createExactFallback(d.pipeRec, d.pipeRec.fallbackJob);
          this.fallbackSubmission = this.stats.framesPresented + 1;
        }
        if (!d.pipeRec.pipeline) {
          if (d.occEntry && d.occEntry.ended) {
            d.occEntry.hadSkippedDraw = true;
          }
          if (d.pipeRec.failed) {
            this.stats.drawsSkipped++;
          } else {
            this.stats.drawsDeferredCompile++;
            const timing = d.pipeRec.stateTiming;
            if (this.hybrid && timing && timing.draws++ === 0 && this.hybrid.stats.lateStates.length < 32) {
              this.hybrid.stats.lateStates.push(timing);
            }
            if (this.hybrid && !d.pipeRec.promotion) this.hybrid.stats.directDeferred++;
            const fr = this.stats.framesPresented;
            if (d.pipeRec.firstNeededFrame < 0) d.pipeRec.firstNeededFrame = fr;
            if (d.pipeRec.lastHitFrame !== fr) {
              d.pipeRec.lastHitFrame = fr;
              d.pipeRec.neededFrames++;
              d.pipeRec.frameHits = 1;
              d.pipeRec.hits++;
              if (d.pipeRec.neededFrames > this.stats.pipeNeededFramesMax) {
                this.stats.pipeNeededFramesMax = d.pipeRec.neededFrames;
              }
            }
          }
          continue;
        }
        if (pPipe !== d.pipeRec.pipeline) {
          pass.setPipeline(d.pipeRec.pipeline);
          pPipe = d.pipeRec.pipeline;
        }
        if (pVp0 !== d.vpX || pVp1 !== d.vpY || pVp2 !== d.vpW || pVp3 !== d.vpH) {
          pass.setViewport(d.vpX, d.vpY, d.vpW, d.vpH, 0, 1);
          pVp0 = d.vpX; pVp1 = d.vpY; pVp2 = d.vpW; pVp3 = d.vpH;
        }
        if (pSc0 !== d.scX || pSc1 !== d.scY || pSc2 !== d.scW || pSc3 !== d.scH) {
          pass.setScissorRect(d.scX, d.scY, d.scW, d.scH);
          pSc0 = d.scX; pSc1 = d.scY; pSc2 = d.scW; pSc3 = d.scH;
        }
        if (!pBcSet || pBcR !== d.blendR || pBcG !== d.blendG || pBcB !== d.blendB || pBcA !== d.blendA) {
          const bc = this.blendColorScratch;
          bc.r = bitsToF32(d.blendR);
          bc.g = bitsToF32(d.blendG);
          bc.b = bitsToF32(d.blendB);
          bc.a = bitsToF32(d.blendA);
          pass.setBlendConstant(bc);
          pBcR = d.blendR; pBcG = d.blendG; pBcB = d.blendB; pBcA = d.blendA;
          pBcSet = true;
        }
        if (pSref !== d.stencilRef) {
          pass.setStencilReference(d.stencilRef);
          pSref = d.stencilRef;
        }
        let drawG0Bg: GPUBindGroup;
        if (d.vtxBuf === cachedG0VtxBuf && cachedG0Bg) {
          drawG0Bg = cachedG0Bg;
        } else {
          drawG0Bg = this.getOrCreateG0Bg(uniformBuf, uniformBufId, d.vtxBuf);
          cachedG0VtxBuf = d.vtxBuf;
          cachedG0Bg = drawG0Bg;
        }
        if (pG0Bg !== drawG0Bg || pG0a !== d.vsConstOff || pG0b !== d.sysUniformOff || pG0c !== d.psConstOff) {
          const offs = this.g0DynOffs;
          offs[0] = d.vsConstOff;
          offs[1] = d.sysUniformOff;
          offs[2] = d.psConstOff;
          pass.setBindGroup(0, drawG0Bg, offs, 0, 3);
          pG0Bg = drawG0Bg; pG0a = d.vsConstOff; pG0b = d.sysUniformOff; pG0c = d.psConstOff;
        }

        if (d.g1Bgl && (d.texBindings.length > 0 || d.vsTexBindings.length > 0)) {
          let g1Bg: GPUBindGroup;
          if (lastG1Layout === d.g1Bgl && lastG1Bg && sameBindings(lastG1Tex, d.texBindings)) {
            g1Bg = lastG1Bg;
          } else {
            const tbs = d.texBindings;
            let h = Math.imul((0x811c9dc5 ^ 1) | 0, 0x01000193);
            h = Math.imul(h ^ d.g1BglId, 0x01000193);
            for (let i = 0; i < tbs.length; i++) {
              const tb = tbs[i]!;
              h = Math.imul(h ^ this.getGpuObjId(tb.view), 0x01000193);
              h = Math.imul(h ^ this.getGpuObjId(tb.sampler), 0x01000193);
            }
            const hk = h | 0;
            let bucket = this.texBindGroupCache.get(hk);
            let cachedBg: GPUBindGroup | undefined;
            if (bucket) {
              for (let i = 0; i < bucket.length; i++) {
                const entry = bucket[i]!;
                if (entry.group === 1 && entry.bglId === d.g1BglId && sameBindings(entry.bindings, tbs)) {
                  cachedBg = entry.bg;
                  break;
                }
              }
            }
            if (!cachedBg) {
              const g1Entries: GPUBindGroupEntry[] = [];
              for (let i = 0; i < tbs.length; i++) {
                g1Entries.push({ binding: i * 2, resource: tbs[i]!.view });
                g1Entries.push({ binding: i * 2 + 1, resource: tbs[i]!.sampler });
              }
              cachedBg = this.device.createBindGroup({ layout: d.g1Bgl, entries: g1Entries });
              if (!bucket) {
                bucket = [];
                this.texBindGroupCache.set(hk, bucket);
              }
              bucket.push({ group: 1, bglId: d.g1BglId, bindings: tbs.slice(), bg: cachedBg });
              this.registerTexBindGroupViews(hk, tbs);
              this.texBindGroupCount++;
            }
            g1Bg = cachedBg;
            lastG1Layout = d.g1Bgl;
            lastG1Tex = tbs;
            lastG1Bg = g1Bg;
          }
          if (pG1 !== g1Bg) {
            pass.setBindGroup(1, g1Bg);
            pG1 = g1Bg;
          }
        }
        if (d.g2Bgl && d.vsTexBindings.length > 0) {
          let g2Bg: GPUBindGroup;
          if (lastG2Layout === d.g2Bgl && lastG2Bg && sameBindings(lastG2Tex, d.vsTexBindings)) {
            g2Bg = lastG2Bg;
          } else {
            const tbs = d.vsTexBindings;
            let h = Math.imul((0x811c9dc5 ^ 2) | 0, 0x01000193);
            h = Math.imul(h ^ d.g2BglId, 0x01000193);
            for (let i = 0; i < tbs.length; i++) {
              const tb = tbs[i]!;
              h = Math.imul(h ^ this.getGpuObjId(tb.view), 0x01000193);
              h = Math.imul(h ^ this.getGpuObjId(tb.sampler), 0x01000193);
            }
            const hk = h | 0;
            let bucket = this.texBindGroupCache.get(hk);
            let cachedBg: GPUBindGroup | undefined;
            if (bucket) {
              for (let i = 0; i < bucket.length; i++) {
                const entry = bucket[i]!;
                if (entry.group === 2 && entry.bglId === d.g2BglId && sameBindings(entry.bindings, tbs)) {
                  cachedBg = entry.bg;
                  break;
                }
              }
            }
            if (!cachedBg) {
              const g2Entries: GPUBindGroupEntry[] = [];
              for (let i = 0; i < tbs.length; i++) {
                g2Entries.push({ binding: i * 2, resource: tbs[i]!.view });
                g2Entries.push({ binding: i * 2 + 1, resource: tbs[i]!.sampler });
              }
              cachedBg = this.device.createBindGroup({ layout: d.g2Bgl, entries: g2Entries });
              if (!bucket) {
                bucket = [];
                this.texBindGroupCache.set(hk, bucket);
              }
              bucket.push({ group: 2, bglId: d.g2BglId, bindings: tbs.slice(), bg: cachedBg });
              this.registerTexBindGroupViews(hk, tbs);
              this.texBindGroupCount++;
            }
            g2Bg = cachedBg;
            lastG2Layout = d.g2Bgl;
            lastG2Tex = tbs;
            lastG2Bg = g2Bg;
          }
          if (pG2 !== g2Bg) {
            pass.setBindGroup(2, g2Bg);
            pG2 = g2Bg;
          }
        }

        let occStarted = false;
        if (d.occEntry && d.occEntry.ended) {
          if (activePassHasOcc && this.occQuerySet && occSlotCursor < OCC_QUERY_CAP) {
            const qSlot = occSlotCursor++;
            d.occEntry.slots.push(qSlot);
            pass.beginOcclusionQuery(qSlot);
            occStarted = true;
          } else {
            d.occEntry.hadSkippedDraw = true;
          }
        }
        if (d.isIndexed) {
          if (pIdxBuf !== d.idxBuf) {
            pass.setIndexBuffer(d.idxBuf, "uint32", 0);
            pIdxBuf = d.idxBuf;
          }
          pass.drawIndexed(d.indexCount, 1, d.indexByteOffset >>> 2, 0, 0);
        } else {
          pass.draw(d.indexCount, 1, 0, 0);
        }
        if (occStarted) {
          pass.endOcclusionQuery();
        }
        this.stats.drawsExecuted++;
        if (this.hybrid) {
          const job = d.pipeRec.promotion;
          if (job) {
            this.hybrid.stats.interpreted++;
            this.hybrid.use(job, this.stats.framesPresented, d.pipeRec.critical ? 32768 : Math.max(1, d.indexCount));
          } else if (d.pipeRec.upgraded) this.hybrid.stats.promoted++;
          else if (d.pipeRec.interpreted) this.hybrid.stats.interpreted++;
          else this.hybrid.stats.direct++;
        } else if (d.pipeRec.upgraded) this.benchUpgradedDraws++;
        if (d.pipeRec.usingFallback) this.stats.pipeFallbackDraws++;
        drawOrdinal++;
        if (this.debugSurfaceAfterDraw?.has(drawOrdinal) && this.debugResolveTap && d.colorSurfaces[0] && d.colorSurfaces[0].sampleCount === 1) {
          const cs = d.colorSurfaces[0];
          activePass.end();
          activePass = null;
          activeColors = [];
          activeDepth = null;
          this.debugResolveTap(encoder, cs.tex, cs.format, (0xed000000 | drawOrdinal) >>> 0, 0, 0, cs.width, cs.height);
        }
      }
    }
    if (activePass) { activePass.end(); activePass = null; }

    const gpuOccQueries: OccQueryEntry[] = [];
    for (let i = 0; i < sliceOccQueries.length; i++) {
      const q = sliceOccQueries[i]!;
      if (q.slots.length === 0) {
        if (occMemU32) {
          this.finishOccQuery(occMemU32, occMemI32, q, q.hadSkippedDraw);
        }
        this.stats.occQueriesResolved++;
        if (!q.hadSkippedDraw) this.stats.occQueriesOccluded++;
      } else {
        gpuOccQueries.push(q);
      }
    }
    this.encodingOccQueries = gpuOccQueries;
    let occSlot: OccReadbackSlot | null = null;
    if (occSlotCursor > 0 && gpuOccQueries.length > 0 && this.occQuerySet && occMemU32) {
      occSlot = this.acquireOccReadbackSlot();
      if (occSlot) {
        encoder.resolveQuerySet(this.occQuerySet, 0, occSlotCursor, occSlot.resolveBuf, 0);
        encoder.copyBufferToBuffer(occSlot.resolveBuf, 0, occSlot.readbackBuf, 0, occSlotCursor * 8);
        occSlot.inFlight = true;
        this.encodingOccSlot = occSlot;
      } else {
        for (let i = 0; i < gpuOccQueries.length; i++) {
          this.finishOccQuery(occMemU32, occMemI32, gpuOccQueries[i]!, true);
          this.stats.occQueriesResolved++;
        }
        gpuOccQueries.length = 0;
      }
    }

    let frontView: GPUTextureView | null = null;
    let frontTex: GPUTexture | null = null;
    let frontRbSwap = false;
    if (!isMidFrameSlice) {
      if (frontPhys !== 0) {
        const entry = this.resolvedTextures.get(frontPhys);
        if (entry) {
          frontView = entry.view;
          frontTex = entry.tex;
          frontRbSwap = entry.rbSwapped;
        }
      }
      if (!frontView) {
        let bestSwap = -1;
        for (const e of this.resolvedTextures.values()) {
          if (e.width === CANVAS_W && e.height === CANVAS_H && e.lastSwap > bestSwap) {
            bestSwap = e.lastSwap;
            frontView = e.view;
            frontTex = e.tex;
            frontRbSwap = e.rbSwapped;
          }
        }
      }
      if (!frontView) {
        for (const s of this.colorSurfaces.values()) {
          if (s.width === CANVAS_W && s.height === CANVAS_H) {
            frontView = s.view;
            frontTex = s.tex;
            break;
          }
        }
      }
      if (frontRbSwap) {
        this.device.queue.writeBuffer(uniformBuf, presentUniformOff, WebGpuExecutor.PRESENT_RB_SWAP_U);
      }

      if (frontView) {
        const presentBg = this.getOrCreateBlitBg(uniformBuf, uniformBufId, frontView);
        const needPresentTex = !this.canvasCtx || Boolean(this.pendingRoiReq) || snapBase !== null;
        if (needPresentTex) {
          const p1 = encoder.beginRenderPass({
            colorAttachments: [
              {
                view: this.presentView,
                loadOp: "clear",
                clearValue: { r: 0, g: 0, b: 0, a: 1 },
                storeOp: "store",
              },
            ],
          });
          p1.setPipeline(this.getBlitPipeline(this.presentFormat));
          p1.setBindGroup(0, presentBg, [presentUniformOff]);
          p1.draw(3, 1, 0, 0);
          p1.end();
          this.presentTexStale = false;
        } else {
          this.presentTexStale = true;
        }
        this.lastPresentFrontView = frontView;
        this.lastPresentFrontTex = frontTex;
        this.lastPresentFrontRbSwap = frontRbSwap;

        if (this.canvasCtx) {
          const canvasTex = this.canvasCtx.getCurrentTexture();
          const p2 = encoder.beginRenderPass({
            colorAttachments: [
              {
                view: canvasTex.createView(),
                loadOp: "clear",
                clearValue: { r: 0, g: 0, b: 0, a: 1 },
                storeOp: "store",
              },
            ],
          });
          p2.setPipeline(this.getBlitPipeline(canvasTex.format));
          p2.setBindGroup(0, presentBg, [presentUniformOff]);
          p2.draw(3, 1, 0, 0);
          p2.end();
        }
      }
    }

    let tsRead: GPUBuffer | null = null;
    if (!isMidFrameSlice && tsLabels && this.tsQuery && tsLabels.length > 0) {
      const n = tsLabels.length * 2;
      const resolveBuf = this.createTrackedBuffer({ size: n * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      tsRead = this.createTrackedBuffer({ size: n * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      encoder.resolveQuerySet(this.tsQuery, 0, n, resolveBuf, 0);
      encoder.copyBufferToBuffer(resolveBuf, 0, tsRead, 0, n * 8);
      frameBuffers.push(resolveBuf);
    }
    let roiJob: { buf: GPUBuffer; bpr: number; w: number; h: number; resolve: (res: { width: number; height: number; rgba: Uint8Array } | null) => void } | null = null;
    if (!isMidFrameSlice && this.pendingRoiReq && !this.roiReadPending) {
      const req = this.pendingRoiReq;
      this.pendingRoiReq = null;
      const cx = Math.max(0, Math.min(CANVAS_W - 1, Math.floor(req.x)));
      const cy = Math.max(0, Math.min(CANVAS_H - 1, Math.floor(req.y)));
      const cw = Math.max(1, Math.min(CANVAS_W - cx, Math.floor(req.w)));
      const ch = Math.max(1, Math.min(CANVAS_H - cy, Math.floor(req.h)));
      const bpr = Math.ceil((cw * 4) / 256) * 256;
      const needBytes = bpr * ch;
      if (!this.roiReadBuf || this.roiReadBufSize < needBytes) {
        if (this.roiReadBuf) frameBuffers.push(this.roiReadBuf);
        this.roiReadBuf = this.createTrackedBuffer({
          size: needBytes,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        this.roiReadBufSize = needBytes;
      }
      encoder.copyTextureToBuffer(
        { texture: this.presentTex, origin: [cx, cy, 0] },
        { buffer: this.roiReadBuf, bytesPerRow: bpr, rowsPerImage: ch },
        [cw, ch]
      );
      this.roiReadPending = true;
      roiJob = { buf: this.roiReadBuf, bpr, w: cw, h: ch, resolve: req.resolve };
    }

    const prepStart = performance.now();
    const preparedIntro = !isMidFrameSlice && this.prepareIntroRecipe(prepStart);
    this.device.queue.submit([encoder.finish()]);
    if (occSlot && gpuOccQueries.length > 0 && occMemU32) {
      const slotRef = occSlot;
      const count = occSlotCursor;
      const pendingEntry = { memU32: occMemU32, memI32: occMemI32, queries: gpuOccQueries };
      this.pendingOccReadbacks.add(pendingEntry);
      this.encodingOccSlot = null;
      void slotRef.readbackBuf.mapAsync(GPUMapMode.READ).then(
        () => {
          this.pendingOccReadbacks.delete(pendingEntry);
          try {
            if (!this.disposed) {
              const u64 = new BigUint64Array(slotRef.readbackBuf.getMappedRange(0, count * 8));
              for (let i = 0; i < gpuOccQueries.length; i++) {
                const q = gpuOccQueries[i]!;
                let passed = q.hadSkippedDraw;
                if (!passed) {
                  for (let si = 0; si < q.slots.length; si++) {
                    if (u64[q.slots[si]!]! !== 0n) {
                      passed = true;
                      break;
                    }
                  }
                }
                this.finishOccQuery(occMemU32, occMemI32, q, passed);
                this.stats.occQueriesResolved++;
                if (!passed) this.stats.occQueriesOccluded++;
              }
            }
          } catch {
            for (let i = 0; i < gpuOccQueries.length; i++) {
              this.finishOccQuery(occMemU32, occMemI32, gpuOccQueries[i]!, true);
              this.stats.occQueriesResolved++;
            }
          } finally {
            try {
              slotRef.readbackBuf.unmap();
            } catch {}
            slotRef.inFlight = false;
          }
        },
        () => {
          if (this.pendingOccReadbacks.delete(pendingEntry)) {
            for (let i = 0; i < gpuOccQueries.length; i++) {
              this.finishOccQuery(occMemU32, occMemI32, gpuOccQueries[i]!, true);
              this.stats.occQueriesResolved++;
            }
          }
          slotRef.inFlight = false;
        }
      );
    }
    this.encodingOccQueries = [];
    if (roiJob) {
      const j = roiJob;
      void j.buf.mapAsync(GPUMapMode.READ).then(
        () => {
          try {
            const mapped = new Uint8Array(j.buf.getMappedRange());
            const rgba = new Uint8Array(j.w * j.h * 4);
            const rowBytes = j.w * 4;
            for (let row = 0; row < j.h; row++) {
              rgba.set(mapped.subarray(row * j.bpr, row * j.bpr + rowBytes), row * rowBytes);
            }
            j.buf.unmap();
            this.roiReadPending = false;
            j.resolve({ width: j.w, height: j.h, rgba });
          } catch {
            try { j.buf.unmap(); } catch {}
            this.roiReadPending = false;
            j.resolve(null);
          }
        },
        () => {
          this.roiReadPending = false;
          j.resolve(null);
        }
      );
    }
    if (tsRead && tsLabels) {
      const rb = tsRead;
      const labels = tsLabels;
      void rb.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigUint64Array(rb.getMappedRange().slice(0));
        rb.unmap();
        this.destroyTrackedBuffer(rb);
        this.lastPassTimes = labels.map((l, i) => ({ label: l.label, draws: l.draws, ms: Number(t[i * 2 + 1]! - t[i * 2]!) / 1e6 }));
      });
    }
    if (snapBase) {
      const base = snapBase;
      this.lastSnapshotPromise = Promise.all(carriedReads.map((c) => c.buf.mapAsync(GPUMapMode.READ))).then(() => {
        const parts = carriedReads.map((c) => {
          const data = new Uint8Array(c.buf.getMappedRange()).slice();
          c.buf.unmap();
          this.destroyTrackedBuffer(c.buf);
          return { e: c.e, bpr: c.bpr, data };
        });
        const full = appendCarriedTextures(base, parts);
        this.lastSnapshot = full;
        return full;
      });
    }
    const tSubmit = performance.now();
    const readEnd = this.guestReadEnd;
    this.stats.timeEncodeMsTotal += tSubmit - tEncodeStart;
    if (isMidFrameSlice) {
      this.stats.occMidFrameSlices++;
      const retireTexs = this.currentFrameRetireTextures;
      this.currentFrameRetireTextures = [];
      for (let i = 0; i < frameBuffers.length; i++) {
        this.pendingRetireBuffers.add(frameBuffers[i]!);
      }
      for (let i = 0; i < retireTexs.length; i++) {
        this.pendingRetireTextures.add(retireTexs[i]!);
      }
      if (retireTexs.length > 0 || frameBuffers.length > 0) {
        void this.device.queue.onSubmittedWorkDone().then(() => {
          for (let i = 0; i < frameBuffers.length; i++) {
            const b = frameBuffers[i]!;
            if (this.pendingRetireBuffers.delete(b)) {
              this.destroyTrackedBuffer(b);
            }
          }
          for (let i = 0; i < retireTexs.length; i++) {
            const entry = retireTexs[i]!;
            if (this.pendingRetireTextures.delete(entry)) {
              this.destroyTrackedTexture(entry.tex, entry.bytes);
            }
          }
          this.syncResourceStats();
        });
      }
      this.curOps.length = 0;
      this.syncResourceStats();
      return;
    }
    this.stats.timeFrameMsMax = Math.max(this.stats.timeFrameMsMax, tSubmit - tFrame0);
    const sampleLatency = this.gpuDoneInFlight < 4;
    if (sampleLatency) this.gpuDoneInFlight++;
    const retireTexs = this.currentFrameRetireTextures;
    this.currentFrameRetireTextures = [];
    for (let i = 0; i < frameBuffers.length; i++) {
      this.pendingRetireBuffers.add(frameBuffers[i]!);
    }
    for (let i = 0; i < retireTexs.length; i++) {
      this.pendingRetireTextures.add(retireTexs[i]!);
    }
    const done = this.device.queue.onSubmittedWorkDone().then(() => {
      const completedAt = performance.now();
      if (preparedIntro) {
        const elapsed = completedAt - prepStart;
        this.nextIntroPrepMs = elapsed > 500 ? Infinity : prepStart + Math.max(300, elapsed * 2);
      }
      this.hybrid?.completion(swapIdx, this.lastCompletedAt, tFrame0, readEnd, tEncodeStart, tSubmit, completedAt, publication);
      if (this.lastCompletedAt) this.stats.timeBetweenCompletionsMsMax = Math.max(
        this.stats.timeBetweenCompletionsMsMax, completedAt - this.lastCompletedAt
      );
      const slot = this.stats.framesCompleted % this.completionTimes.length;
      this.submitTimes[slot] = tSubmit;
      this.completionTimes[slot] = completedAt;
      this.lastCompletedAt = completedAt;
      this.stats.framesCompleted++;
      let retiredAny = false;
      if (frameBuffers.length > 0) {
        for (let i = 0; i < frameBuffers.length; i++) {
          const b = frameBuffers[i]!;
          if (this.pendingRetireBuffers.delete(b)) {
            this.destroyTrackedBuffer(b);
            retiredAny = true;
          }
        }
      }
      if (retireTexs.length > 0) {
        for (let i = 0; i < retireTexs.length; i++) {
          const entry = retireTexs[i]!;
          if (this.pendingRetireTextures.delete(entry)) {
            this.destroyTrackedTexture(entry.tex, entry.bytes);
            retiredAny = true;
          }
        }
      }
      if (retiredAny) this.syncResourceStats();
      if (sampleLatency) {
        this.gpuDoneInFlight--;
        const gpuDoneMs = performance.now() - tSubmit;
        this.stats.timeGpuDoneMsTotal += gpuDoneMs;
        this.stats.timeGpuDoneSamples++;
        if (gpuDoneMs > this.stats.timeGpuDoneMsMax) {
          this.stats.timeGpuDoneMsMax = Math.round(gpuDoneMs * 10) / 10;
        }
        if (gpuDoneMs > this.stats.timeGpuDoneMsWindowMax) {
          this.stats.timeGpuDoneMsWindowMax = Math.round(gpuDoneMs * 10) / 10;
        }
      }
    });
    if (this.hybrid) {
      this.submittedFrames.add(done);
      const retire = () => this.submittedFrames.delete(done);
      void done.then(retire, retire);
    }
    this.curOps.length = 0;
    this.stats.framesPresented++;
    if (this.hybrid && this.hybrid.stats.pending && !this.benchHoldPromotions) {
      const direct = this.pipeCompileInFlight || this.pipeCompileQueue.length;
      const ring = this.audioRingHeader;
      const running = !!ring && Atomics.load(ring, 3) !== 0;
      const low = running && ((Atomics.load(ring, 0) - Atomics.load(ring, 1)) | 0) < this.pipeCompileLowAudioFrames;
      const pressure = !running || frameCadencePressure(this.stats.framesCompleted, this.completionTimes, 37);
      const heavyPressure = !running || frameCadencePressure(this.stats.framesCompleted, this.completionTimes, 46);
      const limit = direct || low || !pressure ? 0 : Math.min(heavyPressure ? 2 : 1, this.compileCaps().baseCap);
      this.hybrid.pump(this.device, this.stats.framesPresented - 1, limit, running);
    }
    this.syncResourceStats();
  }

  private serializeFrameSnapshot(
    wasmMemU8: Uint8Array,
    frameCmds: Uint32Array,
    preRegs: Uint32Array,
    ranges: Map<number, number>,
    swapIdx: number
  ): ArrayBuffer {
    const intervals = [...ranges.entries()]
      .map(([start, len]) => {
        const s4 = (start & ~3) >>> 0;
        const e4 = Math.min(0x20000000, ((start + len + 3) & ~3) >>> 0);
        return [s4, Math.max(s4, e4)] as [number, number];
      })
      .sort((a, b) => a[0] - b[0]);
    const merged: Array<[number, number]> = [];
    for (const [s, e] of intervals) {
      if (merged.length > 0 && s <= merged[merged.length - 1]![1] + 4096) {
        merged[merged.length - 1]![1] = Math.max(merged[merged.length - 1]![1], e);
      } else {
        merged.push([s, e]);
      }
    }

    const shaders: Array<{ isPixel: number; hLo: number; hHi: number; ucode: Uint32Array }> = [];
    for (const [key, rec] of this.vsShaders) {
      shaders.push({
        isPixel: 0,
        hHi: parseInt(key.slice(0, 8), 16) >>> 0,
        hLo: parseInt(key.slice(8, 16), 16) >>> 0,
        ucode: rec.ucode,
      });
    }
    for (const [key, rec] of this.psShaders) {
      shaders.push({
        isPixel: 1,
        hHi: parseInt(key.slice(0, 8), 16) >>> 0,
        hLo: parseInt(key.slice(8, 16), 16) >>> 0,
        ucode: rec.ucode,
      });
    }

    let totalBytes = 8 * 4 + preRegs.byteLength + frameCmds.byteLength;
    for (const s of shaders) totalBytes += (4 + s.ucode.length) * 4;
    for (const [s, e] of merged) totalBytes += 8 + (e - s);

    const buf = new ArrayBuffer(totalBytes);
    const u32 = new Uint32Array(buf);
    const u8 = new Uint8Array(buf);
    let dw = 0;
    u32[dw++] = 0x31464845;
    u32[dw++] = 1;
    u32[dw++] = preRegs.length;
    u32[dw++] = shaders.length;
    u32[dw++] = frameCmds.length;
    u32[dw++] = merged.length;
    u32[dw++] = swapIdx >>> 0;
    u32[dw++] = 0;

    u32.set(preRegs, dw);
    dw += preRegs.length;
    for (const s of shaders) {
      u32[dw++] = s.isPixel;
      u32[dw++] = s.hLo;
      u32[dw++] = s.hHi;
      u32[dw++] = s.ucode.length;
      u32.set(s.ucode, dw);
      dw += s.ucode.length;
    }
    u32.set(frameCmds, dw);
    dw += frameCmds.length;
    for (const [s, e] of merged) {
      const len = e - s;
      u32[dw++] = s >>> 0;
      u32[dw++] = len >>> 0;
      const srcOff = (this.memBaseOffset + s) >>> 0;
      if (srcOff + len <= wasmMemU8.length) {
        u8.set(wasmMemU8.subarray(srcOff, srcOff + len), dw * 4);
      }
      dw += len >>> 2;
    }
    return buf;
  }

  public async replayFrameSnapshot(snapshotBuf: ArrayBuffer): Promise<void> {
    const snap = this.loadFrameSnapshot(snapshotBuf);
    await snap.run(snap.swapIdx);
  }

  public loadFrameSnapshot(snapshotBuf: ArrayBuffer): { swapIdx: number; run: (swapIdx: number) => Promise<void> } {
    const u32 = new Uint32Array(snapshotBuf);
    const u8 = new Uint8Array(snapshotBuf);
    if (u32[0] !== 0x31464845) throw new Error("Invalid EHF1 snapshot magic");
    const preRegsLen = u32[2]!;
    const shaderCount = u32[3]!;
    const cmdDwords = u32[4]!;
    const chunkCount = u32[5]!;
    const swapIdx = u32[6]!;
    let dw = 8;

    const preRegs = u32.slice(dw, dw + Math.min(preRegsLen, this.regs.length));
    dw += preRegsLen;

    for (let i = 0; i < shaderCount; i++) {
      const isPixel = u32[dw++] !== 0;
      const hLo = u32[dw++]!;
      const hHi = u32[dw++]!;
      const len = u32[dw++]!;
      const ucode = new Uint32Array(len);
      ucode.set(u32.subarray(dw, dw + len));
      dw += len;
      if (!this.lookupShader(isPixel, hLo, hHi)) {
        const hashKey = `${hHi.toString(16).padStart(8, "0")}${hLo.toString(16).padStart(8, "0")}`;
        const rec = this.analyzeShader(ucode, isPixel, hashKey);
        this.recordShaderCensus(hashKey, rec.baseAnalysis);
        this.registerShaderRecord(isPixel, hLo, hHi, rec);
        this.stats.uniqueShaders++;
      }
    }

    const frameCmds = u32.subarray(dw, dw + cmdDwords);
    dw += cmdDwords;

    let guestBuf: ArrayBufferLike;
    try {
      const wasmMem = new WebAssembly.Memory({ initial: 8192, maximum: 65536, shared: true });
      guestBuf = wasmMem.buffer;
      this.guestWasmMem = wasmMem;
      this.exactHasher.attachSharedMemory(wasmMem);
      this.stats.hasherMode = this.exactHasher.mode;
      if (this.vtxShadowMem) this.vtxMemComparer.attach(wasmMem, this.vtxShadowMem);
      if (this.idxShadowMem) this.idxMemComparer.attach(wasmMem, this.idxShadowMem);
    } catch {
      try {
        const wasmMem = new WebAssembly.Memory({ initial: 8192, maximum: 8192 });
        guestBuf = wasmMem.buffer;
        this.guestWasmMem = wasmMem;
        this.exactHasher.attachSharedMemory(wasmMem);
        this.stats.hasherMode = this.exactHasher.mode;
        if (this.vtxShadowMem) this.vtxMemComparer.attach(wasmMem, this.vtxShadowMem);
        if (this.idxShadowMem) this.idxMemComparer.attach(wasmMem, this.idxShadowMem);
      } catch {
        guestBuf = new ArrayBuffer(0x20000000);
      }
    }
    const guestU8 = new Uint8Array(guestBuf);
    for (let c = 0; c < chunkCount; c++) {
      const phys = u32[dw++]!;
      const len = u32[dw++]!;
      if (phys + len <= guestU8.length) {
        guestU8.set(u8.subarray(dw * 4, dw * 4 + len), phys);
      }
      dw += len >>> 2;
    }

    if (u32[1]! >= 2 && dw < u32.length) {
      const n = u32[dw++]!;
      for (let i = 0; i < n; i++) {
        const phys = u32[dw++]!, w = u32[dw++]!, h = u32[dw++]!, fc = u32[dw++]!;
        const rb = u32[dw++]! !== 0, bpr = u32[dw++]!, byteLen = u32[dw++]!;
        const fmt = CARRIED_FORMATS[fc];
        if (fmt) {
          const e = this.getOrCreateResolvedTexture(phys, w, h, fmt, rb, swapIdx - 1);
          this.device.queue.writeTexture({ texture: e.tex }, u8.subarray(dw * 4, dw * 4 + byteLen), { bytesPerRow: bpr, rowsPerImage: h }, [w, h]);
        }
        dw += (byteLen + 3) >>> 2;
      }
    }
    const cmdOffBytes = 0x1f800000;
    const guestU32 = new Uint32Array(guestBuf);
    guestU32.set(frameCmds, cmdOffBytes >>> 2);

    return {
      swapIdx,
      run: async (runSwapIdx: number) => {
        this.regs.set(preRegs, 0);
        const prevOffset = this.memBaseOffset;
        this.memBaseOffset = 0;
        let pending: Promise<void> | undefined;
        try {
          pending = this.executeFrame(guestU8, guestU32, cmdOffBytes, cmdDwords, runSwapIdx);
        } finally {
          this.memBaseOffset = prevOffset;
        }
        if (pending) await pending;
      },
    };
  }

  async capturePresentRgba(): Promise<{
    width: number;
    height: number;
    rgba: Uint8Array;
    sha256: string;
    nonBlackRatio: number;
  }> {
    const bytesPerRow = CANVAS_W * 4;
    const readBuf = this.createTrackedBuffer({
      size: bytesPerRow * CANVAS_H,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = this.device.createCommandEncoder();
    if (this.presentTexStale && this.lastPresentFrontView) {
      if (!this.capturePresentUniformBuf) {
        this.capturePresentUniformBuf = this.createTrackedBuffer({
          size: 256,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
      }
      this.device.queue.writeBuffer(
        this.capturePresentUniformBuf,
        0,
        this.lastPresentFrontRbSwap ? WebGpuExecutor.PRESENT_RB_SWAP_U : WebGpuExecutor.PRESENT_NORMAL_U
      );
      const capBg = this.getOrCreateBlitBg(
        this.capturePresentUniformBuf,
        this.getGpuObjId(this.capturePresentUniformBuf),
        this.lastPresentFrontView
      );
      const capPass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: this.presentView,
            loadOp: "clear",
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            storeOp: "store",
          },
        ],
      });
      capPass.setPipeline(this.getBlitPipeline(this.presentFormat));
      capPass.setBindGroup(0, capBg, [0]);
      capPass.draw(3, 1, 0, 0);
      capPass.end();
      this.presentTexStale = false;
    }
    enc.copyTextureToBuffer(
      { texture: this.presentTex },
      { buffer: readBuf, bytesPerRow, rowsPerImage: CANVAS_H },
      [CANVAS_W, CANVAS_H]
    );
    this.device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(readBuf.getMappedRange());
    const rgba = new Uint8Array(mapped.length);
    rgba.set(mapped);
    readBuf.unmap();
    this.destroyTrackedBuffer(readBuf);

    let nonBlack = 0;
    const totalPixels = CANVAS_W * CANVAS_H;
    for (let i = 0; i < rgba.length; i += 4) {
      if (rgba[i]! > 4 || rgba[i + 1]! > 4 || rgba[i + 2]! > 4) nonBlack++;
    }
    const digest = await crypto.subtle.digest("SHA-256", rgba);
    const sha256 = Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
    return {
      width: CANVAS_W,
      height: CANVAS_H,
      rgba,
      sha256,
      nonBlackRatio: nonBlack / totalPixels,
    };
  }

  capturePresentRoi(
    x: number,
    y: number,
    w: number,
    h: number
  ): Promise<{ width: number; height: number; rgba: Uint8Array } | null> {
    if (this.pendingRoiReq) {
      this.pendingRoiReq.resolve(null);
      this.pendingRoiReq = null;
    }
    return new Promise((resolve) => {
      this.pendingRoiReq = { x, y, w, h, resolve };
    });
  }
}
