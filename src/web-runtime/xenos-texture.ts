import { ExactU32Hasher } from "./exact-hash";

const sharedExactTexHasher = new ExactU32Hasher();

export interface XenosTextureFormatInfo {
  webgpuFormat: GPUTextureFormat;
  blockWidth: number;
  blockHeight: number;
  guestBytesPerBlock: number;
  hostBytesPerBlock: number;
  needsSoftwareUnpack: boolean;
}

export function isGuestIeeeFloatFormat(fmt: number): boolean {
  return (
    fmt === 27 ||
    fmt === 28 ||
    fmt === 29 ||
    fmt === 30 ||
    fmt === 31 ||
    fmt === 32 ||
    fmt === 36 ||
    fmt === 37 ||
    fmt === 38
  );
}

export function computeGuestTexture2DFootprintBytes(
  width: number,
  height: number,
  pitchTexels: number,
  tiled: boolean,
  info: XenosTextureFormatInfo
): number {
  const blocksX = Math.max(1, Math.ceil(width / info.blockWidth));
  const blocksY = Math.max(1, Math.ceil(height / info.blockHeight));
  const pitchBlocks = Math.max(blocksX, Math.ceil(Math.max(pitchTexels, width) / info.blockWidth));
  const bpb = info.guestBytesPerBlock;
  if (tiled) {
    const tilePitch = (pitchBlocks + 31) & ~31;
    const tileHeight = (blocksY + 31) & ~31;
    return Math.max(4096, (tilePitch * tileHeight * bpb + 4095) & ~4095);
  }
  const linearRowBytes = (pitchBlocks * bpb + 255) & ~255;
  return Math.max(256, linearRowBytes * blocksY);
}

export function computeGuestTextureCubeFootprintBytes(
  width: number,
  height: number,
  pitchTexels: number,
  tiled: boolean,
  info: XenosTextureFormatInfo,
  faceCount = 6
): number {
  const faces = Math.max(1, Math.min(6, faceCount | 0));
  if (faces === 1) {
    return computeGuestTexture2DFootprintBytes(width, height, pitchTexels, tiled, info);
  }
  const blocksX = Math.max(1, Math.ceil(width / info.blockWidth));
  const blocksY = Math.max(1, Math.ceil(height / info.blockHeight));
  const pitchBlocks = Math.max(blocksX, Math.ceil(Math.max(pitchTexels, width) / info.blockWidth));
  const bpb = info.guestBytesPerBlock;
  const tilePitchBlocks = tiled ? ((pitchBlocks + 31) & ~31) : pitchBlocks;
  const tileHeightBlocks = tiled ? ((blocksY + 31) & ~31) : blocksY;
  const faceGuestBytes = tiled
    ? ((tilePitchBlocks * tileHeightBlocks * bpb + 4095) & ~4095)
    : ((((pitchBlocks * bpb + 255) & ~255) * blocksY + 4095) & ~4095);
  return Math.max(256, faceGuestBytes * faces);
}

export function computeGuestTexture3DFootprintBytes(
  width: number,
  height: number,
  depth: number,
  pitchTexels: number,
  tiled: boolean,
  info: XenosTextureFormatInfo
): number {
  const blocksX = Math.max(1, Math.ceil(width / info.blockWidth));
  const blocksY = Math.max(1, Math.ceil(height / info.blockHeight));
  const pitchBlocks = Math.max(blocksX, Math.ceil(Math.max(pitchTexels, width) / info.blockWidth));
  const bpb = info.guestBytesPerBlock;
  const alignedHeightBlocks = (blocksY + 31) & ~31;
  if (tiled) {
    const tilePitch = (pitchBlocks + 31) & ~31;
    const alignedDepth = (Math.max(1, depth) + 3) & ~3;
    return Math.max(256, tilePitch * alignedHeightBlocks * alignedDepth * bpb);
  }
  const linearRowBytes = (pitchBlocks * bpb + 255) & ~255;
  return Math.max(256, linearRowBytes * alignedHeightBlocks * Math.max(1, depth));
}

export function getXenosTextureFormatInfo(fmt: number, hasBc: boolean, signBits = 0): XenosTextureFormatInfo {
  switch (fmt) {
    case 2:
    case 8:
    case 9:
    case 43:
      return { webgpuFormat: "r8unorm", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 1, hostBytesPerBlock: 1, needsSoftwareUnpack: false };
    case 10: {
      const isSignedXy = (signBits & 0x0f) === 0x05;
      return { webgpuFormat: isSignedXy ? "rg8snorm" : "rg8unorm", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 2, hostBytesPerBlock: 2, needsSoftwareUnpack: false };
    }
    case 3:
    case 4:
    case 5:
    case 15:
      return { webgpuFormat: "rgba8unorm", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 2, hostBytesPerBlock: 4, needsSoftwareUnpack: true };
    case 6:
    case 14:
    case 50:
    case 62:
      return { webgpuFormat: "rgba8unorm", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 4, hostBytesPerBlock: 4, needsSoftwareUnpack: false };
    case 7:
    case 54:
    case 63:
      return { webgpuFormat: "rgb10a2unorm", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 4, hostBytesPerBlock: 4, needsSoftwareUnpack: false };
    case 16:
    case 17:
    case 55:
    case 56:
      return { webgpuFormat: "rgba16float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 4, hostBytesPerBlock: 8, needsSoftwareUnpack: true };
    case 18:
    case 51:
      return hasBc
        ? { webgpuFormat: "bc1-rgba-unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 8, hostBytesPerBlock: 8, needsSoftwareUnpack: false }
        : { webgpuFormat: "rgba8unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 8, hostBytesPerBlock: 64, needsSoftwareUnpack: true };
    case 19:
    case 52:
      return hasBc
        ? { webgpuFormat: "bc2-rgba-unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 16, hostBytesPerBlock: 16, needsSoftwareUnpack: false }
        : { webgpuFormat: "rgba8unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 16, hostBytesPerBlock: 64, needsSoftwareUnpack: true };
    case 20:
    case 53:
      return hasBc
        ? { webgpuFormat: "bc3-rgba-unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 16, hostBytesPerBlock: 16, needsSoftwareUnpack: false }
        : { webgpuFormat: "rgba8unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 16, hostBytesPerBlock: 64, needsSoftwareUnpack: true };
    case 59:
      return hasBc
        ? { webgpuFormat: "bc4-r-unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 8, hostBytesPerBlock: 8, needsSoftwareUnpack: false }
        : { webgpuFormat: "r8unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 8, hostBytesPerBlock: 16, needsSoftwareUnpack: true };
    case 49:
      return hasBc
        ? { webgpuFormat: "bc5-rg-unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 16, hostBytesPerBlock: 16, needsSoftwareUnpack: false }
        : { webgpuFormat: "rg8unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 16, hostBytesPerBlock: 32, needsSoftwareUnpack: true };
    case 58:
    case 61:
      return { webgpuFormat: "r8unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 8, hostBytesPerBlock: 16, needsSoftwareUnpack: true };
    case 60:
      return { webgpuFormat: "rg8unorm", blockWidth: 4, blockHeight: 4, guestBytesPerBlock: 8, hostBytesPerBlock: 32, needsSoftwareUnpack: true };
    case 22:
    case 23:
      return { webgpuFormat: "r32float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 4, hostBytesPerBlock: 4, needsSoftwareUnpack: true };
    case 24:
      return { webgpuFormat: "r16float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 2, hostBytesPerBlock: 2, needsSoftwareUnpack: true };
    case 25:
    case 13:
      return { webgpuFormat: "rg16float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 4, hostBytesPerBlock: 4, needsSoftwareUnpack: true };
    case 26:
    case 21:
      return { webgpuFormat: "rgba16float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 8, hostBytesPerBlock: 8, needsSoftwareUnpack: true };
    case 27:
    case 30:
      return { webgpuFormat: "r16float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 2, hostBytesPerBlock: 2, needsSoftwareUnpack: false };
    case 28:
    case 31:
      return { webgpuFormat: "rg16float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 4, hostBytesPerBlock: 4, needsSoftwareUnpack: false };
    case 29:
    case 32:
      return { webgpuFormat: "rgba16float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 8, hostBytesPerBlock: 8, needsSoftwareUnpack: false };
    case 36:
      return { webgpuFormat: "r32float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 4, hostBytesPerBlock: 4, needsSoftwareUnpack: false };
    case 37:
      return { webgpuFormat: "rg32float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 8, hostBytesPerBlock: 8, needsSoftwareUnpack: false };
    case 38:
      return { webgpuFormat: "rgba32float", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 16, hostBytesPerBlock: 16, needsSoftwareUnpack: false };
    case 1:
      return { webgpuFormat: "r8unorm", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 1, hostBytesPerBlock: 1, needsSoftwareUnpack: true };
    default:
      return { webgpuFormat: "rgba8unorm", blockWidth: 1, blockHeight: 1, guestBytesPerBlock: 4, hostBytesPerBlock: 4, needsSoftwareUnpack: false };
  }
}

export function getTiledOffset2D(x: number, y: number, pitchBlocks: number, bpbLog2: number): number {
  const pitch = (pitchBlocks + 31) & ~31;
  const macro = ((x >> 5) + (y >> 5) * (pitch >> 5)) << (bpbLog2 + 7);
  const micro = ((x & 7) + ((y & 0xe) << 2)) << bpbLog2;
  const offset = macro + ((micro & ~0xf) << 1) + (micro & 0xf) + ((y & 1) << 4);
  return (
    ((offset & ~0x1ff) << 3) +
    ((y & 16) << 7) +
    ((offset & 0x1c0) << 2) +
    (((((y & 8) >> 2) + (x >> 3)) & 3) << 6) +
    (offset & 0x3f)
  );
}

export function getTiledOffset3D(
  x: number,
  y: number,
  z: number,
  pitchBlocks: number,
  heightBlocks: number,
  bpbLog2: number
): number {
  const pitch = (pitchBlocks + 31) & ~31;
  const height = (heightBlocks + 31) & ~31;
  const macroOuter = ((y >> 4) + (z >> 2) * (height >> 4)) * (pitch >> 5);
  const macro = ((((x >> 5) + macroOuter) << (bpbLog2 + 6)) & 0xfffffff) << 1;
  const micro = (((x & 7) + ((y & 6) << 2)) << (bpbLog2 + 6)) >> 6;
  const offsetOuter = ((y >> 3) + (z >> 2)) & 1;
  const offset1 = offsetOuter + ((((x >> 3) + (offsetOuter << 1)) & 3) << 1);
  const offset2 =
    ((macro + (micro & ~15)) << 1) +
    (micro & 15) +
    ((z & 3) << (bpbLog2 + 6)) +
    ((y & 1) << 4);
  let addr = (offset1 & 1) << 3;
  addr += (offset2 >> 6) & 7;
  addr <<= 3;
  addr += offset1 & ~1;
  addr <<= 2;
  addr += offset2 & ~511;
  addr <<= 3;
  addr += offset2 & 63;
  return addr;
}

const TILE_TABLES: Array<Int32Array | undefined> = [];
export function getTiledInTileTable(bpbLog2: number): Int32Array {
  let t = TILE_TABLES[bpbLog2];
  if (!t) {
    t = new Int32Array(1024);
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) t[y * 32 + x] = getTiledOffset2D(x, y, 32, bpbLog2);
    TILE_TABLES[bpbLog2] = t;
  }
  return t;
}

const tiledInTileWordsCache = new Map<number, Int32Array>();
function getTiledInTileWordsTable(bpbLog2: number): Int32Array {
  let t = tiledInTileWordsCache.get(bpbLog2);
  if (!t) {
    const bytes = getTiledInTileTable(bpbLog2);
    t = new Int32Array(1024);
    for (let i = 0; i < 1024; i++) t[i] = bytes[i]! >>> 2;
    tiledInTileWordsCache.set(bpbLog2, t);
  }
  return t;
}

export function untileBlocks2DFast(
  mem: Uint8Array,
  memBase: number,
  blocksX: number,
  blocksY: number,
  pitchBlocks: number,
  bpbLog2: number,
  out: Uint8Array
): boolean {
  if (bpbLog2 < 2 || (memBase & 3) !== 0 || (mem.byteOffset & 3) !== 0 || (out.byteOffset & 3) !== 0) return false;
  const Tw = getTiledInTileWordsTable(bpbLog2);
  const wordsPerBlock = 1 << (bpbLog2 - 2);
  const mem32 = new Uint32Array(mem.buffer, mem.byteOffset, mem.byteLength >>> 2);
  const out32 = new Uint32Array(out.buffer, out.byteOffset, out.byteLength >>> 2);
  const macroPitch = ((pitchBlocks + 31) & ~31) >> 5;
  const macroWords = 1 << (bpbLog2 + 8);
  const memWords = mem32.length;
  const base32 = memBase >>> 2;
  if (wordsPerBlock === 1) {
    for (let by = 0; by < blocksY; by++) {
      const tRow = (by & 31) << 5;
      const macroRow = (by >> 5) * macroPitch;
      let dst = by * blocksX;
      for (let bx = 0; bx < blocksX; bx++) {
        const src = base32 + (macroRow + (bx >> 5)) * macroWords + Tw[tRow + (bx & 31)]!;
        if (src < memWords) out32[dst] = mem32[src]!;
        dst++;
      }
    }
  } else if (wordsPerBlock === 2) {
    for (let by = 0; by < blocksY; by++) {
      const tRow = (by & 31) << 5;
      const macroRow = (by >> 5) * macroPitch;
      let dst = by * blocksX * 2;
      for (let bx = 0; bx < blocksX; bx++) {
        const src = base32 + (macroRow + (bx >> 5)) * macroWords + Tw[tRow + (bx & 31)]!;
        if (src + 2 <= memWords) {
          out32[dst] = mem32[src]!;
          out32[dst + 1] = mem32[src + 1]!;
        }
        dst += 2;
      }
    }
  } else if (wordsPerBlock === 4) {
    for (let by = 0; by < blocksY; by++) {
      const tRow = (by & 31) << 5;
      const macroRow = (by >> 5) * macroPitch;
      let dst = by * blocksX * 4;
      for (let bx = 0; bx < blocksX; bx++) {
        const src = base32 + (macroRow + (bx >> 5)) * macroWords + Tw[tRow + (bx & 31)]!;
        if (src + 4 <= memWords) {
          out32[dst] = mem32[src]!;
          out32[dst + 1] = mem32[src + 1]!;
          out32[dst + 2] = mem32[src + 2]!;
          out32[dst + 3] = mem32[src + 3]!;
        }
        dst += 4;
      }
    }
  } else {
    for (let by = 0; by < blocksY; by++) {
      const tRow = (by & 31) << 5;
      const macroRow = (by >> 5) * macroPitch;
      let dst = by * blocksX * wordsPerBlock;
      for (let bx = 0; bx < blocksX; bx++) {
        const src = base32 + (macroRow + (bx >> 5)) * macroWords + Tw[tRow + (bx & 31)]!;
        if (src + wordsPerBlock <= memWords) {
          for (let w = 0; w < wordsPerBlock; w++) out32[dst + w] = mem32[src + w]!;
        }
        dst += wordsPerBlock;
      }
    }
  }
  return true;
}

function log2Int(v: number): number {
  if (v <= 1) return 0;
  if (v <= 2) return 1;
  if (v <= 4) return 2;
  if (v <= 8) return 3;
  return 4;
}

function applyEndianSwapInPlace(buf: Uint8Array, endian: number): void {
  if (endian !== 0 && (buf.byteOffset & 3) === 0 && (buf.length & 3) === 0) {
    const w = new Uint32Array(buf.buffer, buf.byteOffset, buf.length >>> 2);
    if (endian === 1) {
      for (let i = 0; i < w.length; i++) { const v = w[i]!; w[i] = ((v & 0x00ff00ff) << 8) | ((v >>> 8) & 0x00ff00ff); }
    } else if (endian === 2) {
      for (let i = 0; i < w.length; i++) { const v = w[i]!; w[i] = (v << 24) | ((v & 0xff00) << 8) | ((v >>> 8) & 0xff00) | (v >>> 24); }
    } else if (endian === 3) {
      for (let i = 0; i < w.length; i++) { const v = w[i]!; w[i] = (v << 16) | (v >>> 16); }
    }
    return;
  }
  if (endian === 1) {
    for (let i = 0; i + 1 < buf.length; i += 2) {
      const t = buf[i]!;
      buf[i] = buf[i + 1]!;
      buf[i + 1] = t;
    }
  } else if (endian === 2) {
    for (let i = 0; i + 3 < buf.length; i += 4) {
      const a = buf[i]!, b = buf[i + 1]!, c = buf[i + 2]!, d = buf[i + 3]!;
      buf[i] = d;
      buf[i + 1] = c;
      buf[i + 2] = b;
      buf[i + 3] = a;
    }
  } else if (endian === 3) {
    for (let i = 0; i + 3 < buf.length; i += 4) {
      const a = buf[i]!, b = buf[i + 1]!, c = buf[i + 2]!, d = buf[i + 3]!;
      buf[i] = c;
      buf[i + 1] = d;
      buf[i + 2] = a;
      buf[i + 3] = b;
    }
  }
}

const F32_SCRATCH = new Float32Array(1);
const U32_SCRATCH = new Uint32Array(F32_SCRATCH.buffer);
const CTX1_PR = new Uint8Array(4);
const CTX1_PG = new Uint8Array(4);

function f32ToF16Bits(val: number): number {
  F32_SCRATCH[0] = val;
  const u32 = U32_SCRATCH[0]!;
  const sign = (u32 >>> 16) & 0x8000;
  const exp = ((u32 >>> 23) & 0xff) - 112;
  const frac = u32 & 0x7fffff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | (frac >>> 13);
}

let u16ToF16Lut: Uint16Array | null = null;
function getU16ToF16Lut(): Uint16Array {
  if (!u16ToF16Lut) {
    const lut = new Uint16Array(65536);
    for (let i = 0; i < 65536; i++) {
      lut[i] = f32ToF16Bits(i / 65535.0);
    }
    u16ToF16Lut = lut;
  }
  return u16ToF16Lut;
}

export interface TextureDecodeScratch {
  raw: Uint8Array;
  out: Uint8Array;
}

function allocScratch(
  scratch: TextureDecodeScratch | undefined,
  slot: "raw" | "out",
  size: number,
  zeroFill: boolean
): Uint8Array {
  if (!scratch) return new Uint8Array(size);
  let buf = scratch[slot];
  if (buf.length < size) {
    buf = new Uint8Array((size + 4095) & ~4095);
    scratch[slot] = buf;
  }
  const view = buf.subarray(0, size);
  if (zeroFill) view.fill(0);
  return view;
}

export function hashGuestRangeExact(
  mem: Uint8Array,
  baseOffset: number,
  byteLen: number,
  memU32?: Uint32Array
): number {
  return sharedExactTexHasher.hashBytes(mem, baseOffset, byteLen, memU32);
}

export function hashGuestRangeSampled(
  mem: Uint8Array,
  baseOffset: number,
  byteLen: number,
  memU32?: Uint32Array
): number {
  return hashGuestRangeExact(mem, baseOffset, byteLen, memU32);
}

export interface DecodedTextureSlice {
  data: Uint8Array;
  bytesPerRow: number;
  rowsPerImage: number;
  uploadWidth: number;
  uploadHeight: number;
}

export function decodeGuestTextureSlice2D(
  mem: Uint8Array,
  guestPhysBase: number,
  width: number,
  height: number,
  pitchTexels: number,
  tiled: boolean,
  format: number,
  endian: number,
  info: XenosTextureFormatInfo,
  memBaseOffset = 0xa0000000,
  scratch?: TextureDecodeScratch
): DecodedTextureSlice {
  const bw = info.blockWidth;
  const bh = info.blockHeight;
  const bpb = info.guestBytesPerBlock;
  const bpbLog2 = log2Int(bpb);

  const blocksX = Math.max(1, Math.ceil(width / bw));
  const blocksY = Math.max(1, Math.ceil(height / bh));
  const pitchBlocks = Math.max(blocksX, Math.ceil(Math.max(pitchTexels, width) / bw));
  const linearRowBytes = ((pitchBlocks * bpb + 255) & ~255);
  const memBase = (memBaseOffset + (guestPhysBase & 0x1fffffff)) >>> 0;

  const rawTight = allocScratch(scratch, "raw", blocksX * blocksY * bpb, true);
  if (!tiled) {
    for (let by = 0; by < blocksY; by++) {
      const srcOff = memBase + by * linearRowBytes;
      const dstOff = by * blocksX * bpb;
      const rowBytes = blocksX * bpb;
      if (srcOff + rowBytes <= mem.length) {
        rawTight.set(mem.subarray(srcOff, srcOff + rowBytes), dstOff);
      }
    }
  } else if (!untileBlocks2DFast(mem, memBase, blocksX, blocksY, pitchBlocks, bpbLog2, rawTight)) {
    for (let by = 0; by < blocksY; by++) {
      const dstRow = by * blocksX * bpb;
      for (let bx = 0; bx < blocksX; bx++) {
        const tiledOff = getTiledOffset2D(bx, by, pitchBlocks, bpbLog2);
        const srcOff = memBase + tiledOff;
        const dstOff = dstRow + bx * bpb;
        if (srcOff >= 0 && srcOff + bpb <= mem.length) {
          for (let k = 0; k < bpb; k++) {
            rawTight[dstOff + k] = mem[srcOff + k]!;
          }
        }
      }
    }
  }

  applyEndianSwapInPlace(rawTight, endian);

  const uploadWidth = bw > 1 ? blocksX * bw : width;
  const uploadHeight = bh > 1 ? blocksY * bh : height;

  if (!info.needsSoftwareUnpack) {
    const rowRawBytes = blocksX * info.hostBytesPerBlock;
    const bytesPerRow = Math.max(256, (rowRawBytes + 255) & ~255);
    if (bytesPerRow === rowRawBytes) {
      return { data: rawTight, bytesPerRow, rowsPerImage: blocksY, uploadWidth, uploadHeight };
    }
    const padded = allocScratch(scratch, "out", bytesPerRow * blocksY, false);
    for (let by = 0; by < blocksY; by++) {
      padded.set(rawTight.subarray(by * rowRawBytes, (by + 1) * rowRawBytes), by * bytesPerRow);
    }
    return { data: padded, bytesPerRow, rowsPerImage: blocksY, uploadWidth, uploadHeight };
  }

  if (format === 58 || format === 61) {
    const outW = blocksX * 4;
    const outH = blocksY * 4;
    const bytesPerRow = Math.max(256, (outW + 255) & ~255);
    const out = allocScratch(scratch, "out", bytesPerRow * outH, false);
    for (let by = 0; by < blocksY; by++) {
      for (let bx = 0; bx < blocksX; bx++) {
        const s = (by * blocksX + bx) * 8;
        for (let py = 0; py < 4; py++) {
          const row16 = rawTight[s + py * 2]! | (rawTight[s + py * 2 + 1]! << 8);
          const dstRow = (by * 4 + py) * bytesPerRow + bx * 4;
          for (let px = 0; px < 4; px++) {
            const nib = (row16 >>> (px * 4)) & 0xf;
            out[dstRow + px] = (nib << 4) | nib;
          }
        }
      }
    }
    return { data: out, bytesPerRow, rowsPerImage: outH, uploadWidth: outW, uploadHeight: outH };
  }

  if (format === 60) {
    const outW = blocksX * 4;
    const outH = blocksY * 4;
    const bytesPerRow = Math.max(256, (outW * 2 + 255) & ~255);
    const out = allocScratch(scratch, "out", bytesPerRow * outH, false);
    const pr = CTX1_PR;
    const pg = CTX1_PG;
    for (let by = 0; by < blocksY; by++) {
      for (let bx = 0; bx < blocksX; bx++) {
        const s = (by * blocksX + bx) * 8;
        const r0 = rawTight[s]!, g0 = rawTight[s + 1]!;
        const r1 = rawTight[s + 2]!, g1 = rawTight[s + 3]!;
        pr[0] = r0; pr[1] = r1; pr[2] = ((2 * r0 + r1 + 1) / 3) | 0; pr[3] = ((r0 + 2 * r1 + 1) / 3) | 0;
        pg[0] = g0; pg[1] = g1; pg[2] = ((2 * g0 + g1 + 1) / 3) | 0; pg[3] = ((g0 + 2 * g1 + 1) / 3) | 0;
        for (let py = 0; py < 4; py++) {
          const idxByte = rawTight[s + 4 + py]!;
          const dstRow = (by * 4 + py) * bytesPerRow + bx * 8;
          for (let px = 0; px < 4; px++) {
            const code = (idxByte >>> (px * 2)) & 3;
            out[dstRow + px * 2] = pr[code]!;
            out[dstRow + px * 2 + 1] = pg[code]!;
          }
        }
      }
    }
    return { data: out, bytesPerRow, rowsPerImage: outH, uploadWidth: outW, uploadHeight: outH };
  }

  if (format === 22 || format === 23) {
    const bytesPerRow = Math.max(256, (width * 4 + 255) & ~255);
    const out = allocScratch(scratch, "out", bytesPerRow * height, false);
    const outF32 = new Float32Array(out.buffer, out.byteOffset, out.byteLength >>> 2);
    const inU32 = new Uint32Array(rawTight.buffer, rawTight.byteOffset, rawTight.byteLength >>> 2);
    const strideF32 = bytesPerRow >>> 2;
    for (let y = 0; y < height; y++) {
      const sRow = y * width;
      const dRow = y * strideF32;
      for (let x = 0; x < width; x++) {
        const w = inU32[sRow + x]!;
        const d24 = w >>> 8;
        let depth: number;
        if (format === 23) {
          const exp = (d24 >>> 20) & 0xf;
          const man = d24 & 0xfffff;
          depth = exp === 0 ? man * Math.pow(2, -34) : (1.0 + man * Math.pow(2, -20)) * Math.pow(2, exp - 15);
        } else {
          depth = d24 / 16777215.0;
        }
        outF32[dRow + x] = depth < 0 ? 0 : depth > 1 ? 1 : depth;
      }
    }
    return { data: out, bytesPerRow, rowsPerImage: height, uploadWidth: width, uploadHeight: height };
  }

  if (format === 4 || format === 3 || format === 15 || format === 5) {
    const bytesPerRow = Math.max(256, (width * 4 + 255) & ~255);
    const out = allocScratch(scratch, "out", bytesPerRow * height, false);
    const inU16 = new Uint16Array(rawTight.buffer, rawTight.byteOffset, rawTight.byteLength >>> 1);
    for (let y = 0; y < height; y++) {
      const sRow = y * width;
      const dRow = y * bytesPerRow;
      for (let x = 0; x < width; x++) {
        const p = inU16[sRow + x]!;
        const o = dRow + x * 4;
        if (format === 4) {
          out[o] = ((p & 0x1f) * 255 / 31) | 0;
          out[o + 1] = (((p >>> 5) & 0x3f) * 255 / 63) | 0;
          out[o + 2] = (((p >>> 11) & 0x1f) * 255 / 31) | 0;
          out[o + 3] = 255;
        } else if (format === 3) {
          out[o] = ((p & 0x1f) * 255 / 31) | 0;
          out[o + 1] = (((p >>> 5) & 0x1f) * 255 / 31) | 0;
          out[o + 2] = (((p >>> 10) & 0x1f) * 255 / 31) | 0;
          out[o + 3] = (p & 0x8000) ? 255 : 0;
        } else {
          out[o] = (p & 0xf) * 17;
          out[o + 1] = ((p >>> 4) & 0xf) * 17;
          out[o + 2] = ((p >>> 8) & 0xf) * 17;
          out[o + 3] = ((p >>> 12) & 0xf) * 17;
        }
      }
    }
    return { data: out, bytesPerRow, rowsPerImage: height, uploadWidth: width, uploadHeight: height };
  }

  const comps = info.hostBytesPerBlock / 2;
  const bytesPerRow = Math.max(256, (width * info.hostBytesPerBlock + 255) & ~255);
  const out = allocScratch(scratch, "out", bytesPerRow * height, false);
  const outU16 = new Uint16Array(out.buffer, out.byteOffset, out.byteLength >>> 1);
  const inU16 = new Uint16Array(rawTight.buffer, rawTight.byteOffset, rawTight.byteLength >>> 1);
  const lut = getU16ToF16Lut();
  const rowU16 = width * comps;
  const dstStrideU16 = bytesPerRow >>> 1;
  const inLen = inU16.length;
  for (let y = 0; y < height; y++) {
    const sRow = y * rowU16;
    const dRow = y * dstStrideU16;
    if (sRow + rowU16 <= inLen) {
      for (let i = 0; i < rowU16; i++) {
        outU16[dRow + i] = lut[inU16[sRow + i]!]!;
      }
    } else {
      for (let i = 0; i < rowU16; i++) {
        const sIdx = sRow + i;
        outU16[dRow + i] = sIdx < inLen ? lut[inU16[sIdx]!]! : 0;
      }
    }
  }
  return { data: out, bytesPerRow, rowsPerImage: height, uploadWidth: width, uploadHeight: height };
}

export interface DecodedTextureVolume {
  data: Uint8Array;
  bytesPerRow: number;
  rowsPerImage: number;
  uploadWidth: number;
  uploadHeight: number;
  depthOrLayers: number;
}

export function decodeGuestTexture3D(
  mem: Uint8Array,
  guestPhysBase: number,
  width: number,
  height: number,
  depth: number,
  pitchTexels: number,
  tiled: boolean,
  format: number,
  endian: number,
  info: XenosTextureFormatInfo,
  memBaseOffset = 0xa0000000
): DecodedTextureVolume {
  const bw = info.blockWidth;
  const bh = info.blockHeight;
  const bpb = info.guestBytesPerBlock;
  const bpbLog2 = log2Int(bpb);
  const blocksX = Math.max(1, Math.ceil(width / bw));
  const blocksY = Math.max(1, Math.ceil(height / bh));
  const pitchBlocks = Math.max(blocksX, Math.ceil(Math.max(pitchTexels, width) / bw));
  const memBase = (memBaseOffset + (guestPhysBase & 0x1fffffff)) >>> 0;
  const linearRowBytes = ((pitchBlocks * bpb + 255) & ~255);
  const alignedHeightBlocks = (blocksY + 31) & ~31;

  const uploadWidth = bw > 1 ? blocksX * bw : width;
  const uploadHeight = bh > 1 ? blocksY * bh : height;
  const rowRawBytes = blocksX * bpb;
  const bytesPerRow = Math.max(256, (rowRawBytes + 255) & ~255);
  const sliceBytes = bytesPerRow * blocksY;
  const out = new Uint8Array(sliceBytes * depth);

  for (let z = 0; z < depth; z++) {
    const rawSlice = new Uint8Array(blocksX * blocksY * bpb);
    if (!tiled) {
      const sliceBase = memBase + z * linearRowBytes * alignedHeightBlocks;
      for (let by = 0; by < blocksY; by++) {
        const srcOff = sliceBase + by * linearRowBytes;
        const dstOff = by * rowRawBytes;
        if (srcOff + rowRawBytes <= mem.length) {
          rawSlice.set(mem.subarray(srcOff, srcOff + rowRawBytes), dstOff);
        }
      }
    } else {
      for (let by = 0; by < blocksY; by++) {
        const dstRow = by * rowRawBytes;
        for (let bx = 0; bx < blocksX; bx++) {
          const tiledOff = getTiledOffset3D(bx, by, z, pitchBlocks, alignedHeightBlocks, bpbLog2);
          const srcOff = memBase + tiledOff;
          const dstOff = dstRow + bx * bpb;
          if (srcOff >= 0 && srcOff + bpb <= mem.length) {
            for (let k = 0; k < bpb; k++) rawSlice[dstOff + k] = mem[srcOff + k]!;
          }
        }
      }
    }
    applyEndianSwapInPlace(rawSlice, endian);
    const outSliceBase = z * sliceBytes;
    for (let by = 0; by < blocksY; by++) {
      out.set(rawSlice.subarray(by * rowRawBytes, (by + 1) * rowRawBytes), outSliceBase + by * bytesPerRow);
    }
  }
  return {
    data: out,
    bytesPerRow,
    rowsPerImage: blocksY,
    uploadWidth,
    uploadHeight,
    depthOrLayers: depth,
  };
}

export function decodeGuestTextureCube(
  mem: Uint8Array,
  guestPhysBase: number,
  width: number,
  height: number,
  pitchTexels: number,
  tiled: boolean,
  format: number,
  endian: number,
  info: XenosTextureFormatInfo,
  memBaseOffset = 0xa0000000,
  faceCount = 6
): DecodedTextureVolume {
  const faces = Math.max(1, Math.min(6, faceCount | 0));
  const bw = info.blockWidth;
  const bh = info.blockHeight;
  const bpb = info.guestBytesPerBlock;
  const blocksX = Math.max(1, Math.ceil(width / bw));
  const blocksY = Math.max(1, Math.ceil(height / bh));
  const pitchBlocks = Math.max(blocksX, Math.ceil(Math.max(pitchTexels, width) / bw));
  const tilePitchBlocks = tiled ? ((pitchBlocks + 31) & ~31) : pitchBlocks;
  const tileHeightBlocks = tiled ? ((blocksY + 31) & ~31) : blocksY;
  const faceGuestBytes = tiled
    ? ((tilePitchBlocks * tileHeightBlocks * bpb + 4095) & ~4095)
    : ((((pitchBlocks * bpb + 255) & ~255) * blocksY + 4095) & ~4095);

  const first = decodeGuestTextureSlice2D(
    mem,
    guestPhysBase,
    width,
    height,
    pitchTexels,
    tiled,
    format,
    endian,
    info,
    memBaseOffset
  );
  const faceBytes = first.bytesPerRow * first.rowsPerImage;
  const out = new Uint8Array(faceBytes * 6);
  const firstSlice = first.data.subarray(0, faceBytes);
  out.set(firstSlice, 0);
  let lastSlice = firstSlice;
  for (let face = 1; face < 6; face++) {
    if (face < faces) {
      const s = decodeGuestTextureSlice2D(
        mem,
        (guestPhysBase + face * faceGuestBytes) >>> 0,
        width,
        height,
        pitchTexels,
        tiled,
        format,
        endian,
        info,
        memBaseOffset
      );
      lastSlice = s.data.subarray(0, faceBytes);
    }
    out.set(lastSlice, face * faceBytes);
  }
  return {
    data: out,
    bytesPerRow: first.bytesPerRow,
    rowsPerImage: first.rowsPerImage,
    uploadWidth: first.uploadWidth,
    uploadHeight: first.uploadHeight,
    depthOrLayers: 6,
  };
}
