export interface XenosMipLevel {
  level: number;
  physAddr: number;
  pitchTexels: number;
  width: number;
  height: number;
  xBlocks: number;
  yBlocks: number;
  packed: boolean;
}

export interface XenosMipChainInput {
  width: number;
  height: number;
  pitchTexels: number;
  tiled: boolean;
  basePhys: number;
  mipPhys: number;
  mipMinLevel: number;
  mipMaxLevel: number;
  packedMips: boolean;
  blockWidth: number;
  blockHeight: number;
  bytesPerBlock: number;
}

export interface XenosMipChain {
  levels: XenosMipLevel[];
  mipsExtentBytes: number;
}

const TILE = 32;
const SUBRESOURCE_ALIGN = 4096;
const LINEAR_ROW_ALIGN = 256;

function log2Ceil(v: number): number {
  let r = 0;
  while ((1 << r) < v) r++;
  return r;
}
function log2Floor(v: number): number {
  let r = 0;
  while ((2 << r) <= v) r++;
  return r;
}
function nextPow2(v: number): number {
  return 1 << log2Ceil(Math.max(1, v));
}
function alignUp(v: number, a: number): number {
  return Math.ceil(v / a) * a;
}

export function packedMipLevel(width: number, height: number): number {
  const l = log2Ceil(Math.min(width, height));
  return l > 4 ? l - 4 : 0;
}

export function packedMipOffsetTexels(width: number, height: number, level: number): { x: number; y: number } | null {
  const lw = log2Ceil(width);
  const lh = log2Ceil(height);
  const lmin = Math.min(lw, lh);
  if (lmin > 4 + level) return null;
  const firstPacked = lmin > 4 ? lmin - 4 : 0;
  const p = level - firstPacked;
  const wider = lw > lh;
  if (p < 3) {
    return wider ? { x: 0, y: 16 >> p } : { x: 16 >> p, y: 0 };
  }
  const off = (1 << ((wider ? lw : lh) - firstPacked)) >> (p - 2);
  return wider ? { x: off, y: 0 } : { x: 0, y: off };
}

function mipSliceStrideBytes(inp: XenosMipChainInput, level: number): { stride: number; pitchTexels: number } {
  const rowTexels = Math.max(nextPow2(inp.width) >> level, 1);
  const rows = Math.max(nextPow2(inp.height) >> level, 1);
  const pitchBlocks = alignUp(Math.ceil(rowTexels / inp.blockWidth), TILE);
  let rowBytes = pitchBlocks * inp.bytesPerBlock;
  if (!inp.tiled) rowBytes = alignUp(rowBytes, LINEAR_ROW_ALIGN);
  const rowBlocks = alignUp(Math.ceil(rows / inp.blockHeight), TILE);
  const stride = alignUp(rowBytes * rowBlocks, SUBRESOURCE_ALIGN);
  return { stride, pitchTexels: (rowBytes / inp.bytesPerBlock) * inp.blockWidth };
}

export function computeXenosMipChain(inp: XenosMipChainInput): XenosMipChain {
  const maxForSize = log2Floor(Math.max(inp.width, inp.height));
  const hasMips = inp.mipPhys !== 0;
  const maxLevel = hasMips ? Math.max(0, Math.min(inp.mipMaxLevel, maxForSize)) : 0;
  const packedAt = inp.packedMips ? packedMipLevel(inp.width, inp.height) : Infinity;

  const levels: XenosMipLevel[] = [];
  {
    const off = packedAt === 0 ? packedMipOffsetTexels(inp.width, inp.height, 0) : null;
    levels.push({
      level: 0,
      physAddr: inp.basePhys >>> 0,
      pitchTexels: inp.pitchTexels,
      width: inp.width,
      height: inp.height,
      xBlocks: off ? Math.floor(off.x / inp.blockWidth) : 0,
      yBlocks: off ? Math.floor(off.y / inp.blockHeight) : 0,
      packed: off !== null,
    });
  }
  if (maxLevel === 0) return { levels, mipsExtentBytes: 0 };

  let offset = 0;
  let extent = 0;
  let tailAddr = -1;
  let tailPitch = 0;
  const lastStored = Math.min(maxLevel, packedAt === 0 ? 0 : packedAt);
  if (packedAt === 0) {
    const { stride, pitchTexels } = mipSliceStrideBytes(inp, 0);
    tailAddr = inp.mipPhys >>> 0;
    tailPitch = pitchTexels;
    extent = stride;
  } else {
    for (let l = 1; l <= lastStored; l++) {
      const { stride, pitchTexels } = mipSliceStrideBytes(inp, l);
      const addr = (inp.mipPhys + offset) >>> 0;
      if (l === packedAt) {
        tailAddr = addr;
        tailPitch = pitchTexels;
      } else {
        levels.push({
          level: l,
          physAddr: addr,
          pitchTexels,
          width: Math.max(inp.width >> l, 1),
          height: Math.max(inp.height >> l, 1),
          xBlocks: 0,
          yBlocks: 0,
          packed: false,
        });
      }
      offset += stride;
      extent = offset;
    }
  }
  if (tailAddr >= 0) {
    for (let l = Math.max(1, packedAt === Infinity ? maxLevel + 1 : packedAt); l <= maxLevel; l++) {
      const off = packedMipOffsetTexels(inp.width, inp.height, l)!;
      levels.push({
        level: l,
        physAddr: tailAddr,
        pitchTexels: tailPitch,
        width: Math.max(inp.width >> l, 1),
        height: Math.max(inp.height >> l, 1),
        xBlocks: Math.floor(off.x / inp.blockWidth),
        yBlocks: Math.floor(off.y / inp.blockHeight),
        packed: true,
      });
    }
  }
  return { levels, mipsExtentBytes: extent };
}

export function maxWebGpuMipLevels(width: number, height: number): number {
  return log2Floor(Math.max(width, height)) + 1;
}
