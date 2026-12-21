import { describe, expect, it } from "vitest";
import {
  computeXenosMipChain,
  maxWebGpuMipLevels,
  packedMipLevel,
  packedMipOffsetTexels,
} from "../../src/web-runtime/xenos-mips";

const DXT1 = { blockWidth: 4, blockHeight: 4, bytesPerBlock: 8 };
const RGBA8 = { blockWidth: 1, blockHeight: 1, bytesPerBlock: 4 };

describe("Xenos packed mip tail", () => {
  it("first packed level is where the shorter side reaches 16 texels", () => {
    expect(packedMipLevel(256, 256)).toBe(4);
    expect(packedMipLevel(1024, 64)).toBe(2);
    expect(packedMipLevel(16, 16)).toBe(0);
    expect(packedMipLevel(8, 512)).toBe(0);
  });

  it("square 256x256: 16/8/4 along X, 2x2 and 1x1 along Y", () => {
    expect(packedMipOffsetTexels(256, 256, 3)).toBeNull();
    expect(packedMipOffsetTexels(256, 256, 4)).toEqual({ x: 16, y: 0 });
    expect(packedMipOffsetTexels(256, 256, 5)).toEqual({ x: 8, y: 0 });
    expect(packedMipOffsetTexels(256, 256, 6)).toEqual({ x: 4, y: 0 });
    expect(packedMipOffsetTexels(256, 256, 7)).toEqual({ x: 0, y: 8 });
    expect(packedMipOffsetTexels(256, 256, 8)).toEqual({ x: 0, y: 4 });
  });

  it("wider-than-tall textures swap the axes", () => {
    expect(packedMipOffsetTexels(512, 64, 2)).toEqual({ x: 0, y: 16 });
    expect(packedMipOffsetTexels(512, 64, 3)).toEqual({ x: 0, y: 8 });
    expect(packedMipOffsetTexels(512, 64, 5)).toEqual({ x: (1 << (9 - 2)) >> 1, y: 0 });
  });
});

describe("Xenos 2D mip chain", () => {
  it("no mip address -> base level only", () => {
    const c = computeXenosMipChain({
      width: 256, height: 256, pitchTexels: 256, tiled: true, basePhys: 0x100000, mipPhys: 0,
      mipMinLevel: 0, mipMaxLevel: 8, packedMips: true, ...DXT1,
    });
    expect(c.levels.length).toBe(1);
    expect(c.levels[0]).toMatchObject({ level: 0, physAddr: 0x100000, xBlocks: 0, yBlocks: 0, packed: false });
    expect(c.mipsExtentBytes).toBe(0);
  });

  it("256x256 DXT1 tiled with packed mips: 3 stored slices then a shared tail", () => {
    const c = computeXenosMipChain({
      width: 256, height: 256, pitchTexels: 256, tiled: true, basePhys: 0x100000, mipPhys: 0x200000,
      mipMinLevel: 0, mipMaxLevel: 8, packedMips: true, ...DXT1,
    });
    expect(c.levels.map((l) => l.level)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    expect(c.levels[1]).toMatchObject({ physAddr: 0x200000, width: 128, height: 128, pitchTexels: 128, packed: false });
    expect(c.levels[2]).toMatchObject({ physAddr: 0x202000, width: 64, height: 64, pitchTexels: 128 });
    expect(c.levels[3]).toMatchObject({ physAddr: 0x204000, width: 32, height: 32 });
    expect(c.levels[4]).toMatchObject({ physAddr: 0x206000, width: 16, height: 16, xBlocks: 4, yBlocks: 0, packed: true });
    expect(c.levels[5]).toMatchObject({ physAddr: 0x206000, width: 8, xBlocks: 2, yBlocks: 0 });
    expect(c.levels[6]).toMatchObject({ physAddr: 0x206000, width: 4, xBlocks: 1, yBlocks: 0 });
    expect(c.levels[7]).toMatchObject({ physAddr: 0x206000, width: 2, xBlocks: 0, yBlocks: 2 });
    expect(c.levels[8]).toMatchObject({ physAddr: 0x206000, width: 1, xBlocks: 0, yBlocks: 1 });
    expect(c.mipsExtentBytes).toBe(4 * 0x2000);
  });

  it("linear RGBA8 rows are 256-byte aligned and slices 4 KiB aligned", () => {
    const c = computeXenosMipChain({
      width: 100, height: 60, pitchTexels: 128, tiled: false, basePhys: 0x1000, mipPhys: 0x8000,
      mipMinLevel: 0, mipMaxLevel: 2, packedMips: false, ...RGBA8,
    });
    expect(c.levels[1]).toMatchObject({ physAddr: 0x8000, width: 50, height: 30, pitchTexels: 64 });
    expect(c.levels[2]).toMatchObject({ physAddr: 0x8000 + 0x2000, width: 25, height: 15, pitchTexels: 64 });
    expect(c.mipsExtentBytes).toBe(0x4000);
  });

  it("clamps max level to the texture size", () => {
    const c = computeXenosMipChain({
      width: 64, height: 64, pitchTexels: 64, tiled: true, basePhys: 0x1000, mipPhys: 0x9000,
      mipMinLevel: 0, mipMaxLevel: 15, packedMips: false, ...RGBA8,
    });
    expect(c.levels.length).toBe(7);
  });

  it("WebGPU mip level limit", () => {
    expect(maxWebGpuMipLevels(256, 256)).toBe(9);
    expect(maxWebGpuMipLevels(1280, 720)).toBe(11);
    expect(maxWebGpuMipLevels(1, 1)).toBe(1);
  });
});
