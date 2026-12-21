import { describe, expect, it } from "vitest";
import { ExactMemComparer, ExactU32Hasher } from "../../src/web-runtime/exact-hash";
import { estimateTextureVramBytes, WebGpuExecutor } from "../../src/web-runtime/webgpu-executor";

describe("exact-hash & whole-block SIMD memcmp optimizations", () => {
  it("ExactMemComparer wholeBlockFastPath matches page-by-page diff on clean, prefix, mid, tail, and scattered single-bit flips", () => {
    const guestMem = new WebAssembly.Memory({ initial: 4, maximum: 4, shared: true });
    const shadowMem = new WebAssembly.Memory({ initial: 4, maximum: 4 });
    const cmp = new ExactMemComparer();
    expect(cmp.attach(guestMem, shadowMem)).toBe(true);
    expect(cmp.isWasmSimd).toBe(true);

    const guest = new Uint32Array(guestMem.buffer);
    const shadow = new Uint32Array(shadowMem.buffer);
    for (let i = 0; i < 12000; i++) {
      guest[i] = Math.imul(i + 7, 0x9e3779b1) ^ (i >>> 3);
    }

    const sizes = [1, 15, 16, 17, 63, 64, 65, 1024, 1025, 4096, 4111, 8197];
    const baseOff = 128;

    for (const dwords of sizes) {
      shadow.set(guest.subarray(baseOff, baseOff + dwords), baseOff);

      const runsFast: number[] = [];
      const runsSlow: number[] = [];
      expect(cmp.diffDirtyPages(guest, baseOff, dwords, shadow, baseOff, runsFast, 1024, true)).toBe(0);
      expect(cmp.diffDirtyPages(guest, baseOff, dwords, shadow, baseOff, runsSlow, 1024, false)).toBe(0);
      expect(runsFast).toEqual([]);

      const flipPositions = [...new Set([0, Math.floor(dwords / 2), dwords - 1])];
      for (const pos of flipPositions) {
        const saved = guest[baseOff + pos]!;
        guest[baseOff + pos] = (saved ^ (1 << (pos & 31))) >>> 0;

        shadow.set(guest.subarray(baseOff, baseOff + dwords), baseOff);
        shadow[baseOff + pos] = saved;
        const nSlow = cmp.diffDirtyPages(guest, baseOff, dwords, shadow, baseOff, runsSlow, 1024, false);

        shadow[baseOff + pos] = saved;
        const nFast = cmp.diffDirtyPages(guest, baseOff, dwords, shadow, baseOff, runsFast, 1024, true);

        expect(nFast).toBe(nSlow);
        expect(nFast).toBe(1);
        expect(runsFast).toEqual(runsSlow);
        expect(cmp.diffDirtyPages(guest, baseOff, dwords, shadow, baseOff, runsFast, 1024, true)).toBe(0);
        guest[baseOff + pos] = saved;
        shadow[baseOff + pos] = saved;
      }
    }

    const totalDw = 8192;
    shadow.set(guest.subarray(baseOff, baseOff + totalDw), baseOff);
    const shadowCopy = new Uint32Array(shadow);
    guest[baseOff + 2 * 1024 + 13] ^= 1;
    guest[baseOff + 3 * 1024 + 1023] ^= 0x80000000;
    guest[baseOff + 6 * 1024 + 0] ^= 0x40;

    const runsFast: number[] = [];
    const runsSlow: number[] = [];
    const nFast = cmp.diffDirtyPages(guest, baseOff, totalDw, shadow, baseOff, runsFast, 1024, true);
    const nSlow = cmp.diffDirtyPages(guest, baseOff, totalDw, shadowCopy, baseOff, runsSlow, 1024, false);
    expect(nFast).toBe(2);
    expect(nSlow).toBe(2);
    expect(runsFast).toEqual([2048, 2048, 6144, 1024]);
    expect(runsFast).toEqual(runsSlow);
  });

  it("ExactU32Hasher produces bit-identical 64-bit hashes for wasmMinDw=32 and wasmMinDw=128 across small & large slices", () => {
    const mem = new WebAssembly.Memory({ initial: 2, maximum: 2, shared: true });
    const u8 = new Uint8Array(mem.buffer);
    const u32 = new Uint32Array(mem.buffer);
    for (let i = 0; i < u32.length; i++) u32[i] = Math.imul(i + 11, 0x85ebca6b) ^ (i << 7);

    const hasher = new ExactU32Hasher(mem);
    expect(hasher.mode).toBe("wasm-simd-shared");

    for (const dw of [1, 3, 15, 31, 32, 33, 64, 95, 127, 128, 129, 256, 1024]) {
      const lo32 = hasher.hash(u32, 16, dw, 32);
      const hi32 = hasher.lastHi;
      const lo128 = hasher.hash(u32, 16, dw, 128);
      const hi128 = hasher.lastHi;
      expect(lo128).toBe(lo32);
      expect(hi128).toBe(hi32);

      const byteLen = dw * 4 + 3;
      const blo32 = hasher.hashBytes(u8, 64, byteLen, u32, 32);
      const bhi32 = hasher.lastHi;
      const blo128 = hasher.hashBytes(u8, 64, byteLen, u32, 128);
      const bhi128 = hasher.lastHi;
      expect(blo128).toBe(blo32);
      expect(bhi128).toBe(bhi32);
    }
  });
});

describe("WebGPU texture LRU .destroy() retirement & VRAM instrumentation", () => {
  function makeMockDevice() {
    let texId = 0;
    let bufId = 0;
    const destroyedTexIds = new Set<number>();
    const destroyedBufIds = new Set<number>();
    let doubleDestroyCount = 0;
    const pendingWorkCallbacks: Array<() => void> = [];

    const device = {
      createTexture: (desc: Record<string, unknown>) => {
        const id = ++texId;
        return {
          __id: id,
          desc,
          createView: () => ({ __texId: id }),
          destroy: () => {
            if (destroyedTexIds.has(id)) doubleDestroyCount++;
            destroyedTexIds.add(id);
          },
        };
      },
      createBuffer: (desc: GPUBufferDescriptor) => {
        const id = ++bufId;
        return {
          __id: id,
          size: desc.size,
          destroy: () => {
            if (destroyedBufIds.has(id)) doubleDestroyCount++;
            destroyedBufIds.add(id);
          },
        };
      },
      createCommandEncoder: () => ({
        beginRenderPass: () => ({
          setPipeline: () => {},
          setBindGroup: () => {},
          setViewport: () => {},
          setScissorRect: () => {},
          setBlendConstant: () => {},
          setStencilReference: () => {},
          setIndexBuffer: () => {},
          draw: () => {},
          drawIndexed: () => {},
          end: () => {},
        }),
        copyTextureToTexture: () => {},
        copyTextureToBuffer: () => {},
        finish: () => ({}),
      }),
      queue: {
        writeTexture: () => {},
        writeBuffer: () => {},
        submit: () => {},
        onSubmittedWorkDone: () =>
          new Promise<void>((resolve) => {
            pendingWorkCallbacks.push(resolve);
          }),
      },
    };

    const flushGpuWork = async () => {
      const cbs = pendingWorkCallbacks.splice(0, pendingWorkCallbacks.length);
      for (const cb of cbs) cb();
      await Promise.resolve();
      await Promise.resolve();
    };

    return {
      device,
      destroyedTexIds,
      destroyedBufIds,
      getDoubleDestroyCount: () => doubleDestroyCount,
      flushGpuWork,
      getPendingGpuCallbacks: () => pendingWorkCallbacks.length,
    };
  }

  it("evicts 2D, Cube, and 3D guest textures, resolved textures/cubes, and RT color/depth surfaces via onSubmittedWorkDone without premature destroy, and disposes cleanly", async () => {
    const prevTexUsage = (globalThis as unknown as { GPUTextureUsage?: unknown }).GPUTextureUsage;
    const prevBufUsage = (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage;
    (globalThis as unknown as { GPUTextureUsage: Record<string, number> }).GPUTextureUsage = {
      COPY_SRC: 1,
      COPY_DST: 2,
      TEXTURE_BINDING: 4,
      RENDER_ATTACHMENT: 16,
    };
    (globalThis as unknown as { GPUBufferUsage: Record<string, number> }).GPUBufferUsage = {
      MAP_READ: 1,
      COPY_SRC: 4,
      COPY_DST: 8,
      INDEX: 16,
      UNIFORM: 64,
      STORAGE: 128,
    };
    try {
      const mock = makeMockDevice();
      const exec = new WebGpuExecutor();
      const priv = exec as unknown as {
        device: unknown;
        memBaseOffset: number;
        curSwapIdx: number;
        regs: Uint32Array;
        getSampler: () => unknown;
        presentTex: unknown;
        presentView: unknown;
        dummyTex2D: unknown;
        dummyView2D: unknown;
        dummyTexCube: unknown;
        dummyViewCube: unknown;
        dummyTex3D: unknown;
        dummyView3D: unknown;
        dummySampler: unknown;
        getOrCreateColorSurface: (b: number, w: number, h: number, f: GPUTextureFormat, sc?: number) => unknown;
        getOrCreateDepthSurface: (b: number, w: number, h: number, sc?: number) => unknown;
        getOrCreateResolvedTexture: (p: number, w: number, h: number, f: GPUTextureFormat, rb: boolean, s: number) => unknown;
        resolveTextureBindingUncached: (u8: Uint8Array, u32: Uint32Array, slot: number, dim: number, swap: number) => unknown;
        encodeAndSubmitFrame: (s: number, t0: number, t1: number, sb: null, sc: unknown[]) => void;
      };
      priv.device = mock.device;
      priv.memBaseOffset = 0;
      priv.getSampler = () => ({});
      priv.dummySampler = {};

      exec.maxGuestTextures = 4;
      exec.maxResolvedTextures = 3;
      exec.maxResolvedCubes = 2;
      exec.maxColorSurfaces = 2;
      exec.maxDepthSurfaces = 2;

      const u8 = new Uint8Array(512 * 1024);
      const u32 = new Uint32Array(u8.buffer);
      for (let i = 0; i < u32.length; i++) u32[i] = (i * 2654435761) >>> 0;

      for (let i = 0; i < 4; i++) {
        const phys = (0x1000 * (i + 1)) >>> 0;
        priv.regs.set([2 | (1 << 22), phys | 6, 15 | (15 << 13), 0, 0, 0], 0x4800);
        priv.resolveTextureBindingUncached(u8, u32, 0, 1, i + 1);
      }
      for (let i = 0; i < 2; i++) {
        const phys = (0x10000 + 0x10000 * i) >>> 0;
        priv.regs.set([2 | (1 << 22), phys | 6, 15 | (15 << 13), 0, 0, 3 << 9], 0x4800);
        priv.resolveTextureBindingUncached(u8, u32, 0, 3, 5 + i);
      }
      for (let i = 0; i < 2; i++) {
        const phys = (0x40000 + 0x4000 * i) >>> 0;
        priv.regs.set([2 | (1 << 22), phys | 6, 7 | (7 << 11) | (3 << 22), 0, 0, 2 << 9], 0x4800);
        priv.resolveTextureBindingUncached(u8, u32, 0, 2, 7 + i);
      }

      for (let i = 0; i < 5; i++) {
        priv.getOrCreateResolvedTexture(0x80000 + i * 0x10000, 64, 64, "rgba8unorm", false, 10 + i);
      }

      for (let i = 0; i < 4; i++) {
        priv.curSwapIdx = 20 + i;
        priv.getOrCreateColorSurface(i, 128, 128, "rgba8unorm", 1);
        priv.getOrCreateDepthSurface(i, 128, 128, 1);
      }

      for (let i = 0; i < 3; i++) {
        const basePhys = 0x200000 + i * 0x40000;
        priv.getOrCreateResolvedTexture(basePhys, 32, 32, "rgba8unorm", false, 30 + i);
        priv.regs.set([2 | (1 << 22), basePhys | 6, 31 | (31 << 13), 0, 0, 3 << 9], 0x4800);
        priv.resolveTextureBindingUncached(u8, u32, 0, 3, 30 + i);
      }

      expect(mock.destroyedTexIds.size).toBe(0);
      expect(exec.stats.texturesDestroyed).toBe(0);

      priv.encodeAndSubmitFrame(35, 0, 0, null, []);
      expect(mock.getPendingGpuCallbacks()).toBe(1);
      expect(mock.destroyedTexIds.size).toBe(0);
      expect(exec.stats.texturesDestroyed).toBe(0);
      expect(exec.stats.guestTexturesLive).toBeLessThanOrEqual(4);
      expect(exec.stats.resolvedTexturesLive).toBeLessThanOrEqual(5);
      expect(exec.stats.rtTexturesLive).toBeLessThanOrEqual(4);

      const vramBeforeGpuDone = exec.stats.estimatedVramBytes;
      await mock.flushGpuWork();
      expect(exec.stats.texturesDestroyed).toBeGreaterThanOrEqual(11);
      expect(mock.destroyedTexIds.size).toBe(exec.stats.texturesDestroyed);
      expect(exec.stats.estimatedVramBytes).toBeLessThan(vramBeforeGpuDone);

      priv.curSwapIdx = 40;
      priv.getOrCreateColorSurface(99, 128, 128, "rgba8unorm", 1);
      priv.encodeAndSubmitFrame(40, 0, 0, null, []);
      exec.dispose();
      await mock.flushGpuWork();

      expect(exec.stats.buffersLive).toBe(0);
      expect(exec.stats.buffersDestroyed).toBe(exec.stats.buffersCreated);
      expect(exec.stats.texturesDestroyed).toBe(exec.stats.texturesCreated);
      expect(exec.stats.guestTexturesLive).toBe(0);
      expect(exec.stats.resolvedTexturesLive).toBe(0);
      expect(exec.stats.rtTexturesLive).toBe(0);
      expect(exec.stats.estimatedVramBytes).toBe(0);
      expect(mock.getDoubleDestroyCount()).toBe(0);
      expect(estimateTextureVramBytes(512, 512, 1, "bc1-rgba-unorm", 1, 1)).toBe(131072);
      expect(estimateTextureVramBytes(512, 512, 1, "bc3-rgba-unorm", 1, 1)).toBe(262144);
    } finally {
      if (prevTexUsage === undefined) delete (globalThis as unknown as { GPUTextureUsage?: unknown }).GPUTextureUsage;
      else (globalThis as unknown as { GPUTextureUsage?: unknown }).GPUTextureUsage = prevTexUsage;
      if (prevBufUsage === undefined) delete (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage;
      else (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage = prevBufUsage;
    }
  });

  it("preserves live dirty EDRAM color/depth surfaces across 65 disjoint surfaces, prunes peer bind-group keys with 0 leak, and tracks texture thrash", async () => {
    const prevTexUsage = (globalThis as unknown as { GPUTextureUsage?: unknown }).GPUTextureUsage;
    const prevBufUsage = (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage;
    (globalThis as unknown as { GPUTextureUsage: Record<string, number> }).GPUTextureUsage = {
      COPY_SRC: 1,
      COPY_DST: 2,
      TEXTURE_BINDING: 4,
      RENDER_ATTACHMENT: 16,
    };
    (globalThis as unknown as { GPUBufferUsage: Record<string, number> }).GPUBufferUsage = {
      MAP_READ: 1,
      COPY_SRC: 4,
      COPY_DST: 8,
      INDEX: 16,
      UNIFORM: 64,
      STORAGE: 128,
    };
    try {
      const mock = makeMockDevice();
      const exec = new WebGpuExecutor();
      const priv = exec as unknown as {
        device: unknown;
        memBaseOffset: number;
        curSwapIdx: number;
        regs: Uint32Array;
        getSampler: () => unknown;
        dummySampler: unknown;
        getOrCreateColorSurface: (b: number, w: number, h: number, f: GPUTextureFormat, sc?: number) => {
          tex: { __id: number };
          pendingClear: GPUColor | null;
        };
        getOrCreateDepthSurface: (b: number, w: number, h: number, sc?: number) => {
          tex: { __id: number };
          pendingClearDepth: number | null;
          pendingClearStencil: number | null;
        };
        resolveTextureBindingUncached: (u8: Uint8Array, u32: Uint32Array, slot: number, dim: number, swap: number) => unknown;
        registerTexBindGroupViews: (hk: number, tbs: Array<{ view: unknown; sampler: unknown }>) => void;
        evictTexBindGroupsForView: (view: unknown, checkBlits?: boolean) => void;
        texBindGroupCache: Map<number, Array<{ group: number; bglId: number; bindings: Array<{ view: unknown; sampler: unknown }>; bg: unknown }>>;
        texBindGroupsByView: WeakMap<object, Set<number>>;
        texBindGroupCount: number;
      };
      priv.device = mock.device;
      priv.memBaseOffset = 0;
      priv.getSampler = () => ({});
      priv.dummySampler = {};

      priv.curSwapIdx = 1;
      const surf0 = priv.getOrCreateColorSurface(0, 4, 4, "rgba8unorm", 1);
      surf0.pendingClear = null;
      const origSurf0Id = surf0.tex.__id;

      const depth0 = priv.getOrCreateDepthSurface(0, 4, 4, 1);
      depth0.pendingClearDepth = null;
      depth0.pendingClearStencil = null;
      const origDepth0Id = depth0.tex.__id;

      priv.curSwapIdx = 2;
      const surf1 = priv.getOrCreateColorSurface(1, 4, 4, "rgba8unorm", 1);
      surf1.pendingClear = { r: 0.25, g: 0.5, b: 0.75, a: 1.0 };
      const depth1 = priv.getOrCreateDepthSurface(1, 4, 4, 1);
      depth1.pendingClearDepth = 0.25;
      depth1.pendingClearStencil = 7;

      for (let i = 2; i < 602; i++) {
        priv.curSwapIdx = i + 1;
        const c = priv.getOrCreateColorSurface(i, 4, 4, "rgba8unorm", 1);
        c.pendingClear = { r: 0.1, g: 0.2, b: 0.3, a: 1.0 };
        const d = priv.getOrCreateDepthSurface(i, 4, 4, 1);
        d.pendingClearDepth = 0.5;
        d.pendingClearStencil = 3;
      }

      priv.curSwapIdx = 700;
      const surf0Again = priv.getOrCreateColorSurface(0, 4, 4, "rgba8unorm", 1);
      expect(surf0Again.tex.__id).toBe(origSurf0Id);
      expect(surf0Again.pendingClear).toBeNull();

      const depth0Again = priv.getOrCreateDepthSurface(0, 4, 4, 1);
      expect(depth0Again.tex.__id).toBe(origDepth0Id);
      expect(depth0Again.pendingClearDepth).toBeNull();
      expect(depth0Again.pendingClearStencil).toBeNull();

      const surf1Again = priv.getOrCreateColorSurface(1, 4, 4, "rgba8unorm", 1);
      expect(surf1Again.pendingClear).toEqual({ r: 0.25, g: 0.5, b: 0.75, a: 1.0 });
      const depth1Again = priv.getOrCreateDepthSurface(1, 4, 4, 1);
      expect(depth1Again.pendingClearDepth).toBe(0.25);
      expect(depth1Again.pendingClearStencil).toBe(7);

      const persistentView = { __tag: "persistent" };
      const sampler = {};
      for (let i = 0; i < 1000; i++) {
        const tempView = { __tag: `temp-${i}` };
        const hk = (i + 1) * 17;
        const bindings = [
          { view: persistentView, sampler },
          { view: tempView, sampler },
        ];
        priv.texBindGroupCache.set(hk, [{ group: 1, bglId: 1, bindings, bg: {} }]);
        priv.texBindGroupCount++;
        priv.registerTexBindGroupViews(hk, bindings);
        priv.evictTexBindGroupsForView(tempView, false);
      }
      expect(priv.texBindGroupCount).toBe(0);
      expect(priv.texBindGroupCache.size).toBe(0);
      expect(priv.texBindGroupsByView.get(persistentView)?.size ?? 0).toBe(0);

      exec.dispose();
      expect(exec.stats.buffersLive).toBe(0);
      expect(exec.stats.guestTexturesLive).toBe(0);
      expect(exec.stats.rtTexturesLive).toBe(0);
      expect(exec.stats.estimatedVramBytes).toBe(0);
    } finally {
      if (prevTexUsage === undefined) delete (globalThis as unknown as { GPUTextureUsage?: unknown }).GPUTextureUsage;
      else (globalThis as unknown as { GPUTextureUsage?: unknown }).GPUTextureUsage = prevTexUsage;
      if (prevBufUsage === undefined) delete (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage;
      else (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage = prevBufUsage;
    }
  });
});
