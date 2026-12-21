import { readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { WebGpuExecutor } from "../../src/web-runtime/webgpu-executor";

const OP_SHADER = 1;
const OP_DRAW = 3;
const OP_OCC_BEGIN = 7;
const OP_OCC_END = 8;
const OP_SLICE_END = 9;

interface MockReadbackBuf {
  size: number;
  usage: number;
  destroyed: boolean;
  mapped: boolean;
  data: BigUint64Array;
  destroy: ReturnType<typeof vi.fn>;
  mapAsync: ReturnType<typeof vi.fn>;
  getMappedRange: (offset?: number, size?: number) => ArrayBuffer;
  unmap: ReturnType<typeof vi.fn>;
}

function makeOcclusionFixture(opts?: {
  shared?: boolean;
  queryResults?: bigint[];
  deferMapAsync?: boolean;
  failPipeline?: boolean;
}) {
  const byteLen = 8192;
  const backing = opts?.shared ? new SharedArrayBuffer(byteLen) : new ArrayBuffer(byteLen);
  const memU8 = new Uint8Array(backing);
  const memU32 = new Uint32Array(backing);

  const queryResults = opts?.queryResults ?? [];
  const passRecords: Array<{
    occlusionQuerySet: unknown;
    begins: number[];
    ends: number;
    draws: number;
  }> = [];
  const resolveCalls: Array<{ first: number; count: number }> = [];
  const pendingMaps: Array<{ resolve: () => void; reject: (err: Error) => void }> = [];
  const createdBuffers: MockReadbackBuf[] = [];
  const destroyedQuerySets: unknown[] = [];

  const occQuerySet = {
    type: "occlusion",
    count: 1024,
    destroy: vi.fn(() => destroyedQuerySets.push(occQuerySet)),
  };

  const makeBuf = (desc: { size: number; usage: number }): MockReadbackBuf => {
    const data = new BigUint64Array(Math.max(1, desc.size >>> 3));
    const buf: MockReadbackBuf = {
      size: desc.size,
      usage: desc.usage,
      destroyed: false,
      mapped: false,
      data,
      destroy: vi.fn(() => {
        buf.destroyed = true;
      }),
      mapAsync: vi.fn(() => {
        if (opts?.deferMapAsync) {
          return new Promise<void>((resolve, reject) => {
            pendingMaps.push({
              resolve: () => {
                buf.mapped = true;
                resolve();
              },
              reject,
            });
          });
        }
        buf.mapped = true;
        return Promise.resolve();
      }),
      getMappedRange: (offset = 0, size?: number) => {
        const end = size !== undefined ? offset + size : data.byteLength;
        return data.buffer.slice(offset, end);
      },
      unmap: vi.fn(() => {
        buf.mapped = false;
      }),
    };
    createdBuffers.push(buf);
    return buf;
  };

  const submit = vi.fn();
  const writeBuffer = vi.fn();
  const depth = {
    key: 1,
    width: 64,
    height: 64,
    view: {},
    pendingClearDepth: null,
    pendingClearStencil: null,
  };

  const exec = new WebGpuExecutor();
  exec.waitForColdPipelines = true;
  Object.assign(exec, {
    onLog() {},
    vtxCacheBuf: makeBuf({ size: 28 * 1024 * 1024 * 4, usage: 0 }),
    idxCacheBuf: makeBuf({ size: 8 * 1024 * 1024 * 4, usage: 0 }),
    drawG0Bgl: {},
    occQuerySet,
    uniformRing: Array.from({ length: 6 }, () => ({
      buf: makeBuf({ size: 2 ** 21, usage: 0 }),
      size: 2 ** 21,
    })),
    getOrCreateDepthSurface: () => depth,
    device: {
      createShaderModule: () => ({}),
      createPipelineLayout: () => ({}),
      createBindGroup: () => ({}),
      createBuffer: (desc: { size: number; usage: number }) => makeBuf(desc),
      createQuerySet: () => occQuerySet,
      createRenderPipelineAsync: () =>
        opts?.failPipeline ? Promise.reject(new Error("synthetic compile error")) : Promise.resolve({}),
      createCommandEncoder: () => ({
        beginRenderPass: (desc: { occlusionQuerySet?: unknown }) => {
          const rec = {
            occlusionQuerySet: desc.occlusionQuerySet ?? null,
            begins: [] as number[],
            ends: 0,
            draws: 0,
          };
          passRecords.push(rec);
          return {
            setPipeline() {},
            setViewport() {},
            setScissorRect() {},
            setBlendConstant() {},
            setStencilReference() {},
            setBindGroup() {},
            beginOcclusionQuery(idx: number) {
              rec.begins.push(idx);
            },
            endOcclusionQuery() {
              rec.ends++;
            },
            draw() {
              rec.draws++;
            },
            drawIndexed() {
              rec.draws++;
            },
            end() {},
          };
        },
        resolveQuerySet(_qs: unknown, first: number, count: number, dst: MockReadbackBuf) {
          resolveCalls.push({ first, count });
          for (let i = 0; i < count; i++) {
            dst.data[i] = queryResults[first + i] ?? 0n;
          }
        },
        copyBufferToBuffer(src: MockReadbackBuf, srcOff: number, dst: MockReadbackBuf, dstOff: number, bytes: number) {
          const n = bytes >>> 3;
          const s0 = srcOff >>> 3;
          const d0 = dstOff >>> 3;
          for (let i = 0; i < n; i++) {
            dst.data[d0 + i] = src.data[s0 + i]!;
          }
        },
        finish: () => ({}),
      }),
      queue: {
        writeBuffer,
        onSubmittedWorkDone: async () => {},
        submit,
      },
    },
  });

  const seedSentinel = (byteOff: number) => {
    const dw = byteOff >>> 2;
    memU32.fill(0, dw, dw + 8);
    memU32[dw + 4] = 0xedfeffff;
    memU32[dw + 5] = 0xedfeffff;
  };

  const makeDraw = (prim = 4): number[] => {
    const d = new Array<number>(56).fill(0);
    d[0] = OP_DRAW;
    d[1] = 56;
    d[2] = 1;
    d[6] = (3 << 16) | (2 << 6) | prim;
    return d;
  };

  const shaderCmd = [OP_SHADER, 9, 0, 1, 0, 3, 1, 2 << 12, 0];

  const runCmds = async (cmds: number[], swapIdx: number) => {
    const cmdStartDw = 512;
    memU32.set(cmds, cmdStartDw);
    await exec.executeFrame(memU8, memU32, cmdStartDw * 4, cmds.length, swapIdx);
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
  };

  return {
    exec,
    memU32,
    passRecords,
    resolveCalls,
    pendingMaps,
    createdBuffers,
    destroyedQuerySets,
    occQuerySet,
    submit,
    writeBuffer,
    seedSentinel,
    makeDraw,
    shaderCmd,
    runCmds,
  };
}

describe("hardware occlusion queries and mid-frame slices", () => {
  beforeEach(() => {
    vi.stubGlobal("GPUBufferUsage", {
      MAP_READ: 0x0001,
      COPY_SRC: 0x0004,
      COPY_DST: 0x0008,
      INDEX: 0x0010,
      UNIFORM: 0x0040,
      STORAGE: 0x0080,
      QUERY_RESOLVE: 0x0200,
    });
    vi.stubGlobal("GPUMapMode", { READ: 1, WRITE: 2 });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });
  it("keeps distinct StartSampleCount (BEGIN) zeroed while writing EndSampleCount (END) over SharedArrayBuffer", async () => {
    const f = makeOcclusionFixture({
      shared: true,
      queryResults: [0n, 1n, 0n, 1n],
    });
    const startA = 64, endA = 96;
    const startB = 128, endB = 160;
    const startC = 192, endC = 224;
    const startD = 256, endD = 288;
    f.seedSentinel(endA);
    f.seedSentinel(endB);
    f.seedSentinel(endC);
    f.seedSentinel(endD);

    const cmds = [
      ...f.shaderCmd,
      OP_OCC_BEGIN, 3, startA, ...f.makeDraw(), OP_OCC_END, 3, endA,
      OP_OCC_BEGIN, 3, startB, ...f.makeDraw(), OP_OCC_END, 3, endB,
      OP_OCC_BEGIN, 3, startC, ...f.makeDraw(), ...f.makeDraw(), OP_OCC_END, 3, endC,
      OP_OCC_BEGIN, 3, startD, OP_OCC_END, 3, endD,
      OP_SLICE_END, 2,
    ];
    await f.runCmds(cmds, 10);

    expect(f.passRecords).toHaveLength(1);
    expect(f.passRecords[0]!.occlusionQuerySet).toBe(f.occQuerySet);
    expect(f.passRecords[0]!.begins).toEqual([0, 1, 2, 3]);
    expect(f.passRecords[0]!.ends).toBe(4);
    expect(f.resolveCalls).toEqual([{ first: 0, count: 4 }]);

    for (const startOff of [startA, startB, startC, startD]) {
      expect(Array.from(f.memU32.subarray(startOff >>> 2, (startOff >>> 2) + 8))).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);
    }
    expect(Array.from(f.memU32.subarray(endA >>> 2, (endA >>> 2) + 8))).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);
    expect(Array.from(f.memU32.subarray(endB >>> 2, (endB >>> 2) + 8))).toEqual([1000, 0, 0, 0, 1000, 0, 0, 0]);
    expect(Array.from(f.memU32.subarray(endC >>> 2, (endC >>> 2) + 8))).toEqual([1000, 0, 0, 0, 1000, 0, 0, 0]);
    expect(Array.from(f.memU32.subarray(endD >>> 2, (endD >>> 2) + 8))).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);

    expect(f.exec.stats.occQueriesResolved).toBe(4);
    expect(f.exec.stats.occQueriesOccluded).toBe(2);
    expect(f.exec.stats.occMidFrameSlices).toBe(1);
    expect(f.exec.stats.framesPresented).toBe(0);
    expect(f.exec.stats.framesCompleted).toBe(0);
  });

  it("reports conservative pass (1000) when a query draw pipeline fails instead of hiding geometry", async () => {
    const f = makeOcclusionFixture({ shared: false, failPipeline: true });
    const addr = 64;
    f.seedSentinel(addr);

    const cmds = [...f.shaderCmd, OP_OCC_BEGIN, 3, addr, ...f.makeDraw(), OP_OCC_END, 3, addr, OP_SLICE_END, 2];
    await f.runCmds(cmds, 1);

    expect(f.resolveCalls).toHaveLength(0);
    expect(f.memU32[addr >>> 2]).toBe(1000);
    expect(f.memU32[(addr >>> 2) + 4]).toBe(1000);
    expect(f.exec.stats.occQueriesResolved).toBe(1);
    expect(f.exec.stats.occQueriesOccluded).toBe(0);
  });

  it("preserves snap ring cursors and avoids double-counting frames across Slice 1 and Slice 2", async () => {
    const f = makeOcclusionFixture({ shared: true, queryResults: [1n] });
    const addr = 64;
    f.seedSentinel(addr);

    const slice1 = [...f.shaderCmd, OP_OCC_BEGIN, 3, addr, ...f.makeDraw(), OP_OCC_END, 3, addr, OP_SLICE_END, 2];
    await f.runCmds(slice1, 42);

    const internal = f.exec as unknown as {
      vtxSnapRingCursor: number;
      vtxSnapRingStart: number;
      lastSnapRingSwapIdx: number;
      submitRingSeq: number;
    };
    internal.vtxSnapRingCursor = internal.vtxSnapRingStart + 128;
    const cursorAfterSlice1 = internal.vtxSnapRingCursor;
    expect(internal.lastSnapRingSwapIdx).toBe(42);
    expect(internal.submitRingSeq).toBe(1);
    expect(f.exec.stats.framesPresented).toBe(0);
    expect(f.exec.stats.occMidFrameSlices).toBe(1);

    const slice2 = [...f.makeDraw()];
    await f.runCmds(slice2, 42);

    expect(internal.vtxSnapRingCursor).toBe(cursorAfterSlice1);
    expect(internal.submitRingSeq).toBe(2);
    expect(f.exec.stats.framesPresented).toBe(1);
    expect(f.exec.stats.framesCompleted).toBe(1);
    expect(f.exec.stats.occMidFrameSlices).toBe(1);

    await f.runCmds([...f.makeDraw()], 43);
    expect(internal.lastSnapRingSwapIdx).toBe(43);
    expect(internal.vtxSnapRingCursor).toBe(internal.vtxSnapRingStart);
    expect(f.exec.stats.framesPresented).toBe(2);
  });

  it("unblocks pending mapAsync occlusion queries and destroys GPU query resources on dispose()", async () => {
    const f = makeOcclusionFixture({ shared: true, deferMapAsync: true, queryResults: [0n] });
    const addr = 64;
    f.seedSentinel(addr);

    await f.runCmds([...f.shaderCmd, OP_OCC_BEGIN, 3, addr, ...f.makeDraw(), OP_OCC_END, 3, addr, OP_SLICE_END, 2], 7);
    expect(f.pendingMaps).toHaveLength(1);
    expect(f.memU32[(addr >>> 2) + 4]).toBe(0xedfeffff);

    f.exec.dispose();
    expect(f.memU32[(addr >>> 2) + 0]).toBe(1000);
    expect(f.memU32[(addr >>> 2) + 4]).toBe(1000);
    expect(f.memU32[(addr >>> 2) + 5]).toBe(0);
    expect(f.destroyedQuerySets).toContain(f.occQuerySet);
    expect(f.exec.stats.buffersLive).toBe(0);

    f.pendingMaps[0]!.reject(new Error("AbortError"));
    await Promise.resolve();
    expect(f.memU32[(addr >>> 2) + 4]).toBe(1000);
  });

  it("ignores a late readback after the guest reuses its result address", async () => {
    const f = makeOcclusionFixture({ shared: true, deferMapAsync: true, queryResults: [1n] });
    const addr = 64;
    const dw = addr >>> 2;
    const query = [OP_OCC_BEGIN, 3, addr + 32, ...f.makeDraw(), OP_OCC_END, 3, addr, OP_SLICE_END, 2];
    f.seedSentinel(addr);
    await f.runCmds([...f.shaderCmd, ...query], 7);
    await f.runCmds(query, 7);
    expect(f.pendingMaps).toHaveLength(2);

    f.pendingMaps[0]!.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(f.memU32[dw + 4]).toBe(0xedfeffff);

    f.memU32.fill(0x12345678, dw, dw + 8);
    f.pendingMaps[1]!.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(Array.from(f.memU32.subarray(dw, dw + 8))).toEqual(new Array(8).fill(0x12345678));
  });

  it("reports pass when a query draw has no vertex shader", async () => {
    const f = makeOcclusionFixture({ shared: true });
    const addr = 64;
    f.seedSentinel(addr);
    await f.runCmds([OP_OCC_BEGIN, 3, addr + 32, ...f.makeDraw(), OP_OCC_END, 3, addr, OP_SLICE_END, 2], 1);
    expect(f.memU32[(addr >>> 2) + 4]).toBe(1000);
  });

  it("answers every query when submission throws", async () => {
    const f = makeOcclusionFixture({ shared: true, queryResults: [0n] });
    const addr = 64;
    f.seedSentinel(addr);
    f.submit.mockImplementationOnce(() => {
      throw new Error("synthetic submit failure");
    });
    const cmds = [...f.shaderCmd, OP_OCC_BEGIN, 3, addr + 32, ...f.makeDraw(), OP_OCC_END, 3, addr, OP_SLICE_END, 2];
    await expect(f.runCmds(cmds, 1)).rejects.toThrow("synthetic submit failure");
    expect(f.memU32[(addr >>> 2) + 4]).toBe(0xedfeffff);
    f.exec.abandonOcclusionQueries(f.memU32, 0, 0);
    expect(f.memU32[(addr >>> 2) + 4]).toBe(1000);

    f.seedSentinel(addr);
    f.memU32.set([OP_OCC_END, 3, addr], 512);
    f.exec.abandonOcclusionQueries(f.memU32, 2048, 3);
    expect(f.memU32[(addr >>> 2) + 4]).toBe(1000);
  });

  it("presents a swap whose register payload looks like a slice marker", async () => {
    const f = makeOcclusionFixture({ shared: true });
    await f.runCmds([...f.shaderCmd, ...f.makeDraw(), 5, 13, 0, 1280, 720, 1, 0, 0, 0, 0, 0, OP_SLICE_END, 2], 1);
    expect(f.exec.stats.occMidFrameSlices).toBe(0);
    expect(f.exec.stats.framesPresented).toBe(1);
  });

  it("publishes pending queries before the command processor waits on memory", () => {
    const src = readFileSync("tools/host/src/eh_kernel_io_video_audio.cpp", "utf8");
    const wait = src.slice(src.indexOf("case 0x3Cu:"), src.indexOf("case 0x45u:"));
    const flush = wait.indexOf("eh_gpu_flush_midframe_if_pending(");
    expect(flush).toBeGreaterThan(-1);
    expect(flush).toBeLessThan(wait.indexOf("sleep_for"));
  });
});
