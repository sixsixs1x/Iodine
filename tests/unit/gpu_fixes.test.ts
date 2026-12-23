import { describe, expect, it, vi } from "vitest";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { Worker as NodeWorker } from "node:worker_threads";
import { translateXenosShaderToWgsl } from "../../src/web-runtime/xenos-wgsl";
import {
  computeGuestTexture2DFootprintBytes,
  computeGuestTextureCubeFootprintBytes,
  decodeGuestTextureCube,
  decodeGuestTextureSlice2D,
  getXenosTextureFormatInfo,
  hashGuestRangeExact,
  hashGuestRangeSampled,
  isGuestIeeeFloatFormat,
  untileBlocks2DFast,
  getTiledOffset2D,
} from "../../src/web-runtime/xenos-texture";
import {
  colorExpBiasAppliesToAlpha,
  colorRtFormatToWebGpu,
  computeXenosDepthBias,
  copyDestFormatToWebGpu,
  WebGpuExecutor,
  isDepthAliasedColorClearDraw,
  packTextureMeta0,
  pickNextPipelineCompile,
  shouldCarryPartialResolve,
  shouldEvictResolvedTexture,
  shouldUseColorAttachments,
  type PipeRecipe,
  type PipelineCompileCandidate,
} from "../../src/web-runtime/webgpu-executor";
import {
  ExactMemComparer,
  ExactU32Hasher,
  PREHASH_CTRL_DONE_WORKERS,
  PREHASH_CTRL_EPOCH,
  PREHASH_CTRL_FAILED,
  PREHASH_CTRL_JOB_COUNT,
  PREHASH_CTRL_NEXT_JOB,
  PREHASH_HEADER_I32,
  PREHASH_SLOT_I32,
  ParallelTexPrehasher,
  VTX_DIRTY_PAGE_DWORDS,
  buildSimdHashWasm,
  buildTexPrehashWorkerSource,
  diffExactDirtyPages,
  hashBytesExactJs,
  hashU32ExactJs,
  initExactPageHashes,
} from "../../src/web-runtime/exact-hash";
import { assertInsideBuild } from "../../tools/toolchain.js";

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

function encodeTfetch2D(tfSlot: number, srcReg: number, dstReg: number): [number, number, number] {
  const w0 = (1 | ((srcReg & 0x3f) << 5) | ((dstReg & 0x3f) << 12) | ((tfSlot & 0x1f) << 20)) >>> 0;
  const dstSwiz = 0 | (1 << 3) | (2 << 6) | (3 << 9);
  const w1 = dstSwiz >>> 0;
  const w2 = (1 << 14) >>> 0;
  return [w0, w1, w2];
}

function encodeAluMaxConst(
  dstReg: number,
  isExport: boolean,
  constReg: number,
  relAddr = false
): [number, number, number] {
  const w0 = ((dstReg & 0x3f) | (isExport ? 1 << 15 : 0) | (0xf << 16) | (50 << 26)) >>> 0;
  const w1 = (0xe4 | (0xe4 << 8) | (relAddr ? (1 << 31) | (1 << 29) : 0)) >>> 0;
  const w2 = ((7 << 24) | ((constReg & 0xff) << 16) | ((constReg & 0xff) << 8)) >>> 0;
  return [w0, w1, w2];
}

function pipelineOrderFrame(): Uint32Array {
  const shader = packCfPair(...cfExec(2, 1, 0, 0), 0, 0);
  const commands = [1, 6 + shader.length, 0, 1, 0, shader.length, ...shader];
  for (const primitive of [4, 2, 4]) {
    const draw = new Uint32Array(56);
    draw.set([3, draw.length, 1, 0, 0, 0, (3 << 16) | (2 << 6) | primitive]);
    commands.push(...draw);
  }
  return Uint32Array.from(commands);
}

function warmRecipe(key: string): PipeRecipe {
  return { key, vs: "v", ps: null, primitive: { topology: "point-list" },
    targets: null, depthStencil: null, multisample: null, g1: null, g2: null };
}

describe("GPU & shader fixes", () => {
  it("releases guest memory but submits all live draws in order only after their own pipelines are ready", async () => {
    const exec = new WebGpuExecutor();
    const compiles: Array<(pipeline: object) => void> = [];
    const submissions: object[][] = [];
    const ops = exec as unknown as { curOps: Array<{ d: { pipeRec: { pipeline: object } } }> };
    Object.assign(exec, {
      vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
      getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
      device: {
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createPipelineLayout: () => ({}),
        createRenderPipelineAsync: () => new Promise<object>((resolve) => compiles.push(resolve)),
      },
      encodeAndSubmitFrame: () => submissions.push(ops.curOps.map(({ d }) => d.pipeRec.pipeline)),
    });
    const words = pipelineOrderFrame();
    const bytes = new Uint8Array(words.buffer);
    let released = false;
    const frame = exec.executeFrame(bytes, words, 0, words.length, 1, () => { released = true; });
    expect(released).toBe(true);
    expect(compiles).toHaveLength(2);
    expect(submissions).toEqual([]);
    const line = {}, triangle = {};
    compiles[1](line);
    await Promise.resolve();
    expect(submissions).toEqual([]);
    compiles[0](triangle);
    await frame;
    expect(submissions).toHaveLength(1);
    expect(submissions[0][0]).toBe(triangle);
    expect(submissions[0][1]).toBe(line);
    expect(submissions[0][2]).toBe(triangle);
    expect(exec.executeFrame(bytes, words, 0, words.length, 2)).toBeUndefined();
    expect(submissions).toHaveLength(2);
    expect(exec.stats.framesWaitingForPipelines).toBe(1);
    expect(exec.stats.pipeCompiled).toBe(2);
  });

  it("never freezes on a slow compiler: bounded wait submits with deferred draws, then stops waiting on expired pipelines", async () => {
    const exec = new WebGpuExecutor();
    exec.pipeWaitBudgetMs = 30;
    const compiles: Array<(pipeline: object) => void> = [];
    const submissions: Array<Array<object | null>> = [];
    const ops = exec as unknown as { curOps: Array<{ d: { pipeRec: { pipeline: object | null } } }> };
    Object.assign(exec, {
      vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
      getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
      device: {
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createPipelineLayout: () => ({}),
        createRenderPipelineAsync: () => new Promise<object>((resolve) => compiles.push(resolve)),
      },
      encodeAndSubmitFrame: () => submissions.push(ops.curOps.map(({ d }) => d.pipeRec.pipeline)),
    });
    const words = pipelineOrderFrame();
    const bytes = new Uint8Array(words.buffer);
    const t0 = performance.now();
    const frame1 = exec.executeFrame(bytes, words, 0, words.length, 1);
    expect(frame1).toBeInstanceOf(Promise);
    await frame1;
    const waited = performance.now() - t0;
    expect(waited).toBeGreaterThanOrEqual(25);
    expect(waited).toBeLessThan(1000);
    expect(submissions).toEqual([[null, null, null]]);
    expect(exec.stats.framesPipelineWaitTimedOut).toBe(1);
    expect(exec.executeFrame(bytes, words, 0, words.length, 2)).toBeUndefined();
    expect(submissions).toHaveLength(2);
    expect(submissions[1]).toEqual([null, null, null]);
    const tri = {}, line = {};
    compiles[0](tri);
    compiles[1](line);
    await new Promise((r) => setTimeout(r, 0));
    expect(exec.executeFrame(bytes, words, 0, words.length, 3)).toBeUndefined();
    expect(submissions[2]).toEqual([tri, line, tri]);
    expect(exec.stats.framesWaitingForPipelines).toBe(1);
  });

  function fallbackFixture(settle: string, done: () => Promise<void> = async () => {}) {
    const exec = new WebGpuExecutor();
    exec.pipeExactFallback = true;
    exec.pipeWaitBudgetMs = 20;
    const words = pipelineOrderFrame();
    const bytes = new Uint8Array(words.buffer);
    const depth = { key: 1, width: 64, height: 64, view: {}, pendingClearDepth: null, pendingClearStencil: null };
    const started: GPURenderPipelineDescriptor[] = [];
    const created: GPURenderPipelineDescriptor[] = [];
    let finishCompile!: () => void;
    const onEncode = vi.fn();
    const submissions: string[][] = [];
    const logs: string[] = [];
    Object.assign(exec, {
      onLog: (message: string) => logs.push(message),
      vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
      uniformRing: Array.from({ length: 3 }, () => ({ buf: {}, size: 2 ** 21 })),
      getOrCreateDepthSurface: () => depth,
      compileCaps: () => ({ baseCap: 1, liveCap: 1 }),
      device: {
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createPipelineLayout: () => ({}),
        createBindGroup: () => ({}),
        createRenderPipelineAsync: (desc: GPURenderPipelineDescriptor) => {
          started.push(desc);
          return new Promise((resolve, reject) => {
            finishCompile = () => settle === "resolve"
              ? resolve({ id: `async-${desc.primitive!.topology}` }) : reject(Error("late failure"));
          });
        },
        createRenderPipeline: (desc: GPURenderPipelineDescriptor) => {
          created.push(desc);
          vi.advanceTimersByTime(2);
          return { id: desc.primitive!.topology };
        },
        createCommandEncoder: () => {
          onEncode();
          const draws: string[] = [];
          return {
            beginRenderPass: () => {
              let bound = "";
              return {
                setPipeline(p: { id: string }) { bound = p.id; },
                setViewport() {}, setScissorRect() {}, setBlendConstant() {}, setStencilReference() {},
                setBindGroup() {}, end() {},
                draw(count: number, instances: number) { draws.push(`${bound}:${count}x${instances}`); },
              };
            },
            finish: () => draws,
          };
        },
        queue: {
          writeBuffer() {}, onSubmittedWorkDone: done,
          submit(buffers: string[][]) { submissions.push(...buffers); },
        },
      },
    });

    return { exec, bytes, words, started, created, onEncode, submissions, logs, finishCompile: () => finishCompile() };
  }

  it("keeps newly discovered shaders on the parallel compiler in automatic mode", async () => {
    const { exec, bytes, words, created, started, finishCompile } = fallbackFixture("resolve");
    exec.pipeExactFallback = "auto";
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    try {
      const first = exec.executeFrame(bytes, words, 0, words.length, 1);
      await vi.advanceTimersByTimeAsync(20);
      await first;
      expect(created).toHaveLength(0);
      expect(exec.stats.drawsDeferredCompile).toBe(3);
      finishCompile();
      await vi.advanceTimersByTimeAsync(0);
      expect(started.map(d => d.primitive?.topology)).toEqual(["triangle-list", "line-list"]);
      finishCompile();
      await vi.advanceTimersByTimeAsync(0);
      await exec.executeFrame(bytes, words, 0, words.length, 2);
      expect(exec.stats).toMatchObject({ pipeCompiled: 2, drawsExecuted: 3, drawsSkipped: 0 });
    } finally {
      vi.useRealTimers();
    }
  });

  it("waits past the budget for every cold pipeline before encoding but bounds warm-only waits", async () => {
    const { exec, bytes, words, started, created, onEncode, submissions, finishCompile } = fallbackFixture("resolve");
    exec.pipeExactFallback = "auto";
    exec.waitForColdPipelines = true;
    const recipes: PipeRecipe[] = [];
    const shaders: Record<string, string> = {};
    exec.pipeRecipeSink = (recipe, sources) => {
      recipes.push(recipe);
      Object.assign(shaders, sources);
    };
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    try {
      const released = vi.fn();
      const frame = exec.executeFrame(bytes, words, 0, words.length, 1, released);
      expect(frame).toBeInstanceOf(Promise);
      expect(released).toHaveBeenCalledOnce();
      expect(started.map(d => d.primitive?.topology)).toEqual(["triangle-list"]);
      await vi.advanceTimersByTimeAsync(exec.pipeWaitBudgetMs + 1);
      expect(onEncode).not.toHaveBeenCalled();
      expect(created).toHaveLength(0);

      finishCompile();
      await vi.advanceTimersByTimeAsync(exec.pipeWaitBudgetMs + 1);
      expect(started.map(d => d.primitive?.topology)).toEqual(["triangle-list", "line-list"]);
      expect(onEncode).not.toHaveBeenCalled();
      expect(submissions).toHaveLength(0);
      finishCompile();
      await frame;
      expect(onEncode).toHaveBeenCalledOnce();
      expect(created).toHaveLength(0);
      expect(submissions).toEqual([["async-triangle-list:3x1", "async-line-list:3x1", "async-triangle-list:3x1"]]);
      expect(exec.stats).toMatchObject({
        framesWaitingForPipelines: 1, framesPipelineWaitTimedOut: 0, pipeCompiled: 2,
        pipeFallbackCreated: 0, pipeFallbackDraws: 0, pipelineErrors: 0,
        drawsExecuted: 3, drawsSkipped: 0, drawsDeferredCompile: 0,
      });

      const mixed = fallbackFixture("resolve");
      mixed.exec.pipeExactFallback = "auto";
      mixed.exec.waitForColdPipelines = true;
      expect(mixed.exec.warmPipelines(recipes.slice(0, 1), shaders)).toBe(1);
      const mixedFrame = mixed.exec.executeFrame(bytes, words, 0, words.length, 1);
      await vi.advanceTimersByTimeAsync(5);
      mixed.finishCompile();
      await vi.advanceTimersByTimeAsync(100);
      expect(mixed.onEncode).not.toHaveBeenCalled();
      mixed.finishCompile();
      await mixedFrame;
      expect(mixed.exec.stats).toMatchObject({
        pipeWarmPendingAtFirstUse: 1, framesPipelineWaitTimedOut: 0,
        drawsExecuted: 3, drawsDeferredCompile: 0, pipeFallbackCreated: 0,
      });
      expect(mixed.exec).toMatchObject({ pipeWaitBankMs: mixed.exec.pipeWaitBudgetMs - 5 });

      const warm = fallbackFixture("resolve");
      warm.exec.pipeExactFallback = "auto";
      warm.exec.waitForColdPipelines = true;
      expect(warm.exec.warmPipelines(recipes, shaders)).toBe(2);
      const replay = warm.exec.executeFrame(bytes, words, 0, words.length, 1);
      await vi.advanceTimersByTimeAsync(warm.exec.pipeWaitBudgetMs - 1);
      expect(warm.onEncode).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(1);
      expect(warm.submissions).toEqual([["triangle-list:3x1", "triangle-list:3x1"]]);
      await replay;
      expect(warm.exec.stats).toMatchObject({
        pipeWarmPendingAtFirstUse: 2, framesPipelineWaitTimedOut: 1, pipeFallbackCreated: 1, drawsDeferredCompile: 1,
      });
      warm.finishCompile();
      await vi.advanceTimersByTimeAsync(0);
      warm.finishCompile();
      await vi.advanceTimersByTimeAsync(0);
      expect(warm.exec.stats.pipeCompiled).toBe(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it("limits automatic fallback to the busiest cached pipeline until GPU completion", async () => {
    let complete!: () => void;
    const gpu = new Promise<void>(resolve => { complete = resolve; });
    const { exec, words, bytes, created, submissions, finishCompile } = fallbackFixture("resolve", () => gpu);
    exec.pipeExactFallback = "auto";
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    try {
      const seed = fallbackFixture("resolve");
      const recipes: PipeRecipe[] = [];
      const shaders: Record<string, string> = {};
      seed.exec.pipeRecipeSink = (recipe, sources) => {
        recipes.push(recipe);
        Object.assign(shaders, sources);
      };
      const first = seed.exec.executeFrame(bytes, words, 0, words.length, 1);
      await vi.advanceTimersByTimeAsync(20);
      await first;
      seed.finishCompile();
      await vi.advanceTimersByTimeAsync(0);
      expect(exec.warmPipelines(recipes, shaders)).toBe(2);
      const frame = exec.executeFrame(bytes, words, 0, words.length, 1);
      await vi.advanceTimersByTimeAsync(20);
      await frame;
      expect(created.map(d => d.primitive?.topology)).toEqual(["triangle-list"]);
      expect(exec.stats.pipeWarmPendingAtFirstUse).toBe(2);
      await exec.executeFrame(bytes, words, 0, words.length, 2);
      expect(created).toHaveLength(1);
      expect(exec.stats.drawsDeferredCompile).toBe(2);
      complete();
      await vi.advanceTimersByTimeAsync(0);
      await exec.executeFrame(bytes, words, 0, words.length, 3);
      expect(created.map(d => d.primitive?.topology)).toEqual(["triangle-list", "line-list"]);
      expect(submissions[2]).toEqual(["triangle-list:3x1", "line-list:3x1", "triangle-list:3x1"]);
      finishCompile();
      await vi.advanceTimersByTimeAsync(0);
      exec.refreshQueueGauges();
      expect(exec.stats).toMatchObject({ pipeInFlight: 0, pipeQueueLen: 0, drawsExecuted: 7 });
    } finally {
      vi.useRealTimers();
    }
  });

  it.each(["resolve", "reject"])("encodes exact fallback draws for in-flight and queued pipelines before a late %s", async (settle) => {
    const { exec, bytes, words, started, created, submissions, logs, finishCompile } = fallbackFixture(settle);
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    try {
      const frame = exec.executeFrame(bytes, words, 0, words.length, 1);
      const { pipeCompileQueue } = exec as unknown as { pipeCompileQueue: { desc: GPURenderPipelineDescriptor }[] };
      expect(started.map(d => d.primitive?.topology)).toEqual(["triangle-list"]);
      expect(pipeCompileQueue.map(job => job.desc.primitive?.topology)).toEqual(["line-list"]);
      const queuedLine = pipeCompileQueue[0].desc;
      await vi.advanceTimersByTimeAsync(19);
      expect(created).toHaveLength(0);
      expect(submissions).toHaveLength(0);
      vi.advanceTimersByTime(1);
      await frame;
      expect(created).toHaveLength(2);
      expect(created).toContain(started[0]);
      expect(created).toContain(queuedLine);
      const expected = ["triangle-list:3x1", "line-list:3x1", "triangle-list:3x1"];
      expect(submissions).toEqual([expected]);
      exec.refreshQueueGauges();
      expect(exec.stats).toMatchObject({
        framesPipelineWaitTimedOut: 1, pipeFallbackCreated: 2, pipeFallbackDraws: 3, pipeFallbackMsTotal: 4,
        pipeQueueLen: 0, pipeInFlight: 1, pipelineErrors: 0,
        drawsExecuted: 3, drawsSkipped: 0, drawsDeferredCompile: 0,
      });

      expect(exec.executeFrame(bytes, words, 0, words.length, 2)).toBeUndefined();
      finishCompile();
      await vi.advanceTimersByTimeAsync(0);
      expect(exec.executeFrame(bytes, words, 0, words.length, 3)).toBeUndefined();
      expect(submissions).toEqual([expected, expected, expected]);
      expect(started).toHaveLength(1);
      expect(created).toHaveLength(2);
      expect(logs.filter(message => message.includes("late failure"))).toHaveLength(Number(settle === "reject"));
      exec.refreshQueueGauges();
      expect(exec.stats).toMatchObject({
        framesWaitingForPipelines: 1, pipeQueueLen: 0, pipeInFlight: 0, pipeFallbackCreated: 2,
        pipeFallbackDraws: 9, pipeFallbackMsTotal: 4, pipelineErrors: Number(settle === "reject"),
        drawsExecuted: 9, drawsSkipped: 0, drawsDeferredCompile: 0,
      });
    } finally {
      vi.useRealTimers();
    }
  });

  it("prepares one recipe at a time on light frames only with audio and GPU headroom", () => {
    const { exec, created, started } = fallbackFixture("resolve");
    const x = exec as unknown as {
      prepareIntroRecipe(now: number): boolean;
      lastFrameDrawCount: number;
      pipeSlowCompiler: boolean;
      traced3d: boolean;
    };
    const audio = new SharedArrayBuffer(64);
    const header = new Int32Array(audio);
    exec.attachAudioRing(audio, 0);
    exec.pipeExactFallback = "auto";
    exec.warmPipelines(["a", "b", "c"].map(warmRecipe), { v: "synthetic" });
    expect(started).toHaveLength(1);
    x.lastFrameDrawCount = 2;
    expect(x.prepareIntroRecipe(0)).toBe(false);
    x.pipeSlowCompiler = true;
    header[3] = 1;
    header[0] = 4096;
    expect(x.prepareIntroRecipe(0)).toBe(false);
    header[0] = 13000;
    vi.useFakeTimers({ toFake: ["performance"] });
    try {
      expect(x.prepareIntroRecipe(0)).toBe(true);
      exec.stats.framesPresented++;
      expect(x.prepareIntroRecipe(500)).toBe(false);
      exec.stats.framesCompleted++;
      expect(x.prepareIntroRecipe(299)).toBe(false);
      x.lastFrameDrawCount = 800;
      expect(x.prepareIntroRecipe(500)).toBe(false);
      x.lastFrameDrawCount = 2;
      x.traced3d = true;
      expect(x.prepareIntroRecipe(500)).toBe(false);
      x.traced3d = false;
      expect(x.prepareIntroRecipe(500)).toBe(true);
      expect(created).toHaveLength(2);
      expect(exec.stats.pipeIntroPrepared).toBe(2);
      expect(started).toHaveLength(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("detects a serialized browser compiler from latency at depth and then keeps 1 background + 1 live lane", () => {
    const exec = new WebGpuExecutor();
    const logs: string[] = [];
    Object.assign(exec, { onLog: (s: string) => logs.push(s) });
    const x = exec as unknown as {
      compileCaps(): { baseCap: number; liveCap: number };
      notePipeCompileForSerialDetect(ms: number, inFlight: number): void;
      lastFrameDrawCount: number;
    };
    x.lastFrameDrawCount = 50;
    const raw = x.compileCaps();
    expect(raw.baseCap).toBeGreaterThan(1);
    for (let i = 0; i < 200; i++) x.notePipeCompileForSerialDetect(250 + (i % 5) * 100, 3 + (i % 6));
    for (let i = 0; i < 50; i++) x.notePipeCompileForSerialDetect(5000, 2);
    expect(exec.stats.pipeSlowCompiler).toBe(0);
    expect(x.compileCaps()).toEqual(raw);
    for (let i = 0; i < 8; i++) x.notePipeCompileForSerialDetect(i % 2 ? 6175 : 1888, i % 2 ? 8 : 3);
    expect(exec.stats.pipeSlowCompiler).toBe(1);
    expect(x.compileCaps()).toEqual({ baseCap: 1, liveCap: 2 });
    expect(logs.some((l) => l.includes("serialized pipeline compiler"))).toBe(true);
    exec.maxConcurrentPipelineCompiles = 0;
    expect(x.compileCaps()).toEqual({ baseCap: 0, liveCap: 0 });
  });

  it("keeps unbounded waits for exact offline replay and when the budget is disabled", async () => {
    for (const mode of ["exact", "budget0"] as const) {
      const exec = new WebGpuExecutor();
      if (mode === "exact") exec.exactPipelines = true; else exec.pipeWaitBudgetMs = 0;
      const compiles: Array<(pipeline: object) => void> = [];
      let submitted = 0;
      Object.assign(exec, {
        vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
        getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
        device: {
          createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
          createPipelineLayout: () => ({}),
          createRenderPipelineAsync: () => new Promise<object>((resolve) => compiles.push(resolve)),
        },
        encodeAndSubmitFrame: () => { submitted++; },
        onLog: () => {},
      });
      const words = pipelineOrderFrame();
      const frame = exec.executeFrame(new Uint8Array(words.buffer), words, 0, words.length, 1);
      await new Promise((r) => setTimeout(r, 1000));
      expect(submitted).toBe(0);
      for (const c of compiles) c({});
      await frame;
      expect(submitted).toBe(1);
      expect(exec.stats.framesPipelineWaitTimedOut).toBe(0);
    }
  });

  it("does not report graphics ready with even one outstanding, missing or rejected pipeline", async () => {
    const exec = new WebGpuExecutor();
    let release!: (v: object) => void;
    let calls = 0, modules = 0, ready = 0;
    Object.assign(exec, { drawG0Bgl: {}, device: {
      createPipelineLayout: () => ({}),
      createShaderModule: () => { modules++; return {}; },
      createRenderPipelineAsync: () => ++calls === 1 ? new Promise(r => { release = r; }) : Promise.resolve({}),
    } });
    const recipes = Array.from({ length: 199 }, (_, i) => warmRecipe(String(i)));
    const prep = exec.preparePipelines(recipes, { v: "synthetic" }, n => { ready = n; });
    await new Promise(r => setTimeout(r, 0));
    expect(ready).toBe(0);
    expect(calls).toBeLessThan(recipes.length);
    release({});
    await prep;
    expect(ready).toBe(199);
    expect(modules).toBe(1);
    await expect(exec.preparePipelines([warmRecipe("missing")], {}, () => {})).rejects.toThrow();
    Object.assign(exec, { device: {
      createShaderModule: () => ({}), createRenderPipelineAsync: async () => { throw Error("synthetic failure"); }
    }, onLog: () => {} });
    await expect(exec.preparePipelines([warmRecipe("rejected")], { v: "synthetic" }, () => {})).rejects.toThrow();
    expect(exec.stats.pipelineErrors).toBe(1);
  });

  it("pumps a saturated queue once per distinct pipeline per frame even with repeated draws", async () => {
    const exec = new WebGpuExecutor();
    const queue = exec as unknown as { pipeCompileQueue: PipelineCompileCandidate[] };
    let pumps = 0, starts = 0;
    let release!: (pipeline: object) => void;
    Object.assign(exec, {
      vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
      compileCaps: () => { pumps++; return { baseCap: 1, liveCap: 1 }; },
      getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
      device: {
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createPipelineLayout: () => ({}),
        createRenderPipelineAsync: () => ++starts === 1
          ? new Promise<object>(resolve => { release = resolve; }) : Promise.resolve({}),
      },
      encodeAndSubmitFrame: () => { exec.stats.framesPresented++; },
    });
    exec.warmPipelines([warmRecipe("busy")], { v: "synthetic" });
    const batch = pipelineOrderFrame();
    for (const copies of [1, 128]) {
      const words = new Uint32Array(batch.length * copies);
      for (let i = 0; i < copies; i++) words.set(batch, i * batch.length);
      exec.pipeWaitBudgetMs = copies === 1 ? 1 : 0;
      pumps = 0;
      const frame = exec.executeFrame(new Uint8Array(words.buffer), words, 0, words.length, exec.stats.framesPresented + 1);
      expect(starts).toBe(1);
      expect(queue.pipeCompileQueue.map(job => job.rec.frameHits)).toEqual([2 * copies, copies]);
      expect(pumps).toBe(3);
      if (copies > 1) release({});
      await frame;
    }
    expect(exec.stats.framesPipelineWaitTimedOut).toBe(1);
    expect(exec.stats.pipeCompiled).toBe(3);
  });

  it("reserves newly available slots for live draws before admitting more background work", async () => {
    const exec = new WebGpuExecutor();
    let cap = 1;
    const starts: string[] = [];
    Object.assign(exec, {
      vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
      compileCaps: () => ({ baseCap: cap, liveCap: cap }),
      getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
      device: {
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createPipelineLayout: () => ({}),
        createRenderPipelineAsync: async (desc: GPURenderPipelineDescriptor) => {
          starts.push(desc.primitive!.topology!);
          return {};
        },
      },
      encodeAndSubmitFrame: () => { exec.stats.framesPresented++; },
    });
    exec.warmPipelines(["a", "b", "c"].map(warmRecipe), { v: "synthetic" });
    expect(starts).toEqual(["point-list"]);
    cap = 3;
    const words = pipelineOrderFrame();
    const frame = exec.executeFrame(new Uint8Array(words.buffer), words, 0, words.length, 1);
    expect(starts).toEqual(["point-list", "triangle-list", "line-list"]);
    await frame;
    expect(starts).toEqual(["point-list", "triangle-list", "line-list", "point-list", "point-list"]);
  });

  it("uses the next free slots for a fenced frame, not the other 600 warm jobs", async () => {
    const exec = new WebGpuExecutor();
    const jobs: Array<{ topo: string; finish: () => void }> = [];
    const submitted: number[] = [];
    Object.assign(exec, {
      vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {}, pipeCompilePriority: false,
      compileCaps: () => ({ baseCap: 2, liveCap: 2 }),
      getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
      device: {
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createPipelineLayout: () => ({}),
        createRenderPipelineAsync: (d: GPURenderPipelineDescriptor) => new Promise(r => {
          jobs.push({ topo: d.primitive!.topology!, finish: () => r({}) });
        }),
      },
      encodeAndSubmitFrame: () => submitted.push(jobs.length),
    });
    exec.warmPipelines(Array.from({ length: 602 }, (_, i) => warmRecipe(String(i))), { v: "synthetic" });
    const words = pipelineOrderFrame();
    const frame = exec.executeFrame(new Uint8Array(words.buffer), words, 0, words.length, 1);
    jobs[0].finish(); jobs[1].finish();
    await new Promise(r => setTimeout(r, 0));
    expect(jobs.map(j => j.topo)).toEqual(["point-list", "point-list", "triangle-list", "line-list"]);
    jobs[3].finish();
    await new Promise(r => setTimeout(r, 0));
    expect(jobs).toHaveLength(4);
    expect(submitted).toEqual([]);
    jobs[2].finish();
    await frame;
    expect(submitted).toEqual([4]);
  });

  it("maps Xenos ColorRenderTargetFormat 4/5/6/7 without swapping 2-ch and 4-ch 16-bit targets", () => {
    expect(colorRtFormatToWebGpu(0)).toBe("rgba8unorm");
    expect(colorRtFormatToWebGpu(2)).toBe("rgb10a2unorm");
    expect(colorRtFormatToWebGpu(4)).toBe("rg16float");
    expect(colorRtFormatToWebGpu(5)).toBe("rgba16float");
    expect(colorRtFormatToWebGpu(6)).toBe("rg16float");
    expect(colorRtFormatToWebGpu(7)).toBe("rgba16float");
    expect(colorRtFormatToWebGpu(14)).toBe("r32float");
    expect(colorRtFormatToWebGpu(15)).toBe("rg32float");
  });

  it("rejects block-compressed texture formats as EDRAM resolve destinations (Bug D eviction guard)", () => {
    expect(copyDestFormatToWebGpu(6)).toBe("rgba8unorm");
    expect(copyDestFormatToWebGpu(7)).toBe("rgb10a2unorm");
    expect(copyDestFormatToWebGpu(26)).toBe("rgba16float");
    expect(copyDestFormatToWebGpu(36)).toBe("r32float");
    expect(copyDestFormatToWebGpu(18)).toBeNull();
    expect(copyDestFormatToWebGpu(19)).toBeNull();
    expect(copyDestFormatToWebGpu(20)).toBeNull();
    expect(copyDestFormatToWebGpu(51)).toBeNull();
    expect(copyDestFormatToWebGpu(53)).toBeNull();
    expect(copyDestFormatToWebGpu(56)).toBeNull();
  });

  it("converts Xenos PA_SU_POLY_OFFSET registers to WebGPU depth32float depthBias and slopeScale", () => {
    expect(computeXenosDepthBias(0x219802, 0x10000, 16, 0.001, 16, 0.001, false)).toEqual({
      depthBias: 0,
      depthBiasSlopeScale: 0,
    });
    expect(computeXenosDepthBias(0x000002, 0x10000, 16, 0.001, 16, 0.001, true)).toEqual({
      depthBias: 0,
      depthBiasSlopeScale: 0,
    });

    const f24 = computeXenosDepthBias(0x001802, 0x10000, 32, -1 / (1 << 21), 0, 0, true);
    expect(f24.depthBiasSlopeScale).toBe(2);
    expect(f24.depthBias).toBe(-8);

    const u24 = computeXenosDepthBias(0x000802, 0x00000, -16, 2 / ((1 << 24) - 1), 0, 0, true);
    expect(u24.depthBiasSlopeScale).toBe(-1);
    expect(u24.depthBias).toBe(2);

    const back = computeXenosDepthBias(0x001801, 0x10000, 64, 0.01, 16, 1 / (1 << 21), true);
    expect(back.depthBiasSlopeScale).toBe(1);
    expect(back.depthBias).toBe(8);

    expect(computeXenosDepthBias(0x001802, 0x10000, NaN, Infinity, 0, 0, true)).toEqual({
      depthBias: 0,
      depthBiasSlopeScale: 0,
    });
  });

  it("emits xe_uv_scale call sites only for 2D texture fetches and supports mrtCount=0 depth-only shaders", () => {
    const cf = packCfPair(...cfExec(2, 1, 2, 0b01), 0, 0);
    const tf = encodeTfetch2D(0, 0, 1);
    const alu = encodeAluMaxConst(0, true, 0);
    const ucode = new Uint32Array([...cf, ...tf, ...alu]);

    const psColor = translateXenosShaderToWgsl(ucode, true, 1, 1);
    const colorMain = psColor.wgsl.slice(psColor.wgsl.indexOf("@fragment fn main("));
    expect(psColor.textureBindings.length).toBe(1);
    expect(colorMain).toContain("xe_uv_scale(");
    expect(colorMain).toContain("@fragment fn main(inp: PsIn) -> PsOut {");
    expect(colorMain).toContain("return ps_out;");

    const cfNoTex = packCfPair(...cfExec(2, 1, 1, 0), 0, 0);
    const psNoTex = translateXenosShaderToWgsl(new Uint32Array([...cfNoTex, ...alu]), true, 1, 1);
    const noTexMain = psNoTex.wgsl.slice(psNoTex.wgsl.indexOf("@fragment fn main("));
    expect(psNoTex.textureBindings.length).toBe(0);
    expect(noTexMain).not.toContain("xe_uv_scale(");

    const psDepthOnly = translateXenosShaderToWgsl(ucode, true, 1, 0);
    const depthMain = psDepthOnly.wgsl.slice(psDepthOnly.wgsl.indexOf("@fragment fn main("));
    expect(depthMain).toContain("@fragment fn main(inp: PsIn) {");
    expect(psDepthOnly.wgsl).not.toContain("struct PsOut");
    expect(depthMain).not.toContain("var ps_out: PsOut;");
    expect(depthMain).not.toContain("return ps_out;");
  });

  it("evicts stale resolvedTextures on non-resolvable or oversized fetches and preserves MSAA alphaToCoverage color targets", () => {
    expect(shouldEvictResolvedTexture(53, 512, 512, 64, 64)).toBe(true);
    expect(shouldEvictResolvedTexture(6, 1280, 720, 640, 360)).toBe(true);
    expect(shouldEvictResolvedTexture(6, 256, 256, 1280, 720)).toBe(false);

    expect(shouldUseColorAttachments(false, true, 0, true, 1, 0)).toBe(false);
    expect(shouldUseColorAttachments(false, true, 0, true, 4, 0)).toBe(false);
    expect(shouldUseColorAttachments(false, true, 0, true, 4, 16)).toBe(true);
    expect(shouldUseColorAttachments(false, true, 0xf, true, 1, 0)).toBe(true);
  });

  it("assertInsideBuild rejects Windows junction/symlink escapes outside build/", () => {
    const root = process.cwd();
    const tmpBase = assertInsideBuild(root, path.join(root, "build", "unit-junction-test"));
    const juncPath = path.join(tmpBase, "escape-link");
    fs.mkdirSync(tmpBase, { recursive: true });
    try {
      try { fs.rmSync(juncPath, { recursive: true, force: true }); } catch {}
      fs.symlinkSync(path.join(root, "src"), juncPath, "junction");
      expect(() => assertInsideBuild(root, path.join(juncPath, "evil.txt"))).toThrow(/symlink\/junction escape/);
    } finally {
      try { fs.rmSync(juncPath, { recursive: true, force: true }); } catch {}
      try { fs.rmSync(tmpBase, { recursive: true, force: true }); } catch {}
    }
  });

  it("pre-push hook catches NUL-delimited quoted, tabbed, and newline forbidden paths without bypassing", () => {
    const sh = [
      "C:\\Program Files\\Git\\bin\\sh.exe",
      "C:\\Program Files\\Git\\usr\\bin\\sh.exe",
      "sh",
    ].find((p) => p === "sh" || fs.existsSync(p))!;
    const hookRaw = fs.readFileSync(path.join(process.cwd(), "tools", "git-hooks", "pre-push"), "utf8");
    expect(hookRaw.includes("\r")).toBe(false);
    expect(hookRaw).toContain("ls-tree -r -l -z");
    expect(hookRaw).toContain('RS = "\\0"');
    const reMatch = hookRaw.match(/^FORBIDDEN='([^']+)'$/m);
    expect(reMatch).not.toBeNull();
    const probe = [
      `printf 'EH_COMMIT\\tdeadbeef\\000100644 blob abc 12\\tbuild/a"b.txt\\000100644 blob abc 12\\tshader\\tx.wgsl\\000100644 blob abc 12\\tdir/line1\\nline2.xex\\000' | awk -F '\\t' -v max=2097152 -v re='${reMatch![1]}' -v ref='refs/heads/main' 'BEGIN { RS = "\\0" } $1 == "EH_COMMIT" && NF == 2 { commit = $2; next } NF >= 2 { n = split($1, meta, /[ ]+/); if (n < 4 || meta[2] != "blob") next; tab = index($0, "\\t"); p = substr($0, tab + 1); if (tolower(p) ~ re) { print "CAUGHT:" p; bad++ } } END { exit bad == 3 ? 3 : 1 }'`,
    ].join(" ");
    const res = spawnSync(sh, ["-c", probe], { encoding: "utf8" });
    expect(res.status).toBe(3);
    expect(res.stdout).toContain('CAUGHT:build/a"b.txt');
    expect(res.stdout).toContain("CAUGHT:shader\tx.wgsl");
    expect(res.stdout).toContain("CAUGHT:dir/line1\nline2.xex");
  });

  it("compacts sparse statically-indexed high float constants while preserving low and dynamic-indexed shaders", () => {
    const cf1 = packCfPair(...cfExec(2, 1, 1, 0), 0, 0);
    const aluHigh = encodeAluMaxConst(62, true, 240, false);
    const highRes = translateXenosShaderToWgsl(new Uint32Array([...cf1, ...aluHigh]), false);
    expect(highRes.constBytesNeeded).toBe(256);
    expect(highRes.compactConstDwOffs).not.toBeNull();
    expect(Array.from(highRes.compactConstDwOffs!)).toEqual([0x4000 + 240 * 4]);
    expect(highRes.wgsl).toContain("u_vc.c[0]");
    expect(highRes.wgsl).not.toContain("u_vc.c[240]");

    const aluLow = encodeAluMaxConst(62, true, 3, false);
    const lowRes = translateXenosShaderToWgsl(new Uint32Array([...cf1, ...aluLow]), false);
    expect(lowRes.constBytesNeeded).toBe(256);
    expect(lowRes.compactConstDwOffs).toBeNull();
    expect(lowRes.wgsl).toContain("u_vc.c[3]");

    const aluRel = encodeAluMaxConst(62, true, 4, true);
    const relRes = translateXenosShaderToWgsl(new Uint32Array([...cf1, ...aluRel]), false);
    expect(relRes.constBytesNeeded).toBe(4096);
    expect(relRes.compactConstDwOffs).toBeNull();
  });

  it("hashU32Fast hashes every dword exactly so single-word writes > 1 KiB always invalidate GPU caches", () => {
    const hashFn = (
      WebGpuExecutor.prototype as unknown as {
        hashU32Fast(u32: Uint32Array, baseDw: number, countDw: number): number;
      }
    ).hashU32Fast;
    const a = new Uint32Array(257);
    const h0 = hashFn(a, 0, 257);
    a[1] = 1;
    expect(hashFn(a, 0, 257)).not.toBe(h0);
    const b = new Uint32Array(2048);
    const hb0 = hashFn(b, 0, 2048);
    b[1001] = 0x12345678;
    expect(hashFn(b, 0, 2048)).not.toBe(hb0);
  });

  it("assertInsideBuild rejects a redirected build/ junction pointing outside the repo root", () => {
    const scratchBase = path.join(process.cwd(), "build", "session", `junction-probe-${process.pid}`);
    const fakeRoot = path.join(scratchBase, "repo");
    const outsideDir = path.join(scratchBase, "outside");
    const fakeBuild = path.join(fakeRoot, "build");
    fs.mkdirSync(fakeRoot, { recursive: true });
    fs.mkdirSync(outsideDir, { recursive: true });
    try {
      fs.symlinkSync(outsideDir, fakeBuild, "junction");
      expect(() => assertInsideBuild(fakeRoot, path.join(fakeBuild, "out.txt"))).toThrow(
        /redirected build\/ outside repo root/
      );
    } finally {
      fs.rmSync(scratchBase, { recursive: true, force: true });
    }
  });
});

describe("packTextureMeta0 float sign handling", () => {
  const floatFormats: GPUTextureFormat[] = [
    "r16float",
    "rg16float",
    "rgba16float",
    "r32float",
    "rg32float",
    "rgba32float",
  ];

  it("strips Xenos TextureSign::kSigned (1) on all IEEE floating-point WebGPU formats", () => {
    const swizzleXyzw = 0 | (1 << 3) | (2 << 6) | (3 << 9);
    for (const fmt of floatFormats) {
      const meta = packTextureMeta0(0x55, swizzleXyzw, 0, fmt);
      expect(meta & 0xff, `signBits should be stripped to 0 for ${fmt}`).toBe(0);
    }
  });

  it("preserves kBias (2) and kGamma (3) on float formats while stripping only kSigned (1)", () => {
    const mixed = 0 | (1 << 2) | (2 << 4) | (3 << 6);
    const expected = 0 | (0 << 2) | (2 << 4) | (3 << 6);
    const meta = packTextureMeta0(mixed, 0x688, 7, "rgba16float");
    expect(meta & 0xff).toBe(expected);
    expect((meta >>> 20) & 0x3f).toBe(7);
  });

  it("preserves kSigned (1) on integer/UNORM and BC formats", () => {
    const intFormats: GPUTextureFormat[] = [
      "rgba8unorm",
      "r8unorm",
      "rg8unorm",
      "rgb10a2unorm",
      "bc1-rgba-unorm",
      "bc5-rg-unorm",
    ];
    for (const fmt of intFormats) {
      const meta = packTextureMeta0(0x55, 0x688, 0, fmt);
      expect(meta & 0xff, `signBits must be preserved for ${fmt}`).toBe(0x55);
    }
  });

  it("replicates channel 0 swizzle on 1-channel float formats while keeping constant 4/5 selectors", () => {
    const swz = 0 | (1 << 3) | (2 << 6) | (5 << 9);
    const meta = packTextureMeta0(0x55, swz, 3, "r32float");
    expect(meta & 0xff).toBe(0);
    const outSwz = (meta >>> 8) & 0xfff;
    expect(outSwz & 7).toBe(0);
    expect((outSwz >>> 3) & 7).toBe(0);
    expect((outSwz >>> 6) & 7).toBe(0);
    expect((outSwz >>> 9) & 7).toBe(5);
    expect((meta >>> 20) & 0x3f).toBe(3);
  });
});

describe("pickNextPipelineCompile anti-starvation", () => {
  const mk = (
    critical: boolean,
    lastHitFrame: number,
    firstNeededFrame: number,
    neededFrames: number,
    frameHits: number
  ): PipelineCompileCandidate => ({
    rec: { critical, lastHitFrame, firstNeededFrame, neededFrames, frameHits },
  });

  it("always prioritizes live Tier 0 (fullscreen/exposure/minimap/HUD) ahead of warm cache, stale cutscenes, and 200-draw terrain", () => {
    const queue: PipelineCompileCandidate[] = [
      mk(false, -1, -1, 0, 0),
      mk(true, -1, -1, 0, 0),
      mk(false, 90, 80, 10, 500),
      mk(false, 100, 99, 2, 200),
      mk(true, 100, 100, 1, 1),
      mk(true, 100, 98, 3, 1),
    ];
    expect(pickNextPipelineCompile(queue, 100, 0)).toBe(5);
    queue.splice(5, 1);
    expect(pickNextPipelineCompile(queue, 100, 1)).toBe(4);
  });

  it("prevents 1-draw cockpit starvation against continuous high-draw-count terrain on both even and odd picks", () => {
    const queue: PipelineCompileCandidate[] = [
      mk(false, -1, -1, 0, 0),
      mk(false, 102, 102, 1, 200),
      mk(false, 102, 100, 3, 1),
    ];
    expect(pickNextPipelineCompile(queue, 102, 0)).toBe(2);
    expect(pickNextPipelineCompile(queue, 102, 1)).toBe(2);
  });

  it("bounds 1-draw cockpit wait to <= 1 compile slot even when 120 terrain shaders arrive on the exact same frame", () => {
    const makeSameFrameQueue = () => {
      const q: Array<PipelineCompileCandidate & { tag: string }> = [];
      for (let i = 0; i < 120; i++) {
        q.push({ tag: `terrain_${i}`, rec: { critical: false, lastHitFrame: 10, firstNeededFrame: 0, neededFrames: 11, frameHits: 200 } });
      }
      q.push({ tag: "cockpit", rec: { critical: false, lastHitFrame: 10, firstNeededFrame: 0, neededFrames: 11, frameHits: 1 } });
      return q;
    };

    const qEven = makeSameFrameQueue();
    const p0 = pickNextPipelineCompile(qEven, 10, 0);
    expect(qEven[p0]!.tag).toBe("cockpit");

    const qOdd = makeSameFrameQueue();
    const first = pickNextPipelineCompile(qOdd, 10, 1);
    expect(qOdd[first]!.tag).toMatch(/^terrain_/);
    qOdd.splice(first, 1);
    const second = pickNextPipelineCompile(qOdd, 10, 2);
    expect(qOdd[second]!.tag).toBe("cockpit");
  });

  it("bounds 200-draw road wait to <= 1 compile slot even when 120 1-draw props arrive on the exact same frame", () => {
    const q: Array<PipelineCompileCandidate & { tag: string }> = [];
    for (let i = 0; i < 120; i++) {
      q.push({ tag: `prop_${i}`, rec: { critical: false, lastHitFrame: 5, firstNeededFrame: 0, neededFrames: 6, frameHits: 1 } });
    }
    q.push({ tag: "road", rec: { critical: false, lastHitFrame: 5, firstNeededFrame: 0, neededFrames: 6, frameHits: 200 } });

    const p0 = pickNextPipelineCompile(q, 5, 0);
    expect(q[p0]!.tag).toBe("prop_0");
    q.splice(p0, 1);
    const p1 = pickNextPipelineCompile(q, 5, 1);
    expect(q[p1]!.tag).toBe("road");
  });

  it.each([0, 1])("ranks current demand before recent critical work on pick %i", (pick) => {
    for (const age of [1, 2, 3]) {
      const queue = [
        mk(true, 100 - age, 10, 80, 1),
        mk(false, 100, 100, 1, 200),
        mk(false, 100, 100, 1, 1),
      ];
      expect(pickNextPipelineCompile(queue, 100, pick)).toBe(pick === 0 ? 2 : 1);
      expect(pickNextPipelineCompile(queue, 101, pick)).toBe(age === 3 ? (pick === 0 ? 2 : 1) : 0);
      queue.push(mk(true, 100, 100, 1, 1));
      expect(pickNextPipelineCompile(queue, 100, pick)).toBe(3);
    }
  });

  it("demotes stale high-hit cutscene shaders immediately once > 3 frames old", () => {
    const queue: PipelineCompileCandidate[] = [
      mk(false, 50, 10, 40, 300),
      mk(false, 54, 54, 1, 1),
    ];
    expect(pickNextPipelineCompile(queue, 54, 0)).toBe(1);
    expect(pickNextPipelineCompile(queue, 54, 1)).toBe(1);
  });

  it("drains Tier 2 background warm cache in FIFO order once all live shaders are compiled", () => {
    const queue: PipelineCompileCandidate[] = [
      mk(false, -1, -1, 0, 0),
      mk(false, -1, -1, 0, 0),
      mk(false, 40, 35, 5, 10),
    ];
    expect(pickNextPipelineCompile(queue, 100, 0)).toBe(2);
    queue.splice(2, 1);
    expect(pickNextPipelineCompile(queue, 100, 1)).toBe(0);
  });
});

describe("ExactU32Hasher, dirty-page & exact texture invalidation", () => {
  it("matches bit-identically across WASM SIMD shared, WASM SIMD scratch, and JS 4x fallback", () => {
    const sharedMem = new WebAssembly.Memory({ initial: 64, maximum: 65536, shared: true });
    const hShared = new ExactU32Hasher(sharedMem);
    const hScratch = new ExactU32Hasher();
    expect(hShared.mode).toBe("wasm-simd-shared");
    expect(hScratch.mode).toBe("wasm-simd-scratch");

    const u32Shared = new Uint32Array(sharedMem.buffer);
    const u32Plain = new Uint32Array(65536);
    for (let i = 0; i < 65536; i++) {
      const v = (Math.imul(i + 1, 2654435761) ^ (i >>> 3)) >>> 0;
      u32Shared[i] = v;
      u32Plain[i] = v;
    }

    const lengths = [0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 257, 1023, 1024, 1025, 4096, 65536];
    for (const len of lengths) {
      for (const off of [0, 1, 3, 17]) {
        if (off + len > 65536) continue;
        const js = hashU32ExactJs(u32Plain, off, len);
        const sc = hScratch.hash(u32Plain, off, len);
        const sh = hShared.hash(u32Shared, off, len);
        expect(sc, `scratch mismatch off=${off} len=${len}`).toBe(js);
        expect(sh, `shared mismatch off=${off} len=${len}`).toBe(js);
      }
    }
  });

  it("catches every single-bit write at every dword position (no sampling blind spots)", () => {
    const sharedMem = new WebAssembly.Memory({ initial: 16, maximum: 65536, shared: true });
    const hasher = new ExactU32Hasher(sharedMem);
    const u32 = new Uint32Array(sharedMem.buffer);
    const base = 19;
    const len = 2051;
    for (let i = 0; i < len; i++) u32[base + i] = (i * 0x9e3779b1) >>> 0;

    const baseline = hasher.hash(u32, base, len);
    for (let i = 0; i < len; i++) {
      const mask = (1 << (i & 31)) >>> 0;
      u32[base + i] = (u32[base + i]! ^ mask) >>> 0;
      const mutated = hasher.hash(u32, base, len);
      u32[base + i] = (u32[base + i]! ^ mask) >>> 0;
      expect(mutated, `missed 1-bit flip at dword ${i}`).not.toBe(baseline);
    }
  });

  it("detects bit-31 pair flips in the same SIMD lane (v[0]^=0x80000000, v[4]^=0x80000000) and in scalar tail without cancellation", () => {
    const sharedMem = new WebAssembly.Memory({ initial: 16, maximum: 65536, shared: true });
    const hShared = new ExactU32Hasher(sharedMem);
    const hScratch = new ExactU32Hasher();
    const u32Shared = new Uint32Array(sharedMem.buffer);
    const base = 64;
    const dwords = VTX_DIRTY_PAGE_DWORDS;
    u32Shared.fill(0, base, base + dwords);

    const pageHashes = initExactPageHashes(hShared, u32Shared, base, dwords);
    const h0Shared = hShared.hash(u32Shared, base, dwords);
    const h0Scratch = hScratch.hash(u32Shared.slice(base, base + dwords), 0, dwords);
    const h0Js = hashU32ExactJs(u32Shared, base, dwords);
    expect(h0Shared).toBe(h0Js);
    expect(h0Scratch).toBe(h0Js);

    u32Shared[base + 0] = 0x80000000;
    u32Shared[base + 4] = 0x80000000;
    const hMutShared = hShared.hash(u32Shared, base, dwords);
    const hMutScratch = hScratch.hash(u32Shared.slice(base, base + dwords), 0, dwords);
    const hMutJs = hashU32ExactJs(u32Shared, base, dwords);
    expect(hMutShared).toBe(hMutJs);
    expect(hMutScratch).toBe(hMutJs);
    expect(hMutShared, "bit-31 pair flip in lane 0 must NOT cancel!").not.toBe(h0Shared);

    const runs: number[] = [];
    expect(diffExactDirtyPages(hShared, u32Shared, base, dwords, pageHashes, runs)).toBe(1);
    expect(runs).toEqual([0, dwords]);

    for (const lane of [1, 2, 3]) {
      const buf = new Uint32Array(256);
      const b0 = hScratch.hash(buf, 0, 256);
      buf[lane] = 0x80000000;
      buf[lane + 4] = 0x80000000;
      expect(hScratch.hash(buf, 0, 256), `lane ${lane} bit-31 pair flip (stride 4)`).not.toBe(b0);
      buf[lane + 4] = 0;
      buf[lane + 16] = 0x80000000;
      expect(hScratch.hash(buf, 0, 256), `lane ${lane} bit-31 pair flip (stride 16)`).not.toBe(b0);
    }
    {
      const buf = new Uint32Array(256);
      const b0 = hScratch.hash(buf, 0, 256);
      buf[0] = 0x80000000;
      buf[16] = 0x80000000;
      expect(hScratch.hash(buf, 0, 256), "lane 0 bit-31 pair flip (stride 16)").not.toBe(b0);
    }
    const tailBuf = new Uint32Array(1027);
    const t0 = hScratch.hash(tailBuf, 0, 1027);
    tailBuf[1024] = 0x80000000;
    tailBuf[1025] = 0x80000000;
    expect(hScratch.hash(tailBuf, 0, 1027), "scalar tail bit-31 pair flip").not.toBe(t0);

    const hashFn = (
      WebGpuExecutor.prototype as unknown as {
        hashU32Fast(u32: Uint32Array, baseDw: number, countDw: number): number;
      }
    ).hashU32Fast;
    const leg = new Uint32Array(16);
    const leg0 = hashFn(leg, 0, 16);
    leg[0] = 0x80000000;
    leg[1] = 0x80000000;
    expect(hashFn(leg, 0, 16)).not.toBe(leg0);
  });

  it("hashes every byte of a 4 KiB texture exactly (byte 16, every interior byte, unaligned & 1..3-byte tails)", () => {
    const sharedMem = new WebAssembly.Memory({ initial: 16, maximum: 65536, shared: true });
    const hShared = new ExactU32Hasher(sharedMem);
    const u8Shared = new Uint8Array(sharedMem.buffer, 0, 8192);
    const u32Shared = new Uint32Array(sharedMem.buffer, 0, 2048);
    const tex = new Uint8Array(4096);
    for (let i = 0; i < 4096; i++) {
      const v = (i * 73 + 19) & 0xff;
      tex[i] = v;
      u8Shared[i] = v;
    }

    const baseSampled = hashGuestRangeSampled(tex, 0, 4096);
    const baseExact = hashGuestRangeExact(tex, 0, 4096);
    const baseShared = hShared.hashBytes(u8Shared, 0, 4096, u32Shared);
    const baseJs = hashBytesExactJs(tex, 0, 4096);
    expect(baseSampled).toBe(baseExact);
    expect(baseShared).toBe(baseJs);
    expect(baseExact).toBe(baseJs);

    tex[16] ^= 0x01;
    u8Shared[16] ^= 0x01;
    expect(hashGuestRangeSampled(tex, 0, 4096)).not.toBe(baseSampled);
    expect(hShared.hashBytes(u8Shared, 0, 4096, u32Shared)).not.toBe(baseShared);
    tex[16] ^= 0x01;
    u8Shared[16] ^= 0x01;

    for (let pos = 0; pos < 4096; pos += 1) {
      tex[pos] ^= 0x80;
      const mut = hashGuestRangeExact(tex, 0, 4096);
      tex[pos] ^= 0x80;
      expect(mut, `missed byte flip at offset ${pos}`).not.toBe(baseExact);
    }

    for (const extraLen of [1, 2, 3, 5, 17, 4097, 4098, 4099]) {
      const buf = new Uint8Array(extraLen + 8);
      for (let i = 0; i < buf.length; i++) buf[i] = (i * 31 + 7) & 0xff;
      for (const off of [0, 1, 2, 3]) {
        const h0 = hShared.hashBytes(buf, off, extraLen);
        expect(h0).toBe(hashBytesExactJs(buf, off, extraLen));
        buf[off + extraLen - 1] ^= 0x01;
        expect(hShared.hashBytes(buf, off, extraLen), `tail byte off=${off} len=${extraLen}`).not.toBe(h0);
        buf[off + extraLen - 1] ^= 0x01;
      }
    }
  });

  it("handles unsigned linear addresses >= 2 GiB (0xA0000000..0xBFFFFFFF guest RAM layout)", () => {
    const mem = new WebAssembly.Memory({ initial: 49152, maximum: 65536, shared: true });
    const hasher = new ExactU32Hasher(mem);
    expect(hasher.mode).toBe("wasm-simd-shared");
    const u32 = new Uint32Array(mem.buffer);
    const baseDw = 0xaf123400 >>> 2;
    const len = 4103;
    for (let i = 0; i < len; i++) u32[baseDw + i] = ((i * 1103515245) ^ 0x55aa33cc) >>> 0;
    const hJs = hashU32ExactJs(u32, baseDw, len);
    const hSimd = hasher.hash(u32, baseDw, len);
    expect(hSimd).toBe(hJs);
    u32[baseDw + len - 1] ^= 0x80000000;
    expect(hasher.hash(u32, baseDw, len)).not.toBe(hSimd);
  });

  it("diffExactDirtyPages detects single-word sub-page/cross-page writes and coalesces contiguous dirty runs", () => {
    const hasher = new ExactU32Hasher();
    const dwords = VTX_DIRTY_PAGE_DWORDS * 4 + 37;
    const u32 = new Uint32Array(dwords + 64);
    const base = 16;
    for (let i = 0; i < dwords; i++) u32[base + i] = (i * 2654435761) >>> 0;

    const pageHashes = initExactPageHashes(hasher, u32, base, dwords);
    expect(pageHashes.length).toBe(10);
    const runs: number[] = [];

    expect(diffExactDirtyPages(hasher, u32, base, dwords, pageHashes, runs)).toBe(0);
    expect(runs).toEqual([]);

    u32[base + VTX_DIRTY_PAGE_DWORDS] ^= 1;
    u32[base + VTX_DIRTY_PAGE_DWORDS * 3 - 1] ^= 0x100;
    expect(diffExactDirtyPages(hasher, u32, base, dwords, pageHashes, runs)).toBe(1);
    expect(runs).toEqual([VTX_DIRTY_PAGE_DWORDS, VTX_DIRTY_PAGE_DWORDS * 2]);

    expect(diffExactDirtyPages(hasher, u32, base, dwords, pageHashes, runs)).toBe(0);

    u32[base + 7] ^= 0x40;
    u32[base + dwords - 1] ^= 1;
    expect(diffExactDirtyPages(hasher, u32, base, dwords, pageHashes, runs)).toBe(2);
    expect(runs).toEqual([0, VTX_DIRTY_PAGE_DWORDS, VTX_DIRTY_PAGE_DWORDS * 4, 37]);
  });
});

describe("CPU/GPU IPC, OP_MEM_SNAP overlap, vtxCacheBuf rotation & metadata-only debug log", () => {
  it("enforces double-buffered IPC pre-publish wait (>0) and async overlap after publish in EhGpuFrontend::on_swap", () => {
    const cppPath = path.resolve(process.cwd(), "tools", "host", "src", "eh_gpu_frontend.cpp");
    const src = fs.readFileSync(cppPath, "utf8");
    const onSwapStart = src.indexOf("void EhGpuFrontend::on_swap(");
    expect(onSwapStart).toBeGreaterThan(-1);
    const onSwapBody = src.slice(onSwapStart, src.indexOf("pending_frame_shaders_.clear();", onSwapStart));
    const notifyIdx = onSwapBody.indexOf("__builtin_wasm_memory_atomic_notify(&ipc_.state, 1);");
    expect(notifyIdx).toBeGreaterThan(-1);
    const beforeNotify = onSwapBody.slice(0, notifyIdx);
    const afterNotify = onSwapBody.slice(notifyIdx);
    expect(beforeNotify).toContain("cur_st > 0");
    expect(afterNotify).not.toContain("__builtin_wasm_memory_atomic_wait32(&ipc_.state, 1");
    expect(src).toContain("kMaxDynTrackEntries = 16384u");
    expect(src).toContain("kDynTrackPruneTarget = 12288u");
    expect(src).toContain("frame_snap_budget_skips");
  });

  it("releases IPC state to 0 after single-pass guest read, detaches to -1 on stop, and attaches shared WASM memory", () => {
    const workerPath = path.resolve(process.cwd(), "src", "web-runtime", "webgpu-worker.ts");
    const src = fs.readFileSync(workerPath, "utf8");
    expect(src).toContain("Atomics.store(ipcI32, 0, -1)");
    expect(src).toContain("executor.attachSharedWasmMemory(msg.wasmMemory)");
    expect(src).toContain("Atomics.store(ipcI32, 0, 0)");
    expect(src).toContain("executeFrame(memU8, memU32, cmdPtr, cmdDwords, swapIdx, releaseCp)");
  });

  it("resolves OP_MEM_SNAP overrides chronologically across exact, sub-slice, covering-wider, and repeated overlaps", () => {
    const exec = new WebGpuExecutor() as unknown as {
      recordSnapOverride(phys: number, bytes: number, cmdDw: number): void;
      resolveSnapByteOff(phys: number, bytes: number): number;
      clearSnapOverrides(): void;
    };
    expect(exec.resolveSnapByteOff(0x1555a000, 49152)).toBe(-1);

    exec.recordSnapOverride(0x1555a000, 49152, 1000);
    exec.recordSnapOverride(0x15566530, 16, 14000);
    expect(exec.resolveSnapByteOff(0x1555a000, 49152)).toBe(4000);
    expect(exec.resolveSnapByteOff(0x12000000, 4096)).toBe(-1);
    expect(exec.resolveSnapByteOff(0x15566532, 12)).toBe(14000 * 4 + 2);
    expect(exec.resolveSnapByteOff(0x15566532, 20)).toBe(-1);

    exec.recordSnapOverride(0x1555a000, 49152, 25000);
    expect(exec.resolveSnapByteOff(0x1555a000, 49152)).toBe(100000);

    exec.recordSnapOverride(0x1010, 16, 100);
    expect(exec.resolveSnapByteOff(0x1010, 16)).toBe(400);
    exec.recordSnapOverride(0x1000, 64, 200);
    expect(exec.resolveSnapByteOff(0x1010, 16)).toBe(816);

    exec.recordSnapOverride(0x1010, 16, 250);
    expect(exec.resolveSnapByteOff(0x1010, 16)).toBe(1000);
    expect(exec.resolveSnapByteOff(0x1020, 16)).toBe(832);
    exec.recordSnapOverride(0x1000, 64, 300);
    expect(exec.resolveSnapByteOff(0x1010, 16)).toBe(1216);

    exec.clearSnapOverrides();
    expect(exec.resolveSnapByteOff(0x1555a000, 49152)).toBe(-1);
    expect(exec.resolveSnapByteOff(0x1010, 16)).toBe(-1);
  });

  it("advances EhGpuFrontend fence epoch on PM4 fence writes so dynamic rings re-snapshot across mid-frame fences", () => {
    const cppPath = path.resolve(process.cwd(), "tools", "host", "src", "eh_kernel_io_video_audio.cpp");
    const src = fs.readFileSync(cppPath, "utf8");
    const m3d = src.slice(src.indexOf("case 0x3Du:"), src.indexOf("case 0x3Eu:"));
    const m4f = src.slice(src.indexOf("case 0x4Fu:"), src.indexOf("case 0x58u:"));
    const m58 = src.slice(src.indexOf("case 0x58u:"), src.indexOf("case 0x5Au:"));
    expect(m3d).toContain("on_gpu_fence()");
    expect(m4f).toContain("on_gpu_fence()");
    expect(m58).toContain("on_gpu_fence()");
  });

  it("carries pre-frame resolved textures into EHF1 v2 snapshots on partial-rect resolves (shadow cascade quadrants)", () => {
    expect(shouldCarryPartialResolve(false, 3757, 3758)).toBe(true);
    expect(shouldCarryPartialResolve(true, 3757, 3758)).toBe(false);
    expect(shouldCarryPartialResolve(false, 3758, 3758)).toBe(false);
  });

  it("rotates 64 MiB vtxCacheBuf safely on a 5-stream x 4 MiB draw at 16 MiB free without any out-of-bounds writeBuffer", () => {
    const CAP_BYTES = 64 * 1024 * 1024;
    const prevGpuUsage = (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage;
    (globalThis as unknown as { GPUBufferUsage: { STORAGE: number; COPY_DST: number } }).GPUBufferUsage = {
      STORAGE: 0x80,
      COPY_DST: 0x08,
    };
    try {
      const writes: Array<{ bufId: number; offset: number; size: number }> = [];
      let nextBufId = 1;
      const makeMockBuf = (size: number) => ({ id: nextBufId++, size });
      const initBuf = makeMockBuf(CAP_BYTES);
      const mockDevice = {
        createBuffer: ({ size }: { size: number }) => makeMockBuf(size),
        queue: {
          writeBuffer: (buf: { id: number; size: number }, dstOffset: number, _data: ArrayBuffer, _srcOff: number, size: number) => {
            expect(dstOffset + size, `writeBuffer overflow on buf#${buf.id}: ${dstOffset}+${size} > ${buf.size}`).toBeLessThanOrEqual(buf.size);
            writes.push({ bufId: buf.id, offset: dstOffset, size });
          },
        },
      };

      const exec = new WebGpuExecutor() as unknown as {
        device: unknown;
        regs: Uint32Array;
        memBaseOffset: number;
        vtxCacheBuf: { id: number; size: number };
        vtxCacheCursor: number;
        curFrameBuffers: Array<{ id: number }>;
        snapVtxSliceByKey: Map<number, { sliceDw: number; dwords: number }>;
        stageVertexBuffers(u32: Uint32Array, slots: number[], swap: number, uni: Uint32Array, vfBase: number): { id: number };
      };
      exec.device = mockDevice;
      exec.memBaseOffset = 0;
      exec.vtxCacheBuf = initBuf;
      exec.vtxCacheCursor = 12 << 20;
      exec.snapVtxSliceByKey.set(4096, { sliceDw: 100, dwords: 64 });

      const guestU32 = new Uint32Array(6 << 20);
      const slots = [0, 1, 2, 3, 4];
      for (let s = 0; s < slots.length; s++) {
        const phys = (s + 1) * (4 << 20);
        exec.regs[0x4800 + s * 2] = phys | 3;
        exec.regs[0x4800 + s * 2 + 1] = ((1 << 20) << 2) | 0;
      }

      const uniformU32 = new Uint32Array(64);
      const retBuf = exec.stageVertexBuffers(guestU32, slots, 1, uniformU32, 0);

      expect(retBuf.id).not.toBe(initBuf.id);
      expect(exec.curFrameBuffers.some((b) => b.id === initBuf.id)).toBe(true);
      expect(exec.snapVtxSliceByKey.size).toBe(0);
      expect(writes.length).toBe(5);
      for (const w of writes) {
        expect(w.bufId).toBe(retBuf.id);
        expect(w.offset + w.size).toBeLessThanOrEqual(CAP_BYTES);
      }
      for (let s = 0; s < 5; s++) {
        expect(uniformU32[s * 4 + 1]).toBe(1 << 20);
        expect((uniformU32[s * 4]! + uniformU32[s * 4 + 1]!) * 4).toBeLessThanOrEqual(CAP_BYTES);
      }
    } finally {
      if (prevGpuUsage === undefined) {
        delete (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage;
      } else {
        (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage = prevGpuUsage;
      }
    }
  });

  it("stages 100 consecutive frames of 256 KiB mid-frame OP_MEM_SNAP VBs into the 3x4 MiB transient ring with zero vtxCacheBuf rotations", () => {
    const CAP_BYTES = 64 * 1024 * 1024;
    const PERSIST_CAP_BYTES = 52 * 1024 * 1024;
    const prevGpuUsage = (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage;
    (globalThis as unknown as { GPUBufferUsage: { STORAGE: number; COPY_DST: number } }).GPUBufferUsage = {
      STORAGE: 0x80,
      COPY_DST: 0x08,
    };
    try {
      let createCalls = 0;
      const initBuf = { id: 1, size: CAP_BYTES };
      const mockDevice = {
        createBuffer: ({ size }: { size: number }) => ({ id: ++createCalls + 1, size }),
        queue: {
          writeBuffer: (buf: { id: number; size: number }, dstOffset: number, _data: ArrayBuffer, _srcOff: number, size: number) => {
            expect(dstOffset + size).toBeLessThanOrEqual(buf.size);
          },
        },
      };
      const exec = new WebGpuExecutor() as unknown as {
        device: unknown;
        regs: Uint32Array;
        memBaseOffset: number;
        vtxCacheBuf: { id: number; size: number };
        vtxCacheCursor: number;
        vtxSnapRingCursor: number;
        vtxSnapRingEnd: number;
        snapVtxSliceByKey: Map<number, { sliceDw: number; dwords: number }>;
        snapRangeSliceByKey: Map<number, { sliceDw: number; dwords: number }>;
        clearSnapOverrides(): void;
        recordSnapOverride(phys: number, bytes: number, cmdDw: number): void;
        stageVertexBuffers(u32: Uint32Array, slots: number[], swap: number, uni: Uint32Array, vfBase: number): { id: number };
      };
      exec.device = mockDevice;
      exec.memBaseOffset = 0;
      exec.vtxCacheBuf = initBuf;
      exec.vtxCacheCursor = 4;

      const guestU32 = new Uint32Array(2 << 20);
      const dwords = 65536;
      const uni = new Uint32Array(16);

      exec.regs[0x4800] = 0x00100000 | 3;
      exec.regs[0x4801] = (dwords << 2) | 0;
      exec.stageVertexBuffers(guestU32, [0], 1, uni, 0);
      const cursorAfterFrame1 = exec.vtxCacheCursor;
      expect(cursorAfterFrame1).toBe(4 + dwords);

      for (let swap = 2; swap <= 101; swap++) {
        exec.clearSnapOverrides();
        exec.snapVtxSliceByKey.clear();
        exec.snapRangeSliceByKey.clear();
        const slot = (swap >>> 0) % 3;
        exec.vtxSnapRingCursor = (13 << 20) + slot * (1 << 20);
        exec.vtxSnapRingEnd = exec.vtxSnapRingCursor + (1 << 20);

        const dynPhys = 0x00200000 + ((swap * 4096) & 0x3ffff);
        exec.regs[0x4800] = dynPhys | 3;
        exec.regs[0x4801] = (dwords << 2) | 0;

        exec.recordSnapOverride(dynPhys, dwords * 4, 0x00080000);
        exec.stageVertexBuffers(guestU32, [0], swap, uni, 0);
        const firstSliceDw = uni[0]!;
        expect(firstSliceDw * 4).toBeGreaterThanOrEqual(PERSIST_CAP_BYTES);
        expect((firstSliceDw + dwords) * 4).toBeLessThanOrEqual(CAP_BYTES);

        exec.recordSnapOverride(dynPhys, dwords * 4, 0x000A0000);
        exec.stageVertexBuffers(guestU32, [0], swap, uni, 0);
        expect(uni[0]!).toBe(firstSliceDw + dwords);
        expect((uni[0]! + dwords) * 4).toBeLessThanOrEqual(CAP_BYTES);
      }

      expect(createCalls).toBe(0);
      expect(exec.vtxCacheBuf.id).toBe(initBuf.id);
      expect(exec.vtxCacheCursor).toBe(cursorAfterFrame1);
    } finally {
      if (prevGpuUsage === undefined) {
        delete (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage;
      } else {
        (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage = prevGpuUsage;
      }
    }
  });

  it("never emits raw guest memory word dumps or raw constant/bool banks in debugDrawTap", () => {
    const execPath = path.resolve(process.cwd(), "src", "web-runtime", "webgpu-executor.ts");
    const src = fs.readFileSync(execPath, "utf8");
    const tapStart = src.lastIndexOf("if (this.debugDrawTap) {");
    expect(tapStart).toBeGreaterThan(-1);
    const tapEnd = src.indexOf("if (this.curTraceThisFrame", tapStart);
    expect(tapEnd).toBeGreaterThan(tapStart);
    const tapBody = src.slice(tapStart, tapEnd);
    expect(tapBody).toContain("vf:");
    expect(tapBody).toContain("constsHash:");
    expect(tapBody).toContain("boolsHash:");
    expect(tapBody).not.toContain("wasmMemU32.subarray(");
    expect(tapBody).not.toContain("this.regs.slice(0x4000");
    expect(tapBody).not.toContain("this.regs.slice(0x4900");
    expect(tapBody).not.toMatch(/\braw\s*:/);
    expect(tapBody).not.toMatch(/\braw\s*,/);
    expect(tapBody).not.toMatch(/\bconsts\s*:/);
    expect(tapBody).not.toMatch(/\bbools\s*:/);
    expect(tapBody).toContain("this.exactHasher.hash(");
  });

  it("ParallelTexPrehasher matches ExactU32Hasher.hashBytes bit-for-bit and catches a 1-byte mutation at byte 16 of a 4 KiB texture", () => {
    const mem = new WebAssembly.Memory({ initial: 4, maximum: 8, shared: true });
    const u8 = new Uint8Array(mem.buffer);
    const u32 = new Uint32Array(mem.buffer);
    for (let i = 0; i < 16384; i++) u8[i] = (i * 37 + 11) & 0xff;

    const exact = new ExactU32Hasher(mem);
    const pre = new ParallelTexPrehasher();
    expect(pre.attach(mem, 2)).toBe(false);
    expect(pre.readyWorkers).toBe(0);

    const h0 = pre.getOrComputeHash(0, exact, u8, 4096, 4096, 8192, 1024, u32);
    const ref0 = (Math.imul(exact.hashBytes(u8, 4096, 4096, u32), 31) ^ exact.hashBytes(u8, 8192, 1024, u32)) >>> 0;
    expect(h0).toBe(ref0);

    u8[4096 + 16] ^= 0x01;
    const h1 = pre.getOrComputeHash(0, exact, u8, 4096, 4096, 8192, 1024, u32);
    const ref1 = (Math.imul(exact.hashBytes(u8, 4096, 4096, u32), 31) ^ exact.hashBytes(u8, 8192, 1024, u32)) >>> 0;
    expect(h1).toBe(ref1);
    expect(h1).not.toBe(h0);

    u8[8192 + 33] ^= 0x80;
    const h2 = pre.getOrComputeHash(0, exact, u8, 4096, 4096, 8192, 1024, u32);
    expect(h2).not.toBe(h1);
    pre.endFrame();
    pre.dispose();
  });
});

describe("regressions (footprints, non-linear 64-bit hash + memcmp, snapshot version/spill, helper drain, float-sign)", () => {
  it("A1: hashes exact decoder footprint for linear 256B-aligned rows, tiled, packed-mip, and 6-face cube textures", () => {
    const prevTexUsage = (globalThis as unknown as { GPUTextureUsage?: unknown }).GPUTextureUsage;
    (globalThis as unknown as { GPUTextureUsage: Record<string, number> }).GPUTextureUsage = {
      TEXTURE_BINDING: 4,
      COPY_DST: 2,
    };
    try {
      const infoRgba = getXenosTextureFormatInfo(6, false);
      expect(computeGuestTexture2DFootprintBytes(32, 2, 32, false, infoRgba)).toBe(512);
      expect(computeGuestTexture2DFootprintBytes(32, 2, 32, true, infoRgba)).toBe(32 * 32 * 4);
      expect(computeGuestTextureCubeFootprintBytes(16, 16, 16, false, infoRgba)).toBe(6 * 4096);

      const exec = new WebGpuExecutor() as unknown as {
        memBaseOffset: number;
        regs: Uint32Array;
        device: unknown;
        stats: { guestTexturesUploaded: number };
        guestTextures: Map<string, { estBytes?: number; tiledSnapBytes?: number }>;
        getSampler: () => unknown;
        resolveTextureBindingUncached: (u8: Uint8Array, u32: Uint32Array, slot: number, dim: number, swap: number) => unknown;
      };
      const u8 = new Uint8Array(16384);
      const u32 = new Uint32Array(u8.buffer);
      exec.memBaseOffset = 0;
      exec.getSampler = () => ({});
      exec.device = { createTexture: () => ({ createView: () => ({}) }) };
      exec.regs.set([2 | (1 << 22), 4096 | 6, 31 | (1 << 13), 0, 0, 0], 0x4800);
      exec.resolveTextureBindingUncached(u8, u32, 0, 1, 1);
      expect(exec.stats.guestTexturesUploaded).toBe(1);
      const entry = [...exec.guestTextures.values()][0]!;
      expect(entry.estBytes).toBe(512);
      expect(entry.tiledSnapBytes).toBe(512);

      u8[4096 + 256] = 255;
      exec.resolveTextureBindingUncached(u8, u32, 0, 1, 2);
      expect(exec.stats.guestTexturesUploaded).toBe(2);

      exec.regs.set([2 | (1 << 22), 8192 | 6 | (1 << 11), 15 | (15 << 13), 0, 0, 1 << 11], 0x4806);
      exec.resolveTextureBindingUncached(u8, u32, 1, 1, 3);
      expect(exec.stats.guestTexturesUploaded).toBe(3);
    } finally {
      if (prevTexUsage === undefined) delete (globalThis as unknown as { GPUTextureUsage?: unknown }).GPUTextureUsage;
      else (globalThis as unknown as { GPUTextureUsage?: unknown }).GPUTextureUsage = prevTexUsage;
    }
  });

  it("A2: 64-bit non-linear SIMD hasher catches v[0]^=0x80000000 & v[16]^=0x80040000 on 100/100 pages AND ExactMemComparer catches every bit", () => {
    const mem = new WebAssembly.Memory({ initial: 4, maximum: 4, shared: true });
    const shadow = new WebAssembly.Memory({ initial: 4, maximum: 4 });
    const hasher = new ExactU32Hasher(mem);
    const cmp = new ExactMemComparer();
    expect(cmp.attach(mem, shadow)).toBe(true);
    expect(cmp.isWasmSimd).toBe(true);

    const page = new Uint32Array(mem.buffer, 0, 1024);
    const sPage = new Uint32Array(shadow.buffer, 0, 1024);
    const runs: number[] = [];
    for (let trial = 0; trial < 100; trial++) {
      for (let i = 0; i < 1024; i++) page[i] = Math.imul(trial * 1024 + i + 3, 0x9e3779b1) ^ (i * 17);
      sPage.set(page);
      const hashes = initExactPageHashes(hasher, page, 0, 1024);
      page[0] ^= 0x80000000;
      page[16] ^= 0x80040000;
      expect(diffExactDirtyPages(hasher, page, 0, 1024, hashes, runs)).toBe(1);
      expect(runs).toEqual([0, 1024]);
      expect(cmp.diffDirtyPages(page, 0, 1024, sPage, 0, runs)).toBe(1);
      expect(runs).toEqual([0, 1024]);
      expect(cmp.diffDirtyPages(page, 0, 1024, sPage, 0, runs)).toBe(0);
    }
  });

  it("A3: stageVertexBuffers binds newer narrower suffix snapshot instead of stale covering persistent block", () => {
    const exec = new WebGpuExecutor() as unknown as {
      memBaseOffset: number;
      regs: Uint32Array;
      vtxCacheBuf: unknown;
      prevSnapEndDws: Set<number>;
      uploadVtxSlice: (u32: Uint32Array, src: number, dst: number, len: number) => void;
      recordSnapOverride: (phys: number, bytes: number, cmdDw: number) => void;
      resolveSnapByteOff: (phys: number, bytes: number) => number;
      stageVertexBuffers: (u32: Uint32Array, slots: number[], swap: number, uni: Uint32Array, base: number) => unknown;
    };
    const w = new Uint32Array(1024);
    const gpu: number[] = [];
    const q = new Uint32Array(16);
    exec.memBaseOffset = 0;
    exec.vtxCacheBuf = {};
    exec.uploadVtxSlice = (a, i, d, n) => {
      for (let j = 0; j < n; j++) gpu[d + j] = a[i + j]!;
    };
    w.fill(11, 200, 216);
    w.fill(22, 300, 308);
    exec.prevSnapEndDws.add(1040);
    exec.recordSnapOverride(4096, 64, 200);
    exec.regs.set([4096 | 3, 64], 0x4800);
    exec.stageVertexBuffers(w, [0], 1, q, 0);
    expect(gpu[q[0]!]).toBe(11);

    exec.recordSnapOverride(4128, 32, 300);
    expect(w[exec.resolveSnapByteOff(4128, 32) >>> 2]).toBe(22);
    exec.regs.set([4128 | 3, 32], 0x4800);
    exec.stageVertexBuffers(w, [0], 1, q, 0);
    expect(gpu[q[0]!]).toBe(22);
  });

  it("A4: 16 overlapping suffix fetches of one 512 KiB snapshot AND oversized >4 MiB distinct snapshot draw never write OOB", () => {
    const prevGpuUsage = (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage;
    (globalThis as unknown as { GPUBufferUsage: Record<string, number> }).GPUBufferUsage = {
      STORAGE: 1,
      COPY_DST: 4,
    };
    try {
      const M = 1 << 20;
      const S = Array.from({ length: 16 }, (_, i) => i);
      const q = new Uint32Array(64);
      const writes: Array<{ bufSize: number; end: number }> = [];
      const exec = new WebGpuExecutor() as unknown as {
        memBaseOffset: number;
        regs: Uint32Array;
        vtxCacheBuf: { size: number };
        vtxPersistCapDwords: number;
        vtxCacheCapDwords: number;
        vtxSnapRingCursor: number;
        vtxSnapRingEnd: number;
        curFrameBuffers: Array<{ size: number }>;
        device: unknown;
        recordSnapOverride: (phys: number, bytes: number, cmdDw: number) => void;
        clearSnapOverrides: () => void;
        snapRangeSliceByKey: Map<number, unknown>;
        snapVtxSliceByKey: Map<number, unknown>;
        stageVertexBuffers: (u32: Uint32Array, slots: number[], swap: number, uni: Uint32Array, base: number) => { size: number };
      };
      exec.memBaseOffset = 0;
      exec.vtxCacheBuf = { size: 112 * M };
      exec.vtxPersistCapDwords = 25 * M;
      exec.vtxCacheCapDwords = 28 * M;
      exec.vtxSnapRingCursor = 27 * M;
      exec.vtxSnapRingEnd = 28 * M;
      exec.device = {
        createBuffer: (desc: { size: number }) => ({ size: desc.size }),
        queue: {
          writeBuffer: (buf: { size: number }, dst: number, _src: ArrayBuffer, _off: number, len: number) => {
            writes.push({ bufSize: buf.size, end: dst + len });
          },
        },
      };

      const guest = new Uint32Array(2 * M);
      exec.recordSnapOverride(4096, M / 2, 0);
      for (const i of S) exec.regs.set([(4096 + 4 * i) | 3, (M / 8 - i) * 4], 0x4800 + 2 * i);
      exec.stageVertexBuffers(guest, S, 2, q, 0);
      expect(writes.length).toBe(1);
      expect(writes.every((w) => w.end <= w.bufSize)).toBe(true);

      writes.length = 0;
      exec.clearSnapOverrides();
      exec.snapRangeSliceByKey.clear();
      exec.snapVtxSliceByKey.clear();
      const bigGuest = new Uint32Array(3 * M);
      for (const i of S) {
        const phys = 0x00100000 + i * 0x00100000;
        exec.recordSnapOverride(phys, M / 2, i * (M / 8));
        exec.regs.set([phys | 3, M / 2], 0x4800 + 2 * i);
      }
      const returnedBuf = exec.stageVertexBuffers(bigGuest, S, 3, q, 0);
      expect(returnedBuf.size).toBeGreaterThanOrEqual(8 * M);
      expect(writes.length).toBe(16);
      expect(writes.every((w) => w.end <= w.bufSize)).toBe(true);
      expect(exec.curFrameBuffers).toContain(returnedBuf);
    } finally {
      if (prevGpuUsage === undefined) delete (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage;
      else (globalThis as unknown as { GPUBufferUsage?: unknown }).GPUBufferUsage = prevGpuUsage;
    }
  });

  it("A8: executeFrame drains ParallelTexPrehasher in finally on Pass 2 exception AND real worker_threads match sync + bounded failure drain", async () => {
    const exec = new WebGpuExecutor() as unknown as {
      vtxCacheBuf: unknown;
      idxCacheBuf: unknown;
      texPrehasher: unknown;
      lastFramePrehashList: Array<{ physAddr: number; estBytes: number }>;
      walkCommandsPass2: () => void;
      executeFrame: (u8: Uint8Array, u32: Uint32Array, ptr: number, len: number, swap: number, cb?: () => void) => unknown;
    };
    const sab = new SharedArrayBuffer(65536);
    const events: string[] = [];
    exec.vtxCacheBuf = {};
    exec.idxCacheBuf = {};
    exec.texPrehasher = {
      sharedBuffer: sab,
      readyWorkers: 2,
      writeJob: () => true,
      beginFrame: () => {
        events.push("begin");
        return true;
      },
      endFrame: () => events.push("drain"),
    };
    exec.lastFramePrehashList = [{ physAddr: 4096, estBytes: 128 }];
    exec.walkCommandsPass2 = () => {
      throw new Error("synthetic pass2 failure");
    };
    const release = () => events.push("release");
    try {
      exec.executeFrame(new Uint8Array(sab), new Uint32Array(sab), 0, 0, 1, release);
    } catch {
    }
    release();
    expect(events).toEqual(["begin", "drain", "release"]);

    const mem = new WebAssembly.Memory({ initial: 4, maximum: 4, shared: true });
    const u8 = new Uint8Array(mem.buffer);
    const u32 = new Uint32Array(mem.buffer);
    for (let i = 0; i < u8.length; i++) u8[i] = (i * 53 + 17) & 0xff;
    const exact = new ExactU32Hasher(mem);
    const jobBuf = new SharedArrayBuffer((PREHASH_HEADER_I32 + 32 * PREHASH_SLOT_I32) * 4);
    const ctrlI32 = new Int32Array(jobBuf);
    const jobU32 = new Uint32Array(jobBuf);
    const wasmBytes = buildSimdHashWasm(true, 64, true);

    const bootstrap = `
      const { parentPort } = require("node:worker_threads");
      const self = { postMessage: (m) => parentPort.postMessage(m), onmessage: null };
      parentPort.on("message", (data) => { if (self.onmessage) self.onmessage({ data }); });
      ${buildTexPrehashWorkerSource()}
    `;
    const worker = new NodeWorker(bootstrap, { eval: true });
    try {
      await new Promise<void>((resolve, reject) => {
        worker.once("message", (m: { ok?: boolean; error?: string }) => (m && m.ok ? resolve() : reject(new Error(m?.error || "init fail"))));
        worker.postMessage({ wasmBytes, memory: mem, jobBuf });
      });
      const base = PREHASH_HEADER_I32;
      jobU32[base] = 4096;
      jobU32[base + 1] = 4096;
      jobU32[base + 2] = 12288;
      jobU32[base + 3] = 1024;
      ctrlI32[base + 4] = 0;
      Atomics.store(ctrlI32, PREHASH_CTRL_DONE_WORKERS, 0);
      Atomics.store(ctrlI32, PREHASH_CTRL_NEXT_JOB, 0);
      Atomics.store(ctrlI32, PREHASH_CTRL_JOB_COUNT, 1);
      Atomics.store(ctrlI32, PREHASH_CTRL_EPOCH, 1);
      Atomics.notify(ctrlI32, PREHASH_CTRL_EPOCH, 1);
      while (Atomics.load(ctrlI32, PREHASH_CTRL_DONE_WORKERS) < 1) {
        Atomics.wait(ctrlI32, PREHASH_CTRL_DONE_WORKERS, 0, 50);
      }
      expect(Atomics.load(ctrlI32, base + 4)).toBe(2);
      const refLoBase = exact.hashBytes(u8, 4096, 4096, u32);
      const refHiBase = exact.lastHi;
      const refLoMip = exact.hashBytes(u8, 12288, 1024, u32);
      const refHiMip = exact.lastHi;
      const refLo = (Math.imul(refLoBase, 31) ^ refLoMip) >>> 0;
      const refHi = (Math.imul(refHiBase, 37) ^ refHiMip) >>> 0;
      expect(jobU32[base + 5]).toBe(refLo);
      expect(jobU32[base + 6]).toBe(refHi);

      Atomics.store(ctrlI32, PREHASH_CTRL_EPOCH, -1);
      Atomics.notify(ctrlI32, PREHASH_CTRL_EPOCH, 1);
    } finally {
      await worker.terminate();
    }

    const pre = new ParallelTexPrehasher() as unknown as {
      i32: Int32Array;
      dispatchedWorkers: number;
      workers: Array<{ terminate: () => void }>;
      endFrame: (timeoutMs?: number) => void;
      hasFailed: boolean;
    };
    const failBuf = new SharedArrayBuffer(PREHASH_HEADER_I32 * 4);
    const failI32 = new Int32Array(failBuf);
    let terminated = 0;
    pre.i32 = failI32;
    pre.dispatchedWorkers = 1;
    pre.workers = [{ terminate: () => { terminated++; } }];
    Atomics.store(failI32, PREHASH_CTRL_FAILED, 1);
    pre.endFrame(50);
    expect(pre.hasFailed).toBe(true);
    expect(terminated).toBe(1);
  });

  it("A9: packTextureMeta0 strips kSigned only on genuine Xenos IEEE float guest formats, preserving signed fixed-point k_16", () => {
    expect(isGuestIeeeFloatFormat(24)).toBe(false);
    expect(isGuestIeeeFloatFormat(25)).toBe(false);
    expect(isGuestIeeeFloatFormat(26)).toBe(false);
    expect(isGuestIeeeFloatFormat(30)).toBe(true);
    expect(isGuestIeeeFloatFormat(31)).toBe(true);
    expect(isGuestIeeeFloatFormat(32)).toBe(true);
    expect(isGuestIeeeFloatFormat(36)).toBe(true);
    expect(isGuestIeeeFloatFormat(37)).toBe(true);
    expect(isGuestIeeeFloatFormat(38)).toBe(true);

    expect(packTextureMeta0(0x55, 0x688, 0, "r16float", 24) & 0xff).toBe(0x55);
    expect(packTextureMeta0(0x55, 0x688, 0, "rg16float", 25) & 0xff).toBe(0x55);
    expect(packTextureMeta0(0x55, 0x688, 0, "rgba16float", 26) & 0xff).toBe(0x55);
    expect(packTextureMeta0(0x55, 0x688, 0, "r32float", 36) & 0xff).toBe(0x00);
    expect(packTextureMeta0(0x55, 0x688, 0, "r16float", 30) & 0xff).toBe(0x00);
  });

  it("Xenos colorExpBias scales alpha on 8/16/32-bit RGBA formats and preserves alpha on 2_10_10_10", () => {
    expect(colorExpBiasAppliesToAlpha(0)).toBe(true);
    expect(colorExpBiasAppliesToAlpha(1)).toBe(true);
    expect(colorExpBiasAppliesToAlpha(5)).toBe(true);
    expect(colorExpBiasAppliesToAlpha(7)).toBe(true);
    expect(colorExpBiasAppliesToAlpha(2)).toBe(false);
    expect(colorExpBiasAppliesToAlpha(3)).toBe(false);
    expect(colorExpBiasAppliesToAlpha(10)).toBe(false);
    expect(colorExpBiasAppliesToAlpha(12)).toBe(false);

    const cf = packCfPair(...cfExec(2, 1, 1, 0), 0, 0);
    const alu = encodeAluMaxConst(0, true, 0, false);
    const ps = translateXenosShaderToWgsl(new Uint32Array([...cf, ...alu]), true, 1, 1);
    expect(ps.wgsl).toContain("vec4<f32>(oC0.rgb * u_sys.misc_f.y, oC0.a * u_sys.win_off.z)");
  });

  it("detects D3D9 kD24S8 depth-aliased color clears without misclassifying real depth clears", () => {
    expect(isDepthAliasedColorClearDraw(true, true, 0, 720, 720, 0xffff, true)).toBe(true);
    expect(isDepthAliasedColorClearDraw(true, true, 1, 0, 0, 0, true)).toBe(false);
    expect(isDepthAliasedColorClearDraw(true, true, 0, 1440, 720, 0xffff, true)).toBe(false);
    expect(isDepthAliasedColorClearDraw(false, true, 0, 720, 720, 0xffff, true)).toBe(false);
    expect(isDepthAliasedColorClearDraw(true, false, 0, 720, 720, 0xffff, true)).toBe(false);
  });

  it("getSampler honors Xenos mipMinLevel / mipMaxLevel and base-only mip filter clamps", () => {
    const created: Array<Record<string, unknown>> = [];
    const fakeExec = {
      samplersByCode: new Map<number, unknown>(),
      device: {
        createSampler(desc: Record<string, unknown>) {
          created.push(desc);
          return { desc };
        },
      },
    };
    const getSampler = (
      WebGpuExecutor.prototype as unknown as {
        getSampler(
          clampX: number,
          clampY: number,
          clampZ: number,
          magFilter: number,
          minFilter: number,
          mipFilter: number,
          aniso?: number,
          mipMinLevel?: number,
          mipMaxLevel?: number
        ): { desc: Record<string, unknown> };
      }
    ).getSampler;

    const sStream = getSampler.call(fakeExec, 0, 0, 0, 1, 1, 1, 0, 2, 9);
    expect(sStream.desc.lodMinClamp).toBe(2);
    expect(sStream.desc.lodMaxClamp).toBe(9);

    const sBase = getSampler.call(fakeExec, 0, 0, 0, 1, 1, 2, 0, 3, 10);
    expect(sBase.desc.lodMinClamp).toBe(3);
    expect(sBase.desc.lodMaxClamp).toBe(3);

    const sFull = getSampler.call(fakeExec, 0, 0, 0, 1, 1, 1, 0, 0, 9);
    expect(sFull).not.toBe(sStream);
    expect(sFull.desc.lodMinClamp).toBe(0);
    expect(created.length).toBe(3);
  });

  it("translateXenosShaderToWgsl detects CF kAlloc kMemory / eA memexport and normal shaders report usesMemexport=false", () => {
    const cfNormal = packCfPair(...cfExec(2, 1, 1, 0), 0, 0);
    const aluNormal = encodeAluMaxConst(62, true, 0, false);
    const normalRes = translateXenosShaderToWgsl(new Uint32Array([...cfNormal, ...aluNormal]), false);
    expect(normalRes.usesMemexport).toBe(false);
    expect(normalRes.hasUnsupportedOpcode).toBe(false);
    expect(normalRes.unsupportedOpcodes).toEqual([]);

    const cfMemexport = packCfPair(0, (12 << 12) | (3 << 9), ...cfExec(2, 1, 1, 0));
    const memRes = translateXenosShaderToWgsl(new Uint32Array([...cfMemexport, ...aluNormal]), false);
    expect(memRes.usesMemexport).toBe(true);
  });

  it("uses native rg8snorm for signed k_8_8, native f16 for k_16*_EXPAND, and 4 KiB tiled footprint alignment", () => {
    const rgUnsigned = getXenosTextureFormatInfo(10, true, 0x00);
    const rgSigned = getXenosTextureFormatInfo(10, true, 0x55);
    expect(rgUnsigned.webgpuFormat).toBe("rg8unorm");
    expect(rgSigned.webgpuFormat).toBe("rg8snorm");
    expect(packTextureMeta0(0x55, 0x688, 0, "rg8snorm", 10) & 0x0f).toBe(0x00);
    expect(packTextureMeta0(0x55, 0x688, 0, "rg8unorm", 10) & 0x0f).toBe(0x05);

    expect(getXenosTextureFormatInfo(27, true).needsSoftwareUnpack).toBe(false);
    expect(getXenosTextureFormatInfo(28, true).needsSoftwareUnpack).toBe(false);
    expect(getXenosTextureFormatInfo(29, true).needsSoftwareUnpack).toBe(false);
    expect(getXenosTextureFormatInfo(24, true).needsSoftwareUnpack).toBe(true);

    expect(computeGuestTexture2DFootprintBytes(16, 16, 32, true, getXenosTextureFormatInfo(2, true))).toBe(4096);
    expect(computeGuestTexture2DFootprintBytes(16, 16, 32, true, getXenosTextureFormatInfo(10, true))).toBe(4096);
  });

  it("encodePngRgba forces opaque alpha (255) on zero-alpha present captures while preserving RGB", async () => {
    const playPath = path.resolve(process.cwd(), "tools", "play.js");
    const playMod = (await import("file:///" + playPath.replace(/\\/g, "/"))) as {
      encodePngRgba(w: number, h: number, rgba: Buffer): Buffer;
    };
    const w = 4, h = 2;
    const rgba = Buffer.alloc(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4 + 0] = (i * 31) & 0xff;
      rgba[i * 4 + 1] = (i * 57 + 11) & 0xff;
      rgba[i * 4 + 2] = (i * 89 + 23) & 0xff;
      rgba[i * 4 + 3] = 0;
    }
    const png = playMod.encodePngRgba(w, h, rgba);
    expect(png.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))).toBe(true);
    let off = 8;
    const idat: Buffer[] = [];
    while (off + 12 <= png.length) {
      const len = png.readUInt32BE(off);
      const type = png.subarray(off + 4, off + 8).toString("ascii");
      if (type === "IDAT") idat.push(png.subarray(off + 8, off + 8 + len));
      off += 12 + len;
    }
    const raw = zlib.inflateSync(Buffer.concat(idat));
    const rowBytes = w * 4;
    for (let y = 0; y < h; y++) {
      const rowOff = y * (rowBytes + 1);
      expect(raw[rowOff]).toBe(0);
      for (let x = 0; x < w; x++) {
        const src = (y * w + x) * 4;
        const dst = rowOff + 1 + x * 4;
        expect(raw[dst + 0]).toBe(rgba[src + 0]);
        expect(raw[dst + 1]).toBe(rgba[src + 1]);
        expect(raw[dst + 2]).toBe(rgba[src + 2]);
        expect(raw[dst + 3]).toBe(255);
      }
    }
    expect(rgba[3]).toBe(0);
  });

  it("reserves audio capacity through a sustained backlog and restores express slots on drain", () => {
    const exec = new WebGpuExecutor();
    const x = exec as unknown as {
      compileCaps(): { baseCap: number; liveCap: number };
      pipeCompileQueue: unknown[];
      waitingForCold: boolean;
      lastFrameDrawCount: number;
    };
    const ring = new SharedArrayBuffer(64);
    const header = new Int32Array(ring);
    exec.attachAudioRing(ring, 0);
    x.lastFrameDrawCount = 1200;
    header[3] = 1;
    header[0] = 16384;
    x.pipeCompileQueue.length = 134;
    expect(x.compileCaps()).toEqual({ baseCap: 3, liveCap: 3 });
    x.waitingForCold = true;
    expect(x.compileCaps()).toEqual({ baseCap: 3, liveCap: 5 });
    header[0] = 12000;
    expect(x.compileCaps()).toEqual({ baseCap: 3, liveCap: 3 });
    header[0] = 4096;
    expect(x.compileCaps()).toEqual({ baseCap: 1, liveCap: 1 });
    x.waitingForCold = false;
    header[0] = 16384;
    x.pipeCompileQueue.length = 3;
    expect(x.compileCaps()).toEqual({ baseCap: 3, liveCap: 3 });
    header[0] = 4096;
    expect(x.compileCaps()).toEqual({ baseCap: 1, liveCap: 1 });
    x.pipeCompileQueue.length = 0;
    header[0] = 16384;
    expect(x.compileCaps()).toEqual({ baseCap: 4, liveCap: 7 });
  });

  it("compileCaps scales pipeline concurrency across audio-headroom tiers and caches texture/pipeline layouts", () => {
    const exec = new WebGpuExecutor() as unknown as {
      attachAudioRing(sab: SharedArrayBuffer, off: number): void;
      compileCaps(): { baseCap: number; liveCap: number };
      lastFrameDrawCount: number;
      frameNeedsPipelines: boolean;
      device: {
        createBindGroupLayout(d: unknown): object;
        createPipelineLayout(d: unknown): object;
      };
      getOrCreateTexBgl(entries: GPUBindGroupLayoutEntry[]): object;
      getOrCreatePipelineLayout(bgls: object[]): object;
    };
    const sab = new SharedArrayBuffer(64);
    const hdr = new Int32Array(sab, 0, 4);
    exec.attachAudioRing(sab, 0);
    exec.lastFrameDrawCount = 1200;

    Atomics.store(hdr, 3, 1);
    Atomics.store(hdr, 1, 0);
    Atomics.store(hdr, 0, 4096);
    expect(exec.compileCaps()).toEqual({ baseCap: 1, liveCap: 1 });

    Atomics.store(hdr, 0, 11000);
    expect(exec.compileCaps()).toEqual({ baseCap: 3, liveCap: 5 });

    Atomics.store(hdr, 0, 16384);
    expect(exec.compileCaps()).toEqual({ baseCap: 4, liveCap: 7 });

    exec.lastFrameDrawCount = 12;
    Atomics.store(hdr, 0, 13000);
    expect(exec.compileCaps()).toEqual({ baseCap: 6, liveCap: 8 });

    exec.lastFrameDrawCount = 1200;
    exec.frameNeedsPipelines = true;
    expect(exec.compileCaps()).toEqual({ baseCap: 3, liveCap: 8 });
    Atomics.store(hdr, 0, 4096);
    expect(exec.compileCaps()).toEqual({ baseCap: 1, liveCap: 1 });

    let bglCalls = 0;
    let plCalls = 0;
    exec.device = {
      createBindGroupLayout() { bglCalls++; return { id: bglCalls }; },
      createPipelineLayout() { plCalls++; return { id: plCalls }; },
    };
    const entriesA: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: 2, texture: { sampleType: "float", viewDimension: "2d" } },
      { binding: 1, visibility: 2, sampler: { type: "filtering" } },
    ];
    const entriesB: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: 2, texture: { sampleType: "float", viewDimension: "2d" } },
      { binding: 1, visibility: 2, sampler: { type: "filtering" } },
    ];
    const entriesCube: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: 2, texture: { sampleType: "float", viewDimension: "cube" } },
      { binding: 1, visibility: 2, sampler: { type: "filtering" } },
    ];
    const bgl1 = exec.getOrCreateTexBgl(entriesA);
    const bgl2 = exec.getOrCreateTexBgl(entriesB);
    const bgl3 = exec.getOrCreateTexBgl(entriesCube);
    expect(bgl2).toBe(bgl1);
    expect(bgl3).not.toBe(bgl1);
    expect(bglCalls).toBe(2);
    const g0 = {};
    expect(exec.getOrCreatePipelineLayout([g0, bgl1])).toBe(exec.getOrCreatePipelineLayout([g0, bgl2]));
    expect(exec.getOrCreatePipelineLayout([g0, bgl3])).not.toBe(exec.getOrCreatePipelineLayout([g0, bgl1]));
    expect(plCalls).toBe(2);
  });

  it("enforces physical page-size rounding (MEM_LARGE_PAGES/16MB), region-kind free guards, dynamic-region snapshots, and full-hash shader cache", () => {
    const kernSrc = fs.readFileSync(path.resolve(process.cwd(), "tools", "host", "src", "eh_kernel_core.cpp"), "utf8");
    const allocPhys = kernSrc.slice(kernSrc.indexOf("uint32_t EhMemoryManager::alloc_physical("), kernSrc.indexOf("bool EhMemoryManager::free_physical("));
    expect(allocPhys).toContain("0x40000000u");
    expect(allocPhys).toContain("0x20000000u");
    expect(allocPhys).toContain("page_size = 0x10000u");
    expect(allocPhys).toContain("align_up(std::max<uint32_t>(size, page_size), page_size)");
    expect(allocPhys).toContain("freelist_insert_coalesce(free_phys_");

    const freePhys = kernSrc.slice(kernSrc.indexOf("bool EhMemoryManager::free_physical("), kernSrc.indexOf("uint32_t EhMemoryManager::alloc_stack("));
    expect(freePhys).toContain("!it->second.is_physical");
    expect(freePhys).toContain("freelist_insert_coalesce(free_phys_, folded, sz)");

    const freeVirt = kernSrc.slice(kernSrc.indexOf("bool EhMemoryManager::free_virtual("), kernSrc.indexOf("uint32_t EhMemoryManager::alloc_physical("));
    expect(freeVirt).toContain("it->second.is_physical");

    const gpuSrc = fs.readFileSync(path.resolve(process.cwd(), "tools", "host", "src", "eh_gpu_frontend.cpp"), "utf8");
    expect(gpuSrc).toContain("kFirstSeenSnapCap = 128u * 1024u");
    expect(gpuSrc).toContain("mark_dyn_region_hot(");
    expect(gpuSrc).toContain("is_dyn_region_hot(");
    expect(gpuSrc).toContain("std::round(c * max_s)");
    expect(gpuSrc).toContain("std::round(c)");
    const onImLoad = gpuSrc.slice(gpuSrc.indexOf("void EhGpuFrontend::on_im_load("), gpuSrc.indexOf("void EhGpuFrontend::on_im_load_immediate("));
    expect(onImLoad).toContain("ce.hash == h");
    expect(onImLoad).toContain("1099511628211ull");
  });

  it("specializes PS Early-Z/param_gen and VS VTE modes while keeping VS xe_mul safety and PS native fma/mul", () => {
    const cf = packCfPair(...cfExec(2, 1, 1, 0), 0, 0);
    const mulW0 = (0 & 0x3f) | (1 << 15) | (0xf << 16) | (50 << 26);
    const mulW1 = 0;
    const mulW2 = (1 << 31) | (1 << 30) | (1 << 24);
    const ucode = new Uint32Array([...cf, mulW0 >>> 0, mulW1 >>> 0, mulW2 >>> 0]);

    const psNoDiscard = translateXenosShaderToWgsl(ucode, true, 1, 1, false, {
      enableAlphaTest: false,
      paramGenPos: -1,
    });
    expect(psNoDiscard.wgsl).not.toContain("discard;");
    expect(psNoDiscard.wgsl).not.toContain("switch (pg_pos)");
    expect(psNoDiscard.wgsl).not.toContain("frontFacing");
    expect(psNoDiscard.wgsl).not.toContain("fragPos");
    expect(psNoDiscard.wgsl).not.toContain("fn xe_mul(");

    const psDirectPg = translateXenosShaderToWgsl(ucode, true, 1, 1, false, {
      enableAlphaTest: true,
      paramGenPos: 3,
    });
    expect(psDirectPg.wgsl).toContain("discard;");
    expect(psDirectPg.wgsl).not.toContain("switch (pg_pos)");
    expect(psDirectPg.wgsl).toContain("r[3] = vec4<f32>(");

    const vsClip = translateXenosShaderToWgsl(ucode, false, 1, 1, false, { vteMode: "clip" });
    expect(vsClip.wgsl).not.toContain("vtx_xy_fmt");
    expect(vsClip.wgsl).toContain("fn xe_mul(");

    const vsScreen = translateXenosShaderToWgsl(ucode, false, 1, 1, false, { vteMode: "screen" });
    expect(vsScreen.wgsl).toContain("vtx_xy_fmt");
    expect(vsScreen.wgsl).not.toContain("oPos.x * sx");
  });

  it("decodes k_16_16_16_16 unorm->f16 via LUT bit-identically, reuses scratch safely, and untiles 4/8/16B blocks exactly", () => {
    const info16 = getXenosTextureFormatInfo(26, true, 0);
    const src = new Uint8Array(4 * 1 * 8);
    const dv = new DataView(src.buffer);
    const samples = [0, 1, 128, 32767, 32768, 49152, 65534, 65535];
    for (let i = 0; i < 16; i++) dv.setUint16(i * 2, samples[i % samples.length]!, true);
    const fresh = decodeGuestTextureSlice2D(src, 0, 4, 1, 4, false, 26, 0, info16, 0);
    const scratch = { raw: new Uint8Array(0), out: new Uint8Array(0) };
    const reused = decodeGuestTextureSlice2D(src, 0, 4, 1, 4, false, 26, 0, info16, 0, scratch);
    expect(Array.from(reused.data)).toEqual(Array.from(fresh.data));
    const out16 = new Uint16Array(fresh.data.buffer, fresh.data.byteOffset, 16);
    expect(out16[0]).toBe(0x0000);
    expect(out16[7]).toBe(0x3c00);

    for (const bpbLog2 of [2, 3, 4]) {
      const bpb = 1 << bpbLog2;
      const bxN = 36, byN = 35, pitch = 64;
      const mem = new Uint8Array(64 * 64 * bpb);
      for (let i = 0; i < mem.length; i++) mem[i] = (i * 131 + 17) & 0xff;
      const fastOut = new Uint8Array(bxN * byN * bpb);
      expect(untileBlocks2DFast(mem, 0, bxN, byN, pitch, bpbLog2, fastOut)).toBe(true);
      const refOut = new Uint8Array(bxN * byN * bpb);
      for (let by = 0; by < byN; by++) {
        for (let bx = 0; bx < bxN; bx++) {
          const s = getTiledOffset2D(bx, by, pitch, bpbLog2);
          const d = (by * bxN + bx) * bpb;
          for (let k = 0; k < bpb; k++) refOut[d + k] = mem[s + k]!;
        }
      }
      expect(Buffer.compare(Buffer.from(fastOut), Buffer.from(refOut))).toBe(0);
    }
  });

  it("lazily admits warmPipelines without upfront module storm and indexes OP_MEM_SNAP by 64 KiB page bucket", async () => {
    const exec = new WebGpuExecutor();
    let modCalls = 0;
    const resolvers: Array<() => void> = [];
    Object.assign(exec, {
      drawG0Bgl: {},
      compileCaps: () => ({ baseCap: 2, liveCap: 2 }),
      device: {
        createShaderModule: () => { modCalls++; return { getCompilationInfo: async () => ({ messages: [] }) }; },
        createPipelineLayout: () => ({}),
        createRenderPipelineAsync: () => new Promise<object>(r => { resolvers.push(() => r({})); }),
      },
    });
    const shaders: Record<string, string> = {};
    const recipes: PipeRecipe[] = [];
    for (let i = 0; i < 60; i++) {
      const h = `s${i}`;
      shaders[h] = `// synthetic ${i}`;
      recipes.push({
        key: `lazy-${i}`, vs: h, ps: null,
        primitive: { topology: "triangle-list" }, targets: null,
        depthStencil: null, multisample: null, g1: null, g2: null,
      });
    }
    expect(exec.warmPipelines(recipes, shaders)).toBe(60);
    expect(modCalls).toBe(2);
    exec.refreshQueueGauges();
    expect(exec.stats.pipeQueueLen).toBe(58);
    expect(exec.stats.pipeInFlight).toBe(2);

    const priv = exec as unknown as {
      recordSnapOverride(phys: number, bytes: number, cmdDw: number): void;
      resolveSnapRange(phys: number, bytes: number): { cmdByte: number; rangeCmdByte: number; rangeBytes: number } | null;
      clearSnapOverrides(): void;
    };
    priv.recordSnapOverride(0x0010_0000, 0x0002_0000, 100);
    priv.recordSnapOverride(0x0010_4000, 0x0000_2000, 500);
    expect(priv.resolveSnapRange(0x0010_4100, 0x100)?.cmdByte).toBe(500 * 4 + 0x100);
    expect(priv.resolveSnapRange(0x0011_1000, 0x100)?.cmdByte).toBe(100 * 4 + 0x11000);
    expect(priv.resolveSnapRange(0x0020_0000, 0x100)).toBeNull();
    priv.clearSnapOverrides();
    expect(priv.resolveSnapRange(0x0010_4100, 0x100)).toBeNull();
  });

  it("verifies host C++ CS/TLS fast paths, 64B-aligned watch slots, and wakeable short sleeps", () => {
    const hdr = fs.readFileSync(path.resolve(process.cwd(), "tools", "host", "include", "eh_kernel.hpp"), "utf8");
    expect(hdr).toContain("struct alignas(64) EhThreadWatch");
    expect(hdr).toContain("kFastTlsSlots = 128u");
    expect(hdr).toContain("g_st32_nodirty");
    const core = fs.readFileSync(path.resolve(process.cwd(), "tools", "host", "src", "eh_kernel_core.cpp"), "utf8");
    expect(core).toContain("struct alignas(64) EhCsEntry");
    expect(core).toContain("recent[256]");
    expect(core).toContain("else if (d == 0)");
    const thr = fs.readFileSync(path.resolve(process.cwd(), "tools", "host", "src", "eh_kernel_threads.cpp"), "utf8");
    expect(thr).toContain("wait_us >= 500ull && wait_us <= 5000ull");
    expect(thr).toContain("tl.tls_fast[slot]");
    const vid = fs.readFileSync(path.resolve(process.cwd(), "tools", "host", "src", "eh_kernel_io_video_audio.cpp"), "utf8");
    expect(vid).toContain("emscripten_futex_wait(&eh::g_short_sleep_tick");
  });

  it.each(["ready", "pending", "failed"] as const)(
    "counts a %s warm pipeline once at first use across repeated draws and frames",
    async (state) => {
      const words = pipelineOrderFrame();
      const bytes = new Uint8Array(words.buffer);
      function makeExecutor(compile: (desc: GPURenderPipelineDescriptor) => Promise<object>) {
        const exec = new WebGpuExecutor();
        exec.pipeWaitBudgetMs = 0;
        Object.assign(exec, {
          vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
          getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
          device: {
            createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
            createPipelineLayout: () => ({}),
            createRenderPipelineAsync: compile,
          },
          encodeAndSubmitFrame: () => { exec.stats.framesPresented++; },
          onLog: () => {},
        });
        return exec;
      }

      const recorder = makeExecutor(async () => ({}));
      const recipes: PipeRecipe[] = [];
      const shaders: Record<string, string> = {};
      recorder.pipeRecipeSink = (recipe, sources) => {
        if (recipe.primitive?.topology === "triangle-list") recipes.push(recipe);
        Object.assign(shaders, sources);
      };
      await recorder.executeFrame(bytes, words, 0, words.length, 1);
      expect(recipes).toHaveLength(1);

      let release!: (pipeline: object) => void;
      const triangle = new Promise<object>((resolve, reject) => {
        release = resolve;
        if (state === "ready") resolve({});
        if (state === "failed") reject(new Error("synthetic compile failure"));
      });
      const exec = makeExecutor(desc =>
        desc.primitive?.topology === "triangle-list" ? triangle : Promise.resolve({}));
      expect(exec.warmPipelines(recipes, shaders)).toBe(1);
      await Promise.resolve();
      expect(exec.stats).toMatchObject({
        pipeWarmHits: 0, pipeCompiled: Number(state === "ready"), pipelineErrors: Number(state === "failed"),
      });
      const expected = {
        pipeWarmHits: 1,
        pipeWarmReadyAtFirstUse: Number(state === "ready"),
        pipeWarmPendingAtFirstUse: Number(state === "pending"),
        pipeWarmFailedAtFirstUse: Number(state === "failed"),
      };
      const first = exec.executeFrame(bytes, words, 0, words.length, 1);
      expect(exec.stats).toMatchObject(expected);
      if (state === "pending") release({});
      await first;
      await exec.executeFrame(bytes, words, 0, words.length, 2);
      expect(exec.stats).toMatchObject({
        ...expected, framesPresented: 2, pipelinesCreated: 1, pipeCompiled: state === "failed" ? 1 : 2,
      });
    },
  );

  it("promotes deferred warmPipelines in O(1) on live draw hit with zero fake misses or duplicate recipe sink posts", async () => {
    const firstExec = new WebGpuExecutor();
    let capturedRecipe: PipeRecipe | null = null;
    let capturedShaders: Record<string, string> = {};
    Object.assign(firstExec, {
      vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
      getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
      device: {
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createPipelineLayout: () => ({}),
        createRenderPipelineAsync: async () => ({}),
      },
      encodeAndSubmitFrame: () => {},
    });
    firstExec.pipeRecipeSink = (r, sh) => {
      if (!capturedRecipe) capturedRecipe = r;
      Object.assign(capturedShaders, sh);
    };
    const words = pipelineOrderFrame();
    const bytes = new Uint8Array(words.buffer);
    await firstExec.executeFrame(bytes, words, 0, words.length, 1);
    expect(capturedRecipe).not.toBeNull();

    const exec = new WebGpuExecutor();
    let modCalls = 0;
    let sinkCalls = 0;
    const compiles: Array<() => void> = [];
    Object.assign(exec, {
      vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
      compileCaps: () => ({ baseCap: 1, liveCap: 2 }),
      getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
      device: {
        createShaderModule: () => { modCalls++; return { getCompilationInfo: async () => ({ messages: [] }) }; },
        createPipelineLayout: () => ({}),
        createRenderPipelineAsync: () => new Promise<object>((r) => { compiles.push(() => r({})); }),
      },
      encodeAndSubmitFrame: () => {},
    });
    exec.pipeRecipeSink = () => { sinkCalls++; };
    const shaders: Record<string, string> = { ...capturedShaders };
    const recipes: PipeRecipe[] = [];
    for (let i = 0; i < 40; i++) {
      const h = `bg_${i}`;
      shaders[h] = `// bg ${i}`;
      recipes.push({
        key: `bg-key-${i}`, vs: h, ps: null,
        primitive: { topology: "point-list" }, targets: null,
        depthStencil: null, multisample: null, g1: null, g2: null,
      });
    }
    recipes.push(capturedRecipe!);
    expect(exec.warmPipelines(recipes, shaders)).toBe(41);
    expect(modCalls).toBe(1);

    const frameP = exec.executeFrame(bytes, words, 0, words.length, 1);
    expect(exec.stats.pipeWarmHits).toBe(1);
    expect(exec.stats.pipeWarmPendingAtFirstUse).toBe(1);
    expect(exec.stats.pipeWarmReadyAtFirstUse).toBe(0);
    expect(exec.stats.pipeWarmFailedAtFirstUse).toBe(0);
    expect(exec.stats.pipelinesCreated).toBe(1);
    expect(sinkCalls).toBe(1);
    while (compiles.length > 0) {
      const fn = compiles.shift()!;
      fn();
      await new Promise((r) => setTimeout(r, 0));
    }
    await frameP;
    exec.refreshQueueGauges();
    expect(exec.stats.pipeQueueLen).toBe(0);
    expect(exec.stats.pipeCompiled).toBe(42);
  });

  it("throttles Bink intro background warming and restricts slow compilers to 1 active live compile", async () => {
    const exec = new WebGpuExecutor();
    const x = exec as unknown as {
      curSwapIdx: number;
      lastFrameDrawCount: number;
      pipeSlowCompiler: boolean;
      compileCaps(): { baseCap: number; liveCap: number };
    };
    x.curSwapIdx = 120;
    x.lastFrameDrawCount = 2;
    expect(x.compileCaps()).toEqual({ baseCap: 2, liveCap: 4 });
    x.curSwapIdx = 400;
    x.lastFrameDrawCount = 380;
    expect(x.compileCaps()).toEqual({ baseCap: 4, liveCap: 7 });

    const execSlow = new WebGpuExecutor();
    execSlow.pipeWaitBudgetMs = 1;
    const jobs: Array<{ topo: string; finish: () => void }> = [];
    Object.assign(execSlow, {
      vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
      pipeSlowCompiler: true,
      getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
      device: {
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createPipelineLayout: () => ({}),
        createRenderPipelineAsync: (d: GPURenderPipelineDescriptor) =>
          new Promise<object>((r) => { jobs.push({ topo: d.primitive!.topology!, finish: () => r({}) }); }),
      },
      encodeAndSubmitFrame: () => {},
    });
    execSlow.warmPipelines([warmRecipe("w0"), warmRecipe("w1")], { v: "// w" });
    expect(jobs.map((j) => j.topo)).toEqual(["point-list"]);
    const words = pipelineOrderFrame();
    await execSlow.executeFrame(new Uint8Array(words.buffer), words, 0, words.length, 1);
    expect(jobs).toHaveLength(2);
    jobs[0]!.finish();
    await new Promise((r) => setTimeout(r, 0));
    expect(jobs).toHaveLength(2);
    jobs[1]!.finish();
    await new Promise((r) => setTimeout(r, 0));
    expect(jobs).toHaveLength(3);
    expect(jobs[2]!.topo).not.toBe("point-list");
    jobs[2]!.finish();
    await new Promise((r) => setTimeout(r, 0));
    expect(jobs).toHaveLength(4);
    expect(jobs[3]!.topo).toBe("point-list");
    jobs[3]!.finish();
    await new Promise((r) => setTimeout(r, 0));
  });

  it("deduplicates PipeCache recipes on add/load and confines dedicated play profile inside build/", async () => {
    const { PipeCache } = await import("../../tools/pipecache.js");
    const { buildDedicatedBrowserArgs } = await import("../../tools/play.js");
    const tmpRoot = assertInsideBuild(process.cwd(), path.join(process.cwd(), "build", ".tmp", `pipecache-unit-${process.pid}-${Date.now()}`));
    const fakeBundle = path.join(tmpRoot, "worker.js");
    try {
      fs.mkdirSync(path.join(tmpRoot, "build"), { recursive: true });
      fs.writeFileSync(fakeBundle, "// bundle v1");
      const cache = new PipeCache(tmpRoot, fakeBundle);
      const h1 = "0123456789abcdef";
      const r1 = { key: "k1", vs: h1, ps: null, firstSwap: 10 };
      const r2 = { key: "k2", vs: h1, ps: null, firstSwap: 5 };
      expect(cache.add({ recipes: [r1, r1, r2], shaders: { [h1]: "// wgsl" } })).toBe(2);
      expect(cache.add({ recipes: [r1, r2], shaders: {} })).toBe(0);
      const rawLines = fs.readFileSync(cache.recipesPath, "utf8").trim().split("\n");
      expect(rawLines).toHaveLength(2);
      const hPending = "fedcba9876543210";
      const rPending = { key: "k3-pending", vs: hPending, ps: null, firstSwap: 20 };
      fs.appendFileSync(cache.recipesPath, JSON.stringify(r1) + "\n" + JSON.stringify(rPending) + "\n");
      const loaded = cache.load();
      expect(loaded.recipes.map((r: { key: string }) => r.key)).toEqual(["k2", "k1"]);
      expect(fs.readFileSync(cache.recipesPath, "utf8").trim().split("\n")).toHaveLength(3);
      cache.add({ recipes: [], shaders: { [hPending]: "// arrived wgsl" } });
      expect(cache.load().recipes.map((r: { key: string }) => r.key)).toEqual(["k2", "k1", "k3-pending"]);

      const safeProf = path.join(process.cwd(), "build", "session", "edge-profile");
      const args = buildDedicatedBrowserArgs("http://127.0.0.1:4174", safeProf);
      expect(args).toContain(`--user-data-dir=${path.resolve(safeProf)}`);
      expect(args).toContain("--app=http://127.0.0.1:4174");
      expect(() => buildDedicatedBrowserArgs("http://127.0.0.1:4174", path.join(process.cwd(), "..", "outside"))).toThrow();
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it("keeps post-3D streaming flashes and bounded live waits within audio-safe compileCaps (no 8-lane starvation)", async () => {
    const exec = new WebGpuExecutor();
    const sab = new SharedArrayBuffer(64);
    const hdr = new Int32Array(sab, 0, 4);
    exec.attachAudioRing(sab, 0);
    Atomics.store(hdr, 3, 1);
    Atomics.store(hdr, 1, 0);
    Atomics.store(hdr, 0, 12288);

    const x = exec as unknown as {
      traced3d: boolean;
      curSwapIdx: number;
      lastFrameDrawCount: number;
      compileCaps(): { baseCap: number; liveCap: number };
    };
    x.curSwapIdx = 5000;
    x.lastFrameDrawCount = 12;
    x.traced3d = false;
    expect(x.compileCaps()).toEqual({ baseCap: 6, liveCap: 8 });
    x.traced3d = true;
    expect(x.compileCaps()).toEqual({ baseCap: 3, liveCap: 5 });

    const jobs: Array<{ topo: string; finish: () => void }> = [];
    Object.assign(exec, {
      vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
      getOrCreateDepthSurface: () => ({ key: 1, width: 64, height: 64 }),
      device: {
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createPipelineLayout: () => ({}),
        createRenderPipelineAsync: (d: GPURenderPipelineDescriptor) =>
          new Promise<object>((r) => { jobs.push({ topo: d.primitive!.topology!, finish: () => r({}) }); }),
      },
      encodeAndSubmitFrame: () => {},
    });
    exec.pipeWaitBudgetMs = 20;
    exec.warmPipelines(Array.from({ length: 20 }, (_, i) => warmRecipe(`bg${i}`)), { v: "synthetic" });
    expect(jobs).toHaveLength(3);
    const words = pipelineOrderFrame();
    const frameP = exec.executeFrame(new Uint8Array(words.buffer), words, 0, words.length, 5001);
    expect(jobs).toHaveLength(5);
    expect(jobs.slice(3).map((j) => j.topo)).toEqual(["triangle-list", "line-list"]);
    for (const j of jobs) j.finish();
    await frameP;
  });

  it("replicates face 0 instead of reading adjacent VRAM when a 2D texture (dataDim !== 3) is bound to tfetchCube", () => {
    const info = getXenosTextureFormatInfo(18, true);
    const w = 256;
    const h = 256;
    const face2dBytes = computeGuestTexture2DFootprintBytes(w, h, w, true, info);
    expect(face2dBytes).toBe(32768);
    expect(computeGuestTextureCubeFootprintBytes(w, h, w, true, info, 1)).toBe(32768);
    expect(computeGuestTextureCubeFootprintBytes(w, h, w, true, info, 6)).toBe(32768 * 6);

    const mem = new Uint8Array(face2dBytes * 6);
    mem.fill(0x11, 0, face2dBytes);
    mem.fill(0xcc, face2dBytes);

    const dec1 = decodeGuestTextureCube(mem, 0, w, h, w, true, 18, 0, info, 0, 1);
    expect(dec1.depthOrLayers).toBe(6);
    const faceOutBytes = dec1.bytesPerRow * dec1.rowsPerImage;
    const slice0 = dec1.data.subarray(0, faceOutBytes);
    expect(slice0.every((b) => b === 0x11)).toBe(true);
    for (let f = 1; f < 6; f++) {
      expect(dec1.data.subarray(f * faceOutBytes, (f + 1) * faceOutBytes)).toEqual(slice0);
    }

    const dec6 = decodeGuestTextureCube(mem, 0, w, h, w, true, 18, 0, info, 0, 6);
    expect(dec6.data.subarray(0, faceOutBytes).every((b) => b === 0x11)).toBe(true);
    for (let f = 1; f < 6; f++) {
      expect(dec6.data.subarray(f * faceOutBytes, (f + 1) * faceOutBytes).every((b) => b === 0xcc)).toBe(true);
    }

    const uploads: Array<{ bytes: Uint8Array; depth: number }> = [];
    const exec = new WebGpuExecutor();
    Object.assign(exec, {
      hasBc: true,
      memBaseOffset: 0,
      device: {
        createSampler: () => ({}),
        createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
        queue: {
          writeTexture: (
            _dst: unknown,
            buf: ArrayBuffer,
            layout: { offset?: number },
            size: [number, number, number]
          ) => {
            uploads.push({ bytes: new Uint8Array(buf, layout.offset ?? 0).slice(), depth: size[2] });
          },
        },
      },
    });
    const exPriv = exec as unknown as {
      regs: Uint32Array;
      resolveTextureBindingUncached(
        u8: Uint8Array,
        u32: Uint32Array,
        slot: number,
        dim: number,
        swapIdx: number
      ): unknown;
    };
    const slot = 4;
    const base = 0x4800 + slot * 6;
    const d0 = (2 | ((w >> 5) << 22) | (1 << 31)) >>> 0;
    const d1 = (18 | (0 << 12)) >>> 0;
    const d2 = ((w - 1) | ((h - 1) << 13)) >>> 0;
    const d3 = (0x688 << 1) >>> 0;
    const u32 = new Uint32Array(mem.buffer);

    const prevUsage = (globalThis as Record<string, unknown>).GPUTextureUsage;
    (globalThis as Record<string, unknown>).GPUTextureUsage = { TEXTURE_BINDING: 0x04, COPY_DST: 0x02 };
    try {
      exPriv.regs[base] = d0;
      exPriv.regs[base + 1] = d1;
      exPriv.regs[base + 2] = d2;
      exPriv.regs[base + 3] = d3;
      exPriv.regs[base + 4] = 0;
      exPriv.regs[base + 5] = (1 << 9) >>> 0;
      exPriv.resolveTextureBindingUncached(mem, u32, slot, 3, 1);
      expect(uploads).toHaveLength(1);
      expect(uploads[0]!.depth).toBe(6);
      expect(uploads[0]!.bytes.every((b) => b === 0x11)).toBe(true);

      mem.fill(0x55, face2dBytes * 2, face2dBytes * 3);
      exPriv.resolveTextureBindingUncached(mem, u32, slot, 3, 2);
      expect(uploads).toHaveLength(1);

      exPriv.regs[base + 5] = (3 << 9) >>> 0;
      exPriv.resolveTextureBindingUncached(mem, u32, slot, 3, 3);
      expect(uploads).toHaveLength(2);
      expect(uploads[1]!.bytes.subarray(0, faceOutBytes).every((b) => b === 0x11)).toBe(true);
      expect(uploads[1]!.bytes.subarray(faceOutBytes * 2, faceOutBytes * 3).every((b) => b === 0x55)).toBe(true);
    } finally {
      if (prevUsage === undefined) delete (globalThis as Record<string, unknown>).GPUTextureUsage;
      else (globalThis as Record<string, unknown>).GPUTextureUsage = prevUsage;
    }
  });
});
