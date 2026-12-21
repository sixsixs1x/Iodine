import { describe, expect, it, vi } from "vitest";
import { WebGpuExecutor } from "../../src/web-runtime/webgpu-executor";
import { createInterpreter, decodeProgram, seedStages } from "../../src/web-runtime/xenos-interpreter";
import { HybridPromotion, frameCadencePressure, promotionPressure, beginValidatedState, validatedAsyncState, validatedState } from "../../src/web-runtime/hybrid-promotion";
import { interpreterBody } from "../../src/web-runtime/xenos-interpreter-wgsl";
import { translateXenosShaderToWgsl, type ReplayInterpreter } from "../../src/web-runtime/xenos-wgsl";

const input = {
  isPixel: false, interpCount: 1, writesDepth: false,
  ucode: new Uint32Array(3), usedVertexSlots: [], textureBindings: [], cfs: [],
};
const interpreter: ReplayInterpreter = {
  buffer: {} as GPUBuffer,
  prepare(request) {
    const { bindings, extended } = decodeProgram(request);
    return { offset: 7, lanes: 10, bindings, body: interpreterBody(request.isPixel, request.writesDepth, extended) };
  },
};

describe("replay interpreter", () => {
  it("waits for the oldest of two submissions without waiting for the newer frame", () => {
    const exec = new WebGpuExecutor();
    const { submittedFrames } = exec as unknown as { submittedFrames: Set<Promise<void>> };
    const first = Promise.resolve(), second = Promise.resolve();
    submittedFrames.add(first);
    expect(exec.waitForFrameSlot()).toBeUndefined();
    submittedFrames.add(second);
    expect(exec.waitForFrameSlot()).toBe(first);
    submittedFrames.delete(first);
    expect(exec.waitForFrameSlot()).toBeUndefined();
  });

  it("links both extended vertex shapes and admits depth rectangles only after preparation", () => {
    const stages = seedStages(interpreter, true);
    expect(stages.vertices).toHaveLength(4);
    for (const v of stages.vertices.slice(2)) {
      expect(v.wgsl).toContain("clauses>2048u");
      expect(v.wgsl).not.toContain("discard;");
    }
    const exec = new WebGpuExecutor();
    exec.enableHybrid();
    const state = exec as unknown as {
      seededVertices: object[]; seededFragments: object[]; depthRectReady: boolean;
      canShareStages(v: object, p: object, rect: boolean, n: number, mrt: number, depth: boolean, f: number): boolean;
    };
    state.seededVertices = stages.vertices;
    state.seededFragments = stages.fragments;
    const vs = { interpreted: {}, extended: true };
    const ps = { interpreted: {}, baseAnalysis: { writesDepth: true } };
    expect(state.canShareStages(vs, ps, true, 1, 0, false, 1)).toBe(false);
    state.depthRectReady = true;
    expect(state.canShareStages(vs, ps, true, 1, 0, false, 1)).toBe(true);
    state.seededVertices.pop();
    expect(state.canShareStages(vs, ps, true, 1, 0, false, 1)).toBe(false);
    expect(state.canShareStages(vs, ps, false, 1, 0, false, 1)).toBe(true);
  });

  it("routes additional arithmetic and kill instructions through the extended stages", () => {
    const extended = (v: number, scalar: number) => decodeProgram({ ...input,
      cfs: [{ opcode: 2, d0: 4096, d1: 0 }], ucode: new Uint32Array([scalar << 26, 0, v << 24]) }).extended;
    for (const v of [24, 26, 27, 28, 29]) expect(extended(v, 50)).toBe(true);
    for (const op of [4, 7, 15, 18, 20, 21, 24, 26, 35, 36, 37, 38, 39]) expect(extended(0, op)).toBe(true);
    expect(extended(0, 50)).toBe(false);
  });

  it("splits pre-frame time at publication and clips work outside the completion interval", () => {
    const h = new HybridPromotion();
    h.completion(2, 100, 700, 708, 710, 714, 720, 693);
    h.completion(3, 720, 1300, 1308, 1310, 1314, 1320, 690);
    h.completion(4, 1320, 1900, 1908, 1910, 1914, 1920, 1900.001);
    h.completion(5, 1920, 2500, 2508, 2510, 2514, 2520);
    const gaps = h.stats.recentLongGaps;
    expect(gaps[0]).toMatchObject({ beforeFrameMs: 600, beforePublishMs: 593, dispatchMs: 7 });
    expect(gaps[1]).toMatchObject({ beforePublishMs: 0, dispatchMs: 580 });
    expect(gaps[2]).toMatchObject({ beforePublishMs: 580, dispatchMs: 0 });
    expect(gaps[3].dispatchMs).toBeUndefined();
  });

  it("partitions gaps without double counting overlapping work or the first completion", () => {
    const h = new HybridPromotion();
    h.completion(1, 0, 100, 200, 300, 400, 1000);
    h.completion(2, 1000, 1600, 1610, 1650, 1670, 1700);
    expect(h.stats.worstGap).toEqual({ swap: 2, ms: 700, beforeFrameMs: 600, readMs: 10,
      waitAndUploadMs: 40, encodeMs: 20, submittedMs: 30 });
    h.completion(3, 1700, 1550, 1590, 1600, 1650, 2300);
    expect(h.stats.recentLongGaps[1]).toEqual({ swap: 3, ms: 600, beforeFrameMs: 0, readMs: 0,
      waitAndUploadMs: 0, encodeMs: 0, submittedMs: 600 });
    expect(h.stats.longGapCount).toBe(2);
    expect(h.stats.worstGap.swap).toBe(2);
  });

  it("specializes depth-exporting rectangles and requires the actual shared stage modules", () => {
    const exec = new WebGpuExecutor();
    exec.enableHybrid();
    const state = exec as unknown as {
      seededVertices: object[]; seededFragments: object[];
      canShareStages(v: object, p: object, rect: boolean, n: number, mrt: number, depth: boolean, f: number): boolean;
    };
    state.seededVertices = [{}, {}];
    state.seededFragments = [{}, {}, {}];
    const vs = { interpreted: {} };
    const depth = { interpreted: {}, baseAnalysis: { writesDepth: true } };
    const color = { interpreted: {}, baseAnalysis: { writesDepth: false } };
    expect(state.canShareStages(vs, depth, true, 1, 0, false, 1)).toBe(false);
    expect(state.canShareStages(vs, depth, false, 1, 0, false, 1)).toBe(true);
    expect(state.canShareStages(vs, depth, true, 1, 0, true, 1)).toBe(true);
    expect(state.canShareStages(vs, color, true, 1, 1, false, 2)).toBe(true);
    expect(state.canShareStages(vs, { ...color, extended: true }, true, 1, 1, false, 3)).toBe(false);
    state.seededVertices.pop();
    expect(state.canShareStages(vs, color, true, 1, 1, false, 2)).toBe(false);
  });

  it("recovers the next frame after a partial upload throws", async () => {
    const exec = new WebGpuExecutor();
    exec.enableHybrid();
    const state = exec as unknown as {
      demandPending: Set<Promise<void>>; deferredDecodes: object[]; deferredRawCursor: number;
      addGuestTexture(entry: object): void; guestTextures: Map<string, object>;
      guestTexturesByPhys: Map<number, object[]>; frameWaitingLive: boolean; waitingForCold: boolean;
    };
    const submit = vi.fn();
    const uploads: number[] = [];
    Object.assign(exec, {
      vtxCacheBuf: {}, idxCacheBuf: {}, encodeAndSubmitFrame: submit,
      uploadMipChain(job: { id: number }) {
        uploads.push(job.id);
        if (job.id === 2) throw new Error("partial upload");
      },
    });
    const frame = (id: number, jobs: number[]) => exec.executeFrame(
      new Uint8Array(), new Uint32Array(), 0, 0, id, () => {
        state.demandPending.add(Promise.resolve());
        for (const n of jobs) {
          const tex = {};
          state.addGuestTexture({ key: String(n), tex, view: {}, physAddr: n, vramBytes: 4 });
          state.deferredDecodes.push({ id: n, tex, mipLevels: [] });
          state.deferredRawCursor += 4;
        }
      });
    await expect(frame(1, [1, 2, 3])).rejects.toThrow("partial upload");
    expect(state.deferredRawCursor).toBe(0);
    expect(state.deferredDecodes).toHaveLength(0);
    expect(state.guestTextures.has("2")).toBe(false);
    expect(state.guestTexturesByPhys.has(3)).toBe(false);
    expect(state.frameWaitingLive || state.waitingForCold).toBe(false);
    expect(submit).not.toHaveBeenCalled();
    await frame(2, [4]);
    expect(uploads).toEqual([1, 2, 4]);
    expect(submit).toHaveBeenCalledOnce();
  });

  it("keeps the original demand deadline while multiple texture batches yield", async () => {
    vi.useFakeTimers();
    try {
      const exec = new WebGpuExecutor();
      exec.enableHybrid();
      const state = exec as unknown as { demandPending: Set<Promise<void>>; deferredDecodes: object[] };
      const submit = vi.fn();
      const uploads: number[] = [];
      Object.assign(exec, {
        vtxCacheBuf: {}, idxCacheBuf: {}, encodeAndSubmitFrame: submit,
        uploadMipChain(job: { id: number }) {
          uploads.push(job.id);
          vi.advanceTimersByTime(10);
        },
      });
      let settle!: () => void;
      const frame = exec.executeFrame(new Uint8Array(), new Uint32Array(), 0, 0, 1, () => {
        state.demandPending.add(new Promise<void>(resolve => { settle = resolve; }));
        state.deferredDecodes.push(...[1, 2, 3].map(id => ({ id, mipLevels: [] })));
      });
      expect(uploads).toEqual([1]);
      await vi.advanceTimersByTimeAsync(20);
      expect(uploads).toEqual([1, 2, 3]);
      await vi.advanceTimersByTimeAsync(1600);
      await frame;
      expect(submit).toHaveBeenCalledOnce();
      expect(submit).toHaveBeenCalledOnce();
      expect(exec.stats.framesPipelineWaitTimedOut).toBe(1);
      settle();
    } finally { vi.useRealTimers(); }
  });
  it("retains the texture arena between batches and uploads every mip chain once in order", () => {
    const exec = new WebGpuExecutor();
    const uploads: number[] = [];
    Object.assign(exec, {
      deferredRawCursor: 128,
      deferredDecodes: [1, 2, 3].map(id => ({ id, mipLevels: [] })),
      uploadMipChain: (job: { id: number }) => uploads.push(job.id),
    });
    const state = exec as unknown as {
      deferredRawCursor: number;
      deferredDecodes: object[];
      flushDeferredTextureDecodes(until?: number): boolean;
    };
    expect(state.flushDeferredTextureDecodes(-1)).toBe(true);
    expect(uploads).toEqual([1]);
    expect(state.deferredRawCursor).toBe(128);
    expect(state.flushDeferredTextureDecodes()).toBe(false);
    expect(uploads).toEqual([1, 2, 3]);
    expect(state.deferredRawCursor).toBe(0);
    expect(state.deferredDecodes).toHaveLength(0);
  });
  it("uploads snapshotted textures after guest release while validation is pending", async () => {
    const exec = new WebGpuExecutor();
    exec.enableHybrid();
    const events: string[] = [];
    let validate!: () => void;
    const pending = new Promise<void>(resolve => { validate = resolve; });
    const state = exec as unknown as { demandPending: Set<Promise<void>>; deferredDecodes: object[] };
    Object.assign(exec, {
      vtxCacheBuf: {}, idxCacheBuf: {},
      flushDeferredTextureDecodes() {
        events.push("upload");
        state.deferredDecodes.length = 0;
      },
      encodeAndSubmitFrame() { events.push("submit"); },
    });
    const frame = exec.executeFrame(new Uint8Array(), new Uint32Array(), 0, 0, 1, () => {
      events.push("release");
      state.demandPending.add(pending);
      state.deferredDecodes.push({});
    });
    expect(events).toEqual(["release", "upload"]);
    validate();
    await frame;
    expect(events).toEqual(["release", "upload", "submit"]);
    expect(exec.stats.framesPipelineWaitTimedOut).toBe(0);
  });
  it("shares one upload per stage without aliasing identical VS and PS words", () => {
    vi.stubGlobal("GPUBufferUsage", { STORAGE: 1, COPY_DST: 2 });
    try {
      const writeBuffer = vi.fn();
      const gpu = createInterpreter({ createBuffer: () => ({ size: 4096 }), queue: { writeBuffer } } as unknown as GPUDevice);
      const vs = gpu.prepare(input);
      expect(gpu.prepare(input)).toBe(vs);
      const ps = gpu.prepare({ ...input, isPixel: true });
      expect(ps.offset).not.toBe(vs.offset);
      expect(ps.bindings).toHaveLength(14);
      expect(vs.bindings).toHaveLength(1);
      expect(writeBuffer).toHaveBeenCalledTimes(2);
      const stages = seedStages(gpu, true);
      expect(stages.vertices[0].wgsl).toContain("xe_vfetch(");
      expect(stages.fragments[2].wgsl).toContain("textureSampleBias(");
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("ignores isolated stalls and ages out pressure across the completion ring wrap", () => {
    const submit = new Float64Array(8).fill(20);
    const done = new Float64Array([1500, 40, 40, 40, 40, 42, 44, 48]);
    expect(promotionPressure(1, submit, done)).toBe(false);
    expect(promotionPressure(8, submit, done)).toBe(true);
    done[0] = 40;
    expect(promotionPressure(9, submit, done)).toBe(false);
    done[1] = 50;
    expect(promotionPressure(10, submit, done)).toBe(true);
  });

  it("requires recurring work under audio load and still admits a later scene", async () => {
    const h = new HybridPromotion();
    const create = vi.fn().mockResolvedValue({});
    const device = { createRenderPipelineAsync: create } as unknown as GPUDevice;
    const add = () => h.candidate(() => ({} as GPURenderPipelineDescriptor), vi.fn(), vi.fn());
    const first = add(), small = add(), next = add();
    h.use(first, 1, 100000);
    h.pump(device, 1, 3, true);
    expect(create).not.toHaveBeenCalled();
    h.use(first, 2, 1);
    h.pump(device, 2, 3, true);
    expect(first.started).toBe(true);
    await Promise.resolve();
    for (let frame = 3; frame <= 18; frame++) {
      h.use(small, frame, 1);
      h.pump(device, frame, 1, true);
      expect(small.started).toBe(frame === 18);
    }
    h.use(next, 19, 32768);
    h.pump(device, 22, 1, true);
    expect(next.score).toBe(0);
    h.use(next, 23, 32768);
    h.use(next, 24, 32768);
    await Promise.resolve();
    h.pump(device, 24, 1, true);
    expect(next.started).toBe(true);
  });

  it("prioritizes active geometry and retains fallback on failure or shutdown", async () => {
    const scheduler = new HybridPromotion();
    const install = vi.fn();
    const add = (frame: number, score: number) => {
      const build = vi.fn(() => ({} as GPURenderPipelineDescriptor));
      scheduler.use(scheduler.candidate(build, install, vi.fn()), frame, score);
      return build;
    };
    const stale = add(1, 500), small = add(10, 1), large = add(10, 30);
    const create = vi.fn().mockRejectedValueOnce(new Error("compile")).mockResolvedValue({});
    const device = { createRenderPipelineAsync: create } as unknown as GPUDevice;
    scheduler.pump(device, 10, 1);
    expect(large).toHaveBeenCalledOnce();
    expect(small).not.toHaveBeenCalled();
    expect(stale).not.toHaveBeenCalled();
    expect(scheduler.stats.pending).toBe(1);
    await Promise.resolve();
    expect(scheduler.stats.failed).toBe(1);
    scheduler.pump(device, 11, 2);
    expect(small).toHaveBeenCalledOnce();
    scheduler.dispose();
    await Promise.resolve();
    expect(install).not.toHaveBeenCalled();
    expect(scheduler.stats.active).toBe(0);
  });
  it("spends an existing compile slot on a shared state only after 32 starts", async () => {
    const h = new HybridPromotion();
    const install = vi.fn(), fail = vi.fn();
    const build = () => ({} as GPURenderPipelineDescriptor);
    h.setSharedVariants([h.candidate(build, install, fail)]);
    let release!: () => void;
    const validation = new Promise<null>(resolve => { release = () => resolve(null); });
    const popErrorScope = vi.fn(() => validation);
    const device = { createRenderPipelineAsync: async () => ({}), pushErrorScope: vi.fn(),
      popErrorScope } as unknown as GPUDevice;
    for (let i = 0; i < 33; i++) h.use(h.candidate(build, vi.fn(), fail), 1, 1);
    for (let i = 0; i < 32; i++) {
      h.pump(device, 1, 1);
      await Promise.resolve();
    }
    h.pump(device, 1, 0);
    expect(popErrorScope).not.toHaveBeenCalled();
    h.pump(device, 1, 1);
    expect(popErrorScope).toHaveBeenCalledOnce();
    await Promise.resolve();
    h.pump(device, 1, 1);
    expect(h.stats).toMatchObject({ active: 1, pending: 1, ready: 32 });
    expect(install).not.toHaveBeenCalled();
    release();
    await vi.waitFor(() => expect(install).toHaveBeenCalledOnce());
    h.pump(device, 1, 1);
    await Promise.resolve();
    expect(h.stats).toMatchObject({ active: 0, pending: 0, ready: 33 });
    expect(fail).not.toHaveBeenCalled();
  });

  it("never publishes an invalid state and always closes its error scope", async () => {
    const pushErrorScope = vi.fn(), popErrorScope = vi.fn().mockResolvedValueOnce({ message: "invalid" })
      .mockResolvedValue(null);
    const createRenderPipeline = vi.fn().mockReturnValue({}).mockImplementationOnce(() => ({}));
    const device = { pushErrorScope, popErrorScope, createRenderPipeline } as unknown as GPUDevice;
    const desc = {} as GPURenderPipelineDescriptor;
    await expect(validatedState(device, desc)).rejects.toThrow(/Invalid interpreter/);
    createRenderPipeline.mockImplementationOnce(() => { throw new Error("synchronous"); });
    await expect(validatedState(device, desc)).rejects.toThrow(/synchronous/);
    await expect(validatedState(device, desc)).resolves.toEqual({});
    expect(pushErrorScope).toHaveBeenCalledTimes(3);
    expect(popErrorScope).toHaveBeenCalledTimes(3);
  });
  it("keeps the synchronous constructor and validation scope paired", async () => {
    const pipeline = {} as GPURenderPipeline;
    const pushErrorScope = vi.fn();
    const popErrorScope = vi.fn().mockResolvedValue(null);
    const createRenderPipeline = vi.fn().mockReturnValue(pipeline);
    const device = { pushErrorScope, popErrorScope, createRenderPipeline } as unknown as GPUDevice;
    const begun = beginValidatedState(device, {} as GPURenderPipelineDescriptor);
    expect(begun.pipeline).toBe(pipeline);
    await expect(begun.validation).resolves.toBeNull();
    expect(pushErrorScope).toHaveBeenCalledWith("validation");
    expect(popErrorScope).toHaveBeenCalledTimes(1);
  });
  it("keeps the async state constructor off the caller and closes validation on rejection", async () => {
    const pushErrorScope = vi.fn(), popErrorScope = vi.fn().mockResolvedValueOnce({ message: "invalid" });
    const device = { pushErrorScope, popErrorScope,
      createRenderPipelineAsync: vi.fn().mockRejectedValue(new Error("compile")) } as unknown as GPUDevice;
    await expect(validatedAsyncState(device, {} as GPURenderPipelineDescriptor)).rejects.toThrow("compile");
    expect(pushErrorScope).toHaveBeenCalledWith("validation");
    expect(popErrorScope).toHaveBeenCalledTimes(1);
  });

  it("isolates overlapping scopes when the second pipeline finishes first", async () => {
    let finish!: (p: GPURenderPipeline) => void;
    const first = new Promise<GPURenderPipeline>(resolve => { finish = resolve; });
    const stack: number[] = [];
    let next = 0;
    const device = {
      pushErrorScope: () => stack.push(++next),
      popErrorScope: async () => stack.pop() === 1 ? { message: "first invalid" } : null,
      createRenderPipelineAsync: vi.fn().mockReturnValueOnce(first).mockResolvedValue({ valid: true }),
    } as unknown as GPUDevice;
    const desc = {} as GPURenderPipelineDescriptor;
    const a = validatedAsyncState(device, desc);
    const b = validatedAsyncState(device, desc);
    expect(stack).toEqual([]);
    await expect(b).resolves.toEqual({ valid: true });
    finish({} as GPURenderPipeline);
    await expect(a).rejects.toThrow("Invalid interpreter state");
  });

  it("never pops an outer scope when validation rejects or construction throws", async () => {
    const popErrorScope = vi.fn().mockRejectedValue(new Error("scope"));
    const createRenderPipelineAsync = vi.fn().mockResolvedValue({});
    const device = { pushErrorScope: vi.fn(), popErrorScope, createRenderPipelineAsync } as unknown as GPUDevice;
    const desc = {} as GPURenderPipelineDescriptor;
    await expect(validatedAsyncState(device, desc)).rejects.toThrow("scope");
    expect(popErrorScope).toHaveBeenCalledOnce();
    createRenderPipelineAsync.mockImplementationOnce(() => { throw new Error("constructor"); });
    await expect(validatedAsyncState(device, desc)).rejects.toThrow("constructor");
    expect(popErrorScope).toHaveBeenCalledTimes(2);
  });

  it("reuses promoted modules only after installation and preserves the new depth bias", async () => {
    const exec = new WebGpuExecutor();
    exec.enableHybrid();
    const descriptors: GPURenderPipelineDescriptor[] = [];
    const specialized = {};
    Object.assign(exec, {
      drawG0Bgl: {}, getOrCreateShaderModule: () => specialized,
      device: { createRenderPipeline: (d: GPURenderPipelineDescriptor) => { descriptors.push(d); return {}; },
        createPipelineLayout: () => ({}), pushErrorScope: vi.fn(), popErrorScope: async () => null },
    });
    type Slot = { pending: Promise<void> | null; upgraded?: boolean;
      promotion?: { build(): unknown; install(p: object): void } };
    const state = exec as unknown as { lookupOrCreatePipeline(...args: unknown[]): Slot };
    const stage = { module: {}, translated: { textureBindings: [], programOffset: 0 } };
    const vs = { hashKey: "vertex", ucode: new Uint32Array(3), isPixel: false };
    const lookup = (bias: number, vte = 0) => state.lookupOrCreatePipeline(
      vs, undefined, stage, null, false, 0, [], {}, "triangle-list", false,
      "uint16", 0, 6, 0, 0, 0, 0, 0, 0, 1, false, bias, 0, vte);
    const initial = lookup(1);
    await initial.pending;
    initial.promotion!.build();
    expect(lookup(2).promotion).toBeDefined();
    expect(descriptors[1].vertex.module).toBe(stage.module);
    initial.promotion!.install({});
    const reused = lookup(3);
    await reused.pending;
    expect(reused.upgraded).toBe(true);
    expect(reused.promotion).toBeUndefined();
    expect(descriptors[2].vertex.module).toBe(specialized);
    expect(descriptors[2].depthStencil?.depthBias).toBe(3);
    expect(lookup(4, 1).promotion).toBeDefined();
    expect(descriptors[3].vertex.module).toBe(stage.module);
    expect(exec.stats.hybrid?.reusedStagePairs).toBe(1);
  });

  it("keeps preparation open until every blended pipeline passes validation", async () => {
    vi.stubGlobal("GPUBufferUsage", { STORAGE: 1, COPY_DST: 2 });
    vi.stubGlobal("GPUShaderStage", { VERTEX: 1, FRAGMENT: 2 });
    try {
      const exec = new WebGpuExecutor();
      exec.enableHybrid();
      let release!: () => void;
      const validation = new Promise<null>(resolve => { release = () => resolve(null); });
      let started!: () => void;
      const pending = new Promise<void>(resolve => { started = resolve; });
      let releaseDepth!: () => void;
      const depth = new Promise<null>(resolve => { releaseDepth = () => resolve(null); });
      const device = {
        createBuffer: () => ({ size: 4096 }), queue: { writeBuffer: vi.fn() },
        createBindGroupLayout: () => ({}), createPipelineLayout: () => ({}),
        createRenderPipelineAsync: vi.fn(async (_desc: GPURenderPipelineDescriptor) => ({})),
        pushErrorScope: vi.fn(), popErrorScope: vi.fn(() => { started(); return validation; })
          .mockReturnValueOnce(depth),
      };
      Object.assign(exec, { device, drawG0Bgl: {}, getOrCreateShaderModule: () => ({}),
        interpreter: createInterpreter(device as unknown as GPUDevice) });
      const progress = vi.fn();
      const preparing = exec.prepareInterpreter(true, progress);
      const { preparedStates } = exec as unknown as { preparedStates: Map<string, object> };
      expect(preparedStates.size).toBe(0);
      releaseDepth();
      await pending;
      expect(preparedStates.size).toBe(1);
      expect(JSON.parse([...preparedStates.keys()][0]).slice(3, 6)).toMatchObject([
        { topology: "triangle-list", cullMode: "back", frontFace: "ccw" }, [],
        { depthCompare: "less-equal", depthWriteEnabled: true, stencilReadMask: 0, stencilWriteMask: 0 },
      ]);
      expect(progress).toHaveBeenLastCalledWith(5, 6);
      release();
      await preparing;
      expect(progress).toHaveBeenLastCalledWith(6, 6);
      expect(device.createRenderPipelineAsync).toHaveBeenCalledTimes(22);
      expect(device.popErrorScope).toHaveBeenCalledTimes(17);
      expect(preparedStates.size).toBe(17);
      const strips = device.createRenderPipelineAsync.mock.calls.map(([desc]) => desc)
        .filter(desc => desc.primitive?.topology === "triangle-strip");
      expect(strips).toHaveLength(6);
      expect(strips.every(desc => !desc.depthStencil && !desc.primitive?.stripIndexFormat)).toBe(true);
      expect(strips.some(desc => {
        const target = Array.from(desc.fragment?.targets ?? [])[0];
        return target?.format === "rgba16float" && target.writeMask === 7 &&
          target.blend?.color.dstFactor === "one-minus-src-alpha";
      })).toBe(true);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("transfers only an exact prepared state and keeps guest promotions independent", async () => {
    const exec = new WebGpuExecutor();
    exec.enableHybrid();
    const create = vi.fn(async () => ({}));
    const layout = {};
    Object.assign(exec, {
      drawG0Bgl: {},
      device: { createRenderPipelineAsync: create, createPipelineLayout: () => layout,
        pushErrorScope: vi.fn(), popErrorScope: async () => null },
    });
    type Slot = { pipeline: unknown; pending: Promise<void> | null; promotion?: unknown };
    const state = exec as unknown as {
      lookupOrCreatePipeline(...args: unknown[]): Slot;
      descriptorKey(desc: unknown): string;
      preparedStates: Map<string, object>;
      depthFormat: string;
    };
    const stage = { module: {}, translated: { textureBindings: [], programOffset: 0 } };
    const pipeline = {};
    const key = state.descriptorKey({
      layout, vertex: stage, primitive: { topology: "triangle-list", cullMode: "none", frontFace: "ccw" },
      depthStencil: { format: state.depthFormat, depthWriteEnabled: false, depthCompare: "always",
        stencilReadMask: 0, stencilWriteMask: 0 },
    });
    state.preparedStates.set(key, pipeline);
    const lookup = (hashKey: string, bias = 0) => state.lookupOrCreatePipeline(
      { hashKey }, undefined, stage, null, false, 0, [], {}, "triangle-list", false,
      "uint16", 0, 0, 0, 0, 0, 0, 0, 0, 1, false, bias);
    const first = lookup("one"), second = lookup("two");
    expect(first.pipeline).toBe(pipeline);
    expect(second.pipeline).toBe(pipeline);
    expect(first.pending).toBeNull();
    expect(first.promotion).toBeDefined();
    expect(first.promotion).not.toBe(second.promotion);
    expect(state.preparedStates.size).toBe(0);
    expect(exec.stats.hybrid?.preparedHits).toBe(1);
    expect(create).not.toHaveBeenCalled();
    const changed = lookup("one", 1);
    expect(changed.pipeline).toBeNull();
    await changed.pending;
    expect(create).toHaveBeenCalledOnce();
    expect(changed.pipeline).not.toBe(pipeline);
  });

  it("keeps every guest slot empty across delayed rejection of a shared state", async () => {
    const exec = new WebGpuExecutor();
    exec.enableHybrid();
    let rejectState!: (error: { message: string }) => void;
    const scope = new Promise(resolve => { rejectState = resolve; });
    const createRenderPipeline = vi.fn(() => ({}));
    Object.assign(exec, {
      drawG0Bgl: {},
      device: { createRenderPipeline, createPipelineLayout: () => ({}),
        pushErrorScope: vi.fn(), popErrorScope: () => scope },
    });
    type Slot = { pipeline: unknown; pending: Promise<void> | null; failed: boolean; promotion?: unknown };
    const state = exec as unknown as { lookupOrCreatePipeline(...args: unknown[]): Slot };
    const stage = { module: {}, translated: { textureBindings: [], programOffset: 0 } };
    const lookup = (hashKey: string) => state.lookupOrCreatePipeline(
      { hashKey }, undefined, stage, null, false, 0, [], {}, "triangle-list", false,
      "uint16", 0, 0, 0, 0, 0, 0, 0, 0, 1, false);
    const slots = [lookup("one"), lookup("two")];
    expect(slots[0]).not.toBe(slots[1]);
    for (const slot of slots) {
      expect(slot.pipeline).toBeNull();
      expect(slot.pending).toBeInstanceOf(Promise);
    }
    rejectState({ message: "invalid" });
    await Promise.all(slots.map(slot => slot.pending));
    for (const slot of [...slots, lookup("three")]) {
      expect(slot.failed).toBe(true);
      expect(slot.pipeline).toBeNull();
      expect(slot.promotion).toBeUndefined();
    }
    expect(createRenderPipeline).toHaveBeenCalledOnce();
    expect(exec.stats.pipelineErrors).toBe(1);
    expect(exec.stats.hybrid?.stateErrors).toBe(1);
  });

  it("seeds distinct stage interfaces without any guest input", () => {
    const { vertices, fragments } = seedStages(interpreter);
    expect(new Set([...vertices, ...fragments].map(s => s.wgsl)).size).toBe(5);
    expect(fragments.map(s => s.writesDepth)).toEqual([false, true, false]);
    expect(vertices[0].wgsl).toContain("xe_vfetch(");
    expect(fragments[2].wgsl).toContain("textureSampleBias(");
    for (const s of [...vertices, ...fragments]) {
      expect(s.constBytesNeeded).toBe(4096);
      expect(s.compactConstDwOffs).toBeNull();
      expect(s.wgsl).toContain("instructions[origin+ip]");
    }
  });

  it("shares code across programs and leaves specialization opt-in", () => {
    const shader = (op: number, enabled: boolean) => translateXenosShaderToWgsl(
      new Uint32Array([0x1001, 0x2000, 0, (50 << 26) | 0xf8000, 0, op << 24]),
      true, 1, 1, false, enabled ? { replayInterpreter: interpreter } : {});
    expect(shader(1, true).wgsl).toBe(shader(2, true).wgsl);
    expect(shader(1, false).wgsl).not.toBe(shader(2, false).wgsl);
    expect(shader(1, false).wgsl).not.toContain("instructions[");
  });

  it("relocates conditional jumps over a predicated clause and its data", () => {
    const { data } = decodeProgram({ ...input, cfs: [
      { opcode: 11, d0: 2, d1: 0 },
      { opcode: 5, d0: 4096, d1: 1024 },
      { opcode: 2, d0: 0, d1: 0 },
    ] });
    expect(data[0]).toBe(3);
    expect(data[4]).toBe(3);
    expect(data[6]).toBe(0);
    expect(data[15]).toBe(4);
  });

  it("preserves mini-fetch source, stride, round mode and compact slot", () => {
    const { data } = decodeProgram({ ...input, usedVertexSlots: [0, 3],
      cfs: [{ opcode: 2, d0: 0x52000, d1: 0 }],
      ucode: new Uint32Array([(1 << 20) | (4 << 5), (6 << 16) | 32768, 9, 0, (1 << 30) | (6 << 16), 0]),
    });
    expect(data[7]).toBe(data[3]);
    expect(data[7] >>> 4).toBe(1 | (4 << 4) | 4096 | (9 << 13));
  });

  it("maps cubes identically for interpreted and promoted shaders", () => {
    const code = new Uint32Array([0x11001, 0x2000, 0, (5 << 20) | 1, 0, 3 << 14]);
    const slow = translateXenosShaderToWgsl(code, true, 1, 1, false, { replayInterpreter: interpreter });
    expect(slow.textureBindings[12]).toEqual({ dimension: 3, bindIndex: 12, fetchSlot: 5 });
    const fast = translateXenosShaderToWgsl(code, true, 1, 1, false, { replayBindings: slow.textureBindings });
    expect(fast.wgsl).toContain("@binding(24) var t_tex_12: texture_cube");
    expect(fast.wgsl).toContain("u_sys.tf_meta[12u]");
    expect(fast.constBytesNeeded).toBe(4096);
  });

  it("supports up to 12 2D pixel textures in the interpreter and rejects 13", () => {
    const mk = (count: number) => decodeProgram({
      ...input,
      isPixel: true,
      textureBindings: Array.from({ length: count }, (_, i) => ({ dimension: 1, bindIndex: i, fetchSlot: i })),
    });
    const ok12 = mk(12);
    expect(ok12.bindings).toHaveLength(14);
    expect(ok12.bindings[11]).toEqual({ dimension: 1, bindIndex: 11, fetchSlot: 11 });
    expect(() => mk(13)).toThrow(/texture capacity/);
  });

  it("rejects unsupported workloads instead of ignoring them", () => {
    expect(() => decodeProgram({ ...input, interpCount: 11 })).toThrow(/capacity/);
    expect(() => decodeProgram({ ...input, cfs: [{ opcode: 11, d0: 0, d1: 0 }] })).toThrow(/forward/);
    expect(() => decodeProgram({ ...input, cfs: [{ opcode: 2, d0: 4097, d1: 0 }] })).toThrow(/Truncated/);
    expect(() => decodeProgram({ ...input, cfs: [{ opcode: 2, d0: 4096, d1: 0 }],
      ucode: new Uint32Array([0, 0, 31 << 24]) })).toThrow(/ALU/);
  });

  it("relocates loop edges to guarded clause boundaries", () => {
    const { data, extended } = decodeProgram({ ...input, cfs: [
      { opcode: 7, d0: 3, d1: 0 }, { opcode: 1, d0: 4096, d1: 0 },
      { opcode: 8, d0: 1, d1: 0 }, { opcode: 2, d0: 0, d1: 0 },
    ] });
    expect(extended).toBe(true);
    expect(data[4]).toBe(6);
    expect(data[20]).toBe(2);
    expect(data[4 * data[20] + 3]).toBe(9);
    expect(seedStages(interpreter, true).fragments[3].wgsl).toContain("clauses>2048u");
    expect(() => decodeProgram({ ...input, cfs: [{ opcode: 7, d0: 1, d1: 0 }] })).toThrow(/Unclosed/);
  });

  it("supports nested loops up to depth 4 in the extended interpreter", () => {
    const { data, extended } = decodeProgram({ ...input, cfs: [
      { opcode: 7, d0: 5, d1: 0 },
      { opcode: 7, d0: 4, d1: 0 },
      { opcode: 1, d0: 4096, d1: 0 },
      { opcode: 8, d0: 2, d1: 0 },
      { opcode: 8, d0: 1, d1: 0 },
      { opcode: 2, d0: 0, d1: 0 },
    ] });
    expect(extended).toBe(true);
    expect(data.length).toBeGreaterThan(24);
    expect(seedStages(interpreter, true).fragments[3].wgsl).toContain("loopSp");
  });

  it("gates promotion on delivered frame cadence and respects maxPromoted", async () => {
    const done = new Float64Array(8);
    for (let i = 0; i < 8; i++) done[i] = 1000 + i * 33;
    expect(frameCadencePressure(8, done)).toBe(false);
    done[4] = done[3] + 40;
    done[5] = done[4] + 40;
    done[6] = done[5] + 40;
    done[7] = done[6] + 40;
    expect(frameCadencePressure(8, done)).toBe(true);

    const h = new HybridPromotion();
    h.maxPromoted = 2;
    const create = vi.fn().mockResolvedValue({});
    const device = { createRenderPipelineAsync: create } as unknown as GPUDevice;
    for (let i = 0; i < 5; i++) {
      h.use(h.candidate(() => ({} as GPURenderPipelineDescriptor), vi.fn(), vi.fn()), 1, 100 + i);
    }
    h.pump(device, 1, 2);
    await Promise.resolve();
    expect(h.stats.ready).toBe(2);
    h.pump(device, 1, 2);
    expect(create).toHaveBeenCalledTimes(2);
  });

  it("evicts failed snapshot uploads from snapTexPool and retries identical content on the next frame", () => {
    vi.stubGlobal("GPUTextureUsage", { TEXTURE_BINDING: 4, COPY_DST: 2 });
    try {
      const exec = new WebGpuExecutor();
      const created: Array<{ format: string; view: object; destroy: ReturnType<typeof vi.fn> }> = [];
      let failFirstWrite = true;
      const writeTexture = vi.fn(() => {
        if (failFirstWrite) {
          failFirstWrite = false;
          throw new Error("snapshot write failed");
        }
      });
      Object.assign(exec, {
        device: {
          createTexture: (desc: { format: string }) => {
            const view = { format: desc.format, id: created.length };
            const destroy = vi.fn();
            const tex = { format: desc.format, view, destroy, createView: () => view };
            created.push(tex);
            return tex;
          },
          createSampler: () => ({}),
          queue: { writeTexture },
        },
      });
      const state = exec as unknown as {
        regs: Uint32Array;
        snapTexPool: Map<string, { tex: object; view: object }>;
        retireTexQueue: Array<Array<{ tex: object }>>;
        deferredDecodes: object[];
        registerTexBindGroupViews(hk: number, tbs: Array<{ view: object; sampler: object }>): void;
        texBindGroupCache: Map<number, Array<{ bindings: Array<{ view: object }> }>>;
        recordSnapOverride(phys: number, bytes: number, cmdDw: number): void;
        clearSnapOverrides(): void;
        resolveTextureBindingUncached(u8: Uint8Array, u32: Uint32Array, slot: number, dim: number, swap: number): { view: object };
        flushDeferredTextureDecodes(): boolean;
      };
      const mem = new Uint8Array(4096);
      mem.fill(0x3f, 256, 256 + 1024);
      const memU32 = new Uint32Array(mem.buffer);
      const basePhys = 0x10000;
      const setFetch = (format: number) => {
        const off = 0x4800;
        state.regs[off] = 2 | ((32 >>> 5) << 22);
        state.regs[off + 1] = format | basePhys;
        state.regs[off + 2] = (4 - 1) | ((1 - 1) << 13);
        state.regs[off + 3] = 0;
        state.regs[off + 4] = 0;
        state.regs[off + 5] = 0;
      };
      setFetch(38);
      state.recordSnapOverride(basePhys, 512, 256 >>> 2);
      const first = state.resolveTextureBindingUncached(mem, memU32, 0, 1, 1);
      state.texBindGroupCache.set(77, [{ bindings: [{ view: first.view }] }]);
      state.registerTexBindGroupViews(77, [{ view: first.view, sampler: {} }]);
      expect(state.snapTexPool.size).toBe(1);
      expect(state.deferredDecodes).toHaveLength(1);
      expect(() => state.flushDeferredTextureDecodes()).toThrow("snapshot write failed");
      expect(state.snapTexPool.size).toBe(0);
      expect(state.texBindGroupCache.has(77)).toBe(false);
      expect(state.retireTexQueue.flat().some(e => e.tex === created[0])).toBe(true);
      expect(created[0].destroy).not.toHaveBeenCalled();

      state.clearSnapOverrides();
      state.recordSnapOverride(basePhys, 512, 256 >>> 2);
      const retry = state.resolveTextureBindingUncached(mem, memU32, 0, 1, 2);
      expect(retry.view).not.toBe(first.view);
      expect(state.deferredDecodes).toHaveLength(1);
      state.flushDeferredTextureDecodes();
      expect(writeTexture).toHaveBeenCalledTimes(2);
      expect(state.snapTexPool.size).toBe(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("distinguishes incompatible snapshot descriptors at the same cmdByte while deduplicating identical ones", () => {
    vi.stubGlobal("GPUTextureUsage", { TEXTURE_BINDING: 4, COPY_DST: 2 });
    try {
      const exec = new WebGpuExecutor();
      let seq = 0;
      Object.assign(exec, {
        device: {
          createTexture: (desc: { format: string; size: number[] }) => {
            const view = { format: desc.format, size: desc.size, id: ++seq };
            return { format: desc.format, createView: () => view, destroy: vi.fn() };
          },
          createSampler: () => ({}),
          queue: { writeTexture: vi.fn() },
        },
      });
      const state = exec as unknown as {
        regs: Uint32Array;
        deferredDecodes: object[];
        recordSnapOverride(phys: number, bytes: number, cmdDw: number): void;
        resolveTextureBindingUncached(u8: Uint8Array, u32: Uint32Array, slot: number, dim: number, swap: number): {
          view: { format: string; size: number[]; id: number };
        };
      };
      const mem = new Uint8Array(4096);
      const memU32 = new Uint32Array(mem.buffer);
      const basePhys = 0x20000;
      const setFetch = (format: number, width: number, endian = 0) => {
        const off = 0x4800;
        state.regs[off] = 2 | ((32 >>> 5) << 22);
        state.regs[off + 1] = (format & 0x3f) | ((endian & 3) << 6) | basePhys;
        state.regs[off + 2] = ((width - 1) & 0x1fff) | (0 << 13);
        state.regs[off + 3] = 0;
        state.regs[off + 4] = 0;
        state.regs[off + 5] = 0;
      };
      state.recordSnapOverride(basePhys, 1024, 256 >>> 2);
      setFetch(38, 4, 0);
      const a1 = state.resolveTextureBindingUncached(mem, memU32, 0, 1, 1);
      const a2 = state.resolveTextureBindingUncached(mem, memU32, 0, 1, 1);
      expect(a1.view).toBe(a2.view);
      expect(a1.view.format).toBe("rgba32float");
      expect(state.deferredDecodes).toHaveLength(1);

      setFetch(6, 4, 0);
      const b = state.resolveTextureBindingUncached(mem, memU32, 0, 1, 1);
      expect(b.view).not.toBe(a1.view);
      expect(b.view.format).toBe("rgba8unorm");
      expect(state.deferredDecodes).toHaveLength(2);

      setFetch(6, 4, 2);
      const c = state.resolveTextureBindingUncached(mem, memU32, 0, 1, 1);
      expect(c.view).not.toBe(b.view);
      expect(state.deferredDecodes).toHaveLength(3);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("bounds snapTexPool growth across scenes with deferred retirement and bind-group eviction", () => {
    vi.stubGlobal("GPUTextureUsage", { TEXTURE_BINDING: 4, COPY_DST: 2 });
    try {
      const exec = new WebGpuExecutor();
      exec.maxSnapTexPoolEntries = 8;
      const destroyed: object[] = [];
      let seq = 0;
      Object.assign(exec, {
        device: {
          createTexture: (desc: { format: string }) => {
            const view = { id: ++seq };
            const tex = { format: desc.format, view, createView: () => view, destroy: () => destroyed.push(tex) };
            return tex;
          },
          createSampler: () => ({}),
          queue: { writeTexture: vi.fn() },
        },
      });
      const state = exec as unknown as {
        regs: Uint32Array;
        snapTexPool: Map<string, { tex: object; view: object }>;
        currentFrameRetireTextures: Array<{ tex: object; bytes: number }>;
        registerTexBindGroupViews(hk: number, tbs: Array<{ view: object; sampler: object }>): void;
        texBindGroupCache: Map<number, Array<{ bindings: Array<{ view: object }> }>>;
        recordSnapOverride(phys: number, bytes: number, cmdDw: number): void;
        clearSnapOverrides(): void;
        resolveTextureBindingUncached(u8: Uint8Array, u32: Uint32Array, slot: number, dim: number, swap: number): { view: object };
        deferredDecodes: object[];
      };
      const mem = new Uint8Array(4096);
      const memU32 = new Uint32Array(mem.buffer);
      let firstView!: object;
      for (let i = 0; i < 101; i++) {
        const swap = i + 1;
        const basePhys = 0x100000 + i * 0x1000;
        state.clearSnapOverrides();
        state.deferredDecodes.length = 0;
        const off = 0x4800;
        state.regs[off] = 2 | ((32 >>> 5) << 22);
        state.regs[off + 1] = 38 | basePhys;
        state.regs[off + 2] = 3;
        state.regs[off + 3] = 0;
        state.regs[off + 4] = 0;
        state.regs[off + 5] = 0;
        state.recordSnapOverride(basePhys, 512, 256 >>> 2);
        const res = state.resolveTextureBindingUncached(mem, memU32, 0, 1, swap);
        if (i === 0) {
          firstView = res.view;
          state.texBindGroupCache.set(500, [{ bindings: [{ view: firstView }] }]);
          state.registerTexBindGroupViews(500, [{ view: firstView, sampler: {} }]);
        }
      }
      expect(state.snapTexPool.size).toBe(8);
      expect(state.currentFrameRetireTextures).toHaveLength(101 - 8);
      expect(destroyed).toHaveLength(0);
      expect(state.texBindGroupCache.has(500)).toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("rejects WebGPU adapters lacking float32-filterable during init", async () => {
    const adapter = {
      features: new Set<string>(["texture-compression-bc", "depth32float-stencil8"]),
      limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024 },
      requestDevice: vi.fn(),
    };
    const origNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      value: { gpu: { requestAdapter: vi.fn().mockResolvedValue(adapter), getPreferredCanvasFormat: () => "bgra8unorm" } },
    });
    try {
      const exec = new WebGpuExecutor();
      await expect(exec.init({ getContext: () => ({}) } as unknown as OffscreenCanvas)).rejects.toThrow(
        /float32-filterable/
      );
      expect(adapter.requestDevice).not.toHaveBeenCalled();
    } finally {
      if (origNav) Object.defineProperty(globalThis, "navigator", origNav);
      else delete (globalThis as { navigator?: unknown }).navigator;
    }
  });
});
