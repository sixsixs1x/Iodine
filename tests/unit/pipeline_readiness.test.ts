import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { WebGpuExecutor, type PipeRecipe } from "../../src/web-runtime/webgpu-executor";

function fixture() {
  const words = new Uint32Array(9 + 2 * 56);
  words.set([1, 9, 0, 1, 0, 3, 1, 2 << 12, 0]);
  for (const [index, primitive] of [4, 2].entries()) {
    words.set([3, 56, 1, 0, 0, 0, (3 << 16) | (2 << 6) | primitive], 9 + index * 56);
  }
  const exec = new WebGpuExecutor();
  const jobs: Array<{ resolve: (value: object) => void; reject: (err: Error) => void }> = [];
  const recipes: PipeRecipe[] = [];
  const shaders: Record<string, string> = {};
  const depth = { key: 1, width: 64, height: 64, view: {}, pendingClearDepth: null, pendingClearStencil: null };
  const draw = vi.fn();
  const submit = vi.fn();
  exec.waitForColdPipelines = exec.waitForWarmDemand = true;
  exec.pipeRecipeSink = (r, sources) => { recipes.push(r); Object.assign(shaders, sources); };
  Object.assign(exec, {
    onLog() {}, vtxCacheBuf: {}, idxCacheBuf: {}, drawG0Bgl: {},
    uniformRing: Array.from({ length: 3 }, () => ({ buf: {}, size: 2 ** 21 })),
    getOrCreateDepthSurface: () => depth,
    device: {
      createShaderModule: () => ({}), createPipelineLayout: () => ({}), createBindGroup: () => ({}),
      createRenderPipelineAsync: () => new Promise<object>((resolve, reject) => jobs.push({ resolve, reject })),
      createCommandEncoder: () => ({
        beginRenderPass: () => ({
          setPipeline() {}, setViewport() {}, setScissorRect() {}, setBlendConstant() {},
          setStencilReference() {}, setBindGroup() {}, end() {}, draw,
        }),
        finish: () => ({}),
      }),
      queue: { writeBuffer() {}, onSubmittedWorkDone: async () => {}, submit },
    },
  });
  const frame = () => exec.executeFrame(new Uint8Array(words.buffer), words, 0, words.length,
    exec.stats.framesPresented + 1);
  return { exec, jobs, frame, recipes, shaders, submit, draw };
}

describe("live pipeline readiness", () => {
  beforeEach(() => { vi.useFakeTimers({ toFake: ["performance", "setTimeout", "clearTimeout"] }); });
  afterEach(() => { vi.useRealTimers(); });

  it.each([0, 1, 2])("bounds stuck jobs with %i cached recipes and accepts late results", async count => {
    const f = fixture();
    if (count) {
      const source = fixture();
      const ready = source.frame();
      source.jobs.forEach(job => job.resolve({}));
      await ready;
      expect(f.exec.warmPipelines(source.recipes.slice(0, count), source.shaders)).toBe(count);
    }
    const first = f.frame();
    expect(f.jobs).toHaveLength(2);
    await vi.advanceTimersByTimeAsync(349);
    expect(f.submit).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    expect(f.submit).toHaveBeenCalledOnce();
    await first;
    expect(f.exec.stats).toMatchObject({ framesPipelineWaitTimedOut: 1, timePipelineWaitMsMax: 350,
      drawsDeferredCompile: 2, drawsSkipped: 0, pipeWarmPendingAtFirstUse: count, pipeCompiled: 0 });
    expect(f.frame()).toBeUndefined();
    expect(f.exec.stats.drawsDeferredCompile).toBe(4);
    f.jobs[0].resolve({});
    f.jobs[1].reject(Error("late failure"));
    await vi.advanceTimersByTimeAsync(0);
    expect(f.frame()).toBeUndefined();
    expect(f.draw).toHaveBeenCalledOnce();
    expect(f.exec.stats).toMatchObject({ pipelineErrors: 1, pipeCompiled: 1, drawsExecuted: 1,
      drawsSkipped: 1, drawsDeferredCompile: 4, framesWaitingForPipelines: 1 });
    expect(vi.getTimerCount()).toBe(0);
  });

  it("does not fence twice when the short timer fires a fraction early", async () => {
    const f = fixture();
    f.exec.waitForColdPipelines = false;
    f.exec.pipeWaitBudgetMs = 30.75;
    const first = f.frame();
    await vi.advanceTimersByTimeAsync(30);
    expect(f.submit).toHaveBeenCalledOnce();
    await first;
    expect(f.frame()).toBeUndefined();
    expect(f.exec.stats.framesWaitingForPipelines).toBe(1);
    f.jobs.forEach(job => job.resolve({}));
    await vi.advanceTimersByTimeAsync(0);
    expect(f.frame()).toBeUndefined();
    expect(f.draw).toHaveBeenCalledTimes(2);
  });

  it("does not let the legacy zero budget disable a live fence or renew it for queued draws", async () => {
    const f = fixture();
    f.exec.pipeWaitBudgetMs = 0;
    Object.assign(f.exec, { compileCaps: () => ({ baseCap: 1, liveCap: 1 }) });
    const first = f.frame();
    await vi.advanceTimersByTimeAsync(350);
    expect(f.submit).toHaveBeenCalledOnce();
    await first;
    expect(f.frame()).toBeUndefined();
    f.exec.refreshQueueGauges();
    expect(f.jobs).toHaveLength(1);
    expect(f.exec.stats).toMatchObject({ pipeQueueLen: 1, pipeInFlight: 1,
      framesPipelineWaitTimedOut: 1, drawsDeferredCompile: 4, pipeCompiled: 0 });
  });

  it("shares identical translated descriptors but separates different state and modules", () => {
    const { exec, recipes } = fixture();
    const x = exec as unknown as { lookupOrCreatePipeline(...args: unknown[]): object };
    const vs = {};
    const lookup = (key: string, module = vs, depthControl = 0, slope = 0) =>
      x.lookupOrCreatePipeline({ hashKey: key }, undefined,
        { translated: { textureBindings: [], wgsl: "synthetic" }, module }, null, false, 0, [], {},
        "triangle-list", false, "uint16", 0, depthControl, 0, 0, 0, 0, 0, 0, 1, false, 0, slope);
    const first = lookup("a");
    expect(lookup("b")).toBe(first);
    expect(lookup("c", {})).not.toBe(first);
    expect(lookup("d", vs, 4)).not.toBe(first);
    expect(lookup("e", vs, 0, 1)).not.toBe(first);
    expect(exec.stats.pipelinesCreated).toBe(4);
    expect(recipes).toHaveLength(4);
  });

  it("backs off speculative compiles after shallow stalls and preserves demand capacity", async () => {
    const f = fixture();
    const x = f.exec as unknown as { compileCaps(): { baseCap: number; liveCap: number } };
    const caps = x.compileCaps();
    f.exec.warmPipelines([{ key: "warm", vs: "v", ps: null, primitive: { topology: "point-list" },
      targets: null, depthStencil: null, multisample: null, g1: null, g2: null }], { v: "synthetic" });
    await vi.advanceTimersByTimeAsync(2300);
    f.jobs[0].resolve({});
    await vi.advanceTimersByTimeAsync(0);
    expect(x.compileCaps()).toEqual({ baseCap: 1, liveCap: caps.liveCap });
    expect(f.exec.stats.pipeSlowCompiler).toBe(0);
    await vi.advanceTimersByTimeAsync(2000);
    expect(x.compileCaps()).toEqual(caps);
  });

  it("rejects boot preparation without claiming progress on a stuck compile", async () => {
    const f = fixture();
    const progress = vi.fn();
    const prep = f.exec.preparePipelines([{ key: "stuck", vs: "v", ps: null, primitive: {},
      targets: null, depthStencil: null, multisample: null, g1: null, g2: null }], { v: "synthetic" }, progress);
    const rejected = expect(prep).rejects.toThrow("could not be prepared");
    await vi.advanceTimersByTimeAsync(5000);
    await rejected;
    f.jobs[0].resolve({});
    await vi.advanceTimersByTimeAsync(0);
    expect(progress).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
  });
});
