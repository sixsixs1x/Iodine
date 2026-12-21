export interface Promotion {
  build(): GPURenderPipelineDescriptor;
  install(pipeline: GPURenderPipeline): void;
  fail(): void;
  started: boolean;
  score: number;
  lastFrame: number;
  uses: number;
  frames: number;
}

export async function validatedState(device: GPUDevice, desc: GPURenderPipelineDescriptor) {
  const { pipeline, validation } = beginValidatedState(device, desc);
  if (await validation) throw new Error("Invalid interpreter state");
  return pipeline;
}

export async function validatedAsyncState(device: GPUDevice, desc: GPURenderPipelineDescriptor) {
  if (typeof device.createRenderPipelineAsync !== "function") return validatedState(device, desc);
  device.pushErrorScope("validation");
  let creation: Promise<GPURenderPipeline>;
  try {
    creation = device.createRenderPipelineAsync(desc);
  } catch (error) {
    void device.popErrorScope().catch(() => {});
    throw error;
  }
  const [pipeline, error] = await Promise.all([creation, device.popErrorScope()]);
  if (error) throw new Error("Invalid interpreter state");
  return pipeline;
}

export function beginValidatedState(device: GPUDevice, desc: GPURenderPipelineDescriptor): {
  pipeline: GPURenderPipeline;
  validation: Promise<{ readonly message: string } | null>;
} {
  device.pushErrorScope("validation");
  let pipeline: GPURenderPipeline;
  try {
    pipeline = device.createRenderPipeline(desc);
  } catch (error) {
    void device.popErrorScope().catch(() => {});
    throw error;
  }
  return { pipeline, validation: device.popErrorScope() };
}

interface CompletionGap {
  ms: number;
  swap: number;
  beforeFrameMs: number;
  beforePublishMs?: number;
  dispatchMs?: number;
  readMs: number;
  waitAndUploadMs: number;
  encodeMs: number;
  submittedMs: number;
}

export function promotionPressure(completed: number, submit: Float64Array, done: Float64Array) {
  let slow = 0;
  for (let n = completed - 1; n >= Math.max(0, completed - 8); n--) {
    const slot = n % done.length;
    if (done[slot] - submit[slot] >= 22 && ++slow >= 4) return true;
  }
  return false;
}

export function frameCadencePressure(completed: number, done: Float64Array, thresholdMs = 37): boolean {
  if (completed < 5) return false;
  let slow = 0;
  const start = Math.max(1, completed - 8);
  for (let n = completed - 1; n >= start; n--) {
    const cur = done[n % done.length]!;
    const prev = done[(n - 1) % done.length]!;
    if (cur > prev && cur - prev >= thresholdMs && ++slow >= 4) return true;
  }
  return false;
}

export class HybridPromotion {
  private _maxPromoted = Infinity;
  get maxPromoted() { return this._maxPromoted; }
  set maxPromoted(v: number) { this._maxPromoted = v; this.stats.maxPromoted = Number.isFinite(v) ? v : 0; }
  readonly stats = { preparedMs: 0, preparedHits: 0, interpreted: 0, promoted: 0, direct: 0,
    maxPromoted: 0,
    worstGap: { ms: 0, swap: 0, beforeFrameMs: 0, readMs: 0, waitAndUploadMs: 0, encodeMs: 0, submittedMs: 0 },
    longGapCount: 0, recentLongGaps: [] as CompletionGap[], reusedStagePairs: 0,
    lateStates: [] as Array<{ frame: number; ms: number; draws: number; state: string }>,
    slowValidations: [] as Array<{ frame: number; ms: number; reused: boolean; state: string }>,
    slowestState: { ms: 0, frame: 0, vertex: -1, fragment: -1, samples: 0, depth: false },
    uploadWallMs: 0, uploadYieldMs: 0, validationMsTotal: 0, validationsSettled: 0,
    uploadWriteMs: 0, longestWriteMs: 0, writeCalls: 0,
    pending: 0, active: 0, ready: 0, failed: 0, unsupported: 0, frameErrors: 0,
    rejectedRegisters: 0, rejectedOpcode: 0, rejectedProgram: 0, rejectedProgramReason: "",
    states: 0, stateErrors: 0, directDeferred: 0, directVs: 0, directPs: 0, directInterface: 0, directDepthRect: 0 };
  private jobs = new Set<Promotion>();
  private shared: Promotion[] = [];
  private starts = 0;

  setSharedVariants(variants: Promotion[]) {
    if (!this.stopped) this.shared = variants;
  }
  private stopped = false;

  completion(swap: number, prev: number, frame: number, readEnd: number, encodeStart: number,
    submitted: number, completed: number, publication?: number) {
    const ms = completed - prev;
    if (!prev || (ms <= 500 && ms <= this.stats.worstGap.ms)) return;
    const start = Math.max(prev, frame);
    const read = Math.max(prev, readEnd);
    const encode = Math.max(prev, encodeStart);
    const submit = Math.max(prev, submitted);
    const gap: CompletionGap = { ms, swap, beforeFrameMs: start - prev, readMs: read - start,
      waitAndUploadMs: encode - read, encodeMs: submit - encode, submittedMs: completed - submit };
    if (publication !== undefined && Number.isFinite(publication)) {
      const published = Math.min(start, Math.max(prev, publication));
      gap.beforePublishMs = published - prev;
      gap.dispatchMs = start - published;
    }
    if (ms > this.stats.worstGap.ms) this.stats.worstGap = gap;
    if (ms > 500) {
      this.stats.longGapCount++;
      if (this.stats.recentLongGaps.length >= 4) this.stats.recentLongGaps.shift();
      this.stats.recentLongGaps.push(gap);
    }
  }

  candidate(build: Promotion["build"], install: Promotion["install"], fail: Promotion["fail"]): Promotion {
    return { build, install, fail, started: false, score: 0, lastFrame: -1, uses: 0, frames: 0 };
  }

  use(job: Promotion, frame: number, weight: number) {
    if (job.started || this.stopped) return;
    if (job.lastFrame !== frame) job.frames++;
    job.uses++;
    job.score += weight;
    job.lastFrame = frame;
    this.jobs.add(job);
    this.stats.pending = this.jobs.size;
  }

  pump(device: GPUDevice, frame: number, limit: number, sustained = false) {
    for (const job of this.jobs) {
      if (frame - job.lastFrame > 2) {
        this.jobs.delete(job);
        job.score = job.frames = job.uses = 0;
      }
    }
    this.stats.pending = this.jobs.size;
    while (!this.stopped && this.stats.active < limit && this.stats.ready + this.stats.active < this.maxPromoted) {
      let job: Promotion | undefined;
      for (const candidate of this.jobs) {
        if (sustained && (candidate.frames < 2 || (candidate.uses < 16 && candidate.score < 65536))) continue;
        if (!job || candidate.score > job.score) job = candidate;
      }
      if (!job) break;
      if (this.starts >= 32 && this.shared.length) {
        this.starts = 0;
        void this.compile(device, this.shared.shift()!, true);
        continue;
      }
      this.starts++;
      this.jobs.delete(job);
      job.started = true;
      this.stats.pending = this.jobs.size;
      void this.compile(device, job);
    }
  }

  private async compile(device: GPUDevice, job: Promotion, shared = false) {
    this.stats.active++;
    try {
      const pl = await (shared ? validatedAsyncState(device, job.build()) : device.createRenderPipelineAsync(job.build()));
      if (!this.stopped) {
        job.install(pl);
        if (!shared) this.stats.ready++;
      }
    } catch {
      this.stats.failed++;
      if (!this.stopped) job.fail();
    } finally {
      this.stats.active--;
    }
  }

  dispose() {
    this.stopped = true;
    this.jobs.clear();
    this.shared.length = 0;
    this.stats.pending = 0;
  }
}
