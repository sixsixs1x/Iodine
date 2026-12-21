import { WebGpuExecutor , type PipeRecipe } from "./webgpu-executor";

let executor: WebGpuExecutor | null = null;
let stopped = false;
let pendingSnapshotReqId: number | null = null;
let frameLoopPromise: Promise<void> | null = null;
let pipeFlushTimer: ReturnType<typeof setInterval> | null = null;
let activeIpcI32: Int32Array | null = null;

interface InitMessage {
  type: "init";
  hybrid?: boolean;
  canvas: OffscreenCanvas | null;
  wasmBuffer: SharedArrayBuffer;
  wasmMemory?: WebAssembly.Memory;
  ipcByteOffset: number;
  pipeExactFallback?: boolean;
  waitForColdPipelines?: boolean;
  pipeConcurrency?: number;
  pipeWaitBudgetMs?: number;
  simSerialCompileMs?: number;
  pipePriority?: boolean;
  mips?: boolean;
  pipeAdaptive?: boolean;
  pipeLowAudioCap?: number;
  recordPipes?: boolean;
  audioRingByteOffset?: number;
  prepare?: { recipes: PipeRecipe[]; shaders: Record<string, string> };
}

interface CaptureMessage {
  type: "capture";
  reqId: number;
}

interface StatsMessage {
  type: "stats";
  reqId: number;
  afterCompletion?: number;
  resetWindowMax?: boolean;
  resetWindow?: boolean;
}

interface SnapshotMessage {
  type: "snapshot";
  reqId: number;
}

interface ProbeRoiMessage {
  type: "probe_roi";
  reqId: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

interface StopMessage {
  type: "stop";
  reqId?: number;
}

interface WarmMessage {
  type: "warm";
  recipes: PipeRecipe[];
  shaders: Record<string, string>;
}

type WorkerMsg = InitMessage | CaptureMessage | StatsMessage | SnapshotMessage | ProbeRoiMessage | StopMessage | WarmMessage;

async function runFrameLoop(wasmBuffer: SharedArrayBuffer, ipcByteOffset: number): Promise<void> {
  const ipcI32 = new Int32Array(wasmBuffer, ipcByteOffset, 16);
  activeIpcI32 = ipcI32;
  const ipcU32 = new Uint32Array(wasmBuffer, ipcByteOffset, 16);
  const memU8 = new Uint8Array(wasmBuffer);
  const memU32 = new Uint32Array(wasmBuffer);
  const yieldChannel = new MessageChannel();
  const yieldMacrotask = () =>
    new Promise<void>((resolve) => {
      yieldChannel.port1.onmessage = () => resolve();
      yieldChannel.port2.postMessage(null);
    });

  const stamp = executor?.stats.hybrid ? new Float64Array(wasmBuffer, ipcByteOffset + 40, 1) : null;
  Atomics.store(ipcI32, 15, stamp ? 1 : 0);
  Atomics.store(ipcI32, 0, 0);
  Atomics.notify(ipcI32, 0, 1);

  while (!stopped) {
    const st = Atomics.load(ipcI32, 0);
    if (st < 0) break;
    if (st === 1 && executor) {
      const publication = stamp && stamp[0] > 0 ? stamp[0] - performance.timeOrigin : undefined;
      const cmdPtr = ipcU32[1]!;
      const cmdDwords = ipcU32[2]!;
      const swapIdx = ipcU32[6]!;
      let released = false;
      const releaseCp = () => {
        if (!released) {
          released = true;
          Atomics.store(ipcI32, 0, 0);
          Atomics.notify(ipcI32, 0, 1);
        }
      };
      try {
        const slot = executor.waitForFrameSlot();
        if (slot) await slot;
        if (publication === undefined) {
          await executor.executeFrame(memU8, memU32, cmdPtr, cmdDwords, swapIdx, releaseCp);
        } else {
          await executor.executeFrame(memU8, memU32, cmdPtr, cmdDwords, swapIdx, releaseCp, publication);
        }
      } catch (err) {
        if (executor.stats.hybrid) executor.stats.hybrid.frameErrors++;
        console.error("[webgpu-worker] executeFrame error:", err);
        executor.abandonOcclusionQueries(memU32, cmdPtr, released ? 0 : cmdDwords);
      }
      releaseCp();
      if (pendingSnapshotReqId !== null && executor && executor.hasPendingSnapshot()) {
        const reqId = pendingSnapshotReqId;
        pendingSnapshotReqId = null;
        let cap: Awaited<ReturnType<WebGpuExecutor["capturePresentRgba"]>> | null = null;
        try {
          cap = await executor.capturePresentRgba();
        } catch {
          cap = null;
        }
        const snap = await executor.awaitLastSnapshot();
        if (snap) {
          const transfers: Transferable[] = [snap];
          if (cap) transfers.push(cap.rgba.buffer as ArrayBuffer);
          workerScope.postMessage(
            {
              type: "snapshot_result",
              reqId,
              buffer: snap,
              capture: cap
                ? {
                    swapIdx,
                    width: cap.width,
                    height: cap.height,
                    sha256: cap.sha256,
                    nonBlackRatio: cap.nonBlackRatio,
                    rgbaBuffer: cap.rgba.buffer,
                    stats: { ...executor.stats },
                  }
                : null,
            },
            transfers
          );
        } else {
          workerScope.postMessage({ type: "snapshot_result", reqId, error: "snapshot readback failed" });
        }
      }
      await yieldMacrotask();
      continue;
    }

    const waitRes = Atomics.waitAsync(ipcI32, 0, 0, 50);
    if (waitRes.async) {
      await waitRes.value;
    }
  }
  if (stopped) {
    Atomics.store(ipcI32, 0, -1);
    Atomics.notify(ipcI32, 0, 1);
  }
}

const workerScope = self as unknown as {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(type: "message", listener: (ev: MessageEvent<WorkerMsg>) => void): void;
};

workerScope.addEventListener("message", async (ev: MessageEvent<WorkerMsg>) => {
  const msg = ev.data;
  if (msg.type === "init") {
    try {
      executor = new WebGpuExecutor();
      if (msg.hybrid) executor.enableHybrid();
      executor.pipeExactFallback = msg.pipeExactFallback ?? "auto";
      executor.waitForColdPipelines = msg.waitForColdPipelines ?? true;
      executor.waitForWarmDemand = executor.waitForColdPipelines && msg.pipeWaitBudgetMs === undefined;
      if (typeof msg.pipeConcurrency === "number") executor.maxConcurrentPipelineCompiles = msg.pipeConcurrency;
      if (typeof msg.pipeWaitBudgetMs === "number" && Number.isFinite(msg.pipeWaitBudgetMs)) {
        executor.pipeWaitBudgetMs = Math.max(1, Math.min(msg.pipeWaitBudgetMs, WebGpuExecutor.liveWaitLimitMs));
      }
      if (typeof msg.simSerialCompileMs === "number") executor.simSerialCompileMs = msg.simSerialCompileMs;
      if (typeof msg.pipePriority === "boolean") executor.pipeCompilePriority = msg.pipePriority;
      if (typeof msg.mips === "boolean") executor.enableMips = msg.mips;
      if (typeof msg.pipeAdaptive === "boolean") executor.pipeAdaptive = msg.pipeAdaptive;
      if (typeof msg.pipeLowAudioCap === "number") executor.pipeCompileLowAudioCap = msg.pipeLowAudioCap;
      if (msg.recordPipes && !msg.hybrid) {
        let recBuf: PipeRecipe[] = [];
        let shBuf: Record<string, string> = {};
        executor.pipeRecipeSink = (r, sh) => {
          recBuf.push(r);
          Object.assign(shBuf, sh);
        };
        pipeFlushTimer = setInterval(() => {
          if (recBuf.length === 0) return;
          workerScope.postMessage({ type: "pipe_recipes", recipes: recBuf, shaders: shBuf });
          recBuf = [];
          shBuf = {};
        }, 1000);
      }
      if (typeof msg.audioRingByteOffset === "number" && msg.audioRingByteOffset > 0) {
        executor.attachAudioRing(msg.wasmBuffer, msg.audioRingByteOffset);
      }
      await executor.init(msg.canvas, (m) => {
        workerScope.postMessage({ type: "log", message: m });
      });
      if (msg.wasmMemory) {
        executor.attachSharedWasmMemory(msg.wasmMemory);
      }
      if (msg.hybrid) {
        await executor.prepareInterpreter(true, (ready, total) =>
          workerScope.postMessage({ type: "prepare_progress", ready, total }));
      } else if (msg.prepare) {
        const total = msg.prepare.recipes.length;
        await executor.preparePipelines(msg.prepare.recipes, msg.prepare.shaders, (ready) =>
          workerScope.postMessage({ type: "prepare_progress", ready, total }));
      }
      workerScope.postMessage({
        type: "ready",
        hasBc: executor.stats.hasBcCompression,
        adapterInfo: executor.stats.adapterInfo,
      });
      frameLoopPromise = runFrameLoop(msg.wasmBuffer, msg.ipcByteOffset);
    } catch (err) {
      workerScope.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  } else if (msg.type === "capture") {
    if (!executor) {
      workerScope.postMessage({ type: "capture_result", reqId: msg.reqId, error: "not initialized" });
      return;
    }
    try {
      const cap = await executor.capturePresentRgba();
      workerScope.postMessage(
        {
          type: "capture_result",
          reqId: msg.reqId,
          width: cap.width,
          height: cap.height,
          sha256: cap.sha256,
          nonBlackRatio: cap.nonBlackRatio,
          rgbaBuffer: cap.rgba.buffer,
          stats: { ...executor.stats },
        },
        [cap.rgba.buffer as ArrayBuffer]
      );
    } catch (err) {
      workerScope.postMessage({
        type: "capture_result",
        reqId: msg.reqId,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  } else if (msg.type === "warm") {
    const n = executor && !executor.stats.hybrid ? executor.warmPipelines(msg.recipes, msg.shaders) : 0;
    workerScope.postMessage({ type: "log", message: "[webgpu] warm pipeline cache: queued " + n + " of " + msg.recipes.length + " recipes" });
  } else if (msg.type === "stats") {
    let snap: Record<string, unknown> | null = null;
    if (executor) {
      executor.refreshQueueGauges();
      snap = { ...executor.stats, clockOrigin: performance.timeOrigin, acquiredMs: performance.now() };
      if (msg.afterCompletion !== undefined) snap.completions = executor.completionHistory(msg.afterCompletion);
      if (msg.resetWindowMax || msg.resetWindow) executor.stats.timeGpuDoneMsWindowMax = 0;
    }
    workerScope.postMessage({
      type: "stats_result",
      reqId: msg.reqId,
      stats: snap,
    });
  } else if (msg.type === "probe_roi") {
    if (!executor) {
      workerScope.postMessage({ type: "probe_roi_result", reqId: msg.reqId, error: "not initialized" });
      return;
    }
    try {
      const roi = await executor.capturePresentRoi(msg.x, msg.y, msg.w, msg.h);
      if (!roi) {
        workerScope.postMessage({ type: "probe_roi_result", reqId: msg.reqId, error: "superseded" });
        return;
      }
      workerScope.postMessage(
        {
          type: "probe_roi_result",
          reqId: msg.reqId,
          width: roi.width,
          height: roi.height,
          rgbaBuffer: roi.rgba.buffer,
        },
        [roi.rgba.buffer as ArrayBuffer]
      );
    } catch (err) {
      workerScope.postMessage({
        type: "probe_roi_result",
        reqId: msg.reqId,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  } else if (msg.type === "snapshot") {
    if (!executor) {
      workerScope.postMessage({ type: "snapshot_result", reqId: msg.reqId, error: "not initialized" });
      return;
    }
    pendingSnapshotReqId = msg.reqId;
    executor.armFrameSnapshot();
  } else if (msg.type === "stop") {
    stopped = true;
    if (pipeFlushTimer !== null) {
      clearInterval(pipeFlushTimer);
      pipeFlushTimer = null;
    }
    if (activeIpcI32 && Atomics.compareExchange(activeIpcI32, 0, 0, -1) === 0) {
      Atomics.notify(activeIpcI32, 0, 1);
    }
    if (frameLoopPromise) {
      try {
        await frameLoopPromise;
      } catch {
      }
      frameLoopPromise = null;
    }
    let finalStats: Record<string, unknown> | null = null;
    if (executor) {
      executor.dispose();
      finalStats = { ...executor.stats };
      executor = null;
    }
    workerScope.postMessage({ type: "stopped", reqId: msg.reqId, stats: finalStats });
  }
});
