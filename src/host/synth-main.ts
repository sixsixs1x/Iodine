import {
  analyzeAudioBuffer,
  fillTestToneInterleaved,
  StereoAudioRing,
  type AudioSoakMetrics,
} from "../web-runtime/audio-worklet-ring";
import {
  buildSteeredSynthSequence,
  type SynthReplayResult,
  type SynthWasmSelfTestReport,
} from "../web-runtime/synth-webgpu-worker";

interface WorkerResponse {
  id: number;
  ok: boolean;
  result?: unknown;
  error?: string;
}

interface SynthWindowApi {
  ready: Promise<{ wasmReport: SynthWasmSelfTestReport; gpuFormat: string }>;
  runReplay(presentEveryFrame?: boolean): Promise<SynthReplayResult>;
  runReplay5x(): Promise<{
    hashes: string[];
    allIdentical: boolean;
    controlHash: string;
    controlDiffers: boolean;
    gpuFormat: string;
    runs: SynthReplayResult[];
    wasmReport: SynthWasmSelfTestReport;
  }>;
  runAudioSoak(): Promise<AudioSoakMetrics>;
  toggleLiveTone(): Promise<boolean>;
}

declare global {
  interface Window {
    __IODINE_SYNTH__?: SynthWindowApi;
  }
}

const canvas = document.getElementById("screen") as HTMLCanvasElement;
const statusEl = document.getElementById("status") as HTMLElement;
const btnReplay = document.getElementById("btn-replay") as HTMLButtonElement;
const btnTone = document.getElementById("btn-tone") as HTMLButtonElement;

const worker = new Worker(new URL("../web-runtime/synth-webgpu-worker.ts", import.meta.url), {
  type: "module",
});

let nextMsgId = 1;
const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
  const msg = ev.data;
  const slot = pending.get(msg.id);
  if (!slot) return;
  pending.delete(msg.id);
  if (msg.ok) slot.resolve(msg.result);
  else slot.reject(new Error(msg.error || "worker error"));
};

worker.onerror = (ev) => {
  statusEl.textContent = `Worker error: ${ev.message}`;
};

function rpc<T>(type: string, payload: Record<string, unknown> = {}, transfer: Transferable[] = []): Promise<T> {
  const id = nextMsgId++;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve: (v) => resolve(v as T), reject });
    worker.postMessage({ id, type, ...payload }, transfer);
  });
}

let cachedWasmReport: SynthWasmSelfTestReport | null = null;

const offscreen = canvas.transferControlToOffscreen();
const wasmUrl = new URL("/synth-build/eh_synth.js", window.location.origin).href;

const ready = rpc<{ wasmReport: SynthWasmSelfTestReport; gpuFormat: string }>(
  "init",
  { canvas: offscreen, wasmUrl },
  [offscreen]
).then(async (res) => {
  cachedWasmReport = res.wasmReport;
  const first = await rpc<SynthReplayResult>("replay", { presentEveryFrame: false });
  statusEl.textContent = `ready · WASM ok · WebGPU ${res.gpuFormat} · hash ${first.frameHash.slice(0, 16)}… · leaks ${first.retirement.leaked}`;
  return res;
});

async function runReplay(presentEveryFrame = false): Promise<SynthReplayResult> {
  await ready;
  const res = await rpc<SynthReplayResult>("replay", { presentEveryFrame });
  statusEl.textContent = `Replay ${res.framesRendered}f · hash ${res.frameHash.slice(0, 16)}… · dirtySweeps ${res.dirtySweepsTotal} · leaks ${res.retirement.leaked}`;
  return res;
}

async function runReplay5x(): Promise<{
  hashes: string[];
  allIdentical: boolean;
  controlHash: string;
  controlDiffers: boolean;
  gpuFormat: string;
  runs: SynthReplayResult[];
  wasmReport: SynthWasmSelfTestReport;
}> {
  const { wasmReport, gpuFormat } = await ready;
  const primarySeq = buildSteeredSynthSequence(45);
  const controlSeq = primarySeq.map((f) => ({
    ...f,
    steer: -f.steer,
    throttle: 0.25,
    brake: 0.65,
    buttons: f.buttons ^ 0x1000,
  }));

  const runs: SynthReplayResult[] = [];
  runs.push(await rpc<SynthReplayResult>("replay", { sequence: primarySeq, presentEveryFrame: false }));
  runs.push(await rpc<SynthReplayResult>("replay", { sequence: primarySeq, presentEveryFrame: false }));
  const controlRun = await rpc<SynthReplayResult>("replay", {
    sequence: controlSeq,
    presentEveryFrame: false,
  });
  runs.push(await rpc<SynthReplayResult>("replay", { sequence: primarySeq, presentEveryFrame: false }));
  runs.push(await rpc<SynthReplayResult>("replay", { sequence: primarySeq, presentEveryFrame: false }));
  runs.push(await rpc<SynthReplayResult>("replay", { sequence: primarySeq, presentEveryFrame: false }));

  const hashes = runs.map((r) => r.frameHash);
  const allIdentical = hashes.length === 5 && hashes.every((h) => h === hashes[0]);
  const controlHash = controlRun.frameHash;
  const controlDiffers =
    typeof controlHash === "string" &&
    controlHash.length === 64 &&
    controlHash !== hashes[0] &&
    controlRun.retirement.leaked === 0;

  statusEl.textContent = `5x replay ${allIdentical ? "IDENTICAL" : "MISMATCH"} · hash ${hashes[0].slice(0, 16)}… · leaks ${runs[4].retirement.leaked}`;
  return { hashes, allIdentical, controlHash, controlDiffers, gpuFormat, runs, wasmReport };
}

async function runAudioSoak(): Promise<AudioSoakMetrics> {
  const sampleRate = 48000;
  const videoFrames = 3600;
  const targetQuanta = (videoFrames * (sampleRate / 60)) / 128;

  const detFrames = sampleRate;
  const detChunk = 12288;
  const detRing = new StereoAudioRing(16384);
  detRing.reset();
  const detScratch = new Float32Array(detChunk * 2);
  const offCtx = new OfflineAudioContext(2, detFrames, sampleRate);
  await offCtx.audioWorklet.addModule("/synth-audio-worklet.js");
  const offNode = new AudioWorkletNode(offCtx, "tone-ring-processor", {
    numberOfInputs: 0,
    numberOfOutputs: 1,
    outputChannelCount: [2],
    processorOptions: {
      sab: detRing.sab,
      capacityFrames: detRing.capacityFrames,
      gain: 1.0,
      muted: false,
    },
  });
  offNode.connect(offCtx.destination);
  let detProduced = 0;
  const pushDet = (count: number) => {
    const n = Math.min(count, detFrames - detProduced);
    if (n <= 0) return;
    fillTestToneInterleaved(detScratch, detProduced, n, sampleRate, 0.32);
    const pushed = detRing.pushInterleaved(detScratch, n);
    if (pushed !== n) throw new Error(`Offline ring push short: ${pushed}/${n}`);
    detProduced += n;
  };
  pushDet(detChunk);
  for (let pos = detChunk; pos < detFrames; pos += detChunk) {
    void offCtx.suspend(pos / sampleRate).then(() => {
      pushDet(detChunk);
      void offCtx.resume();
    });
  }
  const renderedDet = await offCtx.startRendering();
  const detL = renderedDet.getChannelData(0);
  const detR = renderedDet.getChannelData(1);
  const detMetrics = analyzeAudioBuffer(detL, detR, sampleRate, detRing.underruns(), detRing.quanta(), 60);
  const detInterleaved = new Float32Array(detFrames * 2);
  for (let i = 0; i < detFrames; i++) {
    detInterleaved[i * 2] = detL[i];
    detInterleaved[i * 2 + 1] = detR[i];
  }
  const pcmDigest = await crypto.subtle.digest("SHA-256", new Uint8Array(detInterleaved.buffer));
  const deterministicPcmHash = Array.from(new Uint8Array(pcmDigest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");

  const rtRing = new StereoAudioRing(16384);
  rtRing.reset();
  const rtCtx = new AudioContext({ sampleRate, latencyHint: 0.1 });
  await rtCtx.suspend();
  await rtCtx.audioWorklet.addModule("/synth-audio-worklet.js");

  const producerWorker = new Worker(
    new URL("../web-runtime/synth-audio-producer-worker.ts", import.meta.url),
    { type: "module" }
  );
  await new Promise<void>((resolve, reject) => {
    producerWorker.onmessage = (ev: MessageEvent) => {
      if ((ev.data as { type?: string })?.type === "started") resolve();
    };
    producerWorker.onerror = (ev) => reject(new Error(`Audio producer worker error: ${ev.message}`));
    producerWorker.postMessage({
      type: "start",
      sab: rtRing.sab,
      capacityFrames: rtRing.capacityFrames,
      sampleRate,
      gain: 0.32,
      fadeInMs: 0,
      intervalMs: 10,
    });
  });

  const rtNode = new AudioWorkletNode(rtCtx, "tone-ring-processor", {
    numberOfInputs: 0,
    numberOfOutputs: 1,
    outputChannelCount: [2],
    processorOptions: {
      sab: rtRing.sab,
      capacityFrames: rtRing.capacityFrames,
      gain: 1.0,
      muted: false,
    },
  });
  rtNode.connect(rtCtx.destination);

  const t0 = performance.now();
  const c0 = rtCtx.currentTime;
  await rtCtx.resume();

  let stats: {
    samplesRendered: number;
    clips: number;
    seamJumps: number;
    nanCount: number;
    maxAbs: number;
    maxDelta: number;
    rms: number;
    zeroCrossings: number;
    underruns: number;
    quanta: number;
  };
  try {
    stats = await new Promise((resolve, reject) => {
      let settled = false;
      let statsRequested = false;
      const timeoutId = setTimeout(() => {
        if (settled) return;
        settled = true;
        clearInterval(pollId);
        reject(new Error(`Real-time AudioContext soak timed out at quanta=${rtRing.quanta()}`));
      }, 90000);

      rtNode.port.onmessage = (ev: MessageEvent) => {
        const d = ev.data as {
          type?: string;
          samplesRendered: number;
          clips: number;
          seamJumps: number;
          nanCount: number;
          maxAbs: number;
          maxDelta: number;
          rms: number;
          zeroCrossings: number;
          underruns: number;
          quanta: number;
        };
        if (d?.type === "stats" && !settled) {
          settled = true;
          clearInterval(pollId);
          clearTimeout(timeoutId);
          resolve(d);
        }
      };

      const pollId = setInterval(() => {
        if (!statsRequested && rtRing.quanta() >= targetQuanta) {
          statsRequested = true;
          rtNode.port.postMessage({ type: "getStats", reqId: 1 });
        }
      }, 20);
    });
  } finally {
    producerWorker.postMessage({ type: "stop" });
    producerWorker.terminate();
  }

  const elapsedMs = performance.now() - t0;
  const audioContextTimeSec = rtCtx.currentTime - c0;
  await rtCtx.close();

  return {
    mode: "realtime-audiocontext",
    sampleRate,
    videoFramesEquivalent: videoFrames,
    totalSamplesPerChannel: stats.samplesRendered,
    quantaProcessed: stats.quanta,
    underruns: stats.underruns,
    clips: stats.clips,
    seamJumps: stats.seamJumps,
    nanCount: stats.nanCount,
    maxAbs: stats.maxAbs,
    maxDelta: stats.maxDelta,
    rms: stats.rms,
    zeroCrossings: stats.zeroCrossings,
    elapsedMs,
    audioContextTimeSec,
    ringWraps: Math.floor(stats.samplesRendered / rtRing.capacityFrames),
    deterministicPcmHash,
    deterministicFrames: detMetrics.totalSamplesPerChannel,
    deterministicUnderruns: detMetrics.underruns + detMetrics.clips + detMetrics.seamJumps + detMetrics.nanCount,
  };
}

let liveAudioCtx: AudioContext | null = null;
let liveProducerWorker: Worker | null = null;
let liveStatusTimer: ReturnType<typeof setInterval> | null = null;
let liveRing: StereoAudioRing | null = null;
let liveToneOn = false;
let liveToneBusy = false;

async function toggleLiveTone(): Promise<boolean> {
  if (liveToneBusy) return liveToneOn;
  liveToneBusy = true;
  try {
    if (liveToneOn) {
      liveToneOn = false;
      if (liveStatusTimer !== null) {
        clearInterval(liveStatusTimer);
        liveStatusTimer = null;
      }
      if (liveProducerWorker) {
        liveProducerWorker.postMessage({ type: "stop" });
        liveProducerWorker.terminate();
        liveProducerWorker = null;
      }
      if (liveAudioCtx) {
        await liveAudioCtx.close();
        liveAudioCtx = null;
      }
      liveRing = null;
      btnTone.textContent = "Tone: Off";
      return false;
    }

    const ctx = new AudioContext({ latencyHint: 0.1 });
    await ctx.suspend();
    const sr = ctx.sampleRate;
    await ctx.audioWorklet.addModule("/synth-audio-worklet.js");
    const ring = new StereoAudioRing(32768);
    ring.reset();

    const pWorker = new Worker(
      new URL("../web-runtime/synth-audio-producer-worker.ts", import.meta.url),
      { type: "module" }
    );
    await new Promise<void>((resolve, reject) => {
      pWorker.onmessage = (ev: MessageEvent) => {
        if ((ev.data as { type?: string })?.type === "started") resolve();
      };
      pWorker.onerror = (ev) => reject(new Error(`Audio producer worker error: ${ev.message}`));
      pWorker.postMessage({
        type: "start",
        sab: ring.sab,
        capacityFrames: ring.capacityFrames,
        sampleRate: sr,
        gain: 0.26,
        fadeInMs: 25,
        intervalMs: 10,
      });
    });

    const node = new AudioWorkletNode(ctx, "tone-ring-processor", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      processorOptions: {
        sab: ring.sab,
        capacityFrames: ring.capacityFrames,
        gain: 1.0,
        muted: false,
      },
    });
    let liveSeams = 0;
    node.port.onmessage = (ev: MessageEvent) => {
      const d = ev.data as { type?: string; seamJumps?: number };
      if (d?.type === "stats" && typeof d.seamJumps === "number") {
        liveSeams = d.seamJumps;
      }
    };
    node.connect(ctx.destination);

    await ctx.resume();
    liveAudioCtx = ctx;
    liveProducerWorker = pWorker;
    liveRing = ring;
    liveToneOn = true;
    btnTone.textContent = "Tone: On";
    const bufMs = Math.round((ctx.baseLatency || 0) * 1000);
    liveStatusTimer = setInterval(() => {
      if (liveRing) {
        node.port.postMessage({ type: "getStats", reqId: 0 });
        statusEl.textContent = `Tone live (${sr} Hz, ${bufMs} ms buf) · quanta ${liveRing.quanta()} · underruns ${liveRing.underruns()} · seams ${liveSeams}`;
      }
    }, 250);
    return true;
  } finally {
    liveToneBusy = false;
  }
}

btnReplay.addEventListener("click", () => {
  void runReplay(true);
});

btnTone.addEventListener("click", () => {
  void toggleLiveTone();
});

window.__IODINE_SYNTH__ = {
  ready,
  runReplay,
  runReplay5x,
  runAudioSoak,
  toggleLiveTone,
};

void ready.catch((err) => {
  statusEl.textContent = `init failed: ${err instanceof Error ? err.message : String(err)}`;
  if (!cachedWasmReport) console.error("[iodine-synth]", err);
});
