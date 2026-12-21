declare class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor(options?: { processorOptions?: Record<string, unknown> });
  process(
    inputs: Float32Array[][],
    outputs: Float32Array[][],
    parameters: Record<string, Float32Array>
  ): boolean;
}
declare const currentTime: number;
declare function registerProcessor(name: string, processorCtor: typeof AudioWorkletProcessor): void;

const RING_IDX_WRITE = 0;
const RING_IDX_READ = 1;
const RING_IDX_UNDERRUNS = 2;
const RING_IDX_QUANTA = 3;

interface AudioWorkletOptions {
  sab: SharedArrayBuffer;
  byteOffset: number;
  capacityFrames?: number;
  prefillFrames?: number;
  gain?: number;
}

class EhAudioProcessor extends AudioWorkletProcessor {
  private readonly header: Int32Array;
  private readonly pcm: Float32Array;
  private readonly capacity: number;
  private readonly mask: number;
  private readonly prefillFrames: number;
  private gain: number;
  private primed = false;
  private consecutiveUnderruns = 0;
  private sustainedUnderruns = 0;
  private underrunsAfterPrime = 0;
  private quantaAfterPrime = 0;
  private consumedQuantaAfterPrime = 0;
  private nonZeroQuanta = 0;
  private maxAbs = 0;
  private lastL = 0;
  private lastR = 0;
  private trims = 0;
  private trimmedFrames = 0;
  private boundaryJumps = 0;
  private minAvail = 0x7fffffff;
  private maxAvail = 0;
  private readonly histAvail = new Int32Array(4096);
  private readonly histFlags = new Uint8Array(4096);
  private readonly histTime = new Float64Array(4096);
  private histHead = 0;

  constructor(options?: { processorOptions?: Record<string, unknown> }) {
    super(options);
    const opts = (options?.processorOptions ?? {}) as unknown as AudioWorkletOptions;
    const cap = opts.capacityFrames ?? 32768;
    this.capacity = cap;
    this.mask = cap - 1;
    this.prefillFrames = opts.prefillFrames ?? 8192;
    this.gain = typeof opts.gain === "number" ? opts.gain : 1.0;
    this.header = new Int32Array(opts.sab, opts.byteOffset, 4);
    this.pcm = new Float32Array(opts.sab, opts.byteOffset + 16, cap * 2);

    this.port.onmessage = (ev: MessageEvent) => {
      const msg = ev.data as { type?: string; value?: number; reqId?: number };
      if (!msg) return;
      if (msg.type === "volume" && typeof msg.value === "number") {
        this.gain = Math.max(0, Math.min(1.5, msg.value));
      } else if (msg.type === "drainTest" && typeof msg.value === "number") {
        const w = Atomics.load(this.header, RING_IDX_WRITE);
        const r = Atomics.load(this.header, RING_IDX_READ);
        const skip = Math.max(0, Math.min(msg.value | 0, (w - r) | 0));
        Atomics.store(this.header, RING_IDX_READ, (r + skip) | 0);
        Atomics.notify(this.header, RING_IDX_READ, 1);
        this.port.postMessage({ type: "drainTest", reqId: msg.reqId, skipped: skip });
      } else if (msg.type === "trace") {
        const n = Math.min(this.histHead, 4096);
        const avail = new Int32Array(n);
        const flags = new Uint8Array(n);
        const times = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          const s = (this.histHead - n + i) & 4095;
          avail[i] = this.histAvail[s];
          flags[i] = this.histFlags[s];
          times[i] = this.histTime[s];
        }
        this.port.postMessage({
          type: "trace",
          reqId: msg.reqId,
          currentTime,
          quanta: this.histHead,
          avail: Array.from(avail),
          flags: Array.from(flags),
          time: Array.from(times),
        });
      } else if (msg.type === "stats") {
        this.port.postMessage({
          type: "stats",
          reqId: msg.reqId,
          primed: this.primed,
          quanta: Atomics.load(this.header, RING_IDX_QUANTA),
          quantaAfterPrime: this.quantaAfterPrime,
          consumedQuantaAfterPrime: this.consumedQuantaAfterPrime,
          underruns: this.underrunsAfterPrime,
          sustainedUnderruns: this.sustainedUnderruns,
          nonZeroQuanta: this.nonZeroQuanta,
          maxAbs: this.maxAbs,
          bufferedFrames:
            (Atomics.load(this.header, RING_IDX_WRITE) - Atomics.load(this.header, RING_IDX_READ)) | 0,
          trims: this.trims,
          trimmedFrames: this.trimmedFrames,
          boundaryJumps: this.boundaryJumps,
          minBufferedSinceLast: this.minAvail === 0x7fffffff ? -1 : this.minAvail,
          maxBufferedSinceLast: this.maxAvail,
          currentTime,
        });
        this.minAvail = 0x7fffffff;
        this.maxAvail = 0;
      }
    };
  }

  private pushHist(avail: number, flags: number): void {
    const s = this.histHead & 4095;
    this.histAvail[s] = avail;
    this.histFlags[s] = flags;
    this.histTime[s] = currentTime;
    this.histHead++;
  }

  process(_inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const out = outputs[0];
    if (!out || out.length < 2) return true;
    const outL = out[0];
    const outR = out[1];
    const n = outL.length;

    const w = Atomics.load(this.header, RING_IDX_WRITE);
    let r = Atomics.load(this.header, RING_IDX_READ);
    let avail = (w - r) | 0;

    if (!this.primed) {
      if (avail < this.prefillFrames) {
        outL.fill(0);
        outR.fill(0);
        return true;
      }
      this.primed = true;
    }

    Atomics.add(this.header, RING_IDX_QUANTA, 1);
    this.quantaAfterPrime++;

    const maxAvail = (this.capacity * 3) >>> 2;
    let hflags = 0;
    if (avail > maxAvail) {
      hflags |= 4;
      const target = Math.max(8192, this.capacity >>> 1);
      this.trims++;
      this.trimmedFrames += avail - target;
      r = (w - target) | 0;
      avail = target;
    }
    if (avail < this.minAvail) this.minAvail = avail;
    if (avail > this.maxAvail) this.maxAvail = avail;

    if (avail < n) {
      this.pushHist(avail, hflags | 1);
      this.underrunsAfterPrime++;
      Atomics.add(this.header, RING_IDX_UNDERRUNS, 1);
      this.consecutiveUnderruns++;
      if (this.consecutiveUnderruns === 4) {
        this.sustainedUnderruns++;
      }
      let l = this.lastL;
      let rVal = this.lastR;
      for (let i = 0; i < n; i++) {
        l *= 0.92;
        rVal *= 0.92;
        outL[i] = l;
        outR[i] = rVal;
      }
      this.lastL = l;
      this.lastR = rVal;
      return true;
    }

    this.consecutiveUnderruns = 0;
    this.consumedQuantaAfterPrime++;
    const g = this.gain;
    const mask = this.mask;
    const pcm = this.pcm;
    let peak = 0;
    {
      const s0 = ((r & mask) * 2) | 0;
      const dl = pcm[s0] * g - this.lastL;
      const dr = pcm[s0 + 1] * g - this.lastR;
      if (dl > 0.5 || dl < -0.5 || dr > 0.5 || dr < -0.5) {
        this.boundaryJumps++;
        hflags |= 2;
      }
    }
    for (let i = 0; i < n; i++) {
      const slot = ((r + i) & mask) * 2;
      const l = pcm[slot] * g;
      const rv = pcm[slot + 1] * g;
      outL[i] = l;
      outR[i] = rv;
      const al = l < 0 ? -l : l;
      const ar = rv < 0 ? -rv : rv;
      if (al > peak) peak = al;
      if (ar > peak) peak = ar;
    }
    this.lastL = outL[n - 1];
    this.lastR = outR[n - 1];
    if (peak > this.maxAbs) this.maxAbs = peak;
    if (peak > 1e-4) {
      this.nonZeroQuanta++;
      hflags |= 8;
    }
    this.pushHist(avail, hflags);

    Atomics.store(this.header, RING_IDX_READ, (r + n) | 0);
    Atomics.notify(this.header, RING_IDX_READ, 1);
    return true;
  }
}

registerProcessor("eh-audio", EhAudioProcessor);
export {};
