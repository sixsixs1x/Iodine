export const RING_HEADER_BYTES = 16;
export const RING_IDX_WRITE = 0;
export const RING_IDX_READ = 1;
export const RING_IDX_UNDERRUNS = 2;
export const RING_IDX_QUANTA = 3;

export interface AudioSoakMetrics {
  mode?: "offline-audiocontext" | "realtime-audiocontext";
  sampleRate: number;
  videoFramesEquivalent: number;
  totalSamplesPerChannel: number;
  quantaProcessed: number;
  underruns: number;
  clips: number;
  seamJumps: number;
  nanCount: number;
  maxAbs: number;
  maxDelta: number;
  rms: number;
  zeroCrossings: number;
  elapsedMs?: number;
  audioContextTimeSec?: number;
  ringWraps?: number;
  deterministicPcmHash?: string;
  deterministicFrames?: number;
  deterministicUnderruns?: number;
}

export class StereoAudioRing {
  readonly sab: SharedArrayBuffer;
  readonly capacityFrames: number;
  readonly header: Int32Array;
  readonly pcm: Float32Array;

  constructor(capacityFrames = 16384, existingSab?: SharedArrayBuffer) {
    if ((capacityFrames & (capacityFrames - 1)) !== 0 || capacityFrames < 256) {
      throw new Error(`capacityFrames must be a power of 2 >= 256, got ${capacityFrames}`);
    }
    this.capacityFrames = capacityFrames;
    const totalBytes = RING_HEADER_BYTES + capacityFrames * 2 * Float32Array.BYTES_PER_ELEMENT;
    if (existingSab) {
      if (existingSab.byteLength !== totalBytes) {
        throw new Error(`SharedArrayBuffer size mismatch: got ${existingSab.byteLength}, expected ${totalBytes}`);
      }
      this.sab = existingSab;
    } else {
      this.sab = new SharedArrayBuffer(totalBytes);
    }
    this.header = new Int32Array(this.sab, 0, 4);
    this.pcm = new Float32Array(this.sab, RING_HEADER_BYTES, capacityFrames * 2);
  }

  availableToRead(): number {
    const w = Atomics.load(this.header, RING_IDX_WRITE);
    const r = Atomics.load(this.header, RING_IDX_READ);
    return Math.max(0, (w - r) | 0);
  }

  availableToWrite(): number {
    return Math.max(0, this.capacityFrames - this.availableToRead());
  }

  underruns(): number {
    return Atomics.load(this.header, RING_IDX_UNDERRUNS);
  }

  quanta(): number {
    return Atomics.load(this.header, RING_IDX_QUANTA);
  }

  reset(): void {
    Atomics.store(this.header, RING_IDX_WRITE, 0);
    Atomics.store(this.header, RING_IDX_READ, 0);
    Atomics.store(this.header, RING_IDX_UNDERRUNS, 0);
    Atomics.store(this.header, RING_IDX_QUANTA, 0);
    this.pcm.fill(0);
  }

  pushInterleaved(interleaved: Float32Array, frameCount: number): number {
    const free = this.availableToWrite();
    const n = Math.min(frameCount, free);
    if (n <= 0) return 0;
    const mask = this.capacityFrames - 1;
    let w = Atomics.load(this.header, RING_IDX_WRITE);
    for (let i = 0; i < n; i++) {
      const slot = ((w + i) & mask) * 2;
      this.pcm[slot] = interleaved[i * 2];
      this.pcm[slot + 1] = interleaved[i * 2 + 1];
    }
    Atomics.store(this.header, RING_IDX_WRITE, w + n);
    return n;
  }
}

export function fillTestToneInterleaved(
  out: Float32Array,
  startSample: number,
  frameCount: number,
  sampleRate: number,
  gain = 0.32
): void {
  const w1 = (2 * Math.PI * 440) / sampleRate;
  const w2 = (2 * Math.PI * 660) / sampleRate;
  for (let i = 0; i < frameCount; i++) {
    const t = startSample + i;
    const l = gain * (0.78 * Math.sin(w1 * t) + 0.22 * Math.sin(w2 * t));
    const r = gain * (0.78 * Math.sin(w1 * t + 0.08) + 0.22 * Math.sin(w2 * t - 0.06));
    out[i * 2] = l;
    out[i * 2 + 1] = r;
  }
}

export function analyzeAudioBuffer(
  left: Float32Array,
  right: Float32Array,
  sampleRate: number,
  underruns: number,
  quantaProcessed: number,
  videoFramesEquivalent: number
): AudioSoakMetrics {
  const n = Math.min(left.length, right.length);
  let clips = 0;
  let seamJumps = 0;
  let nanCount = 0;
  let maxAbs = 0;
  let maxDelta = 0;
  let sumSq = 0;
  let zeroCrossings = 0;

  const SEAM_THRESHOLD = 0.12;
  let prevL = n > 0 ? left[0] : 0;
  let prevR = n > 0 ? right[0] : 0;

  for (let i = 0; i < n; i++) {
    const l = left[i];
    const r = right[i];
    if (!Number.isFinite(l) || !Number.isFinite(r)) {
      nanCount++;
      continue;
    }
    const al = Math.abs(l);
    const ar = Math.abs(r);
    if (al > maxAbs) maxAbs = al;
    if (ar > maxAbs) maxAbs = ar;
    if (al >= 0.99 || ar >= 0.99) clips++;
    sumSq += 0.5 * (l * l + r * r);
    if (i > 0) {
      const dl = Math.abs(l - prevL);
      const dr = Math.abs(r - prevR);
      const dm = dl > dr ? dl : dr;
      if (dm > maxDelta) maxDelta = dm;
      if (dm > SEAM_THRESHOLD) seamJumps++;
      if (prevL <= 0 && l > 0) zeroCrossings++;
    }
    prevL = l;
    prevR = r;
  }

  return {
    sampleRate,
    videoFramesEquivalent,
    totalSamplesPerChannel: n,
    quantaProcessed,
    underruns,
    clips,
    seamJumps,
    nanCount,
    maxAbs,
    maxDelta,
    rms: n > 0 ? Math.sqrt(sumSq / n) : 0,
    zeroCrossings,
  };
}
