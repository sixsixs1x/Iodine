const RING_HEADER_BYTES = 16;
const RING_IDX_WRITE = 0;
const RING_IDX_READ = 1;
const RING_IDX_UNDERRUNS = 2;
const RING_IDX_QUANTA = 3;
const SEAM_THRESHOLD = 0.12;

class ToneRingProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options && options.processorOptions ? options.processorOptions : {};
    this.sab = opts.sab || null;
    this.capacityFrames = opts.capacityFrames || 0;
    this.mask = this.capacityFrames > 0 ? this.capacityFrames - 1 : 0;
    this.header = this.sab ? new Int32Array(this.sab, 0, 4) : null;
    this.pcm = this.sab ? new Float32Array(this.sab, RING_HEADER_BYTES, this.capacityFrames * 2) : null;
    this.gain = typeof opts.gain === "number" ? opts.gain : 1.0;
    this.muted = Boolean(opts.muted);

    this.samplesRendered = 0;
    this.clips = 0;
    this.seamJumps = 0;
    this.nanCount = 0;
    this.maxAbs = 0;
    this.maxDelta = 0;
    this.sumSq = 0;
    this.zeroCrossings = 0;
    this.hasPrev = false;
    this.prevL = 0;
    this.prevR = 0;

    this.port.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === "setMuted") this.muted = Boolean(msg.muted);
      if (msg.type === "setGain" && typeof msg.gain === "number") this.gain = msg.gain;
      if (msg.type === "getStats") {
        this.port.postMessage({
          type: "stats",
          reqId: msg.reqId ?? 0,
          samplesRendered: this.samplesRendered,
          clips: this.clips,
          seamJumps: this.seamJumps,
          nanCount: this.nanCount,
          maxAbs: this.maxAbs,
          maxDelta: this.maxDelta,
          rms: this.samplesRendered > 0 ? Math.sqrt(this.sumSq / this.samplesRendered) : 0,
          zeroCrossings: this.zeroCrossings,
          underruns: this.header ? Atomics.load(this.header, RING_IDX_UNDERRUNS) : 0,
          quanta: this.header ? Atomics.load(this.header, RING_IDX_QUANTA) : 0,
        });
      }
    };
  }

  recordSample(l, r) {
    this.samplesRendered++;
    if (!Number.isFinite(l) || !Number.isFinite(r)) {
      this.nanCount++;
      return;
    }
    const al = Math.abs(l);
    const ar = Math.abs(r);
    if (al > this.maxAbs) this.maxAbs = al;
    if (ar > this.maxAbs) this.maxAbs = ar;
    if (al >= 0.99 || ar >= 0.99) this.clips++;
    this.sumSq += 0.5 * (l * l + r * r);
    if (this.hasPrev) {
      const dl = Math.abs(l - this.prevL);
      const dr = Math.abs(r - this.prevR);
      const dm = dl > dr ? dl : dr;
      if (dm > this.maxDelta) this.maxDelta = dm;
      if (dm > SEAM_THRESHOLD) this.seamJumps++;
      if (this.prevL <= 0 && l > 0) this.zeroCrossings++;
    } else {
      this.hasPrev = true;
    }
    this.prevL = l;
    this.prevR = r;
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const chL = out[0];
    const chR = out.length > 1 ? out[1] : out[0];
    const frames = chL.length;

    if (!this.header || !this.pcm || this.capacityFrames === 0) {
      chL.fill(0);
      if (chR !== chL) chR.fill(0);
      return true;
    }

    const w = Atomics.load(this.header, RING_IDX_WRITE);
    const r = Atomics.load(this.header, RING_IDX_READ);
    const avail = (w - r) | 0;
    Atomics.add(this.header, RING_IDX_QUANTA, 1);

    if (avail < frames) {
      Atomics.add(this.header, RING_IDX_UNDERRUNS, 1);
      const take = Math.max(0, avail);
      const scale = this.muted ? 0 : this.gain;
      for (let i = 0; i < take; i++) {
        const slot = ((r + i) & this.mask) * 2;
        const l = this.pcm[slot] * scale;
        const rv = this.pcm[slot + 1] * scale;
        chL[i] = l;
        if (chR !== chL) chR[i] = rv;
        this.recordSample(l, rv);
      }
      for (let i = take; i < frames; i++) {
        chL[i] = 0;
        if (chR !== chL) chR[i] = 0;
        this.recordSample(0, 0);
      }
      if (take > 0) Atomics.store(this.header, RING_IDX_READ, r + take);
      return true;
    }

    const scale = this.muted ? 0 : this.gain;
    for (let i = 0; i < frames; i++) {
      const slot = ((r + i) & this.mask) * 2;
      const l = this.pcm[slot] * scale;
      const rv = this.pcm[slot + 1] * scale;
      chL[i] = l;
      if (chR !== chL) chR[i] = rv;
      this.recordSample(l, rv);
    }
    Atomics.store(this.header, RING_IDX_READ, r + frames);
    return true;
  }
}

registerProcessor("tone-ring-processor", ToneRingProcessor);
