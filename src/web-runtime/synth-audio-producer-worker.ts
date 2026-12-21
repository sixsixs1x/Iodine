import { fillTestToneInterleaved, StereoAudioRing } from "./audio-worklet-ring";

let timerId: ReturnType<typeof setInterval> | null = null;
let ring: StereoAudioRing | null = null;
let scratch = new Float32Array(4096 * 2);
let sampleRate = 48000;
let gain = 0.28;
let samplePos = 0;
let fadeFrames = 0;

function stopProducer(): void {
  if (timerId !== null) {
    clearInterval(timerId);
    timerId = null;
  }
  ring = null;
}

function refillRing(): void {
  if (!ring) return;
  while (ring.availableToWrite() >= 512) {
    const toPush = Math.min(ring.availableToWrite(), 4096);
    fillTestToneInterleaved(scratch, samplePos, toPush, sampleRate, gain);
    if (samplePos < fadeFrames) {
      const endFade = Math.min(toPush, fadeFrames - samplePos);
      for (let i = 0; i < endFade; i++) {
        const ramp = (samplePos + i) / fadeFrames;
        scratch[i * 2] *= ramp;
        scratch[i * 2 + 1] *= ramp;
      }
    }
    const pushed = ring.pushInterleaved(scratch, toPush);
    samplePos += pushed;
    if (pushed === 0) break;
  }
}

if (typeof self !== "undefined") {
  self.onmessage = (ev: MessageEvent) => {
    const msg = ev.data as {
      type: string;
      sab?: SharedArrayBuffer;
      capacityFrames?: number;
      sampleRate?: number;
      gain?: number;
      fadeInMs?: number;
      intervalMs?: number;
    };
    if (msg.type === "start") {
      stopProducer();
      if (!msg.sab || !msg.capacityFrames) return;
      ring = new StereoAudioRing(msg.capacityFrames, msg.sab);
      sampleRate = msg.sampleRate || 48000;
      gain = typeof msg.gain === "number" ? msg.gain : 0.28;
      samplePos = 0;
      fadeFrames = Math.round(((msg.fadeInMs ?? 0) / 1000) * sampleRate);
      refillRing();
      timerId = setInterval(refillRing, msg.intervalMs ?? 10);
      self.postMessage({ type: "started", prefilledFrames: samplePos });
    } else if (msg.type === "stop") {
      stopProducer();
      self.postMessage({ type: "stopped" });
    }
  };
}
