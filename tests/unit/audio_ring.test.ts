import { describe, expect, it } from "vitest";
import {
  analyzeAudioBuffer,
  fillTestToneInterleaved,
  RING_IDX_READ,
  StereoAudioRing,
} from "../../src/web-runtime/audio-worklet-ring";
import { InputLog } from "../../src/web-runtime/input";
import { buildSteeredSynthSequence } from "../../src/web-runtime/synth-webgpu-worker";

describe("StereoAudioRing and audio soak analyzer", () => {
  it("enforces power-of-two capacity and SharedArrayBuffer byteLength", () => {
    expect(() => new StereoAudioRing(300)).toThrow();
    expect(() => new StereoAudioRing(128)).toThrow();
    const ring = new StereoAudioRing(256);
    expect(() => new StereoAudioRing(256, new SharedArrayBuffer(64))).toThrow();
    const alias = new StereoAudioRing(256, ring.sab);
    expect(alias.capacityFrames).toBe(256);
    expect(alias.availableToRead()).toBe(0);
    expect(alias.availableToWrite()).toBe(256);
  });

  it("preserves exact stereo PCM across multiple wraparounds and respects backpressure", () => {
    const ring = new StereoAudioRing(256);
    const inBuf = new Float32Array(200 * 2);
    for (let round = 0; round < 5; round++) {
      fillTestToneInterleaved(inBuf, round * 200, 200, 48000, 0.32);
      const pushed = ring.pushInterleaved(inBuf, 200);
      expect(pushed).toBe(200);
      expect(ring.availableToRead()).toBe(200);
      expect(ring.availableToWrite()).toBe(56);

      const extra = ring.pushInterleaved(inBuf, 100);
      expect(extra).toBe(56);
      expect(ring.availableToWrite()).toBe(0);

      const r0 = Atomics.load(ring.header, RING_IDX_READ);
      const mask = ring.capacityFrames - 1;
      for (let i = 0; i < 200; i++) {
        const slot = ((r0 + i) & mask) * 2;
        expect(ring.pcm[slot]).toBe(inBuf[i * 2]);
        expect(ring.pcm[slot + 1]).toBe(inBuf[i * 2 + 1]);
      }
      Atomics.store(ring.header, RING_IDX_READ, r0 + 256);
      expect(ring.availableToRead()).toBe(0);
    }
    ring.reset();
    expect(ring.availableToRead()).toBe(0);
    expect(ring.underruns()).toBe(0);
    expect(ring.quanta()).toBe(0);
  });

  it("generates phase-continuous tone across arbitrary chunk boundaries", () => {
    const oneShot = new Float32Array(2048 * 2);
    fillTestToneInterleaved(oneShot, 0, 2048, 48000, 0.32);

    const chunked = new Float32Array(2048 * 2);
    const tmp = new Float32Array(512 * 2);
    for (let c = 0; c < 4; c++) {
      fillTestToneInterleaved(tmp, c * 512, 512, 48000, 0.32);
      chunked.set(tmp, c * 512 * 2);
    }
    expect(Array.from(chunked)).toEqual(Array.from(oneShot));
  });

  it("reports clean metrics on valid tone and catches injected clip, seam jump, and NaN", () => {
    const sr = 48000;
    const n = sr;
    const interleaved = new Float32Array(n * 2);
    fillTestToneInterleaved(interleaved, 0, n, sr, 0.32);
    const left = new Float32Array(n);
    const right = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      left[i] = interleaved[i * 2];
      right[i] = interleaved[i * 2 + 1];
    }

    const clean = analyzeAudioBuffer(left, right, sr, 0, 375, 60);
    expect(clean.clips).toBe(0);
    expect(clean.seamJumps).toBe(0);
    expect(clean.nanCount).toBe(0);
    expect(clean.rms).toBeGreaterThan(0.1);
    expect(clean.zeroCrossings).toBe(440);

    const mutatedL = new Float32Array(left);
    const mutatedR = new Float32Array(right);
    mutatedL[1000] = 0.995;
    mutatedR[2000] = mutatedR[1999] + 0.35;
    mutatedL[3000] = Number.NaN;
    const bad = analyzeAudioBuffer(mutatedL, mutatedR, sr, 2, 375, 60);
    expect(bad.underruns).toBe(2);
    expect(bad.clips).toBeGreaterThanOrEqual(1);
    expect(bad.seamJumps).toBeGreaterThanOrEqual(2);
    expect(bad.nanCount).toBe(1);
  });

  it("builds a deterministic non-trivial steered InputLog sequence", () => {
    const seqA = buildSteeredSynthSequence(45);
    const seqB = buildSteeredSynthSequence(45);
    expect(seqA.length).toBe(45);
    expect(seqA).toEqual(seqB);
    expect(InputLog.isNonTrivial(seqA)).toBe(true);
  });
});
