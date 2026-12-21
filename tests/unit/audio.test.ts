import { describe, expect, it } from "vitest";
import { AudioContextLike, AudioShim } from "../../src/web-runtime/audio";

function makeMockAudioContext() {
  let state = "suspended";
  let currentTime = 1.25;
  const endedCallbacks: Array<() => void> = [];
  const ctx: AudioContextLike = {
    get state() {
      return state;
    },
    sampleRate: 48000,
    get currentTime() {
      return currentTime;
    },
    destination: {},
    async resume() {
      state = "running";
    },
    createOscillator() {
      const osc = {
        type: "sine",
        frequency: { value: 440 },
        onended: null as (() => void) | null,
        connect(dest: unknown) {
          return dest;
        },
        start() {},
        stop() {
          if (osc.onended) endedCallbacks.push(osc.onended);
        },
      };
      return osc;
    },
    createGain() {
      return {
        gain: {
          setValueAtTime() {},
          exponentialRampToValueAtTime() {},
        },
        connect(dest: unknown) {
          return dest;
        },
      };
    },
  };
  return {
    ctx,
    finishAll() {
      currentTime += 0.2;
      while (endedCallbacks.length > 0) endedCallbacks.shift()!();
    },
  };
}

describe("AudioShim", () => {
  it("reports locked state and records error if blip called before unlock", () => {
    const { ctx } = makeMockAudioContext();
    const audio = new AudioShim(() => ctx);
    expect(audio.health().state).toBe("none");
    audio.blip();
    const h = audio.health();
    expect(h.scheduled).toBe(0);
    expect(h.errors).toContain("blip before unlock");
  });

  it("unlocks suspended context at 48 kHz, schedules blips, and tracks playback + underruns", async () => {
    const mock = makeMockAudioContext();
    const audio = new AudioShim(() => mock.ctx);
    await audio.unlock();
    expect(audio.health().state).toBe("running");
    expect(audio.health().sampleRate).toBe(48000);

    audio.blip(880, 0.1);
    audio.blip(440, 0.1);
    expect(audio.health().scheduled).toBe(2);
    expect(audio.health().played).toBe(0);

    mock.finishAll();
    expect(audio.health().played).toBe(2);

    audio.recordUnderrun(3);
    expect(audio.health().underruns).toBe(3);

    audio.reset();
    expect(audio.health()).toMatchObject({
      scheduled: 0,
      played: 0,
      underruns: 0,
      errors: [],
    });
  });

  it("captures factory errors cleanly without throwing", async () => {
    const audio = new AudioShim(() => {
      throw new Error("no audio device");
    });
    await audio.unlock();
    const h = audio.health();
    expect(h.state).toBe("none");
    expect(h.errors.length).toBe(1);
    expect(h.errors[0]).toContain("no audio device");
  });
});
