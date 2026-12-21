export interface AudioHealth {
  state: string;
  sampleRate: number;
  currentTime: number;
  scheduled: number;
  played: number;
  underruns: number;
  errors: string[];
}

export interface AudioContextLike {
  readonly state: string;
  readonly sampleRate: number;
  readonly currentTime: number;
  readonly destination: unknown;
  resume(): Promise<void>;
  createOscillator(): {
    type: string;
    frequency: { value: number };
    onended: (() => void) | null;
    connect(dest: unknown): unknown;
    start(when?: number): void;
    stop(when?: number): void;
  };
  createGain(): {
    gain: {
      setValueAtTime(value: number, startTime: number): void;
      exponentialRampToValueAtTime(value: number, endTime: number): void;
    };
    connect(dest: unknown): unknown;
  };
}

export type AudioContextFactory = (opts: { sampleRate: number }) => AudioContextLike;

function defaultFactory(opts: { sampleRate: number }): AudioContextLike {
  const Ctor = (globalThis as { AudioContext?: new (o: { sampleRate: number }) => AudioContextLike })
    .AudioContext;
  if (!Ctor) throw new Error("AudioContext unavailable in this environment");
  return new Ctor(opts);
}

export class AudioShim {
  private ctx: AudioContextLike | null = null;
  private scheduled = 0;
  private played = 0;
  private underruns = 0;
  private errors: string[] = [];
  private readonly factory: AudioContextFactory;

  constructor(factory: AudioContextFactory = defaultFactory) {
    this.factory = factory;
  }

  async unlock(): Promise<void> {
    if (!this.ctx) {
      try {
        this.ctx = this.factory({ sampleRate: 48000 });
      } catch (e) {
        this.errors.push(String(e));
        return;
      }
    }
    if (this.ctx.state === "suspended") {
      try {
        await this.ctx.resume();
      } catch (e) {
        this.errors.push(String(e));
      }
    }
  }

  blip(freq = 880, dur = 0.12): void {
    if (!this.ctx) {
      this.errors.push("blip before unlock");
      return;
    }
    try {
      const t = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.2, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + dur);
      (osc.connect(gain) as { connect(d: unknown): unknown }).connect(this.ctx.destination);
      this.scheduled++;
      osc.onended = () => {
        this.played++;
      };
      osc.start(t);
      osc.stop(t + dur);
    } catch (e) {
      this.errors.push(String(e));
    }
  }

  recordUnderrun(count = 1): void {
    if (count > 0 && Number.isFinite(count)) {
      this.underruns += Math.floor(count);
    }
  }

  reset(): void {
    this.scheduled = 0;
    this.played = 0;
    this.underruns = 0;
    this.errors = [];
  }

  health(): AudioHealth {
    return {
      state: this.ctx ? this.ctx.state : "none",
      sampleRate: this.ctx ? this.ctx.sampleRate : 0,
      currentTime: this.ctx ? this.ctx.currentTime : 0,
      scheduled: this.scheduled,
      played: this.played,
      underruns: this.underruns,
      errors: [...this.errors],
    };
  }
}
