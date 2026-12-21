import { describe, expect, it } from "vitest";
import { visibleSummary } from "../../tools/visible-summary.js";

function fixture() {
  const points = [0, 9999, 10000, 20050, 20100].map(ms => ({
    ms, vdSwaps: Math.floor(ms * .03), framesPresented: Math.floor(ms * .0298),
    framesCompleted: Math.floor(ms * .0296), drawsExecuted: ms * 100, consumedQuantaAfterPrime: ms,
  }));
  return {
    visibility: { calibrated: true, checks: 80, visible: true, focused: true, hidden: 0, blurred: 0 },
    reachedGameplay: true, points,
    final: {
      gpuStats: {
        ...points.at(-1)!, drawsSkipped: 0, drawsDeferredCompile: 0, resolvesExecuted: 1000,
        resolvesSkipped: 0, uniqueShaders: 300, unsupportedOpcodeShaders: 0,
        unsupportedOpcodes: [] as string[], pipeCompiled: 500, pipeWarmQueued: 0,
        pipeWarmFailedAtFirstUse: 0, pipelineErrors: 0, shaderErrors: 0, timeBetweenCompletionsMsMax: 55.125,
      },
      telemetry: { vdSwaps: 603, audioPumpClockResets: 0, audioRingDroppedFrames: 0,
        xmaFramesDecoded: 9999, xmaDecodeErrors: 0, fatalErrors: 0, unresolvedIndirectCalls: 0 },
      audioWorkletStats: { primed: true, consumedQuantaAfterPrime: 20100, nonZeroQuanta: 10000,
        underruns: 0, sustainedUnderruns: 0, trims: 0, trimmedFrames: 0 },
    },
  };
}

describe("headed campaign measurements", () => {
  it("uses the executor maximum and elapsed gameplay time, excluding partial tails", () => {
    const result = visibleSummary(fixture());
    expect(result.validMeasurement).toBe(true);
    expect(result.maxCompletionGapMs).toBe(55.125);
    expect(result.windows10s).toHaveLength(2);
    expect(result.windows10s[0]).toMatchObject({ durationMs: 10000, guestSimFps: 30,
      presentedCanvasFps: 29.8, completedCanvasFps: 29.6 });
    expect(result.windows10s[1].guestSimFps).toBeCloseTo(301000 / 10050, 8);
  });

  it("retains failures and stalls even when evidence is valid", () => {
    const data = fixture();
    Object.assign(data.final.gpuStats, { drawsSkipped: 1, resolvesSkipped: 2, drawsDeferredCompile: 3,
      pipelineErrors: 4, unsupportedOpcodeShaders: 5, unsupportedOpcodes: ["synthetic"],
      timeBetweenCompletionsMsMax: 5560.1 });
    Object.assign(data.final.telemetry, { audioPumpClockResets: 9, audioRingDroppedFrames: 17 });
    data.final.audioWorkletStats.underruns = 6;
    expect(visibleSummary(data)).toMatchObject({ validMeasurement: true, maxCompletionGapMs: 5560.1,
      unsupportedOpcodes: ["synthetic"], counters: { drawsSkipped: 1, resolvesSkipped: 2,
        drawsDeferredCompile: 3, pipelineErrors: 4, unsupportedOpcodeShaders: 5,
        audioPumpClockResets: 9, audioRingDroppedFrames: 17, underruns: 6 } });
  });

  it.each([{ hidden: 1 }, { blurred: 1 }, { calibrated: false }, { focused: undefined },
    { visible: false }, { checks: 0 }])("rejects unreliable focus %j", patch => {
    const data = fixture();
    Object.assign(data.visibility, patch);
    expect(visibleSummary(data).validMeasurement).toBe(false);
  });

  it("rejects missing or idle sources, partial windows, and counter regressions", () => {
    const mutations: Array<(data: ReturnType<typeof fixture>) => void> = [
      d => { d.reachedGameplay = false; },
      d => { d.points.length = 2; },
      d => { d.points[2].framesCompleted = 1; },
      d => { d.final.gpuStats.uniqueShaders = 0; },
      d => { d.final.gpuStats.pipeCompiled = 0; },
      d => { d.final.gpuStats.pipeWarmQueued = 1; },
      d => { d.final.gpuStats.timeBetweenCompletionsMsMax = NaN; },
      d => { d.final.audioWorkletStats.nonZeroQuanta = 0; },
      d => { d.final.telemetry.xmaFramesDecoded = 0; },
      d => { Reflect.deleteProperty(d.final.telemetry, "audioRingDroppedFrames"); },
      d => { Reflect.deleteProperty(d.final.gpuStats, "unsupportedOpcodes"); },
      d => { Reflect.deleteProperty(d.final.audioWorkletStats, "underruns"); },
    ];
    for (const mutate of mutations) {
      const data = fixture();
      mutate(data);
      expect(visibleSummary(data).validMeasurement, mutate.toString()).toBe(false);
    }
  });
});
