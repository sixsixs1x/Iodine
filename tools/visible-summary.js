export function visibleSummary({ visibility, points, final, reachedGameplay }) {
  const reasons = [];
  const count = n => Number.isSafeInteger(n) && n >= 0;
  if (visibility?.calibrated !== true || !count(visibility.checks) || visibility.checks < 2 ||
      visibility.hidden !== 0 || visibility.blurred !== 0 ||
      visibility.visible !== true || visibility.focused !== true) reasons.push("visibility");
  if (reachedGameplay !== true) reasons.push("campaign");
  const counters = {};
  for (const [source, names] of [
    [final?.gpuStats, ["framesPresented", "framesCompleted", "drawsExecuted", "drawsSkipped",
      "drawsDeferredCompile", "resolvesExecuted", "resolvesSkipped", "uniqueShaders",
      "unsupportedOpcodeShaders", "pipeCompiled", "pipeWarmQueued", "pipeWarmFailedAtFirstUse",
      "pipelineErrors", "shaderErrors"]],
    [final?.telemetry, ["vdSwaps", "audioPumpClockResets", "audioRingDroppedFrames",
      "xmaFramesDecoded", "xmaDecodeErrors", "fatalErrors", "unresolvedIndirectCalls"]],
    [final?.audioWorkletStats, ["underruns", "sustainedUnderruns", "consumedQuantaAfterPrime",
      "nonZeroQuanta", "trims", "trimmedFrames"]],
  ]) {
    for (const key of names) {
      counters[key] = count(source?.[key]) ? source[key] : null;
      if (counters[key] === null) reasons.push(key);
    }
  }
  const gap = final?.gpuStats?.timeBetweenCompletionsMsMax;
  const ops = final?.gpuStats?.unsupportedOpcodes;
  if (!Number.isFinite(gap) || gap <= 0) reasons.push("completion gap");
  if (!Array.isArray(ops) || !ops.every(op => typeof op === "string")) reasons.push("opcodes");
  if (counters.pipeWarmQueued !== 0) reasons.push("warm recipes");
  if (final?.audioWorkletStats?.primed !== true || counters.framesCompleted < 2 ||
      counters.framesCompleted > counters.framesPresented ||
      ["drawsExecuted", "resolvesExecuted", "uniqueShaders", "pipeCompiled", "vdSwaps",
        "xmaFramesDecoded", "consumedQuantaAfterPrime", "nonZeroQuanta"].some(k => !counters[k])) {
    reasons.push("inactive");
  }
  const windows10s = [];
  const series = ["vdSwaps", "framesPresented", "framesCompleted", "drawsExecuted", "consumedQuantaAfterPrime"];
  const validPoint = p => Number.isFinite(p?.ms) && p.ms >= 0 &&
    series.every(k => count(p[k]) && p[k] <= counters[k]);
  let anchor = points[0];
  for (let i = 0; i < points.length; i++) {
    const p = points[i], prev = points[i - 1];
    if (!validPoint(p) || (i && (p.ms <= prev.ms || series.some(k => p[k] < prev[k])))) {
      reasons.push("gameplay counters");
      break;
    }
    const durationMs = p.ms - anchor.ms;
    if (durationMs < 10000) continue;
    const rate = k => (p[k] - anchor[k]) * 1000 / durationMs;
    windows10s.push({ startMs: anchor.ms, endMs: p.ms, durationMs,
      guestSimFps: rate("vdSwaps"), presentedCanvasFps: rate("framesPresented"),
      completedCanvasFps: rate("framesCompleted") });
    if (series.some(k => p[k] === anchor[k])) reasons.push("inactive window");
    anchor = p;
  }
  if (!windows10s.length) reasons.push("no full gameplay window");
  return { validMeasurement: reasons.length === 0, reasons, counters, windows10s,
    maxCompletionGapMs: Number.isFinite(gap) ? gap : null,
    unsupportedOpcodes: Array.isArray(ops) ? ops : null };
}
