export async function replayTransition(exec, snap, jobs, reference) {
  const start = performance.now();
  const frames = [];
  let ready = 0, next = 0, failure = false, sample = 0;
  const compile = async () => {
    while (next < jobs.length && !failure) {
      const job = jobs[next++];
      try {
        job.install(await exec.device.createRenderPipelineAsync(job.build()));
        ready++;
      } catch { failure = true; }
    }
  };
  const work = Promise.all([compile(), compile()]);
  const st = exec.stats;
  const h = st.hybrid;
  const cap = h?.maxPromoted > 0 ? h.maxPromoted : Infinity;
  const total = h ? Math.min(cap, h.ready + h.active + h.pending) : jobs.length;
  const promoted = () => h ? h.promoted : exec.benchUpgradedDraws;
  while (true) {
    const before = performance.now();
    const upgraded = promoted();
    const draws = st.drawsExecuted, resolves = st.resolvesExecuted;
    const initial = h?.ready ?? ready;
    await snap.run(snap.swapIdx + frames.length + 1);
    await exec.device.queue.onSubmittedWorkDone();
    if (h) ready = h.ready;
    const row = { initial, ready, ms: performance.now() - before,
      specialized: promoted() - upgraded,
      draws: st.drawsExecuted - draws, resolves: st.resolvesExecuted - resolves };
    frames.push(row);
    if (failure || h?.failed || st.resolvesSkipped || row.draws !== reference.draws || row.resolves !== reference.resolves ||
        st.drawsSkipped || st.drawsDeferredCompile || st.pipelineErrors || st.shaderErrors) {
      throw new Error("Hybrid transition failed coverage");
    }
    const done = initial === total;
    if (done || (row.specialized > 0 && ready >= sample)) {
      const t = performance.now();
      row.hash = (await exec.capturePresentRgba()).sha256;
      row.readbackMs = performance.now() - t;
      sample = ready + Math.ceil(total / 5);
    }
    if (done) break;
    if (performance.now() - start > 90000) throw new Error("Hybrid transition timed out");
  }
  await work;
  return { jobs: total, elapsedMs: performance.now() - start, frames, hybrid: h && { ...h } };
}
