#!/usr/bin/env node

import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import esbuild from "esbuild";
import { chromium } from "playwright-core";
import { assertInsideBuild, BROWSER } from "./toolchain.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const GAME_BUILD = assertInsideBuild(ROOT, path.join(ROOT, "build", "game"));
const snapIdx = process.argv.indexOf("--snapshot");
const SNAPSHOT_PATH = assertInsideBuild(ROOT, snapIdx > 0 ? path.resolve(ROOT, process.argv[snapIdx + 1]) : path.join(GAME_BUILD, "drive-frame-snapshot.bin"));
const bundleArgIdx = process.argv.indexOf("--bundle");
const PREBUILT_BUNDLE = bundleArgIdx > 0 ? assertInsideBuild(ROOT, path.resolve(ROOT, process.argv[bundleArgIdx + 1])) : null;
const BUNDLE_PATH = PREBUILT_BUNDLE || assertInsideBuild(ROOT, path.join(GAME_BUILD, "replay-bench-bundle.js"));
const outIdx = process.argv.indexOf("--out");
const REPORT_PATH = assertInsideBuild(ROOT, outIdx > 0 ? path.resolve(ROOT, process.argv[outIdx + 1]) : path.join(GAME_BUILD, "bench-report.json"));
const rgbaIdx = process.argv.indexOf("--save-rgba");
const SAVE_RGBA_PATH = rgbaIdx > 0 ? assertInsideBuild(ROOT, path.resolve(ROOT, process.argv[rgbaIdx + 1])) : null;
const argN = process.argv.indexOf("--frames");
const FRAMES = argN > 0 ? Number(process.argv[argN + 1]) : 60;
const PROFILE = !process.argv.includes("--no-profile");
const LIVE_FALLBACK = process.argv.includes("--live-fallback");
const LIVE_COLD = process.argv.includes("--live-cold");
const PLAYER = process.argv.includes("--player-hybrid");
const HYBRID = process.argv.includes("--hybrid");
const UBER = PLAYER || HYBRID || process.argv.includes("--uber");
const EXTENDED = PLAYER || process.argv.includes("--prepare-extended");
const PREPARE = EXTENDED || process.argv.includes("--prepare-uber");
const MEASURE = UBER || process.argv.includes("--measure-replay");

const PAGE_JS = `import { WebGpuExecutor } from '/bundle.js';
${UBER ? "import { createInterpreter, replayTransition } from '/bundle.js';" : ""}
let B = null;
window.__ehBenchPrep = async ({ liveFallback, liveCold }) => {
  const buf = await (await fetch('/snapshot.bin')).arrayBuffer();
  const canvas = new OffscreenCanvas(1280, 720);
  const exec = new WebGpuExecutor();
  ${PLAYER ? "exec.enableHybrid(); exec.benchHoldPromotions = true;" : UBER ? "exec.benchInterpreterFactory = createInterpreter;" : ""}
  const jobs = [];
  ${HYBRID ? "exec.benchUpgrade = (build,install) => jobs.push({build,install});" : ""}
  exec.exactPipelines = !(liveFallback || liveCold);
  if (liveFallback || liveCold) {
    if (!('pipeExactFallback' in exec)) throw new Error('Executor bundle lacks live pipeline fallback');
    if (liveCold) {
      if (!('waitForColdPipelines' in exec)) throw new Error('Executor bundle lacks cold pipeline waiting');
      exec.pipeExactFallback = 'auto';
      exec.waitForColdPipelines = true;
    } else {
      exec.pipeExactFallback = true;
      exec.pipeWaitBudgetMs = 1;
    }
  }
  exec.debugTimestamps = new URLSearchParams(location.search).get('ts') === '1';
  const start = performance.now();
  const diagnostics = [];
  await exec.init(canvas, msg => {
    const loc = /WGSL error .*? (L[0-9]+:[0-9]+)/.exec(msg);
    if (loc && diagnostics.length < 8) diagnostics.push(loc[1]);
  });
  const variant = new URLSearchParams(location.search).get('variant') || 'B';
  exec.benchForceBothConstBanks = variant === 'A';
  exec.benchLegacyVtxCache = variant === 'VTX_LEGACY';
  exec.benchLegacy = variant === 'LEGACY_PATHS';
  const snap = exec.loadFrameSnapshot(buf);
  const dev = exec.device;
  const pipelineCalls = [];
  const stateCalls = [];
  const createState = dev.createRenderPipeline.bind(dev);
  if (${PLAYER}) dev.createRenderPipeline = desc => {
    const issued = performance.now() - origin;
    const pipeline = createState(desc);
    stateCalls.push({ issued, returned: performance.now() - origin });
    return pipeline;
  };
  const firstUse = new Map();
  const create = dev.createRenderPipelineAsync.bind(dev);
  if (${MEASURE}) dev.createRenderPipelineAsync = desc => {
    const modules = [desc.vertex.module, desc.fragment?.module].filter(Boolean);
    const record = { newModules: modules.filter(m => !firstUse.has(m)).length, issued: performance.now() - origin };
    pipelineCalls.push(record);
    for (const m of modules) firstUse.set(m, true);
    return create(desc).then(p => { record.ready = performance.now() - origin; return p; });
  };
  const origin = performance.now();
  ${PREPARE ? `await exec.prepareInterpreter(${EXTENDED});` : ""}
  const preparationMs = performance.now() - origin;
  const preparationCalls = pipelineCalls.length;
  const t0 = performance.now();
  await snap.run(snap.swapIdx);
  const submitMs = performance.now() - t0;
  await dev.queue.onSubmittedWorkDone();
  const coldMs = performance.now() - t0;
  if (diagnostics.length) throw new Error('WGSL validation at ' + diagnostics.join(','));
  window.replayInfo = {
    pipelineCalls: pipelineCalls.slice(), preparationMs, preparationCalls, frameCalls: pipelineCalls.length - preparationCalls,
    firstFrameSyncCalls: stateCalls.slice(), firstFrameHybrid: exec.stats.hybrid && { ...exec.stats.hybrid },
    submitMs, completionAfterSubmitMs: coldMs - submitMs,
    visibility: document.visibilityState, focused: document.hasFocus(),
    initThroughCompletionMs: performance.now() - start, modules: exec.shaderModuleCache.size,
    interpreter: !!exec.interpreter, draws: exec.stats.drawsExecuted, resolves: exec.stats.resolvesExecuted,
    deferred: exec.stats.drawsDeferredCompile, skipped: exec.stats.drawsSkipped, pipelines: exec.stats.pipelinesCreated,
  };
  if (${MEASURE}) {
    const cap = await exec.capturePresentRgba();
    window.replayInfo.pixelSha256 = cap.sha256;
    window.replayInfo.nonBlackRatio = cap.nonBlackRatio;
    if (!cap.sha256 || !cap.nonBlackRatio || exec.stats.pipelineErrors || exec.stats.shaderErrors ||
        exec.stats.drawsSkipped || exec.stats.resolvesSkipped || exec.stats.drawsDeferredCompile ||
        !!exec.interpreter !== ${UBER}) throw new Error('Invalid first replay frame');
  }
  window.__ehCold = { coldMs, translateMs: exec.stats.timeTranslateMsTotal, pipelineCreateMs: exec.stats.timePipelineCreateMsTotal, guestReadMs: exec.stats.timeGuestReadMsTotal, encodeMs: exec.stats.timeEncodeMsTotal };
  ${PLAYER ? "exec.benchHoldPromotions = false;" : ""}
  ${HYBRID || PLAYER ? "window.replayInfo.transition = await replayTransition(exec, snap, jobs, window.replayInfo);" : ""}
  let firstFrame;
  if (liveFallback || liveCold) {
    const st = exec.stats;
    firstFrame = {
      submitMs, gpuCompleteMs: coldMs, gpuWaitMs: coldMs - submitMs,
      ...(liveCold ? { timePipelineWaitMsTotal: st.timePipelineWaitMsTotal, pipeCompiled: st.pipeCompiled } : {}),
      pipeFallbackCreated: st.pipeFallbackCreated,
      pipeFallbackDraws: st.pipeFallbackDraws,
      pipeFallbackMsTotal: st.pipeFallbackMsTotal,
      drawsExecuted: st.drawsExecuted,
      drawsDeferredCompile: st.drawsDeferredCompile,
      drawsSkipped: st.drawsSkipped,
      pipelineErrors: st.pipelineErrors,
      shaderErrors: st.shaderErrors,
      pixelSha256: (await exec.capturePresentRgba()).sha256,
    };
  }
  for (let i = 1; i <= 5; i++) { await snap.run(snap.swapIdx + i); await dev.queue.onSubmittedWorkDone(); }
  B = { exec, snap, dev, coldMs, firstFrame, liveCold };
  return coldMs;
};
window.__ehBench = async (frames) => {
  const { exec, snap, dev, coldMs } = B;
  const st = exec.stats;
  const ser = [];
  for (let i = 0; i < frames; i++) {
    const g0 = st.timeGuestReadMsTotal, e0 = st.timeEncodeMsTotal;
    const a = performance.now();
    await snap.run(snap.swapIdx + 10 + i);
    const b = performance.now();
    await dev.queue.onSubmittedWorkDone();
    const c = performance.now();
    ser.push({ js: b - a, guestRead: st.timeGuestReadMsTotal - g0, encode: st.timeEncodeMsTotal - e0, gpu: c - b });
  }
  const p0 = performance.now();
  const inflight = [];
  for (let i = 0; i < frames; i++) {
    await snap.run(snap.swapIdx + 1000 + i);
    inflight.push(dev.queue.onSubmittedWorkDone());
    if (inflight.length > 2) await inflight.shift();
  }
  await Promise.all(inflight);
  const pipelinedMs = (performance.now() - p0) / frames;
  let pixelSha256 = '';
  try {
    const cap = await exec.capturePresentRgba();
    pixelSha256 = cap && cap.sha256 ? cap.sha256 : '';
    if (cap && cap.rgba && new URLSearchParams(location.search).get('saveRgba') === '1') {
      await fetch('/save-rgba', { method: 'POST', body: cap.rgba });
    }
  } catch {}
  const avg = (k) => ser.reduce((s, r) => s + r[k], 0) / ser.length;
  const pct = (k, q) => { const v = ser.map((r) => r[k]).sort((x, y) => x - y); return v[Math.min(v.length - 1, Math.floor(q * v.length))]; };
  let adapter = null;
  try { const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); adapter = ad && ad.info ? { vendor: ad.info.vendor, architecture: ad.info.architecture, description: ad.info.description } : null; } catch {}
  return {
    frames, coldMs, cold: window.__ehCold, adapter, pixelSha256, replay: ${MEASURE} ? window.replayInfo : undefined,
    ...(B.firstFrame ? { [B.liveCold ? 'liveCold' : 'liveFallback']: true, firstFrame: B.firstFrame } : {}),
    serialized: { jsMs: avg('js'), guestReadMs: avg('guestRead'), encodeMs: avg('encode'), gpuMs: avg('gpu'), gpuP90: pct('gpu', 0.9), jsP90: pct('js', 0.9) },
    pipelinedMsPerFrame: pipelinedMs,
    passTimes: exec.lastPassTimes,
    caches: {
      vtxEntries: exec.vtxCache.size,
      vtxByEndEntries: exec.vtxByEnd.size,
      hasherMode: exec.exactHasher.mode,
      vtxCursorMiB: (exec.vtxCacheCursor * 4) / 1048576,
      vtxSizesMiB: [...(exec.vtxByEnd.size ? exec.vtxByEnd.values() : exec.vtxCache.values())].map((v) => v.dwords * 4 / 1048576).sort((a, b) => b - a).slice(0, 12),
      idxEntries: exec.idxCache.size,
      idxCursorMiB: (exec.idxCacheCursor * 4) / 1048576,
      buffersCreated: st.buffersCreated,
      buffersDestroyed: st.buffersDestroyed,
      buffersLive: st.buffersLive,
      texturesCreated: st.texturesCreated,
      texturesDestroyed: st.texturesDestroyed,
      guestTexturesLive: st.guestTexturesLive,
      resolvedTexturesLive: st.resolvedTexturesLive,
      rtTexturesLive: st.rtTexturesLive,
      estimatedVramBytes: st.estimatedVramBytes,
      vtxUploadBytesTotal: st.vtxUploadBytesTotal,
      guestTextures: exec.guestTextures.size,
      texUploads: st.guestTexturesUploaded,
    },
    pipelinedFps: 1000 / pipelinedMs,
    stats: { draws: st.drawsExecuted, resolves: st.resolvesExecuted, deferred: st.drawsDeferredCompile, skipped: st.drawsSkipped + st.resolvesSkipped, shaderErrors: st.shaderErrors, pipelineErrors: st.pipelineErrors, pipelines: st.pipelinesCreated },
  };
};`;

async function main() {
  if (PREPARE && !UBER) throw new Error("--prepare-uber requires --uber");
  if (MEASURE && (LIVE_COLD || LIVE_FALLBACK || PREBUILT_BUNDLE)) throw new Error("Measured modes require an exact replay with a fresh bundle");
  if (LIVE_FALLBACK && LIVE_COLD) throw new Error("--live-fallback and --live-cold are mutually exclusive");
  if (!fs.existsSync(SNAPSHOT_PATH)) throw new Error(`missing ${SNAPSHOT_PATH}`);
  if (!PREBUILT_BUNDLE) {
    await esbuild.build({
      stdin: { contents: 'export { WebGpuExecutor } from "./src/web-runtime/webgpu-executor";' +
        (UBER ? 'export { createInterpreter } from "./src/web-runtime/xenos-interpreter"; export { replayTransition } from "./tools/hybrid-replay";' : ''), resolveDir: ROOT },
      outfile: BUNDLE_PATH,
      bundle: true,
      format: "esm",
      target: "es2022",
      platform: "browser",
    });
  }
  const server = http.createServer((req, res) => {
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    res.setHeader("Content-Security-Policy", "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'");
    const u = new URL(req.url, "http://127.0.0.1");
    if (u.pathname === "/") {
      res.writeHead(200, { "Content-Type": "text/html" });
      res.end('<!doctype html><script type="module" src="/page.js"></script>');
    } else if (u.pathname === "/page.js") {
      res.writeHead(200, { "Content-Type": "application/javascript" });
      res.end(PAGE_JS);
    } else if (u.pathname === "/bundle.js") {
      res.writeHead(200, { "Content-Type": "application/javascript" });
      fs.createReadStream(BUNDLE_PATH).pipe(res);
    } else if (u.pathname === "/snapshot.bin") {
      res.writeHead(200, { "Content-Type": "application/octet-stream" });
      fs.createReadStream(SNAPSHOT_PATH).pipe(res);
    } else if (u.pathname === "/save-rgba" && req.method === "POST" && SAVE_RGBA_PATH) {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        fs.writeFileSync(SAVE_RGBA_PATH, Buffer.concat(chunks));
        res.writeHead(200);
        res.end("ok");
      });
    } else {
      res.writeHead(404);
      res.end();
    }
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const origin = `http://127.0.0.1:${server.address().port}`;
  const keepProfile = process.env.EH_BENCH_KEEP_PROFILE === "1";
  const profileDir = assertInsideBuild(ROOT, path.join(GAME_BUILD, keepProfile ? "bench-profile-warm" : `bench-profile-${process.pid}`));
  let ctx = null;
  try {
    ctx = await chromium.launchPersistentContext(profileDir, {
      executablePath: BROWSER,
      headless: !process.argv.includes("--visible"),
      args: ["--enable-unsafe-webgpu", "--disable-background-timer-throttling", "--disable-renderer-backgrounding", ...(process.env.EH_BENCH_EXTRA_ARGS ? process.env.EH_BENCH_EXTRA_ARGS.split(" ") : [])],
      env: { ...process.env, TEMP: profileDir, TMP: profileDir },
    });
    const page = ctx.pages()[0] || (await ctx.newPage());
    const external = [];
    page.on("request", (r) => {
      if (!r.url().startsWith(origin)) external.push(r.url());
    });
    await page.goto(origin + "/?variant=" + (process.env.EH_BENCH_VARIANT || "B") + (process.argv.includes("--timestamps") ? "&ts=1" : "") + (SAVE_RGBA_PATH ? "&saveRgba=1" : ""));
    const PROFILE_COLD = process.argv.includes("--profile-cold");
    let cdp = null;
    if (PROFILE_COLD) {
      cdp = await ctx.newCDPSession(page);
      await cdp.send("Profiler.enable");
      await cdp.send("Profiler.setSamplingInterval", { interval: 500 });
      await cdp.send("Profiler.start");
    }
    if (process.argv.includes("--visible")) {
      await page.bringToFront();
      if (!await page.evaluate(() => {
        window.__lostFocus = false;
        const invalidate = () => { window.__lostFocus = true; };
        window.addEventListener("blur", invalidate);
        document.addEventListener("visibilitychange", invalidate);
        return document.visibilityState === "visible" && document.hasFocus();
      })) {
        throw new Error("Edge replay tab is not visible and focused");
      }
    }
    await page.evaluate((options) => window.__ehBenchPrep(options), { liveFallback: LIVE_FALLBACK, liveCold: LIVE_COLD });
    if (PROFILE && !PROFILE_COLD) {
      cdp = await ctx.newCDPSession(page);
      await cdp.send("Profiler.enable");
      await cdp.send("Profiler.setSamplingInterval", { interval: 200 });
      await cdp.send("Profiler.start");
    }
    const r = await page.evaluate((n) => window.__ehBench(n), FRAMES);
    if (process.argv.includes("--visible") && !await page.evaluate(() =>
      !window.__lostFocus && document.visibilityState === "visible" && document.hasFocus())) {
      throw new Error("Edge replay tab lost visibility or focus during measurement");
    }
    let hot = [];
    let hotLines = [];
    if (cdp) {
      const { profile } = await cdp.send("Profiler.stop");
      const byId = new Map(profile.nodes.map((n) => [n.id, n]));
      const self = new Map();
      const dt = profile.timeDeltas;
      for (let i = 0; i < profile.samples.length; i++) {
        const n = byId.get(profile.samples[i]);
        const key = `${n.callFrame.functionName || "(anon)"} @${path.basename(n.callFrame.url || "")}:${n.callFrame.lineNumber + 1}`;
        self.set(key, (self.get(key) || 0) + (dt[i] || 0) / 1000);
      }
      const total = [...self.values()].reduce((a, b) => a + b, 0);
      const lineTicks = new Map();
      for (const n of profile.nodes) {
        if (!n.positionTicks || !(n.callFrame.url || "").includes("bundle")) continue;
        for (const t of n.positionTicks) lineTicks.set(t.line, (lineTicks.get(t.line) || 0) + t.ticks);
      }
      const bundleLines = fs.readFileSync(BUNDLE_PATH, "utf8").split("\n");
      hotLines = [...lineTicks.entries()].sort((a, b) => b[1] - a[1]).slice(0, 40)
        .map(([ln, t]) => ({ line: ln, ticks: t, src: (bundleLines[ln - 1] || "").trim().slice(0, 140) }));
      hot = [...self.entries()]
        .sort((a, b) => b[1] - a[1])
        .slice(0, 30)
        .map(([k, ms]) => ({ fn: k, selfMs: Math.round(ms), pct: Math.round((ms / total) * 1000) / 10 }));
    }
    const shaFile = (p) => crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
    const report = {
      ranAt: new Date().toISOString(),
      visible: process.argv.includes("--visible"),
      profileReused: keepProfile,
      variant: process.env.EH_BENCH_VARIANT || "B",
      snapshot: path.relative(ROOT, SNAPSHOT_PATH).replace(/\\/g, "/"),
      snapshotSha256: shaFile(SNAPSHOT_PATH),
      bundle: path.relative(ROOT, BUNDLE_PATH).replace(/\\/g, "/"),
      bundleSha256: shaFile(BUNDLE_PATH),
      externalRequests: external,
      ...r,
      hotFunctions: hot,
      hotLines,
    };
    fs.writeFileSync(REPORT_PATH, JSON.stringify(report, null, 1));
    if (r.firstFrame) console.log(r.liveCold ? "[bench] live cold first frame" : "[bench] live fallback first frame", JSON.stringify(r.firstFrame));
    const s = r.serialized;
    console.log(
      `[bench] ${FRAMES} warm frames: JS ${s.jsMs.toFixed(1)} ms (guestRead ${s.guestReadMs.toFixed(1)} + encode ${s.encodeMs.toFixed(1)}), GPU ${s.gpuMs.toFixed(1)} ms (p90 ${s.gpuP90.toFixed(1)}), pipelined ${r.pipelinedMsPerFrame.toFixed(1)} ms/frame = ${r.pipelinedFps.toFixed(1)} FPS; draws=${r.stats.draws} skipped=${r.stats.skipped} err=${r.stats.shaderErrors}/${r.stats.pipelineErrors} external=${external.length}`
    );
    for (const h of hot.slice(0, 15)) console.log(`  ${String(h.pct).padStart(5)}%  ${h.selfMs} ms  ${h.fn}`);
    if (external.length > 0) {
      throw new Error(`Unexpected external requests during bench: ${external.join(", ")}`);
    }
  } finally {
    if (ctx) await ctx.close().catch(() => {});
    server.close();
    if (!keepProfile) fs.rmSync(profileDir, { recursive: true, force: true });
  }
}

main().catch((e) => {
  console.error("[bench] FATAL", e);
  process.exit(1);
});
