import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { createServer } from "vite";
import { assertInsideBuild } from "./toolchain.js";

const BLESSED_WEBGPU_FRAME_HASH =
  "a2c02e4064859d22f2be18deee6b9a060b739c6268cd49db2803e84b1dfe23c7";

const root = process.cwd();
const outDir = assertInsideBuild(root, path.join(root, "build", "synth"));
fs.mkdirSync(outDir, { recursive: true });
const pngPath = assertInsideBuild(root, path.join(outDir, "scene.png"));
const reportPath = assertInsideBuild(root, path.join(outDir, "synth-proof.json"));
const runId = `${process.pid}-${Date.now()}-${crypto.randomBytes(4).toString("hex")}`;
const profileDir = assertInsideBuild(root, path.join(outDir, `.edge-profile-${runId}`));
const tempDir = assertInsideBuild(root, path.join(outDir, `.edge-tmp-${runId}`));
fs.mkdirSync(profileDir, { recursive: true });
fs.mkdirSync(tempDir, { recursive: true });

process.env.TEMP = tempDir;
process.env.TMP = tempDir;
process.env.TMPDIR = tempDir;
const { chromium } = await import("playwright-core");

const wasmPath = path.join(outDir, "eh_synth.wasm");
if (!fs.existsSync(wasmPath)) {
  throw new Error("Missing build/synth/eh_synth.wasm: run `node tools/synth-build.js all` first");
}

const server = await createServer({
  root,
  logLevel: "silent",
  server: { host: "127.0.0.1", port: 0, strictPort: false, hmr: false, watch: null },
});

let context = null;
try {
  await server.listen(0);
  const addr = server.httpServer?.address();
  if (!addr || typeof addr === "string") throw new Error("Could not bind Vite dev server port");
  const origin = `http://127.0.0.1:${addr.port}`;

  context = await chromium.launchPersistentContext(profileDir, {
    channel: "msedge",
    headless: true,
    viewport: { width: 1280, height: 764 },
    env: { ...process.env, TEMP: tempDir, TMP: tempDir, TMPDIR: tempDir },
    args: [
      "--no-first-run",
      "--no-default-browser-check",
      "--enable-unsafe-webgpu",
      "--ignore-gpu-blocklist",
      "--mute-audio",
    ],
  });
  const page = context.pages()[0] || (await context.newPage());
  const externalRequests = [];
  const pageErrors = [];
  page.on("request", (req) => {
    const u = req.url();
    if (!u.startsWith(`${origin}/`) && !u.startsWith("data:") && !u.startsWith("blob:")) {
      externalRequests.push(u);
    }
  });
  page.on("pageerror", (err) => pageErrors.push(String(err)));

  await page.goto(`${origin}/synth.html`, { waitUntil: "networkidle" });

  const readyRes = await page.evaluate(async () => {
    const api = window.__IODINE_SYNTH__;
    if (!api) throw new Error("window.__IODINE_SYNTH__ not exposed");
    return await api.ready;
  });

  const replay5x = await page.evaluate(async () => {
    return await window.__IODINE_SYNTH__.runReplay5x();
  });

  await page.screenshot({ path: pngPath });

  const opfsCheck = await page.evaluate(async () => {
    if (!navigator.storage || typeof navigator.storage.getDirectory !== "function") {
      return { ok: false, error: "OPFS getDirectory unavailable" };
    }
    const rootDir = await navigator.storage.getDirectory();
    const testDir = await rootDir.getDirectoryHandle("iodine-opfs-probe", { create: true });
    const fh = await testDir.getFileHandle("probe.bin", { create: true });
    const payload = new Uint8Array(4096);
    for (let i = 0; i < payload.length; i++) payload[i] = (i * 37 + 19) & 0xff;
    const writable = await fh.createWritable();
    await writable.write(payload);
    await writable.close();

    const reopened = await testDir.getFileHandle("probe.bin");
    const file = await reopened.getFile();
    const readBack = new Uint8Array(await file.arrayBuffer());
    let mismatches = 0;
    if (readBack.length !== payload.length) mismatches = payload.length;
    else {
      for (let i = 0; i < payload.length; i++) {
        if (readBack[i] !== payload[i]) mismatches++;
      }
    }
    await rootDir.removeEntry("iodine-opfs-probe", { recursive: true });
    return { ok: mismatches === 0 && readBack.length === 4096, bytes: readBack.length, mismatches };
  });

  const wasmReport = readyRes?.wasmReport || null;
  const wasmPass =
    wasmReport?.pass === true &&
    wasmReport?.eaFoldingDirtyMmio === true &&
    wasmReport?.musttail10k === true &&
    wasmReport?.wasmExceptionsSjlj === true &&
    wasmReport?.retAddrStripped === true &&
    wasmReport?.futexFibers === true;

  const hashes = Array.isArray(replay5x?.hashes) ? replay5x.hashes : [];
  const runs = Array.isArray(replay5x?.runs) ? replay5x.runs : [];
  const allHashesMatch =
    hashes.length === 5 &&
    replay5x?.allIdentical === true &&
    hashes.every((h) => h === BLESSED_WEBGPU_FRAME_HASH);
  const controlDiffers = replay5x?.controlDiffers === true;
  const maxLeakedBuffers =
    runs.length === 5 ? Math.max(...runs.map((r) => r?.retirement?.leaked ?? 999)) : 999;

  const report = {
    wasmSha256: crypto.createHash("sha256").update(fs.readFileSync(wasmPath)).digest("hex"),
    wasmPass,
    wasmReport,
    webgpu: {
      runs: hashes.length,
      blessedHash: BLESSED_WEBGPU_FRAME_HASH,
      frameHash: hashes[0] || null,
      allHashesMatch,
      controlHash: replay5x?.controlHash || null,
      controlDiffers,
      maxLeakedBuffers,
    },
    opfsCheck,
    externalRequests,
    pageErrors,
    screenshot: path.relative(root, pngPath).replace(/\\/g, "/"),
  };

  report.pass =
    wasmPass &&
    allHashesMatch &&
    controlDiffers &&
    maxLeakedBuffers === 0 &&
    opfsCheck.ok === true &&
    externalRequests.length === 0 &&
    pageErrors.length === 0;

  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  process.exitCode = report.pass ? 0 : 1;
} finally {
  if (context) await context.close();
  await server.close();
  fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  fs.rmSync(tempDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
}
