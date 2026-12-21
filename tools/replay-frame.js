#!/usr/bin/env node

import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import esbuild from "esbuild";
import { chromium } from "playwright-core";
import { assertInsideBuild, BROWSER } from "./toolchain.js";

function encodePngRgba(rgba, width, height) {
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    crcTable[n] = c >>> 0;
  }
  const crc32 = (buf) => {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type, data) => {
    const out = Buffer.allocUnsafe(12 + data.length);
    out.writeUInt32BE(data.length, 0);
    out.write(type, 4, 4, "ascii");
    data.copy(out, 8);
    out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
    return out;
  };
  const ihdr = Buffer.allocUnsafe(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; ihdr[9] = 6; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  const stride = width * 4;
  const raw = Buffer.allocUnsafe(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0;
    rgba.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }
  const idat = zlib.deflateSync(raw, { level: 3 });
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", ihdr),
    chunk("IDAT", idat),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const GAME_BUILD = assertInsideBuild(ROOT, path.join(ROOT, "build", "game"));
const SNAPSHOT_PATH = assertInsideBuild(ROOT, path.join(GAME_BUILD, "drive-frame-snapshot.bin"));
const BUNDLE_PATH = assertInsideBuild(ROOT, path.join(GAME_BUILD, "replay-bundle.js"));
const PNG_SUFFIX = (process.env.EH_REPLAY_PNG_SUFFIX || "").replace(/[^a-z0-9_-]/gi, "");
const PNG_PATH = assertInsideBuild(ROOT, path.join(GAME_BUILD, PNG_SUFFIX ? `frame-drive-replay-${PNG_SUFFIX}.png` : "frame-drive-replay.png"));
const REPORT_PATH = assertInsideBuild(ROOT, path.join(GAME_BUILD, "replay-report.json"));

function buildReplayHtml() {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Iodine Frame Replay</title>
<link rel="stylesheet" href="/replay.css">
</head>
<body>
<canvas id="screen" width="1280" height="720"></canvas>
<script type="module" src="/replay.js"></script>
</body>
</html>`;
}

function buildReplayCss() {
  return `body { margin: 0; background: #000; overflow: hidden; }
#screen { display: block; width: 1280px; height: 720px; background: #000; }
`;
}

function buildReplayJs() {
  return `import { WebGpuExecutor } from '/replay-bundle.js';

window.__ehReplay = async (savePng) => {
  const logs = [];
  const resp = await fetch('/snapshot.bin');
  if (!resp.ok) throw new Error('snapshot fetch failed: ' + resp.status);
  const buf = await resp.arrayBuffer();
  const canvas = document.getElementById('screen');
  const exec = new WebGpuExecutor();
  exec.exactPipelines = true;
  exec.enableMips = ${process.env.EH_MIPS === "0" ? "false" : "true"};
  await exec.init(canvas, (m) => {
    logs.push(m);
    console.log('[GPU-REPLAY]', m);
  });
  const t0 = performance.now();
  await exec.replayFrameSnapshot(buf);
  const cap = await exec.capturePresentRgba();
  const elapsedMs = performance.now() - t0;
  if (savePng) {
    await fetch('/save-png?w=' + cap.width + '&h=' + cap.height, {
      method: 'POST',
      body: cap.rgba.buffer,
    });
  }
  return {
    width: cap.width,
    height: cap.height,
    sha256: cap.sha256,
    nonBlackRatio: cap.nonBlackRatio,
    elapsedMs: Math.round(elapsedMs * 10) / 10,
    stats: { ...exec.stats },
    logs: logs.slice(0, 40),
  };
};
`;
}

async function main() {
  const loads = Math.max(1, Number(process.env.EH_REPLAY_LOADS || 3));
  if (!fs.existsSync(SNAPSHOT_PATH)) {
    console.error(`[replay] Missing snapshot: ${SNAPSHOT_PATH}`);
    process.exit(1);
  }

  await esbuild.build({
    entryPoints: [path.join(ROOT, "src", "web-runtime", "webgpu-executor.ts")],
    outfile: BUNDLE_PATH,
    bundle: true,
    format: "esm",
    target: "es2022",
    platform: "browser",
  });

  const html = buildReplayHtml();
  const css = buildReplayCss();
  const js = buildReplayJs();
  const server = http.createServer((req, res) => {
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    res.setHeader(
      "Content-Security-Policy",
      "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'"
    );
    const pathname = new URL(req.url, "http://127.0.0.1").pathname;
    if (pathname === "/replay.html") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(html);
      return;
    }
    if (pathname === "/replay.css") {
      res.writeHead(200, { "Content-Type": "text/css; charset=utf-8" });
      res.end(css);
      return;
    }
    if (pathname === "/replay.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      res.end(js);
      return;
    }
    if (pathname === "/replay-bundle.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(BUNDLE_PATH).pipe(res);
      return;
    }
    if (pathname === "/snapshot.bin") {
      res.writeHead(200, { "Content-Type": "application/octet-stream" });
      fs.createReadStream(SNAPSHOT_PATH).pipe(res);
      return;
    }
    if (pathname === "/save-png" && req.method === "POST") {
      const u = new URL(req.url, "http://127.0.0.1");
      const w = Number(u.searchParams.get("w") || 1280);
      const h = Number(u.searchParams.get("h") || 720);
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        const rgba = Buffer.concat(chunks);
        fs.writeFileSync(PNG_PATH, encodePngRgba(rgba, w, h));
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end('{"ok":true}');
      });
      return;
    }
    res.writeHead(404);
    res.end("not found");
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  const externalRequests = [];
  const results = [];

  const runId = `${process.pid}-${Date.now()}`;
  const tmpDir = assertInsideBuild(ROOT, path.join(GAME_BUILD, `replay-tmp-${runId}`));
  fs.mkdirSync(tmpDir, { recursive: true });

  try {
    for (let i = 0; i < loads; i++) {
      const profileDir = assertInsideBuild(ROOT, path.join(GAME_BUILD, `replay-profile-${runId}-${i}`));
      fs.mkdirSync(profileDir, { recursive: true });
      let context = null;
      try {
        context = await chromium.launchPersistentContext(profileDir, {
          executablePath: BROWSER,
          headless: true,
          viewport: { width: 1280, height: 720 },
          args: [
            "--enable-unsafe-webgpu",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
          ],
          env: { ...process.env, TEMP: tmpDir, TMP: tmpDir },
        });
        const page = context.pages()[0] || (await context.newPage());
        page.on("request", (req) => {
          const u = req.url();
          if (!u.startsWith(origin) && !u.startsWith("blob:") && !u.startsWith("data:")) {
            externalRequests.push(u);
          }
        });
        page.on("console", (msg) => {
          const t = msg.text();
          if (i === 0 && (t.includes("[GPU-REPLAY]") || msg.type() === "error")) {
            console.log(t);
          }
        });
        await page.goto(`${origin}/replay.html`, { waitUntil: "domcontentloaded", timeout: 30000 });
        const r = await page.evaluate((savePng) => window.__ehReplay(savePng), i === 0);
        results.push(r);
        console.log(
          `[replay] cold load #${i + 1}/${loads}: sha256=${r.sha256.slice(0, 16)} nonBlack=${(r.nonBlackRatio * 100).toFixed(1)}% draws=${r.stats.drawsExecuted}/${r.stats.drawsSkipped} resolves=${r.stats.resolvesExecuted}/${r.stats.resolvesSkipped} err=${r.stats.shaderErrors}/${r.stats.pipelineErrors} ms=${r.elapsedMs}`
        );
      } finally {
        if (context) await context.close().catch(() => {});
        fs.rmSync(profileDir, { recursive: true, force: true });
      }
    }
  } finally {
    server.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  const hashes = results.map((r) => r.sha256);
  const allIdentical = hashes.length === loads && hashes.every((h) => h && h === hashes[0]);
  const allZeroErrorsAndSkips =
    results.length === loads &&
    results.every(
      (r) =>
        r.stats &&
        r.stats.drawsExecuted > 0 &&
        r.stats.drawsSkipped === 0 &&
        r.stats.resolvesExecuted > 0 &&
        r.stats.resolvesSkipped === 0 &&
        r.stats.shaderErrors === 0 &&
        r.stats.pipelineErrors === 0
    );
  const sha256File = (p) => crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
  const sourceFiles = [
    "tools/replay-frame.js",
    "src/web-runtime/webgpu-executor.ts",
    "src/web-runtime/xenos-wgsl.ts",
    "src/web-runtime/xenos-texture.ts",
    "src/web-runtime/xenos-mips.ts",
    "src/web-runtime/exact-hash.ts",
  ];
  const sourceHashes = Object.fromEntries(sourceFiles.map((rel) => [rel, sha256File(path.join(ROOT, rel))]));
  const report = {
    ranAt: new Date().toISOString(),
    snapshotBytes: fs.statSync(SNAPSHOT_PATH).size,
    snapshotSha256: sha256File(SNAPSHOT_PATH),
    pngSha256: fs.existsSync(PNG_PATH) ? sha256File(PNG_PATH) : "",
    sourceHashes,
    loads,
    allIdentical,
    allZeroErrorsAndSkips,
    sha256: hashes[0] || "",
    hashes,
    externalRequestCount: externalRequests.length,
    externalRequests,
    firstRun: results[0] || null,
  };
  fs.writeFileSync(REPORT_PATH, JSON.stringify(report, null, 2));
  console.log(
    `[replay] Summary: identical=${allIdentical} zeroErrSkip=${allZeroErrorsAndSkips} sha256=${report.sha256.slice(0, 16)} externalRequests=${report.externalRequestCount}`
  );
  if (!allIdentical || !allZeroErrorsAndSkips || externalRequests.length > 0) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error("[replay] FATAL:", err);
  process.exit(1);
});
