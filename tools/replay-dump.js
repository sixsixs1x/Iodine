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

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const GAME_BUILD = assertInsideBuild(ROOT, path.join(ROOT, "build", "game"));
const snapIdx = process.argv.indexOf("--snapshot");
const SNAPSHOT_PATH = assertInsideBuild(ROOT, snapIdx > 0 ? path.resolve(ROOT, process.argv[snapIdx + 1]) : path.join(GAME_BUILD, "drive-frame-snapshot.bin"));
const BUNDLE_PATH = assertInsideBuild(ROOT, path.join(GAME_BUILD, "replay-dump-bundle.js"));
const outIdx = process.argv.indexOf("--out");
const DUMP_DIR = assertInsideBuild(ROOT, outIdx > 0 ? path.resolve(ROOT, process.argv[outIdx + 1]) : path.join(GAME_BUILD, "dump"));
const maxIdx = process.argv.indexOf("--max");
const MAX_DUMPS = maxIdx > 0 ? Number(process.argv[maxIdx + 1]) : 400;
const repeatIdx = process.argv.indexOf("--repeat");
const REPEAT_FRAMES = repeatIdx > 0 ? Math.max(1, Math.floor(Number(process.argv[repeatIdx + 1]) || 1)) : 1;

function encodePngRgba(rgba, width, height) {
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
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
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const stride = width * 4;
  const raw = Buffer.allocUnsafe(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0;
    rgba.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", ihdr),
    chunk("IDAT", zlib.deflateSync(raw, { level: 3 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * Math.pow(2, -24);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * Math.pow(2, e - 15);
}

function toFloatRgba(raw, fmt, w, h, bpr) {
  const out = new Float32Array(w * h * 4);
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      if (fmt === "rgba8unorm") {
        const p = y * bpr + x * 4;
        for (let c = 0; c < 4; c++) out[o + c] = raw[p + c] / 255;
      } else if (fmt === "rgb10a2unorm") {
        const v = dv.getUint32(y * bpr + x * 4, true);
        out[o] = (v & 0x3ff) / 1023;
        out[o + 1] = ((v >>> 10) & 0x3ff) / 1023;
        out[o + 2] = ((v >>> 20) & 0x3ff) / 1023;
        out[o + 3] = (v >>> 30) / 3;
      } else if (fmt === "rgba16float") {
        const p = y * bpr + x * 8;
        for (let c = 0; c < 4; c++) out[o + c] = halfToFloat(dv.getUint16(p + c * 2, true));
      } else if (fmt === "rg16float") {
        const p = y * bpr + x * 4;
        out[o] = halfToFloat(dv.getUint16(p, true));
        out[o + 1] = halfToFloat(dv.getUint16(p + 2, true));
        out[o + 3] = 1;
      } else if (fmt === "r32float") {
        const v = dv.getFloat32(y * bpr + x * 4, true);
        out[o] = out[o + 1] = out[o + 2] = v;
        out[o + 3] = 1;
      } else if (fmt === "rg32float") {
        const p = y * bpr + x * 8;
        out[o] = dv.getFloat32(p, true);
        out[o + 1] = dv.getFloat32(p + 4, true);
        out[o + 3] = 1;
      }
    }
  }
  return out;
}

function statsOf(f) {
  const n = f.length / 4;
  const mean = [0, 0, 0, 0];
  const max = [-Infinity, -Infinity, -Infinity, -Infinity];
  const min = [Infinity, Infinity, Infinity, Infinity];
  let nan = 0;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 4; c++) {
      const v = f[i * 4 + c];
      if (!Number.isFinite(v)) {
        nan++;
        continue;
      }
      mean[c] += v;
      if (v > max[c]) max[c] = v;
      if (v < min[c]) min[c] = v;
    }
  }
  const r = (v) => Math.round(v * 1000) / 1000;
  return { mean: mean.map((v) => r(v / n)), min: min.map(r), max: max.map(r), nonFinite: nan };
}

function toPng8(f, w, h) {
  const out = Buffer.alloc(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    for (let c = 0; c < 3; c++) {
      const v = f[i * 4 + c];
      out[i * 4 + c] = Number.isFinite(v) ? Math.max(0, Math.min(255, Math.round(v * 255))) : 255;
    }
    out[i * 4 + 3] = 255;
  }
  return out;
}

const PAGE_JS = `import { WebGpuExecutor } from '/bundle.js';
const BPP = { rgba8unorm: 4, rgb10a2unorm: 4, rg16float: 4, r32float: 4, rgba16float: 8, rg32float: 8 };
window.__ehDump = async (maxDumps, repeatFrames = 1) => {
  const buf = await (await fetch('/snapshot.bin')).arrayBuffer();
  const exec = new WebGpuExecutor();
  exec.exactPipelines = true;
  const logs = [];
  await exec.init(null, (m) => logs.push(m));
  const taps = [];
  exec.debugConstsFor = new Set(window.__ehConstKeys || []);
  exec.debugShaderOverride = new Map(Object.entries(window.__ehOverrides || {}));
  exec.debugSurfaceAfterDraw = new Set(window.__ehSurfDraws || []);
  const events = [];
  const psWgsl = {};
  const installTaps = () => {
    exec.debugDrawTap = (info) => {
      if (info.psWgsl && !psWgsl[info.ps]) psWgsl[info.ps] = info.psWgsl;
      delete info.psWgsl;
      if (info.vsWgsl && !psWgsl['vs_' + info.vs]) psWgsl['vs_' + info.vs] = info.vsWgsl;
      delete info.vsWgsl;
      events.push({ kind: 'draw', i: events.length, ...info });
    };
    exec.debugResolveTap = (enc, tex, format, phys, x, y, w, h) => {
      if (taps.length >= maxDumps || !BPP[format]) return;
      const re = events.filter((e) => e.kind === 'resolve' && e.tap === undefined && e.dst === '0x' + phys.toString(16))[0];
      if (re) re.tap = taps.length;
      const bpr = Math.ceil((tex.width * BPP[format]) / 256) * 256;
      const rb = exec.device.createBuffer({ size: bpr * tex.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: bpr, rowsPerImage: tex.height }, [tex.width, tex.height]);
      taps.push({ rb, format, phys, rect: [x, y, w, h], width: tex.width, height: tex.height, bpr });
    };
  };
  if (repeatFrames <= 1) {
    installTaps();
    await exec.replayFrameSnapshot(buf);
  } else {
    const snap = exec.loadFrameSnapshot(buf);
    for (let k = 0; k < repeatFrames - 1; k++) {
      await snap.run(snap.swapIdx + k);
    }
    installTaps();
    await snap.run(snap.swapIdx + repeatFrames - 1);
  }
  const cap = await exec.capturePresentRgba();
  for (let i = 0; i < taps.length; i++) {
    const t = taps[i];
    await t.rb.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(t.rb.getMappedRange()).slice();
    t.rb.unmap(); t.rb.destroy();
    await fetch('/save?i=' + i + '&fmt=' + t.format + '&w=' + t.width + '&h=' + t.height + '&bpr=' + t.bpr +
      '&phys=' + t.phys + '&rect=' + t.rect.join(','), { method: 'POST', body: bytes });
  }
  await fetch('/save?i=present&fmt=rgba8unorm&w=' + cap.width + '&h=' + cap.height + '&bpr=' + cap.width * 4 + '&phys=0&rect=0,0,' + cap.width + ',' + cap.height, { method: 'POST', body: cap.rgba });
  await fetch('/events', { method: 'POST', body: JSON.stringify({ events, psWgsl }) });
  return { count: taps.length, stats: { ...exec.stats }, logs: logs.slice(0, 60) };
};`;

async function main() {
  if (!fs.existsSync(SNAPSHOT_PATH)) throw new Error(`missing ${SNAPSHOT_PATH}`);
  fs.rmSync(DUMP_DIR, { recursive: true, force: true });
  fs.mkdirSync(DUMP_DIR, { recursive: true });
  await esbuild.build({
    entryPoints: [path.join(ROOT, "src", "web-runtime", "webgpu-executor.ts")],
    outfile: BUNDLE_PATH,
    bundle: true,
    format: "esm",
    target: "es2022",
    platform: "browser",
  });
  const index = [];
  const server = http.createServer((req, res) => {
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    res.setHeader("Content-Security-Policy", "default-src 'self'; script-src 'self'; connect-src 'self'");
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
    } else if (u.pathname === "/events" && req.method === "POST") {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        const { events, psWgsl } = JSON.parse(Buffer.concat(chunks).toString("utf8"));
        fs.writeFileSync(assertInsideBuild(ROOT, path.join(DUMP_DIR, "events.json")), "[\n" + events.map((e) => JSON.stringify(e)).join(",\n") + "\n]\n");
        const wdir = assertInsideBuild(ROOT, path.join(DUMP_DIR, "ps"));
        fs.mkdirSync(wdir, { recursive: true });
        for (const [k, v] of Object.entries(psWgsl)) fs.writeFileSync(assertInsideBuild(ROOT, path.join(wdir, k + ".wgsl")), v);
        res.writeHead(200);
        res.end("ok");
      });
    } else if (u.pathname === "/save" && req.method === "POST") {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        const raw = Buffer.concat(chunks);
        const q = Object.fromEntries(u.searchParams);
        const w = Number(q.w), h = Number(q.h), bpr = Number(q.bpr);
        const f = toFloatRgba(raw, q.fmt, w, h, bpr);
        const id = q.i === "present" ? "present" : String(q.i).padStart(3, "0");
        const phys = Number(q.phys);
        const name = `${id}_${phys.toString(16)}_${w}x${h}_${q.fmt}.png`;
        fs.writeFileSync(assertInsideBuild(ROOT, path.join(DUMP_DIR, name)), encodePngRgba(toPng8(f, w, h), w, h));
        index.push({ id, file: name, phys: "0x" + phys.toString(16), fmt: q.fmt, size: [w, h], rect: q.rect, ...statsOf(f) });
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
  const profileDir = assertInsideBuild(ROOT, path.join(GAME_BUILD, `dump-profile-${process.pid}`));
  let ctx = null;
  try {
    ctx = await chromium.launchPersistentContext(profileDir, {
      executablePath: BROWSER,
      headless: true,
      args: ["--enable-unsafe-webgpu"],
      env: { ...process.env, TEMP: profileDir, TMP: profileDir },
    });
    const page = ctx.pages()[0] || (await ctx.newPage());
    page.on("request", (r) => {
      if (!r.url().startsWith(origin)) throw new Error(`external request ${r.url()}`);
    });
    await page.goto(origin + "/");
    await page.evaluate((k) => { window.__ehConstKeys = k; }, (process.env.EH_DUMP_CONST_KEYS || '').split(',').filter(Boolean));
    const overrides = {};
    for (const ent of (process.env.EH_DUMP_OVERRIDE || '').split(',').filter(Boolean)) {
      const [k, f] = ent.split('=');
      overrides[k] = fs.readFileSync(assertInsideBuild(ROOT, path.resolve(ROOT, f)), 'utf8');
    }
    await page.evaluate((o) => { window.__ehOverrides = o; }, overrides);
    await page.evaluate((d) => { window.__ehSurfDraws = d; }, (process.env.EH_DUMP_SURF_DRAWS || '').split(',').filter(Boolean).map(Number));
    const r = await page.evaluate(({ m, rep }) => window.__ehDump(m, rep), { m: MAX_DUMPS, rep: REPEAT_FRAMES });
    index.sort((a, b) => (a.id < b.id ? -1 : 1));
    const shaFile = (p) => crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
    const dumpSourceFiles = [
      "tools/replay-dump.js",
      "src/web-runtime/webgpu-executor.ts",
      "src/web-runtime/xenos-wgsl.ts",
      "src/web-runtime/xenos-texture.ts",
      "src/web-runtime/xenos-mips.ts",
      "src/web-runtime/exact-hash.ts",
    ];
    const presentEntry = index.find((t) => t.id === "present");
    const presentPngPath = presentEntry ? path.join(DUMP_DIR, presentEntry.file) : null;
    fs.writeFileSync(
      assertInsideBuild(ROOT, path.join(DUMP_DIR, "index.json")),
      JSON.stringify(
        {
          ranAt: new Date().toISOString(),
          snapshot: path.relative(ROOT, SNAPSHOT_PATH).replace(/\\/g, "/"),
          snapshotSha256: shaFile(SNAPSHOT_PATH),
          repeatCount: REPEAT_FRAMES,
          presentPngSha256: presentPngPath && fs.existsSync(presentPngPath) ? shaFile(presentPngPath) : "",
          sourceHashes: Object.fromEntries(dumpSourceFiles.map((rel) => [rel, shaFile(path.join(ROOT, rel))])),
          stats: r.stats,
          logs: r.logs,
          targets: index,
        },
        null,
        1
      )
    );
    console.log(`[replay-dump] ${r.count} resolve taps + present -> ${DUMP_DIR}`);
  } finally {
    if (ctx) await ctx.close().catch(() => {});
    server.close();
    fs.rmSync(profileDir, { recursive: true, force: true });
  }
}

main().catch((e) => {
  console.error("[replay-dump] FATAL", e);
  process.exit(1);
});
