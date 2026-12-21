#!/usr/bin/env node

import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import esbuild from "esbuild";
import { assertInsideBuild, BROWSER } from "./toolchain.js";
import { spawn } from "node:child_process";
import { setTimeout as delay } from "node:timers/promises";
import { PipeCache } from "./pipecache.js";
import { readExactAsync, readExactSync } from "./vfs-read.js";
import { enforceLoopbackRequest } from "./loopback-guard.js";
import { visibleSummary } from "./visible-summary.js";

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodePngRgba(buf) {
  if (buf.length < 33 || buf.readUInt32BE(0) !== 0x89504e47 || buf.readUInt32BE(4) !== 0x0d0a1a0a) {
    throw new Error("Invalid PNG signature");
  }
  let width = 0, height = 0, bitDepth = 0, colorType = 0;
  const idatChunks = [];
  let off = 8;
  while (off + 12 <= buf.length) {
    const len = buf.readUInt32BE(off);
    const type = buf.subarray(off + 4, off + 8).toString("ascii");
    const data = buf.subarray(off + 8, off + 8 + len);
    off += 12 + len;
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === "IDAT") {
      idatChunks.push(data);
    } else if (type === "IEND") {
      break;
    }
  }
  if (bitDepth !== 8 || (colorType !== 2 && colorType !== 6)) {
    throw new Error(`Unsupported PNG format bitDepth=${bitDepth} colorType=${colorType}`);
  }
  const bpp = colorType === 6 ? 4 : 3;
  const stride = width * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const pixels = new Uint8Array(width * height * bpp);
  for (let y = 0; y < height; y++) {
    const rowStart = y * (stride + 1);
    const filter = raw[rowStart];
    const dstOff = y * stride;
    const prevOff = (y - 1) * stride;
    for (let x = 0; x < stride; x++) {
      const f = raw[rowStart + 1 + x];
      const a = x >= bpp ? pixels[dstOff + x - bpp] : 0;
      const b = y > 0 ? pixels[prevOff + x] : 0;
      const c = x >= bpp && y > 0 ? pixels[prevOff + x - bpp] : 0;
      let val = f;
      if (filter === 1) val = (f + a) & 0xff;
      else if (filter === 2) val = (f + b) & 0xff;
      else if (filter === 3) val = (f + ((a + b) >>> 1)) & 0xff;
      else if (filter === 4) val = (f + paethPredictor(a, b, c)) & 0xff;
      pixels[dstOff + x] = val;
    }
  }
  return { width, height, bpp, pixels };
}

function meanRgbAbsDiff(pngBufA, pngBufB) {
  const a = decodePngRgba(pngBufA);
  const b = decodePngRgba(pngBufB);
  if (a.width !== b.width || a.height !== b.height) {
    throw new Error(`PNG dimension mismatch ${a.width}x${a.height} vs ${b.width}x${b.height}`);
  }
  const n = a.width * a.height;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const ia = i * a.bpp;
    const ib = i * b.bpp;
    sum += Math.abs(a.pixels[ia] - b.pixels[ib]);
    sum += Math.abs(a.pixels[ia + 1] - b.pixels[ib + 1]);
    sum += Math.abs(a.pixels[ia + 2] - b.pixels[ib + 2]);
  }
  return Number((sum / (n * 3)).toFixed(3));
}

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const TITLE_CONFIG = JSON.parse(fs.readFileSync(path.join(ROOT, "title-config.json"), "utf8"));
const TITLE_ID = String(TITLE_CONFIG.titleId || "").trim();
const MODULE_PREFIX = String(TITLE_CONFIG.modulePrefix || "iodine_gow3").trim();

const GAME_BUILD = assertInsideBuild(ROOT, path.join(ROOT, "build", "game"));
const VISIBLE = process.argv.includes("--visible");
const runId = `${process.pid}-${Date.now()}-${crypto.randomBytes(3).toString("hex")}`;
const CENSUS_OUT = assertInsideBuild(ROOT, path.join(ROOT, "build", "census", VISIBLE ? `visible-${runId}` : ""));
const CACHE_SCRATCH = assertInsideBuild(ROOT, path.join(VISIBLE ? CENSUS_OUT : GAME_BUILD, "cache-scratch"));
const CODEGEN_DIR = path.resolve(ROOT, "assets-staging", "game", "codegen");
const TU_DIR = path.resolve(ROOT, "assets-staging", "game", "title-update");
const MAX_SINGLE_READ = 4 * 1024 * 1024;

let DURATION_SEC = VISIBLE ? 440 : 35;
let TAP_START = false;
let CAMPAIGN_SEQ = false;
let CHAPTER_PROBE = false;
let WALK_ANCHORED = false;
let ARCADE_SEQ = false;
let VERSUS_SEQ = false;
let PROFILE_WORKERS = false;
let CAPTURE_SNAPSHOT = false;
for (let i = 2; i < process.argv.length; i++) {
  if (process.argv[i] === "--visible") continue;
  if (process.argv[i] === "--duration" && process.argv[i + 1]) {
    if (VISIBLE && !/^[1-9]\d*$/.test(process.argv[i + 1])) throw new Error("Invalid visible duration");
    DURATION_SEC = Math.max(5, Math.min(600, Number(process.argv[++i]) || 35));
  } else if (process.argv[i] === "--tap-start") {
    TAP_START = true;
  } else if (process.argv[i] === "--campaign") {
    CAMPAIGN_SEQ = true;
  } else if (process.argv[i] === "--chapter-probe") {
    CHAPTER_PROBE = true;
  } else if (process.argv[i] === "--walk-anchored") {
    WALK_ANCHORED = true;
  } else if (process.argv[i] === "--arcade") {
    ARCADE_SEQ = true;
  } else if (process.argv[i] === "--versus") {
    VERSUS_SEQ = true;
  } else if (process.argv[i] === "--profile") {
    PROFILE_WORKERS = true;
  } else if (process.argv[i] === "--snapshot") {
    CAPTURE_SNAPSHOT = true;
  } else if (VISIBLE) {
    throw new Error("Unknown visible census argument");
  }
}

if (VISIBLE && (!CAMPAIGN_SEQ || WALK_ANCHORED || TAP_START || CHAPTER_PROBE || ARCADE_SEQ ||
    VERSUS_SEQ || PROFILE_WORKERS || CAPTURE_SNAPSHOT)) throw new Error("Use --visible --campaign [--duration 440]");
fs.mkdirSync(path.dirname(CENSUS_OUT), { recursive: true });
fs.mkdirSync(CENSUS_OUT, { recursive: !VISIBLE });
const profileDir = assertInsideBuild(ROOT, path.join(CENSUS_OUT, `.edge-profile-${runId}`));
const tempDir = assertInsideBuild(ROOT, path.join(CENSUS_OUT, `.edge-tmp-${runId}`));
fs.mkdirSync(profileDir, { recursive: true });
fs.mkdirSync(tempDir, { recursive: true });

process.env.TEMP = tempDir;
process.env.TMP = tempDir;
process.env.TMPDIR = tempDir;
const { chromium } = await import("playwright-core");

function wildcardMatchCi(text, pattern) {
  const s = text.toLowerCase();
  const p = (pattern || "*").toLowerCase();
  let si = 0, pi = 0, starP = -1, starS = 0;
  while (si < s.length) {
    if (pi < p.length && (p[pi] === "?" || p[pi] === s[si])) { si++; pi++; }
    else if (pi < p.length && p[pi] === "*") { starP = pi++; starS = si; }
    else if (starP !== -1) { pi = starP + 1; si = ++starS; }
    else return false;
  }
  while (pi < p.length && p[pi] === "*") pi++;
  return pi === p.length;
}

class CensusRangeVfs {
  constructor() {
    const idxPath = path.join(GAME_BUILD, "disc-index.json");
    const idx = JSON.parse(fs.readFileSync(idxPath, "utf8"));
    this.isoPath = idx.isoPath;
    this.isoFd = fs.openSync(idx.isoPath, "r");
    this.isoHandlePromise = fs.promises.open(idx.isoPath, "r");
    this.updateHandlePool = new Map();
    this.gameFiles = new Map();
    this.gameDirs = new Map([["", ""]]);
    for (const f of idx.files) {
      const orig = f.path.replace(/\\/g, "/").replace(/^\/+/, "");
      const norm = orig.toLowerCase();
      this.gameFiles.set(norm, { orig, offset: f.offset, size: f.size });
      const origParts = orig.split("/");
      let curOrig = "";
      for (let i = 0; i < origParts.length - 1; i++) {
        curOrig = curOrig ? `${curOrig}/${origParts[i]}` : origParts[i];
        const curNorm = curOrig.toLowerCase();
        if (!this.gameDirs.has(curNorm)) this.gameDirs.set(curNorm, curOrig);
      }
    }
    this.updateFiles = new Map();
    this.updateDirs = new Map([["", ""]]);
    const walkUpdate = (dir, prefix) => {
      for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, e.name);
        const rel = prefix ? `${prefix}/${e.name}` : e.name;
        const lower = rel.toLowerCase();
        if (e.isDirectory()) {
          this.updateDirs.set(lower, rel);
          walkUpdate(full, rel);
        } else if (e.isFile()) {
          this.updateFiles.set(lower, { orig: rel, hostPath: full, size: fs.statSync(full).size });
        }
      }
    };
    if (fs.existsSync(TU_DIR)) walkUpdate(TU_DIR, "");
    fs.mkdirSync(CACHE_SCRATCH, { recursive: true });
    this.openedPaths = new Set();
    this.missingPaths = new Set();
  }

  close() {
    if (this.isoFd !== null) { fs.closeSync(this.isoFd); this.isoFd = null; }
    if (this.isoHandlePromise) {
      this.isoHandlePromise.then((h) => h.close()).catch(() => {});
      this.isoHandlePromise = null;
    }
    for (const entry of this.updateHandlePool.values()) {
      entry.closing = true;
      if (entry.inUse === 0) entry.handlePromise.then((h) => h.close()).catch(() => {});
    }
    this.updateHandlePool.clear();
  }

  acquireUpdateHandle(hostPath) {
    let entry = this.updateHandlePool.get(hostPath);
    if (entry) {
      this.updateHandlePool.delete(hostPath);
      this.updateHandlePool.set(hostPath, entry);
      entry.inUse++;
      return entry;
    }
    entry = { handlePromise: fs.promises.open(hostPath, "r"), inUse: 1, closing: false };
    this.updateHandlePool.set(hostPath, entry);
    if (this.updateHandlePool.size > 16) {
      const oldestKey = this.updateHandlePool.keys().next().value;
      const oldest = this.updateHandlePool.get(oldestKey);
      this.updateHandlePool.delete(oldestKey);
      if (oldest) {
        oldest.closing = true;
        if (oldest.inUse === 0) oldest.handlePromise.then((h) => h.close()).catch(() => {});
      }
    }
    return entry;
  }

  releaseUpdateHandle(entry) {
    entry.inUse = Math.max(0, entry.inUse - 1);
    if (entry.closing && entry.inUse === 0) {
      entry.handlePromise.then((h) => h.close()).catch(() => {});
    }
  }

  normalize(raw) {
    let s = (raw || "").replace(/\\/g, "/").trim();
    if (s.toLowerCase().startsWith("/??/")) s = s.slice(4);
    let mount = "game";
    let rel = s;
    const m = /^([a-z0-9_]+):(.*)$/i.exec(s);
    if (m) {
      const prefix = m[1].toLowerCase();
      rel = m[2];
      if (prefix === "update") mount = "update";
      else if (prefix === "cache" || prefix === "hdd" || prefix === "save" || prefix === "title") mount = "cache";
      else mount = "game";
    }
    rel = rel.replace(/^\/+/, "").replace(/\/+$/, "").toLowerCase();
    return { mount, rel };
  }

  stat(rawPath, createDispFlags = 1) {
    const wantDir = (createDispFlags & 0x100) !== 0;
    const createDisp = createDispFlags & 0xff;
    const { mount, rel } = this.normalize(rawPath);
    if (mount === "cache") {
      if (!rel) return { exists: true, size: 0, isDir: true };
      const safeRel = rel.replace(/\.\./g, "_");
      const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
      if (fs.existsSync(full)) {
        const st = fs.statSync(full);
        if (!st.isDirectory() && (createDisp === 0 || createDisp === 4 || createDisp === 5)) {
          fs.truncateSync(full, 0);
          return { exists: true, size: 0, isDir: false };
        }
        return { exists: true, size: st.isDirectory() ? 0 : st.size, isDir: st.isDirectory() };
      }
      if (createDisp !== 1 && createDisp !== 4) {
        if (wantDir) {
          fs.mkdirSync(full, { recursive: true });
          return { exists: true, size: 0, isDir: true };
        }
        fs.mkdirSync(path.dirname(full), { recursive: true });
        fs.writeFileSync(full, Buffer.alloc(0));
        return { exists: true, size: 0, isDir: false };
      }
      return { exists: false, size: 0, isDir: false };
    }
    if (mount === "update") {
      if (!rel) return { exists: true, size: 0, isDir: true };
      const u = this.updateFiles.get(rel);
      if (u) { this.openedPaths.add(`update:${rel}`); return { exists: true, size: u.size, isDir: false }; }
      if (this.updateDirs.has(rel)) return { exists: true, size: 0, isDir: true };
      this.missingPaths.add(`update:${rel}`);
      return { exists: false, size: 0, isDir: false };
    }
    if (this.updateFiles.has(rel)) {
      this.openedPaths.add(`update-overlay:${rel}`);
      return { exists: true, size: this.updateFiles.get(rel).size, isDir: false };
    }
    const g = this.gameFiles.get(rel);
    if (g) {
      const key = `game:${rel}`;
      if (!this.openedPaths.has(key) && /sp_[a-z0-9_]+\.xxx$/i.test(rel)) {
        console.log(`[vfs] level package opened: ${path.basename(rel)}`);
      }
      this.openedPaths.add(key);
      return { exists: true, size: g.size, isDir: false };
    }
    if (this.gameDirs.has(rel) || this.updateDirs.has(rel)) return { exists: true, size: 0, isDir: true };
    if (rel) this.missingPaths.add(`game:${rel}`);
    return { exists: false, size: 0, isDir: false };
  }

  async readAsync(rawPath, offset, length) {
    const off = Math.max(0, Number(offset) || 0);
    const len = Math.min(MAX_SINGLE_READ, Math.max(0, Number(length) || 0));
    const { mount, rel } = this.normalize(rawPath);
    if (mount === "cache") {
      const safeRel = rel.replace(/\.\./g, "_");
      const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
      let fh = null;
      try {
        fh = await fs.promises.open(full, "r");
        const st = await fh.stat();
        if (st.isDirectory()) return null;
        return await readExactAsync(fh, Math.max(0, Math.min(len, st.size - off)), off);
      } catch {
        return null;
      } finally {
        if (fh) await fh.close().catch(() => {});
      }
    }
    const upd = this.updateFiles.get(rel);
    if (upd) {
      const entry = this.acquireUpdateHandle(upd.hostPath);
      try {
        const fh = await entry.handlePromise;
        return await readExactAsync(fh, Math.max(0, Math.min(len, upd.size - off)), off);
      } finally {
        this.releaseUpdateHandle(entry);
      }
    }
    if (mount === "game") {
      const g = this.gameFiles.get(rel);
      if (!g || !this.isoHandlePromise) return null;
      const fh = await this.isoHandlePromise;
      return await readExactAsync(fh, Math.max(0, Math.min(len, g.size - off)), g.offset + off);
    }
    return null;
  }

  read(rawPath, offset, length) {
    const off = Math.max(0, Number(offset) || 0);
    const len = Math.min(MAX_SINGLE_READ, Math.max(0, Number(length) || 0));
    const { mount, rel } = this.normalize(rawPath);
    if (mount === "cache") {
      const safeRel = rel.replace(/\.\./g, "_");
      const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
      if (!fs.existsSync(full) || fs.statSync(full).isDirectory()) return null;
      const fd = fs.openSync(full, "r");
      try {
        const st = fs.fstatSync(fd);
        return readExactSync(fd, Math.max(0, Math.min(len, st.size - off)), off);
      } finally { fs.closeSync(fd); }
    }
    const upd = this.updateFiles.get(rel);
    if (upd) {
      const fd = fs.openSync(upd.hostPath, "r");
      try { return readExactSync(fd, Math.max(0, Math.min(len, upd.size - off)), off); }
      finally { fs.closeSync(fd); }
    }
    if (mount === "game") {
      const g = this.gameFiles.get(rel);
      if (!g) return null;
      return readExactSync(this.isoFd, Math.max(0, Math.min(len, g.size - off)), g.offset + off);
    }
    return null;
  }

  write(rawPath, offset, dataBuf) {
    const { mount, rel } = this.normalize(rawPath);
    if (mount !== "cache" || !rel) return false;
    const safeRel = rel.replace(/\.\./g, "_");
    const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
    fs.mkdirSync(path.dirname(full), { recursive: true });
    const fd = fs.openSync(full, fs.existsSync(full) ? "r+" : "w+");
    try { fs.writeSync(fd, dataBuf, 0, dataBuf.length, Math.max(0, Number(offset) || 0)); }
    finally { fs.closeSync(fd); }
    return true;
  }

  truncate(rawPath, newSize) {
    const { mount, rel } = this.normalize(rawPath);
    if (mount !== "cache" || !rel) return false;
    const safeRel = rel.replace(/\.\./g, "_");
    const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
    if (!fs.existsSync(full)) return false;
    fs.truncateSync(full, Math.max(0, Number(newSize) || 0));
    return true;
  }

  unlink(rawPath, recursive = false) {
    const { mount, rel } = this.normalize(rawPath);
    if (mount !== "cache" || !rel) return false;
    const safeRel = rel.replace(/\.\./g, "_");
    const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
    if (!fs.existsSync(full)) return false;
    fs.rmSync(full, { recursive: !!recursive, force: true });
    return true;
  }

  rename(fromPath, toPath, replaceExisting = true) {
    const src = this.normalize(fromPath);
    const dst = this.normalize(toPath);
    if (src.mount !== "cache" || dst.mount !== "cache" || !src.rel || !dst.rel) return false;
    const fullSrc = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, src.rel.replace(/\.\./g, "_")));
    const fullDst = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, dst.rel.replace(/\.\./g, "_")));
    if (!fs.existsSync(fullSrc)) return false;
    if (fs.existsSync(fullDst)) {
      if (!replaceExisting) return false;
      fs.rmSync(fullDst, { recursive: true, force: true });
    }
    fs.mkdirSync(path.dirname(fullDst), { recursive: true });
    fs.renameSync(fullSrc, fullDst);
    return true;
  }

  listDir(rawDir, pattern = "*") {
    const { mount, rel } = this.normalize(rawDir);
    const out = new Map();
    if (mount === "cache") {
      const safeRel = rel ? rel.replace(/\.\./g, "_") : "";
      const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
      if (fs.existsSync(full) && fs.statSync(full).isDirectory()) {
        for (const e of fs.readdirSync(full, { withFileTypes: true })) {
          if (!wildcardMatchCi(e.name, pattern)) continue;
          const st = fs.statSync(path.join(full, e.name));
          out.set(e.name.toLowerCase(), { name: e.name, size: e.isDirectory() ? 0 : st.size, isDir: e.isDirectory() });
        }
      }
      return [...out.values()].sort((a, b) => a.name.localeCompare(b.name));
    }
    const prefix = rel ? `${rel}/` : "";
    const addMap = (fileMap, dirMap) => {
      for (const [k, v] of fileMap.entries()) {
        if (!k.startsWith(prefix)) continue;
        const restLower = k.slice(prefix.length);
        if (!restLower || restLower.includes("/")) continue;
        const origName = (v.orig || k).slice(prefix.length);
        if (!wildcardMatchCi(origName, pattern)) continue;
        out.set(restLower, { name: origName, size: v.size, isDir: false });
      }
      for (const [dLower, dOrig] of dirMap.entries()) {
        if (!dLower || !dLower.startsWith(prefix)) continue;
        const restLower = dLower.slice(prefix.length);
        if (!restLower || restLower.includes("/")) continue;
        const origName = dOrig.slice(prefix.length);
        if (!wildcardMatchCi(origName, pattern)) continue;
        if (!out.has(restLower)) out.set(restLower, { name: origName, size: 0, isDir: true });
      }
    };
    if (mount === "game") addMap(this.gameFiles, this.gameDirs);
    addMap(this.updateFiles, this.updateDirs);
    return [...out.values()].sort((a, b) => a.name.localeCompare(b.name));
  }

  readdirTsv(rawDir, pattern = "*") {
    return this.listDir(rawDir, pattern)
      .map((e) => `${e.name}\t${e.size}\t${e.isDir ? 1 : 0}`)
      .join("\n");
  }
}

async function bundleWorkers() {
  const bundleDir = assertInsideBuild(ROOT, path.join(CENSUS_OUT, "bundles"));
  fs.mkdirSync(bundleDir, { recursive: true });
  const buildOne = async (entry, outName) => {
    const outfile = assertInsideBuild(ROOT, path.join(bundleDir, outName));
    await esbuild.build({
      entryPoints: [path.join(ROOT, entry)],
      bundle: true,
      format: "esm",
      target: "es2022",
      outfile,
      sourcemap: false,
    });
    return outfile;
  };
  return {
    gpuWorker: await buildOne("src/web-runtime/webgpu-worker.ts", "webgpu-worker.js"),
    audioWorklet: await buildOne("src/web-runtime/audio-worklet.ts", "audio-worklet.js"),
    saveWorker: await buildOne("src/web-runtime/opfs-save-worker.ts", "opfs-save-worker.js"),
    inputLib: await buildOne("src/web-runtime/input.ts", "eh-input.js"),
  };
}

function buildHtml() {
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Iodine Boot Census</title>
<style>html,body{margin:0;background:#000;overflow:hidden}canvas{width:1280px;height:720px;display:block;background:#000}</style>
</head><body><canvas id="screen" width="1280" height="720"></canvas>
<script type="module" src="/boot.js"></script></body></html>`;
}

function buildBootJs() {
  return `import createTitleModule from '/${MODULE_PREFIX}.js';
import { ShooterDomInput } from '/eh-input.js';

const TITLE_ID = ${JSON.stringify(TITLE_ID)};
window.__CENSUS_STATE__ = {
  ready: false,
  bootRc: null,
  gpuStats: null,
  audioWorkletStats: null,
  error: null,
  telemetry: null,
  inputStats: {
    keyEvents: 0,
    mouseMoveEvents: 0,
    rejectedUnlockedMouseMoves: 0,
    mouseLookNonZeroSamples: 0,
    kbmNonZeroPushes: 0,
    gamepadNonZeroPolls: 0,
    pointerLockRequests: 0,
    pointerLockAcquired: false,
    pointerLockMode: 'unrequested',
    padOverridePushes: 0,
    anchoredPadOverridePushes: 0,
  },
};

async function run() {
  try {
    const audioCtx = new AudioContext({ sampleRate: 48000, latencyHint: 0.1 });
    await audioCtx.audioWorklet.addModule('/audio-worklet.js');
    const [xexResp, xexpResp] = await Promise.all([
      fetch('/xex/default.xex'),
      fetch('/xex/default.xexp'),
    ]);
    const xexBytes = new Uint8Array(await xexResp.arrayBuffer());
    const xexpBytes = new Uint8Array(await xexpResp.arrayBuffer());

    const mod = await createTitleModule({
      print: (t) => console.log('[WASM]', t),
      printErr: (t) => console.error('[WASM-ERR]', t),
    });

    if (typeof mod._eh_get_save_ipc_ptr === 'function') {
      const saveWorker = new Worker('/opfs-save-worker.js', { type: 'module' });
      const saveReadyP = new Promise((resolve, reject) => {
        saveWorker.onmessage = (ev) => {
          if (ev.data?.type === 'ready') resolve(ev.data);
          else if (ev.data?.type === 'error' && ev.data.reqId === undefined) reject(new Error(ev.data.error));
        };
        saveWorker.onerror = (e) => reject(new Error(e.message || 'save worker err'));
      });
      saveWorker.postMessage({
        type: 'init',
        namespace: TITLE_ID + '-g1census',
        wasmBuffer: mod.HEAPU8.buffer,
        ipcByteOffset: mod._eh_get_save_ipc_ptr(),
      });
      await saveReadyP;
      window.__CENSUS_SAVE_WORKER__ = saveWorker;
    }

    const gpuWorker = new Worker('/webgpu-worker.js', { type: 'module' });
    const canvas = document.getElementById('screen');
    const offscreen = canvas.transferControlToOffscreen();
    let reqId = 1;
    const snapWaiters = new Map();
    const recipeBatches = [];
    window.__CENSUS_TAKE_RECIPES__ = () => recipeBatches.shift() ?? null;
    const gpuReadyP = new Promise((resolve, reject) => {
      gpuWorker.onmessage = (ev) => {
        const d = ev.data || {};
        if (d.type === 'ready') resolve(d);
        else if (d.type === 'error') reject(new Error(d.message || d.error || 'gpu worker err'));
        else if (d.type === 'pipe_recipes') recipeBatches.push({recipes: d.recipes, shaders: d.shaders});
        else if (d.type === 'log') console.log('[GPU-W]', d.message);
        else if (d.type === 'stats_result') window.__CENSUS_STATE__.gpuStats = d.stats || null;
        else if (d.type === 'snapshot_result') {
          const w = snapWaiters.get(d.reqId);
          if (w) { snapWaiters.delete(d.reqId); w(d); }
        }
      };
      gpuWorker.onerror = (e) => reject(new Error(e.message || 'gpu worker onerror'));
    });
    window.__CENSUS_CAPTURE_SNAPSHOT__ = async (name) => {
      const id = reqId++;
      const res = await new Promise((resolve) => {
        const tm = setTimeout(() => { snapWaiters.delete(id); resolve({ error: 'snapshot timeout' }); }, 15000);
        snapWaiters.set(id, (d) => { clearTimeout(tm); resolve(d); });
        gpuWorker.postMessage({ type: 'snapshot', reqId: id });
      });
      if (!res?.buffer) return { ok: false, error: res?.error || 'no buffer' };
      const r = await fetch('/save-snapshot?name=' + encodeURIComponent(name), {
        method: 'POST',
        body: res.buffer,
      });
      return { ok: r.ok, bytes: res.buffer.byteLength, capture: res.capture ? { swapIdx: res.capture.swapIdx, sha256: res.capture.sha256, nonBlackRatio: res.capture.nonBlackRatio } : null };
    };
    gpuWorker.postMessage(
      {
        type: 'init',
        canvas: offscreen,
        wasmBuffer: mod.HEAPU8.buffer,
        wasmMemory: mod.wasmMemory,
        ipcByteOffset: mod._eh_get_gpu_ipc_ptr(),
        audioRingByteOffset: mod._eh_get_audio_ring_ptr(),
        recordPipes: ${CAMPAIGN_SEQ && !VISIBLE},
      },
      [offscreen]
    );
    await gpuReadyP;

    const audioNode = new AudioWorkletNode(audioCtx, 'eh-audio', {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      processorOptions: {
        sab: mod.HEAPU8.buffer,
        byteOffset: mod._eh_get_audio_ring_ptr(),
        capacityFrames: 32768,
        prefillFrames: 9216,
        gain: 1.0,
      },
    });
    audioNode.port.onmessage = (ev) => {
      const d = ev.data || {};
      if (d.type === 'stats') {
        window.__CENSUS_STATE__.audioWorkletStats = {
          primed: Boolean(d.primed),
          quanta: Number(d.quanta || 0),
          quantaAfterPrime: Number(d.quantaAfterPrime || 0),
          consumedQuantaAfterPrime: Number(d.consumedQuantaAfterPrime || 0),
          underruns: Number(d.underruns || 0),
          sustainedUnderruns: Number(d.sustainedUnderruns || 0),
          nonZeroQuanta: Number(d.nonZeroQuanta || 0),
          maxAbs: Number(d.maxAbs || 0),
          bufferedFrames: Number(d.bufferedFrames || 0),
          trims: Number(d.trims || 0),
          boundaryJumps: Number(d.boundaryJumps || 0),
        };
      }
    };
    audioNode.connect(audioCtx.destination);
    await audioCtx.resume().catch(() => {});

    if (typeof mod._eh_set_trace_flags === 'function') mod._eh_set_trace_flags(1);
    const xexPtr = mod._malloc(xexBytes.length);
    const xexpPtr = mod._malloc(xexpBytes.length);
    mod.HEAPU8.set(xexBytes, xexPtr);
    mod.HEAPU8.set(xexpBytes, xexpPtr);
    const rc = mod._eh_boot_title(xexPtr, xexBytes.length, xexpPtr, xexpBytes.length);
    mod._free(xexPtr);
    mod._free(xexpPtr);

    window.__CENSUS_MOD__ = mod;
    window.__CENSUS_GPU__ = gpuWorker;
    if (${VISIBLE}) window.__CENSUS_AUDIO_PORT__ = audioNode.port;
    window.__CENSUS_STATE__.bootRc = rc;
    window.__CENSUS_STATE__.ready = true;
    console.log('[BOOT] eh_boot_title rc=' + rc);

    let padOverride = null;
    let padOverrideGen = 0;
    let padPlan = null;
    let anchoredLive = false;
    let padOverridePushes = 0;
    let anchoredPadOverridePushes = 0;
    window.__CENSUS_MARK_ANCHORED_LIVE__ = () => { anchoredLive = true; };

    const origGetGamepads = navigator.getGamepads ? navigator.getGamepads.bind(navigator) : () => [];
    let synthGamepad = null;
    let synthGamepadGen = 0;
    navigator.getGamepads = () => (synthGamepad ? [synthGamepad] : origGetGamepads());
    window.__CENSUS_SET_SYNTH_GAMEPAD__ = (spec, holdMs = 0) => {
      synthGamepadGen++;
      const myGen = synthGamepadGen;
      if (!spec) {
        synthGamepad = null;
        return;
      }
      const buttons = Array.from({ length: 17 }, () => ({ pressed: false, touched: false, value: 0 }));
      for (const idx of spec.pressedButtons || []) {
        if (buttons[idx]) buttons[idx] = { pressed: true, touched: true, value: 1 };
      }
      if (typeof spec.lt === 'number' && spec.lt > 0) {
        buttons[6] = { pressed: spec.lt > 0.1, touched: true, value: Math.min(1, spec.lt) };
      }
      if (typeof spec.rt === 'number' && spec.rt > 0) {
        buttons[7] = { pressed: spec.rt > 0.1, touched: true, value: Math.min(1, spec.rt) };
      }
      synthGamepad = {
        id: 'Standard Gamepad (STANDARD GAMEPAD)',
        index: 0,
        connected: true,
        mapping: 'standard',
        timestamp: performance.now(),
        buttons,
        axes: Array.isArray(spec.axes) ? spec.axes.slice(0, 4) : [0, 0, 0, 0],
      };
      if (holdMs > 0) {
        setTimeout(() => {
          if (synthGamepadGen === myGen) synthGamepad = null;
        }, holdMs);
      }
    };

    const domInput = new ShooterDomInput({
      canvas,
      win: window,
      doc: document,
      nav: navigator,
      isActive: () => true,
    });

    window.__CENSUS_PAD_PLAN__ = (steps) => {
      const start = mod._eh_get_vd_swaps();
      padPlan = steps.map(s => ({
        start: start + Math.round(s.delaySec * 30),
        end: start + Math.round(s.delaySec * 30 + s.holdMs * 0.03),
        state: s,
      }));
    };
    window.__CENSUS_SET_PAD_OVERRIDE__ = (stateOrNull, holdMs = 0) => {
      padOverrideGen++;
      const myGen = padOverrideGen;
      padOverride = stateOrNull;
      if (stateOrNull) {
        padOverridePushes++;
        if (anchoredLive) anchoredPadOverridePushes++;
        if (holdMs > 0) {
          setTimeout(() => {
            if (padOverrideGen === myGen) padOverride = null;
          }, holdMs);
        }
      }
    };

    let lastInputMs = performance.now();
    const pollInputLoop = () => {
      if (typeof mod._eh_set_pad_state === 'function') {
        const now = performance.now();
        const dt = now - lastInputMs;
        lastInputMs = now;
        const state = domInput.sampleFrame(dt);
        window.__CENSUS_STATE__.inputStats = {
          ...domInput.stats,
          pointerLockMode: window.__CENSUS_POINTER_LOCK_MODE__ || 'unrequested',
          padOverridePushes,
          anchoredPadOverridePushes,
        };
        let buttons = state.buttons;
        let lt = state.lt;
        let rt = state.rt;
        let lx = state.lx;
        let ly = state.ly;
        let rx = state.rx;
        let ry = state.ry;
        let pad = padOverride;
        if (padPlan) {
          const swap = mod._eh_get_vd_swaps();
          while (padPlan.length && swap >= padPlan[0].end) padPlan.shift();
          if (!padPlan.length) padPlan = null;
          else if (swap >= padPlan[0].start) pad = padPlan[0].state;
        }
        if (pad) {
          buttons |= (pad.btn || 0);
          if ((pad.lt || 0) > lt) lt = pad.lt;
          if ((pad.rt || 0) > rt) rt = pad.rt;
          if (Math.abs(pad.lx || 0) > Math.abs(lx)) lx = pad.lx;
          if (Math.abs(pad.ly || 0) > Math.abs(ly)) ly = pad.ly;
          if (Math.abs(pad.rx || 0) > Math.abs(rx)) rx = pad.rx;
          if (Math.abs(pad.ry || 0) > Math.abs(ry)) ry = pad.ry;
        }
        mod._eh_set_pad_state(buttons, lt, rt, lx, ly, rx, ry);
      }
      requestAnimationFrame(pollInputLoop);
    };
    requestAnimationFrame(pollInputLoop);

    setInterval(() => {
      try {
        const ptr = mod._eh_poll_telemetry();
        window.__CENSUS_STATE__.telemetry = JSON.parse(mod.UTF8ToString(ptr));
        gpuWorker.postMessage({ type: 'stats', reqId: reqId++ });
        audioNode.port.postMessage({ type: 'stats', reqId: reqId++ });
      } catch (e) {}
    }, 500);
  } catch (e) {
    window.__CENSUS_STATE__.error = String(e?.stack || e);
    console.error('[BOOT-ERR]', e);
  }
}
run();
`;
}

function observeVisibleCampaign() {
  const visibility = { checks: 0, hidden: 0, blurred: 0 };
  function check(event) {
    visibility.checks++;
    visibility.visible = document.visibilityState === "visible";
    visibility.focused = document.hasFocus();
    if (!visibility.visible || event?.type === "pagehide") visibility.hidden++;
    if (!visibility.focused || event?.type === "blur") visibility.blurred++;
  }
  document.addEventListener("visibilitychange", check);
  window.addEventListener("blur", check);
  window.addEventListener("pagehide", check);
  document.addEventListener("pointerlockchange", () => {
    if (document.pointerLockElement) window.__CENSUS_POINTER_LOCK_MODE__ = "native";
  });
  check();
  setInterval(check, 250);
  let id = 0;
  function request(port, type) {
    const reqId = --id;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        port.removeEventListener("message", receive);
        reject(new Error("Visible counter timeout"));
      }, 5000);
      function receive({ data }) {
        if (data?.reqId !== reqId || data.type !== type) return;
        clearTimeout(timer);
        port.removeEventListener("message", receive);
        resolve(data);
      }
      port.addEventListener("message", receive);
      port.postMessage({ type: "stats", reqId });
    });
  }
  const points = [];
  let timer, pending, failed = false;
  async function sample() {
    const mod = window.__CENSUS_MOD__;
    const ms = performance.now();
    const vdSwaps = mod._eh_get_vd_swaps();
    const [gpu, audio] = await Promise.all([
      request(window.__CENSUS_GPU__, "stats_result"), request(window.__CENSUS_AUDIO_PORT__, "stats"),
    ]);
    const { framesPresented, framesCompleted, drawsExecuted } = gpu.stats;
    points.push({ ms, vdSwaps, framesPresented, framesCompleted, drawsExecuted,
      consumedQuantaAfterPrime: audio.consumedQuantaAfterPrime, responseMs: performance.now() - ms });
    return { gpuStats: gpu.stats, audioWorkletStats: audio };
  }
  window.__CENSUS_START_MEASURE__ = async () => {
    await sample();
    timer = setInterval(() => {
      if (!pending) pending = sample().catch(() => { failed = true; }).finally(() => { pending = null; });
    }, 250);
  };
  window.__CENSUS_END_MEASURE__ = async () => {
    clearInterval(timer);
    await pending;
    const mod = window.__CENSUS_MOD__;
    const final = await sample();
    final.telemetry = JSON.parse(mod.UTF8ToString(mod._eh_poll_telemetry()));
    check();
    return { visibility, points, final, failed, elapsedMs: performance.now() };
  };
}

function hashFile(rel) {
  const p = path.join(ROOT, rel);
  return fs.existsSync(p) ? crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex") : null;
}

async function main() {
  const wasmJs = path.join(GAME_BUILD, `${MODULE_PREFIX}.js`);
  const wasmBin = path.join(GAME_BUILD, `${MODULE_PREFIX}.wasm`);
  if (!fs.existsSync(wasmJs) || !fs.existsSync(wasmBin)) {
    throw new Error(`Missing linked WASM at ${wasmBin}. Run 'node tools/link.js' first.`);
  }

  const startHashes = VISIBLE ? Object.fromEntries([
    `build/game/${MODULE_PREFIX}.wasm`, `build/game/${MODULE_PREFIX}.js`,
    "tools/boot-census.js", "tools/visible-summary.js", "title-config.json",
    "tools/host/src/eh_kernel_io_video_audio.cpp", "src/web-runtime/webgpu-executor.ts",
    "src/web-runtime/webgpu-worker.ts", "src/web-runtime/xenos-wgsl.ts",
    "src/web-runtime/xenos-interpreter.ts", "src/web-runtime/xenos-interpreter-wgsl.ts",
    "src/web-runtime/hybrid-promotion.ts",
    "src/web-runtime/audio-worklet.ts", "src/web-runtime/input.ts",
  ].map(rel => [rel, hashFile(rel)])) : null;
  const bundles = await bundleWorkers();
  const vfs = new CensusRangeVfs();

  const server = http.createServer((req, res) => {
    if (!enforceLoopbackRequest(req, res, server)) return;
    const port = server.address()?.port;
    const urlObj = new URL(req.url, `http://127.0.0.1:${port}`);
    const pathname = urlObj.pathname;

    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    res.setHeader(
      "Content-Security-Policy",
      "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; connect-src 'self'; worker-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
    );

    if (pathname === "/favicon.ico") { res.writeHead(204); res.end(); return; }
    if (pathname === "/" || pathname === "/index.html") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(buildHtml());
      return;
    }
    if (pathname === "/boot.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      res.end(buildBootJs());
      return;
    }
    if (pathname === "/webgpu-worker.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(bundles.gpuWorker).pipe(res);
      return;
    }
    if (pathname === "/audio-worklet.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(bundles.audioWorklet).pipe(res);
      return;
    }
    if (pathname === "/opfs-save-worker.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(bundles.saveWorker).pipe(res);
      return;
    }
    if (pathname === "/eh-input.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(bundles.inputLib).pipe(res);
      return;
    }
    if (pathname === `/${MODULE_PREFIX}.js`) {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(wasmJs).pipe(res);
      return;
    }
    if (pathname === `/${MODULE_PREFIX}.wasm`) {
      res.writeHead(200, { "Content-Type": "application/wasm" });
      fs.createReadStream(wasmBin).pipe(res);
      return;
    }
    if (pathname === "/xex/default.xex" || pathname === "/xex/default.xexp") {
      const fname = pathname.endsWith(".xexp") ? "default.xexp" : "default.xex";
      res.writeHead(200, { "Content-Type": "application/octet-stream" });
      fs.createReadStream(path.join(CODEGEN_DIR, fname)).pipe(res);
      return;
    }
    if (pathname === "/eh-vfs/stat" && req.method === "GET") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify(vfs.stat(urlObj.searchParams.get("path") || "", Number(urlObj.searchParams.get("disp") || 1))));
      return;
    }
    if (pathname === "/eh-vfs/open" && req.method === "POST") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify(vfs.stat(urlObj.searchParams.get("path") || "", Number(urlObj.searchParams.get("create") || 1))));
      return;
    }
    if (pathname === "/eh-vfs/read" && req.method === "GET") {
      vfs.readAsync(urlObj.searchParams.get("path") || "", urlObj.searchParams.get("offset"), urlObj.searchParams.get("length"))
        .then((buf) => {
          if (buf === null) { res.writeHead(404); res.end(); return; }
          res.writeHead(200, { "Content-Type": "application/octet-stream", "Content-Length": String(buf.length) });
          res.end(buf);
        })
        .catch(() => {
          if (!res.headersSent) res.writeHead(500);
          res.end();
        });
      return;
    }
    if (pathname === "/eh-vfs/write" && req.method === "POST") {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        const ok = vfs.write(urlObj.searchParams.get("path") || "", urlObj.searchParams.get("offset"), Buffer.concat(chunks));
        res.writeHead(ok ? 200 : 400);
        res.end();
      });
      return;
    }
    if (pathname === "/eh-vfs/flush" && req.method === "POST") {
      res.writeHead(204);
      res.end();
      return;
    }
    if (pathname === "/eh-vfs/truncate" && req.method === "POST") {
      const ok = vfs.truncate(urlObj.searchParams.get("path") || "", urlObj.searchParams.get("size"));
      res.writeHead(ok ? 204 : 400);
      res.end();
      return;
    }
    if ((pathname === "/eh-vfs/delete" || pathname === "/eh-vfs/unlink") && req.method === "POST") {
      const ok = vfs.unlink(urlObj.searchParams.get("path") || "", urlObj.searchParams.get("recursive") === "1");
      res.writeHead(ok ? 204 : 404);
      res.end();
      return;
    }
    if (pathname === "/eh-vfs/rename" && req.method === "POST") {
      const ok = vfs.rename(
        urlObj.searchParams.get("from") || "",
        urlObj.searchParams.get("to") || "",
        urlObj.searchParams.get("replace") !== "0"
      );
      res.writeHead(ok ? 204 : 403);
      res.end();
      return;
    }
    if (pathname === "/save-snapshot" && req.method === "POST") {
      const safeName = (urlObj.searchParams.get("name") || "frame").replace(/[^a-z0-9_-]/gi, "") + ".bin";
      const outPath = assertInsideBuild(ROOT, path.join(CENSUS_OUT, safeName));
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        const buf = Buffer.concat(chunks);
        fs.writeFileSync(outPath, buf);
        console.log(`[census] Saved snapshot ${path.relative(ROOT, outPath)} (${(buf.length / 1048576).toFixed(2)} MiB)`);
        res.writeHead(200, { "Content-Type": "text/plain" });
        res.end("ok");
      });
      return;
    }
    if (pathname === "/eh-vfs/readdir" && req.method === "GET") {
      res.writeHead(200, { "Content-Type": "text/plain; charset=utf-8" });
      res.end(vfs.readdirTsv(urlObj.searchParams.get("path") || "", urlObj.searchParams.get("wildcard") || "*"));
      return;
    }
    res.writeHead(404);
    res.end("not found");
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;

  let context = null;
  let edge, browser;
  let consoleErrorCount = 0;
  let consoleWarnCount = 0;
  const pageErrors = [];
  const externalRequests = [];
  const unresolvedIndirects = [];
  let sbrkHex = null;
  let memexportDraws = 0;
  let memexportKiB = 0;
  const samples = [];
  const screenshots = [];

  try {
    if (VISIBLE) {
      edge = spawn(BROWSER, [`--user-data-dir=${profileDir}`, "--remote-debugging-port=0",
        "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
        "--autoplay-policy=no-user-gesture-required", "about:blank"], { stdio: "ignore" });
      const portFile = path.join(profileDir, "DevToolsActivePort");
      for (let i = 0; i < 150 && !fs.existsSync(portFile) && edge.exitCode === null; i++) await delay(100);
      const [port, endpoint] = fs.readFileSync(portFile, "utf8").trim().split(/\r?\n/);
      if (!/^\d+$/.test(port) || !/^\/devtools\/browser\/[\w-]+$/.test(endpoint)) throw new Error("Invalid Edge endpoint");
      browser = await chromium.connectOverCDP(`ws://127.0.0.1:${port}${endpoint}`, { noDefaults: true });
      context = browser.contexts()[0];
    } else context = await chromium.launchPersistentContext(profileDir, {
      channel: "msedge",
      headless: true,
      viewport: { width: 1280, height: 720 },
      env: { ...process.env, TEMP: tempDir, TMP: tempDir, TMPDIR: tempDir },
      args: [
        "--no-first-run",
        "--no-default-browser-check",
        "--enable-unsafe-webgpu",
        "--ignore-gpu-blocklist",
        "--mute-audio",
        "--autoplay-policy=no-user-gesture-required",
      ],
    });
    const page = context.pages()[0] || (await context.newPage());
    page.on("request", (req) => {
      const u = req.url();
      if (!u.startsWith(`${origin}/`) && !u.startsWith("data:") && !u.startsWith("blob:")) {
        externalRequests.push(u);
      }
    });
    page.on("pageerror", (err) => pageErrors.push(String(err)));
    page.on("console", (msg) => {
      const text = msg.text();
      const sbrkM = text.match(/Host sbrk=(0x[0-9A-Fa-f]+)/);
      if (sbrkM) sbrkHex = sbrkM[1];
      const meM = text.match(/meDraws=(\d+)\s+meKiB=(\d+)/);
      if (meM) {
        memexportDraws = Math.max(memexportDraws, Number(meM[1]));
        memexportKiB = Math.max(memexportKiB, Number(meM[2]));
      }
      const indM = text.match(/\[EH-INDIRECT\] Unregistered guest target (0x[0-9A-Fa-f]+) \(LR=(0x[0-9A-Fa-f]+)/);
      if (indM) unresolvedIndirects.push({ target: indM[1], lr: indM[2] });
      if (msg.type() === "error" || text.includes("[WASM-ERR]")) consoleErrorCount++;
      else if (msg.type() === "warning") consoleWarnCount++;
    });

    let workerProfile = null;
    const workerSessions = new Map();
    const workerPending = new Map();
    let workerMsgId = 1;
    let browserCdp = null;
    const sendToWorker = (sid, method, params = {}) =>
      new Promise((resolve) => {
        const id = workerMsgId++;
        const timer = setTimeout(() => {
          workerPending.delete(`${sid}:${id}`);
          resolve({ error: "timeout" });
        }, 3000);
        workerPending.set(`${sid}:${id}`, (msg) => {
          clearTimeout(timer);
          resolve(msg);
        });
        browserCdp
          .send("Target.sendMessageToTarget", {
            sessionId: sid,
            message: JSON.stringify({ id, method, params }),
          })
          .catch(() => {
            clearTimeout(timer);
            workerPending.delete(`${sid}:${id}`);
            resolve({ error: "send failed" });
          });
      });
    if (PROFILE_WORKERS) {
      browserCdp = await context.newCDPSession(page);
      browserCdp.on("Target.attachedToTarget", ({ sessionId, targetInfo }) => {
        if (targetInfo?.type === "worker") {
          workerSessions.set(sessionId, targetInfo.url || "worker");
        }
      });
      browserCdp.on("Target.receivedMessageFromTarget", ({ sessionId, message }) => {
        try {
          const msg = JSON.parse(message);
          const fn = msg.id !== undefined ? workerPending.get(`${sessionId}:${msg.id}`) : null;
          if (fn) {
            workerPending.delete(`${sessionId}:${msg.id}`);
            fn(msg);
          }
        } catch {}
      });
      await browserCdp.send("Target.setAutoAttach", {
        autoAttach: true,
        waitForDebuggerOnStart: false,
        flatten: false,
      });
    }

    if (!VISIBLE) await page.addInitScript(() => {
      let emulatedLockEl = null;
      const origDesc =
        Object.getOwnPropertyDescriptor(Document.prototype, "pointerLockElement") ||
        Object.getOwnPropertyDescriptor(ShadowRoot.prototype, "pointerLockElement");
      const origGet = origDesc?.get;
      Object.defineProperty(Document.prototype, "pointerLockElement", {
        configurable: true,
        get() {
          const nativeEl = origGet ? origGet.call(this) : null;
          return nativeEl || emulatedLockEl;
        },
      });
      const origExit = Document.prototype.exitPointerLock;
      Document.prototype.exitPointerLock = function () {
        if (emulatedLockEl) {
          emulatedLockEl = null;
          this.dispatchEvent(new Event("pointerlockchange"));
          return;
        }
        if (origExit) return origExit.call(this);
      };
      const origReq = Element.prototype.requestPointerLock;
      Element.prototype.requestPointerLock = function () {
        const el = this;
        const onNativeReject = (err) => {
          if (err && err.name === "WrongDocumentError") {
            emulatedLockEl = el;
            window.__CENSUS_POINTER_LOCK_MODE__ = "headless-polyfill-after-WrongDocumentError";
            document.dispatchEvent(new Event("pointerlockchange"));
            return;
          }
          throw err;
        };
        if (!origReq) {
          emulatedLockEl = el;
          window.__CENSUS_POINTER_LOCK_MODE__ = "headless-polyfill";
          document.dispatchEvent(new Event("pointerlockchange"));
          return Promise.resolve();
        }
        try {
          return Promise.resolve(origReq.call(el)).then(() => {
            window.__CENSUS_POINTER_LOCK_MODE__ = "native";
          }, onNativeReject);
        } catch (err) {
          return Promise.resolve().then(() => onNativeReject(err));
        }
      };
    });

    let edgeVersion;
    if (VISIBLE) {
      await page.setViewportSize({ width: 1280, height: 720 });
      const session = await context.newCDPSession(page);
      const { userAgent } = await session.send("Browser.getVersion");
      edgeVersion = userAgent.match(/\bEdg\/([\d.]+)/)?.[1];
      if (!edgeVersion || /headless/i.test(userAgent)) throw new Error("Expected installed headed Edge");
      await session.send("Emulation.setFocusEmulationEnabled", { enabled: false });
      const control = await context.newPage();
      try {
        await control.bringToFront();
        await page.waitForFunction(() => document.hidden && !document.hasFocus(), null,
          { polling: 100, timeout: 5000 });
      } finally { await control.close(); }
      await page.bringToFront();
      await page.waitForFunction(() => !document.hidden && document.hasFocus(), null, { timeout: 5000 });
      await page.addInitScript(observeVisibleCampaign);
    }
    console.log(`[census] Booting ${MODULE_PREFIX}.wasm for ${DURATION_SEC}s at ${origin}...`);
    await page.goto(`${origin}/`, { waitUntil: "domcontentloaded" });

    for (const f of fs.readdirSync(CENSUS_OUT)) {
      if (/^(frame-t\d+s|gameplay-[a-z-]+)\.png$/i.test(f)) {
        try { fs.rmSync(path.join(CENSUS_OUT, f), { force: true }); } catch {}
      }
    }

    const campaignSteps = [
      { delaySec: 4, btn: 0x0010, label: "START (Title -> Gamma/Storage)" },
      { delaySec: 10, btn: 0x1000, label: "A (Accept Gamma -> Main Menu)" },
      { delaySec: 15, btn: 0x1000, label: "A (Main Menu -> Campaign)" },
      { delaySec: 20, btn: 0x1000, label: "A (Campaign -> Standard)" },
      { delaySec: 25, btn: 0x1000, label: "A (Standard -> New Campaign)" },
      { delaySec: 30, btn: 0x1000, label: "A (Confirm Difficulty -> Load Prologue)" },
      { delaySec: 78, snap: "prologue-cine-snapshot", label: "SNAPSHOT Prologue Scene" },
      { delaySec: 118, shot: "gameplay-idle0", markGameplayStart: true, label: "CAPTURE Live Idle Start (Zero Input)" },
      { delaySec: 121, shot: "gameplay-idle1", label: "CAPTURE Live Idle Control (+3s Zero Input)" },
      { delaySec: 122, btn: 0x0000, ly: 32000, rx: 16000, holdMs: 2500, label: "GAMEPAD Walk Forward + Look Right" },
      { delaySec: 126, shot: "gameplay-after-pad", label: "CAPTURE Live After Gamepad" },
      { delaySec: 127, kbmHoldMs: 2500, label: "KBM KeyW + MouseLookMapper mousemove" },
      { delaySec: 131, shot: "gameplay-after-kbm", markGameplayEnd: true, label: "CAPTURE Live After KBM" },
      { delaySec: 132, snap: "prologue-live-snapshot", label: "SNAPSHOT Live Gameplay" },
    ];
    const chapterProbeSteps = [
      { delaySec: 4, btn: 0x0010, label: "START (Title -> Gamma/Storage)" },
      { delaySec: 10, btn: 0x1000, label: "A (Accept Gamma -> Main Menu)" },
      { delaySec: 15, btn: 0x1000, label: "A (Main Menu -> Campaign)" },
      { delaySec: 20, btn: 0x1000, label: "A (Campaign -> Standard)" },
      { delaySec: 24, btn: 0x0002, label: "DPAD_DOWN (Standard -> Select Chapter)" },
      { delaySec: 27, btn: 0x1000, label: "A (Enter Select Chapter)" },
      { delaySec: 31, shot: "chapter-menu-0", label: "CAPTURE Select Chapter Initial" },
      { delaySec: 33, btn: 0x0002, label: "DPAD_DOWN (Chapter +1)" },
      { delaySec: 36, shot: "chapter-menu-1", label: "CAPTURE Select Chapter Down 1" },
      { delaySec: 38, btn: 0x1000, label: "A (Select Act/Chapter)" },
      { delaySec: 42, shot: "chapter-menu-2", label: "CAPTURE After A 1" },
      { delaySec: 44, btn: 0x0002, label: "DPAD_DOWN (Sub-item +1)" },
      { delaySec: 47, shot: "chapter-menu-3", label: "CAPTURE After Down 2" },
      { delaySec: 49, btn: 0x1000, label: "A (Confirm Chapter)" },
      { delaySec: 53, shot: "chapter-menu-4", label: "CAPTURE After A 2" },
      { delaySec: 55, btn: 0x1000, label: "A (Confirm Difficulty)" },
      { delaySec: 60, shot: "chapter-menu-5", label: "CAPTURE Loading/Started" },
    ];
    const versusSteps = [
      { delaySec: 3, btn: 0x0010, label: "START (Title -> Gamma/Storage)" },
      { delaySec: 8, btn: 0x1000, label: "A (Accept Gamma -> Main Menu)" },
      { delaySec: 11, btn: 0x0002, label: "DPAD_DOWN (Main Menu -> Versus)" },
      { delaySec: 13, btn: 0x1000, label: "A (Enter Versus)" },
      { delaySec: 15, btn: 0x0002, label: "DPAD_DOWN (Versus -> Standard)" },
      { delaySec: 16, btn: 0x0002, label: "DPAD_DOWN (Versus -> Forces of Nature)" },
      { delaySec: 17, btn: 0x0002, label: "DPAD_DOWN (Versus -> Private)" },
      { delaySec: 19, btn: 0x1000, label: "A (Enter Private)" },
      { delaySec: 21, btn: 0x1000, label: "A (Select Mode)" },
      { delaySec: 23, btn: 0x1000, label: "A (Start Match)" },
      { delaySec: 26, btn: 0x1000, label: "A (Confirm Start Match)" },
      { delaySec: 38, btn: 0x0010, label: "START (Select Map CHECKOUT)" },
      { delaySec: 42, btn: 0x0010, label: "START (START MATCH on CHECKOUT)" },
    ];
    const arcadeSteps = [
      { delaySec: 3, btn: 0x0010, label: "START (Title -> Gamma/Storage)" },
      { delaySec: 8, btn: 0x1000, label: "A (Accept Gamma -> Main Menu)" },
      { delaySec: 12, btn: 0x1000, label: "A (Main Menu -> Campaign)" },
      { delaySec: 15, btn: 0x0002, label: "DPAD_DOWN (Campaign -> Arcade)" },
      { delaySec: 17, btn: 0x1000, label: "A (Enter Arcade)" },
      { delaySec: 20, btn: 0x1000, label: "A (Arcade -> Private / Start)" },
      { delaySec: 23, btn: 0x1000, label: "A (Confirm 1)" },
      { delaySec: 26, btn: 0x1000, label: "A (Confirm 2)" },
      { delaySec: 30, btn: 0x1000, label: "A (Confirm 3)" },
      { delaySec: 35, btn: 0x0010, label: "START (Start Arcade)" },
      { delaySec: 40, btn: 0x1000, label: "A (Confirm 4)" },
    ];
    const walkMenuSteps = [
      { delaySec: 4, btn: 0x0010, label: "START (Title -> Gamma/Storage)" },
      { delaySec: 10, btn: 0x1000, label: "A (Accept Gamma -> Main Menu)" },
      { delaySec: 15, btn: 0x1000, label: "A (Main Menu -> Campaign)" },
      { delaySec: 20, btn: 0x1000, label: "A (Campaign -> Standard)" },
      { delaySec: 25, btn: 0x1000, label: "A (Standard -> New Campaign)" },
      { delaySec: 30, btn: 0x1000, label: "A (Confirm Difficulty -> Load Prologue)" },
    ];
    const walkCellSteps = [
      { delaySec: 12, ly: 32000, holdMs: 2800, label: "WALK 1: Step well out of cell into room" },
      { delaySec: 16, rx: 24000, holdMs: 650, label: "WALK 2: Turn RIGHT dead-center into corridor" },
      { delaySec: 17, ly: 32000, holdMs: 26000, label: "WALK 3: Walk straight down prison corridor" },
      { delaySec: 44, btn: 0x4000, ly: 32000, holdMs: 1200, label: "WALK 4: Interact/Forward at corridor end" },
      { delaySec: 46, ly: 32000, holdMs: 14000, label: "WALK 5: Continue into dream flash" },
    ];
    const walkCourtyardSteps = [
      { delaySec: 18, ly: 32000, holdMs: 14000, label: "COURT 1: Advance around fountain to stairs sandbags" },
      { delaySec: 33, btn: 0x1000, holdMs: 250, label: "COURT 2: Take cover at stairs (A)" },
      { delaySec: 35, ry: -12000, holdMs: 350, label: "COURT 3: Pitch down toward stairs" },
      { delaySec: 36, lt: 255, rt: 255, rx: -3000, holdMs: 5500, label: "FIGHT 1: Sweep-fire left" },
      { delaySec: 42, btn: 0x0200, holdMs: 200, label: "FIGHT 2: Reload (RB)" },
      { delaySec: 44, lt: 255, rt: 255, rx: 4000, holdMs: 5500, label: "FIGHT 3: Sweep-fire right" },
      { delaySec: 50, btn: 0x0200, holdMs: 200, label: "FIGHT 4: Reload (RB)" },
      { delaySec: 52, lt: 255, rt: 255, rx: -4000, holdMs: 5500, label: "FIGHT 5: Sweep-fire left" },
      { delaySec: 58, btn: 0x0200, holdMs: 200, label: "FIGHT 6: Reload (RB)" },
      { delaySec: 60, lt: 255, rt: 255, rx: 4000, holdMs: 5500, label: "FIGHT 7: Sweep-fire right" },
      { delaySec: 66, btn: 0x0200, holdMs: 200, label: "FIGHT 8: Reload (RB)" },
      { delaySec: 68, lt: 255, rt: 255, rx: -3500, holdMs: 5500, label: "FIGHT 9: Sweep-fire left" },
      { delaySec: 74, btn: 0x0200, holdMs: 200, label: "FIGHT 10: Reload (RB)" },
      { delaySec: 76, lt: 255, rt: 255, rx: 3500, holdMs: 5500, label: "FIGHT 11: Sweep-fire right" },
      { delaySec: 82, btn: 0x0200, holdMs: 200, label: "FIGHT 12: Reload (RB)" },
      { delaySec: 84, lt: 255, rt: 255, rx: -3500, holdMs: 5500, label: "FIGHT 13: Sweep-fire left" },
      { delaySec: 90, btn: 0x0200, holdMs: 200, label: "FIGHT 14: Reload (RB)" },
      { delaySec: 92, lt: 255, rt: 255, rx: 3500, holdMs: 5500, label: "FIGHT 15: Sweep-fire right" },
      { delaySec: 98, btn: 0x0200, holdMs: 200, label: "FIGHT 16: Reload (RB)" },
      { delaySec: 100, lt: 255, rt: 255, rx: -3500, holdMs: 5500, label: "FIGHT 17: Sweep-fire left" },
      { delaySec: 106, btn: 0x0200, holdMs: 200, label: "FIGHT 18: Reload (RB)" },
      { delaySec: 108, lt: 255, rt: 255, rx: 3500, holdMs: 5500, label: "FIGHT 19: Sweep-fire right" },
      { delaySec: 114, btn: 0x0200, holdMs: 200, label: "FIGHT 20: Reload (RB)" },
      { delaySec: 116, lt: 255, rt: 255, rx: -3000, holdMs: 6000, label: "FIGHT 21: Sweep-fire left" },
      { delaySec: 123, btn: 0x0200, holdMs: 200, label: "FIGHT 22: Reload (RB)" },
      { delaySec: 125, lt: 255, rt: 255, rx: 3000, holdMs: 6000, label: "FIGHT 23: Sweep-fire right" },
      { delaySec: 132, btn: 0x0200, holdMs: 200, label: "FIGHT 24: Reload (RB)" },
      { delaySec: 134, lt: 255, rt: 255, holdMs: 8000, label: "FIGHT 25: Final burst" },
    ];
    const anchoredProofSteps = [
      { delaySec: 9, stdPad: { pressedButtons: [4], axes: [0, 0, 0, 0] }, holdMs: 1800, label: "HOLD LB via Standard Gamepad (Clear Objectives tutorial prompt in Anchored)" },
      { delaySec: 14, shot: "gameplay-idle0", markGameplayStart: true, label: "CAPTURE Anchored Live Idle Start (Zero Input)" },
      { delaySec: 17, shot: "gameplay-idle1", label: "CAPTURE Anchored Live Idle Control (+3s Zero Input)" },
      { delaySec: 18, stdPad: { pressedButtons: [], axes: [0, -0.98, 0.5, 0] }, holdMs: 2500, label: "STANDARD GAMEPAD Walk Forward + Look Right (Anchored)" },
      { delaySec: 22, shot: "gameplay-after-pad", label: "CAPTURE Anchored Live After Gamepad" },
      { delaySec: 23, kbmHoldMs: 2500, label: "KBM Pointer-Lock click + KeyW + MouseLookMapper mousemove (Anchored)" },
      { delaySec: 27, shot: "gameplay-after-kbm", markGameplayEnd: true, finishRun: true, label: "CAPTURE Anchored Live After KBM" },
    ];
    const isFullCampaign = CAMPAIGN_SEQ || WALK_ANCHORED;
    const activeSteps = isFullCampaign ? walkMenuSteps : CHAPTER_PROBE ? chapterProbeSteps : VERSUS_SEQ ? versusSteps : ARCADE_SEQ ? arcadeSteps : campaignSteps;
    let titleReadyAtSec = null;
    let adamCineAtSec = null;
    let courtyardAudioAtSec = null;
    let anchoredAtSec = null;
    let anchoredLiveAtSec = null;
    let nextCampaignIdx = 0;
    let nextAnchoredIdx = 0;
    let finishEarly = false;
    const gameplayShotHashes = {};
    const gameplayShotBufs = {};
    let gameplayWindowStart = null;
    let gameplayWindowEnd = null;

    const t0 = Date.now();
    let nextShotSec = 5;
    let bootCrashed = false;
    while ((Date.now() - t0) / 1000 < DURATION_SEC) {
      await page.waitForTimeout(1000);
      const elapsedSec = Math.round((Date.now() - t0) / 1000);
      let st = null;
      try {
        st = await page.evaluate(() => window.__CENSUS_STATE__);
        const curTel = st?.telemetry || null;
        if (CAMPAIGN_SEQ || WALK_ANCHORED || CHAPTER_PROBE || VERSUS_SEQ || ARCADE_SEQ) {
          if (titleReadyAtSec === null && (curTel?.vdSwaps ?? 0) >= (VISIBLE ? 350 : 310) && (curTel?.xmaFramesDecoded ?? 0) >= 50) {
            titleReadyAtSec = elapsedSec;
            console.log(`[census] t=${elapsedSec}s Title Screen detected (swaps=${curTel.vdSwaps}, xma=${curTel.xmaFramesDecoded})`);
          }
          if (isFullCampaign) {
            if (adamCineAtSec === null && [...vfs.openedPaths].some((p) => p.includes("sp_nightmare_adam_cine.xxx"))) {
              adamCineAtSec = elapsedSec;
              await page.evaluate(steps => window.__CENSUS_PAD_PLAN__(steps), walkCellSteps);
              console.log(`[census] t=${elapsedSec}s Cell cutscene end detected (sp_nightmare_adam_cine.xxx)`);
            }
            if (courtyardAudioAtSec === null && [...vfs.openedPaths].some((p) => p.includes("sp_nightmare_audio.xxx"))) {
              courtyardAudioAtSec = elapsedSec;
              await page.evaluate(steps => window.__CENSUS_PAD_PLAN__(steps), walkCourtyardSteps);
              console.log(`[census] t=${elapsedSec}s Dream courtyard entered (sp_nightmare_audio.xxx)`);
            }
            if (anchoredAtSec === null && [...vfs.openedPaths].some((p) => p.includes("sp_ravens_p.xxx"))) {
              anchoredAtSec = elapsedSec;
              await page.evaluate(() => window.__CENSUS_PAD_PLAN__([]));
              console.log(`[census] t=${elapsedSec}s ACT 1 CH1 (ANCHORED / SP_Ravens_P) REACHED!`);
            }
            if (anchoredLiveAtSec === null && [...vfs.openedPaths].some((p) => p.includes("sp_ravens_cine_dom.xxx"))) {
              anchoredLiveAtSec = elapsedSec;
              await page.evaluate(() => window.__CENSUS_MARK_ANCHORED_LIVE__());
              console.log(`[census] t=${elapsedSec}s Anchored cabin live control transition (sp_ravens_cine_dom.xxx)`);
            }
          }
          const runStep = async (step) => {
            if (step.snap) {
              if (CAPTURE_SNAPSHOT) {
                console.log(`[census] t=${elapsedSec}s ${step.label}...`);
                const sres = await page.evaluate((n) => window.__CENSUS_CAPTURE_SNAPSHOT__(n), step.snap);
                console.log(`[census] t=${elapsedSec}s snapshot result:`, JSON.stringify(sres));
              }
            } else if (step.shot) {
              if (VISIBLE && step.markGameplayStart) await page.evaluate(() => window.__CENSUS_START_MEASURE__());
              const shotPath = assertInsideBuild(ROOT, path.join(CENSUS_OUT, `${step.shot}.png`));
              const buf = await page.screenshot({ path: shotPath });
              const sha = crypto.createHash("sha256").update(buf).digest("hex");
              gameplayShotHashes[step.shot] = sha;
              gameplayShotBufs[step.shot] = buf;
              screenshots.push(path.relative(ROOT, shotPath).replace(/\\/g, "/"));
              if (step.markGameplayStart) {
                gameplayWindowStart = {
                  ms: Date.now(),
                  swaps: curTel?.vdSwaps ?? 0,
                  presented: st?.gpuStats?.framesPresented ?? 0,
                  completed: st?.gpuStats?.framesCompleted ?? 0,
                };
              }
              if (step.markGameplayEnd) {
                gameplayWindowEnd = {
                  ms: Date.now(),
                  swaps: curTel?.vdSwaps ?? 0,
                  presented: st?.gpuStats?.framesPresented ?? 0,
                  completed: st?.gpuStats?.framesCompleted ?? 0,
                };
              }
              console.log(`[census] t=${elapsedSec}s ${step.label} sha256=${sha.slice(0, 16)}...`);
              if (step.finishRun) finishEarly = true;
            } else if (step.kbmHoldMs) {
              console.log(`[census] t=${elapsedSec}s INPUT: ${step.label}`);
              await page.mouse.move(700, 360);
              await page.mouse.move(640, 360, { steps: 3 });
              await page.waitForTimeout(40);
              let cursorX = 1220;
              await page.click("#screen", { position: { x: cursorX, y: 360 } });
              await page.waitForTimeout(80);
              await page.keyboard.down("KeyW");
              const endMs = Date.now() + step.kbmHoldMs;
              while (Date.now() < endMs && cursorX > 40) {
                cursorX = Math.max(40, cursorX - 14);
                await page.mouse.move(cursorX, 360, { steps: 2 });
                await page.waitForTimeout(35);
              }
              await page.keyboard.up("KeyW");
            } else if (step.stdPad) {
              console.log(`[census] t=${elapsedSec}s INPUT: ${step.label}`);
              await page.evaluate((s) => {
                if (typeof window.__CENSUS_SET_SYNTH_GAMEPAD__ === "function") {
                  window.__CENSUS_SET_SYNTH_GAMEPAD__(s.stdPad, s.holdMs || 160);
                }
              }, step);
            } else {
              console.log(`[census] t=${elapsedSec}s INPUT: ${step.label} (btn=0x${(step.btn || 0).toString(16)})`);
              await page.evaluate((s) => {
                if (typeof window.__CENSUS_SET_PAD_OVERRIDE__ === "function") {
                  window.__CENSUS_SET_PAD_OVERRIDE__(
                    {
                      btn: s.btn || 0,
                      lt: s.lt || 0,
                      rt: s.rt || 0,
                      lx: s.lx || 0,
                      ly: s.ly || 0,
                      rx: s.rx || 0,
                      ry: s.ry || 0,
                    },
                    s.holdMs || 160
                  );
                }
              }, step);
            }
          };
          if (isFullCampaign && anchoredLiveAtSec !== null && nextAnchoredIdx < anchoredProofSteps.length) {
            const aStep = anchoredProofSteps[nextAnchoredIdx];
            if (elapsedSec >= anchoredLiveAtSec + aStep.delaySec) {
              nextAnchoredIdx++;
              await runStep(aStep);
            }
          }
          if (titleReadyAtSec !== null && nextCampaignIdx < activeSteps.length) {
            const step = activeSteps[nextCampaignIdx];
            if (elapsedSec >= titleReadyAtSec + step.delaySec) {
              if (VISIBLE) {
                await page.waitForFunction(() => !document.hidden && document.hasFocus(), null,
                  { polling: 100, timeout: 10000 });
                await page.evaluate(async (btn) => {
                  const swaps = () => window.__CENSUS_MOD__._eh_get_vd_swaps();
                  const advance = async (n) => {
                    const start = swaps(), deadline = performance.now() + 5000;
                    while (swaps() - start < n) {
                      if (performance.now() >= deadline) throw new Error("Menu input stalled");
                      await new Promise(resolve => setTimeout(resolve, 16));
                    }
                  };
                  window.__CENSUS_SET_PAD_OVERRIDE__({ btn });
                  try { await advance(5); }
                  finally { window.__CENSUS_SET_PAD_OVERRIDE__(null); }
                  await advance(2);
                }, step.btn);
              } else {
                await runStep(step);
              }
              nextCampaignIdx++;
            }
          }
        } else if (TAP_START && elapsedSec >= 10 && elapsedSec % 4 === 0) {
          await page.evaluate(() => {
            if (typeof window.__CENSUS_SET_PAD_OVERRIDE__ === "function") {
              window.__CENSUS_SET_PAD_OVERRIDE__({ btn: 0x1000 }, 120);
            }
          });
        }
      } catch (e) {
        bootCrashed = true;
        pageErrors.push("page evaluate failed: " + String(e));
        break;
      }
      const tel = st?.telemetry || null;
      const gs = st?.gpuStats || null;
      const aws = st?.audioWorkletStats || null;
      if (VISIBLE) {
        const trace = assertInsideBuild(ROOT, path.join(CENSUS_OUT, "progress.jsonl"));
        fs.appendFileSync(trace, JSON.stringify({
          elapsedSec, swaps: tel?.vdSwaps, fatal: tel?.fatalErrors, resets: tel?.audioPumpClockResets,
          waitUs: tel?.audioPumpWaitMaxUs, gapUs: tel?.audioPumpGapMaxUs, dropped: tel?.audioRingDroppedFrames,
          underruns: aws?.underruns, buffered: aws?.bufferedFrames, xmaErrors: tel?.xmaDecodeErrors,
          completed: gs?.framesCompleted, presented: gs?.framesPresented, maxGap: gs?.timeBetweenCompletionsMsMax,
          draws: gs?.drawsExecuted, skipped: gs?.drawsSkipped, deferred: gs?.drawsDeferredCompile,
          errors: gs?.pipelineErrors, compiles: gs?.pipeCompiled, queue: gs?.pipeQueueLen,
          timedOut: gs?.framesPipelineWaitTimedOut, compileMax: gs?.pipeCompileMsMax,
        }) + "\n");
      }
      samples.push({ tSec: elapsedSec, tMs: Date.now() - t0, bootRc: st?.bootRc, telemetry: tel, gpuStats: gs, audioWorkletStats: aws });
      if (elapsedSec % 5 === 0 || elapsedSec === 1) {
        console.log(
          `[census] t=${elapsedSec}s bootRc=${st?.bootRc} stage=${tel?.bootStage ?? "?"} syscalls=${tel?.syscallsTotal ?? 0} vfsOpens=${tel?.vfsOpens ?? 0} vfsMiB=${((tel?.vfsBytesRead ?? 0) / 1048576).toFixed(1)} threads=${tel?.threadsCreated ?? 0} pm4=${tel?.gpuPm4Packets ?? 0} swaps=${tel?.vdSwaps ?? 0} xma=${tel?.xmaFramesDecoded ?? 0} fatal=${tel?.fatalErrors ?? 0} ind=${tel?.unresolvedIndirectCalls ?? 0}`
        );
      }
      if (elapsedSec >= nextShotSec && screenshots.length < 85) {
        const shotPath = assertInsideBuild(ROOT, path.join(CENSUS_OUT, `frame-t${String(elapsedSec).padStart(3, "0")}s.png`));
        await page.screenshot({ path: shotPath });
        screenshots.push(path.relative(ROOT, shotPath).replace(/\\/g, "/"));
        nextShotSec += elapsedSec >= 85 ? 8 : elapsedSec >= 55 ? 6 : 15;
      }
      if ((tel?.fatalErrors ?? 0) > 0 || st?.error) {
        console.log(`[census] Stopping early on fatal/error at t=${elapsedSec}s.`);
        break;
      }
      if (finishEarly) {
        console.log(`[census] Anchored live gameplay proof complete at t=${elapsedSec}s.`);
        break;
      }
    }

    const observation = VISIBLE ? await page.evaluate(() => window.__CENSUS_END_MEASURE__()).catch(() => null) : null;
    if (PROFILE_WORKERS && browserCdp && workerSessions.size > 0) {
      try {
        const sids = [...workerSessions.keys()];
        console.log(`[census] Profiling ${sids.length} workers for 2s...`);
        await Promise.all(
          sids.map(async (sid) => {
            await sendToWorker(sid, "Profiler.enable");
            await sendToWorker(sid, "Profiler.setSamplingInterval", { interval: 250 });
            await sendToWorker(sid, "Profiler.start");
          })
        );
        await page.waitForTimeout(2000);
        const hot = new Map();
        for (const sid of sids) {
          const res = await sendToWorker(sid, "Profiler.stop");
          const profile = res?.result?.profile;
          if (!profile || !profile.samples?.length) continue;
          const nodes = new Map((profile.nodes || []).map((n) => [n.id, n]));
          const parentOf = new Map();
          for (const n of profile.nodes || []) {
            for (const ch of n.children || []) parentOf.set(ch, n.id);
          }
          const counts = new Map();
          for (const id of profile.samples) counts.set(id, (counts.get(id) || 0) + 1);
          for (const [id, hits] of counts.entries()) {
            const node = nodes.get(id);
            const cf = node?.callFrame || {};
            const fn = cf.functionName || "(anon)";
            if (fn === "(idle)" || fn === "(program)") continue;
            const chain = [];
            let cur = id;
            for (let d = 0; d < 6 && cur !== undefined; d++) {
              const n = nodes.get(cur);
              if (!n) break;
              const name = n.callFrame?.functionName || "(anon)";
              const col = n.callFrame?.columnNumber;
              chain.push(col !== undefined ? `${name}@0x${col.toString(16)}` : name);
              cur = parentOf.get(cur);
            }
            const key = chain.join(" <- ");
            hot.set(key, (hot.get(key) || 0) + hits);
          }
        }
        workerProfile = [...hot.entries()]
          .sort((a, b) => b[1] - a[1])
          .slice(0, 20)
          .map(([fn, hits]) => ({ fn, hits }));
        const liveStacks = [];
        for (const sid of sids) {
          await sendToWorker(sid, "Debugger.enable");
        }
        const onPaused = async ({ sessionId, message }) => {
          try {
            const msg = JSON.parse(message);
            if (msg.method === "Debugger.paused") {
              const rawFrames = (msg.params?.callFrames || []).slice(0, 12);
              const frames = rawFrames.map((f) => ({
                fn: f.functionName || "(anon)",
                url: f.url ? path.basename(f.url) : "",
                line: f.location?.lineNumber,
                col: f.location?.columnNumber !== undefined ? "0x" + f.location.columnNumber.toString(16) : null,
              }));
              liveStacks.push({ sid: sessionId.slice(0, 8), frames });
              sendToWorker(sessionId, "Debugger.resume");
            }
          } catch {}
        };
        browserCdp.on("Target.receivedMessageFromTarget", onPaused);
        for (const sid of sids) {
          sendToWorker(sid, "Debugger.pause");
        }
        await page.waitForTimeout(800);
        browserCdp.off("Target.receivedMessageFromTarget", onPaused);
        workerProfile = { hot: workerProfile, liveStacks: liveStacks.filter((s) => !s.frames[0]?.fn?.includes("futex")) };
      } catch (e) {
        workerProfile = { error: String(e) };
      }
    }

    let exportSummary = null;
    try {
      exportSummary = await page.evaluate(() => {
        if (!window.__CENSUS_MOD__?._eh_audio_trace_dump) return null;
        const raw = window.__CENSUS_MOD__.UTF8ToString(window.__CENSUS_MOD__._eh_audio_trace_dump(30000));
        const d = JSON.parse(raw);
        const bySlot = {};
        for (const [slot, name, calls, totalUs, maxUs] of d.exportTime || []) {
          if (!bySlot[slot]) bySlot[slot] = [];
          bySlot[slot].push({ name, calls, totalUs, maxUs });
        }
        for (const k of Object.keys(bySlot)) {
          bySlot[k].sort((a, b) => b.calls - a.calls);
        }
        return {
          exportBySlot: bySlot,
          reads: (d.reads || []).slice(-30).map((r) => ({
            ageMs: Math.round(r[0] / 1000),
            durUs: r[1],
            req: r[2],
            got: r[3],
            tid: "0x" + (r[4] >>> 0).toString(16),
            path: d.paths?.[String(r[5])] ?? String(r[5]),
            flags: r[6],
          })),
        };
      });
      await page.evaluate(() => {
        if (window.__CENSUS_MOD__?._eh_shutdown) window.__CENSUS_MOD__._eh_shutdown();
      });
      await page.waitForTimeout(400);
    } catch {}

    const inputStats = await page.evaluate(() => window.__CENSUS_STATE__?.inputStats ?? null).catch(() => null);
    const lastPoll = samples[samples.length - 1] || null;
    const finalSample = observation ? { ...lastPoll, ...observation.final, tMs: observation.elapsedMs } : lastPoll;
    const sbrkVal = sbrkHex ? parseInt(sbrkHex, 16) : null;
    const sourceHashes = {};
    for (const rel of [
      `build/game/${MODULE_PREFIX}.wasm`,
      `build/game/${MODULE_PREFIX}.js`,
      "title-config.json",
      "tools/boot-census.js",
      "tools/play.js",
      "tools/pipecache.js",
      "tools/vfs-read.js",
      "tools/loopback-guard.js",
      "src/web-runtime/webgpu-executor.ts",
      "src/web-runtime/xenos-wgsl.ts",
      "src/web-runtime/xenos-interpreter.ts",
      "src/web-runtime/xenos-interpreter-wgsl.ts",
      "src/web-runtime/hybrid-promotion.ts",
      "src/web-runtime/xenos-texture.ts",
      "src/web-runtime/xenos-mips.ts",
      "src/web-runtime/exact-hash.ts",
      "src/web-runtime/webgpu-worker.ts",
      "src/web-runtime/audio-worklet.ts",
      "src/web-runtime/audio-worklet-ring.ts",
      "src/web-runtime/opfs-save-worker.ts",
      "src/web-runtime/opfs-save-store.ts",
      "src/web-runtime/zip-store.ts",
      "src/web-runtime/input.ts",
    ]) {
      sourceHashes[rel] = hashFile(rel);
    }
    const openedList = [...vfs.openedPaths];
    const openedPrologueLevel =
      openedList.some((p) => p.includes("sp_nightmare_p.xxx")) &&
      openedList.some((p) => p.includes("sp_nightmare_01.xxx"));
    const openedAnchoredLevel =
      openedList.some((p) => p.includes("sp_ravens_p.xxx")) &&
      openedList.some((p) => p.includes("sp_ravens_01"));
    const avgGameplayFps =
      gameplayWindowStart && gameplayWindowEnd && gameplayWindowEnd.ms > gameplayWindowStart.ms
        ? Number((((gameplayWindowEnd.swaps - gameplayWindowStart.swaps) * 1000) / (gameplayWindowEnd.ms - gameplayWindowStart.ms)).toFixed(2))
        : null;
    const avgGameplayPresentedFps =
      gameplayWindowStart && gameplayWindowEnd && gameplayWindowEnd.ms > gameplayWindowStart.ms
        ? Number((((gameplayWindowEnd.presented - gameplayWindowStart.presented) * 1000) / (gameplayWindowEnd.ms - gameplayWindowStart.ms)).toFixed(2))
        : null;
    const avgGameplayCompletedFps =
      gameplayWindowStart && gameplayWindowEnd && gameplayWindowEnd.ms > gameplayWindowStart.ms
        ? Number((((gameplayWindowEnd.completed - gameplayWindowStart.completed) * 1000) / (gameplayWindowEnd.ms - gameplayWindowStart.ms)).toFixed(2))
        : null;

    const fpsWindows10s = [];
    let winAnchor = null;
    for (const s of samples) {
      if (!s.telemetry || !s.gpuStats) continue;
      if (!winAnchor) {
        winAnchor = s;
        continue;
      }
      if (s.tMs - winAnchor.tMs >= 10000) {
        const dtSec = (s.tMs - winAnchor.tMs) / 1000;
        const dSwaps = (s.telemetry.vdSwaps ?? 0) - (winAnchor.telemetry.vdSwaps ?? 0);
        const dPres = (s.gpuStats.framesPresented ?? 0) - (winAnchor.gpuStats.framesPresented ?? 0);
        const dComp = (s.gpuStats.framesCompleted ?? 0) - (winAnchor.gpuStats.framesCompleted ?? 0);
        fpsWindows10s.push({
          startSec: winAnchor.tSec,
          endSec: s.tSec,
          guestSimFps: Number((dSwaps / dtSec).toFixed(2)),
          presentedCanvasFps: Number((dPres / dtSec).toFixed(2)),
          completedCanvasFps: Number((dComp / dtSec).toFixed(2)),
        });
        winAnchor = s;
      }
    }
    const firstActiveSample = samples.find((s) => (s.telemetry?.vdSwaps ?? 0) > 0 && s.gpuStats) || null;
    const fg = finalSample?.gpuStats || null;
    if (!VISIBLE && CAMPAIGN_SEQ && fg?.pipeCompiled > 0 && fg.shaderErrors === 0 && fg.pipelineErrors === 0) {
      const store = new PipeCache(ROOT, bundles.gpuWorker, process.env.IODINE_RECIPE_RUN);
      const seen = new Set(store.load().recipes.map(r => r.key));
      let added = 0;
      for (;;) {
        const batch = await page.evaluate(() => window.__CENSUS_TAKE_RECIPES__());
        if (!batch) break;
        const recipes = batch.recipes.filter(r => !seen.has(r.key));
        for (const r of recipes) seen.add(r.key);
        added += store.add({ recipes, shaders: batch.shaders });
      }
      console.log(`[census] Warm cache: ${added} new recipes from cold campaign`);
    }
    const overallDtSec =
      firstActiveSample && finalSample && finalSample.tMs > firstActiveSample.tMs
        ? (finalSample.tMs - firstActiveSample.tMs) / 1000
        : null;
    const fpsTelemetry = {
      gameplayWindow:
        gameplayWindowStart && gameplayWindowEnd && gameplayWindowEnd.ms > gameplayWindowStart.ms
          ? {
              durationSec: Number(((gameplayWindowEnd.ms - gameplayWindowStart.ms) / 1000).toFixed(2)),
              guestSimFps: avgGameplayFps,
              presentedCanvasFps: avgGameplayPresentedFps,
              completedCanvasFps: avgGameplayCompletedFps,
            }
          : null,
      overallActiveRun: overallDtSec
        ? {
            durationSec: Number(overallDtSec.toFixed(2)),
            guestSimFps: Number((((finalSample.telemetry?.vdSwaps ?? 0) - (firstActiveSample.telemetry?.vdSwaps ?? 0)) / overallDtSec).toFixed(2)),
            presentedCanvasFps: Number((((fg?.framesPresented ?? 0) - (firstActiveSample.gpuStats?.framesPresented ?? 0)) / overallDtSec).toFixed(2)),
            completedCanvasFps: Number((((fg?.framesCompleted ?? 0) - (firstActiveSample.gpuStats?.framesCompleted ?? 0)) / overallDtSec).toFixed(2)),
          }
        : null,
      avgGpuDoneMs:
        fg && (fg.timeGpuDoneSamples ?? 0) > 0
          ? Number((fg.timeGpuDoneMsTotal / fg.timeGpuDoneSamples).toFixed(2))
          : null,
      maxGpuDoneMs: fg?.timeGpuDoneMsMax ?? null,
      maxFrameMs: fg?.timeFrameMsMax !== undefined ? Number(fg.timeFrameMsMax.toFixed(2)) : null,
      windows10s: fpsWindows10s,
    };
    const idle0Sha = gameplayShotHashes["gameplay-idle0"] ?? null;
    const idle1Sha = gameplayShotHashes["gameplay-idle1"] ?? null;
    const afterPadSha = gameplayShotHashes["gameplay-after-pad"] ?? null;
    const afterKbmSha = gameplayShotHashes["gameplay-after-kbm"] ?? null;
    const idleMeanRgbDiff =
      gameplayShotBufs["gameplay-idle0"] && gameplayShotBufs["gameplay-idle1"]
        ? meanRgbAbsDiff(gameplayShotBufs["gameplay-idle0"], gameplayShotBufs["gameplay-idle1"])
        : null;
    const padMeanRgbDiff =
      gameplayShotBufs["gameplay-idle1"] && gameplayShotBufs["gameplay-after-pad"]
        ? meanRgbAbsDiff(gameplayShotBufs["gameplay-idle1"], gameplayShotBufs["gameplay-after-pad"])
        : null;
    const kbmMeanRgbDiff =
      gameplayShotBufs["gameplay-after-pad"] && gameplayShotBufs["gameplay-after-kbm"]
        ? meanRgbAbsDiff(gameplayShotBufs["gameplay-after-pad"], gameplayShotBufs["gameplay-after-kbm"])
        : null;
    const padExceedsIdleControl =
      idleMeanRgbDiff !== null &&
      padMeanRgbDiff !== null &&
      padMeanRgbDiff > Math.max(6.0, idleMeanRgbDiff * 2.0);
    const kbmExceedsIdleControl =
      idleMeanRgbDiff !== null &&
      kbmMeanRgbDiff !== null &&
      kbmMeanRgbDiff > Math.max(6.0, idleMeanRgbDiff * 2.0);
    const gameplayProof = {
      mode: WALK_ANCHORED ? "walk-anchored" : CHAPTER_PROBE ? "chapter-probe" : VERSUS_SEQ ? "versus" : ARCADE_SEQ ? "arcade" : CAMPAIGN_SEQ ? "campaign" : "boot",
      titleReadyAtSec,
      anchoredAtSec,
      anchoredLiveAtSec,
      openedPrologueLevel,
      openedAnchoredLevel,
      avgGameplayFps,
      avgGameplayPresentedFps,
      avgGameplayCompletedFps,
      kbmEventsObserved: (inputStats?.keyEvents ?? 0) + (inputStats?.mouseMoveEvents ?? 0),
      inputStats,
      idle0Sha,
      idle1Sha,
      afterPadSha,
      afterKbmSha,
      idleMeanRgbDiff,
      padMeanRgbDiff,
      kbmMeanRgbDiff,
      padExceedsIdleControl,
      kbmExceedsIdleControl,
      padChangedFrame: Boolean(idle1Sha && afterPadSha && idle1Sha !== afterPadSha && padExceedsIdleControl),
      kbmChangedFrame: Boolean(afterPadSha && afterKbmSha && afterPadSha !== afterKbmSha && kbmExceedsIdleControl),
    };
    const drawsExecFinal = fg?.drawsExecuted ?? 0;
    const drawsDefFinal = fg?.drawsDeferredCompile ?? 0;
    const pipeCompFinal = fg?.pipeCompiled ?? 0;
    const compileHealth = fg
      ? {
          drawsDeferredCompile: drawsDefFinal,
          drawsDeferredRatio: Number((drawsDefFinal / Math.max(1, drawsExecFinal + drawsDefFinal)).toFixed(5)),
          pipeWarmHits: fg.pipeWarmHits ?? 0,
          pipeWarmReadyAtFirstUse: fg.pipeWarmReadyAtFirstUse ?? 0,
          pipeWarmPendingAtFirstUse: fg.pipeWarmPendingAtFirstUse ?? 0,
          pipeWarmFailedAtFirstUse: fg.pipeWarmFailedAtFirstUse ?? 0,
          pipeFallbackCreated: fg.pipeFallbackCreated,
          pipeFallbackDraws: fg.pipeFallbackDraws,
          pipeFallbackMsTotal: fg.pipeFallbackMsTotal,
          pipeCompiled: pipeCompFinal,
          pipeQueueLen: fg.pipeQueueLen ?? 0,
          pipeInFlight: fg.pipeInFlight ?? 0,
          pipeLatMaxMs: fg.pipeLatMaxMs ?? 0,
          pipeCompileMsAvg: pipeCompFinal > 0 ? Number((fg.pipeCompileMsTotal / pipeCompFinal).toFixed(1)) : 0,
          pipeCompileMsMax: fg.pipeCompileMsMax ?? 0,
          pipeNeededFramesMax: fg.pipeNeededFramesMax ?? 0,
        }
      : null;
    const report = {
      schemaVersion: 3,
      capturedAt: new Date().toISOString(),
      titleId: TITLE_ID,
      modulePrefix: MODULE_PREFIX,
      durationSec: DURATION_SEC,
      sourceHashes,
      gameplayProof,
      compileHealth,
      fpsTelemetry,
      memexportStats: { draws: memexportDraws, kib: memexportKiB },
      sbrkHex,
      sbrkUnderLimit: sbrkVal !== null ? sbrkVal < 0x1c000000 : null,
      sbrkHeadroomMiB: sbrkVal !== null ? Number(((0x1c000000 - sbrkVal) / 1048576).toFixed(2)) : null,
      bootCrashed,
      bootRc: finalSample?.bootRc ?? null,
      consoleErrorCount,
      consoleWarnCount,
      finalTelemetry: finalSample?.telemetry ?? null,
      finalGpuStats: finalSample?.gpuStats ?? null,
      finalAudioWorkletStats: finalSample?.audioWorkletStats ?? null,
      firstUnderrun: (() => {
        const s = samples.find(s => s.audioWorkletStats?.underruns > 0);
        return s ? { tSec: s.tSec, swap: s.telemetry?.vdSwaps, shaderCount: s.gpuStats?.uniqueShaders,
          queue: s.gpuStats?.pipeQueueLen, underruns: s.audioWorkletStats.underruns } : null;
      })(),
      vfsOpenedCount: vfs.openedPaths.size,
      vfsMissingCount: vfs.missingPaths.size,
      vfsOpenedLevelPackages: openedList.filter((p) => p.includes("sp_") || p.includes("mp_") || p.includes("startup")).slice(0, 120),
      unresolvedIndirects,
      externalRequests,
      pageErrors,
      screenshots,
      workerProfile,
      exportSummary,
    };
    const reportPath = assertInsideBuild(ROOT, path.join(CENSUS_OUT, "census-report.json"));
    if (VISIBLE) {
      const visibility = { ...observation?.visibility, calibrated: true };
      const points = observation?.points ?? [];
      const summary = visibleSummary({ visibility, points, final: observation?.final,
        reachedGameplay: Boolean(finishEarly && gameplayWindowStart && gameplayWindowEnd &&
          openedPrologueLevel && openedAnchoredLevel && anchoredLiveAtSec && !bootCrashed &&
          !observation?.failed && !pageErrors.length && !externalRequests.length && finalSample?.bootRc === 0) });
      for (const rel of Object.keys(startHashes)) sourceHashes[rel] ??= hashFile(rel);
      const changedInputs = Object.keys(startHashes).filter(rel => !startHashes[rel] || startHashes[rel] !== sourceHashes[rel]);
      const bundleHashes = Object.fromEntries(Object.entries(bundles).map(([name, file]) =>
        [name, hashFile(path.relative(ROOT, file))]));
      if (changedInputs.length || Object.values(bundleHashes).includes(null)) {
        summary.validMeasurement = false;
        summary.reasons.push("changed or missing build inputs");
      }
      fs.writeFileSync(reportPath, JSON.stringify({
        schemaVersion: 1, runId, capturedAt: report.capturedAt, titleId: TITLE_ID, modulePrefix: MODULE_PREFIX,
        channel: "msedge", edgeVersion, headless: false, freshProfile: true, muted: false,
        durationSec: DURATION_SEC, elapsedMs: observation?.elapsedMs, visibility, points, summary,
        startHashes, sourceHashes, changedInputs, viewport: { width: 1280, height: 720 },
        startedAt: new Date(t0).toISOString(), mode: "campaign", compileHealth,
        pipelineWait: {
          frames: fg?.framesWaitingForPipelines, timedOut: fg?.framesPipelineWaitTimedOut,
          totalMs: fg?.timePipelineWaitMsTotal, maxMs: fg?.timePipelineWaitMsMax,
        },
        bundleHashes, adapterInfo: observation?.final.gpuStats?.adapterInfo, gameplayProof,
        screenshots, bootCrashed, bootRc: report.bootRc, consoleErrorCount, consoleWarnCount,
        pageErrorCount: pageErrors.length, externalRequestCount: externalRequests.length,
      }, null, 2), { flag: "wx" });
      console.log("[census] Visible measurement:", JSON.stringify(summary));
      if (!summary.validMeasurement) process.exitCode = 1;
    } else fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
    console.log(`[census] Report written: ${path.relative(ROOT, reportPath)}`);
    if (sbrkHex) {
      console.log(`[census] sbrk=${sbrkHex} (headroom=${report.sbrkHeadroomMiB} MiB below 0x1C000000) meDraws=${memexportDraws} meKiB=${memexportKiB}`);
    }
    if (unresolvedIndirects.length > 0) {
      const missingPath = assertInsideBuild(ROOT, path.join(CENSUS_OUT, "missing-targets.json"));
      fs.writeFileSync(missingPath, JSON.stringify(unresolvedIndirects, null, 2));
      console.log(`[census] Unresolved indirect targets written to ${path.relative(ROOT, missingPath)}`);
    }
  } finally {
    if (edge) {
      if (browser?.isConnected()) {
        const session = await browser.newBrowserCDPSession().catch(() => null);
        await session?.send("Browser.close").catch(() => {});
        await browser.close().catch(() => {});
      }
      for (let i = 0; i < 50 && edge.exitCode === null; i++) await delay(100);
      if (edge.exitCode === null) edge.kill();
    } else if (context) await context.close();
    server.closeAllConnections?.();
    server.close();
    vfs.close();
    fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
    fs.rmSync(tempDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
}

main().catch((err) => {
  console.error("[census] ERROR:", err);
  process.exit(1);
});
