#!/usr/bin/env node

import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import esbuild from "esbuild";
import { assertInsideBuild, BROWSER } from "./toolchain.js";
import { PipeCache } from "./pipecache.js";
import { readExactSync, readExactAsync } from "./vfs-read.js";
import { enforceLoopbackRequest } from "./loopback-guard.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const TITLE_CONFIG = JSON.parse(fs.readFileSync(path.join(ROOT, "title-config.json"), "utf8"));
const TITLE_ID = String(TITLE_CONFIG.titleId || "").trim();
const TITLE_NAME = String(TITLE_CONFIG.titleName || "Xbox 360 Title").trim();
const PROJECT_NAME = String(TITLE_CONFIG.projectName || "Iodine").trim();
const MODULE_PREFIX = String(TITLE_CONFIG.modulePrefix || "iodine_title").trim();
const SAVE_SLUG = TITLE_NAME.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "title";
if (!TITLE_ID) throw new Error("title-config.json missing titleId");

const GAME_BUILD = assertInsideBuild(ROOT, path.join(ROOT, "build", "game"));
const CACHE_SCRATCH = assertInsideBuild(ROOT, path.join(GAME_BUILD, "cache-scratch"));
const CODEGEN_DIR = path.resolve(ROOT, "assets-staging", "game", "codegen");
const TU_DIR = path.resolve(ROOT, "assets-staging", "game", "title-update");
const MAX_SINGLE_READ = 4 * 1024 * 1024;
const PORT = Number(process.env.EH_PLAY_PORT || 4174);
const EDGE_PLAY_PROFILE = assertInsideBuild(
  ROOT,
  process.env.EH_PLAY_PROFILE_DIR
    ? path.resolve(ROOT, process.env.EH_PLAY_PROFILE_DIR)
    : path.join(ROOT, "build", "session", "edge-profile")
);
const EDGE_PLAY_TMP = assertInsideBuild(
  ROOT,
  process.env.EH_PLAY_TMP_DIR
    ? path.resolve(ROOT, process.env.EH_PLAY_TMP_DIR)
    : path.join(ROOT, "build", "session", "edge-tmp")
);

export function buildDedicatedBrowserArgs(origin, profileDir = EDGE_PLAY_PROFILE, headless = false) {
  const safeProfile = assertInsideBuild(ROOT, profileDir);
  return [
    `--user-data-dir=${safeProfile}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--window-size=1280,720",
    ...(headless ? ["--headless=new", origin] : [`--app=${origin}`]),
  ];
}

export function validateExactSlice(buf, expectedLen) {
  const want = Math.max(0, Math.floor(Number(expectedLen) || 0));
  if (!buf || typeof buf.length !== "number" || buf.length !== want) return null;
  return buf;
}

export function parseRuntimeFaultLine(text) {
  const s = String(text ?? "").trim();
  const indirect = /^\[EH-INDIRECT\] Unregistered guest target (0x[\da-f]{8}) \(LR=(0x[\da-f]{8}) r1=(0x[\da-f]{8}) r3=(0x[\da-f]{8}) r4=(0x[\da-f]{8}) r5=(0x[\da-f]{8}) tid=(0x[\da-f]{8})\)$/i.exec(s);
  if (indirect) {
    const [, target, lr, sp, r3, r4, r5, thread] = indirect;
    return { kind: "indirect", target, lr, sp, r3, r4, r5, thread };
  }
  const dirty = /^\[EH-(?:FATAL|XAM)\] XamShowDirtyDiscErrorUI triggered! lr=(0x[\da-f]{8}) r3=(0x[\da-f]{8})(?: tid=(0x[\da-f]{8}))?/i.exec(s);
  if (dirty) {
    const [, lr, r3, thread] = dirty;
    return { kind: "dirtyDisc", lr, r3, thread: thread || null };
  }
  if (/^\[EH-FATAL\]/i.test(s)) {
    return { kind: "fatal", message: s.slice(0, 240) };
  }
  if (/^\[eh-vfs\]/i.test(s)) {
    return { kind: "vfs", message: s.slice(0, 240) };
  }
  return null;
}

export function encodePngRgba(width, height, rgba) {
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
  const rowBytes = width * 4;
  const raw = Buffer.allocUnsafe((rowBytes + 1) * height);
  for (let y = 0; y < height; y++) {
    const dstRow = y * (rowBytes + 1) + 1;
    raw[dstRow - 1] = 0;
    rgba.copy(raw, dstRow, y * rowBytes, (y + 1) * rowBytes);
    for (let x = 3; x < rowBytes; x += 4) raw[dstRow + x] = 255;
  }
  const idat = zlib.deflateSync(raw, { level: 3 });
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", ihdr),
    chunk("IDAT", idat),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

export function wildcardMatchCi(text, pattern) {
  const s = text.toLowerCase();
  const p = (pattern || "*").toLowerCase();
  let si = 0, pi = 0, starP = -1, starS = 0;
  while (si < s.length) {
    if (pi < p.length && (p[pi] === "?" || p[pi] === s[si])) {
      si++; pi++;
    } else if (pi < p.length && p[pi] === "*") {
      starP = pi++; starS = si;
    } else if (starP !== -1) {
      pi = starP + 1; si = ++starS;
    } else {
      return false;
    }
  }
  while (pi < p.length && p[pi] === "*") pi++;
  return pi === p.length;
}

export function normalizePlayPath(raw) {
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

export function immutableStats(vfs) {
  const make = (dirs, files) => {
    const entries = new Map();
    for (const group of dirs) for (const dir of group) entries.set(dir, -1);
    for (const group of files) for (const [name, file] of group) entries.set(name, file.size);
    return [...entries];
  };
  const listings = groups => {
    const dirs = new Map();
    for (const files of groups) for (const [key, file] of files) {
      const orig = file.orig ?? key;
      for (let start = 0; start < key.length;) {
        const parent = start ? key.slice(0, start - 1) : "";
        const slash = key.indexOf("/", start);
        const end = slash < 0 ? key.length : slash;
        const lower = key.slice(start, end);
        if (!dirs.has(parent)) dirs.set(parent, new Map());
        const entries = dirs.get(parent);
        if (!entries.has(lower)) entries.set(lower, [lower, orig.slice(start, slash < 0 ? undefined : end),
          slash < 0 ? file.size : -1]);
        if (slash < 0) break;
        start = slash + 1;
      }
    }
    return [...dirs].map(([dir, entries]) => [dir, [...entries.values()].sort((a, b) => a[1].localeCompare(b[1]))]);
  };
  return { game: make([vfs.gameDirs, vfs.updateDirs], [vfs.gameFiles, vfs.updateFiles]),
    update: make([vfs.updateDirs], [vfs.updateFiles]),
    gameListings: listings([vfs.updateFiles, vfs.gameFiles]), updateListings: listings([vfs.updateFiles]) };
}

export function readOnlyLookup(normalize, load, matches) {
  let index;
  const ensureIndex = () => {
    if (index === undefined) {
      try {
        const data = load();
        if (!Array.isArray(data.game) || !Array.isArray(data.update)) throw new Error();
        index = { game: new Map(data.game), update: new Map(data.update),
          gameListings: Array.isArray(data.gameListings) ? new Map(data.gameListings) : null,
          updateListings: Array.isArray(data.updateListings) ? new Map(data.updateListings) : null };
      } catch { index = null; }
    }
    return index;
  };
  const stat = raw => {
    const { mount, rel } = normalize(raw);
    if ((mount !== "game" && mount !== "update") || !ensureIndex()) return null;
    const size = index[mount].get(rel);
    return { exists: size !== undefined, size: size >= 0 ? size : 0, isDir: size === -1 };
  };
  stat.readdir = (raw, wildcard, fetchText) => {
    const { mount, rel } = normalize(raw);
    if (mount !== "game" && mount !== "update") return fetchText();
    const listings = ensureIndex()?.[mount + "Listings"];
    if (!listings || !matches) return fetchText();
    let text = "";
    for (const [lower, name, size] of listings.get(rel) ?? []) {
      if (matches(lower, wildcard)) text += name + "\t" + Math.max(0, size) + "\t" + (size < 0 ? 1 : 0) + "\n";
    }
    return text;
  };
  return stat;
}

function loadImmutableStats() {
  const xhr = new XMLHttpRequest();
  xhr.open("GET", "/eh-vfs/immutable-stats", false);
  xhr.send(null);
  if (xhr.status !== 200) throw new Error();
  return JSON.parse(xhr.responseText);
}

class PlayRangeVfs {
  constructor() {
    const idxPath = path.join(GAME_BUILD, "disc-index.json");
    if (!fs.existsSync(idxPath)) {
      throw new Error(`Missing ${idxPath}. Run 'node tools/stage-dump.js' first.`);
    }
    const idx = JSON.parse(fs.readFileSync(idxPath, "utf8"));
    this.isoPath = idx.isoPath;
    this.isoFd = fs.openSync(idx.isoPath, "r");
    this.isoHandlePromise = fs.promises.open(idx.isoPath, "r");
    this.updateHandlePool = new Map();
    this.gameFiles = new Map();
    this.gameDirs = new Set([""]);
    for (const f of idx.files) {
      const orig = f.path.replace(/\\/g, "/").replace(/^\/+/, "");
      const norm = orig.toLowerCase();
      this.gameFiles.set(norm, { orig, offset: f.offset, size: f.size });
      const parts = norm.split("/");
      let cur = "";
      for (let i = 0; i < parts.length - 1; i++) {
        cur = cur ? `${cur}/${parts[i]}` : parts[i];
        this.gameDirs.add(cur);
      }
    }
    this.updateFiles = new Map();
    this.updateDirs = new Set([""]);
    const walkUpdate = (dir, prefix) => {
      for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, e.name);
        const rel = prefix ? `${prefix}/${e.name}` : e.name;
        const lower = rel.toLowerCase();
        if (e.isDirectory()) {
          this.updateDirs.add(lower);
          walkUpdate(full, rel);
        } else if (e.isFile()) {
          const st = fs.statSync(full);
          this.updateFiles.set(lower, { orig: rel, hostPath: full, size: st.size });
        }
      }
    };
    if (fs.existsSync(TU_DIR)) {
      walkUpdate(TU_DIR, "");
    }
    fs.mkdirSync(CACHE_SCRATCH, { recursive: true });
  }

  close() {
    if (this.isoFd !== null) {
      fs.closeSync(this.isoFd);
      this.isoFd = null;
    }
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

  normalize(raw) { return normalizePlayPath(raw); }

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
      if (u) return { exists: true, size: u.size, isDir: false };
      if (this.updateDirs.has(rel)) return { exists: true, size: 0, isDir: true };
      return { exists: false, size: 0, isDir: false };
    }
    if (this.updateFiles.has(rel)) {
      return { exists: true, size: this.updateFiles.get(rel).size, isDir: false };
    }
    const g = this.gameFiles.get(rel);
    if (g) return { exists: true, size: g.size, isDir: false };
    if (this.gameDirs.has(rel) || this.updateDirs.has(rel)) return { exists: true, size: 0, isDir: true };
    return { exists: false, size: 0, isDir: false };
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
        const avail = Math.max(0, Math.min(len, st.size - off));
        return readExactSync(fd, avail, off);
      } finally {
        fs.closeSync(fd);
      }
    }
    const upd = this.updateFiles.get(rel);
    if (upd) {
      const fd = fs.openSync(upd.hostPath, "r");
      try {
        const avail = Math.max(0, Math.min(len, upd.size - off));
        return readExactSync(fd, avail, off);
      } finally {
        fs.closeSync(fd);
      }
    }
    if (mount === "game") {
      const g = this.gameFiles.get(rel);
      if (!g) return null;
      const avail = Math.max(0, Math.min(len, g.size - off));
      return readExactSync(this.isoFd, avail, g.offset + off);
    }
    return null;
  }

  async readAsync(rawPath, offset, length) {
    const off = Math.max(0, Number(offset) || 0);
    const len = Math.min(MAX_SINGLE_READ, Math.max(0, Number(length) || 0));
    const { mount, rel } = this.normalize(rawPath);
    if (mount === "cache") {
      const safeRel = rel.replace(/\.\./g, "_");
      const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
      let fh;
      try {
        fh = await fs.promises.open(full, "r");
        const st = await fh.stat();
        if (st.isDirectory()) return null;
        const avail = Math.max(0, Math.min(len, st.size - off));
        return await readExactAsync(fh, avail, off);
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
        const avail = Math.max(0, Math.min(len, upd.size - off));
        const slice = validateExactSlice(await readExactAsync(fh, avail, off), avail);
        if (!slice) {
          console.error(`[play] VFS short/error read mount=update rel=${rel} off=${off} want=${avail}`);
          throw new Error("VFS_IO_ERROR");
        }
        return slice;
      } finally {
        this.releaseUpdateHandle(entry);
      }
    }
    if (mount === "game") {
      const g = this.gameFiles.get(rel);
      if (!g || !this.isoHandlePromise) return null;
      const fh = await this.isoHandlePromise;
      const avail = Math.max(0, Math.min(len, g.size - off));
      const slice = validateExactSlice(await readExactAsync(fh, avail, g.offset + off), avail);
      if (!slice) {
        console.error(`[play] VFS short/error read mount=game rel=${rel} off=${off} want=${avail}`);
        throw new Error("VFS_IO_ERROR");
      }
      return slice;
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
    try {
      fs.writeSync(fd, dataBuf, 0, dataBuf.length, Math.max(0, Number(offset) || 0));
    } finally {
      fs.closeSync(fd);
    }
    return true;
  }

  flush() {
    return true;
  }

  truncate(rawPath, newSize) {
    const { mount, rel } = this.normalize(rawPath);
    if (mount !== "cache" || !rel) return false;
    const safeRel = rel.replace(/\.\./g, "_");
    const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
    if (!fs.existsSync(full) || fs.statSync(full).isDirectory()) return false;
    fs.truncateSync(full, Math.max(0, Number(newSize) || 0));
    return true;
  }

  deletePath(rawPath, recursive = false) {
    const { mount, rel } = this.normalize(rawPath);
    if (mount !== "cache" || !rel) return false;
    const safeRel = rel.replace(/\.\./g, "_");
    const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
    if (!fs.existsSync(full)) return false;
    fs.rmSync(full, { recursive: !!recursive, force: true });
    return true;
  }

  rename(oldRawPath, newRawPath, replaceExisting = true) {
    const a = this.normalize(oldRawPath);
    const b = this.normalize(newRawPath);
    if (a.mount !== "cache" || b.mount !== "cache" || !a.rel || !b.rel) return false;
    const src = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, a.rel.replace(/\.\./g, "_")));
    const dst = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, b.rel.replace(/\.\./g, "_")));
    if (!fs.existsSync(src)) return false;
    if (fs.existsSync(dst) && !replaceExisting) return false;
    fs.mkdirSync(path.dirname(dst), { recursive: true });
    fs.renameSync(src, dst);
    return true;
  }

  readdir(rawPath, wildcard) {
    const { mount, rel } = this.normalize(rawPath);
    const prefix = rel ? rel + "/" : "";
    const seen = new Map();
    const consider = (lowerRel, origRel, size) => {
      if (prefix && !lowerRel.startsWith(prefix)) return;
      const restLower = lowerRel.slice(prefix.length);
      const restOrig = origRel.slice(prefix.length);
      if (!restLower) return;
      const slash = restLower.indexOf("/");
      if (slash === -1) {
        if (!seen.has(restLower) && wildcardMatchCi(restLower, wildcard)) {
          seen.set(restLower, { name: restOrig, size, isDir: false });
        }
      } else {
        const subLower = restLower.slice(0, slash);
        const subOrig = restOrig.slice(0, slash);
        if (!seen.has(subLower) && wildcardMatchCi(subLower, wildcard)) {
          seen.set(subLower, { name: subOrig, size: 0, isDir: true });
        }
      }
    };
    if (mount === "cache") {
      const safeRel = rel.replace(/\.\./g, "_");
      const full = assertInsideBuild(ROOT, path.join(CACHE_SCRATCH, safeRel));
      if (fs.existsSync(full) && fs.statSync(full).isDirectory()) {
        for (const name of fs.readdirSync(full)) {
          if (!wildcardMatchCi(name, wildcard)) continue;
          const st = fs.statSync(path.join(full, name));
          seen.set(name.toLowerCase(), { name, size: st.isDirectory() ? 0 : st.size, isDir: st.isDirectory() });
        }
      }
    } else {
      for (const [k, v] of this.updateFiles) consider(k, v.orig, v.size);
      if (mount === "game") {
        for (const [k, v] of this.gameFiles) consider(k, v.orig, v.size);
      }
    }
    return (
      [...seen.values()]
        .sort((a, b) => a.name.localeCompare(b.name))
        .map((e) => `${e.name}\t${e.size}\t${e.isDir ? 1 : 0}`)
        .join("\n") + (seen.size ? "\n" : "")
    );
  }
}

function buildPlayerHtml() {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>${PROJECT_NAME}</title>
<link rel="stylesheet" href="/play.css">
</head>
<body>
<div id="stage"><canvas id="screen" width="1280" height="720"></canvas></div>
<div id="toast"></div>
<div id="prompt">${TITLE_NAME} (${TITLE_ID}). Click anywhere or press Enter to start.</div>
<div id="overlay">
  <div id="menu">
    <button id="btn-resume">Resume</button>
    <button id="btn-reset">Reset</button>
    <button id="btn-fullscreen">Fullscreen</button>
    <label>Volume <input id="vol-slider" type="range" min="0" max="100" value="100"></label>
    <div class="save-row">
      <button id="btn-save-backup">Save Backup (.zip)</button>
      <button id="btn-save-import">Save Import (.zip)</button>
    </div>
    <input id="save-import-file" type="file" accept=".zip" hidden>
    <button id="btn-controls">Controls</button>
    <div id="controls-box">
      WASD: Move &middot; Mouse (click screen for Pointer Lock): Aim / Camera<br>
      LMB: Fire (RT) &middot; RMB: Aim/Zoom (LT) &middot; MMB / Z / C: Zoom/Spot (R3)<br>
      Space: Cover / Roadie Run / Evade (A) &middot; R: Active Reload (RB)<br>
      F: Melee / Chainsaw (B) &middot; E: Interact / Pickup (X) &middot; Q: Tac-Com (LB)<br>
      1-4 / Arrows: Weapon Select &amp; Menus &middot; Enter: Start &middot; Tab: Back<br>
      Esc: Menu<br>
      USB / Bluetooth Xbox controller also supported.
    </div>
    <button id="btn-quit">Quit</button>
  </div>
</div>
<script type="module" src="/play.js"></script>
</body>
</html>`;
}

function buildPlayerCss() {
  return `html, body {
  margin: 0; padding: 0; width: 100%; height: 100%;
  background: #000; color: #ddd; font-family: system-ui, -apple-system, sans-serif;
  overflow: hidden; user-select: none;
}
body.driving { cursor: none; }
#stage {
  width: 100vw; height: 100vh; display: flex;
  align-items: center; justify-content: center; background: #000;
}
#screen {
  width: min(100vw, calc(100vh * 16 / 9));
  height: min(100vh, calc(100vw * 9 / 16));
  display: block; background: #000;
}
#prompt {
  position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
  background: #000; color: #ccc; font-size: 16px; letter-spacing: 0.02em; cursor: pointer;
}
#overlay {
  position: fixed; inset: 0; display: none; align-items: center; justify-content: center;
  background: rgba(0, 0, 0, 0.78);
}
#overlay.open { display: flex; }
#menu {
  width: 320px; background: #111; border: 1px solid #333; padding: 18px;
  display: flex; flex-direction: column; gap: 10px; font-size: 14px;
}
#menu button {
  background: #1b1b1b; color: #eee; border: 1px solid #333; padding: 8px 10px;
  text-align: left; cursor: pointer; font: inherit;
}
#menu button:hover { background: #262626; }
#menu .save-row { display: flex; gap: 8px; }
#menu .save-row button { flex: 1; text-align: center; }
#menu label { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
#controls-box {
  display: none; font-size: 12px; color: #aaa; line-height: 1.5;
  border-top: 1px solid #2a2a2a; padding-top: 8px;
}
#controls-box.open { display: block; }
#toast {
  position: fixed; left: 50%; bottom: 6%; transform: translateX(-50%); display: none;
  background: rgba(0, 0, 0, 0.7); color: #ddd; font-size: 13px; padding: 4px 10px; pointer-events: none;
}
#toast.show { display: block; }
`;
}

export function resolveHybridMode(argv = process.argv) {
  return !argv.includes("--legacy") && !argv.includes("--no-hybrid");
}

function buildPlayerJs(hybrid) {
  return `import createTitleModule from '/${MODULE_PREFIX}.js';
import { ShooterDomInput } from '/eh-input.js';
const hybrid = ${Boolean(hybrid)};

const TITLE_ID = ${JSON.stringify(TITLE_ID)};
const TITLE_NAME = ${JSON.stringify(TITLE_NAME)};
const SAVE_SLUG = ${JSON.stringify(SAVE_SLUG)};
const promptEl = document.getElementById('prompt');
const overlayEl = document.getElementById('overlay');
const controlsBox = document.getElementById('controls-box');
const volSlider = document.getElementById('vol-slider');

let started = false;
let bootPhase = 'idle';
let graphicsPrep = { total: 0, ready: 0, ms: 0 };
let mod = null;
let gpuWorker = null;
let saveWorker = null;
let audioCtx = null;
let audioNode = null;
let menuOpen = false;
let domInput = null;
const saveReqs = new Map();
let saveReqId = 1;

function saveWorkerCall(msg, transfer = []) {
  if (!saveWorker) return Promise.resolve({ ok: false, error: 'OPFS save worker not running' });
  return new Promise((resolve) => {
    const id = saveReqId++;
    saveReqs.set(id, resolve);
    saveWorker.postMessage({ ...msg, reqId: id }, transfer);
    setTimeout(() => {
      if (saveReqs.has(id)) {
        saveReqs.delete(id);
        resolve({ ok: false, error: 'OPFS save worker timeout' });
      }
    }, 15000);
  });
}
window.__ehSaveCall = saveWorkerCall;

function setMenuOpen(open) {
  menuOpen = open;
  overlayEl.classList.toggle('open', open);
  document.body.classList.toggle('driving', started && !open);
  if (open) domInput?.exitPointerLock();
}

function showPlayError(message) {
  bootPhase = 'error';
  started = false;
  setMenuOpen(false);
  domInput?.exitPointerLock();
  audioNode?.disconnect();
  promptEl.textContent = message + ' Reload this tab to retry.';
  promptEl.style.display = 'flex';
}

domInput = new ShooterDomInput({
  canvas: document.getElementById('screen'),
  win: window,
  doc: document,
  nav: navigator,
  isActive: () => started && !menuOpen,
  onSpecialKeyDown: (e) => {
    if (e.code === 'Escape' && started) {
      e.preventDefault?.();
      setMenuOpen(!menuOpen);
      return true;
    }
    if (!started && (e.code === 'Enter' || e.code === 'Space')) {
      e.preventDefault?.();
      startGame();
      return true;
    }
    return false;
  },
});

promptEl.addEventListener('click', () => startGame());
document.getElementById('btn-resume').addEventListener('click', () => setMenuOpen(false));
document.getElementById('btn-reset').addEventListener('click', () => location.reload());
document.getElementById('btn-fullscreen').addEventListener('click', () => {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
  else document.exitFullscreen?.();
});
volSlider.addEventListener('input', () => {
  const v = Number(volSlider.value) / 100;
  audioNode?.port?.postMessage({ type: 'volume', value: v });
});
document.getElementById('btn-controls').addEventListener('click', () => {
  controlsBox.classList.toggle('open');
});
const saveImportInput = document.getElementById('save-import-file');
function stopGpuWorkerClean() {
  if (!gpuWorker) return Promise.resolve(null);
  return new Promise((resolve) => {
    const id = gpuReqId++;
    gpuReqs.set(id, resolve);
    try {
      gpuWorker.postMessage({ type: 'stop', reqId: id });
    } catch {
      gpuReqs.delete(id);
      resolve(null);
      return;
    }
    setTimeout(() => {
      if (gpuReqs.has(id)) {
        gpuReqs.delete(id);
        resolve(null);
      }
    }, 2500);
  });
}
document.getElementById('btn-save-backup').addEventListener('click', async () => {
  try {
    const flushRes = await saveWorkerCall({ type: 'flush' });
    if (!flushRes || !flushRes.ok) {
      showToast('Backup failed (flush error): ' + (flushRes?.error || 'storage error'));
      return;
    }
    const res = await saveWorkerCall({ type: 'exportZip' });
    if (!res || !res.ok || !res.zipBuffer) {
      showToast('Backup failed: ' + (res?.error || 'unknown'));
      return;
    }
    if (res.fileCount === 0) {
      showToast('No save files in OPFS yet');
      return;
    }
    const blob = new Blob([res.zipBuffer], { type: 'application/zip' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = SAVE_SLUG + '-' + TITLE_ID + '-save.zip';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    showToast('Backed up ' + res.fileCount + ' files (' + (res.totalBytes / 1048576).toFixed(2) + ' MiB)');
  } catch (e) {
    showToast('Backup error: ' + (e?.message || e));
  }
});
document.getElementById('btn-save-import').addEventListener('click', () => {
  saveImportInput.value = '';
  saveImportInput.click();
});
saveImportInput.addEventListener('change', async () => {
  const file = saveImportInput.files?.[0];
  if (!file) return;
  try {
    const buf = await file.arrayBuffer();
    const probeBuf = buf.slice(0);
    const valid = await saveWorkerCall({ type: 'validateZip', zipBuffer: probeBuf }, [probeBuf]);
    if (!valid || !valid.ok || !Number(valid.fileCount)) {
      showToast('Import rejected: ' + (valid?.error || 'empty or invalid zip'));
      return;
    }
    started = false;
    try { mod?._eh_shutdown?.(); } catch {}
    await stopGpuWorkerClean();
    try { await audioCtx?.close?.(); } catch {}
    const detachRes = await saveWorkerCall({ type: 'detachIpc' });
    if (!detachRes || !detachRes.ok) {
      showToast('Import aborted (save IPC detach failed; previous save untouched): ' + (detachRes?.error || 'unknown'));
      setTimeout(() => location.reload(), 1200);
      return;
    }

    const res = await saveWorkerCall({ type: 'importZip', zipBuffer: buf }, [buf]);
    await saveWorkerCall({ type: 'stop' });
    if (!res || !res.ok) {
      showToast('Import failed (previous save preserved): ' + (res?.error || 'storage error'));
      setTimeout(() => location.reload(), 1200);
      return;
    }
    showToast('Imported ' + res.fileCount + ' save files. Reloading...');
    setTimeout(() => location.reload(), 500);
  } catch (e) {
    showToast('Import error: ' + (e?.message || e));
  }
});
document.getElementById('btn-quit').addEventListener('click', async () => {
  if (bootPhase !== 'playing') { location.reload(); return; }
  started = false;
  try { mod?._eh_shutdown?.(); } catch {}
  await stopGpuWorkerClean();
  try { await saveWorkerCall({ type: 'stop' }); } catch {}
  try { await audioCtx?.close?.(); } catch {}
  setMenuOpen(false);
  promptEl.textContent = 'Session stopped. Reload page to start again.';
  promptEl.style.display = 'flex';
});
window.addEventListener('beforeunload', () => {
  try { saveWorker?.postMessage({ type: 'stop' }); } catch {}
});

let lastInputTs = performance.now();

function pollInputLoop() {
  if (!started) return;
  const nowTs = performance.now();
  const dtMs = nowTs - lastInputTs;
  lastInputTs = nowTs;
  if (mod && started) {
    const state = domInput.sampleFrame(dtMs);
    mod._eh_set_pad_state(state.buttons, state.lt, state.rt, state.lx, state.ly, state.rx, state.ry);
  }
  requestAnimationFrame(pollInputLoop);
}

const gpuReqs = new Map();
let gpuReqId = 1;

let fatalStopped = false;
function logRuntimeError(text) {
  console.error('[WASM-ERR]', text);
}

function stopOnGuestFatal() {
  if (fatalStopped) return;
  fatalStopped = true;
  showPlayError('The game stopped with a runtime error. The browser console has details.');
  setTimeout(async () => {
    try { mod?._eh_shutdown?.(); } catch {}
    gpuWorker?.terminate();
    const stopSave = saveWorkerCall({ type: 'stop' }).catch(() => {});
    void audioCtx?.close().catch(() => {});
    await stopSave;
    saveWorker?.terminate();
  }, 0);
}

const toastEl = document.getElementById('toast');
let toastTimer = 0;
function showToast(text) {
  toastEl.textContent = text;
  toastEl.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove('show'), 1200);
}

setInterval(() => {
  if (!mod || !started) return;
  try {
    const status = JSON.parse(mod.UTF8ToString(mod._eh_poll_telemetry()));
    if (status.fatalErrors || status.unresolvedIndirectCalls) stopOnGuestFatal();
  } catch (e) {
    console.error('[play]', e);
  }
}, 500);

async function startGame() {
  if (started || bootPhase !== 'idle') return;
  started = true;
  bootPhase = 'loading';
  promptEl.textContent = 'Loading ' + TITLE_NAME + '...';
  try {
    audioCtx = new AudioContext({ sampleRate: 48000, latencyHint: 0.1 });
    await audioCtx.audioWorklet.addModule('/audio-worklet.js');

    const [xexResp, xexpResp, prepare] = await Promise.all([
      fetch('/xex/default.xex'),
      fetch('/xex/default.xexp'),
      hybrid ? { recipes: [], shaders: {} } : fetch('/eh-pipecache/load').then(r => {
        if (!r.ok) throw new Error('Could not load local graphics recipes (HTTP ' + r.status + ')');
        return r.json();
      }),
    ]);
    const xexBytes = new Uint8Array(await xexResp.arrayBuffer());
    const xexpBytes = new Uint8Array(await xexpResp.arrayBuffer());

    mod = await createTitleModule({
      print: (t) => console.log('[WASM]', t),
      printErr: logRuntimeError,
    });

    if (typeof mod._eh_get_save_ipc_ptr === 'function') {
      saveWorker = new Worker('/opfs-save-worker.js', { type: 'module' });
      const saveReadyP = new Promise((resolve, reject) => {
        saveWorker.onmessage = (ev) => {
          const d = ev.data || {};
          if (d.type === 'ready') resolve(d);
          else if (d.type === 'error' && d.reqId === undefined) reject(new Error(d.error || 'OPFS save worker init error'));
          else if ((d.type === 'result' || d.type === 'error') && saveReqs.has(d.reqId)) {
            const fn = saveReqs.get(d.reqId);
            saveReqs.delete(d.reqId);
            fn(d);
          }
        };
        saveWorker.onerror = (e) => reject(new Error(e.message || 'OPFS save worker error'));
      });
      saveWorker.postMessage({
        type: 'init',
        namespace: TITLE_ID,
        wasmBuffer: mod.HEAPU8.buffer,
        ipcByteOffset: mod._eh_get_save_ipc_ptr(),
      });
      const saveInfo = await saveReadyP;
      console.log('[OPFS-SAVE] ready files=' + (saveInfo.fileCount || 0));
    }

    gpuWorker = new Worker('/webgpu-worker.js', { type: 'module' });
    const sliceShaders = (list, allShaders) => {
      const sh = {};
      for (const r of list) {
        if (r.vs && allShaders[r.vs]) sh[r.vs] = allShaders[r.vs];
        if (r.ps && allShaders[r.ps]) sh[r.ps] = allShaders[r.ps];
      }
      return sh;
    };
    const prepareAll = new URLSearchParams(location.search).get('prepareAll') === '1';
    function debugGpuOpts() {
      const q = new URLSearchParams(location.search), o = {};
      const fallback = q.get('pipeExactFallback');
      if (fallback === '0' || fallback === '1') o.pipeExactFallback = fallback === '1';
      for (const k of ['simSerialCompileMs', 'pipeWaitBudgetMs']) {
        const v = q.get(k);
        const n = v === null || v === '' ? NaN : Number(v);
        if (Number.isInteger(n) && n >= 0) o[k] = n;
      }
      return o;
    }
    const allRecipes = Array.isArray(prepare.recipes) ? prepare.recipes : [];
    const allShaders = prepare.shaders || {};
    const bootCut = prepareAll
      ? allRecipes.length
      : Math.min(allRecipes.length, typeof prepare.bootCount === 'number' ? prepare.bootCount : Math.min(32, allRecipes.length));
    const bootRecipes = allRecipes.slice(0, bootCut);
    const bgRecipes = allRecipes.slice(bootCut);
    const bootPrepare = { recipes: bootRecipes, shaders: sliceShaders(bootRecipes, allShaders) };
    graphicsPrep.total = hybrid ? 6 : bootRecipes.length;
    const prepStart = performance.now();
    if (graphicsPrep.total) {
      bootPhase = 'preparing';
      promptEl.textContent = 'Preparing graphics: 0 / ' + graphicsPrep.total;
    }
    const readyP = new Promise((resolve, reject) => {
      gpuWorker.onmessage = (ev) => {
        if (ev.data?.type === 'ready') resolve(ev.data);
        else if (ev.data?.type === 'prepare_progress') {
          graphicsPrep.ready = ev.data.ready;
          graphicsPrep.ms = Math.round(performance.now() - prepStart);
          promptEl.textContent = 'Preparing graphics: ' + graphicsPrep.ready + ' / ' + graphicsPrep.total;
        }
        else if (ev.data?.type === 'error') reject(new Error(ev.data.message));
        else if (ev.data?.type === 'pipe_recipes') {
          fetch('/eh-pipecache/add', { method: 'POST', body: JSON.stringify({ recipes: ev.data.recipes, shaders: ev.data.shaders }) }).catch(() => {});
        }
        else if (ev.data?.type === 'log') console.log('[GPU-W]', ev.data.message);
        else if (ev.data?.type === 'stopped' && gpuReqs.has(ev.data.reqId)) {
          const fn = gpuReqs.get(ev.data.reqId);
          gpuReqs.delete(ev.data.reqId);
          fn(ev.data.stats || null);
        }
      };
      gpuWorker.onerror = (e) => reject(new Error(e.message || 'GPU worker error'));
    });
    const canvas = document.getElementById('screen');
    const offscreen = canvas.transferControlToOffscreen();
    gpuWorker.postMessage(
      { type: 'init', canvas: offscreen, wasmBuffer: mod.HEAPU8.buffer, wasmMemory: mod.wasmMemory, ipcByteOffset: mod._eh_get_gpu_ipc_ptr(), audioRingByteOffset: mod._eh_get_audio_ring_ptr(), hybrid, recordPipes: !hybrid, prepare: bootPrepare, ...debugGpuOpts() },
      [offscreen]
    );
    await readyP;
    if (bgRecipes.length > 0) {
      gpuWorker.postMessage({ type: 'warm', recipes: bgRecipes, shaders: sliceShaders(bgRecipes, allShaders) });
    }
    bootPhase = 'loading';
    promptEl.textContent = 'Starting ' + TITLE_NAME + '...';

    audioNode = new AudioWorkletNode(audioCtx, 'eh-audio', {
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
    audioNode.connect(audioCtx.destination);
    await audioCtx.resume();

    const xexPtr = mod._malloc(xexBytes.byteLength);
    const xexpPtr = mod._malloc(xexpBytes.byteLength);
    mod.HEAPU8.set(xexBytes, xexPtr);
    mod.HEAPU8.set(xexpBytes, xexpPtr);
    const rc = mod._eh_boot_title(xexPtr, xexBytes.byteLength, xexpPtr, xexpBytes.byteLength);
    mod._free(xexPtr);
    mod._free(xexpPtr);
    if (rc !== 0) throw new Error('eh_boot_title returned ' + rc);

    bootPhase = 'playing';
    promptEl.style.display = 'none';
    document.body.classList.add('driving');
    requestAnimationFrame(pollInputLoop);
  } catch (err) {
    showPlayError('Boot error: ' + (err?.message || err) + '.');
    gpuWorker?.terminate();
    saveWorker?.terminate();
    await audioCtx?.close().catch(() => {});
    console.error(err);
  }
}
`;
}

async function main() {
  const hybrid = resolveHybridMode(process.argv);
  const workerBundlePath = assertInsideBuild(ROOT, path.join(GAME_BUILD, hybrid ? "hybrid-worker.js" : "webgpu-worker.js"));
  const audioBundlePath = assertInsideBuild(ROOT, path.join(GAME_BUILD, "audio-worklet.js"));
  const saveWorkerBundlePath = assertInsideBuild(ROOT, path.join(GAME_BUILD, "opfs-save-worker.js"));
  const inputBundlePath = assertInsideBuild(ROOT, path.join(GAME_BUILD, "eh-input.js"));
  await Promise.all([
    esbuild.build({
      entryPoints: [path.join(ROOT, "src", "web-runtime", "webgpu-worker.ts")],
      outfile: workerBundlePath,
      bundle: true,
      format: "esm",
      target: "es2022",
      sourcemap: false,
    }),
    esbuild.build({
      entryPoints: [path.join(ROOT, "src", "web-runtime", "audio-worklet.ts")],
      outfile: audioBundlePath,
      bundle: true,
      format: "esm",
      target: "es2022",
      sourcemap: false,
    }),
    esbuild.build({
      entryPoints: [path.join(ROOT, "src", "web-runtime", "opfs-save-worker.ts")],
      outfile: saveWorkerBundlePath,
      bundle: true,
      format: "esm",
      target: "es2022",
      sourcemap: false,
    }),
    esbuild.build({
      entryPoints: [path.join(ROOT, "src", "web-runtime", "input.ts")],
      outfile: inputBundlePath,
      bundle: true,
      format: "esm",
      target: "es2022",
      sourcemap: false,
    }),
  ]);

  const vfs = new PlayRangeVfs();
  const immutable = hybrid ? JSON.stringify(immutableStats(vfs)) : null;
  const recipeRun = process.env.IODINE_RECIPE_RUN || process.env.IODINE_RECIPE_COMPARE_RUN;
  const pipeCache = hybrid ? null : new PipeCache(ROOT, workerBundlePath, recipeRun);
  let browserChild = null;
  let pageRequests = 0;
  let scriptRequests = 0;
  const server = http.createServer((req, res) => {
    if (!enforceLoopbackRequest(req, res, server)) return;
    const boundPort = server.address()?.port;

    const urlObj = new URL(req.url, `http://127.0.0.1:${boundPort}`);
    const pathname = urlObj.pathname;

    if (hybrid && pathname.startsWith("/eh-vfs/")) res.setHeader("Cache-Control", "no-store");

    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    res.setHeader(
      "Content-Security-Policy",
      "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; connect-src 'self'; worker-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
    );

    if (pathname === "/favicon.ico") { res.writeHead(204); res.end(); return; }
    if (pathname === "/eh-play/status" && req.method === "GET") {
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      res.end(
        JSON.stringify({
          ok: true,
          hybrid,
          pageRequests,
          scriptRequests,
          openLaunched: Boolean(browserChild && browserChild.pid),
          browserPid: browserChild?.pid ?? null,
        })
      );
      return;
    }
    if (pathname === "/" || pathname === "/index.html") {
      pageRequests++;
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(buildPlayerHtml());
      return;
    }
    if (pathname === "/play.css") {
      res.writeHead(200, { "Content-Type": "text/css; charset=utf-8" });
      res.end(buildPlayerCss());
      return;
    }
    if (pathname === "/eh-input.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(inputBundlePath).pipe(res);
      return;
    }
    if (pathname === "/play.js") {
      scriptRequests++;
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      res.end(buildPlayerJs(hybrid));
      return;
    }
    if (pathname === "/webgpu-worker.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(workerBundlePath).pipe(res);
      return;
    }
    if (pathname === "/audio-worklet.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(audioBundlePath).pipe(res);
      return;
    }
    if (pathname === "/opfs-save-worker.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(saveWorkerBundlePath).pipe(res);
      return;
    }
    if (pathname === `/${MODULE_PREFIX}.js`) {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      if (hybrid) res.write(`if (typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope) globalThis.__ehReadOnlyStat = (${readOnlyLookup})(${normalizePlayPath}, ${loadImmutableStats}, ${wildcardMatchCi});\n`);
      fs.createReadStream(path.join(GAME_BUILD, `${MODULE_PREFIX}.js`)).pipe(res);
      return;
    }
    if (pathname === `/${MODULE_PREFIX}.wasm`) {
      res.writeHead(200, { "Content-Type": "application/wasm" });
      fs.createReadStream(path.join(GAME_BUILD, `${MODULE_PREFIX}.wasm`)).pipe(res);
      return;
    }
    if (pathname === "/xex/default.xex" || pathname === "/xex/default.xexp") {
      const fname = pathname.endsWith(".xexp") ? "default.xexp" : "default.xex";
      res.writeHead(200, { "Content-Type": "application/octet-stream" });
      fs.createReadStream(path.join(CODEGEN_DIR, fname)).pipe(res);
      return;
    }
    if (immutable && pathname === "/eh-vfs/immutable-stats" && req.method === "GET") {
      res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
      res.end(immutable);
      return;
    }
    if (pathname === "/eh-vfs/stat" && req.method === "GET") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify(vfs.stat(urlObj.searchParams.get("path") || "", 1)));
      return;
    }
    if (pathname === "/eh-vfs/open" && req.method === "POST") {
      const vp = urlObj.searchParams.get("path") || "";
      const st = vfs.stat(vp, Number(urlObj.searchParams.get("create") || 1));
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify(st));
      return;
    }
    if (pathname === "/eh-vfs/read") {
      const vp = urlObj.searchParams.get("path") || "";
      vfs.readAsync(vp, urlObj.searchParams.get("offset") || 0, urlObj.searchParams.get("length") || 0)
        .then((data) => {
          if (data === null) { res.writeHead(404); res.end(); return; }
          res.writeHead(200, { "Content-Type": "application/octet-stream", "Content-Length": data.length });
          res.end(data);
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
        const ok = vfs.write(urlObj.searchParams.get("path") || "", urlObj.searchParams.get("offset") || 0, Buffer.concat(chunks));
        res.writeHead(ok ? 200 : 403);
        res.end();
      });
      return;
    }
    if (pipeCache?.handle(req, res, pathname)) return;
    if (pathname === "/eh-vfs/readdir") {
      res.writeHead(200, { "Content-Type": "text/plain; charset=utf-8" });
      res.end(vfs.readdir(urlObj.searchParams.get("path") || "", urlObj.searchParams.get("wildcard") || "*"));
      return;
    }
    if (pathname === "/eh-vfs/flush" && req.method === "POST") {
      const ok = vfs.flush(urlObj.searchParams.get("path") || "");
      res.writeHead(ok ? 204 : 403);
      res.end();
      return;
    }
    if (pathname === "/eh-vfs/truncate" && req.method === "POST") {
      const ok = vfs.truncate(urlObj.searchParams.get("path") || "", Number(urlObj.searchParams.get("size") || 0));
      res.writeHead(ok ? 204 : 403);
      res.end();
      return;
    }
    if ((pathname === "/eh-vfs/delete" || pathname === "/eh-vfs/unlink") && req.method === "POST") {
      const ok = vfs.deletePath(urlObj.searchParams.get("path") || "", urlObj.searchParams.get("recursive") === "1");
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
    res.writeHead(404);
    res.end("not found");
  });

  const shutdown = () => {
    if (browserChild?.pid && browserChild.exitCode === null && browserChild.signalCode === null) {
      try {
        if (process.platform === "win32") {
          execFileSync("taskkill", ["/PID", String(browserChild.pid), "/T", "/F"], { stdio: "ignore", windowsHide: true });
        } else if (browserChild.exitCode === null) {
          browserChild.kill();
        }
      } catch {}
    }
    server.closeAllConnections?.();
    server.close();
    vfs.close();
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
  if (process.argv.includes("--exit-on-stdin-eof")) {
    process.stdin.resume();
    process.stdin.on("end", shutdown);
  }

  await new Promise((resolve) => server.listen(PORT, "127.0.0.1", resolve));
  const boundPort = server.address()?.port || PORT;
  const playOrigin = `http://127.0.0.1:${boundPort}`;
  console.log(`[play] ${PROJECT_NAME} ${TITLE_NAME} player (${hybrid ? "hybrid" : "legacy"}) listening at ${playOrigin}`);
  const shouldOpenBrowser =
    process.argv.includes("--open") &&
    !process.argv.includes("--no-open") &&
    process.env.EH_PLAY_NO_OPEN !== "1";
  if (shouldOpenBrowser && BROWSER && fs.existsSync(BROWSER)) {
    fs.mkdirSync(EDGE_PLAY_PROFILE, { recursive: true });
    fs.mkdirSync(EDGE_PLAY_TMP, { recursive: true });
    const headless = process.argv.includes("--headless");
    const args = buildDedicatedBrowserArgs(playOrigin, EDGE_PLAY_PROFILE, headless);
    if (process.env.IODINE_RECIPE_RUN !== undefined && (!args.includes("--headless=new") || args.some(a => a.startsWith("--app")))) {
      throw new Error("Refusing headed verification launch");
    }
    browserChild = spawn(BROWSER, args, {
      windowsHide: true,
      stdio: "ignore",
      env: { ...process.env, TEMP: EDGE_PLAY_TMP, TMP: EDGE_PLAY_TMP, TMPDIR: EDGE_PLAY_TMP },
    });
    browserChild.on("error", (err) => {
      console.warn(`[play] Could not auto-launch dedicated browser (${err.message}); open ${playOrigin} manually.`);
    });
    console.log(
      `[play] Launched dedicated browser (${path.basename(BROWSER)}, persistent profile: ${path.relative(ROOT, EDGE_PLAY_PROFILE)}).`
    );
  } else {
    console.log(`[play] Open ${playOrigin} in a regular Microsoft Edge or Chrome tab. No browser is launched.`);
  }
  console.log("[play] Press Ctrl+C to stop.");
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error("[play] ERROR:", err);
    process.exit(1);
  });
}
