import { buildZipStore, parseZipStore, sanitizeZipPath, type ZipEntry, type ZipParseOptions } from "./zip-store";

export interface SyncAccessHandleLike {
  getSize(): number;
  truncate(newSize: number): void;
  read(buffer: ArrayBufferView, options?: { at?: number }): number;
  write(buffer: ArrayBufferView, options?: { at?: number }): number;
  flush(): void;
  close(): void;
}

export interface OpfsFileHandleLike {
  kind: "file";
  name: string;
  createSyncAccessHandle(): Promise<SyncAccessHandleLike>;
}

export interface OpfsDirHandleLike {
  kind: "directory";
  name: string;
  getDirectoryHandle(name: string, opts?: { create?: boolean }): Promise<OpfsDirHandleLike>;
  getFileHandle(name: string, opts?: { create?: boolean }): Promise<OpfsFileHandleLike>;
  removeEntry(name: string, opts?: { recursive?: boolean }): Promise<void>;
  entries(): AsyncIterableIterator<[string, OpfsFileHandleLike | OpfsDirHandleLike]>;
}

export interface SaveStatResult {
  exists: boolean;
  size: number;
  isDir: boolean;
}

export interface SaveManifestEntry {
  path: string;
  size: number;
  sha256: string;
}

export interface SaveZipExportResult {
  zipBytes: Uint8Array;
  fileCount: number;
  totalBytes: number;
  manifest: SaveManifestEntry[];
}

export interface SaveZipImportResult {
  fileCount: number;
  totalBytes: number;
  manifest: SaveManifestEntry[];
}

export interface SaveStoreStats {
  syncHandlesOpened: number;
  syncHandlesClosed: number;
  syncFlushes: number;
  bytesRead: number;
  bytesWritten: number;
  filesDeleted: number;
}

const MAX_OPEN_HANDLES = 32;
const IMPORT_STAGE_DIR = "__eh_import_stage__";
const GEN_PREFIX = "__eh_gen_";
const GEN_MARKER_RE = /^__eh_gen_(\d+)__\.ok$/;
const GEN_MARKER_LINE_RE = /^EHGEN1:(\d+):(\d+):([0-9a-f]{64})\n$/;
const utf8Enc = new TextEncoder();
const utf8Dec = new TextDecoder("utf-8");

function isReservedInternalName(name: string): boolean {
  const lower = (name || "").toLowerCase();
  return lower === IMPORT_STAGE_DIR || lower.startsWith(GEN_PREFIX);
}

export function normalizeSaveRelPath(raw: string): string {
  let s = (raw || "").replace(/\\/g, "/").trim();
  if (s.toLowerCase().startsWith("/??/")) s = s.slice(4);
  const m = /^([a-z0-9_]+):(.*)$/i.exec(s);
  if (m) s = m[2];
  s = s.replace(/^\/+/, "").replace(/\/+$/, "");
  if (!s) return "";
  const parts = s.split("/").filter((seg) => seg.length > 0 && seg !== ".");
  for (const seg of parts) {
    if (seg === ".." || seg.includes(":") || seg.includes("\0")) {
      throw new Error(`Unsafe save relative path: ${raw}`);
    }
  }
  return parts.join("/").toLowerCase();
}

export function wildcardMatchCi(text: string, pattern: string): boolean {
  const s = text.toLowerCase();
  const p = (pattern || "*").toLowerCase();
  let si = 0;
  let pi = 0;
  let starP = -1;
  let starS = 0;
  while (si < s.length) {
    if (pi < p.length && (p[pi] === "?" || p[pi] === s[si])) {
      si++;
      pi++;
    } else if (pi < p.length && p[pi] === "*") {
      starP = pi++;
      starS = si;
    } else if (starP !== -1) {
      pi = starP + 1;
      si = ++starS;
    } else {
      return false;
    }
  }
  while (pi < p.length && p[pi] === "*") pi++;
  return pi === p.length;
}

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export function sha256Hex(data: Uint8Array): string {
  const len = data.length;
  const bitLenHi = Math.floor(len / 0x20000000);
  const bitLenLo = (len << 3) >>> 0;
  const paddedLen = (((len + 9 + 63) >> 6) << 6);
  const buf = new Uint8Array(paddedLen);
  buf.set(data, 0);
  buf[len] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(paddedLen - 8, bitLenHi, false);
  dv.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;
  const w = new Uint32Array(64);

  for (let off = 0; off < paddedLen; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
      const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + temp1) >>> 0;
      d = c; c = b; b = a; a = (temp1 + temp2) >>> 0;
    }
    h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
  }
  const hs = [h0, h1, h2, h3, h4, h5, h6, h7];
  return hs.map((v) => v.toString(16).padStart(8, "0")).join("");
}

export class OpfsSaveStore {
  private readonly root: OpfsDirHandleLike;
  private activeDir: OpfsDirHandleLike | null = null;
  private activeGen = 0;
  private activeResolved = false;
  private readonly openHandles = new Map<string, SyncAccessHandleLike>();
  private readonly dirty = new WeakSet<SyncAccessHandleLike>();
  public readonly stats: SaveStoreStats = {
    syncHandlesOpened: 0,
    syncHandlesClosed: 0,
    syncFlushes: 0,
    bytesRead: 0,
    bytesWritten: 0,
    filesDeleted: 0,
  };

  constructor(rootDir: OpfsDirHandleLike) {
    this.root = rootDir;
  }

  private async ensureActiveDir(): Promise<OpfsDirHandleLike> {
    if (this.activeResolved && this.activeDir) return this.activeDir;
    const candidates: Array<{ gen: number; handle: OpfsFileHandleLike }> = [];
    for await (const [name, handle] of this.root.entries()) {
      if (handle.kind !== "file") continue;
      const m = GEN_MARKER_RE.exec(name);
      if (!m) continue;
      const gen = Number(m[1]);
      if (Number.isInteger(gen) && gen >= 1) {
        candidates.push({ gen, handle });
      }
    }
    candidates.sort((a, b) => b.gen - a.gen);
    for (const c of candidates) {
      let validMarker = false;
      try {
        const h = await c.handle.createSyncAccessHandle();
        this.stats.syncHandlesOpened++;
        try {
          const sz = h.getSize();
          if (sz > 0 && sz <= 256) {
            const buf = new Uint8Array(sz);
            const got = h.read(buf, { at: 0 });
            this.stats.bytesRead += got;
            if (got === sz) {
              const txt = utf8Dec.decode(buf);
              const parsed = GEN_MARKER_LINE_RE.exec(txt);
              if (parsed && Number(parsed[1]) === c.gen && Number(parsed[2]) >= 1) {
                validMarker = true;
              }
            }
          }
        } finally {
          h.close();
          this.stats.syncHandlesClosed++;
        }
      } catch {
        validMarker = false;
      }
      if (!validMarker) continue;
      try {
        const dir = await this.root.getDirectoryHandle(`${GEN_PREFIX}${c.gen}__`, { create: false });
        this.activeGen = c.gen;
        this.activeDir = dir;
        this.activeResolved = true;
        return dir;
      } catch {
      }
    }
    this.activeGen = 0;
    this.activeDir = this.root;
    this.activeResolved = true;
    return this.root;
  }

  private async resolveParentIn(
    baseDir: OpfsDirHandleLike,
    rel: string,
    create: boolean
  ): Promise<{ dir: OpfsDirHandleLike; leaf: string } | null> {
    const parts = rel.split("/");
    const leaf = parts.pop()!;
    let cur = baseDir;
    for (const seg of parts) {
      try {
        cur = await cur.getDirectoryHandle(seg, { create });
      } catch {
        return null;
      }
    }
    return { dir: cur, leaf };
  }

  private async resolveParentDir(rel: string, create: boolean): Promise<{ dir: OpfsDirHandleLike; leaf: string } | null> {
    const base = await this.ensureActiveDir();
    if (this.activeGen === 0 && isReservedInternalName(rel.split("/")[0] || "")) return null;
    return await this.resolveParentIn(base, rel, create);
  }

  private async resolveDir(rel: string, create: boolean): Promise<OpfsDirHandleLike | null> {
    const base = await this.ensureActiveDir();
    if (!rel) return base;
    if (this.activeGen === 0 && isReservedInternalName(rel.split("/")[0] || "")) return null;
    let cur = base;
    for (const seg of rel.split("/")) {
      try {
        cur = await cur.getDirectoryHandle(seg, { create });
      } catch {
        return null;
      }
    }
    return cur;
  }

  private flushDirty(h: SyncAccessHandleLike): void {
    if (!this.dirty.has(h)) return;
    h.flush();
    this.dirty.delete(h);
    this.stats.syncFlushes++;
  }

  private truncateAndFlush(h: SyncAccessHandleLike, size: number): void {
    this.dirty.add(h);
    h.truncate(size);
    this.flushDirty(h);
  }

  private closeHandleKey(rel: string): void {
    const h = this.openHandles.get(rel);
    if (!h) return;
    this.openHandles.delete(rel);
    try {
      this.flushDirty(h);
    } catch {
    }
    try {
      h.close();
    } finally {
      this.stats.syncHandlesClosed++;
    }
  }

  private closeHandlesUnder(relPrefix: string): void {
    const norm = relPrefix ? relPrefix.toLowerCase() : "";
    const slashPrefix = norm ? norm + "/" : "";
    for (const key of [...this.openHandles.keys()]) {
      if (!norm || key === norm || key.startsWith(slashPrefix)) {
        this.closeHandleKey(key);
      }
    }
  }

  private async acquireHandle(rel: string, create: boolean): Promise<SyncAccessHandleLike | null> {
    const existing = this.openHandles.get(rel);
    if (existing) {
      this.openHandles.delete(rel);
      this.openHandles.set(rel, existing);
      return existing;
    }
    const parent = await this.resolveParentDir(rel, create);
    if (!parent) return null;
    let fh: OpfsFileHandleLike;
    try {
      fh = await parent.dir.getFileHandle(parent.leaf, { create });
    } catch {
      return null;
    }
    if (this.openHandles.size >= MAX_OPEN_HANDLES) {
      const oldest = this.openHandles.keys().next().value;
      if (oldest !== undefined) this.closeHandleKey(oldest);
    }
    const h = await fh.createSyncAccessHandle();
    if (create) this.dirty.add(h);
    this.stats.syncHandlesOpened++;
    this.openHandles.set(rel, h);
    return h;
  }

  async stat(rawPath: string, createDispFlags = 1): Promise<SaveStatResult> {
    const wantDir = (createDispFlags & 0x100) !== 0;
    const createDisp = createDispFlags & 0xff;
    const rel = normalizeSaveRelPath(rawPath);
    if (!rel) {
      return { exists: true, size: 0, isDir: true };
    }

    const openH = this.openHandles.get(rel);
    if (openH) {
      if (createDisp === 0 || createDisp === 4 || createDisp === 5) {
        this.truncateAndFlush(openH, 0);
        return { exists: true, size: 0, isDir: false };
      }
      return { exists: true, size: openH.getSize(), isDir: false };
    }

    const parent = await this.resolveParentDir(rel, false);
    if (parent) {
      let isExistingDir = false;
      try {
        await parent.dir.getDirectoryHandle(parent.leaf, { create: false });
        isExistingDir = true;
      } catch {
        isExistingDir = false;
      }
      if (isExistingDir) {
        return { exists: true, size: 0, isDir: true };
      }
      const h = await this.acquireHandle(rel, false);
      if (h) {
        if (createDisp === 0 || createDisp === 4 || createDisp === 5) {
          this.truncateAndFlush(h, 0);
          return { exists: true, size: 0, isDir: false };
        }
        return { exists: true, size: h.getSize(), isDir: false };
      }
    }

    if (createDisp === 1 || createDisp === 4) {
      return { exists: false, size: 0, isDir: false };
    }

    if (wantDir) {
      const createdDir = await this.resolveDir(rel, true);
      if (!createdDir) return { exists: false, size: 0, isDir: false };
      return { exists: true, size: 0, isDir: true };
    }

    const created = await this.acquireHandle(rel, true);
    if (!created) return { exists: false, size: 0, isDir: false };
    this.truncateAndFlush(created, 0);
    return { exists: true, size: 0, isDir: false };
  }

  async read(rawPath: string, offset: number, length: number): Promise<Uint8Array | null> {
    const rel = normalizeSaveRelPath(rawPath);
    if (!rel) return null;
    const h = await this.acquireHandle(rel, false);
    if (!h) return null;
    const size = h.getSize();
    const off = Math.max(0, Math.floor(offset));
    if (off >= size || length <= 0) return new Uint8Array(0);
    const take = Math.min(Math.floor(length), size - off);
    const out = new Uint8Array(take);
    const got = h.read(out, { at: off });
    this.stats.bytesRead += got;
    return got === take ? out : out.subarray(0, got);
  }

  async write(rawPath: string, offset: number, data: Uint8Array): Promise<number> {
    const rel = normalizeSaveRelPath(rawPath);
    if (!rel) return -1;
    const h = await this.acquireHandle(rel, true);
    if (!h) return -1;
    const off = Math.max(0, Math.floor(offset));
    if (data.byteLength === 0) return 0;
    const src =
      typeof SharedArrayBuffer !== "undefined" && data.buffer instanceof SharedArrayBuffer
        ? new Uint8Array(data)
        : data;
    this.dirty.add(h);
    const written = h.write(src, { at: off });
    this.stats.bytesWritten += written;
    return written;
  }

  async truncate(rawPath: string, newSize: number): Promise<boolean> {
    const rel = normalizeSaveRelPath(rawPath);
    if (!rel) return false;
    const h = await this.acquireHandle(rel, false);
    if (!h) return false;
    this.truncateAndFlush(h, Math.max(0, Math.floor(newSize)));
    return true;
  }

  async flush(rawPrefix = ""): Promise<void> {
    const norm = rawPrefix ? normalizeSaveRelPath(rawPrefix) : "";
    const slashPrefix = norm ? norm + "/" : "";
    for (const [key, h] of this.openHandles.entries()) {
      if (!norm || key === norm || key.startsWith(slashPrefix)) {
        this.flushDirty(h);
      }
    }
  }

  async closeAll(): Promise<void> {
    for (const key of [...this.openHandles.keys()]) {
      this.closeHandleKey(key);
    }
  }

  async deletePath(rawPath: string, recursive = false): Promise<boolean> {
    const rel = normalizeSaveRelPath(rawPath);
    if (!rel) return false;
    this.closeHandlesUnder(rel);
    const parent = await this.resolveParentDir(rel, false);
    if (!parent) return false;
    try {
      await parent.dir.removeEntry(parent.leaf, { recursive });
      this.stats.filesDeleted++;
      return true;
    } catch {
      return false;
    }
  }

  async rename(oldRawPath: string, newRawPath: string, replaceExisting = true): Promise<boolean> {
    const oldRel = normalizeSaveRelPath(oldRawPath);
    const newRel = normalizeSaveRelPath(newRawPath);
    if (!oldRel || !newRel) return false;
    if (oldRel === newRel) return true;
    this.closeHandleKey(oldRel);
    this.closeHandleKey(newRel);

    const existingDst = await this.stat(newRel, 1);
    if (existingDst.exists && !replaceExisting) return false;

    const oldH = await this.acquireHandle(oldRel, false);
    if (!oldH) return false;
    const sz = oldH.getSize();
    const bytes = new Uint8Array(sz);
    if (sz > 0) {
      const got = oldH.read(bytes, { at: 0 });
      this.stats.bytesRead += got;
      if (got !== sz) {
        this.closeHandleKey(oldRel);
        return false;
      }
    }
    this.closeHandleKey(oldRel);

    const newH = await this.acquireHandle(newRel, true);
    if (!newH) return false;
    try {
      this.dirty.add(newH);
      newH.truncate(0);
      if (sz > 0) {
        const w = newH.write(bytes, { at: 0 });
        this.stats.bytesWritten += w;
        if (w !== sz) {
          throw new Error(`Short OPFS rename write for ${newRel}: wrote ${w} of ${sz} bytes`);
        }
      }
      this.flushDirty(newH);
    } catch {
      this.closeHandleKey(newRel);
      if (!existingDst.exists) {
        await this.deletePath(newRel, false).catch(() => false);
      }
      return false;
    }
    this.closeHandleKey(newRel);

    const deletedOld = await this.deletePath(oldRel, false);
    if (!deletedOld) {
      if (!existingDst.exists) {
        await this.deletePath(newRel, false).catch(() => false);
      }
      return false;
    }
    return true;
  }

  async readdir(rawDir: string, wildcard = "*"): Promise<string> {
    const rel = normalizeSaveRelPath(rawDir);
    const dir = await this.resolveDir(rel, false);
    if (!dir) return "";
    const rows: Array<{ name: string; size: number; isDir: boolean }> = [];
    for await (const [name, handle] of dir.entries()) {
      if (!rel && this.activeGen === 0 && isReservedInternalName(name)) continue;
      if (!wildcardMatchCi(name, wildcard)) continue;
      if (handle.kind === "directory") {
        rows.push({ name, size: 0, isDir: true });
      } else {
        const childRel = rel ? `${rel}/${name}` : name;
        let size = 0;
        const openH = this.openHandles.get(childRel);
        if (openH) {
          size = openH.getSize();
        } else {
          const h = await this.acquireHandle(childRel, false);
          if (h) size = h.getSize();
        }
        rows.push({ name, size, isDir: false });
      }
    }
    rows.sort((a, b) => a.name.localeCompare(b.name));
    return rows.map((r) => `${r.name}\t${r.size}\t${r.isDir ? 1 : 0}`).join("\n") + (rows.length ? "\n" : "");
  }

  private async collectAllFiles(
    dir: OpfsDirHandleLike,
    prefix: string,
    out: ZipEntry[],
    skipInternalAtTop: boolean
  ): Promise<void> {
    const items: Array<[string, OpfsFileHandleLike | OpfsDirHandleLike]> = [];
    for await (const pair of dir.entries()) {
      if (!prefix && skipInternalAtTop && isReservedInternalName(pair[0])) continue;
      items.push(pair);
    }
    items.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
    for (const [name, handle] of items) {
      const rel = prefix ? `${prefix}/${name}` : name;
      if (handle.kind === "directory") {
        await this.collectAllFiles(handle, rel, out, false);
      } else {
        const h = await handle.createSyncAccessHandle();
        this.stats.syncHandlesOpened++;
        try {
          const sz = h.getSize();
          const data = new Uint8Array(sz);
          if (sz > 0) {
            const got = h.read(data, { at: 0 });
            this.stats.bytesRead += got;
            if (got !== sz) {
              throw new Error(`Short OPFS read for ${rel}: read ${got} of ${sz} bytes`);
            }
          }
          out.push({ path: rel, data });
        } finally {
          h.close();
          this.stats.syncHandlesClosed++;
        }
      }
    }
  }

  async manifest(): Promise<SaveManifestEntry[]> {
    await this.closeAll();
    const base = await this.ensureActiveDir();
    const files: ZipEntry[] = [];
    await this.collectAllFiles(base, "", files, this.activeGen === 0);
    return files
      .sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0))
      .map((f) => ({
        path: f.path,
        size: f.data.byteLength,
        sha256: sha256Hex(f.data),
      }));
  }

  async wipeAll(): Promise<void> {
    await this.closeAll();
    const names: string[] = [];
    for await (const [name] of this.root.entries()) {
      names.push(name);
    }
    for (const name of names) {
      await this.root.removeEntry(name, { recursive: true });
      this.stats.filesDeleted++;
    }
    this.activeGen = 0;
    this.activeDir = this.root;
    this.activeResolved = true;
  }

  private async writeAndVerifyInDir(
    baseDir: OpfsDirHandleLike,
    relPath: string,
    data: Uint8Array,
    expectedSha256: string
  ): Promise<number> {
    const parent = await this.resolveParentIn(baseDir, relPath, true);
    if (!parent) throw new Error(`Failed to resolve OPFS parent dir for: ${relPath}`);
    const fh = await parent.dir.getFileHandle(parent.leaf, { create: true });
    const h = await fh.createSyncAccessHandle();
    this.stats.syncHandlesOpened++;
    try {
      h.truncate(0);
      if (data.byteLength > 0) {
        const w = h.write(data, { at: 0 });
        this.stats.bytesWritten += w;
        if (w !== data.byteLength) {
          throw new Error(`Short OPFS write for ${relPath}: wrote ${w} of ${data.byteLength} bytes`);
        }
      }
      h.flush();
      this.stats.syncFlushes++;
      const actualSize = h.getSize();
      if (actualSize !== data.byteLength) {
        throw new Error(`OPFS size mismatch for ${relPath}: got ${actualSize}, expected ${data.byteLength}`);
      }
      if (data.byteLength > 0) {
        const verifyBuf = new Uint8Array(data.byteLength);
        const got = h.read(verifyBuf, { at: 0 });
        this.stats.bytesRead += got;
        if (got !== data.byteLength) {
          throw new Error(`Short OPFS readback for ${relPath}: read ${got} of ${data.byteLength} bytes`);
        }
        if (sha256Hex(verifyBuf) !== expectedSha256) {
          throw new Error(`OPFS readback SHA-256 mismatch for ${relPath}`);
        }
      }
      return data.byteLength;
    } finally {
      h.close();
      this.stats.syncHandlesClosed++;
    }
  }

  async seedFiles(entries: readonly ZipEntry[]): Promise<SaveZipImportResult> {
    const cleaned = entries.map((e) => {
      const p = sanitizeZipPath(e.path).toLowerCase();
      if (isReservedInternalName(p.split("/")[0] || "")) {
        throw new Error(`Reserved internal staging path forbidden: ${e.path}`);
      }
      const data = e.data instanceof Uint8Array ? e.data : new Uint8Array(e.data);
      return { path: p, data, sha256: sha256Hex(data) };
    });
    await this.closeAll();
    const base = await this.ensureActiveDir();
    let totalBytes = 0;
    for (const e of cleaned) {
      totalBytes += await this.writeAndVerifyInDir(base, e.path, e.data, e.sha256);
    }
    const manifest = await this.manifest();
    return { fileCount: cleaned.length, totalBytes, manifest };
  }

  async exportZip(): Promise<SaveZipExportResult> {
    await this.closeAll();
    const base = await this.ensureActiveDir();
    const files: ZipEntry[] = [];
    await this.collectAllFiles(base, "", files, this.activeGen === 0);
    const zipBytes = buildZipStore(files);
    let totalBytes = 0;
    const manifest: SaveManifestEntry[] = files
      .sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0))
      .map((f) => {
        totalBytes += f.data.byteLength;
        return { path: f.path, size: f.data.byteLength, sha256: sha256Hex(f.data) };
      });
    return { zipBytes, fileCount: files.length, totalBytes, manifest };
  }

  async importZip(zipBytes: Uint8Array, opts?: ZipParseOptions): Promise<SaveZipImportResult> {
    const parsed = parseZipStore(zipBytes, opts);
    if (parsed.length === 0) {
      throw new Error("Save backup ZIP contains no files");
    }
    const cleaned = parsed
      .map((e) => {
        const p = sanitizeZipPath(e.path).toLowerCase();
        if (isReservedInternalName(p.split("/")[0] || "")) {
          throw new Error(`Reserved internal staging path forbidden: ${e.path}`);
        }
        const data = e.data instanceof Uint8Array ? e.data : new Uint8Array(e.data);
        return { path: p, data, sha256: sha256Hex(data) };
      })
      .sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));

    await this.closeAll();
    await this.ensureActiveDir();

    const nextGen = this.activeGen + 1;
    const nextDirName = `${GEN_PREFIX}${nextGen}__`;
    const nextMarkerName = `${GEN_PREFIX}${nextGen}__.ok`;

    await this.root.removeEntry(nextMarkerName).catch(() => {});
    await this.root.removeEntry(nextDirName, { recursive: true }).catch(() => {});

    let nextDir: OpfsDirHandleLike;
    let totalBytes = 0;
    try {
      nextDir = await this.root.getDirectoryHandle(nextDirName, { create: true });
      for (const e of cleaned) {
        totalBytes += await this.writeAndVerifyInDir(nextDir, e.path, e.data, e.sha256);
      }
      const manifestDigest = sha256Hex(
        utf8Enc.encode(cleaned.map((e) => `${e.path}\t${e.data.byteLength}\t${e.sha256}\n`).join(""))
      );
      const markerBytes = utf8Enc.encode(`EHGEN1:${nextGen}:${cleaned.length}:${manifestDigest}\n`);
      await this.writeAndVerifyInDir(this.root, nextMarkerName, markerBytes, sha256Hex(markerBytes));
    } catch (err) {
      await this.root.removeEntry(nextMarkerName).catch(() => {});
      await this.root.removeEntry(nextDirName, { recursive: true }).catch(() => {});
      throw err;
    }

    this.activeGen = nextGen;
    this.activeDir = nextDir;
    this.activeResolved = true;

    const obsolete: string[] = [];
    for await (const [name] of this.root.entries()) {
      if (name !== nextDirName && name !== nextMarkerName) {
        obsolete.push(name);
      }
    }
    for (const name of obsolete) {
      await this.root.removeEntry(name, { recursive: true }).catch(() => {});
    }

    const manifest: SaveManifestEntry[] = cleaned.map((e) => ({
      path: e.path,
      size: e.data.byteLength,
      sha256: e.sha256,
    }));
    return { fileCount: cleaned.length, totalBytes, manifest };
  }
}
