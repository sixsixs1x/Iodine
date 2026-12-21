import { byteAt, remapXbox360Path, type BlockSource, type Xbox360Mount } from "./files";

export const DEFAULT_SECTOR_BYTES = 65536;
export const HARD_CACHE_CEILING_BYTES = 32 * 1024 * 1024;
export const DEFAULT_MAX_SINGLE_READ_BYTES = 4 * 1024 * 1024;

export interface SectorCacheStats {
  sectorBytes: number;
  maxCachedBytes: number;
  maxSingleReadBytes: number;
  heldBytes: number;
  peakHeldBytes: number;
  peakSingleReadBytes: number;
  hits: number;
  misses: number;
  evictions: number;
  bytesReadFromSource: number;
}

interface CacheEntry {
  data: Uint8Array;
  bytes: number;
}

export class GlobalSectorCache {
  readonly sectorBytes: number;
  readonly maxCachedBytes: number;
  readonly maxSingleReadBytes: number;
  readonly readaheadSectors: number;

  private cache = new Map<string, CacheEntry>();
  private inFlight = new Map<string, Promise<Uint8Array>>();
  private fileVersions = new Map<string, number>();
  private held = 0;
  private inFlightBytes = 0;
  private inFlightWaiters: Array<() => void> = [];
  private peakHeld = 0;
  private peakSingleRead = 0;
  hits = 0;
  misses = 0;
  evictions = 0;
  bytesReadFromSource = 0;

  constructor(
    opts: {
      sectorBytes?: number;
      maxCachedBytes?: number;
      maxSingleReadBytes?: number;
      readaheadSectors?: number;
    } = {}
  ) {
    this.sectorBytes = opts.sectorBytes ?? DEFAULT_SECTOR_BYTES;
    this.readaheadSectors = opts.readaheadSectors ?? 2;
    const requested = opts.maxCachedBytes ?? 16 * 1024 * 1024;
    if (!Number.isSafeInteger(this.sectorBytes) || this.sectorBytes <= 0) {
      throw new Error(`invalid sectorBytes ${this.sectorBytes}`);
    }
    if (!Number.isSafeInteger(this.readaheadSectors) || this.readaheadSectors < 0) {
      throw new Error(`invalid readaheadSectors ${this.readaheadSectors}`);
    }
    if (!Number.isSafeInteger(requested) || requested > HARD_CACHE_CEILING_BYTES) {
      throw new Error(`maxCachedBytes ${requested} exceeds hard ceiling ${HARD_CACHE_CEILING_BYTES}`);
    }
    const floor = (1 + this.readaheadSectors) * this.sectorBytes;
    if (requested < floor) {
      throw new Error(`maxCachedBytes ${requested} below minimum floor ${floor}`);
    }
    this.maxCachedBytes = requested;

    const maxAllowedSingleRead = Math.min(DEFAULT_MAX_SINGLE_READ_BYTES, requested);
    const reqReadCap = opts.maxSingleReadBytes ?? maxAllowedSingleRead;
    if (!Number.isSafeInteger(reqReadCap) || reqReadCap <= 0 || reqReadCap > maxAllowedSingleRead) {
      throw new Error(`invalid maxSingleReadBytes ${reqReadCap} (must be in [1, ${maxAllowedSingleRead}])`);
    }
    this.maxSingleReadBytes = reqReadCap;
  }

  get heldBytes(): number {
    return this.held + this.inFlightBytes;
  }

  get peakHeldBytes(): number {
    return this.peakHeld;
  }

  fileVersion(fileId: string): number {
    return this.fileVersions.get(fileId) ?? 0;
  }

  stats(): SectorCacheStats {
    return {
      sectorBytes: this.sectorBytes,
      maxCachedBytes: this.maxCachedBytes,
      maxSingleReadBytes: this.maxSingleReadBytes,
      heldBytes: this.held + this.inFlightBytes,
      peakHeldBytes: this.peakHeld,
      peakSingleReadBytes: this.peakSingleRead,
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
      bytesReadFromSource: this.bytesReadFromSource,
    };
  }

  clear(): void {
    this.cache.clear();
    this.inFlight.clear();
    this.fileVersions.clear();
    this.held = 0;
  }

  invalidateFile(fileId: string): number {
    const nextVer = (this.fileVersions.get(fileId) ?? 0) + 1;
    this.fileVersions.set(fileId, nextVer);
    const cachePrefix = `${fileId}#`;
    const inflightPrefix = `${fileId}@`;
    let removed = 0;
    for (const [k, entry] of this.cache.entries()) {
      if (k.startsWith(cachePrefix)) {
        this.cache.delete(k);
        this.held -= entry.bytes;
        removed++;
      }
    }
    for (const k of this.inFlight.keys()) {
      if (k.startsWith(inflightPrefix)) this.inFlight.delete(k);
    }
    return removed;
  }

  private evictToFit(additionalBytes: number): void {
    while (this.held + this.inFlightBytes + additionalBytes > this.maxCachedBytes && this.cache.size > 0) {
      const oldest = this.cache.keys().next();
      if (oldest.done) break;
      const e = this.cache.get(oldest.value);
      if (!e) break;
      this.cache.delete(oldest.value);
      this.held -= e.bytes;
      this.evictions++;
    }
  }

  private wakeInFlightWaiters(): void {
    while (this.inFlightWaiters.length > 0) {
      const w = this.inFlightWaiters.shift()!;
      w();
    }
  }

  private store(key: string, data: Uint8Array): void {
    const existing = this.cache.get(key);
    if (existing) {
      this.cache.delete(key);
      this.cache.set(key, existing);
      return;
    }
    this.evictToFit(data.length);
    if (this.held + this.inFlightBytes + data.length > this.maxCachedBytes) {
      return;
    }
    this.cache.set(key, { data, bytes: data.length });
    this.held += data.length;
    const total = this.held + this.inFlightBytes;
    if (total > this.peakHeld) this.peakHeld = total;
  }

  private fetchSectorOnce(
    fileId: string,
    version: number,
    source: BlockSource,
    sectorIndex: number
  ): Promise<Uint8Array> {
    const key = `${fileId}#${sectorIndex}`;
    const inflightKey = `${fileId}@${version}#${sectorIndex}`;
    const pending = this.inFlight.get(inflightKey);
    if (pending) return pending;

    const off = sectorIndex * this.sectorBytes;
    const len = Math.min(this.sectorBytes, source.size - off);
    const p = (async () => {
      while (this.inFlightBytes + len > this.maxCachedBytes) {
        await new Promise<void>((resolve) => this.inFlightWaiters.push(resolve));
      }
      this.evictToFit(len);
      this.inFlightBytes += len;
      const total = this.held + this.inFlightBytes;
      if (total > this.peakHeld) this.peakHeld = total;

      try {
        const data = await source.slice(off, len);
        this.bytesReadFromSource += data.length;
        this.inFlightBytes -= len;
        if ((this.fileVersions.get(fileId) ?? 0) === version) {
          this.store(key, data);
        }
        this.wakeInFlightWaiters();
        return data;
      } catch (err) {
        this.inFlightBytes -= len;
        this.wakeInFlightWaiters();
        throw err;
      }
    })().finally(() => {
      if (this.inFlight.get(inflightKey) === p) {
        this.inFlight.delete(inflightKey);
      }
    });
    this.inFlight.set(inflightKey, p);
    return p;
  }

  async readSector(
    fileId: string,
    source: BlockSource,
    sectorIndex: number,
    expectedVersion?: number
  ): Promise<Uint8Array> {
    const totalSectors = Math.ceil(source.size / this.sectorBytes);
    if (!Number.isSafeInteger(sectorIndex) || sectorIndex < 0 || sectorIndex >= totalSectors) {
      throw new Error(`sector ${sectorIndex} out of range [0, ${totalSectors})`);
    }
    const version = expectedVersion ?? this.fileVersion(fileId);
    const isCurrentVersion = (this.fileVersions.get(fileId) ?? 0) === version;
    const key = `${fileId}#${sectorIndex}`;
    if (isCurrentVersion) {
      const hit = this.cache.get(key);
      if (hit) {
        this.hits++;
        this.store(key, hit.data);
        return hit.data;
      }
    }
    this.misses++;
    const data = await this.fetchSectorOnce(fileId, version, source, sectorIndex);

    const last = Math.min(totalSectors - 1, sectorIndex + this.readaheadSectors);
    for (let i = sectorIndex + 1; i <= last; i++) {
      if ((this.fileVersions.get(fileId) ?? 0) !== version) break;
      const raKey = `${fileId}#${i}`;
      if (!this.cache.has(raKey)) {
        await this.fetchSectorOnce(fileId, version, source, i);
      }
    }
    return data;
  }

  async preadInto(
    fileId: string,
    source: BlockSource,
    offset: number,
    dest: Uint8Array,
    length = dest.byteLength
  ): Promise<number> {
    if (
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(length) ||
      offset < 0 ||
      length < 0 ||
      length > dest.byteLength ||
      offset + length > source.size
    ) {
      throw new Error(`pread out of range: ${fileId} offset=${offset} length=${length} size=${source.size}`);
    }
    if (length > this.maxSingleReadBytes) {
      throw new RangeError(
        `pread length ${length} exceeds maxSingleReadBytes ${this.maxSingleReadBytes}; stream in bounded chunks`
      );
    }
    if (length > this.peakSingleRead) this.peakSingleRead = length;

    const version = this.fileVersion(fileId);
    let done = 0;
    while (done < length) {
      const abs = offset + done;
      const sector = Math.floor(abs / this.sectorBytes);
      const inside = abs - sector * this.sectorBytes;
      const chunk = await this.readSector(fileId, source, sector, version);
      const n = Math.min(chunk.length - inside, length - done);
      dest.set(chunk.subarray(inside, inside + n), done);
      done += n;
    }
    return done;
  }

  async pread(fileId: string, source: BlockSource, offset: number, length: number): Promise<Uint8Array> {
    if (!Number.isSafeInteger(length) || length < 0) {
      throw new Error(`invalid pread length ${length}`);
    }
    if (length > this.maxSingleReadBytes) {
      throw new RangeError(
        `pread length ${length} exceeds maxSingleReadBytes ${this.maxSingleReadBytes}; stream in bounded chunks`
      );
    }
    const out = new Uint8Array(length);
    await this.preadInto(fileId, source, offset, out, length);
    return out;
  }
}

export interface VfsStat {
  path: string;
  mount: Xbox360Mount;
  resolvedMount: Xbox360Mount;
  isDirectory: boolean;
  size: number;
}

export interface VfsDirEntry {
  name: string;
  isDirectory: boolean;
  size: number;
  resolvedMount: Xbox360Mount;
}

export interface ZipManifestInfo {
  container: string;
  dirSize: number;
  entryCount: number;
}

export interface ZipCd0x1123Entry {
  name: string;
  compressionMethod: number;
  compressedSize: number;
  uncompressedSize: number;
  localHeaderOffset: number;
  payloadOffset0x1123: number;
  extraFieldIds: number[];
}

export const ZIP_EXTRA_FIELD_ABS_OFFSET = 0x1123;
export const ZIP_METHOD_XMEM_LZX = 21;

export function matchWildcard(name: string, pattern = "*"): boolean {
  const s = name.toLowerCase();
  const p = pattern.toLowerCase();
  let si = 0;
  let pi = 0;
  let star = -1;
  let match = 0;
  while (si < s.length) {
    if (pi < p.length && (p[pi] === "?" || p[pi] === s[si])) {
      si++;
      pi++;
    } else if (pi < p.length && p[pi] === "*") {
      star = pi++;
      match = si;
    } else if (star !== -1) {
      pi = star + 1;
      si = ++match;
    } else {
      return false;
    }
  }
  while (pi < p.length && p[pi] === "*") pi++;
  return pi === p.length;
}

export function parseZipManifestXml(xml: string): ZipManifestInfo[] {
  const infos: ZipManifestInfo[] = [];
  const tagRe = /<zip\b([^>]*?)\/?>/gi;
  let m: RegExpExecArray | null;
  while ((m = tagRe.exec(xml)) !== null) {
    const attrs = m[1];
    const getAttr = (k: string): string | null => {
      const am = new RegExp(`\\b${k}\\s*=\\s*"([^"]*)"`, "i").exec(attrs);
      return am ? am[1] : null;
    };
    const container = getAttr("name");
    const dirSizeStr = getAttr("dirsize");
    const entriesStr = getAttr("entries") ?? "0";
    if (!container || dirSizeStr === null) continue;
    const dirSize =
      dirSizeStr.startsWith("0x") || dirSizeStr.startsWith("0X")
        ? parseInt(dirSizeStr, 16)
        : Number(dirSizeStr);
    const entryCount = Number(entriesStr);
    if (!Number.isSafeInteger(dirSize) || dirSize <= 0) {
      throw new Error(`invalid zipmanifest dirsize for ${container}: ${dirSizeStr}`);
    }
    infos.push({
      container: container.replace(/\\/g, "/").replace(/^\/+/, "").toLowerCase(),
      dirSize,
      entryCount: Number.isFinite(entryCount) ? entryCount : 0,
    });
  }
  return infos;
}

export function parseZipCentralDirectory0x1123(cdBytes: Uint8Array): ZipCd0x1123Entry[] {
  const dv = new DataView(cdBytes.buffer, cdBytes.byteOffset, cdBytes.byteLength);
  const dec = new TextDecoder();
  const entries: ZipCd0x1123Entry[] = [];
  let pos = 0;

  while (pos + 46 <= cdBytes.byteLength) {
    const sig = dv.getUint32(pos, true);
    if (sig !== 0x02014b50) {
      throw new Error(`Invalid ZIP central directory signature at +${pos}: 0x${sig.toString(16)}`);
    }
    const compressionMethod = dv.getUint16(pos + 10, true);
    const compressedSize = dv.getUint32(pos + 20, true);
    const uncompressedSize = dv.getUint32(pos + 24, true);
    const nameLen = dv.getUint16(pos + 28, true);
    const extraLen = dv.getUint16(pos + 30, true);
    const commentLen = dv.getUint16(pos + 32, true);
    const localHeaderOffset = dv.getUint32(pos + 42, true);

    const recordEnd = pos + 46 + nameLen + extraLen + commentLen;
    if (recordEnd > cdBytes.byteLength) {
      throw new Error(`Truncated ZIP central directory record at +${pos}`);
    }
    const name = dec
      .decode(cdBytes.subarray(pos + 46, pos + 46 + nameLen))
      .replace(/\\/g, "/")
      .replace(/^\/+/, "")
      .toLowerCase();

    let extraPos = pos + 46 + nameLen;
    const extraEnd = extraPos + extraLen;
    let payloadOffset0x1123 = -1;
    const extraFieldIds: number[] = [];
    while (extraPos + 4 <= extraEnd) {
      const id = dv.getUint16(extraPos, true);
      const len = dv.getUint16(extraPos + 2, true);
      const dataStart = extraPos + 4;
      if (dataStart + len > extraEnd) {
        throw new Error(`Truncated ZIP extra field 0x${id.toString(16)} in ${name}`);
      }
      extraFieldIds.push(id);
      if (id === ZIP_EXTRA_FIELD_ABS_OFFSET) {
        if (len !== 4) {
          throw new Error(`Invalid 0x1123 extra field length ${len} in ${name} (expected 4)`);
        }
        payloadOffset0x1123 = dv.getUint32(dataStart, true);
      }
      extraPos = dataStart + len;
    }
    if (payloadOffset0x1123 < 0) {
      throw new Error(`Missing required 0x1123 extra field in ZIP member ${name}`);
    }

    entries.push({
      name,
      compressionMethod,
      compressedSize,
      uncompressedSize,
      localHeaderOffset,
      payloadOffset0x1123,
      extraFieldIds,
    });
    pos = recordEnd;
  }

  if (pos !== cdBytes.byteLength) {
    throw new Error(`Trailing unparsed bytes in ZIP central directory: ${cdBytes.byteLength - pos}`);
  }
  return entries;
}

export function memoryBlockSource(bytes: Uint8Array): BlockSource {
  return {
    size: bytes.byteLength,
    async slice(offset: number, length: number): Promise<Uint8Array> {
      return bytes.slice(offset, offset + length);
    },
  };
}

export interface OverlayPatch {
  offset: number;
  bytes: Uint8Array;
}

export class SyntheticRangeSource implements BlockSource {
  readonly size: number;
  private readonly patches: OverlayPatch[];
  private readonly salt: number;

  constructor(size: number, patches: OverlayPatch[] = [], salt = 0) {
    if (!Number.isSafeInteger(size) || size < 0) {
      throw new Error(`invalid synthetic source size ${size}`);
    }
    this.size = size;
    this.salt = salt >>> 0;
    this.patches = patches.map((p) => ({ offset: p.offset, bytes: p.bytes }));
  }

  expectedByteAt(absOffset: number): number {
    for (let i = this.patches.length - 1; i >= 0; i--) {
      const p = this.patches[i];
      if (absOffset >= p.offset && absOffset < p.offset + p.bytes.length) {
        return p.bytes[absOffset - p.offset];
      }
    }
    return byteAt(absOffset + this.salt);
  }

  async slice(offset: number, length: number): Promise<Uint8Array> {
    if (
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(length) ||
      offset < 0 ||
      length < 0 ||
      offset + length > this.size
    ) {
      throw new Error(`synthetic slice out of range ${offset}+${length} > ${this.size}`);
    }
    const out = new Uint8Array(length);
    for (let i = 0; i < length; i++) {
      out[i] = byteAt(offset + i + this.salt);
    }
    for (const p of this.patches) {
      const start = Math.max(offset, p.offset);
      const end = Math.min(offset + length, p.offset + p.bytes.length);
      if (start < end) {
        out.set(p.bytes.subarray(start - p.offset, end - p.offset), start - offset);
      }
    }
    return out;
  }
}

export interface StreamingVfsOptions {
  enableZipExtraField0x1123?: boolean;
}

export class StreamingVfs {
  readonly cache: GlobalSectorCache;
  readonly enableZipExtraField0x1123: boolean;
  private readonly files: Record<Xbox360Mount, Map<string, BlockSource>> = {
    game: new Map(),
    update: new Map(),
    cache: new Map(),
  };

  constructor(cache?: GlobalSectorCache, opts: StreamingVfsOptions = {}) {
    this.cache = cache ?? new GlobalSectorCache({ maxCachedBytes: 16 * 1024 * 1024 });
    this.enableZipExtraField0x1123 = opts.enableZipExtraField0x1123 ?? false;
  }

  registerFile(mount: Xbox360Mount, relPath: string, source: BlockSource): void {
    const norm = relPath.replace(/[\\/]+/g, "/").replace(/^\/+|\/+$/g, "").toLowerCase();
    if (!norm || norm.split("/").some((s) => s === "." || s === "..")) {
      throw new Error(`invalid VFS path: ${relPath}`);
    }
    this.cache.invalidateFile(`${mount}:${norm}`);
    if (mount === "update") {
      this.cache.invalidateFile(`game:${norm}`);
    }
    this.files[mount].set(norm, source);
  }

  private resolve(guestPath: string): {
    mount: Xbox360Mount;
    resolvedMount: Xbox360Mount;
    relPath: string;
    source: BlockSource | null;
  } {
    const remapped = remapXbox360Path(guestPath);
    if (!remapped) {
      throw new Error(`invalid Xbox 360 guest path: ${guestPath}`);
    }
    const { mount, path: relPath } = remapped;
    if (mount === "game" && this.files.update.has(relPath)) {
      return {
        mount,
        resolvedMount: "update",
        relPath,
        source: this.files.update.get(relPath)!,
      };
    }
    if (this.files[mount].has(relPath)) {
      return {
        mount,
        resolvedMount: mount,
        relPath,
        source: this.files[mount].get(relPath)!,
      };
    }
    return { mount, resolvedMount: mount, relPath, source: null };
  }

  private isDirectoryPath(mount: Xbox360Mount, relPath: string): boolean {
    const prefix = relPath === "" ? "" : relPath + "/";
    const maps = mount === "game" ? [this.files.update, this.files.game] : [this.files[mount]];
    for (const m of maps) {
      for (const k of m.keys()) {
        if (prefix === "" || k.startsWith(prefix)) return true;
      }
    }
    return false;
  }

  stat(guestPath: string): VfsStat | null {
    const r = this.resolve(guestPath);
    if (r.source) {
      return {
        path: r.relPath,
        mount: r.mount,
        resolvedMount: r.resolvedMount,
        isDirectory: false,
        size: r.source.size,
      };
    }
    if (this.isDirectoryPath(r.mount, r.relPath)) {
      return {
        path: r.relPath,
        mount: r.mount,
        resolvedMount: r.mount,
        isDirectory: true,
        size: 0,
      };
    }
    return null;
  }

  readdir(guestDir: string, wildcard?: string): VfsDirEntry[] {
    let dirPath = guestDir;
    let pattern = wildcard ?? "*";
    if (!wildcard && /[*?]/.test(guestDir)) {
      const idx = Math.max(guestDir.lastIndexOf("\\"), guestDir.lastIndexOf("/"));
      if (idx >= 0) {
        dirPath = guestDir.slice(0, idx + 1);
        pattern = guestDir.slice(idx + 1) || "*";
      }
    }
    const remapped = remapXbox360Path(dirPath);
    if (!remapped) {
      throw new Error(`invalid Xbox 360 directory path: ${guestDir}`);
    }
    const { mount, path: relDir } = remapped;
    const prefix = relDir === "" ? "" : relDir + "/";
    const seen = new Map<string, VfsDirEntry>();

    const layers: Array<{ m: Xbox360Mount; map: Map<string, BlockSource> }> =
      mount === "game"
        ? [
            { m: "update", map: this.files.update },
            { m: "game", map: this.files.game },
          ]
        : [{ m: mount, map: this.files[mount] }];

    for (const layer of layers) {
      for (const [k, src] of layer.map.entries()) {
        if (!k.startsWith(prefix)) continue;
        const rest = k.slice(prefix.length);
        if (!rest) continue;
        const slash = rest.indexOf("/");
        if (slash < 0) {
          if (!seen.has(rest) && matchWildcard(rest, pattern)) {
            seen.set(rest, { name: rest, isDirectory: false, size: src.size, resolvedMount: layer.m });
          }
        } else {
          const sub = rest.slice(0, slash);
          if (!seen.has(sub) && matchWildcard(sub, pattern)) {
            seen.set(sub, { name: sub, isDirectory: true, size: 0, resolvedMount: layer.m });
          }
        }
      }
    }

    return Array.from(seen.values()).sort((a, b) => a.name.localeCompare(b.name));
  }

  async pread(guestPath: string, offset: number, length: number): Promise<Uint8Array> {
    const r = this.resolve(guestPath);
    if (!r.source) throw new Error(`ENOENT: ${guestPath}`);
    return this.cache.pread(`${r.resolvedMount}:${r.relPath}`, r.source, offset, length);
  }

  async preadInto(guestPath: string, offset: number, dest: Uint8Array, length = dest.byteLength): Promise<number> {
    const r = this.resolve(guestPath);
    if (!r.source) throw new Error(`ENOENT: ${guestPath}`);
    return this.cache.preadInto(`${r.resolvedMount}:${r.relPath}`, r.source, offset, dest, length);
  }

  async inspectZipEocd(binZipGuestPath: string): Promise<{
    validSignature: boolean;
    reportedDirSize: number;
    reportedDirOffset: number;
  }> {
    const st = this.stat(binZipGuestPath);
    if (!st || st.isDirectory || st.size < 22) {
      throw new Error(`cannot inspect EOCD on ${binZipGuestPath}`);
    }
    const eocd = await this.pread(binZipGuestPath, st.size - 22, 22);
    const dv = new DataView(eocd.buffer, eocd.byteOffset, eocd.byteLength);
    return {
      validSignature: dv.getUint32(0, true) === 0x06054b50,
      reportedDirSize: dv.getUint32(12, true),
      reportedDirOffset: dv.getUint32(16, true),
    };
  }

  async readZipCentralDirectory0x1123(
    binZipGuestPath: string,
    authoritativeDirSize: number,
    chunkBytes = 256 * 1024
  ): Promise<ZipCd0x1123Entry[]> {
    if (!this.enableZipExtraField0x1123) {
      throw new Error("ZIP 0x1123 central-directory reader is disabled in VFS configuration");
    }
    const st = this.stat(binZipGuestPath);
    if (!st || st.isDirectory || !Number.isSafeInteger(authoritativeDirSize) || authoritativeDirSize < 0 || st.size < 22 + authoritativeDirSize) {
      throw new Error(`invalid central directory size ${authoritativeDirSize} for ${binZipGuestPath}`);
    }
    if (authoritativeDirSize === 0) return [];
    const step = Math.min(Math.max(4096, chunkBytes), this.cache.maxSingleReadBytes);
    const cdStart = st.size - 22 - authoritativeDirSize;
    const cdEnd = st.size - 22;
    const scratch = new Uint8Array(step);
    const entries: ZipCd0x1123Entry[] = [];
    let carry = new Uint8Array(0);
    let cursor = cdStart;

    while (cursor < cdEnd) {
      const toRead = Math.min(step, cdEnd - cursor);
      const got = await this.preadInto(binZipGuestPath, cursor, scratch, toRead);
      if (got !== toRead) {
        throw new Error(`short read while streaming ZIP central directory at ${cursor}`);
      }
      cursor += got;

      let buf: Uint8Array;
      if (carry.byteLength > 0) {
        buf = new Uint8Array(carry.byteLength + got);
        buf.set(carry, 0);
        buf.set(scratch.subarray(0, got), carry.byteLength);
      } else {
        buf = scratch.subarray(0, got);
      }

      const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
      let consumed = 0;
      while (consumed + 46 <= buf.byteLength) {
        if (dv.getUint32(consumed, true) !== 0x02014b50) {
          throw new Error(
            `Invalid ZIP central directory signature at +${cursor - cdStart - buf.byteLength + consumed}: 0x${dv.getUint32(consumed, true).toString(16)}`
          );
        }
        const nameLen = dv.getUint16(consumed + 28, true);
        const extraLen = dv.getUint16(consumed + 30, true);
        const commentLen = dv.getUint16(consumed + 32, true);
        const recLen = 46 + nameLen + extraLen + commentLen;
        if (consumed + recLen > buf.byteLength) break;
        consumed += recLen;
      }

      if (consumed > 0) {
        const parsed = parseZipCentralDirectory0x1123(buf.subarray(0, consumed));
        for (let i = 0; i < parsed.length; i++) entries.push(parsed[i]);
      }

      const rem = buf.byteLength - consumed;
      if (rem > 0) {
        carry = buf.slice(consumed);
      } else {
        carry = new Uint8Array(0);
      }
    }

    if (carry.byteLength > 0) {
      throw new Error(`Truncated trailing ${carry.byteLength} bytes in ZIP central directory`);
    }
    return entries;
  }

  async readZip0x1123PayloadInto(
    binZipGuestPath: string,
    entry: ZipCd0x1123Entry,
    dest: Uint8Array,
    relOffset = 0,
    length = entry.compressedSize - relOffset
  ): Promise<number> {
    if (
      !Number.isSafeInteger(relOffset) ||
      !Number.isSafeInteger(length) ||
      relOffset < 0 ||
      length < 0 ||
      relOffset + length > entry.compressedSize
    ) {
      throw new Error(
        `zip 0x1123 payload read out of range: ${entry.name} ${relOffset}+${length} > ${entry.compressedSize}`
      );
    }
    return this.preadInto(binZipGuestPath, entry.payloadOffset0x1123 + relOffset, dest, length);
  }
}

export const DISC_8GB_BYTES = 8 * 1024 * 1024 * 1024;
export const BIN_ZIP_3GB_BYTES = 3 * 1024 * 1024 * 1024;
export const ZIP_EOCD_CORRUPT_DIRSIZE = 0x00123456;

export interface SyntheticFixture {
  vfs: StreamingVfs;
  discSource: SyntheticRangeSource;
  binZipSource: SyntheticRangeSource;
  expectedCdSize: number;
  expectedMemberCount: number;
}

function buildCentralDirectoryRecord(opts: {
  name: string;
  compressionMethod: number;
  compressedSize: number;
  uncompressedSize: number;
  localHeaderOffset: number;
  payloadOffset0x1123: number;
  prefixExtraField?: { id: number; data: Uint8Array };
}): Uint8Array {
  const enc = new TextEncoder();
  const nameBytes = enc.encode(opts.name);
  const extraParts: Uint8Array[] = [];
  if (opts.prefixExtraField) {
    const p = new Uint8Array(4 + opts.prefixExtraField.data.length);
    const pdv = new DataView(p.buffer);
    pdv.setUint16(0, opts.prefixExtraField.id, true);
    pdv.setUint16(2, opts.prefixExtraField.data.length, true);
    p.set(opts.prefixExtraField.data, 4);
    extraParts.push(p);
  }
  const ex1123 = new Uint8Array(8);
  const edv = new DataView(ex1123.buffer);
  edv.setUint16(0, ZIP_EXTRA_FIELD_ABS_OFFSET, true);
  edv.setUint16(2, 4, true);
  edv.setUint32(4, opts.payloadOffset0x1123 >>> 0, true);
  extraParts.push(ex1123);

  const extraLen = extraParts.reduce((s, a) => s + a.length, 0);
  const rec = new Uint8Array(46 + nameBytes.length + extraLen);
  const dv = new DataView(rec.buffer);
  dv.setUint32(0, 0x02014b50, true);
  dv.setUint16(4, 20, true);
  dv.setUint16(6, 20, true);
  dv.setUint16(8, 0, true);
  dv.setUint16(10, opts.compressionMethod, true);
  dv.setUint32(20, opts.compressedSize >>> 0, true);
  dv.setUint32(24, opts.uncompressedSize >>> 0, true);
  dv.setUint16(28, nameBytes.length, true);
  dv.setUint16(30, extraLen, true);
  dv.setUint16(32, 0, true);
  dv.setUint32(42, opts.localHeaderOffset >>> 0, true);
  rec.set(nameBytes, 46);
  let off = 46 + nameBytes.length;
  for (const part of extraParts) {
    rec.set(part, off);
    off += part.length;
  }
  return rec;
}

function makeEocdBytes(entryCount: number, reportedDirSize: number, reportedDirOffset: number): Uint8Array {
  const buf = new Uint8Array(22);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, 0x06054b50, true);
  dv.setUint16(8, entryCount, true);
  dv.setUint16(10, entryCount, true);
  dv.setUint32(12, reportedDirSize >>> 0, true);
  dv.setUint32(16, reportedDirOffset >>> 0, true);
  return buf;
}

export function createSyntheticFixture(maxCachedBytes = 16 * 1024 * 1024): SyntheticFixture {
  const cache = new GlobalSectorCache({
    sectorBytes: DEFAULT_SECTOR_BYTES,
    maxCachedBytes,
    readaheadSectors: 2,
  });
  const vfs = new StreamingVfs(cache, { enableZipExtraField0x1123: true });
  const discSource = new SyntheticRangeSource(DISC_8GB_BYTES, [], 0);

  const memberSpecs = [
    {
      name: "tracks/sector_01.bin",
      localHeaderOffset: 0x0003ff80,
      payloadOffset0x1123: 0x00040000,
      compressedSize: 131072,
      uncompressedSize: 262144,
    },
    {
      name: "tracks/sector_02.bin",
      localHeaderOffset: 0x4003ff80,
      payloadOffset0x1123: 0x40040000,
      compressedSize: 196608,
      uncompressedSize: 393216,
      prefixExtraField: { id: 0x5455, data: Uint8Array.from([1, 2, 3, 4, 5]) },
    },
    {
      name: "tracks/sector_03.bin",
      localHeaderOffset: 0x8003ff80,
      payloadOffset0x1123: 0x80040000,
      compressedSize: 262144,
      uncompressedSize: 524288,
    },
    {
      name: "tracks/sector_04.bin",
      localHeaderOffset: 0xb003ff80,
      payloadOffset0x1123: 0xb0040000,
      compressedSize: 131072,
      uncompressedSize: 262144,
    },
  ];

  const cdRecords = memberSpecs.map((m) =>
    buildCentralDirectoryRecord({
      name: m.name,
      compressionMethod: ZIP_METHOD_XMEM_LZX,
      compressedSize: m.compressedSize,
      uncompressedSize: m.uncompressedSize,
      localHeaderOffset: m.localHeaderOffset,
      payloadOffset0x1123: m.payloadOffset0x1123,
      prefixExtraField: m.prefixExtraField,
    })
  );
  const expectedCdSize = cdRecords.reduce((s, r) => s + r.length, 0);
  const cdBytes = new Uint8Array(expectedCdSize);
  let cdCursor = 0;
  for (const r of cdRecords) {
    cdBytes.set(r, cdCursor);
    cdCursor += r.length;
  }
  const cdOffset = BIN_ZIP_3GB_BYTES - 22 - expectedCdSize;

  const patches: OverlayPatch[] = memberSpecs.map((m, idx) => {
    const hdr = new Uint8Array(16);
    hdr[0] = 0x45;
    hdr[1] = 0x48;
    hdr[2] = 0x21;
    hdr[3] = idx;
    hdr[4] = (m.payloadOffset0x1123 >>> 24) & 0xff;
    hdr[5] = (m.payloadOffset0x1123 >>> 16) & 0xff;
    hdr[6] = (m.payloadOffset0x1123 >>> 8) & 0xff;
    hdr[7] = m.payloadOffset0x1123 & 0xff;
    for (let j = 8; j < 16; j++) hdr[j] = (idx * 37 + j * 13) & 0xff;
    return { offset: m.payloadOffset0x1123, bytes: hdr };
  });
  patches.push({ offset: cdOffset, bytes: cdBytes });
  patches.push({
    offset: BIN_ZIP_3GB_BYTES - 22,
    bytes: makeEocdBytes(memberSpecs.length, ZIP_EOCD_CORRUPT_DIRSIZE, cdOffset),
  });
  const binZipSource = new SyntheticRangeSource(BIN_ZIP_3GB_BYTES, patches, 0x20000000);

  const manifestXml =
    `<?xml version="1.0" encoding="utf-8"?>\n<zipmanifest>\n` +
    `  <zip name="media\\tracks\\bin.zip" dirsize="${expectedCdSize}" entries="${memberSpecs.length}"/>\n` +
    `</zipmanifest>\n`;

  const enc = new TextEncoder();
  const baseCacheXml = enc.encode(
    `<FilesToCache version="base"><entry>media\\tracks\\bin.zip</entry></FilesToCache>\n`
  );
  const updateCacheXml = enc.encode(
    `<FilesToCache version="tu-overlay"><entry>media\\tracks\\bin.zip</entry><entry>media\\db\\synth_db.xml</entry></FilesToCache>\n`
  );

  vfs.registerFile("game", "synth_disc_8gb.iso", discSource);
  vfs.registerFile("game", "media/tracks/bin.zip", binZipSource);
  vfs.registerFile("game", "media/zipmanifest.xml", memoryBlockSource(enc.encode(manifestXml)));
  vfs.registerFile("game", "media/FilesToCache.xml", memoryBlockSource(baseCacheXml));
  vfs.registerFile("game", "media/db/synth_db.xml", memoryBlockSource(enc.encode("<db synth='1'/>\n")));
  vfs.registerFile("game", "media/cars/car_01.bin", new SyntheticRangeSource(262144, [], 101));
  vfs.registerFile("game", "media/cars/car_02.bin", new SyntheticRangeSource(262144, [], 202));
  vfs.registerFile("game", "media/cars/car_10.bin", new SyntheticRangeSource(262144, [], 303));
  vfs.registerFile("game", "media/tracks/track_01.bin", new SyntheticRangeSource(524288, [], 404));
  vfs.registerFile("game", "media/tracks/track_02.bin", new SyntheticRangeSource(524288, [], 505));
  vfs.registerFile("update", "media/FilesToCache.xml", memoryBlockSource(updateCacheXml));

  return {
    vfs,
    discSource,
    binZipSource,
    expectedCdSize,
    expectedMemberCount: memberSpecs.length,
  };
}

export interface StressProgress {
  completedOps: number;
  totalOps: number;
  bytesVerified: number;
  heldBytes: number;
  peakHeldBytes: number;
  evictions: number;
}

export interface StressResult {
  pass: boolean;
  discSizeBytes: number;
  binZipSizeBytes: number;
  seeksCompleted: number;
  bytesVerified: number;
  byteMismatches: number;
  eocdSignatureOk: boolean;
  eocdMismatchDetected: boolean;
  zip0x1123MembersVerified: number;
  wildcardChecksOk: boolean;
  statExactSizesOk: boolean;
  updateOverlayOk: boolean;
  cacheStats: SectorCacheStats;
  scratchBufferBytes: number;
  stressDigest: number;
  heldSeriesBytes: number[];
  elapsedMs: number;
}

export async function runStreamingStress(
  fixture: SyntheticFixture,
  opts: {
    discSeekCount?: number;
    onProgress?: (p: StressProgress) => void;
  } = {}
): Promise<StressResult> {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const { vfs, discSource, binZipSource } = fixture;
  const discSeekCount = opts.discSeekCount ?? 180;
  const scratch = new Uint8Array(327680);

  const stDisc = vfs.stat("game:\\synth_disc_8gb.iso");
  const stDiscD = vfs.stat("d:\\synth_disc_8gb.iso");
  const stBinZip = vfs.stat("game:\\media\\tracks\\bin.zip");
  const stCacheXml = vfs.stat("game:\\media\\FilesToCache.xml");
  const stBaseXml = vfs.stat("update:\\media\\FilesToCache.xml");
  const statExactSizesOk = Boolean(
    stDisc &&
      !stDisc.isDirectory &&
      stDisc.size === DISC_8GB_BYTES &&
      stDiscD &&
      stDiscD.size === DISC_8GB_BYTES &&
      stBinZip &&
      !stBinZip.isDirectory &&
      stBinZip.size === BIN_ZIP_3GB_BYTES
  );
  const cacheXmlBytes = await vfs.pread("game:\\media\\FilesToCache.xml", 0, stCacheXml?.size ?? 0);
  const cacheXmlText = new TextDecoder().decode(cacheXmlBytes);
  const updateOverlayOk = Boolean(
    stCacheXml &&
      stBaseXml &&
      stCacheXml.resolvedMount === "update" &&
      stCacheXml.size === stBaseXml.size &&
      cacheXmlText.includes('version="tu-overlay"')
  );

  const xmlEntries = vfs.readdir("game:\\media\\*.xml");
  const car0Entries = vfs.readdir("d:\\media\\cars", "car_0?.bin");
  const allCars = vfs.readdir("game:\\media\\cars\\*.bin");
  const trackEntries = vfs.readdir("game:\\media\\tracks", "track_*.bin");
  const mediaRoot = vfs.readdir("game:\\media");
  const wildcardChecksOk =
    JSON.stringify(xmlEntries.map((e) => e.name)) === JSON.stringify(["filestocache.xml", "zipmanifest.xml"]) &&
    xmlEntries[0].resolvedMount === "update" &&
    JSON.stringify(car0Entries.map((e) => e.name)) === JSON.stringify(["car_01.bin", "car_02.bin"]) &&
    JSON.stringify(allCars.map((e) => e.name)) === JSON.stringify(["car_01.bin", "car_02.bin", "car_10.bin"]) &&
    JSON.stringify(trackEntries.map((e) => e.name)) === JSON.stringify(["track_01.bin", "track_02.bin"]) &&
    mediaRoot.some((e) => e.name === "tracks" && e.isDirectory);

  const stManifest = vfs.stat("game:\\media\\zipmanifest.xml");
  const manifestBytes = await vfs.pread("game:\\media\\zipmanifest.xml", 0, stManifest?.size ?? 0);
  const manifestInfos = parseZipManifestXml(new TextDecoder().decode(manifestBytes));
  const binZipInfo = manifestInfos.find((m) => m.container === "media/tracks/bin.zip");
  if (!binZipInfo) throw new Error("zipmanifest.xml missing media/tracks/bin.zip");

  const eocd = await vfs.inspectZipEocd("game:\\media\\tracks\\bin.zip");
  const eocdSignatureOk = eocd.validSignature;
  const eocdMismatchDetected =
    eocd.reportedDirSize === ZIP_EOCD_CORRUPT_DIRSIZE &&
    eocd.reportedDirSize !== binZipInfo.dirSize;

  const cdEntries = await vfs.readZipCentralDirectory0x1123(
    "game:\\media\\tracks\\bin.zip",
    binZipInfo.dirSize
  );

  let bytesVerified = 0;
  let byteMismatches = 0;
  let digest = 0x811c9dc5;
  let zip0x1123MembersVerified = 0;
  const heldSeriesBytes: number[] = [];
  const totalOps = cdEntries.length + discSeekCount;
  let completedOps = 0;

  for (let idx = 0; idx < cdEntries.length; idx++) {
    const entry = cdEntries[idx];
    const readLen = await vfs.readZip0x1123PayloadInto("game:\\media\\tracks\\bin.zip", entry, scratch);
    let ok =
      readLen === entry.compressedSize &&
      entry.compressionMethod === ZIP_METHOD_XMEM_LZX &&
      entry.payloadOffset0x1123 !== entry.localHeaderOffset &&
      entry.extraFieldIds.includes(ZIP_EXTRA_FIELD_ABS_OFFSET) &&
      scratch[0] === 0x45 &&
      scratch[1] === 0x48 &&
      scratch[2] === 0x21 &&
      scratch[3] === idx;
    for (let i = 0; i < readLen; i++) {
      const b = scratch[i];
      digest = Math.imul(digest ^ b, 0x01000193) >>> 0;
      if (b !== binZipSource.expectedByteAt(entry.payloadOffset0x1123 + i)) {
        byteMismatches++;
        ok = false;
      }
    }
    if (ok) zip0x1123MembersVerified++;
    bytesVerified += readLen;
    completedOps++;
    heldSeriesBytes.push(vfs.cache.heldBytes);
  }

  const fixedSeeks: Array<[number, number]> = [
    [0, 65536],
    [0x1123, 131072],
    [0x7fff0000, 131072],
    [0xc0001123, 262144],
    [0x100000000 - 4096, 131072],
    [0x180001123, 262144],
    [DISC_8GB_BYTES - 131072, 131072],
  ];

  let seed = 0x51a7c3d1;
  const nextRand = (): number => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return seed >>> 0;
  };

  for (let i = 0; i < discSeekCount; i++) {
    let offset: number;
    let length: number;
    if (i < fixedSeeks.length) {
      [offset, length] = fixedSeeks[i];
    } else {
      const hiBit = nextRand() & 1;
      const lo = nextRand();
      const rawOff = hiBit * 0x100000000 + lo;
      const maxOff = DISC_8GB_BYTES - 327680;
      offset = rawOff % maxOff;
      length = 262144 + ((nextRand() & 0xf) * 4096);
    }

    const readLen = await vfs.preadInto("game:\\synth_disc_8gb.iso", offset, scratch, length);
    if (readLen !== length) {
      byteMismatches++;
    } else {
      for (let j = 0; j < length; j++) {
        const b = scratch[j];
        digest = Math.imul(digest ^ b, 0x01000193) >>> 0;
        if (b !== discSource.expectedByteAt(offset + j)) {
          byteMismatches++;
        }
      }
    }
    bytesVerified += readLen;
    completedOps++;
    heldSeriesBytes.push(vfs.cache.heldBytes);

    if (opts.onProgress && (completedOps % 6 === 0 || completedOps === totalOps)) {
      opts.onProgress({
        completedOps,
        totalOps,
        bytesVerified,
        heldBytes: vfs.cache.heldBytes,
        peakHeldBytes: vfs.cache.peakHeldBytes,
        evictions: vfs.cache.evictions,
      });
    }
  }

  const cacheStats = vfs.cache.stats();
  const elapsedMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
  const pass =
    statExactSizesOk &&
    updateOverlayOk &&
    wildcardChecksOk &&
    eocdSignatureOk &&
    eocdMismatchDetected &&
    cdEntries.length === fixture.expectedMemberCount &&
    zip0x1123MembersVerified === fixture.expectedMemberCount &&
    byteMismatches === 0 &&
    bytesVerified >= 48 * 1024 * 1024 &&
    cacheStats.peakHeldBytes + scratch.byteLength <= HARD_CACHE_CEILING_BYTES &&
    cacheStats.peakHeldBytes <= cacheStats.maxCachedBytes &&
    cacheStats.evictions > 0;

  return {
    pass,
    discSizeBytes: DISC_8GB_BYTES,
    binZipSizeBytes: BIN_ZIP_3GB_BYTES,
    seeksCompleted: completedOps,
    bytesVerified,
    byteMismatches,
    eocdSignatureOk,
    eocdMismatchDetected,
    zip0x1123MembersVerified,
    wildcardChecksOk,
    statExactSizesOk,
    updateOverlayOk,
    cacheStats,
    scratchBufferBytes: scratch.byteLength,
    stressDigest: digest >>> 0,
    heldSeriesBytes,
    elapsedMs,
  };
}
