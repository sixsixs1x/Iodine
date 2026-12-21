export interface BlockSource {
  readonly size: number;
  slice(offset: number, length: number): Promise<Uint8Array>;
}

export function byteAt(i: number): number {
  const lo = i >>> 0;
  const hi = Math.floor(i / 0x100000000) >>> 0;
  let x = (lo ^ Math.imul(hi, 0x85ebca6b) ^ 0x9e3779b9) >>> 0;
  x = Math.imul(x ^ (x >>> 15), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return x & 0xff;
}

export interface PagerOptions {
  sectorSize?: number;
  maxCachedBytes?: number;
  readaheadSectors?: number;
}

interface Entry {
  data: Uint8Array;
  bytes: number;
}

export class FilePager {
  readonly sectorSize: number;
  readonly maxCachedBytes: number;
  readonly readaheadSectors: number;
  hits = 0;
  misses = 0;
  evictions = 0;
  private cache = new Map<number, Entry>();
  private cachedBytes = 0;

  constructor(readonly source: BlockSource, opts: PagerOptions = {}) {
    this.sectorSize = opts.sectorSize ?? 65536;
    this.readaheadSectors = opts.readaheadSectors ?? 4;
    if (!Number.isSafeInteger(this.sectorSize) || this.sectorSize <= 0) {
      throw new Error(`invalid sectorSize ${this.sectorSize}`);
    }
    if (!Number.isSafeInteger(this.readaheadSectors) || this.readaheadSectors < 0) {
      throw new Error(`invalid readaheadSectors ${this.readaheadSectors}`);
    }
    const floor = (1 + this.readaheadSectors) * this.sectorSize;
    this.maxCachedBytes = Math.max(opts.maxCachedBytes ?? 8 * 1024 * 1024, floor);
  }

  get heldBytes(): number {
    return this.cachedBytes;
  }

  get sectorCount(): number {
    return Math.ceil(this.source.size / this.sectorSize);
  }

  clear(): void {
    this.cache.clear();
    this.cachedBytes = 0;
  }

  private store(index: number, data: Uint8Array): void {
    const cur = this.cache.get(index);
    if (cur) {
      this.cache.delete(index);
      this.cache.set(index, cur);
      return;
    }
    this.cache.set(index, { data, bytes: data.length });
    this.cachedBytes += data.length;
    while (this.cachedBytes > this.maxCachedBytes && this.cache.size > 0) {
      const oldest = this.cache.keys().next();
      if (oldest.done) break;
      const e = this.cache.get(oldest.value);
      if (!e) break;
      this.cache.delete(oldest.value);
      this.cachedBytes -= e.bytes;
      this.evictions++;
    }
  }

  async readSector(index: number): Promise<Uint8Array> {
    if (!Number.isSafeInteger(index) || index < 0 || index >= this.sectorCount) {
      throw new Error(`sector out of range ${index}`);
    }
    const hit = this.cache.get(index);
    if (hit) {
      this.hits++;
      this.store(index, hit.data);
      return hit.data;
    }
    this.misses++;
    const off = index * this.sectorSize;
    const len = Math.min(this.sectorSize, this.source.size - off);
    const data = await this.source.slice(off, len);
    this.store(index, data);
    const last = Math.min(this.sectorCount - 1, index + this.readaheadSectors);
    for (let i = index + 1; i <= last; i++) {
      if (!this.cache.has(i)) {
        const o = i * this.sectorSize;
        const l = Math.min(this.sectorSize, this.source.size - o);
        this.store(i, await this.source.slice(o, l));
      }
    }
    return data;
  }

  async read(offset: number, length: number): Promise<Uint8Array> {
    if (
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(length) ||
      offset < 0 ||
      length < 0 ||
      offset + length > this.source.size
    ) {
      throw new Error(`read out of range ${offset}+${length}`);
    }
    const out = new Uint8Array(length);
    let pos = 0;
    while (pos < length) {
      const abs = offset + pos;
      const sector = Math.floor(abs / this.sectorSize);
      const sOff = abs - sector * this.sectorSize;
      const chunk = await this.readSector(sector);
      const n = Math.min(chunk.length - sOff, length - pos);
      out.set(chunk.subarray(sOff, sOff + n), pos);
      pos += n;
    }
    return out;
  }

  get hitRate(): number {
    const total = this.hits + this.misses;
    return total === 0 ? 0 : this.hits / total;
  }
}

export type Xbox360Mount = "game" | "cache" | "update";

export interface RemappedXbox360Path {
  mount: Xbox360Mount;
  path: string;
}

const MOUNT_MAP: Record<string, Xbox360Mount> = {
  game: "game",
  d: "game",
  cache: "cache",
  update: "update",
};

export function remapXbox360Path(p: string): RemappedXbox360Path | null {
  if (typeof p !== "string" || p.includes("\0")) return null;
  const m = p.match(/^([A-Za-z]+):[\\/](.*)$/);
  if (!m) return null;
  const mount = MOUNT_MAP[m[1].toLowerCase()];
  if (!mount) return null;
  const raw = m[2].replace(/[\\/]+/g, "/").replace(/^\/+|\/+$/g, "");
  if (raw === "") return { mount, path: "" };
  const parts = raw.split("/");
  for (const seg of parts) {
    if (seg === "" || seg === "." || seg === "..") return null;
  }
  return { mount, path: parts.join("/").toLowerCase() };
}
