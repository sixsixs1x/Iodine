import { describe, expect, it } from "vitest";
import { BlockSource, FilePager, byteAt, remapXbox360Path } from "../../src/web-runtime/files";

function memSource(size: number): BlockSource {
  return {
    size,
    async slice(offset: number, length: number): Promise<Uint8Array> {
      const out = new Uint8Array(length);
      for (let i = 0; i < length; i++) out[i] = byteAt(offset + i);
      return out;
    },
  };
}

describe("byteAt", () => {
  it("is deterministic and does not alias across 4 GiB boundaries", () => {
    const fourGiB = 0x100000000;
    let diffs = 0;
    for (let i = 0; i < 256; i++) {
      expect(byteAt(i)).toBe(byteAt(i));
      expect(byteAt(fourGiB + i)).toBe(byteAt(fourGiB + i));
      if (byteAt(i) !== byteAt(fourGiB + i)) diffs++;
    }
    expect(diffs).toBeGreaterThan(200);
  });
});

describe("FilePager", () => {
  it("reads deterministic bytes across sector boundaries", async () => {
    const pager = new FilePager(memSource(300000), { sectorSize: 65536, maxCachedBytes: 1 << 20 });
    const out = await pager.read(65500, 1000);
    for (let i = 0; i < 1000; i++) expect(out[i]).toBe(byteAt(65500 + i));
  });

  it("holds the byte ceiling and evicts under sequential load", async () => {
    const ceiling = 512 * 1024;
    const pager = new FilePager(memSource(8 * 1024 * 1024), {
      sectorSize: 65536,
      maxCachedBytes: ceiling,
      readaheadSectors: 0,
    });
    for (let off = 0; off < 8 * 1024 * 1024; off += 65536) {
      await pager.read(off, 4096);
    }
    expect(pager.heldBytes).toBeLessThanOrEqual(ceiling);
    expect(pager.evictions).toBeGreaterThan(0);
  });

  it("read-ahead turns a sequential stream into mostly hits and beats no read-ahead", async () => {
    async function rate(ra: number): Promise<number> {
      const p = new FilePager(memSource(4 * 1024 * 1024), {
        sectorSize: 65536,
        maxCachedBytes: 4 * 1024 * 1024,
        readaheadSectors: ra,
      });
      for (let off = 0; off < 4 * 1024 * 1024; off += 32768) await p.read(off, 4096);
      return p.hitRate;
    }
    const withRa = await rate(4);
    const noRa = await rate(0);
    expect(withRa).toBeGreaterThan(0.6);
    expect(withRa).toBeGreaterThan(noRa + 0.2);
  });

  it("a hit protects a sector from eviction", async () => {
    const pager = new FilePager(memSource(4 * 65536), {
      sectorSize: 65536,
      maxCachedBytes: 2 * 65536,
      readaheadSectors: 0,
    });
    await pager.read(0, 1);
    await pager.read(65536, 1);
    await pager.read(0, 1);
    const missesBefore = pager.misses;
    await pager.read(2 * 65536, 1);
    await pager.read(0, 1);
    expect(pager.misses).toBe(missesBefore + 1);
    expect(pager.evictions).toBe(1);
  });

  it("a too-small ceiling degrades to floor instead of crashing", async () => {
    const pager = new FilePager(memSource(4 * 65536), {
      sectorSize: 65536,
      maxCachedBytes: 1000,
      readaheadSectors: 0,
    });
    const out = await pager.read(0, 100);
    for (let i = 0; i < 100; i++) expect(out[i]).toBe(byteAt(i));
    expect(pager.heldBytes).toBeLessThanOrEqual(65536);
  });

  it("serves random seeks across an 8 GiB virtual source under a 1 MiB ceiling", async () => {
    const eightGiB = 8 * 1024 * 1024 * 1024;
    const pager = new FilePager(memSource(eightGiB), {
      sectorSize: 65536,
      maxCachedBytes: 1024 * 1024,
      readaheadSectors: 0,
    });
    const offsets = [0, 2.9 * 1024 * 1024 * 1024, 5 * 1024 * 1024 * 1024 + 123, eightGiB - 4096];
    for (const off of offsets) {
      const aligned = Math.floor(off);
      const buf = await pager.read(aligned, 512);
      for (let i = 0; i < 512; i++) expect(buf[i]).toBe(byteAt(aligned + i));
    }
    expect(pager.heldBytes).toBeLessThanOrEqual(1024 * 1024);
  });

  it("rejects out-of-range, negative, and non-integer reads", async () => {
    const pager = new FilePager(memSource(1000));
    await expect(pager.read(900, 200)).rejects.toThrow();
    await expect(pager.read(0, 1001)).rejects.toThrow();
    await expect(pager.read(-1, 10)).rejects.toThrow();
    await expect(pager.read(1.5, 10)).rejects.toThrow();
  });
});

describe("remapXbox360Path", () => {
  it("maps game:\\, d:\\, cache:\\, and update:\\ mounts and normalizes case/slashes", () => {
    expect(remapXbox360Path("game:\\media\\tracks\\bin.zip")).toEqual({
      mount: "game",
      path: "media/tracks/bin.zip",
    });
    expect(remapXbox360Path("D:\\Media\\DB\\GameDB.slt")).toEqual({
      mount: "game",
      path: "media/db/gamedb.slt",
    });
    expect(remapXbox360Path("cache:/shaders//cache0.bin")).toEqual({
      mount: "cache",
      path: "shaders/cache0.bin",
    });
    expect(remapXbox360Path("UPDATE:\\media.zip")).toEqual({
      mount: "update",
      path: "media.zip",
    });
    expect(remapXbox360Path("game:\\")).toEqual({
      mount: "game",
      path: "",
    });
  });

  it("rejects unknown drives, relative paths, null bytes, and traversal", () => {
    expect(remapXbox360Path("C:\\windows\\system32")).toBeNull();
    expect(remapXbox360Path("t:\\legacy\\file")).toBeNull();
    expect(remapXbox360Path("game:no-slash.txt")).toBeNull();
    expect(remapXbox360Path("relative/media/bin.zip")).toBeNull();
    expect(remapXbox360Path("game:\\media\\..\\secret")).toBeNull();
    expect(remapXbox360Path("d:\\.\\media")).toBeNull();
    expect(remapXbox360Path("game:\\media\0evil")).toBeNull();
  });
});
