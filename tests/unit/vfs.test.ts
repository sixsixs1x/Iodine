import { describe, expect, it } from "vitest";
import {
  createSyntheticFixture,
  GlobalSectorCache,
  BIN_ZIP_3GB_BYTES,
  DISC_8GB_BYTES,
  HARD_CACHE_CEILING_BYTES,
  StreamingVfs,
  matchWildcard,
  memoryBlockSource,
  parseZipManifestXml,
  runStreamingStress,
  ZIP_EXTRA_FIELD_ABS_OFFSET,
  ZIP_METHOD_XMEM_LZX,
} from "../../src/web-runtime/vfs";

describe("Range/OPFS Streaming VFS", () => {
  it("rejects cache limits above 32 MiB, negative readahead, >4 MiB single-read caps, and oversized whole-file pread", async () => {
    expect(() => new GlobalSectorCache({ maxCachedBytes: HARD_CACHE_CEILING_BYTES + 65536 })).toThrow();
    expect(() => new GlobalSectorCache({ maxCachedBytes: 65536, readaheadSectors: 2 })).toThrow();
    expect(() => new GlobalSectorCache({ maxCachedBytes: 1024 * 1024, readaheadSectors: -1 })).toThrow();
    expect(() =>
      new GlobalSectorCache({
        sectorBytes: 65536,
        maxCachedBytes: HARD_CACHE_CEILING_BYTES,
        maxSingleReadBytes: HARD_CACHE_CEILING_BYTES,
        readaheadSectors: 0,
      })
    ).toThrow();
    const c = new GlobalSectorCache({ sectorBytes: 65536, maxCachedBytes: 1024 * 1024, readaheadSectors: 0 });
    const huge = {
      size: 40 * 1024 * 1024,
      async slice(_o: number, n: number) {
        return new Uint8Array(n);
      },
    };
    await expect(c.pread("entire-file", huge, 0, huge.size)).rejects.toThrow(RangeError);
    expect(c.peakHeldBytes).toBe(0);
  });

  it("bounds concurrent in-flight sector allocations strictly inside maxCachedBytes", async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => {
      release = r;
    });
    let activeAllocated = 0;
    let peakActiveAllocated = 0;
    const source = {
      size: 4 * 1024 * 1024,
      async slice(_o: number, n: number) {
        activeAllocated += n;
        if (activeAllocated > peakActiveAllocated) peakActiveAllocated = activeAllocated;
        const buf = new Uint8Array(n);
        await gate;
        activeAllocated -= n;
        return buf;
      },
    };
    const cache = new GlobalSectorCache({ sectorBytes: 65536, maxCachedBytes: 1024 * 1024, readaheadSectors: 0 });
    const pending = Array.from({ length: 64 }, (_, i) => cache.readSector("f", source, i));
    await Promise.resolve();
    expect(activeAllocated).toBeLessThanOrEqual(1024 * 1024);
    expect(cache.peakHeldBytes).toBeGreaterThan(0);
    expect(cache.peakHeldBytes).toBeLessThanOrEqual(1024 * 1024);
    release();
    await Promise.all(pending);
    expect(peakActiveAllocated).toBeLessThanOrEqual(1024 * 1024);
    expect(cache.peakHeldBytes).toBeLessThanOrEqual(1024 * 1024);
  });

  it("prevents an in-flight multi-sector read from poisoning cache after file replacement", async () => {
    let unblock!: () => void;
    const paused = new Promise<void>((r) => {
      unblock = r;
    });
    const v = new StreamingVfs(new GlobalSectorCache({ sectorBytes: 4, maxCachedBytes: 16, readaheadSectors: 0 }));
    v.registerFile("game", "a", {
      size: 8,
      async slice(o: number, n: number) {
        if (o === 0) await paused;
        return new Uint8Array(n).fill(1);
      },
    });
    const oldRead = v.pread("game:\\a", 0, 8);
    await Promise.resolve();
    v.registerFile("game", "a", memoryBlockSource(new Uint8Array(8).fill(2)));
    unblock();
    await oldRead;
    expect(Array.from(await v.pread("game:\\a", 0, 4))).toEqual([2, 2, 2, 2]);
    expect(Array.from(await v.pread("game:\\a", 4, 4))).toEqual([2, 2, 2, 2]);
  });

  it("handles concurrent overlapping reads under eviction pressure without failing", async () => {
    const c = new GlobalSectorCache({ sectorBytes: 4, maxCachedBytes: 12, readaheadSectors: 2 });
    const src = {
      size: 64,
      async slice(o: number, l: number) {
        await Promise.resolve();
        return new Uint8Array(l).fill(o / 4);
      },
    };
    const results = await Promise.all([0, 4, 8, 12, 16, 20].map((n) => c.pread("file", src, n, 4)));
    expect(results.map((r) => Array.from(r))).toEqual([
      [0, 0, 0, 0],
      [1, 1, 1, 1],
      [2, 2, 2, 2],
      [3, 3, 3, 3],
      [4, 4, 4, 4],
      [5, 5, 5, 5],
    ]);
    expect(c.peakHeldBytes).toBeLessThanOrEqual(12);
  });

  it("invalidates cached sectors when replacing a mounted file or update:\\ overlay", async () => {
    const v = new StreamingVfs(new GlobalSectorCache({ sectorBytes: 4, maxCachedBytes: 64, readaheadSectors: 0 }));
    v.registerFile("game", "a", memoryBlockSource(Uint8Array.from([1, 1, 1, 1])));
    expect(Array.from(await v.pread("game:\\a", 0, 4))).toEqual([1, 1, 1, 1]);

    v.registerFile("game", "a", memoryBlockSource(Uint8Array.from([2, 2, 2, 2])));
    expect(Array.from(await v.pread("game:\\a", 0, 4))).toEqual([2, 2, 2, 2]);

    v.registerFile("update", "a", memoryBlockSource(Uint8Array.from([3, 3, 3, 3])));
    expect(Array.from(await v.pread("game:\\a", 0, 4))).toEqual([3, 3, 3, 3]);

    v.registerFile("update", "a", memoryBlockSource(Uint8Array.from([4, 4, 4, 4])));
    expect(Array.from(await v.pread("game:\\a", 0, 4))).toEqual([4, 4, 4, 4]);
  });

  it("matches case-insensitive Windows/360 wildcards (* and ?)", () => {
    expect(matchWildcard("FilesToCache.xml", "*.XML")).toBe(true);
    expect(matchWildcard("car_01.bin", "car_0?.bin")).toBe(true);
    expect(matchWildcard("car_10.bin", "car_0?.bin")).toBe(false);
    expect(matchWildcard("track_colorado_01.bin", "track_*_0?.bin")).toBe(true);
    expect(matchWildcard("bin.zip", "*.xml")).toBe(false);
  });

  it("gates ZIP 0x1123 reader off by default and parses 0x1123 extra fields when opted in", async () => {
    const defaultVfs = new StreamingVfs();
    expect(defaultVfs.enableZipExtraField0x1123).toBe(false);
    await expect(defaultVfs.readZipCentralDirectory0x1123("game:\\bin.zip", 64)).rejects.toThrow(
      /disabled/i
    );

    const infos = parseZipManifestXml(
      `<zipmanifest><zip name="media\\tracks\\bin.zip" dirsize="0x200" entries="4"/></zipmanifest>`
    );
    expect(infos).toEqual([{ container: "media/tracks/bin.zip", dirSize: 0x200, entryCount: 4 }]);
    expect(() => parseZipManifestXml('<zip name="bad.zip" dirsize="0"/>')).toThrow();

    const fixture = createSyntheticFixture(8 * 1024 * 1024);
    const cd = await fixture.vfs.readZipCentralDirectory0x1123(
      "game:\\media\\tracks\\bin.zip",
      fixture.expectedCdSize
    );
    expect(cd.length).toBe(4);
    expect(cd.every((e) => e.compressionMethod === ZIP_METHOD_XMEM_LZX)).toBe(true);
    expect(cd.every((e) => e.extraFieldIds.includes(ZIP_EXTRA_FIELD_ABS_OFFSET))).toBe(true);
    expect(cd[1].extraFieldIds).toEqual([0x5455, ZIP_EXTRA_FIELD_ABS_OFFSET]);
    expect(cd[2].payloadOffset0x1123).toBe(0x80040000);
    expect(cd[3].payloadOffset0x1123).toBe(0xb0040000);
  });

  it("streams 8 GiB disc + 3 GiB bin.zip (CD 0x1123) + update:\\ overlay + wildcard readdir under 16 MiB cap", async () => {
    const fixture = createSyntheticFixture(16 * 1024 * 1024);
    const res = await runStreamingStress(fixture, { discSeekCount: 180 });
    expect(res.pass).toBe(true);
    expect(res.discSizeBytes).toBe(DISC_8GB_BYTES);
    expect(res.binZipSizeBytes).toBe(BIN_ZIP_3GB_BYTES);
    expect(res.byteMismatches).toBe(0);
    expect(res.bytesVerified).toBeGreaterThanOrEqual(48 * 1024 * 1024);
    expect(res.eocdSignatureOk).toBe(true);
    expect(res.eocdMismatchDetected).toBe(true);
    expect(res.zip0x1123MembersVerified).toBe(4);
    expect(res.wildcardChecksOk).toBe(true);
    expect(res.statExactSizesOk).toBe(true);
    expect(res.updateOverlayOk).toBe(true);
    expect(res.cacheStats.peakHeldBytes + res.scratchBufferBytes).toBeLessThanOrEqual(HARD_CACHE_CEILING_BYTES);
    expect(res.cacheStats.evictions).toBeGreaterThan(200);
    expect(res.stressDigest).toBe(3026695265);

    const fixture2 = createSyntheticFixture(16 * 1024 * 1024);
    const res2 = await runStreamingStress(fixture2, { discSeekCount: 180 });
    expect(res2.stressDigest).toBe(res.stressDigest);
  }, 30000);

  it("rejects out-of-range pread and directory traversal paths cleanly", async () => {
    const { vfs } = createSyntheticFixture(8 * 1024 * 1024);
    await expect(vfs.pread("game:\\synth_disc_8gb.iso", DISC_8GB_BYTES - 16, 32)).rejects.toThrow();
    expect(() => vfs.stat("game:\\..\\secret")).toThrow();
    expect(vfs.stat("game:\\missing_file.bin")).toBeNull();
  });
});
