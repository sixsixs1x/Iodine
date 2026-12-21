import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { readExactSync, readExactAsync } from "../../tools/vfs-read.js";

describe("Hybrid player read-only metadata", () => {
  it("enumerates immutable overlays with the server order, case and wildcard rules", async () => {
    const { immutableStats, normalizePlayPath, readOnlyLookup, wildcardMatchCi } = await import("../../tools/play.js");
    const data = immutableStats({
      gameDirs: ["", "data", "empty"], updateDirs: ["", "data"],
      gameFiles: [["data/z", { orig: "DATA/Z", size: 0 }], ["data/a", { orig: "DATA/a", size: 2 }]],
      updateFiles: [["data/a", { orig: "Data/A", size: 9, hostPath: "private" }]],
    });
    const { readdir } = readOnlyLookup(normalizePlayPath, () => data, wildcardMatchCi);
    let calls = 0;
    const fetch = () => String(++calls);
    expect(readdir("game:/", "d?t*", fetch)).toBe("Data\t0\t1\n");
    expect(readdir("game:/data", "*", fetch)).toBe("A\t9\t0\nZ\t0\t0\n");
    expect(readdir("/??/GAME:/Data/", "z", fetch)).toBe("Z\t0\t0\n");
    expect(readdir("update:/data", "*", fetch)).toBe("A\t9\t0\n");
    expect(readdir("game:/data", "*.bin", fetch)).toBe("");
    expect(calls).toBe(0);
    for (const prefix of ["cache", "save", "hdd", "title"]) {
      const dir = prefix + ":/data";
      expect(readdir(dir, "*", fetch)).not.toBe(readdir(dir, "*", fetch));
    }
    const fallback = readOnlyLookup(normalizePlayPath, () => { throw new Error(); }, wildcardMatchCi);
    expect(fallback.readdir("game:/data", "*", () => null)).toBeNull();
    expect(fallback.readdir("game:/data", "*", fetch)).toBe("9");
  });

  it("keeps update precedence, negative lookups and directories without caching writable mounts", async () => {
    const { immutableStats, normalizePlayPath, readOnlyLookup } = await import("../../tools/play.js");
    const data = immutableStats({
      gameDirs: ["", "data"], updateDirs: ["", "patch"],
      gameFiles: [["data/a", { size: 2, offset: 32 }], ["empty", { size: 0 }]],
      updateFiles: [["data/a", { size: 9, hostPath: "private" }]],
    });
    expect(JSON.stringify(data)).not.toMatch(/offset|private|hostPath/);
    let loads = 0;
    const stat = readOnlyLookup(normalizePlayPath, () => { loads++; return data; });
    for (const prefix of ["cache", "save", "hdd", "title"]) expect(stat(prefix + ":/data/a")).toBeNull();
    expect(loads).toBe(0);
    expect(stat("/??/Game:/DATA/A")).toEqual({ exists: true, size: 9, isDir: false });
    expect(stat("update:/data/a").size).toBe(9);
    expect(stat("update:/empty").exists).toBe(false);
    expect(stat("d:/empty")).toEqual({ exists: true, size: 0, isDir: false });
    expect(stat("game:/patch/").isDir).toBe(true);
    expect(stat("game:/missing").exists).toBe(false);
    expect(loads).toBe(1);
    const fallback = readOnlyLookup(normalizePlayPath, () => { throw new Error("unavailable"); });
    expect(fallback("game:/empty")).toBeNull();
  });
});

describe("Range VFS readExactSync", () => {
  it("reassembles multi-chunk short reads cleanly without uninitialized trailing bytes", () => {
    const src = Buffer.from("0123456789abcdef", "utf8");
    let calls = 0;
    const shortReader = (_fd: number, dst: Buffer, dstOff: number, want: number, pos: number) => {
      calls++;
      if (pos >= src.length) return 0;
      const n = Math.min(3, want, src.length - pos);
      src.copy(dst, dstOff, pos, pos + n);
      return n;
    };

    const full = readExactSync(1, 10, 2, shortReader);
    expect(full).not.toBeNull();
    expect(full!.toString("utf8")).toBe("23456789ab");
    expect(full!.length).toBe(10);
    expect(calls).toBe(4);
  });

  it("slices buffer to actual bytes read on early EOF (never returns uninitialized memory)", () => {
    const src = Buffer.from("hello", "utf8");
    const eofReader = (_fd: number, dst: Buffer, dstOff: number, want: number, pos: number) => {
      if (pos >= src.length) return 0;
      const n = Math.min(2, want, src.length - pos);
      src.copy(dst, dstOff, pos, pos + n);
      return n;
    };

    const got = readExactSync(1, 64, 1, eofReader);
    expect(got).not.toBeNull();
    expect(got!.length).toBe(4);
    expect(got!.toString("utf8")).toBe("ello");

    const atEof = readExactSync(1, 32, 99, eofReader);
    expect(atEof).not.toBeNull();
    expect(atEof!.length).toBe(0);
  });

  it("distinguishes host I/O error (returns null) from EOF (returns empty Buffer)", () => {
    const throwingReader = () => {
      throw new Error("EIO");
    };
    expect(readExactSync(1, 16, 0, throwingReader)).toBeNull();

    const badCountReader = () => 9999;
    expect(readExactSync(1, 16, 0, badCountReader)).toBeNull();

    const negReader = () => -1;
    expect(readExactSync(1, 16, 0, negReader)).toBeNull();
  });

  it("reads real files accurately via default fs.readSync", () => {
    const tmpDir = path.resolve(process.cwd(), "build", "tmp-unit");
    fs.mkdirSync(tmpDir, { recursive: true });
    const tmp = path.join(tmpDir, `eh-vfs-read-test-${process.pid}-${Date.now()}.bin`);
    const payload = Buffer.from("LocalStorageRangeVfsTestPayload");
    fs.writeFileSync(tmp, payload);
    const fd = fs.openSync(tmp, "r");
    try {
      const slice = readExactSync(fd, 100, 5);
      expect(slice).not.toBeNull();
      expect(slice!.toString("utf8")).toBe("StorageRangeVfsTestPayload");
      expect(readExactSync(fd, 0, 0)!.length).toBe(0);
    } finally {
      fs.closeSync(fd);
      fs.rmSync(tmp, { force: true });
    }
  });

  it("readExactAsync reassembles short reads, handles EOF, and fails closed on errors", async () => {
    const src = Buffer.from("0123456789abcdef", "utf8");
    let calls = 0;
    const shortAsyncReader = async (_fh: unknown, dst: Buffer, dstOff: number, want: number, pos: number) => {
      calls++;
      if (pos >= src.length) return { bytesRead: 0 };
      const n = Math.min(3, want, src.length - pos);
      src.copy(dst, dstOff, pos, pos + n);
      return { bytesRead: n };
    };
    const full = await readExactAsync({}, 10, 2, shortAsyncReader);
    expect(full).not.toBeNull();
    expect(full!.toString("utf8")).toBe("23456789ab");
    expect(calls).toBe(4);

    const eofSlice = await readExactAsync({}, 64, 12, shortAsyncReader);
    expect(eofSlice).not.toBeNull();
    expect(eofSlice!.toString("utf8")).toBe("cdef");

    expect(await readExactAsync({}, 16, 0, async () => { throw new Error("EIO"); })).toBeNull();
    expect(await readExactAsync({}, 16, 0, async () => ({ bytesRead: 9999 }))).toBeNull();
    expect(await readExactAsync({}, 16, 0, async () => ({ bytesRead: -1 }))).toBeNull();

    const tmpDir = path.resolve(process.cwd(), "build", "tmp-unit");
    fs.mkdirSync(tmpDir, { recursive: true });
    const tmp = path.join(tmpDir, `eh-vfs-async-test-${process.pid}-${Date.now()}.bin`);
    fs.writeFileSync(tmp, Buffer.from("AsyncRangeVfsPayload"));
    const fh = await fs.promises.open(tmp, "r");
    try {
      const got = await readExactAsync(fh, 100, 5);
      expect(got).not.toBeNull();
      expect(got!.toString("utf8")).toBe("RangeVfsPayload");
    } finally {
      await fh.close();
      fs.rmSync(tmp, { force: true });
    }
  });

  it("validates exact VFS slices, parses runtime fault lines, and keeps npm run play tab-first (no --open)", async () => {
    const { validateExactSlice, parseRuntimeFaultLine, resolveHybridMode } = await import("../../tools/play.js");
    expect(resolveHybridMode([])).toBe(true);
    expect(resolveHybridMode(["--hybrid"])).toBe(true);
    expect(resolveHybridMode(["--legacy"])).toBe(false);
    expect(resolveHybridMode(["--no-hybrid"])).toBe(false);
    const exact = Buffer.from("abcd");
    expect(validateExactSlice(exact, 4)).toBe(exact);
    expect(validateExactSlice(exact, 5)).toBeNull();
    expect(validateExactSlice(exact, 3)).toBeNull();
    expect(validateExactSlice(null, 4)).toBeNull();
    expect(validateExactSlice(Buffer.alloc(0), 0)?.length).toBe(0);

    expect(
      parseRuntimeFaultLine(
        "[EH-INDIRECT] Unregistered guest target 0x00000004 (LR=0x822CAE8C r1=0x40000400 r3=0x40000800 r4=0x00000001 r5=0x00000000 tid=0xF8000040)"
      )
    ).toEqual({
      kind: "indirect",
      target: "0x00000004",
      lr: "0x822CAE8C",
      sp: "0x40000400",
      r3: "0x40000800",
      r4: "0x00000001",
      r5: "0x00000000",
      thread: "0xF8000040",
    });

    expect(
      parseRuntimeFaultLine("[EH-FATAL] XamShowDirtyDiscErrorUI triggered! lr=0x82CF8AC4 r3=0x00000000 tid=0xF8000024")
    ).toEqual({
      kind: "dirtyDisc",
      lr: "0x82CF8AC4",
      r3: "0x00000000",
      thread: "0xF8000024",
    });

    expect(parseRuntimeFaultLine("[eh-vfs] pread failed path=game:\\foo.xxx off=0 len=32768 status=500")).toMatchObject({
      kind: "vfs",
    });
    expect(parseRuntimeFaultLine("[EH-FATAL] unrecoverable guest abort")).toMatchObject({
      kind: "fatal",
    });
    expect(parseRuntimeFaultLine("[WASM] normal status log")).toBeNull();

    const pkg = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), "package.json"), "utf8"));
    expect(pkg.scripts?.play).toBe("node tools/play.js");
    expect(String(pkg.scripts?.play || "")).not.toContain("--open");
  });
});
