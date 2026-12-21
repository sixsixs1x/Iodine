import { describe, expect, it } from "vitest";
import { buildZipStore, crc32, parseZipStore, sanitizeZipPath } from "../../src/web-runtime/zip-store";
import {
  normalizeSaveRelPath,
  OpfsSaveStore,
  sha256Hex,
  type OpfsDirHandleLike,
  type OpfsFileHandleLike,
  type SyncAccessHandleLike,
} from "../../src/web-runtime/opfs-save-store";
import {
  processSaveIpcRequest,
  sanitizeOpfsNamespace,
  SAVE_IPC_PATH1_OFF,
  SAVE_IPC_PATH2_OFF,
  SAVE_IPC_PAYLOAD_CAP,
  SAVE_IPC_PAYLOAD_OFF,
  SAVE_IPC_TOTAL_BYTES,
  SAVE_OP_DELETE,
  SAVE_OP_FLUSH,
  SAVE_OP_READ,
  SAVE_OP_READDIR,
  SAVE_OP_RENAME,
  SAVE_OP_STAT_OPEN,
  SAVE_OP_TRUNCATE,
  SAVE_OP_WRITE,
} from "../../src/web-runtime/opfs-save-worker";

class MockSyncHandle implements SyncAccessHandleLike {
  private closed = false;
  constructor(
    private readonly node: MockFileNode,
    private readonly onClose: () => void
  ) {}
  private ensureOpen(): void {
    if (this.closed) throw new Error("SyncAccessHandle already closed");
  }
  getSize(): number {
    this.ensureOpen();
    return this.node.data.byteLength;
  }
  truncate(newSize: number): void {
    this.ensureOpen();
    const next = new Uint8Array(newSize);
    next.set(this.node.data.subarray(0, Math.min(newSize, this.node.data.byteLength)));
    this.node.data = next;
  }
  read(buffer: ArrayBufferView, options?: { at?: number }): number {
    this.ensureOpen();
    const out = new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    const at = Math.max(0, options?.at ?? 0);
    if (at >= this.node.data.byteLength) return 0;
    const take = Math.min(out.byteLength, this.node.data.byteLength - at);
    out.set(this.node.data.subarray(at, at + take), 0);
    return take;
  }
  write(buffer: ArrayBufferView, options?: { at?: number }): number {
    this.ensureOpen();
    if (typeof SharedArrayBuffer !== "undefined" && buffer.buffer instanceof SharedArrayBuffer) {
      throw new TypeError("SyncAccessHandle.write forbids SharedArrayBuffer views");
    }
    const src = new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    const at = Math.max(0, options?.at ?? 0);
    const end = at + src.byteLength;
    if (end > this.node.data.byteLength) {
      const next = new Uint8Array(end);
      next.set(this.node.data, 0);
      this.node.data = next;
    }
    this.node.data.set(src, at);
    return src.byteLength;
  }
  flush(): void {
    this.ensureOpen();
    if (this.node.failFlush) throw new Error("injected flush failure");
    this.node.flushes++;
  }
  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.onClose();
  }
}

class MockFileNode implements OpfsFileHandleLike {
  readonly kind = "file" as const;
  data = new Uint8Array(0);
  locked = false;
  flushes = 0;
  failFlush = false;
  constructor(public readonly name: string) {}
  async createSyncAccessHandle(): Promise<SyncAccessHandleLike> {
    if (this.locked) {
      throw new Error(`NoModificationAllowedError: OPFS file '${this.name}' already locked`);
    }
    this.locked = true;
    return new MockSyncHandle(this, () => {
      this.locked = false;
    });
  }
}

class MockDirNode implements OpfsDirHandleLike {
  readonly kind = "directory" as const;
  readonly children = new Map<string, MockDirNode | MockFileNode>();
  constructor(public readonly name: string) {}
  async getDirectoryHandle(name: string, opts?: { create?: boolean }): Promise<OpfsDirHandleLike> {
    const existing = this.children.get(name);
    if (existing) {
      if (existing.kind !== "directory") throw new Error("TypeMismatchError: expected dir");
      return existing;
    }
    if (!opts?.create) throw new Error("NotFoundError");
    const d = new MockDirNode(name);
    this.children.set(name, d);
    return d;
  }
  async getFileHandle(name: string, opts?: { create?: boolean }): Promise<OpfsFileHandleLike> {
    const existing = this.children.get(name);
    if (existing) {
      if (existing.kind !== "file") throw new Error("TypeMismatchError: expected file");
      return existing;
    }
    if (!opts?.create) throw new Error("NotFoundError");
    const f = new MockFileNode(name);
    this.children.set(name, f);
    return f;
  }
  async removeEntry(name: string, opts?: { recursive?: boolean }): Promise<void> {
    const existing = this.children.get(name);
    if (!existing) throw new Error("NotFoundError");
    if (existing.kind === "directory" && existing.children.size > 0 && !opts?.recursive) {
      throw new Error("InvalidModificationError: dir not empty");
    }
    this.children.delete(name);
  }
  async *entries(): AsyncIterableIterator<[string, OpfsFileHandleLike | OpfsDirHandleLike]> {
    for (const pair of this.children.entries()) {
      yield pair;
    }
  }
}

describe("zip-store (zero-dependency STORE ZIP + safety)", () => {
  it("computes standard IEEE CRC-32 check value '123456789' === 0xcbf43926", () => {
    const bytes = new TextEncoder().encode("123456789");
    expect(crc32(bytes)).toBe(0xcbf43926);
  });

  it("round-trips nested directories, binary files, and 0-byte files deterministically", () => {
    const bin = new Uint8Array(4096);
    for (let i = 0; i < bin.length; i++) bin[i] = (i * 37 + 13) & 0xff;
    const entries = [
      { path: "c/00000001_save/liveries/1.liv", data: new Uint8Array([1, 2, 3, 4, 5]) },
      { path: "c/00000001_save/needsaa", data: new Uint8Array(0) },
      { path: "_meta/00000001_save.bin", data: bin },
    ];
    const z1 = buildZipStore(entries);
    const z2 = buildZipStore([...entries].reverse());
    expect(z1).toEqual(z2);

    const parsed = parseZipStore(z1);
    expect(parsed.map((e) => e.path)).toEqual([
      "_meta/00000001_save.bin",
      "c/00000001_save/liveries/1.liv",
      "c/00000001_save/needsaa",
    ]);
    expect(parsed[0].data).toEqual(bin);
    expect(parsed[1].data).toEqual(new Uint8Array([1, 2, 3, 4, 5]));
    expect(parsed[2].data.byteLength).toBe(0);
  });

  it("rejects corrupted payload bytes via CRC-32 check", () => {
    const zip = buildZipStore([{ path: "save/profile.bin", data: new TextEncoder().encode("synthetic-save-payload") }]);
    const corrupted = new Uint8Array(zip);
    corrupted[46] ^= 0x01;
    expect(() => parseZipStore(corrupted)).toThrow(/CRC-32 mismatch/);
  });

  it("rejects path traversal (../), absolute paths, drive letters, and duplicate paths", () => {
    expect(() => sanitizeZipPath("../evil.txt")).toThrow();
    expect(() => sanitizeZipPath("a/../../evil.txt")).toThrow();
    expect(() => sanitizeZipPath("/etc/passwd")).toThrow();
    expect(() => sanitizeZipPath("C:\\Windows\\win.ini")).toThrow();
    expect(() => sanitizeZipPath("foo/bar\0baz")).toThrow();
    expect(() =>
      buildZipStore([
        { path: "Save/Profile", data: new Uint8Array([1]) },
        { path: "save/profile", data: new Uint8Array([2]) },
      ])
    ).toThrow(/Duplicate/);

    const base = buildZipStore([{ path: "aa/escape", data: new Uint8Array([42]) }]);
    const tampered = new Uint8Array(base);
    const needle = new TextEncoder().encode("aa/escape");
    const repl = new TextEncoder().encode("../escape");
    for (let i = 0; i <= tampered.length - needle.length; i++) {
      let match = true;
      for (let j = 0; j < needle.length; j++) if (tampered[i + j] !== needle[j]) match = false;
      if (match) tampered.set(repl, i);
    }
    expect(() => parseZipStore(tampered)).toThrow(/unsafe segment/);
  });

  it("enforces bounded total size and entry count limits against zip bombs", () => {
    const zip = buildZipStore([{ path: "big.bin", data: new Uint8Array(1024) }]);
    expect(() => parseZipStore(zip, { maxTotalBytes: 512 })).toThrow(/exceeds limit/);
    expect(() => parseZipStore(zip, { maxEntryBytes: 512 })).toThrow(/exceeds limit/);
    expect(() => parseZipStore(zip, { maxEntries: 0 })).toThrow(/exceeds limit/);
  });
});

describe("OpfsSaveStore & EhSaveIpc mailbox", () => {
  it("flushes mutations once, retries failures and preserves prefix and close boundaries", async () => {
    const root = new MockDirNode("SYNTH001");
    const store = new OpfsSaveStore(root);
    await store.stat("slot", 3);
    const slot = root.children.get("slot") as MockFileNode;
    expect(slot.flushes).toBe(1);
    await store.flush();
    await store.read("slot", 0, 1);
    await store.flush("slot");
    expect(slot.flushes).toBe(1);
    await store.write("slot", 0, Uint8Array.of(1));
    await store.write("slot2", 0, Uint8Array.of(2));
    const other = root.children.get("slot2") as MockFileNode;
    slot.failFlush = true;
    await expect(store.flush("slot")).rejects.toThrow("injected flush failure");
    slot.failFlush = false;
    await store.flush("SLOT");
    expect(slot.flushes).toBe(2);
    expect(other.flushes).toBe(0);
    await store.truncate("slot", 0);
    expect(slot.flushes).toBe(3);
    await store.closeAll();
    expect(slot.flushes).toBe(3);
    expect(other.flushes).toBe(1);
    expect(store.stats.syncFlushes).toBe(4);
  });

  it("handles case-insensitive OPFS CRUD, truncate, rename, readdir, delete, and zip backup/restore", async () => {
    const root = new MockDirNode("SYNTH001");
    const store = new OpfsSaveStore(root);

    expect(normalizeSaveRelPath("save:\\C\\Save1\\TestProfile")).toBe("c/save1/testprofile");
    expect(() => normalizeSaveRelPath("save:\\..\\escape")).toThrow();

    const stCreate = await store.stat("save:\\c\\slot1\\TestProfile", 3 );
    expect(stCreate).toEqual({ exists: true, size: 0, isDir: false });
    const payload = new Uint8Array([0x53, 0x59, 0x4e, 0x21, 0xde, 0xad, 0xbe, 0xef]);
    expect(await store.write("save:\\c\\slot1\\testprofile", 0, payload)).toBe(8);
    await store.flush("save:\\c\\slot1");
    expect(store.stats.syncFlushes).toBeGreaterThan(0);

    const readBack = await store.read("save:\\C\\SLOT1\\TESTPROFILE", 2, 4);
    expect(readBack).toEqual(new Uint8Array([0x4e, 0x21, 0xde, 0xad]));

    expect(await store.truncate("save:\\c\\slot1\\testprofile", 4)).toBe(true);
    expect((await store.stat("save:\\c\\slot1\\testprofile", 1)).size).toBe(4);

    await store.write("save:\\c\\slot1\\temp.sav", 0, new Uint8Array([9, 8, 7]));
    expect(await store.rename("save:\\c\\slot1\\temp.sav", "save:\\c\\slot1\\Slots\\1.dat", true)).toBe(true);
    expect((await store.stat("save:\\c\\slot1\\temp.sav", 1)).exists).toBe(false);
    expect(await store.read("save:\\c\\slot1\\slots\\1.dat", 0, 8)).toEqual(new Uint8Array([9, 8, 7]));

    const listing = await store.readdir("save:\\c\\slot1", "*");
    expect(listing).toContain("testprofile\t4\t0");
    expect(listing).toContain("slots\t0\t1");

    const exported = await store.exportZip();
    expect(exported.fileCount).toBe(2);
    expect(exported.manifest.length).toBe(2);
    const profEntry = exported.manifest.find((m) => m.path.endsWith("testprofile"));
    expect(profEntry?.sha256).toBe(sha256Hex(new Uint8Array([0x53, 0x59, 0x4e, 0x21])));

    const badZip = new Uint8Array(exported.zipBytes);
    badZip[badZip.length - 1] ^= 0xff;
    await expect(store.importZip(badZip)).rejects.toThrow();
    expect((await store.manifest()).length).toBe(2);

    await store.wipeAll();
    expect((await store.manifest()).length).toBe(0);

    const imported = await store.importZip(exported.zipBytes);
    expect(imported.manifest).toEqual(exported.manifest);

    await store.closeAll();
    expect(store.stats.syncHandlesOpened).toBe(store.stats.syncHandlesClosed);
  });

  it("processes EhSaveIpc SharedArrayBuffer binary protocol end-to-end", async () => {
    const root = new MockDirNode("SYNTH001");
    const store = new OpfsSaveStore(root);
    const sab = new SharedArrayBuffer(SAVE_IPC_TOTAL_BYTES);
    const i32 = new Int32Array(sab, 0, 16);
    const u32 = new Uint32Array(sab, 0, 16);
    const bytes = new Uint8Array(sab, 0, SAVE_IPC_TOTAL_BYTES);
    const scratch = new Uint8Array(SAVE_IPC_PAYLOAD_CAP);
    const enc = new TextEncoder();

    const setPaths = (p1: string, p2 = "") => {
      const b1 = enc.encode(p1);
      const b2 = enc.encode(p2);
      bytes.set(b1, SAVE_IPC_PATH1_OFF);
      bytes.set(b2, SAVE_IPC_PATH2_OFF);
      u32[5] = b1.byteLength;
      u32[6] = b2.byteLength;
    };

    setPaths("save:\\c\\p1\\data.bin");
    u32[1] = SAVE_OP_STAT_OPEN;
    u32[2] = 3;
    await processSaveIpcRequest(store, i32, u32, bytes, scratch);
    expect(i32[3]).toBe(0);
    expect(u32[4]).toBe(0);

    const data = new Uint8Array([10, 20, 30, 40, 50, 60]);
    bytes.set(data, SAVE_IPC_PAYLOAD_OFF);
    u32[1] = SAVE_OP_WRITE;
    u32[2] = data.byteLength;
    u32[8] = 0;
    u32[9] = 0;
    await processSaveIpcRequest(store, i32, u32, bytes, scratch);
    expect(i32[3]).toBe(6);

    u32[1] = SAVE_OP_FLUSH;
    await processSaveIpcRequest(store, i32, u32, bytes, scratch);
    expect(i32[3]).toBe(0);

    u32[1] = SAVE_OP_READ;
    u32[2] = 4;
    u32[8] = 2;
    u32[9] = 0;
    await processSaveIpcRequest(store, i32, u32, bytes, scratch);
    expect(i32[3]).toBe(4);
    expect(new Uint8Array(bytes.subarray(SAVE_IPC_PAYLOAD_OFF, SAVE_IPC_PAYLOAD_OFF + 4))).toEqual(
      new Uint8Array([30, 40, 50, 60])
    );

    u32[1] = SAVE_OP_TRUNCATE;
    u32[8] = 3;
    u32[9] = 0;
    await processSaveIpcRequest(store, i32, u32, bytes, scratch);
    expect(i32[3]).toBe(0);

    setPaths("save:\\c\\p1\\data.bin", "save:\\c\\p1\\renamed.bin");
    u32[1] = SAVE_OP_RENAME;
    u32[2] = 1;
    await processSaveIpcRequest(store, i32, u32, bytes, scratch);
    expect(i32[3]).toBe(0);

    setPaths("save:\\c\\p1", "*.bin");
    u32[1] = SAVE_OP_READDIR;
    await processSaveIpcRequest(store, i32, u32, bytes, scratch);
    expect(i32[3]).toBeGreaterThan(0);
    const dirTxt = new TextDecoder().decode(new Uint8Array(bytes.subarray(SAVE_IPC_PAYLOAD_OFF, SAVE_IPC_PAYLOAD_OFF + i32[3])));
    expect(dirTxt).toBe("renamed.bin\t3\t0\n");

    setPaths("save:\\c\\p1");
    u32[1] = SAVE_OP_DELETE;
    u32[2] = 1;
    await processSaveIpcRequest(store, i32, u32, bytes, scratch);
    expect(i32[3]).toBe(0);
    expect((await store.manifest()).length).toBe(0);
    await store.closeAll();
  });

  it("preserves previous profile byte-for-byte on quota failure, short write, or commit error during importZip", async () => {
    const origBytes = new Uint8Array([0x46, 0x48, 0x31, 0x99, 0xaa, 0xbb, 0xcc, 0xdd]);
    const replacementZip = buildZipStore([
      { path: "c/00000001_slot/profile.bin", data: new Uint8Array([1, 2, 3, 4]) },
    ]);

    {
      const root = new MockDirNode("TESTNS");
      const store = new OpfsSaveStore(root);
      await store.seedFiles([{ path: "c/00000001_orig/save.bin", data: origBytes }]);
      const beforeManifest = await store.manifest();

      let failWrites = true;
      const origCreate = MockFileNode.prototype.createSyncAccessHandle;
      MockFileNode.prototype.createSyncAccessHandle = async function () {
        const h = await origCreate.call(this);
        const origWrite = h.write.bind(h);
        h.write = (buf, opts) => {
          if (failWrites) throw new Error("QuotaExceededError: simulated disk full");
          return origWrite(buf, opts);
        };
        return h;
      };
      try {
        await expect(store.importZip(replacementZip)).rejects.toThrow(/QuotaExceededError/);
      } finally {
        failWrites = false;
        MockFileNode.prototype.createSyncAccessHandle = origCreate;
      }
      expect(store.stats.syncHandlesOpened).toBe(store.stats.syncHandlesClosed);
      expect(await store.manifest()).toEqual(beforeManifest);
      expect(await store.read("c/00000001_orig/save.bin", 0, 16)).toEqual(origBytes);
      await store.closeAll();
      expect(store.stats.syncHandlesOpened).toBe(store.stats.syncHandlesClosed);
    }

    {
      const root = new MockDirNode("TESTNS");
      const store = new OpfsSaveStore(root);
      await store.seedFiles([{ path: "c/00000001_orig/save.bin", data: origBytes }]);
      const beforeManifest = await store.manifest();

      let injectShort = true;
      const origCreate = MockFileNode.prototype.createSyncAccessHandle;
      MockFileNode.prototype.createSyncAccessHandle = async function () {
        const h = await origCreate.call(this);
        const origWrite = h.write.bind(h);
        h.write = (buf, opts) => {
          if (injectShort) {
            const view = new Uint8Array(buf.buffer, buf.byteOffset, Math.min(1, buf.byteLength));
            return origWrite(view, opts);
          }
          return origWrite(buf, opts);
        };
        return h;
      };
      try {
        await expect(store.importZip(replacementZip)).rejects.toThrow(/Short OPFS write/);
      } finally {
        injectShort = false;
        MockFileNode.prototype.createSyncAccessHandle = origCreate;
      }
      expect(store.stats.syncHandlesOpened).toBe(store.stats.syncHandlesClosed);
      expect(await store.manifest()).toEqual(beforeManifest);
      expect(await store.read("c/00000001_orig/save.bin", 0, 16)).toEqual(origBytes);
      await store.closeAll();
      expect(store.stats.syncHandlesOpened).toBe(store.stats.syncHandlesClosed);
    }

    {
      const root = new MockDirNode("TESTNS");
      const store = new OpfsSaveStore(root);
      await store.seedFiles([{ path: "c/00000001_orig/save.bin", data: origBytes }]);
      const beforeManifest = await store.manifest();

      let writeCalls = 0;
      const origCreate = MockFileNode.prototype.createSyncAccessHandle;
      MockFileNode.prototype.createSyncAccessHandle = async function () {
        const h = await origCreate.call(this);
        const origWrite = h.write.bind(h);
        h.write = (buf, opts) => {
          writeCalls++;
          if (writeCalls >= 2) throw new Error("Simulated persistent commit I/O error");
          return origWrite(buf, opts);
        };
        return h;
      };
      try {
        await expect(store.importZip(replacementZip)).rejects.toThrow(/Simulated persistent commit I\/O error/);
      } finally {
        MockFileNode.prototype.createSyncAccessHandle = origCreate;
      }
      expect(writeCalls).toBe(2);
      expect(store.stats.syncHandlesOpened).toBe(store.stats.syncHandlesClosed);
      expect(await store.manifest()).toEqual(beforeManifest);
      expect(await store.read("c/00000001_orig/save.bin", 0, 16)).toEqual(origBytes);
      await store.closeAll();
      expect(store.stats.syncHandlesOpened).toBe(store.stats.syncHandlesClosed);
      const reloaded = new OpfsSaveStore(root);
      expect(await reloaded.manifest()).toEqual(beforeManifest);
      await reloaded.closeAll();
      expect(reloaded.stats.syncHandlesOpened).toBe(reloaded.stats.syncHandlesClosed);
    }

    {
      const root = new MockDirNode("TESTNS");
      const store = new OpfsSaveStore(root);
      await store.seedFiles([{ path: "c/00000001_orig/save.bin", data: origBytes }]);
      const beforeManifest = await store.manifest();
      await expect(store.importZip(buildZipStore([]))).rejects.toThrow(/contains no files/);
      expect(await store.manifest()).toEqual(beforeManifest);
    }

    {
      const root = new MockDirNode("TESTNS");
      const store = new OpfsSaveStore(root);
      const gen1Zip = buildZipStore([{ path: "c/00000001_g1/save.bin", data: origBytes }]);
      const res1 = await store.importZip(gen1Zip);
      const g2Dir = await root.getDirectoryHandle("__eh_gen_2__", { create: true });
      const g2File = await g2Dir.getFileHandle("partial.bin", { create: true });
      const fh = await g2File.createSyncAccessHandle();
      fh.write(new Uint8Array([9, 9, 9]), { at: 0 });
      fh.close();
      const badMarker = await root.getFileHandle("__eh_gen_2__.ok", { create: true });
      const mh = await badMarker.createSyncAccessHandle();
      mh.write(new TextEncoder().encode("EHGEN1:2:1:trunc"), { at: 0 });
      mh.close();

      const recovered = new OpfsSaveStore(root);
      expect(await recovered.manifest()).toEqual(res1.manifest);
      expect(await recovered.read("c/00000001_g1/save.bin", 0, 16)).toEqual(origBytes);
      await recovered.closeAll();
      expect(recovered.stats.syncHandlesOpened).toBe(recovered.stats.syncHandlesClosed);
    }
  });

  it("rejects short-read rename, failed-delete rename, and mkdir through an existing regular file", async () => {
    const root = new MockDirNode("TESTNS");
    const store = new OpfsSaveStore(root);
    const srcBytes = new Uint8Array([1, 2, 3]);
    await store.seedFiles([{ path: "src", data: srcBytes }]);

    const origCreate = MockFileNode.prototype.createSyncAccessHandle;
    MockFileNode.prototype.createSyncAccessHandle = async function () {
      const h = await origCreate.call(this);
      const origRead = h.read.bind(h);
      h.read = (buf, opts) => {
        const view = new Uint8Array(buf.buffer, buf.byteOffset, Math.min(1, buf.byteLength));
        return origRead(view, opts);
      };
      return h;
    };
    let renameShortOk = true;
    try {
      renameShortOk = await store.rename("src", "dst", true);
    } finally {
      MockFileNode.prototype.createSyncAccessHandle = origCreate;
    }
    expect(renameShortOk).toBe(false);
    expect((await store.stat("src", 1)).exists).toBe(true);
    expect(await store.read("src", 0, 8)).toEqual(srcBytes);
    expect((await store.stat("dst", 1)).exists).toBe(false);

    const origRemove = root.removeEntry.bind(root);
    root.removeEntry = async (name: string, opts?: { recursive?: boolean }) => {
      if (name === "src") throw new Error("Simulated delete failure");
      return origRemove(name, opts);
    };
    let renameDelFailOk = true;
    try {
      renameDelFailOk = await store.rename("src", "dst2", true);
    } finally {
      root.removeEntry = origRemove;
    }
    expect(renameDelFailOk).toBe(false);
    expect((await store.stat("src", 1)).exists).toBe(true);
    expect((await store.stat("dst2", 1)).exists).toBe(false);

    const mkRes = await store.stat("src/child", 0x103);
    expect(mkRes).toEqual({ exists: false, size: 0, isDir: false });
    expect((await store.stat("src/child", 1)).exists).toBe(false);
    await store.closeAll();
    expect(store.stats.syncHandlesOpened).toBe(store.stats.syncHandlesClosed);
  });

  it("enforces explicit namespace validation in OPFS save worker", () => {
    expect(() => sanitizeOpfsNamespace("")).toThrow(/requires an explicit namespace/);
    expect(() => sanitizeOpfsNamespace("   ")).toThrow(/requires an explicit namespace/);
    expect(sanitizeOpfsNamespace("TEST_TITLE_01")).toBe("TEST_TITLE_01");
  });
});
