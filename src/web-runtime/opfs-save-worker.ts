import {
  OpfsSaveStore,
  type OpfsDirHandleLike,
  type SaveManifestEntry,
  type SaveStoreStats,
} from "./opfs-save-store";
import { parseZipStore, type ZipEntry } from "./zip-store";

export function sanitizeOpfsNamespace(namespace: string): string {
  const raw = (namespace || "").trim();
  if (!raw) {
    throw new Error("OPFS save worker requires an explicit namespace from title config");
  }
  const safeNs = raw.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 64);
  if (!safeNs) {
    throw new Error("OPFS save worker namespace sanitized to empty string");
  }
  return safeNs;
}

export const SAVE_IPC_STATE_DETACHED = -1;
export const SAVE_IPC_STATE_IDLE = 0;
export const SAVE_IPC_STATE_REQ = 1;
export const SAVE_IPC_STATE_RESP = 2;

export const SAVE_OP_STAT_OPEN = 1;
export const SAVE_OP_READ = 2;
export const SAVE_OP_WRITE = 3;
export const SAVE_OP_READDIR = 4;
export const SAVE_OP_FLUSH = 5;
export const SAVE_OP_TRUNCATE = 6;
export const SAVE_OP_DELETE = 7;
export const SAVE_OP_RENAME = 8;

export const SAVE_IPC_PATH1_OFF = 48;
export const SAVE_IPC_PATH2_OFF = 560;
export const SAVE_IPC_PATH_CAP = 512;
export const SAVE_IPC_PAYLOAD_OFF = 1088;
export const SAVE_IPC_PAYLOAD_CAP = 262144;
export const SAVE_IPC_TOTAL_BYTES = SAVE_IPC_PAYLOAD_OFF + SAVE_IPC_PAYLOAD_CAP;

const textDec = new TextDecoder("utf-8");
const textEnc = new TextEncoder();

function readU64FromU32(u32: Uint32Array, idxLo: number): number {
  const lo = u32[idxLo] >>> 0;
  const hi = u32[idxLo + 1] >>> 0;
  return hi * 4294967296 + lo;
}

function writeU64ToU32(u32: Uint32Array, idxLo: number, val: number): void {
  const safe = Math.max(0, Math.floor(val));
  u32[idxLo] = safe >>> 0;
  u32[idxLo + 1] = Math.floor(safe / 4294967296) >>> 0;
}

function readUtf8FromIpc(bytes: Uint8Array, off: number, len: number): string {
  const clamped = Math.min(Math.max(0, len >>> 0), SAVE_IPC_PATH_CAP);
  if (clamped === 0) return "";
  const copy = new Uint8Array(clamped);
  copy.set(bytes.subarray(off, off + clamped));
  return textDec.decode(copy);
}

export async function processSaveIpcRequest(
  store: OpfsSaveStore,
  i32: Int32Array,
  u32: Uint32Array,
  bytes: Uint8Array,
  scratch: Uint8Array
): Promise<void> {
  const op = u32[1] >>> 0;
  const arg0 = u32[2] >>> 0;
  const path1 = readUtf8FromIpc(bytes, SAVE_IPC_PATH1_OFF, u32[5] >>> 0);
  const path2 = readUtf8FromIpc(bytes, SAVE_IPC_PATH2_OFF, u32[6] >>> 0);
  const offset64 = readU64FromU32(u32, 8);

  let res0 = -1;
  let res1 = 0;
  let res64 = 0;

  try {
    if (op === SAVE_OP_STAT_OPEN) {
      const st = await store.stat(path1, arg0);
      if (st.exists) {
        res0 = 0;
        res1 = st.isDir ? 1 : 0;
        res64 = st.size;
      } else {
        res0 = -1;
      }
    } else if (op === SAVE_OP_READ) {
      const reqLen = Math.min(arg0, SAVE_IPC_PAYLOAD_CAP);
      const data = await store.read(path1, offset64, reqLen);
      if (data !== null) {
        bytes.set(data, SAVE_IPC_PAYLOAD_OFF);
        res0 = data.byteLength;
      } else {
        res0 = -1;
      }
    } else if (op === SAVE_OP_WRITE) {
      const reqLen = Math.min(arg0, SAVE_IPC_PAYLOAD_CAP);
      const copy = scratch.subarray(0, reqLen);
      copy.set(bytes.subarray(SAVE_IPC_PAYLOAD_OFF, SAVE_IPC_PAYLOAD_OFF + reqLen));
      res0 = await store.write(path1, offset64, copy);
    } else if (op === SAVE_OP_READDIR) {
      const listing = await store.readdir(path1, path2 || "*");
      const encoded = textEnc.encode(listing);
      const n = Math.min(encoded.byteLength, SAVE_IPC_PAYLOAD_CAP);
      bytes.set(encoded.subarray(0, n), SAVE_IPC_PAYLOAD_OFF);
      res0 = n;
    } else if (op === SAVE_OP_FLUSH) {
      await store.flush(path1);
      res0 = 0;
    } else if (op === SAVE_OP_TRUNCATE) {
      res0 = (await store.truncate(path1, offset64)) ? 0 : -1;
    } else if (op === SAVE_OP_DELETE) {
      res0 = (await store.deletePath(path1, arg0 !== 0)) ? 0 : -1;
    } else if (op === SAVE_OP_RENAME) {
      res0 = (await store.rename(path1, path2, arg0 !== 0)) ? 0 : -1;
    }
  } catch {
    res0 = -1;
  }

  i32[3] = res0;
  u32[4] = res1 >>> 0;
  writeU64ToU32(u32, 10, res64);
}

if (typeof self !== "undefined" && typeof (self as unknown as { postMessage?: unknown }).postMessage === "function") {
  let store: OpfsSaveStore | null = null;
  let i32: Int32Array | null = null;
  let u32: Uint32Array | null = null;
  let ipcBytes: Uint8Array | null = null;
  let running = false;
  let opChain: Promise<void> = Promise.resolve();
  const writeScratch = new Uint8Array(SAVE_IPC_PAYLOAD_CAP);

  const enqueueOp = <T>(fn: () => Promise<T>): Promise<T> => {
    const next = opChain.then(fn, fn);
    opChain = next.then(
      () => undefined,
      () => undefined
    );
    return next;
  };

  async function waitForStateChange(arr: Int32Array, expected: number): Promise<void> {
    const waitAsyncFn = (
      Atomics as unknown as {
        waitAsync?: (
          typedArray: Int32Array,
          index: number,
          value: number,
          timeout?: number
        ) => { async: boolean; value: Promise<string> | string };
      }
    ).waitAsync;
    if (typeof waitAsyncFn === "function") {
      const res = waitAsyncFn(arr, 0, expected, 250);
      if (res.async) await res.value;
    } else {
      await new Promise((r) => setTimeout(r, 1));
    }
  }

  async function runIpcLoop(): Promise<void> {
    while (running && store && i32 && u32 && ipcBytes) {
      const st = Atomics.load(i32, 0);
      if (st === SAVE_IPC_STATE_DETACHED) break;
      if (st === SAVE_IPC_STATE_REQ) {
        const localStore = store;
        const localI32 = i32;
        const localU32 = u32;
        const localBytes = ipcBytes;
        await enqueueOp(async () => {
          await processSaveIpcRequest(localStore, localI32, localU32, localBytes, writeScratch);
        });
        if (!running) break;
        Atomics.store(localI32, 0, SAVE_IPC_STATE_RESP);
        Atomics.notify(localI32, 0, 1);
        while (running && Atomics.load(localI32, 0) === SAVE_IPC_STATE_RESP) {
          await waitForStateChange(localI32, SAVE_IPC_STATE_RESP);
        }
        continue;
      }
      await waitForStateChange(i32, st);
    }
  }

  async function openOpfsNamespace(namespace: string): Promise<OpfsSaveStore> {
    const storage = (navigator as Navigator & { storage?: { getDirectory?: () => Promise<OpfsDirHandleLike> } })
      .storage;
    if (!storage || typeof storage.getDirectory !== "function") {
      throw new Error("OPFS navigator.storage.getDirectory is unavailable");
    }
    const safeNs = sanitizeOpfsNamespace(namespace);
    const opfsRoot = (await storage.getDirectory()) as unknown as OpfsDirHandleLike;
    const savesRoot = await opfsRoot.getDirectoryHandle("iodine-saves", { create: true });
    const titleRoot = await savesRoot.getDirectoryHandle(safeNs, { create: true });
    return new OpfsSaveStore(titleRoot);
  }

  self.onmessage = async (ev: MessageEvent) => {
    const msg = ev.data as {
      type: string;
      reqId?: number;
      namespace?: string;
      wasmBuffer?: SharedArrayBuffer;
      ipcByteOffset?: number;
      zipBuffer?: ArrayBuffer;
      entries?: Array<{ path: string; buffer: ArrayBuffer }>;
    };
    const reqId = msg.reqId;

    try {
      if (msg.type === "init") {
        store = await openOpfsNamespace(msg.namespace ?? "");
        if (msg.wasmBuffer && typeof msg.ipcByteOffset === "number" && msg.ipcByteOffset > 0) {
          i32 = new Int32Array(msg.wasmBuffer, msg.ipcByteOffset, 16);
          u32 = new Uint32Array(msg.wasmBuffer, msg.ipcByteOffset, 16);
          ipcBytes = new Uint8Array(msg.wasmBuffer, msg.ipcByteOffset, SAVE_IPC_TOTAL_BYTES);
          running = true;
          Atomics.store(i32, 0, SAVE_IPC_STATE_IDLE);
          Atomics.notify(i32, 0, 1);
          void runIpcLoop();
        }
        const manifest = await enqueueOp(() => store!.manifest());
        self.postMessage({ type: "ready", reqId, ok: true, fileCount: manifest.length, manifest });
        return;
      }

      if (!store) {
        self.postMessage({ type: "result", reqId, ok: false, error: "OPFS save store not initialized" });
        return;
      }

      if (msg.type === "exportZip") {
        const res = await enqueueOp(() => store!.exportZip());
        const outBuf = res.zipBytes.buffer.slice(
          res.zipBytes.byteOffset,
          res.zipBytes.byteOffset + res.zipBytes.byteLength
        );
        self.postMessage(
          {
            type: "result",
            reqId,
            ok: true,
            zipBuffer: outBuf,
            fileCount: res.fileCount,
            totalBytes: res.totalBytes,
            manifest: res.manifest,
          },
          [outBuf] as unknown as WindowPostMessageOptions
        );
      } else if (msg.type === "validateZip") {
        if (!msg.zipBuffer) throw new Error("Missing zipBuffer");
        const parsed = parseZipStore(new Uint8Array(msg.zipBuffer));
        if (parsed.length === 0) throw new Error("Save backup ZIP contains no files");
        let totalBytes = 0;
        for (const e of parsed) {
          const topSeg = e.path.toLowerCase().split("/")[0] || "";
          if (topSeg === "__eh_import_stage__" || topSeg.startsWith("__eh_gen_")) {
            throw new Error(`Reserved internal staging path forbidden: ${e.path}`);
          }
          totalBytes += e.data.byteLength;
        }
        self.postMessage({
          type: "result",
          reqId,
          ok: true,
          fileCount: parsed.length,
          totalBytes,
        });
      } else if (msg.type === "detachIpc") {
        running = false;
        if (i32) {
          Atomics.store(i32, 0, SAVE_IPC_STATE_DETACHED);
          Atomics.notify(i32, 0, 1);
        }
        await enqueueOp(() => store!.closeAll());
        self.postMessage({ type: "result", reqId, ok: true });
      } else if (msg.type === "importZip") {
        if (!msg.zipBuffer) throw new Error("Missing zipBuffer");
        const zipBytes = new Uint8Array(msg.zipBuffer);
        const res = await enqueueOp(() => store!.importZip(zipBytes));
        self.postMessage({
          type: "result",
          reqId,
          ok: true,
          fileCount: res.fileCount,
          totalBytes: res.totalBytes,
          manifest: res.manifest,
        });
      } else if (msg.type === "seedFiles") {
        const list: ZipEntry[] = (msg.entries || []).map((e) => ({
          path: e.path,
          data: new Uint8Array(e.buffer),
        }));
        const res = await enqueueOp(() => store!.seedFiles(list));
        self.postMessage({
          type: "result",
          reqId,
          ok: true,
          fileCount: res.fileCount,
          totalBytes: res.totalBytes,
          manifest: res.manifest,
        });
      } else if (msg.type === "manifest") {
        const manifest: SaveManifestEntry[] = await enqueueOp(() => store!.manifest());
        self.postMessage({ type: "result", reqId, ok: true, manifest });
      } else if (msg.type === "wipeAll") {
        await enqueueOp(() => store!.wipeAll());
        self.postMessage({ type: "result", reqId, ok: true });
      } else if (msg.type === "flush") {
        await enqueueOp(() => store!.flush());
        self.postMessage({ type: "result", reqId, ok: true });
      } else if (msg.type === "stats") {
        const stats: SaveStoreStats = { ...store.stats };
        self.postMessage({ type: "result", reqId, ok: true, stats });
      } else if (msg.type === "stop") {
        running = false;
        if (i32) {
          Atomics.store(i32, 0, SAVE_IPC_STATE_DETACHED);
          Atomics.notify(i32, 0, 1);
        }
        await enqueueOp(() => store!.closeAll());
        self.postMessage({ type: "result", reqId, ok: true });
      } else {
        self.postMessage({ type: "result", reqId, ok: false, error: `Unknown save worker op: ${msg.type}` });
      }
    } catch (err) {
      self.postMessage({
        type: msg.type === "init" ? "error" : "result",
        reqId,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  };
}
