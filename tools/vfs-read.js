import fs from "node:fs";

export function readExactSync(fd, length, offset, readSyncFn = fs.readSync) {
  const len = Math.max(0, Math.floor(Number(length) || 0));
  const off = Math.max(0, Math.floor(Number(offset) || 0));
  if (len === 0) return Buffer.alloc(0);
  const buf = Buffer.allocUnsafe(len);
  let total = 0;
  try {
    while (total < len) {
      const want = len - total;
      const n = readSyncFn(fd, buf, total, want, off + total);
      if (typeof n !== "number" || !Number.isFinite(n) || n < 0 || n > want) {
        return null;
      }
      if (n === 0) break;
      total += n;
    }
  } catch {
    return null;
  }
  return total === len ? buf : buf.subarray(0, total);
}

export async function readExactAsync(fileHandle, length, offset, readFn) {
  const len = Math.max(0, Math.floor(Number(length) || 0));
  const off = Math.max(0, Math.floor(Number(offset) || 0));
  if (len === 0) return Buffer.alloc(0);
  const buf = Buffer.allocUnsafe(len);
  let total = 0;
  try {
    while (total < len) {
      const want = len - total;
      const res = readFn
        ? await readFn(fileHandle, buf, total, want, off + total)
        : await fileHandle.read(buf, total, want, off + total);
      const n = typeof res === "number" ? res : res?.bytesRead;
      if (typeof n !== "number" || !Number.isFinite(n) || n < 0 || n > want) {
        return null;
      }
      if (n === 0) break;
      total += n;
    }
  } catch {
    return null;
  }
  return total === len ? buf : buf.subarray(0, total);
}
