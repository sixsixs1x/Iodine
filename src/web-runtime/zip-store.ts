export interface ZipEntry {
  path: string;
  data: Uint8Array;
}

export interface ZipParseOptions {
  maxTotalBytes?: number;
  maxEntries?: number;
  maxEntryBytes?: number;
}

const DEFAULT_MAX_TOTAL_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_ENTRIES = 2048;
const DEFAULT_MAX_ENTRY_BYTES = 32 * 1024 * 1024;

const SIG_LOCAL_FILE = 0x04034b50;
const SIG_CENTRAL_DIR = 0x02014b50;
const SIG_EOCD = 0x06054b50;

const FIXED_DOS_TIME = 0x0000;
const FIXED_DOS_DATE = ((2012 - 1980) << 9) | (10 << 5) | 23;

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) >>> 0 : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

export function crc32(data: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < data.length; i++) {
    c = CRC_TABLE[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function sanitizeZipPath(rawPath: string): string {
  if (typeof rawPath !== "string" || rawPath.length === 0) {
    throw new Error("ZIP entry path must be a non-empty string");
  }
  if (rawPath.length > 512) {
    throw new Error("ZIP entry path exceeds 512 characters");
  }
  for (let i = 0; i < rawPath.length; i++) {
    const code = rawPath.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) {
      throw new Error(`ZIP entry path contains control character (0x${code.toString(16)})`);
    }
  }
  const normalized = rawPath.replace(/\\/g, "/");
  if (normalized.startsWith("/") || normalized.endsWith("/")) {
    throw new Error(`ZIP entry path must be a relative file path: ${rawPath}`);
  }
  if (/^[a-zA-Z]:/.test(normalized)) {
    throw new Error(`ZIP entry path must not contain a drive prefix: ${rawPath}`);
  }
  const segments = normalized.split("/");
  for (const seg of segments) {
    if (seg.length === 0 || seg === "." || seg === "..") {
      throw new Error(`ZIP entry path contains unsafe segment '${seg}': ${rawPath}`);
    }
    if (seg.includes(":")) {
      throw new Error(`ZIP entry path contains ':' in segment '${seg}': ${rawPath}`);
    }
  }
  return segments.join("/");
}

function validateDirectoryPath(rawDirPath: string): void {
  const trimmed = rawDirPath.replace(/\\/g, "/").replace(/\/+$/, "");
  if (trimmed.length === 0) {
    throw new Error(`ZIP directory entry path is empty or root: ${rawDirPath}`);
  }
  sanitizeZipPath(trimmed);
}

export function buildZipStore(entries: readonly ZipEntry[]): Uint8Array {
  const enc = new TextEncoder();
  const seenLower = new Set<string>();
  const prepared = entries
    .map((e) => {
      const cleanPath = sanitizeZipPath(e.path);
      const lower = cleanPath.toLowerCase();
      if (seenLower.has(lower)) {
        throw new Error(`Duplicate ZIP entry path (case-insensitive): ${cleanPath}`);
      }
      seenLower.add(lower);
      const nameBytes = enc.encode(cleanPath);
      if (nameBytes.length > 0xffff) {
        throw new Error(`ZIP entry UTF-8 filename too long: ${cleanPath}`);
      }
      const data = e.data instanceof Uint8Array ? e.data : new Uint8Array(e.data);
      return {
        path: cleanPath,
        nameBytes,
        data,
        crc: crc32(data),
      };
    })
    .sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));

  if (prepared.length > 0xffff) {
    throw new Error(`ZIP entry count exceeds 65535: ${prepared.length}`);
  }

  let totalLocalBytes = 0;
  let totalCdBytes = 0;
  for (const p of prepared) {
    totalLocalBytes += 30 + p.nameBytes.length + p.data.length;
    totalCdBytes += 46 + p.nameBytes.length;
  }
  const totalBytes = totalLocalBytes + totalCdBytes + 22;
  if (totalBytes > 0xffffffff) {
    throw new Error(`ZIP archive exceeds 4 GiB ZIP32 limit: ${totalBytes}`);
  }

  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  const localOffsets = new Uint32Array(prepared.length);

  let pos = 0;
  for (let i = 0; i < prepared.length; i++) {
    const p = prepared[i];
    localOffsets[i] = pos;
    dv.setUint32(pos + 0, SIG_LOCAL_FILE, true);
    dv.setUint16(pos + 4, 20, true);
    dv.setUint16(pos + 6, 0x0800, true);
    dv.setUint16(pos + 8, 0, true);
    dv.setUint16(pos + 10, FIXED_DOS_TIME, true);
    dv.setUint16(pos + 12, FIXED_DOS_DATE, true);
    dv.setUint32(pos + 14, p.crc, true);
    dv.setUint32(pos + 18, p.data.length, true);
    dv.setUint32(pos + 22, p.data.length, true);
    dv.setUint16(pos + 26, p.nameBytes.length, true);
    dv.setUint16(pos + 28, 0, true);
    out.set(p.nameBytes, pos + 30);
    pos += 30 + p.nameBytes.length;
    out.set(p.data, pos);
    pos += p.data.length;
  }

  const cdStart = pos;
  for (let i = 0; i < prepared.length; i++) {
    const p = prepared[i];
    dv.setUint32(pos + 0, SIG_CENTRAL_DIR, true);
    dv.setUint16(pos + 4, 20, true);
    dv.setUint16(pos + 6, 20, true);
    dv.setUint16(pos + 8, 0x0800, true);
    dv.setUint16(pos + 10, 0, true);
    dv.setUint16(pos + 12, FIXED_DOS_TIME, true);
    dv.setUint16(pos + 14, FIXED_DOS_DATE, true);
    dv.setUint32(pos + 16, p.crc, true);
    dv.setUint32(pos + 20, p.data.length, true);
    dv.setUint32(pos + 24, p.data.length, true);
    dv.setUint16(pos + 28, p.nameBytes.length, true);
    dv.setUint16(pos + 30, 0, true);
    dv.setUint16(pos + 32, 0, true);
    dv.setUint16(pos + 34, 0, true);
    dv.setUint16(pos + 36, 0, true);
    dv.setUint32(pos + 38, 0, true);
    dv.setUint32(pos + 42, localOffsets[i], true);
    out.set(p.nameBytes, pos + 46);
    pos += 46 + p.nameBytes.length;
  }

  const cdSize = pos - cdStart;
  dv.setUint32(pos + 0, SIG_EOCD, true);
  dv.setUint16(pos + 4, 0, true);
  dv.setUint16(pos + 6, 0, true);
  dv.setUint16(pos + 8, prepared.length, true);
  dv.setUint16(pos + 10, prepared.length, true);
  dv.setUint32(pos + 12, cdSize, true);
  dv.setUint32(pos + 16, cdStart, true);
  dv.setUint16(pos + 20, 0, true);
  return out;
}

export function parseZipStore(bytes: Uint8Array, opts: ZipParseOptions = {}): ZipEntry[] {
  const maxTotalBytes = opts.maxTotalBytes ?? DEFAULT_MAX_TOTAL_BYTES;
  const maxEntries = opts.maxEntries ?? DEFAULT_MAX_ENTRIES;
  const maxEntryBytes = opts.maxEntryBytes ?? DEFAULT_MAX_ENTRY_BYTES;

  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 22) {
    throw new Error("Invalid ZIP: buffer too small for End of Central Directory");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const minEocd = Math.max(0, bytes.byteLength - (22 + 0xffff));
  let eocdPos = -1;
  for (let p = bytes.byteLength - 22; p >= minEocd; p--) {
    if (dv.getUint32(p, true) === SIG_EOCD) {
      const commentLen = dv.getUint16(p + 20, true);
      if (p + 22 + commentLen === bytes.byteLength) {
        eocdPos = p;
        break;
      }
    }
  }
  if (eocdPos < 0) {
    throw new Error("Invalid ZIP: End of Central Directory record not found");
  }

  const diskNum = dv.getUint16(eocdPos + 4, true);
  const cdDisk = dv.getUint16(eocdPos + 6, true);
  const diskEntries = dv.getUint16(eocdPos + 8, true);
  const totalEntries = dv.getUint16(eocdPos + 10, true);
  const cdSize = dv.getUint32(eocdPos + 12, true);
  const cdOffset = dv.getUint32(eocdPos + 16, true);

  if (diskNum !== 0 || cdDisk !== 0 || diskEntries !== totalEntries) {
    throw new Error("Invalid ZIP: multi-disk archives are not supported");
  }
  if (totalEntries > maxEntries) {
    throw new Error(`Invalid ZIP: entry count ${totalEntries} exceeds limit ${maxEntries}`);
  }
  if (cdOffset + cdSize > eocdPos) {
    throw new Error("Invalid ZIP: Central Directory extends past EOCD");
  }

  const dec = new TextDecoder("utf-8", { fatal: true });
  const entries: ZipEntry[] = [];
  const seenLower = new Set<string>();
  let totalPayload = 0;
  let cdPos = cdOffset;

  for (let i = 0; i < totalEntries; i++) {
    if (cdPos + 46 > cdOffset + cdSize) {
      throw new Error(`Invalid ZIP: truncated Central Directory at entry ${i}`);
    }
    if (dv.getUint32(cdPos, true) !== SIG_CENTRAL_DIR) {
      throw new Error(`Invalid ZIP: bad Central Directory signature at entry ${i}`);
    }
    const flags = dv.getUint16(cdPos + 8, true);
    const method = dv.getUint16(cdPos + 10, true);
    const expectedCrc = dv.getUint32(cdPos + 16, true);
    const compSize = dv.getUint32(cdPos + 20, true);
    const uncompSize = dv.getUint32(cdPos + 24, true);
    const nameLen = dv.getUint16(cdPos + 28, true);
    const extraLen = dv.getUint16(cdPos + 30, true);
    const commentLen = dv.getUint16(cdPos + 32, true);
    const localOff = dv.getUint32(cdPos + 42, true);

    if ((flags & 0x0001) !== 0) {
      throw new Error(`Invalid ZIP: encrypted entry ${i} is not supported`);
    }
    if (method !== 0) {
      throw new Error(`Invalid ZIP: unsupported compression method ${method} (only STORE/0 allowed)`);
    }
    if (compSize !== uncompSize) {
      throw new Error(`Invalid ZIP: STORE entry ${i} compressed size (${compSize}) != uncompressed (${uncompSize})`);
    }
    if (uncompSize > maxEntryBytes) {
      throw new Error(`Invalid ZIP: entry ${i} size ${uncompSize} exceeds limit ${maxEntryBytes}`);
    }
    totalPayload += uncompSize;
    if (totalPayload > maxTotalBytes) {
      throw new Error(`Invalid ZIP: total extracted size exceeds limit ${maxTotalBytes}`);
    }
    if (cdPos + 46 + nameLen + extraLen + commentLen > cdOffset + cdSize) {
      throw new Error(`Invalid ZIP: Central Directory record ${i} overflows directory bounds`);
    }

    const rawName = dec.decode(bytes.subarray(cdPos + 46, cdPos + 46 + nameLen));
    cdPos += 46 + nameLen + extraLen + commentLen;

    if (localOff + 30 > cdOffset) {
      throw new Error(`Invalid ZIP: local header for '${rawName}' out of bounds`);
    }
    if (dv.getUint32(localOff, true) !== SIG_LOCAL_FILE) {
      throw new Error(`Invalid ZIP: bad local file signature for '${rawName}'`);
    }
    const localMethod = dv.getUint16(localOff + 8, true);
    const localNameLen = dv.getUint16(localOff + 26, true);
    const localExtraLen = dv.getUint16(localOff + 28, true);
    if (localMethod !== 0) {
      throw new Error(`Invalid ZIP: local header method mismatch for '${rawName}'`);
    }
    const dataStart = localOff + 30 + localNameLen + localExtraLen;
    if (dataStart + uncompSize > cdOffset) {
      throw new Error(`Invalid ZIP: local payload for '${rawName}' extends past Central Directory`);
    }
    const localName = dec.decode(bytes.subarray(localOff + 30, localOff + 30 + localNameLen));
    if (localName !== rawName) {
      throw new Error(`Invalid ZIP: local filename '${localName}' mismatches CD '${rawName}'`);
    }

    if (rawName.endsWith("/") || rawName.endsWith("\\")) {
      validateDirectoryPath(rawName);
      if (uncompSize !== 0) {
        throw new Error(`Invalid ZIP: directory entry '${rawName}' has non-zero payload`);
      }
      continue;
    }

    const cleanPath = sanitizeZipPath(rawName);
    const lower = cleanPath.toLowerCase();
    if (seenLower.has(lower)) {
      throw new Error(`Invalid ZIP: duplicate path '${cleanPath}'`);
    }
    seenLower.add(lower);

    const payload = new Uint8Array(uncompSize);
    payload.set(bytes.subarray(dataStart, dataStart + uncompSize));
    const gotCrc = crc32(payload);
    if (gotCrc !== expectedCrc) {
      throw new Error(
        `Invalid ZIP: CRC-32 mismatch for '${cleanPath}' (got 0x${gotCrc.toString(16)}, expected 0x${expectedCrc.toString(16)})`
      );
    }

    entries.push({ path: cleanPath, data: payload });
  }

  return entries;
}
