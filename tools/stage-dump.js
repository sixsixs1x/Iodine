#!/usr/bin/env node

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { assertInsideDir } from "./toolchain.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const TITLE_CONFIG = JSON.parse(fs.readFileSync(path.join(ROOT, "title-config.json"), "utf8"));
const EXPECTED = TITLE_CONFIG.expectedDump || {};
const EXPECTED_TITLE_ID = String(EXPECTED.titleId || TITLE_CONFIG.titleId || "").toUpperCase();

const STAGING_ROOT = path.resolve(ROOT, "assets-staging");
const BUILD_ROOT = path.resolve(ROOT, "build");
const DEFAULT_DUMP_DIR = process.env.IODINE_DUMP_DIR || ROOT;

const XGD3_CANDIDATE_PARTITIONS = [0x02080000, 0x0fd90000, 0x00000000];
const XGD3_MAGIC = EXPECTED.xgd3Magic || "MICROSOFT*XBOX*MEDIA";
const XDFS_SECTOR_SIZE = 2048;

function assertInsideGitignored(targetPath, allowedRoot) {
  const subdir = path.relative(ROOT, allowedRoot);
  return assertInsideDir(ROOT, subdir, targetPath);
}

function sha256Buffer(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex").toUpperCase();
}

function sha256File(filePath) {
  const hash = crypto.createHash("sha256");
  const fd = fs.openSync(filePath, "r");
  const buf = Buffer.allocUnsafe(1024 * 1024);
  try {
    let offset = 0;
    for (;;) {
      const n = fs.readSync(fd, buf, 0, buf.length, offset);
      if (n <= 0) break;
      hash.update(n === buf.length ? buf : buf.subarray(0, n));
      offset += n;
    }
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest("hex").toUpperCase();
}

function readExact(fd, position, length) {
  const buf = Buffer.allocUnsafe(length);
  let done = 0;
  while (done < length) {
    const n = fs.readSync(fd, buf, done, length - done, position + done);
    if (n <= 0) {
      throw new Error(`Unexpected EOF reading ${length} bytes at offset 0x${position.toString(16)}`);
    }
    done += n;
  }
  return buf;
}

function formatXexVersion(v) {
  return `${(v >>> 28) & 0xf}.${(v >>> 24) & 0xf}.${(v >>> 8) & 0xffff}.${v & 0xff}`;
}

function formatRegionMask(mask) {
  if (mask === 0xffffffff) return "Region-Free (0xFFFFFFFF)";
  const flags = [];
  if (mask & 0x000000ff) flags.push("NTSC/U");
  if (mask & 0x0000ff00) flags.push("NTSC/J");
  if (mask & 0x00ff0000) flags.push("PAL");
  return `${flags.join("+") || "Custom"} (0x${mask.toString(16).toUpperCase().padStart(8, "0")})`;
}

export function parseXex2ExecutionInfo(buf) {
  if (buf.length < 24 || buf.subarray(0, 4).toString("ascii") !== "XEX2") {
    throw new Error("Not a valid XEX2 image");
  }
  const moduleFlags = buf.readUInt32BE(4);
  const headerSize = buf.readUInt32BE(8);
  const securityOffset = buf.readUInt32BE(16);
  const optCount = buf.readUInt32BE(20);
  if (24 + optCount * 8 > headerSize || headerSize > buf.length) {
    throw new Error("Invalid XEX2 optional header table bounds");
  }
  let execOffset = -1;
  let deltaDescOffset = -1;
  for (let i = 0; i < optCount; i++) {
    const key = buf.readUInt32BE(24 + i * 8);
    const val = buf.readUInt32BE(28 + i * 8);
    if (key === 0x00040006) execOffset = val;
    if (key === 0x000005ff) deltaDescOffset = val;
  }
  if (execOffset < 0 || execOffset + 24 > headerSize) {
    throw new Error("Missing XEX2 execution info header (0x40006)");
  }
  const mediaId = buf.readUInt32BE(execOffset).toString(16).toUpperCase().padStart(8, "0");
  const versionRaw = buf.readUInt32BE(execOffset + 4);
  const baseVersionRaw = buf.readUInt32BE(execOffset + 8);
  const titleId = buf.readUInt32BE(execOffset + 12).toString(16).toUpperCase().padStart(8, "0");
  const discNum = buf.readUInt8(execOffset + 21);
  const discCount = buf.readUInt8(execOffset + 22);

  let regionMask = null;
  let region = "Unknown";
  if (securityOffset > 0 && securityOffset + 0x17c <= buf.length) {
    regionMask = buf.readUInt32BE(securityOffset + 0x178);
    region = formatRegionMask(regionMask);
  }

  let deltaPatch = null;
  if (deltaDescOffset > 0 && deltaDescOffset + 16 <= headerSize) {
    const descSize = buf.readUInt32BE(deltaDescOffset);
    const targetVerRaw = buf.readUInt32BE(deltaDescOffset + 4);
    const sourceVerRaw = buf.readUInt32BE(deltaDescOffset + 8);
    deltaPatch = {
      descSize,
      targetVersionHex: targetVerRaw.toString(16).toUpperCase().padStart(8, "0"),
      targetVersion: formatXexVersion(targetVerRaw),
      sourceVersionHex: sourceVerRaw.toString(16).toUpperCase().padStart(8, "0"),
      sourceVersion: formatXexVersion(sourceVerRaw),
    };
  }

  return {
    titleId,
    mediaId,
    moduleFlags: `0x${moduleFlags.toString(16).toUpperCase().padStart(8, "0")}`,
    versionHex: versionRaw.toString(16).toUpperCase().padStart(8, "0"),
    version: formatXexVersion(versionRaw),
    baseVersionHex: baseVersionRaw.toString(16).toUpperCase().padStart(8, "0"),
    baseVersion: formatXexVersion(baseVersionRaw),
    discNum,
    discCount,
    regionMask: regionMask !== null ? `0x${regionMask.toString(16).toUpperCase().padStart(8, "0")}` : null,
    region,
    deltaPatch,
  };
}

export function parseXexpPatchInfo(buf) {
  if (buf.length < 24 || buf.subarray(0, 4).toString("ascii") !== "XEX2") {
    throw new Error("Not a valid XEX2/XEXP image");
  }
  const moduleFlags = buf.readUInt32BE(4);
  const headerSize = buf.readUInt32BE(8);
  const optCount = buf.readUInt32BE(20);
  if (24 + optCount * 8 > headerSize || headerSize > buf.length) {
    throw new Error("Invalid XEXP optional header table bounds");
  }
  let deltaDescOffset = -1;
  let execOffset = -1;
  for (let i = 0; i < optCount; i++) {
    const key = buf.readUInt32BE(24 + i * 8);
    const val = buf.readUInt32BE(28 + i * 8);
    if (key === 0x000005ff) deltaDescOffset = val;
    if (key === 0x00040006) execOffset = val;
  }
  if (deltaDescOffset < 0 || deltaDescOffset + 12 > headerSize) {
    throw new Error("Missing XEXP delta patch descriptor (0x000005FF)");
  }
  const descSize = buf.readUInt32BE(deltaDescOffset);
  const targetVerRaw = buf.readUInt32BE(deltaDescOffset + 4);
  const sourceVerRaw = buf.readUInt32BE(deltaDescOffset + 8);
  let titleId = null;
  let mediaId = null;
  if (execOffset >= 0 && execOffset + 16 <= headerSize) {
    mediaId = buf.readUInt32BE(execOffset).toString(16).toUpperCase().padStart(8, "0");
    titleId = buf.readUInt32BE(execOffset + 12).toString(16).toUpperCase().padStart(8, "0");
  }
  return {
    moduleFlags: `0x${moduleFlags.toString(16).toUpperCase().padStart(8, "0")}`,
    descSize,
    targetVersionHex: targetVerRaw.toString(16).toUpperCase().padStart(8, "0"),
    version: formatXexVersion(targetVerRaw),
    sourceVersionHex: sourceVerRaw.toString(16).toUpperCase().padStart(8, "0"),
    baseVersion: formatXexVersion(sourceVerRaw),
    titleId,
    mediaId,
  };
}

export function indexXgd3Iso(isoPath) {
  const stat = fs.statSync(isoPath);
  const fd = fs.openSync(isoPath, "r");
  try {
    let partitionOffset = -1;
    for (const candidate of XGD3_CANDIDATE_PARTITIONS) {
      const headerOff = candidate + 32 * XDFS_SECTOR_SIZE;
      if (headerOff + XDFS_SECTOR_SIZE > stat.size) continue;
      const probe = readExact(fd, headerOff, 48);
      if (probe.subarray(0, 20).toString("ascii") === XGD3_MAGIC) {
        partitionOffset = candidate;
        break;
      }
    }
    if (partitionOffset < 0) {
      throw new Error(`No XGD3/XDFS volume header found in ${isoPath}`);
    }

    const volHdr = readExact(fd, partitionOffset + 32 * XDFS_SECTOR_SIZE, XDFS_SECTOR_SIZE);
    const rootSector = volHdr.readUInt32LE(20);
    const rootSize = volHdr.readUInt32LE(24);

    const files = [];
    const stack = [{ prefix: "", sector: rootSector, size: rootSize }];

    while (stack.length > 0) {
      const dir = stack.pop();
      if (dir.size === 0) continue;
      const dirBuf = readExact(fd, partitionOffset + dir.sector * XDFS_SECTOR_SIZE, dir.size);
      const nodeStack = [0];
      const visited = new Set();

      while (nodeStack.length > 0) {
        const off = nodeStack.pop();
        if (off === 0 && visited.has(0)) continue;
        if (visited.has(off)) continue;
        if (off + 14 > dirBuf.length) continue;
        visited.add(off);

        const left = dirBuf.readUInt16LE(off) * 4;
        const right = dirBuf.readUInt16LE(off + 2) * 4;
        const sector = dirBuf.readUInt32LE(off + 4);
        const size = dirBuf.readUInt32LE(off + 8);
        const attrs = dirBuf.readUInt8(off + 12);
        const nameLen = dirBuf.readUInt8(off + 13);
        const name = dirBuf.subarray(off + 14, off + 14 + nameLen).toString("latin1");

        if (right !== 0 && right < dirBuf.length) nodeStack.push(right);
        if (left !== 0 && left < dirBuf.length) nodeStack.push(left);

        const relPath = dir.prefix ? `${dir.prefix}/${name}` : name;
        if ((attrs & 0x10) !== 0) {
          stack.push({ prefix: relPath, sector, size });
        } else {
          files.push({
            path: relPath,
            offset: partitionOffset + sector * XDFS_SECTOR_SIZE,
            size,
          });
        }
      }
    }

    files.sort((a, b) => a.path.localeCompare(b.path));
    return {
      isoSize: stat.size,
      partitionOffset,
      fileCount: files.length,
      totalFileBytes: files.reduce((acc, f) => acc + f.size, 0),
      files,
    };
  } finally {
    fs.closeSync(fd);
  }
}

function extractIsoFile(isoPath, entry, outPath) {
  assertInsideGitignored(outPath, STAGING_ROOT);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const fd = fs.openSync(isoPath, "r");
  try {
    const data = readExact(fd, entry.offset, entry.size);
    fs.writeFileSync(outPath, data);
    return data;
  } finally {
    fs.closeSync(fd);
  }
}

export function readStfsHeaderInfo(stfsPath) {
  const fd = fs.openSync(stfsPath, "r");
  try {
    const hdr = readExact(fd, 0, 0x3b0);
    const magic = hdr.subarray(0, 4).toString("ascii");
    if (magic !== "CON " && magic !== "LIVE" && magic !== "PIRS") return null;
    const mediaId = hdr.readUInt32BE(0x354).toString(16).toUpperCase().padStart(8, "0");
    const versionRaw = hdr.readUInt32BE(0x358);
    const baseVersionRaw = hdr.readUInt32BE(0x35c);
    const titleId = hdr.readUInt32BE(0x360).toString(16).toUpperCase().padStart(8, "0");
    return {
      magic,
      mediaId,
      titleId,
      version: formatXexVersion(versionRaw),
      baseVersion: formatXexVersion(baseVersionRaw),
    };
  } finally {
    fs.closeSync(fd);
  }
}

function extractStfsPackage(stfsPath, outDir) {
  assertInsideGitignored(outDir, STAGING_ROOT);
  const BLOCK_SIZE = 0x1000;
  const BLOCKS_PER_L0 = 170;
  const BLOCKS_PER_L1 = 170 * 170;
  const END_OF_CHAIN = 0xffffff;

  const fd = fs.openSync(stfsPath, "r");
  try {
    const hdr = readExact(fd, 0, 0x3b0);
    const magic = hdr.subarray(0, 4).toString("ascii");
    if (magic !== "CON " && magic !== "LIVE" && magic !== "PIRS") {
      throw new Error(`Unsupported STFS magic "${magic}" in ${stfsPath}`);
    }
    const headerSize = hdr.readUInt32BE(0x340);
    const volumeType = hdr.readUInt32BE(0x3a9);
    if (volumeType !== 0) {
      throw new Error(`Expected STFS volume_type=0, got ${volumeType}`);
    }

    const descOff = 0x379;
    const descLen = hdr.readUInt8(descOff);
    if (descLen !== 0x24) {
      throw new Error(`Unexpected STFS descriptor length ${descLen}`);
    }
    const flags = hdr.readUInt8(descOff + 2);
    const readOnly = (flags & 1) !== 0;
    const rootActiveIndex = (flags & 2) !== 0;
    const fileTableBlockCount = hdr.readUInt16LE(descOff + 3);
    const fileTableBlockNum =
      hdr.readUInt8(descOff + 5) |
      (hdr.readUInt8(descOff + 6) << 8) |
      (hdr.readUInt8(descOff + 7) << 16);
    const totalBlockCount = hdr.readUInt32BE(descOff + 0x1c);

    const blocksPerHashTable = readOnly ? 1 : 2;
    const blockStep0 = BLOCKS_PER_L0 + blocksPerHashTable;
    const blockStep1 = BLOCKS_PER_L1 + (BLOCKS_PER_L0 + 1) * blocksPerHashTable;
    const dataBase = Math.ceil(headerSize / BLOCK_SIZE) * BLOCK_SIZE;

    const hashTableCache = new Map();

    function blockToOffset(blockIndex) {
      let base = BLOCKS_PER_L0;
      let block = blockIndex;
      for (let i = 0; i < 3; i++) {
        block += Math.floor((blockIndex + base) / base) * blocksPerHashTable;
        if (blockIndex < base) break;
        base *= BLOCKS_PER_L0;
      }
      return dataBase + block * BLOCK_SIZE;
    }

    function blockToHashBlockNumber(blockIndex, level) {
      if (level === 0) {
        if (blockIndex < BLOCKS_PER_L0) return 0;
        let blk = Math.floor(blockIndex / BLOCKS_PER_L0) * blockStep0;
        blk += (Math.floor(blockIndex / BLOCKS_PER_L1) + 1) * blocksPerHashTable;
        return blockIndex < BLOCKS_PER_L1 ? blk : blk + blocksPerHashTable;
      }
      if (level === 1) {
        if (blockIndex < BLOCKS_PER_L1) return blockStep0;
        return Math.floor(blockIndex / BLOCKS_PER_L1) * blockStep1 + blocksPerHashTable;
      }
      return blockStep1;
    }

    function readHashTable(offset) {
      let tbl = hashTableCache.get(offset);
      if (!tbl) {
        tbl = readExact(fd, offset, BLOCK_SIZE);
        hashTableCache.set(offset, tbl);
      }
      return tbl;
    }

    function getLevel0NextBlock(blockIndex) {
      let secondaryOffset = rootActiveIndex ? BLOCK_SIZE : 0;
      if (readOnly) {
        secondaryOffset = 0;
      } else if (totalBlockCount > BLOCKS_PER_L0) {
        const off1Base = dataBase + blockToHashBlockNumber(blockIndex, 1) * BLOCK_SIZE;
        if (totalBlockCount > BLOCKS_PER_L1) {
          const off2Base = dataBase + blockToHashBlockNumber(blockIndex, 2) * BLOCK_SIZE;
          const t2 = readHashTable(off2Base + secondaryOffset);
          const rec2 = Math.floor(blockIndex / BLOCKS_PER_L1) % BLOCKS_PER_L0;
          const info2 = t2.readUInt32BE(rec2 * 0x18 + 0x14);
          secondaryOffset = (info2 & 0x40000000) !== 0 ? BLOCK_SIZE : 0;
        }
        const t1 = readHashTable(off1Base + secondaryOffset);
        const rec1 = Math.floor(blockIndex / BLOCKS_PER_L0) % BLOCKS_PER_L0;
        const info1 = t1.readUInt32BE(rec1 * 0x18 + 0x14);
        secondaryOffset = (info1 & 0x40000000) !== 0 ? BLOCK_SIZE : 0;
      }
      const off0Base = dataBase + blockToHashBlockNumber(blockIndex, 0) * BLOCK_SIZE;
      const t0 = readHashTable(off0Base + secondaryOffset);
      const rec0 = blockIndex % BLOCKS_PER_L0;
      const info0 = t0.readUInt32BE(rec0 * 0x18 + 0x14);
      return info0 & 0xffffff;
    }

    const entries = [];
    let dirBlock = fileTableBlockNum;
    for (let i = 0; i < fileTableBlockCount && dirBlock !== END_OF_CHAIN; i++) {
      const buf = readExact(fd, blockToOffset(dirBlock), BLOCK_SIZE);
      for (let m = 0; m < 64; m++) {
        const eOff = m * 0x40;
        if (buf[eOff] === 0) break;
        const flagsByte = buf[eOff + 40];
        const nameLen = flagsByte & 0x3f;
        const contiguous = (flagsByte & 0x40) !== 0;
        const isDir = (flagsByte & 0x80) !== 0;
        const name = buf.subarray(eOff, eOff + nameLen).toString("latin1");
        const startBlock =
          buf[eOff + 47] | (buf[eOff + 48] << 8) | (buf[eOff + 49] << 16);
        const parentIdx = buf.readUInt16BE(eOff + 50);
        const length = buf.readUInt32BE(eOff + 52);
        entries.push({ name, isDir, contiguous, startBlock, parentIdx, length });
      }
      dirBlock = getLevel0NextBlock(dirBlock);
    }

    function resolvePath(idx) {
      const parts = [];
      let cur = idx;
      const guard = new Set();
      while (cur !== 0xffff && cur < entries.length && !guard.has(cur)) {
        guard.add(cur);
        parts.push(entries[cur].name);
        cur = entries[cur].parentIdx;
      }
      parts.reverse();
      return parts.join("/");
    }

    fs.rmSync(outDir, { recursive: true, force: true });
    fs.mkdirSync(outDir, { recursive: true });
    const extracted = [];
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      const rel = resolvePath(i);
      if (entry.isDir) continue;
      const dest = assertInsideGitignored(path.join(outDir, rel), STAGING_ROOT);
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      const outBuf = Buffer.allocUnsafe(entry.length);
      let remaining = entry.length;
      let writePos = 0;
      let blk = entry.startBlock;
      while (remaining > 0 && blk !== END_OF_CHAIN) {
        const toRead = Math.min(BLOCK_SIZE, remaining);
        const chunk = readExact(fd, blockToOffset(blk), toRead);
        chunk.copy(outBuf, writePos);
        writePos += toRead;
        remaining -= toRead;
        blk = entry.contiguous ? blk + 1 : getLevel0NextBlock(blk);
      }
      if (remaining !== 0) {
        throw new Error(`STFS truncated read for ${rel}: ${remaining} bytes short`);
      }
      fs.writeFileSync(dest, outBuf);
      extracted.push({
        name: rel,
        size: entry.length,
        sha256: sha256Buffer(outBuf),
      });
    }
    return extracted;
  } finally {
    fs.closeSync(fd);
  }
}

function walkFiles(dir) {
  const out = [];
  if (!fs.existsSync(dir)) return out;
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, e.name);
    if (e.isDirectory()) out.push(...walkFiles(full));
    else if (e.isFile()) out.push(full);
  }
  return out.sort();
}

function findMatchingTuPackage(dumpDir, mediaId, titleId) {
  const tusDir = path.join(dumpDir, "TUs");
  const candidates = [...walkFiles(tusDir)];
  const scanned = [];
  let folderMatch = null;
  for (const filePath of candidates) {
    const st = fs.statSync(filePath);
    if (st.size < 0x1000) continue;
    const hdr = readStfsHeaderInfo(filePath);
    if (!hdr) continue;
    scanned.push({ path: filePath, size: st.size, ...hdr });
    if (hdr.titleId === titleId && hdr.mediaId === mediaId) {
      return { matched: filePath, header: hdr, scanned };
    }
    if (filePath.toUpperCase().includes(mediaId.toUpperCase()) && hdr.titleId === titleId) {
      folderMatch = { matched: filePath, header: hdr, scanned };
    }
  }
  if (folderMatch) return folderMatch;
  return { matched: null, header: null, scanned };
}

function main() {
  let dumpDir = DEFAULT_DUMP_DIR;
  for (let i = 2; i < process.argv.length; i++) {
    if (process.argv[i] === "--dump-dir" && process.argv[i + 1]) {
      dumpDir = process.argv[++i];
    }
  }

  const isoPath = path.join(dumpDir, "disc.iso");
  if (!fs.existsSync(isoPath)) {
    throw new Error(`disc.iso not found under ${dumpDir}`);
  }

  console.log(`[stage] Indexing XGD3 disc.iso (read-only): ${isoPath}`);
  const discIndex = indexXgd3Iso(isoPath);
  const byPath = new Map(discIndex.files.map((f) => [f.path.toLowerCase(), f]));

  const codegenDir = assertInsideGitignored(path.join(STAGING_ROOT, "game", "codegen"), STAGING_ROOT);
  const tuOutDir = assertInsideGitignored(path.join(STAGING_ROOT, "game", "title-update"), STAGING_ROOT);
  const gameBuildDir = assertInsideGitignored(path.join(BUILD_ROOT, "game"), BUILD_ROOT);
  fs.mkdirSync(codegenDir, { recursive: true });
  fs.mkdirSync(tuOutDir, { recursive: true });
  fs.mkdirSync(gameBuildDir, { recursive: true });

  const dynNames = (TITLE_CONFIG.dynamicModules || []).map((m) => m.name);
  const baseModules = ["default.xex", ...dynNames];
  const stagedBase = {};
  for (const name of baseModules) {
    const entry = byPath.get(name.toLowerCase());
    if (!entry) throw new Error(`Required executable missing from disc.iso: ${name}`);
    const outPath = path.join(codegenDir, name);
    const buf = extractIsoFile(isoPath, entry, outPath);
    const execInfo = parseXex2ExecutionInfo(buf);
    if (EXPECTED_TITLE_ID && execInfo.titleId !== EXPECTED_TITLE_ID) {
      throw new Error(
        `Unexpected Title ID in ${name}: got ${execInfo.titleId}, expected ${EXPECTED_TITLE_ID}`
      );
    }
    if (name === "default.xex" && EXPECTED.discVersion && execInfo.version !== EXPECTED.discVersion) {
      throw new Error(
        `Unexpected disc version in default.xex: got ${execInfo.version}, expected ${EXPECTED.discVersion}`
      );
    }
    stagedBase[name] = {
      size: buf.length,
      sha256: sha256Buffer(buf),
      ...execInfo,
    };
  }

  const baseExec = stagedBase["default.xex"];
  console.log(
    `[stage] Verified default.xex: TitleID=${baseExec.titleId} MediaID=${baseExec.mediaId} v${baseExec.version} Region=${baseExec.region} SHA256=${baseExec.sha256.slice(0, 16)}...`
  );

  const tuLookup = findMatchingTuPackage(dumpDir, baseExec.mediaId, baseExec.titleId);
  if (!tuLookup.matched) {
    throw new Error(
      `No matching Title Update package found under ${path.join(dumpDir, "TUs")} for TitleID=${baseExec.titleId} MediaID=${baseExec.mediaId} (scanned ${tuLookup.scanned.length} STFS packages: ${tuLookup.scanned.map((s) => `${path.basename(path.dirname(s.path))}:${s.mediaId}`).join(", ")})`
    );
  }

  const tuPath = tuLookup.matched;
  const tuStat = fs.statSync(tuPath);
  const tuSha256 = sha256File(tuPath);
  console.log(`[stage] Matched TU package: ${path.relative(dumpDir, tuPath)} (${tuStat.size} B, SHA256=${tuSha256.slice(0, 16)}...)`);

  const extractedTu = extractStfsPackage(tuPath, tuOutDir);
  let xexpInfo = null;
  for (const f of extractedTu) {
    if (f.name.toLowerCase().endsWith(".xexp")) {
      const srcPath = path.join(tuOutDir, f.name);
      const dstPath = path.join(codegenDir, path.basename(f.name));
      fs.copyFileSync(srcPath, dstPath);
      if (path.basename(f.name).toLowerCase() === "default.xexp") {
        xexpInfo = parseXexpPatchInfo(fs.readFileSync(srcPath));
        f.xexpInfo = xexpInfo;
      }
    }
  }
  if (!xexpInfo) {
    throw new Error(`Matched TU package ${tuPath} did not contain default.xexp`);
  }
  if (tuLookup.header?.titleId !== baseExec.titleId) {
    throw new Error(
      `TU STFS TitleID mismatch: stfs=${tuLookup.header?.titleId} vs base=${baseExec.titleId}`
    );
  }
  if (xexpInfo.baseVersion !== baseExec.version) {
    throw new Error(
      `TU default.xexp source version mismatch: patch expects ${xexpInfo.baseVersion}, disc is ${baseExec.version}`
    );
  }
  if (EXPECTED.titleUpdateVersion && xexpInfo.version !== EXPECTED.titleUpdateVersion) {
    throw new Error(
      `TU default.xexp target version mismatch: got ${xexpInfo.version}, expected ${EXPECTED.titleUpdateVersion}`
    );
  }

  const extCounts = {};
  for (const f of discIndex.files) {
    const ext = path.extname(f.path).toLowerCase() || "(none)";
    if (!extCounts[ext]) extCounts[ext] = { count: 0, bytes: 0 };
    extCounts[ext].count++;
    extCounts[ext].bytes += f.size;
  }

  const discIndexPath = assertInsideGitignored(path.join(gameBuildDir, "disc-index.json"), BUILD_ROOT);
  fs.writeFileSync(
    discIndexPath,
    JSON.stringify(
      {
        isoPath,
        isoSize: discIndex.isoSize,
        partitionOffset: discIndex.partitionOffset,
        fileCount: discIndex.fileCount,
        totalFileBytes: discIndex.totalFileBytes,
        files: discIndex.files,
      },
      null,
      2
    )
  );

  const receipt = {
    schemaVersion: 2,
    stagedAt: new Date().toISOString(),
    titleId: baseExec.titleId,
    mediaId: baseExec.mediaId,
    region: baseExec.region,
    disc: {
      isoPath,
      isoSize: discIndex.isoSize,
      partitionOffset: discIndex.partitionOffset,
      fileCount: discIndex.fileCount,
      totalFileBytes: discIndex.totalFileBytes,
      extCensus: extCounts,
    },
    baseExecutables: stagedBase,
    titleUpdate: {
      version: xexpInfo.version,
      baseVersion: xexpInfo.baseVersion,
      packagePath: tuPath,
      packageRelPath: path.relative(dumpDir, tuPath).replace(/\\/g, "/"),
      size: tuStat.size,
      sha256: tuSha256,
      stfsHeader: tuLookup.header,
      files: extractedTu,
    },
    codegenDir,
    titleUpdateDir: tuOutDir,
  };
  const receiptPath = assertInsideGitignored(path.join(gameBuildDir, "dump-receipt.json"), BUILD_ROOT);
  fs.writeFileSync(receiptPath, JSON.stringify(receipt, null, 2));

  console.log(`[stage] SUCCESS:`);
  console.log(`  Disc files indexed: ${discIndex.fileCount} (${(discIndex.totalFileBytes / (1024 * 1024 * 1024)).toFixed(2)} GiB)`);
  console.log(`  Base default.xex:   TitleID=${baseExec.titleId} MediaID=${baseExec.mediaId} v${baseExec.version} size=${baseExec.size} SHA256=${baseExec.sha256.slice(0, 16)}...`);
  console.log(`  TU default.xexp:    v${xexpInfo.version} (base v${xexpInfo.baseVersion}) extracted=${extractedTu.length} file(s)`);
  console.log(`  Receipt written:    ${path.relative(ROOT, receiptPath)}`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
