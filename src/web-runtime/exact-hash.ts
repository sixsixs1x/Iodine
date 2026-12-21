const SEED0 = 0x811c9dc5 | 0;
const SEED1 = 0x9e3779b1 | 0;
const SEED2 = 0x85ebca77 | 0;
const SEED3 = 0xc2b2ae3d | 0;

const SEED4 = 0x27d4eb2f | 0;
const SEED5 = 0x165667b1 | 0;
const SEED6 = 0xd6e8feb8 | 0;
const SEED7 = 0xa5a3564e | 0;

const SEED8 = 0x9e3779b9 | 0;
const SEED9 = 0x7f4a7c15 | 0;
const SEED10 = 0xf39cc060 | 0;
const SEED11 = 0x5cedc834 | 0;

const SEED12 = 0x1082276b | 0;
const SEED13 = 0x6a09e667 | 0;
const SEED14 = 0xbb67ae85 | 0;
const SEED15 = 0x3c6ef372 | 0;

const XXP1 = 0x9e3779b1 | 0;
const XXP2 = 0x85ebca77 | 0;
const XXP3 = 0xc2b2ae3d | 0;
const XXP4 = 0x27d4eb2f | 0;
const XXP5 = 0x165667b1 | 0;

const PRIME0 = 0x01000193 | 0;
const PRIME1 = 0x85ebca6b | 0;
const PRIME2 = 0xc2b2ae35 | 0;
const PRIME3 = 0x27d4eb2f | 0;
const MIX_L3 = 0x165667b1 | 0;

const FOLD1_0 = 0x9e3779b1 | 0;
const FOLD1_1 = 0x85ebca77 | 0;
const FOLD1_2 = 0xc2b2ae3d | 0;
const FOLD1_3 = 0x27d4eb2f | 0;

const FOLD2_0 = 0x165667b1 | 0;
const FOLD2_1 = 0x27d4eb2f | 0;
const FOLD2_2 = 0x9e3779b1 | 0;
const FOLD2_3 = 0x85ebca77 | 0;

const FOLD3_0 = 0xc2b2ae3d | 0;
const FOLD3_1 = 0x165667b1 | 0;
const FOLD3_2 = 0x27d4eb2f | 0;
const FOLD3_3 = 0x9e3779b1 | 0;

function uleb(v: number): number[] {
  const out: number[] = [];
  let x = v >>> 0;
  do {
    let b = x & 0x7f;
    x >>>= 7;
    if (x !== 0) b |= 0x80;
    out.push(b);
  } while (x !== 0);
  return out;
}

function sleb32(v: number): number[] {
  const out: number[] = [];
  let x = v | 0;
  for (;;) {
    const b = x & 0x7f;
    x >>= 7;
    if ((x === 0 && (b & 0x40) === 0) || (x === -1 && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
  return out;
}

function section(id: number, body: number[]): number[] {
  return [id, ...uleb(body.length), ...body];
}

function strBytes(s: string): number[] {
  const out = [...uleb(s.length)];
  for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i) & 0x7f);
  return out;
}

function i32x4ConstBytes(a: number, b: number, c: number, d: number): number[] {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setInt32(0, a | 0, true);
  dv.setInt32(4, b | 0, true);
  dv.setInt32(8, c | 0, true);
  dv.setInt32(12, d | 0, true);
  return [0xfd, 0x0c, ...new Uint8Array(buf)];
}

function rotl32(v: number, r: number): number {
  return ((v << r) | (v >>> (32 - r))) | 0;
}

export function buildSimdHashWasm(importMemory: boolean, scratchPages = 64, sharedMemory = true): Uint8Array {
  const typeSec = section(1, [
    2,
    0x60, 2, 0x7f, 0x7f, 1, 0x7f,
    0x60, 0, 1, 0x7f,
  ]);

  const importSec = importMemory
    ? section(2, [
        1,
        ...strBytes("env"),
        ...strBytes("mem"),
        0x02,
        sharedMemory ? 0x03 : 0x01,
        ...uleb(1),
        ...uleb(65536),
      ])
    : [];

  const funcSec = section(3, [2, 0, 1]);

  const memSec = importMemory
    ? section(5, [1, 0x00, 1])
    : section(5, [2, 0x00, ...uleb(scratchPages), 0x00, 1]);

  const globalSec = section(6, [1, 0x7f, 0x01, 0x41, 0x00, 0x0b]);

  const exportSec = importMemory
    ? section(7, [
        3,
        ...strBytes("hash"), 0x00, 0,
        ...strBytes("getHi"), 0x00, 1,
        ...strBytes("hiMem"), 0x02, 1,
      ])
    : section(7, [
        4,
        ...strBytes("hash"), 0x00, 0,
        ...strBytes("getHi"), 0x00, 1,
        ...strBytes("mem"), 0x02, 0,
        ...strBytes("hiMem"), 0x02, 1,
      ]);

  const i32Const = (n: number) => [0x41, ...sleb32(n)];
  const localGet = (i: number) => [0x20, i];
  const localSet = (i: number) => [0x21, i];
  const localTee = (i: number) => [0x22, i];

  const xxRoundV128 = (accLocal: number, loadOff: number): number[] => [
    ...localGet(accLocal),
    ...localGet(0),
    0xfd, 0x00, 0x02, ...uleb(loadOff),
    ...localGet(13),
    0xfd, 0xb5, 0x01,
    0xfd, 0xae, 0x01,
    ...localTee(14),
    ...i32Const(13),
    0xfd, 0xab, 0x01,
    ...localGet(14),
    ...i32Const(19),
    0xfd, 0xad, 0x01,
    0xfd, 0x50,
    ...localGet(12),
    0xfd, 0xb5, 0x01,
    ...localSet(accLocal),
  ];

  const foldAcc = (dstLocal: number, accLocal: number, m0: number, m1: number, m2: number, m3: number, rot: number): number[] => [
    ...localGet(dstLocal),
    ...localGet(accLocal),
    ...i32x4ConstBytes(m0, m1, m2, m3),
    0xfd, 0xb5, 0x01,
    0xfd, 0xae, 0x01,
    ...localTee(14),
    ...i32Const(rot),
    0xfd, 0xab, 0x01,
    ...localGet(14),
    ...i32Const(32 - rot),
    0xfd, 0xad, 0x01,
    0xfd, 0x50,
    ...localGet(accLocal),
    0xfd, 0x51,
    ...localSet(dstLocal),
  ];

  const mixLaneScalar = (hLocal: number, vecLocal: number, laneIdx: number, mult: number, rot: number, first: boolean): number[] => [
    ...(first
      ? [...localGet(vecLocal), 0xfd, 0x1b, laneIdx, ...i32Const(mult), 0x6c]
      : [...localGet(hLocal), ...localGet(vecLocal), 0xfd, 0x1b, laneIdx, ...i32Const(mult), 0x6c, 0x6a]),
    ...i32Const(rot),
    0x77,
    ...i32Const(XXP1),
    0x6c,
    ...localSet(hLocal),
  ];

  const fmix32 = (hLocal: number, pA: number, pB: number): number[] => [
    ...localGet(hLocal),
    ...localGet(hLocal),
    ...i32Const(16),
    0x76,
    0x73,
    ...i32Const(pA),
    0x6c,
    ...localTee(hLocal),
    ...localGet(hLocal),
    ...i32Const(13),
    0x76,
    0x73,
    ...i32Const(pB),
    0x6c,
    ...localTee(hLocal),
    ...localGet(hLocal),
    ...i32Const(16),
    0x76,
    0x73,
    ...localSet(hLocal),
  ];

  const hashCode: number[] = [
    2,
    6, 0x7f,
    7, 0x7b,

    ...localGet(1),
    0x45,
    0x04, 0x40,
    ...i32Const(0),
    ...i32Const(0),
    0x36, 0x42, 0x01, 0x00,
    ...i32Const(0),
    0x24, 0,
    ...i32Const(0),
    0x0f,
    0x0b,

    ...localGet(0), ...localGet(1), ...i32Const(2), 0x74, 0x6a, ...localSet(3),
    ...localGet(0), ...localGet(1), ...i32Const(-4), 0x71, ...i32Const(2), 0x74, 0x6a, ...localSet(2),
    ...localGet(0), ...localGet(1), ...i32Const(-16), 0x71, ...i32Const(2), 0x74, 0x6a, ...localSet(5),

    ...localGet(1), 0xfd, 0x11, ...localSet(14),

    ...i32x4ConstBytes(SEED0, SEED1, SEED2, SEED3), ...localGet(14), 0xfd, 0xae, 0x01, ...localSet(8),
    ...i32x4ConstBytes(SEED4, SEED5, SEED6, SEED7), ...localGet(14), 0xfd, 0xae, 0x01, ...localSet(9),
    ...i32x4ConstBytes(SEED8, SEED9, SEED10, SEED11), ...localGet(14), 0xfd, 0xae, 0x01, ...localSet(10),
    ...i32x4ConstBytes(SEED12, SEED13, SEED14, SEED15), ...localGet(14), 0xfd, 0xae, 0x01, ...localSet(11),

    ...i32x4ConstBytes(XXP1, XXP3, XXP4, XXP5), ...localSet(12),
    ...i32x4ConstBytes(XXP2, PRIME1, PRIME2, PRIME3), ...localSet(13),

    0x02, 0x40,
    0x03, 0x40,
    ...localGet(0), ...localGet(5), 0x4f, 0x0d, 1,
    ...xxRoundV128(8, 0),
    ...xxRoundV128(9, 16),
    ...xxRoundV128(10, 32),
    ...xxRoundV128(11, 48),
    ...localGet(0), ...i32Const(64), 0x6a, ...localSet(0),
    0x0c, 0,
    0x0b,
    0x0b,

    ...foldAcc(8, 9, FOLD1_0, FOLD1_1, FOLD1_2, FOLD1_3, 15),
    ...foldAcc(9, 11, FOLD2_0, FOLD2_1, FOLD2_2, FOLD2_3, 11),
    ...foldAcc(8, 10, FOLD2_0, FOLD2_1, FOLD2_2, FOLD2_3, 13),
    ...foldAcc(9, 10, FOLD3_0, FOLD3_1, FOLD3_2, FOLD3_3, 17),
    ...foldAcc(8, 11, FOLD3_0, FOLD3_1, FOLD3_2, FOLD3_3, 19),
    ...foldAcc(9, 8, FOLD1_3, FOLD1_2, FOLD1_1, FOLD1_0, 7),

    0x02, 0x40,
    0x03, 0x40,
    ...localGet(0), ...localGet(2), 0x4f, 0x0d, 1,
    ...xxRoundV128(8, 0),
    ...localGet(9),
    ...localGet(0), 0xfd, 0x00, 0x02, 0x00,
    ...localGet(12), 0xfd, 0xb5, 0x01,
    0xfd, 0xae, 0x01,
    ...localTee(14),
    ...i32Const(17), 0xfd, 0xab, 0x01,
    ...localGet(14), ...i32Const(15), 0xfd, 0xad, 0x01,
    0xfd, 0x50,
    ...localGet(13), 0xfd, 0xb5, 0x01,
    ...localSet(9),
    ...localGet(0), ...i32Const(16), 0x6a, ...localSet(0),
    0x0c, 0,
    0x0b,
    0x0b,

    ...mixLaneScalar(4, 8, 0, PRIME1, 13, true),
    ...mixLaneScalar(4, 8, 1, PRIME2, 17, false),
    ...mixLaneScalar(4, 8, 2, PRIME3, 11, false),
    ...mixLaneScalar(4, 8, 3, MIX_L3, 19, false),

    ...mixLaneScalar(6, 9, 3, XXP2, 11, true),
    ...mixLaneScalar(6, 9, 2, XXP3, 19, false),
    ...mixLaneScalar(6, 9, 1, XXP4, 13, false),
    ...mixLaneScalar(6, 9, 0, XXP5, 17, false),

    0x02, 0x40,
    0x03, 0x40,
    ...localGet(0), ...localGet(3), 0x4f, 0x0d, 1,
    ...localGet(0), 0x28, 0x02, 0x00, ...localSet(7),
    ...localGet(4), ...localGet(7), ...i32Const(XXP3), 0x6c, 0x6a, ...i32Const(17), 0x77, ...i32Const(XXP4), 0x6c, ...localSet(4),
    ...localGet(6), ...localGet(7), ...i32Const(PRIME1), 0x6c, 0x6a, ...i32Const(11), 0x77, ...i32Const(PRIME2), 0x6c, ...localSet(6),
    ...localGet(0), ...i32Const(4), 0x6a, ...localSet(0),
    0x0c, 0,
    0x0b,
    0x0b,

    ...localGet(4), ...localGet(1), 0x73, ...localSet(4),
    ...localGet(6), ...localGet(1), ...i32Const(XXP2), 0x6c, 0x6a, ...localSet(6),
    ...fmix32(4, PRIME1, PRIME2),
    ...fmix32(6, XXP2, XXP3),

    ...i32Const(0),
    ...localGet(6),
    0x36, 0x42, 0x01, 0x00,
    ...localGet(6),
    0x24, 0,
    ...localGet(4),
    0x0b,
  ];

  const getHiCode: number[] = [
    0,
    0x23, 0,
    0x0b,
  ];

  const codeSec = section(10, [
    2,
    ...uleb(hashCode.length), ...hashCode,
    ...uleb(getHiCode.length), ...getHiCode,
  ]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d,
    0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...importSec,
    ...funcSec,
    ...memSec,
    ...globalSec,
    ...exportSec,
    ...codeSec,
  ]);
}

let jsLastHi = 0;

function fmix32Js(h: number, pA: number, pB: number): number {
  h = Math.imul(h ^ (h >>> 16), pA);
  h = Math.imul(h ^ (h >>> 13), pB);
  return (h ^ (h >>> 16)) >>> 0;
}

export function hashU32ExactJs(u32: Uint32Array, baseDw: number, countDw: number): number {
  const end = Math.min(u32.length, baseDw + countDw);
  const cnt = end - baseDw;
  if (cnt <= 0) {
    jsLastHi = 0;
    return 0;
  }

  let a0 = (SEED0 + cnt) | 0, a1 = (SEED1 + cnt) | 0, a2 = (SEED2 + cnt) | 0, a3 = (SEED3 + cnt) | 0;
  let b0 = (SEED4 + cnt) | 0, b1 = (SEED5 + cnt) | 0, b2 = (SEED6 + cnt) | 0, b3 = (SEED7 + cnt) | 0;
  let c0 = (SEED8 + cnt) | 0, c1 = (SEED9 + cnt) | 0, c2 = (SEED10 + cnt) | 0, c3 = (SEED11 + cnt) | 0;
  let d0 = (SEED12 + cnt) | 0, d1 = (SEED13 + cnt) | 0, d2 = (SEED14 + cnt) | 0, d3 = (SEED15 + cnt) | 0;

  let i = baseDw;
  const end16 = baseDw + (cnt & ~15);
  for (; i < end16; i += 16) {
    a0 = Math.imul(rotl32((a0 + Math.imul(u32[i]! | 0, XXP2)) | 0, 13), XXP1);
    a1 = Math.imul(rotl32((a1 + Math.imul(u32[i + 1]! | 0, PRIME1)) | 0, 13), XXP3);
    a2 = Math.imul(rotl32((a2 + Math.imul(u32[i + 2]! | 0, PRIME2)) | 0, 13), XXP4);
    a3 = Math.imul(rotl32((a3 + Math.imul(u32[i + 3]! | 0, PRIME3)) | 0, 13), XXP5);

    b0 = Math.imul(rotl32((b0 + Math.imul(u32[i + 4]! | 0, XXP2)) | 0, 13), XXP1);
    b1 = Math.imul(rotl32((b1 + Math.imul(u32[i + 5]! | 0, PRIME1)) | 0, 13), XXP3);
    b2 = Math.imul(rotl32((b2 + Math.imul(u32[i + 6]! | 0, PRIME2)) | 0, 13), XXP4);
    b3 = Math.imul(rotl32((b3 + Math.imul(u32[i + 7]! | 0, PRIME3)) | 0, 13), XXP5);

    c0 = Math.imul(rotl32((c0 + Math.imul(u32[i + 8]! | 0, XXP2)) | 0, 13), XXP1);
    c1 = Math.imul(rotl32((c1 + Math.imul(u32[i + 9]! | 0, PRIME1)) | 0, 13), XXP3);
    c2 = Math.imul(rotl32((c2 + Math.imul(u32[i + 10]! | 0, PRIME2)) | 0, 13), XXP4);
    c3 = Math.imul(rotl32((c3 + Math.imul(u32[i + 11]! | 0, PRIME3)) | 0, 13), XXP5);

    d0 = Math.imul(rotl32((d0 + Math.imul(u32[i + 12]! | 0, XXP2)) | 0, 13), XXP1);
    d1 = Math.imul(rotl32((d1 + Math.imul(u32[i + 13]! | 0, PRIME1)) | 0, 13), XXP3);
    d2 = Math.imul(rotl32((d2 + Math.imul(u32[i + 14]! | 0, PRIME2)) | 0, 13), XXP4);
    d3 = Math.imul(rotl32((d3 + Math.imul(u32[i + 15]! | 0, PRIME3)) | 0, 13), XXP5);
  }

  a0 = rotl32((a0 + Math.imul(b0, FOLD1_0)) | 0, 15) ^ b0;
  a1 = rotl32((a1 + Math.imul(b1, FOLD1_1)) | 0, 15) ^ b1;
  a2 = rotl32((a2 + Math.imul(b2, FOLD1_2)) | 0, 15) ^ b2;
  a3 = rotl32((a3 + Math.imul(b3, FOLD1_3)) | 0, 15) ^ b3;

  b0 = rotl32((b0 + Math.imul(d0, FOLD2_0)) | 0, 11) ^ d0;
  b1 = rotl32((b1 + Math.imul(d1, FOLD2_1)) | 0, 11) ^ d1;
  b2 = rotl32((b2 + Math.imul(d2, FOLD2_2)) | 0, 11) ^ d2;
  b3 = rotl32((b3 + Math.imul(d3, FOLD2_3)) | 0, 11) ^ d3;

  a0 = rotl32((a0 + Math.imul(c0, FOLD2_0)) | 0, 13) ^ c0;
  a1 = rotl32((a1 + Math.imul(c1, FOLD2_1)) | 0, 13) ^ c1;
  a2 = rotl32((a2 + Math.imul(c2, FOLD2_2)) | 0, 13) ^ c2;
  a3 = rotl32((a3 + Math.imul(c3, FOLD2_3)) | 0, 13) ^ c3;

  b0 = rotl32((b0 + Math.imul(c0, FOLD3_0)) | 0, 17) ^ c0;
  b1 = rotl32((b1 + Math.imul(c1, FOLD3_1)) | 0, 17) ^ c1;
  b2 = rotl32((b2 + Math.imul(c2, FOLD3_2)) | 0, 17) ^ c2;
  b3 = rotl32((b3 + Math.imul(c3, FOLD3_3)) | 0, 17) ^ c3;

  a0 = rotl32((a0 + Math.imul(d0, FOLD3_0)) | 0, 19) ^ d0;
  a1 = rotl32((a1 + Math.imul(d1, FOLD3_1)) | 0, 19) ^ d1;
  a2 = rotl32((a2 + Math.imul(d2, FOLD3_2)) | 0, 19) ^ d2;
  a3 = rotl32((a3 + Math.imul(d3, FOLD3_3)) | 0, 19) ^ d3;

  b0 = rotl32((b0 + Math.imul(a0, FOLD1_3)) | 0, 7) ^ a0;
  b1 = rotl32((b1 + Math.imul(a1, FOLD1_2)) | 0, 7) ^ a1;
  b2 = rotl32((b2 + Math.imul(a2, FOLD1_1)) | 0, 7) ^ a2;
  b3 = rotl32((b3 + Math.imul(a3, FOLD1_0)) | 0, 7) ^ a3;

  const end4 = baseDw + (cnt & ~3);
  for (; i < end4; i += 4) {
    const w0 = u32[i]! | 0, w1 = u32[i + 1]! | 0, w2 = u32[i + 2]! | 0, w3 = u32[i + 3]! | 0;
    a0 = Math.imul(rotl32((a0 + Math.imul(w0, XXP2)) | 0, 13), XXP1);
    a1 = Math.imul(rotl32((a1 + Math.imul(w1, PRIME1)) | 0, 13), XXP3);
    a2 = Math.imul(rotl32((a2 + Math.imul(w2, PRIME2)) | 0, 13), XXP4);
    a3 = Math.imul(rotl32((a3 + Math.imul(w3, PRIME3)) | 0, 13), XXP5);

    b0 = Math.imul(rotl32((b0 + Math.imul(w0, XXP1)) | 0, 17), XXP2);
    b1 = Math.imul(rotl32((b1 + Math.imul(w1, XXP3)) | 0, 17), PRIME1);
    b2 = Math.imul(rotl32((b2 + Math.imul(w2, XXP4)) | 0, 17), PRIME2);
    b3 = Math.imul(rotl32((b3 + Math.imul(w3, XXP5)) | 0, 17), PRIME3);
  }

  let hLo = Math.imul(rotl32(Math.imul(a0, PRIME1), 13), XXP1);
  hLo = Math.imul(rotl32((hLo + Math.imul(a1, PRIME2)) | 0, 17), XXP1);
  hLo = Math.imul(rotl32((hLo + Math.imul(a2, PRIME3)) | 0, 11), XXP1);
  hLo = Math.imul(rotl32((hLo + Math.imul(a3, MIX_L3)) | 0, 19), XXP1);

  let hHi = Math.imul(rotl32(Math.imul(b3, XXP2), 11), XXP1);
  hHi = Math.imul(rotl32((hHi + Math.imul(b2, XXP3)) | 0, 19), XXP1);
  hHi = Math.imul(rotl32((hHi + Math.imul(b1, XXP4)) | 0, 13), XXP1);
  hHi = Math.imul(rotl32((hHi + Math.imul(b0, XXP5)) | 0, 17), XXP1);

  for (; i < end; i++) {
    const w = u32[i]! | 0;
    hLo = Math.imul(rotl32((hLo + Math.imul(w, XXP3)) | 0, 17), XXP4);
    hHi = Math.imul(rotl32((hHi + Math.imul(w, PRIME1)) | 0, 11), PRIME2);
  }

  hLo ^= cnt;
  hHi = (hHi + Math.imul(cnt, XXP2)) | 0;
  hLo = fmix32Js(hLo, PRIME1, PRIME2);
  hHi = fmix32Js(hHi, XXP2, XXP3);
  jsLastHi = hHi >>> 0;
  return hLo >>> 0;
}

export function getLastJsHashHi(): number {
  return jsLastHi;
}

function finalizeTailBytes(
  baseLo: number,
  baseHi: number,
  u8: Uint8Array,
  tailStart: number,
  rem: number,
  totalBytes: number
): [number, number] {
  let tail = 0;
  for (let k = 0; k < rem; k++) {
    tail |= u8[tailStart + k]! << (k * 8);
  }
  let lo = Math.imul(rotl32(((baseLo | 0) + Math.imul(tail | 0, XXP3) + (totalBytes | 0)) | 0, 17), XXP4);
  let hi = Math.imul(rotl32(((baseHi | 0) + Math.imul(tail | 0, PRIME1) + Math.imul(totalBytes | 0, XXP2)) | 0, 11), PRIME2);
  lo = fmix32Js(lo, PRIME1, PRIME2);
  hi = fmix32Js(hi, XXP2, XXP3);
  return [lo >>> 0, hi >>> 0];
}

export function hashBytesExactJs(
  u8: Uint8Array,
  baseOffset: number,
  byteLen: number,
  u32View?: Uint32Array
): number {
  const end = Math.min(u8.length, baseOffset + byteLen);
  const len = end - baseOffset;
  if (len <= 0) {
    jsLastHi = 0;
    return 0;
  }

  const fullDw = len >>> 2;
  const rem = len & 3;
  const aligned = ((u8.byteOffset + baseOffset) & 3) === 0;
  if (aligned) {
    let lo = 0;
    let hi = 0;
    if (fullDw > 0) {
      if (u32View && u32View.buffer === u8.buffer && u32View.byteOffset === u8.byteOffset && (baseOffset & 3) === 0) {
        lo = hashU32ExactJs(u32View, baseOffset >>> 2, fullDw);
      } else {
        const sub = new Uint32Array(u8.buffer, u8.byteOffset + baseOffset, fullDw);
        lo = hashU32ExactJs(sub, 0, fullDw);
      }
      hi = jsLastHi;
    } else {
      lo = (SEED0 + len) >>> 0;
      hi = (SEED1 + len) >>> 0;
    }
    if (rem === 0) {
      jsLastHi = hi >>> 0;
      return lo >>> 0;
    }
    const [fLo, fHi] = finalizeTailBytes(lo, hi, u8, baseOffset + (fullDw << 2), rem, len);
    jsLastHi = fHi;
    return fLo;
  }

  let a0 = (SEED0 + len) | 0, a1 = (SEED1 + len) | 0, a2 = (SEED2 + len) | 0, a3 = (SEED3 + len) | 0;
  let b0 = (SEED4 + len) | 0, b1 = (SEED5 + len) | 0, b2 = (SEED6 + len) | 0, b3 = (SEED7 + len) | 0;
  let p = baseOffset;
  const end16 = baseOffset + (len & ~15);
  for (; p < end16; p += 16) {
    const w0 = u8[p]! | (u8[p + 1]! << 8) | (u8[p + 2]! << 16) | (u8[p + 3]! << 24);
    const w1 = u8[p + 4]! | (u8[p + 5]! << 8) | (u8[p + 6]! << 16) | (u8[p + 7]! << 24);
    const w2 = u8[p + 8]! | (u8[p + 9]! << 8) | (u8[p + 10]! << 16) | (u8[p + 11]! << 24);
    const w3 = u8[p + 12]! | (u8[p + 13]! << 8) | (u8[p + 14]! << 16) | (u8[p + 15]! << 24);
    a0 = Math.imul(rotl32((a0 + Math.imul(w0, XXP2)) | 0, 13), XXP1);
    a1 = Math.imul(rotl32((a1 + Math.imul(w1, PRIME1)) | 0, 13), XXP3);
    a2 = Math.imul(rotl32((a2 + Math.imul(w2, PRIME2)) | 0, 13), XXP4);
    a3 = Math.imul(rotl32((a3 + Math.imul(w3, PRIME3)) | 0, 13), XXP5);
    b0 = Math.imul(rotl32((b0 + Math.imul(w0, XXP1)) | 0, 17), XXP2);
    b1 = Math.imul(rotl32((b1 + Math.imul(w1, XXP3)) | 0, 17), PRIME1);
    b2 = Math.imul(rotl32((b2 + Math.imul(w2, XXP4)) | 0, 17), PRIME2);
    b3 = Math.imul(rotl32((b3 + Math.imul(w3, XXP5)) | 0, 17), PRIME3);
  }
  let hLo = Math.imul(rotl32(Math.imul(a0, PRIME1), 13), XXP1);
  hLo = Math.imul(rotl32((hLo + Math.imul(a1, PRIME2)) | 0, 17), XXP1);
  hLo = Math.imul(rotl32((hLo + Math.imul(a2, PRIME3)) | 0, 11), XXP1);
  hLo = Math.imul(rotl32((hLo + Math.imul(a3, MIX_L3)) | 0, 19), XXP1);

  let hHi = Math.imul(rotl32(Math.imul(b3, XXP2), 11), XXP1);
  hHi = Math.imul(rotl32((hHi + Math.imul(b2, XXP3)) | 0, 19), XXP1);
  hHi = Math.imul(rotl32((hHi + Math.imul(b1, XXP4)) | 0, 13), XXP1);
  hHi = Math.imul(rotl32((hHi + Math.imul(b0, XXP5)) | 0, 17), XXP1);

  for (; p + 3 < end; p += 4) {
    const w = u8[p]! | (u8[p + 1]! << 8) | (u8[p + 2]! << 16) | (u8[p + 3]! << 24);
    hLo = Math.imul(rotl32((hLo + Math.imul(w, XXP3)) | 0, 17), XXP4);
    hHi = Math.imul(rotl32((hHi + Math.imul(w, PRIME1)) | 0, 11), PRIME2);
  }
  if (p < end) {
    const [fLo, fHi] = finalizeTailBytes(hLo >>> 0, hHi >>> 0, u8, p, end - p, len);
    jsLastHi = fHi;
    return fLo;
  }
  hLo = fmix32Js(hLo ^ len, PRIME1, PRIME2);
  hHi = fmix32Js((hHi + Math.imul(len, XXP2)) | 0, XXP2, XXP3);
  jsLastHi = hHi >>> 0;
  return hLo >>> 0;
}

export type ExactHashMode = "wasm-simd-shared" | "wasm-simd-scratch" | "js-4x";

export class ExactU32Hasher {
  private sharedFn: ((baseByte: number, countDw: number) => number) | null = null;
  private sharedHiFn: (() => number) | null = null;
  private sharedHiU32: Uint32Array | null = null;
  private sharedBuffer: ArrayBufferLike | null = null;
  private scratchFn: ((baseByte: number, countDw: number) => number) | null = null;
  private scratchHiFn: (() => number) | null = null;
  private scratchHiU32: Uint32Array | null = null;
  private scratchU32: Uint32Array | null = null;
  private _mode: ExactHashMode = "js-4x";
  public lastHi = 0;

  constructor(sharedMemory?: WebAssembly.Memory | null) {
    this.initScratch();
    if (sharedMemory) {
      this.attachSharedMemory(sharedMemory);
    }
  }

  public get mode(): ExactHashMode {
    return this._mode;
  }

  private initScratch(): void {
    try {
      const wasm = buildSimdHashWasm(false, 64);
      const mod = new WebAssembly.Module(wasm as BufferSource);
      const inst = new WebAssembly.Instance(mod);
      this.scratchFn = inst.exports.hash as (baseByte: number, countDw: number) => number;
      this.scratchHiFn = inst.exports.getHi as () => number;
      const hiMem = inst.exports.hiMem as WebAssembly.Memory | undefined;
      this.scratchHiU32 = hiMem ? new Uint32Array(hiMem.buffer, 0, 1) : null;
      const mem = inst.exports.mem as WebAssembly.Memory;
      this.scratchU32 = new Uint32Array(mem.buffer);
      if (this._mode === "js-4x") this._mode = "wasm-simd-scratch";
    } catch {
      this.scratchFn = null;
      this.scratchHiFn = null;
      this.scratchHiU32 = null;
      this.scratchU32 = null;
    }
  }

  public attachSharedMemory(memory: WebAssembly.Memory): boolean {
    const isShared =
      typeof SharedArrayBuffer === "function" && memory.buffer instanceof SharedArrayBuffer;
    try {
      const wasm = buildSimdHashWasm(true, 64, isShared);
      const mod = new WebAssembly.Module(wasm as BufferSource);
      const inst = new WebAssembly.Instance(mod, { env: { mem: memory } });
      this.sharedFn = inst.exports.hash as (baseByte: number, countDw: number) => number;
      this.sharedHiFn = inst.exports.getHi as () => number;
      const hiMem = inst.exports.hiMem as WebAssembly.Memory | undefined;
      this.sharedHiU32 = hiMem ? new Uint32Array(hiMem.buffer, 0, 1) : null;
      this.sharedBuffer = memory.buffer;
      this._mode = "wasm-simd-shared";
      return true;
    } catch {
      this.sharedFn = null;
      this.sharedHiFn = null;
      this.sharedHiU32 = null;
      this.sharedBuffer = null;
      return false;
    }
  }

  public hash(u32: Uint32Array, baseDw: number, countDw: number, wasmMinDw = 32, useHiMem = true): number {
    const end = Math.min(u32.length, baseDw + countDw);
    const cnt = end - baseDw;
    if (cnt <= 0) {
      this.lastHi = 0;
      return 0;
    }

    if (cnt >= wasmMinDw && this.sharedFn && u32.buffer === this.sharedBuffer) {
      const baseByte = (u32.byteOffset + (baseDw << 2)) | 0;
      const lo = this.sharedFn(baseByte, cnt | 0) >>> 0;
      this.lastHi = useHiMem && this.sharedHiU32 ? this.sharedHiU32[0]! : (this.sharedHiFn!() >>> 0);
      return lo;
    }

    if (cnt >= 128 && this.scratchFn && this.scratchU32 && cnt <= this.scratchU32.length) {
      this.scratchU32.set(u32.subarray(baseDw, end), 0);
      const lo = this.scratchFn(0, cnt | 0) >>> 0;
      this.lastHi = useHiMem && this.scratchHiU32 ? this.scratchHiU32[0]! : (this.scratchHiFn!() >>> 0);
      return lo;
    }

    const lo = hashU32ExactJs(u32, baseDw, cnt);
    this.lastHi = jsLastHi;
    return lo;
  }

  public hashBytes(
    u8: Uint8Array,
    baseOffset: number,
    byteLen: number,
    u32View?: Uint32Array,
    wasmMinDw = 32,
    useHiMem = true
  ): number {
    const end = Math.min(u8.length, baseOffset + byteLen);
    const len = end - baseOffset;
    if (len <= 0) {
      this.lastHi = 0;
      return 0;
    }

    const fullDw = len >>> 2;
    const rem = len & 3;
    const absByte = (u8.byteOffset + baseOffset) >>> 0;
    if ((absByte & 3) === 0 && fullDw > 0) {
      let lo: number;
      let hi: number;
      if (fullDw >= wasmMinDw && this.sharedFn && u8.buffer === this.sharedBuffer) {
        lo = this.sharedFn(absByte | 0, fullDw | 0) >>> 0;
        hi = useHiMem && this.sharedHiU32 ? this.sharedHiU32[0]! : (this.sharedHiFn!() >>> 0);
      } else if (
        u32View &&
        u32View.buffer === u8.buffer &&
        u32View.byteOffset === u8.byteOffset &&
        (baseOffset & 3) === 0
      ) {
        lo = this.hash(u32View, baseOffset >>> 2, fullDw, wasmMinDw, useHiMem);
        hi = this.lastHi;
      } else {
        const sub = new Uint32Array(u8.buffer, absByte, fullDw);
        lo = this.hash(sub, 0, fullDw, wasmMinDw, useHiMem);
        hi = this.lastHi;
      }
      if (rem === 0) {
        this.lastHi = hi >>> 0;
        return lo >>> 0;
      }
      const [fLo, fHi] = finalizeTailBytes(lo, hi, u8, baseOffset + (fullDw << 2), rem, len);
      this.lastHi = fHi;
      return fLo;
    }

    const lo = hashBytesExactJs(u8, baseOffset, len, u32View);
    this.lastHi = jsLastHi;
    return lo;
  }
}

export const VTX_DIRTY_PAGE_DWORDS = 1024;

export function diffExactDirtyPages(
  hasher: ExactU32Hasher,
  u32: Uint32Array,
  memDw: number,
  dwords: number,
  pageHashes: Uint32Array,
  outRuns: number[],
  pageDw = VTX_DIRTY_PAGE_DWORDS
): number {
  outRuns.length = 0;
  let runStart = -1;
  let runLen = 0;
  let p = 0;
  const has64 = pageHashes.length >= Math.ceil(dwords / pageDw) * 2;
  for (let off = 0; off < dwords; off += pageDw, p++) {
    const len = Math.min(pageDw, dwords - off);
    const lo = hasher.hash(u32, memDw + off, len);
    const hi = hasher.lastHi;
    let changed: boolean;
    if (has64) {
      const idx = p * 2;
      changed = lo !== pageHashes[idx]! || hi !== pageHashes[idx + 1]!;
      if (changed) {
        pageHashes[idx] = lo;
        pageHashes[idx + 1] = hi;
      }
    } else {
      changed = lo !== pageHashes[p]!;
      if (changed) pageHashes[p] = lo;
    }
    if (changed) {
      if (runStart < 0) {
        runStart = off;
        runLen = len;
      } else {
        runLen += len;
      }
    } else if (runStart >= 0) {
      outRuns.push(runStart, runLen);
      runStart = -1;
      runLen = 0;
    }
  }
  if (runStart >= 0) {
    outRuns.push(runStart, runLen);
  }
  return outRuns.length >>> 1;
}

export function initExactPageHashes(
  hasher: ExactU32Hasher,
  u32: Uint32Array,
  memDw: number,
  dwords: number,
  pageDw = VTX_DIRTY_PAGE_DWORDS
): Uint32Array {
  const pages = Math.ceil(dwords / pageDw);
  const out = new Uint32Array(pages * 2);
  let p = 0;
  for (let off = 0; off < dwords; off += pageDw, p++) {
    out[p * 2] = hasher.hash(u32, memDw + off, Math.min(pageDw, dwords - off));
    out[p * 2 + 1] = hasher.lastHi;
  }
  return out;
}

export function buildMultiMemCmpWasm(guestShared: boolean): Uint8Array {
  const typeSec = section(1, [1, 0x60, 3, 0x7f, 0x7f, 0x7f, 1, 0x7f]);
  const importSec = section(2, [
    2,
    ...strBytes("env"), ...strBytes("a"), 0x02, guestShared ? 0x03 : 0x01, ...uleb(1), ...uleb(65536),
    ...strBytes("env"), ...strBytes("b"), 0x02, 0x01, ...uleb(1), ...uleb(65536),
  ]);
  const funcSec = section(3, [1, 0]);
  const exportSec = section(7, [1, ...strBytes("cmp"), 0x00, 0]);

  const retMismatchDw = [
    0x20, 0, 0x20, 6, 0x6b, 0x41, 2, 0x76, 0x0f,
  ];
  const code: number[] = [
    1, 4, 0x7f,
    0x20, 0, 0x21, 6,
    0x20, 0, 0x20, 2, 0x41, 2, 0x74, 0x6a, 0x21, 5,
    0x20, 0, 0x20, 2, 0x41, 0x7c, 0x71, 0x41, 2, 0x74, 0x6a, 0x21, 4,
    0x20, 0, 0x20, 2, 0x41, 0x70, 0x71, 0x41, 2, 0x74, 0x6a, 0x21, 3,

    0x02, 0x40, 0x03, 0x40,
    0x20, 0, 0x20, 3, 0x4f, 0x0d, 1,
    0x20, 0, 0xfd, 0x00, 0x42, 0x00, 0x00,
    0x20, 1, 0xfd, 0x00, 0x42, 0x01, 0x00,
    0xfd, 0x51,
    0x20, 0, 0xfd, 0x00, 0x42, 0x00, 16,
    0x20, 1, 0xfd, 0x00, 0x42, 0x01, 16,
    0xfd, 0x51,
    0xfd, 0x50,
    0x20, 0, 0xfd, 0x00, 0x42, 0x00, 32,
    0x20, 1, 0xfd, 0x00, 0x42, 0x01, 32,
    0xfd, 0x51,
    0xfd, 0x50,
    0x20, 0, 0xfd, 0x00, 0x42, 0x00, 48,
    0x20, 1, 0xfd, 0x00, 0x42, 0x01, 48,
    0xfd, 0x51,
    0xfd, 0x50,
    0xfd, 0x53,
    0x04, 0x40, ...retMismatchDw, 0x0b,
    0x20, 0, 0x41, ...sleb32(64), 0x6a, 0x21, 0,
    0x20, 1, 0x41, ...sleb32(64), 0x6a, 0x21, 1,
    0x0c, 0, 0x0b, 0x0b,

    0x02, 0x40, 0x03, 0x40,
    0x20, 0, 0x20, 4, 0x4f, 0x0d, 1,
    0x20, 0, 0xfd, 0x00, 0x42, 0x00, 0x00,
    0x20, 1, 0xfd, 0x00, 0x42, 0x01, 0x00,
    0xfd, 0x51, 0xfd, 0x53,
    0x04, 0x40, ...retMismatchDw, 0x0b,
    0x20, 0, 0x41, 16, 0x6a, 0x21, 0,
    0x20, 1, 0x41, 16, 0x6a, 0x21, 1,
    0x0c, 0, 0x0b, 0x0b,

    0x02, 0x40, 0x03, 0x40,
    0x20, 0, 0x20, 5, 0x4f, 0x0d, 1,
    0x20, 0, 0x28, 0x42, 0x00, 0x00,
    0x20, 1, 0x28, 0x42, 0x01, 0x00,
    0x47,
    0x04, 0x40, ...retMismatchDw, 0x0b,
    0x20, 0, 0x41, 4, 0x6a, 0x21, 0,
    0x20, 1, 0x41, 4, 0x6a, 0x21, 1,
    0x0c, 0, 0x0b, 0x0b,

    0x41, 0x7f, 0x0b,
  ];

  const codeSec = section(10, [1, ...uleb(code.length), ...code]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d,
    0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...importSec,
    ...funcSec,
    ...exportSec,
    ...codeSec,
  ]);
}

function slicesEqualJs(a: Uint32Array, offA: number, b: Uint32Array, offB: number, countDw: number): boolean {
  let i = 0;
  const n4 = countDw & ~3;
  for (; i < n4; i += 4) {
    if (
      (((a[offA + i]! ^ b[offB + i]!) |
        (a[offA + i + 1]! ^ b[offB + i + 1]!) |
        (a[offA + i + 2]! ^ b[offB + i + 2]!) |
        (a[offA + i + 3]! ^ b[offB + i + 3]!)) !== 0)
    ) {
      return false;
    }
  }
  for (; i < countDw; i++) {
    if (a[offA + i] !== b[offB + i]) return false;
  }
  return true;
}

export class ExactMemComparer {
  private cmpFn: ((offA: number, offB: number, countDw: number) => number) | null = null;
  private guestBuffer: ArrayBufferLike | null = null;
  private shadowBuffer: ArrayBufferLike | null = null;

  public attach(guestMemory: WebAssembly.Memory, shadowMemory: WebAssembly.Memory): boolean {
    const guestShared =
      typeof SharedArrayBuffer === "function" && guestMemory.buffer instanceof SharedArrayBuffer;
    try {
      const wasm = buildMultiMemCmpWasm(guestShared);
      const mod = new WebAssembly.Module(wasm as BufferSource);
      const inst = new WebAssembly.Instance(mod, { env: { a: guestMemory, b: shadowMemory } });
      this.cmpFn = inst.exports.cmp as (offA: number, offB: number, countDw: number) => number;
      this.guestBuffer = guestMemory.buffer;
      this.shadowBuffer = shadowMemory.buffer;
      return true;
    } catch {
      this.cmpFn = null;
      this.guestBuffer = null;
      this.shadowBuffer = null;
      return false;
    }
  }

  public get isWasmSimd(): boolean {
    return this.cmpFn !== null;
  }

  public equals(
    guestU32: Uint32Array,
    guestDw: number,
    shadowU32: Uint32Array,
    shadowDw: number,
    countDw: number
  ): boolean {
    if (countDw <= 0) return true;
    if (
      countDw >= 16 &&
      this.cmpFn &&
      guestU32.buffer === this.guestBuffer &&
      shadowU32.buffer === this.shadowBuffer
    ) {
      const offA = (guestU32.byteOffset + (guestDw << 2)) | 0;
      const offB = (shadowU32.byteOffset + (shadowDw << 2)) | 0;
      return this.cmpFn(offA, offB, countDw | 0) < 0;
    }
    return slicesEqualJs(guestU32, guestDw, shadowU32, shadowDw, countDw);
  }

  public diffDirtyPages(
    guestU32: Uint32Array,
    guestDw: number,
    dwords: number,
    shadowU32: Uint32Array,
    shadowDw: number,
    outRuns: number[],
    pageDw = VTX_DIRTY_PAGE_DWORDS,
    wholeBlockFastPath = true
  ): number {
    outRuns.length = 0;
    if (dwords <= 0) return 0;
    const useWasm =
      this.cmpFn !== null &&
      guestU32.buffer === this.guestBuffer &&
      shadowU32.buffer === this.shadowBuffer;
    const gBaseByte = guestU32.byteOffset;
    const sBaseByte = shadowU32.byteOffset;
    let startOff = 0;
    if (wholeBlockFastPath && useWasm && dwords >= 16) {
      const firstDiff = this.cmpFn!(
        (gBaseByte + (guestDw << 2)) | 0,
        (sBaseByte + (shadowDw << 2)) | 0,
        dwords | 0
      );
      if (firstDiff < 0) return 0;
      startOff = Math.floor(firstDiff / pageDw) * pageDw;
    }
    let runStart = -1;
    let runLen = 0;
    for (let off = startOff; off < dwords; off += pageDw) {
      const len = Math.min(pageDw, dwords - off);
      const dirty = useWasm && len >= 16
        ? this.cmpFn!((gBaseByte + ((guestDw + off) << 2)) | 0, (sBaseByte + ((shadowDw + off) << 2)) | 0, len | 0) >= 0
        : !slicesEqualJs(guestU32, guestDw + off, shadowU32, shadowDw + off, len);
      if (dirty) {
        shadowU32.set(guestU32.subarray(guestDw + off, guestDw + off + len), shadowDw + off);
        if (runStart < 0) {
          runStart = off;
          runLen = len;
        } else {
          runLen += len;
        }
      } else if (runStart >= 0) {
        outRuns.push(runStart, runLen);
        runStart = -1;
        runLen = 0;
      }
    }
    if (runStart >= 0) {
      outRuns.push(runStart, runLen);
    }
    return outRuns.length >>> 1;
  }
}

export const PREHASH_CTRL_EPOCH = 0;
export const PREHASH_CTRL_JOB_COUNT = 1;
export const PREHASH_CTRL_NEXT_JOB = 2;
export const PREHASH_CTRL_DONE_WORKERS = 3;
export const PREHASH_CTRL_CANCEL = 4;
export const PREHASH_CTRL_FAILED = 5;
export const PREHASH_HEADER_I32 = 8;
export const PREHASH_SLOT_I32 = 7;
export const PREHASH_MAX_JOBS = 1024;

export function buildTexPrehashWorkerSource(): string {
  return `"use strict";
const SEED0 = ${SEED0};
const SEED1 = ${SEED1};
const XXP2 = ${XXP2};
const XXP3 = ${XXP3};
const XXP4 = ${XXP4};
const PRIME1 = ${PRIME1};
const PRIME2 = ${PRIME2};
function rotl32(v, r) {
  return ((v << r) | (v >>> (32 - r))) | 0;
}
function fmix32(h, pA, pB) {
  h = Math.imul(h ^ (h >>> 16), pA);
  h = Math.imul(h ^ (h >>> 13), pB);
  return (h ^ (h >>> 16)) >>> 0;
}
function finalizeTailBytes(baseLo, baseHi, u8, tailStart, rem, totalBytes) {
  let tail = 0;
  for (let k = 0; k < rem; k++) tail |= u8[tailStart + k] << (k * 8);
  let lo = Math.imul(rotl32(((baseLo | 0) + Math.imul(tail | 0, XXP3) + (totalBytes | 0)) | 0, 17), XXP4);
  let hi = Math.imul(rotl32(((baseHi | 0) + Math.imul(tail | 0, PRIME1) + Math.imul(totalBytes | 0, XXP2)) | 0, 11), PRIME2);
  return [fmix32(lo, PRIME1, PRIME2), fmix32(hi, XXP2, XXP3)];
}
function hashAlignedShared64(hashFn, getHiFn, u8, baseOffset, byteLen) {
  const end = Math.min(u8.length, baseOffset + byteLen);
  const len = end - baseOffset;
  if (len <= 0) return [0, 0];
  const fullDw = len >>> 2;
  const rem = len & 3;
  const lo = fullDw > 0 ? (hashFn(baseOffset >>> 0, fullDw) >>> 0) : ((SEED0 + len) >>> 0);
  const hi = fullDw > 0 ? (getHiFn() >>> 0) : ((SEED1 + len) >>> 0);
  return rem === 0 ? [lo, hi] : finalizeTailBytes(lo, hi, u8, baseOffset + (fullDw << 2), rem, len);
}
self.onmessage = function(ev) {
  let i32 = null;
  try {
    const { wasmBytes, memory, jobBuf } = ev.data;
    i32 = new Int32Array(jobBuf);
    const u32 = new Uint32Array(jobBuf);
    const mod = new WebAssembly.Module(wasmBytes);
    const inst = new WebAssembly.Instance(mod, { env: { mem: memory } });
    const hashFn = inst.exports.hash;
    const getHiFn = inst.exports.getHi;
    const u8 = new Uint8Array(memory.buffer);
    self.postMessage({ ok: true });
    let seenEpoch = 0;
    for (;;) {
      const cur = Atomics.load(i32, ${PREHASH_CTRL_EPOCH});
      if (cur === -1 || Atomics.load(i32, ${PREHASH_CTRL_FAILED}) !== 0) break;
      if (cur === seenEpoch) {
        Atomics.wait(i32, ${PREHASH_CTRL_EPOCH}, seenEpoch);
        continue;
      }
      seenEpoch = cur;
      try {
        const jobCount = Atomics.load(i32, ${PREHASH_CTRL_JOB_COUNT});
        for (;;) {
          if (Atomics.load(i32, ${PREHASH_CTRL_CANCEL}) !== 0 || Atomics.load(i32, ${PREHASH_CTRL_FAILED}) !== 0) break;
          const idx = Atomics.add(i32, ${PREHASH_CTRL_NEXT_JOB}, 1);
          if (idx >= jobCount) break;
          const base = ${PREHASH_HEADER_I32} + idx * ${PREHASH_SLOT_I32};
          if (Atomics.compareExchange(i32, base + 4, 0, 1) !== 0) continue;
          const memOff = u32[base];
          const footBytes = u32[base + 1];
          const mipMemOff = u32[base + 2];
          const mipsExtent = u32[base + 3];
          let [lo, hi] = hashAlignedShared64(hashFn, getHiFn, u8, memOff, footBytes);
          if (mipsExtent > 0) {
            const [mLo, mHi] = hashAlignedShared64(hashFn, getHiFn, u8, mipMemOff, mipsExtent);
            lo = (Math.imul(lo, 31) ^ mLo) >>> 0;
            hi = (Math.imul(hi, 37) ^ mHi) >>> 0;
          }
          u32[base + 5] = lo;
          u32[base + 6] = hi;
          Atomics.store(i32, base + 4, 2);
        }
      } catch (err) {
        Atomics.store(i32, ${PREHASH_CTRL_FAILED}, 1);
        Atomics.store(i32, ${PREHASH_CTRL_CANCEL}, 1);
        self.postMessage({ ok: false, error: String(err && err.message || err) });
        break;
      } finally {
        Atomics.add(i32, ${PREHASH_CTRL_DONE_WORKERS}, 1);
        Atomics.notify(i32, ${PREHASH_CTRL_DONE_WORKERS});
      }
    }
  } catch (err) {
    if (i32) {
      Atomics.store(i32, ${PREHASH_CTRL_FAILED}, 1);
      Atomics.store(i32, ${PREHASH_CTRL_CANCEL}, 1);
      Atomics.notify(i32, ${PREHASH_CTRL_DONE_WORKERS});
    }
    self.postMessage({ ok: false, error: String(err && err.message || err) });
  }
};
`;
}

export class ParallelTexPrehasher {
  private workers: Worker[] = [];
  private blobUrl: string | null = null;
  private jobBuf: SharedArrayBuffer | null = null;
  private i32: Int32Array | null = null;
  private u32: Uint32Array | null = null;
  private _sharedBuffer: ArrayBufferLike | null = null;
  private _readyWorkers = 0;
  private _failed = false;
  private epoch = 0;
  private dispatchedWorkers = 0;
  private activeJobCount = 0;

  public get readyWorkers(): number {
    return !this._failed && this._readyWorkers === this.workers.length ? this._readyWorkers : 0;
  }

  public get sharedBuffer(): ArrayBufferLike | null {
    return this._sharedBuffer;
  }

  public get isActive(): boolean {
    return this.dispatchedWorkers > 0;
  }

  public get hasFailed(): boolean {
    return this._failed;
  }

  private failAndTerminate(): void {
    this._failed = true;
    if (this.i32) {
      Atomics.store(this.i32, PREHASH_CTRL_FAILED, 1);
      Atomics.store(this.i32, PREHASH_CTRL_CANCEL, 1);
      Atomics.store(this.i32, PREHASH_CTRL_EPOCH, -1);
      Atomics.notify(this.i32, PREHASH_CTRL_EPOCH, this.workers.length || 4);
      Atomics.notify(this.i32, PREHASH_CTRL_DONE_WORKERS, 4);
    }
    for (let i = 0; i < this.workers.length; i++) {
      try {
        this.workers[i]!.terminate();
      } catch {
      }
    }
    this.workers = [];
    this._readyWorkers = 0;
    this.dispatchedWorkers = 0;
    this.activeJobCount = 0;
  }

  public attach(memory: WebAssembly.Memory, workerCount = 2, onReady?: (count: number) => void): boolean {
    this.dispose();
    if (
      workerCount <= 0 ||
      typeof Worker !== "function" ||
      typeof SharedArrayBuffer !== "function" ||
      typeof Blob !== "function" ||
      typeof URL === "undefined" ||
      typeof URL.createObjectURL !== "function"
    ) {
      return false;
    }
    try {
      const wasmBytes = buildSimdHashWasm(true, 64, true);
      const jobBuf = new SharedArrayBuffer((PREHASH_HEADER_I32 + PREHASH_MAX_JOBS * PREHASH_SLOT_I32) * 4);
      const blob = new Blob([buildTexPrehashWorkerSource()], { type: "text/javascript" });
      const blobUrl = URL.createObjectURL(blob);
      const workers: Worker[] = [];
      this.jobBuf = jobBuf;
      this.i32 = new Int32Array(jobBuf);
      this.u32 = new Uint32Array(jobBuf);
      this._sharedBuffer = memory.buffer;
      this.blobUrl = blobUrl;
      this.epoch = 0;
      this._readyWorkers = 0;
      this._failed = false;
      this.dispatchedWorkers = 0;
      this.activeJobCount = 0;

      for (let i = 0; i < workerCount; i++) {
        const w = new Worker(blobUrl);
        w.onmessage = (ev: MessageEvent) => {
          if (ev.data && ev.data.ok) {
            if (!this._failed) {
              this._readyWorkers++;
              if (onReady && this._readyWorkers === workerCount) onReady(this._readyWorkers);
            }
          } else {
            this.failAndTerminate();
          }
        };
        w.onerror = () => {
          this.failAndTerminate();
        };
        w.onmessageerror = () => {
          this.failAndTerminate();
        };
        w.postMessage({ wasmBytes, memory, jobBuf });
        workers.push(w);
      }
      this.workers = workers;
      return true;
    } catch {
      this.dispose();
      return false;
    }
  }

  public writeJob(slot: number, memOff: number, footBytes: number, mipMemOff: number, mipsExtent: number): boolean {
    if (this._failed || !this.u32 || !this.i32 || slot < 0 || slot >= PREHASH_MAX_JOBS) return false;
    if ((memOff & 3) !== 0 || footBytes < 128) return false;
    if (mipsExtent > 0 && (mipMemOff & 3) !== 0) return false;
    const base = PREHASH_HEADER_I32 + slot * PREHASH_SLOT_I32;
    this.u32[base] = memOff >>> 0;
    this.u32[base + 1] = footBytes >>> 0;
    this.u32[base + 2] = mipMemOff >>> 0;
    this.u32[base + 3] = mipsExtent >>> 0;
    this.i32[base + 4] = 0;
    this.u32[base + 5] = 0;
    this.u32[base + 6] = 0;
    return true;
  }

  public beginFrame(jobCount: number): boolean {
    if (
      this._failed ||
      !this.i32 ||
      this.workers.length === 0 ||
      this._readyWorkers < this.workers.length ||
      jobCount <= 0
    ) {
      return false;
    }
    const clamped = Math.min(jobCount, PREHASH_MAX_JOBS);
    this.dispatchedWorkers = this.workers.length;
    this.activeJobCount = clamped;
    Atomics.store(this.i32, PREHASH_CTRL_DONE_WORKERS, 0);
    Atomics.store(this.i32, PREHASH_CTRL_CANCEL, 0);
    Atomics.store(this.i32, PREHASH_CTRL_NEXT_JOB, 0);
    Atomics.store(this.i32, PREHASH_CTRL_JOB_COUNT, clamped);
    this.epoch++;
    Atomics.store(this.i32, PREHASH_CTRL_EPOCH, this.epoch);
    Atomics.notify(this.i32, PREHASH_CTRL_EPOCH, this.dispatchedWorkers);
    return true;
  }

  public getOrComputeHash(
    slot: number,
    hasher: ExactU32Hasher,
    u8: Uint8Array,
    memOff: number,
    footBytes: number,
    mipMemOff: number,
    mipsExtent: number,
    u32View?: Uint32Array
  ): number {
    const i32 = this.i32;
    const u32 = this.u32;
    if (
      !this._failed &&
      i32 &&
      u32 &&
      slot >= 0 &&
      slot < this.activeJobCount &&
      Atomics.load(i32, PREHASH_CTRL_FAILED) === 0
    ) {
      const base = PREHASH_HEADER_I32 + slot * PREHASH_SLOT_I32;
      const st = Atomics.load(i32, base + 4);
      if (st === 2) {
        hasher.lastHi = u32[base + 6]! >>> 0;
        return u32[base + 5]! >>> 0;
      }
      if (st === 0 && Atomics.compareExchange(i32, base + 4, 0, 1) === 0) {
        let lo = hasher.hashBytes(u8, memOff, footBytes, u32View);
        let hi = hasher.lastHi;
        if (mipsExtent > 0) {
          const mLo = hasher.hashBytes(u8, mipMemOff, mipsExtent, u32View);
          const mHi = hasher.lastHi;
          lo = (Math.imul(lo, 31) ^ mLo) >>> 0;
          hi = (Math.imul(hi, 37) ^ mHi) >>> 0;
        }
        u32[base + 5] = lo;
        u32[base + 6] = hi;
        Atomics.store(i32, base + 4, 2);
        hasher.lastHi = hi;
        return lo;
      }
      for (let spins = 0; spins < 40000; spins++) {
        if (this._failed || Atomics.load(i32, PREHASH_CTRL_FAILED) !== 0) break;
        if (Atomics.load(i32, base + 4) === 2) {
          hasher.lastHi = u32[base + 6]! >>> 0;
          return u32[base + 5]! >>> 0;
        }
      }
    }
    let lo = hasher.hashBytes(u8, memOff, footBytes, u32View);
    let hi = hasher.lastHi;
    if (mipsExtent > 0) {
      const mLo = hasher.hashBytes(u8, mipMemOff, mipsExtent, u32View);
      const mHi = hasher.lastHi;
      lo = (Math.imul(lo, 31) ^ mLo) >>> 0;
      hi = (Math.imul(hi, 37) ^ mHi) >>> 0;
    }
    hasher.lastHi = hi;
    return lo;
  }

  public endFrame(timeoutMs = 2000): void {
    const n = this.dispatchedWorkers;
    const i32 = this.i32;
    if (n <= 0 || !i32) {
      this.activeJobCount = 0;
      return;
    }
    Atomics.store(i32, PREHASH_CTRL_CANCEL, 1);
    const deadline = performance.now() + timeoutMs;
    for (;;) {
      if (this._failed || Atomics.load(i32, PREHASH_CTRL_FAILED) !== 0) {
        this.failAndTerminate();
        return;
      }
      const done = Atomics.load(i32, PREHASH_CTRL_DONE_WORKERS);
      if (done >= n) break;
      const rem = deadline - performance.now();
      if (rem <= 0) {
        this.failAndTerminate();
        return;
      }
      try {
        Atomics.wait(i32, PREHASH_CTRL_DONE_WORKERS, done, Math.min(5, Math.max(1, Math.ceil(rem))));
      } catch {
      }
    }
    this.dispatchedWorkers = 0;
    this.activeJobCount = 0;
  }

  public dispose(): void {
    if (this.i32 && this.workers.length > 0) {
      Atomics.store(this.i32, PREHASH_CTRL_CANCEL, 1);
      Atomics.store(this.i32, PREHASH_CTRL_EPOCH, -1);
      Atomics.notify(this.i32, PREHASH_CTRL_EPOCH, this.workers.length);
    }
    for (let i = 0; i < this.workers.length; i++) {
      try {
        this.workers[i]!.terminate();
      } catch {
      }
    }
    this.workers = [];
    if (this.blobUrl) {
      try {
        URL.revokeObjectURL(this.blobUrl);
      } catch {
      }
      this.blobUrl = null;
    }
    this.jobBuf = null;
    this.i32 = null;
    this.u32 = null;
    this._sharedBuffer = null;
    this._readyWorkers = 0;
    this._failed = false;
    this.dispatchedWorkers = 0;
    this.activeJobCount = 0;
  }
}
