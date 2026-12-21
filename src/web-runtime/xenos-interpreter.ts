import { translateXenosShaderToWgsl, vfetchSpecializedFormats, type ReplayInterpreter } from "./xenos-wgsl";
import { interpreterBody } from "./xenos-interpreter-wgsl";

type Input = Parameters<ReplayInterpreter["prepare"]>[0];
const formats = new Set(vfetchSpecializedFormats());
const vectors = new Set([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,25]);
const scalars = new Set([0,1,2,3,5,6,8,9,10,11,12,13,14,16,17,19,22,23,25,27,28,29,40,42,43,44,45,46,47,48,49,50]);
const extraVectors = new Set([19,20,21,22,23,24,26,27,28,29]);
const extraScalars = new Set([4,7,15,18,20,21,24,26,30,31,32,33,34,35,36,37,38,39]);

export function decodeProgram(input: Input) {
  const { isPixel, ucode, cfs, usedVertexSlots, textureBindings, interpCount } = input;
  if (interpCount > 10) throw new Error("Interpreter varying capacity");
  const dimensions = isPixel ? [...Array<number>(12).fill(1), 3, 2] : [0];
  const bindings = dimensions.map((dimension, bindIndex) => ({ dimension, bindIndex, fetchSlot: -1 }));
  for (const tb of textureBindings) {
    const slot = bindings.find(b => b.dimension === tb.dimension && b.fetchSlot < 0);
    if (!slot) throw new Error("Interpreter texture capacity");
    slot.fetchSlot = tb.fetchSlot;
  }
  const words: number[] = [];
  const starts: number[] = [];
  const jumps: [number, number][] = [];
  let vertex = -1;
  let extended = false;
  const openLoops: number[] = [];
  const cyclic = cfs.some((cf,i) => cf.opcode === 7 || (cf.opcode === 11 && (cf.d0 & 8191) < i));
  for (let i = 0; i < cfs.length; i++) {
    const { opcode, d0, d1 } = cfs[i];
    starts.push(words.length / 4);
    if (cyclic) words.push(0,0,0,9);
    if (opcode === 0 || opcode === 12 || opcode === 15) continue;
    if (opcode === 7 || opcode === 8) {
      const dest = d0 & 8191;
      if (opcode === 7) {
        if (openLoops.length >= 4 || dest <= i || dest > cfs.length) throw new Error("Unsupported loop start");
        openLoops.push(i);
      } else {
        const openLoop = openLoops.pop();
        if (openLoop === undefined || dest !== openLoop + 1 || (cfs[openLoop].d0 & 8191) !== i+1)
          throw new Error("Unsupported loop end");
      }
      extended = true;
      jumps.push([words.length, dest]);
      words.push(0, d0, d1, opcode);
      continue;
    }
    if (opcode === 11) {
      const dest = d0 & 8191;
      if (dest === i || dest > cfs.length) throw new Error("Invalid interpreter jump, expected forward or bounded backward target");
      if (dest < i) extended = true;
      jumps.push([words.length, dest]);
      words.push(0, d0, d1, 3);
      continue;
    }
    if (![1,2,3,4,5,6,13,14].includes(opcode)) throw new Error("Unsupported interpreter clause " + opcode);
    const count = (d0 >>> 12) & 7;
    if (opcode >= 3) {
      words.push(words.length / 4 + 1 + count, opcode === 5 || opcode === 6 ? 0x4000 : 0, d1 ^ 1024, 3);
    }
    for (let k = 0; k < count; k++) {
      const at = ((d0 & 4095) + k) * 3;
      if (at + 2 >= ucode.length) throw new Error("Truncated interpreter clause");
      const a = ucode[at], b = ucode[at + 1], c = ucode[at + 2];
      if (!(d0 & (1 << (16 + 2*k)))) {
        const v = (c >>> 24) & 31, s = a >>> 26;
        if (!vectors.has(v) || !scalars.has(s)) {
          if ((!vectors.has(v) && !extraVectors.has(v)) || (!scalars.has(s) && !extraScalars.has(s)))
            throw new Error("Unsupported interpreter ALU " + v + "/" + s);
          extended = true;
        }
        words.push(a,b,c,0);
        continue;
      }
      const op = a & 31;
      if (op === 0 && !isPixel) {
        if (!formats.has((b >>> 16) & 63)) throw new Error("Unsupported vertex format");
        if (!(b & (1 << 30))) {
          const slot = usedVertexSlots.indexOf(((a >>> 20) & 31)*3 + ((a >>> 25) & 3));
          if (slot < 0 || slot >= 16) throw new Error("Interpreter vertex slot");
          vertex = slot | (((a >>> 5) & 63) << 4) | ((a >>> 30) << 10)
            | (((b >>> 15) & 1) << 12) | ((c & 255) << 13);
        }
        if (vertex < 0) throw new Error("Orphan mini fetch");
        words.push(a,b,c,1 | (vertex << 4));
      } else if (op === 1) {
        const slot = bindings.findIndex(t => t.fetchSlot === ((a >>> 20) & 31) && t.dimension === ((c >>> 14) & 3));
        if (slot < 0 || (b & (1 << 29)) || (c & 1)) throw new Error("Unsupported texture addressing");
        words.push(a,b,c,2 | (slot << 4));
      } else if (op === 18 && isPixel) {
        extended = true;
        words.push(a,b,c,6);
      } else if (op === 19) {
        words.push(a,b,c,5);
      } else throw new Error("Unsupported interpreter fetch " + op);
    }
    if (opcode % 2 === 0) words.push(0,0,0,4);
  }
  if (openLoops.length !== 0) throw new Error("Unclosed interpreter loop");
  starts.push(words.length / 4);
  words.push(0,0,0,4);
  for (const [at, dest] of jumps) words[at] = starts[dest];
  return { bindings, data: new Uint32Array(words), extended };
}

export function createInterpreter(device: GPUDevice): ReplayInterpreter {
  const buffer = device.createBuffer({ size: 4 << 20, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  let cursor = 0;
  const bodies = new Map<number, string>();
  const uploaded = [false, true].map(() => new WeakMap<Uint32Array, ReturnType<ReplayInterpreter["prepare"]>>());
  return {
    buffer,
    prepare(input) {
      const programs = uploaded[Number(input.isPixel)];
      const cached = programs.get(input.ucode);
      if (cached && input.interpCount <= cached.lanes) return cached;
      const { bindings, data, extended } = decodeProgram(input);
      if (cursor + data.byteLength > buffer.size) throw new Error("Interpreter program arena exhausted");
      const offset = cursor / 16;
      device.queue.writeBuffer(buffer, cursor, data);
      cursor += data.byteLength;
      const key = Number(input.isPixel) | Number(input.writesDepth) << 1 | Number(extended) << 2;
      if (!bodies.has(key)) bodies.set(key, interpreterBody(input.isPixel, input.writesDepth, extended));
      const program = { offset, bindings, lanes: 10, extended, body: bodies.get(key)! };
      programs.set(input.ucode, program);
      return program;
    },
  };
}

export function seedStages(interpreter: ReplayInterpreter, extended = false) {
  const empty = new Uint32Array(3);
  const depth = new Uint32Array([0x1001, 0x2000, 0, (50 << 26) | 0x18000 | 61, 0, 0]);
  const stage = (ps: boolean, rect: boolean, targets: number, z = false) =>
    translateXenosShaderToWgsl(z ? depth : empty, ps, 0, targets, rect, { replayInterpreter: interpreter });
  const vertices = [stage(false, false, 1), stage(false, true, 1)];
  const fragments = [stage(true, false, 0), stage(true, false, 0, true), stage(true, false, 1)];
  if (extended) {
    const program = new Uint32Array([0x1001, 0x2000, 0, (50 << 26) | 0xf8000, 0, 19 << 24]);
    for (const rect of [false, true]) {
      vertices.push(translateXenosShaderToWgsl(program, false, 0, 1, rect, { replayInterpreter: interpreter }));
    }
    fragments.push(translateXenosShaderToWgsl(program, true, 0, 1, false, { replayInterpreter: interpreter }));
  }
  return {
    vertices,
    fragments,
  };
}
