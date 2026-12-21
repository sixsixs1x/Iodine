import { describe, expect, it } from "vitest";
import { lowerStaticRegisters, translateXenosShaderToWgsl } from "../../src/web-runtime/xenos-wgsl";

type Clause = [number, number];
const exec = (address: number, op = 1, count = 1, seq = 0): Clause =>
  [address | (count << 12) | (seq << 16), op << 12];
const jump = (target: number, flags = 0, cond = true): Clause =>
  [target | flags, (11 << 12) | (Number(cond) << 10)];
const scalar = (op: number, mask = 0, predicated = false) =>
  [(op << 26) | (mask << 20), Number(predicated) << 28, 1 << 29];

function translate(cf: Clause[], instructions: number[][]) {
  const words: number[] = [];
  for (let i = 0; i < cf.length; i += 2) {
    const [a, b] = cf[i];
    const [c, d] = cf[i + 1] ?? [0, 0];
    words.push(a, b | (c << 16), (c >>> 16) | (d << 16));
  }
  return translateXenosShaderToWgsl(new Uint32Array([...words, ...instructions.flat()]), true, 2, 1,
    false, { paramGenPos: -1, enableAlphaTest: false });
}

describe("scalar result liveness", () => {
  it("drops unused arithmetic and stores while preserving masks, clamp and co-issue order", () => {
    const both = scalar(2, 10);
    both[0] |= (5 << 16) | (1 << 25);
    both[2] |= (1 << 31) | (1 << 30);
    const { wgsl } = translate([exec(1, 2, 2)], [scalar(48), both]);
    expect(wgsl).not.toMatch(/\bps\b|s3v_0|s_res_0|sin\(/);
    expect(wgsl).toMatch(/let v_res_1[\s\S]*let s_res_1 = clamp\([\s\S]*r\[0\]\.xz = v_res_1\.xz;\s*r\[0\]\.yw = vec2<f32>\(s_res_1\)/);
  });

  it.each([1, 3, 4, 26, 50])("retains the input of previous-result opcode %i", op => {
    const { wgsl } = translate([exec(1, 2, 3)], [scalar(0), scalar(48), scalar(op, 1)]);
    expect(wgsl.match(/ps = s_res_\d+;/g)).toEqual(["ps = s_res_1;"]);
    expect(wgsl).toMatch(/let s_res_2 = .*\bps\b/);
  });

  it("unions the skipped paths of conditional clauses and predicated instructions", () => {
    const { wgsl } = translate([exec(2), exec(3, 3), exec(4, 2, 2)],
      [scalar(0), scalar(2), scalar(48, 0, true), scalar(50, 1)]);
    expect(wgsl.match(/ps = s_res_\d+;/g)).toEqual(["ps = s_res_0;", "ps = s_res_1;", "ps = s_res_2;"]);
  });

  it("retains side effects and unsupported diagnostics even when ps is dead", () => {
    const result = translate([exec(1, 2, 4)], [scalar(23), scalar(27), scalar(35), scalar(41)]);
    expect(result.wgsl).toContain("a0 = i32(clamp(floor(s3v_0.w");
    expect(result.wgsl).toContain("p0 = (s3v_1.w == 0.0)");
    expect(result.wgsl).toContain("if (ks_2) { discard; }");
    expect(result.unsupportedOpcodes).toContain("alu_scal:41");
  });
});

describe("structured forward control flow", () => {
  it("matches the original execution trace for all paths through nested and sequential branches", () => {
    const branch = (target: number, bit: number, cond: boolean): Clause =>
      [target, (11 << 12) | (bit << 2) | (Number(cond) << 10)];
    const cf = [branch(5, 0, true), exec(5), branch(4, 1, false), exec(6), exec(7),
      branch(8, 2, true), exec(8), jump(9, 0x2000), exec(9), exec(10, 2)];
    const { wgsl } = translate(cf, Array.from({ length: 6 }, () => scalar(2, 1)));
    expect(wgsl).not.toMatch(/\bpc\b/);
    const body = wgsl.slice(wgsl.indexOf("@fragment"), wgsl.indexOf("var ps_out"));
    for (let flags = 0; flags < 8; flags++) {
      const bit = (index: number) => Boolean(flags & (1 << index));
      const expected: number[] = [];
      for (let pc = 0; pc < cf.length;) {
        const [word, op] = cf[pc++];
        if ((op >>> 12) === 11) {
          if ((word & 0x2000) || bit((op >>> 2) & 255) === Boolean(op & 0x400)) pc = word & 0x1fff;
        } else {
          expected.push((word & 0xfff) - 5);
        }
      }
      const active: boolean[] = [];
      const actual: number[] = [];
      for (const line of body.split("\n").map(s => s.trim())) {
        const test = /^if \((!?)xe_bool\((\d+)u\)\) \{$/.exec(line);
        const result = /^let s_res_(\d+) =/.exec(line);
        if (test) active.push(bit(Number(test[2])) !== Boolean(test[1]));
        if (line === "} else {") active.push(!active.pop());
        if (line === "}") active.pop();
        if (result && active.every(Boolean)) actual.push(Number(result[1]));
      }
      expect(active).toHaveLength(0);
      expect(actual).toEqual(expected);
    }
  });

  it("keeps both arms' live values and puts the join outside the predicate", () => {
    const { wgsl } = translate([jump(3, 0x4000, false), exec(3), jump(4, 0x2000), exec(4), exec(5, 2)],
      [scalar(48), scalar(49), scalar(50, 1)]);
    expect(wgsl).not.toMatch(/\bpc\b/);
    expect(wgsl).toMatch(/if \(p0\) \{[^{}]*ps = s_res_0;\s*\} else \{[^{}]*ps = s_res_1;\s*\}\s*let s_res_2 = ps;/);
  });

  it("preserves nested derivative execution and dynamic indexing", () => {
    const relative = scalar(2, 1);
    relative[2] |= 0x40;
    const { wgsl } = translate([jump(4), jump(3, 0x4000), exec(3, 1, 1, 1), exec(4), exec(5, 2)],
      [[18, 0x688, 0], relative, scalar(50, 1)]);
    expect(wgsl).not.toMatch(/\bpc\b/);
    expect(wgsl).toMatch(/if \(!xe_bool\(0u\)\) \{\s*if \(!p0\) \{[^{}]*dpdx\([^{}]*dpdy\([^{}]*\}\s*let s3v_1 = r\[clamp\(/);
    expect(lowerStaticRegisters(wgsl)).toBe(wgsl);
  });

  it("falls back for crossing branches and preserves the bypassed producer", () => {
    const { wgsl } = translate([exec(3), jump(4), jump(5), exec(4), exec(5), exec(6, 2)],
      [scalar(0), scalar(2), scalar(3), scalar(50, 1)]);
    expect(wgsl).toContain("if (pc == 4u)");
    expect(wgsl).toContain("ps = s_res_0;");
  });

  it("keeps cyclic state and stores across back edges", () => {
    const { wgsl } = translate([exec(2), jump(0), exec(3, 2)], [scalar(48), scalar(49)]);
    expect(wgsl).toContain("switch (pc)");
    expect(wgsl.match(/ps = s_res_/g)).toHaveLength(2);
  });
});
