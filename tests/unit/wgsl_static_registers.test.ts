import { describe, expect, it } from "vitest";
import { lowerStaticRegisters, translateXenosShaderToWgsl } from "../../src/web-runtime/xenos-wgsl";

function syntheticShader(pixel: boolean, relative = false): string {
  const cf = [1 | (1 << 12), 2 << 12, 0];
  const dest = 12 | (relative ? 1 << 6 : 0) | (15 << 16) | (50 << 26);
  const sources = (1 << 31) | (1 << 30) | (3 << 16) | (1 << 8);
  return translateXenosShaderToWgsl(new Uint32Array([...cf, dest, 0, sources]), pixel, 2).wgsl;
}

const declaration = "var r: array<vec4<f32>, 8>;";

describe("lowerStaticRegisters", () => {
  it.each([false, true])("round-trips all static translator accesses (pixel=%s)", pixel => {
    const original = syntheticShader(pixel);
    expect(original).toContain("r[12]");
    expect(original).toContain("r[3]");
    const result = lowerStaticRegisters(original);
    expect(result).not.toMatch(/\bvar r:|\br\s*\[/);
    const regs = [...new Set(Array.from(original.matchAll(/\br\[(\d+)\]/g), m => Number(m[1])))];
    const locals = regs.sort((a, b) => a - b)
      .map(i => `var xe_reg${i}: vec4<f32> = vec4<f32>(0.0);`).join("\n  ");
    expect(result).toContain(locals);
    const array = original.match(/var r: array<vec4<f32>, \d+>;/)![0];
    expect(result.replace(locals, array).replace(/\bxe_reg(\d+)\b/g, "r[$1]")).toBe(original);
    expect(lowerStaticRegisters(result)).toBe(result);
  });

  it("leaves a translator shader with both literal and relative destinations intact", () => {
    const original = syntheticShader(false, true);
    expect(original).toContain("r[0] =");
    expect(original).toContain("r[clamp(");
    expect(lowerStaticRegisters(original)).toBe(original);
  });

  it("preserves comments, unrelated identifiers, fields and component accesses", () => {
    const prefix = `// ${declaration} r[x]\nfn main() {\n  /* r[99] } */\n  `;
    const suffix = " + arr[4].r + _r[1].x + data.r[5] + r2.x;\n}";
    const input = prefix + declaration + "\n  r[7].x = r [ 2 ].y + r[7].w" + suffix;
    expect(lowerStaticRegisters(input)).toBe(prefix +
      "var xe_reg2: vec4<f32> = vec4<f32>(0.0);\n  var xe_reg7: vec4<f32> = vec4<f32>(0.0);" +
      "\n  xe_reg7.x = xe_reg2.y + xe_reg7.w" + suffix);
  });

  it.each(["r[i]", "r[1 + 2]", "r[-1]", "r[8]", "r[999]", "r", "&r", "r[0u]"])(
    "rolls back all edits on unsupported use %s", use => {
      const input = `fn main() { ${declaration} r[1] = r[2]; let a = ${use}; }`;
      expect(lowerStaticRegisters(input)).toBe(input);
    },
  );

  it.each([
    "fn main() { r[0] = r[1]; }",
    `fn a() { ${declaration} } fn b() { ${declaration} }`,
    `fn a() { ${declaration} } fn b() { let a = r[1]; }`,
    `fn a() { ${declaration} { var r: vec4<f32>; r[0] = 0.0; } }`,
    `fn a() { ${declaration} let xe_reg1 = r[1]; }`,
    `fn a() { ${declaration} let a = r[1]; /* /* nested */ r[i] */ }`,
    "fn a() { var r: array<vec4<i32>, 8>; let a = r[1]; }",
  ])("leaves ambiguous or unsupported input unchanged (#%#)", input => {
    expect(lowerStaticRegisters(input)).toBe(input);
  });
});
