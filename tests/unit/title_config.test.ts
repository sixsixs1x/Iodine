import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { sanitizeAnalysisToml } from "../../tools/codegen.js";

const ROOT = path.resolve(__dirname, "..", "..");

const TITLE_LITERAL_RE =
  /(?:0x)?(?:4d5309c9|4d5308ab)(?:u|ul|ull)?|(?<![a-z0-9])(?:forza|fh1|gears\s+of\s+war|gow3|speechfacade|xmediafacade|eh_fh1|geargame)(?![a-z0-9])/i;

function walkSourceFiles(dir: string): string[] {
  const out: string[] = [];
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walkSourceFiles(full));
    else if (/\.(ts|js|cpp|hpp|h|c)$/i.test(entry.name)) out.push(full);
  }
  return out.sort();
}

describe("Declarative title-config.json & Title-Neutral Shims", () => {
  it("declares Gears of War 3 (4D5308AB) config with VFS 0x1123 disabled", () => {
    const cfgPath = path.join(ROOT, "title-config.json");
    const cfg = JSON.parse(fs.readFileSync(cfgPath, "utf8"));

    expect(cfg.schemaVersion).toBe(1);
    expect(cfg.titleId).toBe("4D5308AB");
    expect(cfg.titleName).toBe("Gears of War 3");
    expect(cfg.modulePrefix).toMatch(/^[a-z0-9_]+$/);
    expect(cfg.vfs?.enableZipExtraField0x1123).toBe(false);
    expect(cfg.expectedDump?.titleId).toBe("4D5308AB");
    expect(cfg.expectedDump?.discVersion).toBe("0.0.0.11");
    expect(cfg.expectedDump?.titleUpdateVersion).toBe("0.0.6.11");
    expect(cfg.expectedDump?.isoSize).toBe(8738846720);
    expect(cfg.expectedDump?.tuPackageSize).toBe(3399680);
    expect(cfg.expectedDump?.xgd3Magic).toBe("MICROSOFT*XBOX*MEDIA");
    expect(cfg.minCompiledFunctions).toBeGreaterThanOrEqual(55000);
    expect(cfg.minDispatchMappings).toBeGreaterThanOrEqual(290000);
    expect(Array.isArray(cfg.dynamicModules)).toBe(true);
  });

  it("title-literal scanner catches hex literals (0x4D5308ABu) and underscore-joined symbols", () => {
    for (const sample of [
      "0x4D5308AB",
      "0x4D5308ABu",
      "0x4d5309c9",
      "eh_fh1_pch.h",
      "iodine_gow3",
      "SpeechFacade_default.xex",
      "GearGame/CookedXenon",
    ]) {
      expect(TITLE_LITERAL_RE.test(sample), `scanner must catch '${sample}'`).toBe(true);
    }
  });

  it("keeps src/web-runtime/ and tools/host/ free of hardcoded game title literals", () => {
    const files = [
      ...walkSourceFiles(path.join(ROOT, "src", "web-runtime")),
      ...walkSourceFiles(path.join(ROOT, "tools", "host")),
    ];
    expect(files.length).toBeGreaterThan(20);
    const hits: string[] = [];
    for (const f of files) {
      const text = fs.readFileSync(f, "utf8");
      const m = text.match(TITLE_LITERAL_RE);
      if (m) {
        hits.push(`${path.relative(ROOT, f)}: matched '${m[0]}'`);
      }
    }
    expect(hits).toEqual([]);
  });

  it("sanitizeAnalysisToml allowlists structural facts and strips commented/spaced midasm hooks and unknown sections", () => {
    const sample = `
setjmp_address = 0x82100000
non_argument_as_local = true
host_overridden_functions = [0x82000000]
[project]
name = "should_strip"
[[midasm_hook]] # trailing comment
address = 0x82123456
name = "HookOne"
[[ midasm_hook ]]
address = 0x82123460
[[midasm_hooks]]
address = 0x82123470
[custom_patch]
foo = "bar"
[rexcrt]
memcpy = 0x82200000
[[switch_tables]]
address = 0x82300000
labels = [0x82300010, 0x82300020]
[functions."0x82400000"]
size = 0x40
`;
    const res = sanitizeAnalysisToml(sample);
    expect(res.strippedHooks).toBe(3);
    expect(res.strippedUnknownSections).toBe(2);
    expect(res.text).toContain("setjmp_address = 0x82100000");
    expect(res.text).toContain("[rexcrt]");
    expect(res.text).toContain("[[switch_tables]]");
    expect(res.text).toContain('[functions."0x82400000"]');
    expect(res.text).not.toMatch(/midasm_hook|HookOne|custom_patch|should_strip|host_overridden_functions|non_argument_as_local/);
  });
});
