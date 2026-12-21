import { describe, expect, it } from "vitest";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const root = process.cwd();
const hookPath = path.join(root, "tools", "git-hooks", "pre-push");

function findSh(): string {
  const candidates = [
    "C:\\Program Files\\Git\\bin\\sh.exe",
    "C:\\Program Files\\Git\\usr\\bin\\sh.exe",
    "/bin/sh",
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return "sh";
}

describe("scaffold guards", () => {
  it("idle page asks for Xbox 360 Gears of War 3 (4D5308AB) with 1280x720 canvas and no external URLs", () => {
    const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
    expect(html).toMatch(/Gears of War 3/i);
    expect(html).toContain("4D5308AB");
    expect(html).toMatch(/<canvas\s+id="screen"\s+width="1280"\s+height="720"\s+hidden>/);
    expect(html).not.toMatch(/https?:\/\//i);
  });

  it("package.json has zero runtime dependencies", () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
    expect(pkg.private).toBe(true);
    expect(pkg.dependencies).toBeUndefined();
  });

  it("gitignore blocks all Xbox 360, UE3, Bink, TU, archive, and build artifacts", () => {
    const gi = fs.readFileSync(path.join(root, ".gitignore"), "utf8");
    for (const pat of [
      "build/",
      "dist/",
      "node_modules/",
      ".npm-cache/",
      "assets-staging/",
      "recomp/",
      "generated/",
      "shader_cache/",
      "saves/",
      ".toolchains/",
      "TUs/",
      "TU_*",
      "tu[0-9a-fA-F]*_*",
      "*.iso",
      "*.xiso",
      "*.xex",
      "*.xexp",
      "*.god",
      "*.stfs",
      "*.xxx",
      "*.tfc",
      "*.bik",
      "*.upk",
      "*.u",
      "*.ini.xbox",
      "*.xma",
      "*.xwb",
      "*.xsb",
      "*.hlsl",
      "*.wasm",
      "*.spv",
      "*.dxil",
      "*.wgsl",
      "*.zip",
    ]) {
      expect(gi, `missing .gitignore entry ${pat}`).toContain(pat);
    }
  });

  it("pre-push hook uses LF line endings and blocks Xbox 360 / UE3 / Bink / TUs case-insensitively", () => {
    const hookRaw = fs.readFileSync(hookPath, "utf8");
    expect(hookRaw.includes("\r")).toBe(false);
    expect(hookRaw).toContain("MAX_BYTES=2097152");
    const m = hookRaw.match(/^FORBIDDEN='([^']+)'$/m);
    expect(m).not.toBeNull();
    const re = new RegExp(m![1]);
    for (const bad of [
      "default.xex",
      "DEFAULT.XEX",
      "tu6/default.xexp",
      "disc.ISO",
      "TUs/Title Update 6 - Media ID 58122AD6/TU_16L625B_000001C000000.00000000001GB",
      "TU_16L625B_000001C000000",
      "tu0000000c_00000000",
      "GearGame/CookedXenon/Startup.xxx",
      "GearGame/CookedXenon/Textures.tfc",
      "GearGame/Movies/EpicLogo.bik",
      "GearGame/Content/Map.upk",
      "GearGame/Script/Core.u",
      "Coalesced_INT.ini.xbox",
      "voice.xma",
      "bank.xwb",
      "sound.xsb",
      "translated.hlsl",
      "build/recomp_001.cpp",
      "dist/index.html",
      ".npm-cache/foo",
      "assets-staging/disc/default.xex",
      "shader_cache/vs_01.spv",
      "shader_cache/vs_01.wgsl",
      "docs/scoreboard.json",
    ]) {
      expect(re.test(bad.toLowerCase()), `expected forbidden: ${bad}`).toBe(true);
    }
    for (const good of [
      "src/host/main.ts",
      "src/web-runtime/files.ts",
      "tools/play.js",
      "README.md",
      "title-config.json",
    ]) {
      expect(re.test(good.toLowerCase()), `expected allowed: ${good}`).toBe(false);
    }
  });

  it("pre-push hook fails closed on unreadable object SHAs and catches duplicate-blob forbidden paths", () => {
    const sh = findSh();
    const zero = "0".repeat(40);

    const badRes = spawnSync(sh, [hookPath], {
      cwd: root,
      input: `refs/heads/test ${"f".repeat(40)} refs/heads/test ${zero}\n`,
      encoding: "utf8",
    });
    expect(badRes.status).not.toBe(0);

    const blobSha = execFileSync("git", ["rev-parse", "HEAD:README.md"], {
      cwd: root,
      encoding: "utf8",
    }).trim();
    const blobRes = spawnSync(sh, [hookPath], {
      cwd: root,
      input: `refs/tags/blob-test ${blobSha} refs/tags/blob-test ${zero}\n`,
      encoding: "utf8",
    });
    expect(blobRes.status).not.toBe(0);
    expect(blobRes.stderr).toContain("unsupported object type: blob");

    const treeSha = execFileSync("git", ["rev-parse", "HEAD^{tree}"], {
      cwd: root,
      encoding: "utf8",
    }).trim();
    const treeRes = spawnSync(sh, [hookPath], {
      cwd: root,
      input: `refs/tags/tree-test ${treeSha} refs/tags/tree-test ${zero}\n`,
      encoding: "utf8",
    });
    expect(treeRes.status).not.toBe(0);
    expect(treeRes.stderr).toContain("unsupported object type: tree");

    const headSha = execFileSync("git", ["rev-parse", "HEAD"], { cwd: root, encoding: "utf8" }).trim();
    const headRes = spawnSync(sh, [hookPath], {
      cwd: root,
      input: `refs/heads/main ${headSha} refs/heads/main ${zero}\n`,
      encoding: "utf8",
    });
    expect(headRes.status, headRes.stderr).toBe(0);

    const uniq = `${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    const tmpRepo = path.join(root, "build", `hook-test-${uniq}`);
    fs.rmSync(tmpRepo, { recursive: true, force: true });
    fs.mkdirSync(path.join(tmpRepo, "docs"), { recursive: true });
    fs.mkdirSync(path.join(tmpRepo, "GearGame", "CookedXenon"), { recursive: true });
    try {
      execFileSync("git", ["init", "-q"], { cwd: tmpRepo });
      execFileSync("git", ["config", "user.email", "test@local"], { cwd: tmpRepo });
      execFileSync("git", ["config", "user.name", "Test"], { cwd: tmpRepo });
      fs.writeFileSync(path.join(tmpRepo, "docs", ".gitkeep"), "");
      fs.writeFileSync(path.join(tmpRepo, "GearGame", "CookedXenon", "Startup.xxx"), "");
      execFileSync("git", ["add", "-f", "docs/.gitkeep", "GearGame/CookedXenon/Startup.xxx"], {
        cwd: tmpRepo,
      });
      execFileSync("git", ["commit", "-q", "-m", "test dup blob"], { cwd: tmpRepo });
      const tmpHead = execFileSync("git", ["rev-parse", "HEAD"], { cwd: tmpRepo, encoding: "utf8" }).trim();
      const dupRes = spawnSync(sh, [hookPath], {
        cwd: tmpRepo,
        input: `refs/heads/main ${tmpHead} refs/heads/main ${zero}\n`,
        encoding: "utf8",
      });
      expect(dupRes.status).not.toBe(0);
      expect(dupRes.stderr).toContain("forbidden path: GearGame/CookedXenon/Startup.xxx");
    } finally {
      fs.rmSync(tmpRepo, { recursive: true, force: true });
    }
  }, 15_000);

  it("vite.config.ts sets COOP, COEP, and no-network CSP without unsafe-eval", () => {
    const vite = fs.readFileSync(path.join(root, "vite.config.ts"), "utf8");
    expect(vite).toContain("Cross-Origin-Opener-Policy");
    expect(vite).toContain("same-origin");
    expect(vite).toContain("Cross-Origin-Embedder-Policy");
    expect(vite).toContain("require-corp");
    expect(vite).toContain("connect-src 'none'");
    expect(vite.split("wasm-unsafe-eval").join("")).not.toContain("unsafe-eval");
  });
});
