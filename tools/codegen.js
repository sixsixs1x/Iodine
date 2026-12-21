#!/usr/bin/env node

import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { assertInsideBuild, resolveShiftglueKit } from "./toolchain.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const TITLE_CONFIG = JSON.parse(fs.readFileSync(path.join(ROOT, "title-config.json"), "utf8"));
const MODULE_PREFIX = String(TITLE_CONFIG.modulePrefix || "iodine_title").trim();
const DYNAMIC_MODULES = Array.isArray(TITLE_CONFIG.dynamicModules) ? TITLE_CONFIG.dynamicModules : [];

const BUILD_ROOT = path.resolve(ROOT, "build");
const RECOMP_ROOT = assertInsideBuild(ROOT, path.join(BUILD_ROOT, "recomp"));
const STAGING_DIR = path.resolve(ROOT, "assets-staging", "game", "codegen");

function stripTomlComment(line) {
  let inSingle = false;
  let inDouble = false;
  let escaped = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inDouble) {
      if (escaped) escaped = false;
      else if (ch === "\\") escaped = true;
      else if (ch === '"') inDouble = false;
    } else if (inSingle) {
      if (ch === "'") inSingle = false;
    } else {
      if (ch === '"') inDouble = true;
      else if (ch === "'") inSingle = true;
      else if (ch === "#") return line.slice(0, i);
    }
  }
  return line;
}

export function sanitizeAnalysisToml(rawText, { keepIncludes = [] } = {}) {
  const lines = rawText.split(/\r?\n/);
  const out = [];
  let inAllowedSection = true;
  let inScalarKeySection = true;
  let skipMultilineArray = false;
  let strippedHooks = 0;
  let strippedUnknownSections = 0;

  const ALLOWED_ROOT_KEYS = new Set([
    "setjmp_address",
    "longjmp_address",
    "skip_lr",
    "skip_msr",
    "ctr_as_local",
    "xer_as_local",
    "reserved_as_local",
    "cr_as_local",
    "non_volatile_as_local",
  ]);

  if (keepIncludes.length > 0) {
    out.push(`includes = [${keepIncludes.map((s) => JSON.stringify(s)).join(", ")}]`);
    out.push("");
  }

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    const codeOnly = stripTomlComment(rawLine).trim();

    if (skipMultilineArray) {
      if (codeOnly.includes("]")) skipMultilineArray = false;
      continue;
    }

    if (!codeOnly) {
      if (inAllowedSection) out.push("");
      continue;
    }

    if (codeOnly.startsWith("[")) {
      const arrMatch = codeOnly.match(/^\[\[\s*([^\]]+?)\s*\]\]$/);
      const tblMatch = !arrMatch ? codeOnly.match(/^\[\s*([^\]]+?)\s*\]$/) : null;
      const rawSecName = (arrMatch ? arrMatch[1] : tblMatch ? tblMatch[1] : "").trim();
      const normalizedSec = rawSecName.replace(/^entrypoint\./i, "");
      const secLower = normalizedSec.toLowerCase();

      if (arrMatch && (secLower === "midasm_hook" || secLower === "midasm_hooks")) {
        inAllowedSection = false;
        inScalarKeySection = false;
        strippedHooks++;
        continue;
      }

      if (tblMatch && rawSecName.toLowerCase() === "entrypoint") {
        inAllowedSection = true;
        inScalarKeySection = true;
        continue;
      }

      const allowed =
        (arrMatch && secLower === "switch_tables") ||
        (tblMatch &&
          (secLower === "rexcrt" ||
            secLower === "functions" ||
            /^functions\./i.test(normalizedSec)));

      if (allowed) {
        inAllowedSection = true;
        inScalarKeySection = false;
        out.push(arrMatch ? `[[${normalizedSec}]]` : `[${normalizedSec}]`);
      } else {
        inAllowedSection = false;
        inScalarKeySection = false;
        strippedUnknownSections++;
      }
      continue;
    }

    if (!inAllowedSection) {
      continue;
    }

    if (inScalarKeySection) {
      const kv = codeOnly.match(/^([A-Za-z0-9_-]+)\s*=/);
      if (!kv || !ALLOWED_ROOT_KEYS.has(kv[1])) {
        if (codeOnly.includes("[") && !codeOnly.includes("]")) {
          skipMultilineArray = true;
        }
        continue;
      }
    }

    out.push(codeOnly);
  }

  return { text: out.join("\n").replace(/\n{3,}/g, "\n\n") + "\n", strippedHooks, strippedUnknownSections };
}

export function countCompiledFunctions(recompDir) {
  if (!fs.existsSync(recompDir)) return 0;
  let total = 0;
  for (const f of fs.readdirSync(recompDir)) {
    if (!f.endsWith(".cpp")) continue;
    const text = fs.readFileSync(path.join(recompDir, f), "utf8");
    const matches = text.match(/^\s*DEFINE_REX_FUNC\s*\(/gm);
    if (matches) total += matches.length;
  }
  return total;
}

export function countDispatchMappings(recompDir, prefix) {
  const initCpp = path.join(recompDir, `${prefix}_init.cpp`);
  if (!fs.existsSync(initCpp)) return 0;
  const text = fs.readFileSync(initCpp, "utf8");
  const matches = text.match(/\{\s*0x[0-9a-fA-F]+/g);
  return matches ? matches.length : 0;
}

function main() {
  const KIT_DIR = resolveShiftglueKit(ROOT);
  const REXGLUE_EXE = path.join(KIT_DIR, "bin", "rexglue.exe");
  if (!fs.existsSync(REXGLUE_EXE)) {
    throw new Error(`Portable rexglue.exe not found at ${REXGLUE_EXE}`);
  }
  const requiredStaged = ["default.xex", "default.xexp"];
  for (const m of DYNAMIC_MODULES) {
    requiredStaged.push(m.name);
    if (m.xexpName) requiredStaged.push(m.xexpName);
  }
  for (const f of requiredStaged) {
    const full = path.join(STAGING_DIR, f);
    if (!fs.existsSync(full)) {
      throw new Error(`Missing staged input ${full}. Run 'node tools/stage-dump.js' first.`);
    }
  }

  let analysisTomlArg = null;
  for (let i = 2; i < process.argv.length; i++) {
    if (process.argv[i] === "--analysis-toml" && process.argv[i + 1]) {
      analysisTomlArg = path.resolve(process.argv[++i]);
    }
  }
  if (!analysisTomlArg && TITLE_CONFIG.analysisManifestRelPath) {
    const candidate = path.resolve(ROOT, TITLE_CONFIG.analysisManifestRelPath);
    if (fs.existsSync(candidate)) analysisTomlArg = candidate;
  }

  const cfgDir = assertInsideBuild(ROOT, path.join(BUILD_ROOT, "game", "codegen-config"));
  const recompDir = assertInsideBuild(ROOT, path.join(RECOMP_ROOT, "game"));
  fs.mkdirSync(cfgDir, { recursive: true });
  fs.mkdirSync(recompDir, { recursive: true });

  const includes = [];
  let strippedHooks = 0;
  let strippedUnknownSections = 0;
  if (analysisTomlArg && fs.existsSync(analysisTomlArg)) {
    const raw = fs.readFileSync(analysisTomlArg, "utf8");
    const sanitized = sanitizeAnalysisToml(raw);
    strippedHooks += sanitized.strippedHooks;
    strippedUnknownSections += sanitized.strippedUnknownSections;
    fs.writeFileSync(path.join(cfgDir, "analysis-sanitized.toml"), sanitized.text);
    includes.push("analysis-sanitized.toml");
  }

  const c2Overlay = path.join(BUILD_ROOT, "census", "c2-functions.toml");
  if (fs.existsSync(c2Overlay)) {
    const c2Raw = fs.readFileSync(c2Overlay, "utf8");
    const c2Sanitized = sanitizeAnalysisToml(c2Raw);
    strippedHooks += c2Sanitized.strippedHooks;
    strippedUnknownSections += c2Sanitized.strippedUnknownSections;
    fs.writeFileSync(path.join(cfgDir, "c2-functions.toml"), c2Sanitized.text);
    includes.push("c2-functions.toml");
  }

  const toTomlPath = (p) => path.relative(cfgDir, p).replace(/\\/g, "/");
  const includesLine = includes.length > 0 ? `includes = [${includes.map((s) => JSON.stringify(s)).join(", ")}]\n` : "";

  const manifestText = `# Generated by tools/codegen.js for ${TITLE_CONFIG.projectName || "Iodine"} (${TITLE_CONFIG.titleId})
[project]
name = ${JSON.stringify(MODULE_PREFIX)}
sdk_version = "0.10.0"
game_root = ${JSON.stringify(toTomlPath(STAGING_DIR))}

[entrypoint]
file_path = ${JSON.stringify(toTomlPath(path.join(STAGING_DIR, "default.xex")))}
out_directory_path = ${JSON.stringify(toTomlPath(path.join(recompDir, "default")))}
${includesLine}`;

  const manifestPath = assertInsideBuild(ROOT, path.join(cfgDir, `${MODULE_PREFIX}_manifest.toml`));
  fs.writeFileSync(manifestPath, manifestText);

  const logPath = assertInsideBuild(ROOT, path.join(BUILD_ROOT, "game", "codegen.log"));
  if (fs.existsSync(logPath)) fs.unlinkSync(logPath);

  const env = {
    ...process.env,
    PATH: `${path.join(KIT_DIR, "bin")};${path.join(KIT_DIR, "redist")};${process.env.PATH || ""}`,
  };

  console.log(
    `[codegen] Running rexglue.exe codegen (--xex_apply_patches=true, includes=${JSON.stringify(includes)}, strippedHooks=${strippedHooks}, strippedUnknownSections=${strippedUnknownSections})...`
  );
  const t0 = Date.now();
  const res = spawnSync(
    REXGLUE_EXE,
    [
      "--log-level",
      "info",
      "--log-file",
      logPath,
      "codegen",
      manifestPath,
      "--xex_apply_patches=true",
    ],
    {
      cwd: cfgDir,
      env,
      encoding: "utf8",
      maxBuffer: 64 * 1024 * 1024,
    }
  );
  const elapsedMs = Date.now() - t0;

  if (res.stdout) process.stdout.write(res.stdout);
  if (res.stderr) process.stderr.write(res.stderr);

  if (res.status !== 0) {
    throw new Error(`rexglue.exe codegen exited with status ${res.status} (${elapsedMs} ms)`);
  }

  const modNames = ["default", ...DYNAMIC_MODULES.map((m) => m.moduleKey || m.name)];
  for (const mod of modNames) {
    const dir = assertInsideBuild(ROOT, path.join(recompDir, mod));
    if (!fs.existsSync(dir)) continue;
    for (const f of fs.readdirSync(dir)) {
      if (f.endsWith("_pch.h")) {
        const pchPath = assertInsideBuild(ROOT, path.join(dir, f));
        let text = fs.readFileSync(pchPath, "utf8");
        if (!text.includes("eh_wasm_recomp_overrides.hpp")) {
          text += "\n#include <eh_wasm_recomp_overrides.hpp>\n";
          fs.writeFileSync(pchPath, text);
        }
      }
    }
  }

  const moduleStats = {};
  let totalCpp = 0;
  let totalBytes = 0;
  for (const mod of modNames) {
    const dir = path.join(recompDir, mod);
    const files = fs.existsSync(dir) ? fs.readdirSync(dir) : [];
    const cppFiles = files.filter((f) => f.endsWith(".cpp"));
    const headerFiles = files.filter((f) => f.endsWith(".h"));
    let modBytes = 0;
    for (const f of files) {
      const st = fs.statSync(path.join(dir, f));
      if (st.isFile()) modBytes += st.size;
    }
    totalCpp += cppFiles.length;
    totalBytes += modBytes;
    moduleStats[mod] = {
      cppCount: cppFiles.length,
      headerCount: headerFiles.length,
      totalFiles: files.length,
      totalBytes: modBytes,
      compiledFunctions: mod === "default" ? countCompiledFunctions(dir) : 0,
      dispatchMappings: mod === "default" ? countDispatchMappings(dir, MODULE_PREFIX) : 0,
    };
  }

  const manifestSha256 = crypto.createHash("sha256").update(manifestText).digest("hex").toUpperCase();
  const receipt = {
    schemaVersion: 3,
    generatedAt: new Date().toISOString(),
    titleId: TITLE_CONFIG.titleId,
    modulePrefix: MODULE_PREFIX,
    elapsedMs,
    manifestSha256,
    includes,
    strippedMidAsmHooks: strippedHooks,
    strippedUnknownSections,
    compiledFunctions: moduleStats.default?.compiledFunctions ?? 0,
    dispatchMappings: moduleStats.default?.dispatchMappings ?? 0,
    totalCppShards: totalCpp,
    totalGeneratedBytes: totalBytes,
    modules: moduleStats,
  };
  const receiptPath = assertInsideBuild(ROOT, path.join(BUILD_ROOT, "game", "codegen-receipt.json"));
  fs.writeFileSync(receiptPath, JSON.stringify(receipt, null, 2));

  console.log(`[codegen] SUCCESS in ${(elapsedMs / 1000).toFixed(2)}s:`);
  console.log(`  Compiled functions (DEFINE_REX_FUNC): ${receipt.compiledFunctions}`);
  console.log(`  Dispatch mappings (_init.cpp):        ${receipt.dispatchMappings}`);
  console.log(`  Total C++ shards:                     ${totalCpp} (${(totalBytes / (1024 * 1024)).toFixed(1)} MiB)`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
