#!/usr/bin/env node

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { assertInsideBuild } from "./toolchain.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const TITLE_CONFIG = JSON.parse(fs.readFileSync(path.join(ROOT, "title-config.json"), "utf8"));
const MODULE_PREFIX = String(TITLE_CONFIG.modulePrefix || "iodine_title").trim();
const RECOMP_DIR = assertInsideBuild(ROOT, path.join(ROOT, "build", "recomp", "game", "default"));
const HOST_SRC_DIR = path.join(ROOT, "tools", "host", "src");
const OUT_PATH = assertInsideBuild(ROOT, path.join(ROOT, "build", "census", "import-diff.json"));

function extractBracedBody(text, openBraceIdx) {
  let depth = 0;
  let inLineComment = false;
  let inBlockComment = false;
  let inStr = false;
  let strChar = "";
  for (let i = openBraceIdx; i < text.length; i++) {
    const c = text[i];
    const next = text[i + 1] || "";
    if (inLineComment) {
      if (c === "\n") inLineComment = false;
      continue;
    }
    if (inBlockComment) {
      if (c === "*" && next === "/") {
        inBlockComment = false;
        i++;
      }
      continue;
    }
    if (inStr) {
      if (c === "\\") {
        i++;
      } else if (c === strChar) {
        inStr = false;
      }
      continue;
    }
    if (c === "/" && next === "/") {
      inLineComment = true;
      i++;
      continue;
    }
    if (c === "/" && next === "*") {
      inBlockComment = true;
      i++;
      continue;
    }
    if (c === '"' || c === "'") {
      inStr = true;
      strChar = c;
      continue;
    }
    if (c === "{") {
      depth++;
    } else if (c === "}") {
      depth--;
      if (depth === 0) {
        return text.slice(openBraceIdx + 1, i);
      }
    }
  }
  return "";
}

function stripCppComments(src) {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, " ")
    .replace(/\/\/[^\r\n]*/g, " ");
}

function classifyExportBody(rawBody) {
  const clean = stripCppComments(rawBody).trim();
  if (!clean) return "noopOrConstantReturn";
  if (/\bnote_stubbed_syscall\b/.test(clean)) return "stubbed";
  const residual = clean
    .replace(/\(\s*void\s*\)\s*[A-Za-z0-9_]+\s*;/g, "")
    .replace(/\b(?:eh::)?ret_(?:u32|i32|u64)\s*\(\s*ctx\s*,\s*[^;()]+\)\s*;/g, "")
    .replace(/\bctx\.r3\.[us](?:32|64)\s*=\s*[^;]+;/g, "")
    .replace(/\breturn\s*;/g, "")
    .replace(/\s+/g, "");
  if (residual.length === 0) return "noopOrConstantReturn";
  return "implemented";
}

function collectHostExports() {
  const exportsMap = new Map();
  const rank = { stubbed: 1, noopOrConstantReturn: 2, implemented: 3 };
  const record = (name, kind) => {
    const prev = exportsMap.get(name);
    if (!prev || rank[kind] > rank[prev]) exportsMap.set(name, kind);
  };

  for (const f of fs.readdirSync(HOST_SRC_DIR)) {
    if (!f.endsWith(".cpp")) continue;
    const text = fs.readFileSync(path.join(HOST_SRC_DIR, f), "utf8");

    for (const m of text.matchAll(/\bEH_STUB_EXPORT\(\s*([A-Za-z0-9_]+)/g)) {
      record(m[1], "stubbed");
    }

    const fnRe = /(?:\bEH_EXPORT\(\s*([A-Za-z0-9_]+)\s*\)|extern\s+"C"\s+void\s+__imp__([A-Za-z0-9_]+)\s*\([^)]*\))/g;
    for (const m of text.matchAll(fnRe)) {
      const name = m[1] || m[2];
      const after = m.index + m[0].length;
      const tail = text.slice(after, after + 64);
      const braceRel = tail.search(/\{/);
      const semiRel = tail.search(/;/);
      if (braceRel < 0 || (semiRel >= 0 && semiRel < braceRel)) {
        continue;
      }
      const body = extractBracedBody(text, after + braceRel);
      record(name, classifyExportBody(body));
    }
  }
  return exportsMap;
}

function collectGuestImports() {
  if (!fs.existsSync(RECOMP_DIR)) {
    throw new Error(`Missing ${RECOMP_DIR}. Run 'node tools/codegen.js' first.`);
  }
  const importCounts = new Map();
  const definedFuncs = new Set();

  for (const f of fs.readdirSync(RECOMP_DIR)) {
    if (!f.endsWith(".h") && !f.endsWith(".cpp")) continue;
    const text = fs.readFileSync(path.join(RECOMP_DIR, f), "utf8");
    for (const m of text.matchAll(/\bDEFINE_REX_FUNC\(\s*([A-Za-z0-9_]+)\s*\)/g)) {
      definedFuncs.add(m[1]);
    }
    for (const m of text.matchAll(/\b__imp__([A-Za-z0-9_]+)\b/g)) {
      const sym = m[1];
      if (sym.startsWith("sub_") || sym === "xstart" || sym.startsWith("rexcrt_")) continue;
      importCounts.set(sym, (importCounts.get(sym) || 0) + 1);
    }
  }
  for (const d of definedFuncs) importCounts.delete(d);
  return importCounts;
}

function main() {
  const exportsMap = collectHostExports();
  const guestImports = collectGuestImports();

  const missing = [];
  const presentStubbed = [];
  const presentNoopReturn = [];
  const presentImplemented = [];

  for (const [sym, refs] of [...guestImports.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))) {
    const kind = exportsMap.get(sym);
    if (!kind) {
      missing.push({ symbol: sym, refs });
    } else if (kind === "stubbed") {
      presentStubbed.push({ symbol: sym, refs });
    } else if (kind === "noopOrConstantReturn") {
      presentNoopReturn.push({ symbol: sym, refs });
    } else {
      presentImplemented.push({ symbol: sym, refs });
    }
  }

  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
  const presentCount = presentImplemented.length + presentNoopReturn.length + presentStubbed.length;
  const report = {
    schemaVersion: 2,
    generatedAt: new Date().toISOString(),
    titleId: TITLE_CONFIG.titleId,
    modulePrefix: MODULE_PREFIX,
    hostExportCount: exportsMap.size,
    guestImportCount: guestImports.size,
    presentCount,
    implementedCount: presentImplemented.length,
    noopOrConstantReturnCount: presentNoopReturn.length,
    stubbedCount: presentStubbed.length,
    missingCount: missing.length,
    missing,
    stubbed: presentStubbed,
    noopOrConstantReturn: presentNoopReturn,
    implemented: presentImplemented,
  };
  fs.writeFileSync(OUT_PATH, JSON.stringify(report, null, 2));

  console.log(`[import-diff] Guest imports=${guestImports.size}, Host exports=${exportsMap.size}`);
  console.log(
    `  Present: ${presentCount}/${guestImports.size} (Implemented: ${presentImplemented.length}, No-op/Const-Return: ${presentNoopReturn.length}, Stubbed: ${presentStubbed.length}, MISSING: ${missing.length})`
  );
  if (missing.length > 0) {
    console.log("  Missing symbols:");
    for (const m of missing) console.log(`    - ${m.symbol} (${m.refs} refs)`);
  }
  console.log(`  Report written: ${path.relative(ROOT, OUT_PATH)}`);
}

main();
