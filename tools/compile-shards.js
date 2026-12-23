#!/usr/bin/env node

import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  fileSha256,
  objectIsCurrent,
  objectStamp,
  removeObjectManifest,
  writeObjectManifest,
} from "./build-stamp.js";
import { assertInsideBuild, prepareEmscriptenEnv, resolveShiftglueKit } from "./toolchain.js";
import { ensureWasmPpcHeaders } from "./wasm-ppc-headers.js";
import { hotKernelPredicate, transformLeafCtxShadow } from "./leaf-ctx-shadow.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const TITLE_CONFIG = JSON.parse(fs.readFileSync(path.join(ROOT, "title-config.json"), "utf8"));
const MODULE_PREFIX = String(TITLE_CONFIG.modulePrefix || "iodine_title").trim();

const argIdx = process.argv.indexOf("--module");
const MODULE_NAME = argIdx >= 0 && process.argv[argIdx + 1] ? process.argv[argIdx + 1] : "default";

const RECOMP_DIR = assertInsideBuild(ROOT, path.join(ROOT, "build", "recomp", "game", MODULE_NAME));
const HOST_INCLUDE_DIR = path.resolve(ROOT, "tools", "host", "include");
const KIT_INCLUDE_DIR = path.join(resolveShiftglueKit(ROOT), "include");
const OBJ_DIR = assertInsideBuild(ROOT, path.join(ROOT, "build", "game", "obj", MODULE_NAME));
const RECEIPT_PATH = assertInsideBuild(
  ROOT,
  path.join(
    ROOT,
    "build",
    "game",
    MODULE_NAME === "default" ? "shards-receipt.json" : `shards-${MODULE_NAME}-receipt.json`
  )
);

function walkFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walkFiles(full));
    else if (entry.isFile()) out.push(full);
  }
  return out.sort();
}

export function computeShardHeaderStamp(root = ROOT, moduleName = "default") {
  const titleCfg = JSON.parse(fs.readFileSync(path.join(root, "title-config.json"), "utf8"));
  const modulePrefix = String(titleCfg.modulePrefix || "iodine_title").trim();
  const recompDir = assertInsideBuild(root, path.join(root, "build", "recomp", "game", moduleName));
  const hostIncludeDir = path.resolve(root, "tools", "host", "include");
  const incWasmCandidate = assertInsideBuild(root, path.join(root, "build", "game", "inc-wasm"));
  const wasmPpcIncDir = fs.existsSync(incWasmCandidate) ? incWasmCandidate : ensureWasmPpcHeaders(root);
  const h = crypto.createHash("sha256");
  const headers = [...walkFiles(hostIncludeDir), ...walkFiles(wasmPpcIncDir)];
  const shadowPassPath = path.resolve(root, "tools", "leaf-ctx-shadow.js");
  if (fs.existsSync(shadowPassPath)) headers.push(shadowPassPath);
  const pchPath = path.join(recompDir, `${modulePrefix}_pch.h`);
  const initHPath = path.join(recompDir, `${modulePrefix}_init.h`);
  if (fs.existsSync(pchPath)) headers.push(pchPath);
  if (fs.existsSync(initHPath)) headers.push(initHPath);
  for (const f of headers) {
    h.update(path.relative(root, f).replace(/\\/g, "/") + "\n");
    h.update(fs.readFileSync(f));
  }
  h.update(JSON.stringify(titleCfg.hotVectorKernels ?? []));
  return h.digest("hex").slice(0, 16);
}

function computeHeaderTreeHash(wasmPpcIncDir) {
  return computeShardHeaderStamp(ROOT, MODULE_NAME);
}

function runAsync(exe, args, env) {
  return new Promise((resolve) => {
    const child = spawn(exe, args, { env, windowsHide: true });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => {
      stdout += d.toString("utf8");
    });
    child.stderr.on("data", (d) => {
      stderr += d.toString("utf8");
    });
    child.on("close", (code) => resolve({ status: code ?? 1, stdout, stderr }));
    child.on("error", (err) => resolve({ status: 1, stdout, stderr: String(err) }));
  });
}

async function main() {
  if (!fs.existsSync(RECOMP_DIR)) {
    throw new Error(`Missing ${RECOMP_DIR}. Run 'node tools/codegen.js' first.`);
  }

  const pchPath = path.join(RECOMP_DIR, `${MODULE_PREFIX}_pch.h`);
  let pchText = fs.readFileSync(pchPath, "utf8");
  if (!pchText.includes("eh_wasm_recomp_overrides.hpp")) {
    pchText += "\n#include <eh_wasm_recomp_overrides.hpp>\n";
    fs.writeFileSync(pchPath, pchText);
  }

  fs.mkdirSync(OBJ_DIR, { recursive: true });

  const jobsArg = Number(process.env.IODINE_JOBS || process.env.EH_JOBS || process.env.EMCC_CORES || 0);
  const cpuCount = os.cpus().length;
  const concurrency = jobsArg > 0 ? jobsArg : Math.min(10, Math.max(4, cpuCount - 2));

  const tc = prepareEmscriptenEnv(ROOT);
  const env = { ...tc.env, EMCC_CORES: String(concurrency) };
  const wasmPpcIncDir = ensureWasmPpcHeaders(ROOT);
  const headerHash = computeHeaderTreeHash(wasmPpcIncDir);

  const shardRe = new RegExp(`^${MODULE_PREFIX}_recomp\\.(\\d+)\\.cpp$`);
  const allFiles = fs.readdirSync(RECOMP_DIR);
  const recompShards = allFiles
    .filter((f) => shardRe.test(f))
    .sort((a, b) => Number(a.match(shardRe)[1]) - Number(b.match(shardRe)[1]));

  const foldsName = `${MODULE_PREFIX}_folds.cpp`;
  const initName = `${MODULE_PREFIX}_init.cpp`;
  const units = [...recompShards];
  if (fs.existsSync(path.join(RECOMP_DIR, foldsName))) units.push(foldsName);
  if (fs.existsSync(path.join(RECOMP_DIR, initName))) units.push(initName);

  const modulePrefixFlags =
    MODULE_NAME === "default"
      ? []
      : [
          `-DPPCImageConfig=eh_${MODULE_NAME}_ImageConfig`,
          `-DPPCFuncMappings=eh_${MODULE_NAME}_FuncMappings`,
          `-DPPCFoldedRanges=eh_${MODULE_NAME}_FoldedRanges`,
          `-DPPCFoldedHash=eh_${MODULE_NAME}_FoldedHash`,
          `-DPPCJumpTableRanges=eh_${MODULE_NAME}_JumpTableRanges`,
          `-DPPCJumpTableHash=eh_${MODULE_NAME}_JumpTableHash`,
          `-Dxstart=eh_${MODULE_NAME}_xstart`,
          `-D__imp__xstart=__imp__eh_${MODULE_NAME}_xstart`,
        ];

  const commonFlags = [
    "-std=c++23",
    "-O2",
    "-pthread",
    "-msimd128",
    "-mtail-call",
    "-fwasm-exceptions",
    "-mllvm",
    "-wasm-enable-sjlj",
    "-fno-strict-aliasing",
    "-DREX_PLAIN_STACK=1",
    "-D__builtin_return_address(level)=((void*)0)",
    `-DEH_HEADER_STAMP=${headerHash}`,
    ...modulePrefixFlags,
    "-I",
    HOST_INCLUDE_DIR,
    "-I",
    wasmPpcIncDir,
    "-isystem",
    KIT_INCLUDE_DIR,
    "-I",
    RECOMP_DIR,
    "-Wno-unused-variable",
    "-Wno-unused-but-set-variable",
    "-Wno-unused-function",
    "-Wno-deprecated-pragma",
  ];

  function hasGiantFunction(srcPath, lineThreshold = 10000) {
    const text = fs.readFileSync(srcPath, "utf8");
    const lines = text.split(/\r?\n/);
    let start = -1;
    for (let i = 0; i < lines.length; i++) {
      if (lines[i].startsWith("DEFINE_REX_FUNC(")) {
        if (start >= 0 && i - start > lineThreshold) return true;
        start = i;
      }
    }
    return start >= 0 && lines.length - start > lineThreshold;
  }

  function flagsFor(unitName, srcPath) {
    if (unitName === initName || unitName === foldsName) {
      return commonFlags.map((f) => (f === "-O2" ? "-O1" : f));
    }
    if (hasGiantFunction(srcPath)) {
      return commonFlags.map((f) => (f === "-O2" ? "-Os" : f));
    }
    return commonFlags;
  }

  removeObjectManifest(OBJ_DIR);

  const tasks = units.map((name) => {
    const src = path.join(RECOMP_DIR, name);
    const out = path.join(OBJ_DIR, name.replace(/\.cpp$/, ".o"));
    const flags = flagsFor(name, src);
    const stamp = objectStamp(ROOT, src, flags);
    return { name, src, out, flags, stamp };
  });

  const stale = tasks.filter((t) => !objectIsCurrent(t.out, t.stamp));
  console.log(
    `[shards] ${tasks.length} units total, ${stale.length} to compile, ${tasks.length - stale.length} up-to-date (concurrency=${concurrency}, headerStamp=${headerHash})`
  );

  const SHADOW_DIR = assertInsideBuild(ROOT, path.join(ROOT, "build", "game", "shadow-src", MODULE_NAME));
  fs.mkdirSync(SHADOW_DIR, { recursive: true });

  const t0 = Date.now();
  let completed = 0;
  let totalShadowedFuncs = 0;
  let totalHotFuncs = 0;
  const isHot = hotKernelPredicate(MODULE_NAME === "default" ? TITLE_CONFIG.hotVectorKernels : []);
  let failed = null;
  let nextIdx = 0;

  async function worker() {
    while (nextIdx < stale.length && !failed) {
      const idx = nextIdx++;
      const task = stale[idx];
      const u0 = Date.now();
      fs.rmSync(task.out + ".stamp", { force: true });
      let compileSrc = task.src;
      if (shardRe.test(task.name)) {
        const rawSrc = fs.readFileSync(task.src, "utf8");
        const transformed = transformLeafCtxShadow(rawSrc, { isHot });
        if (transformed.code !== rawSrc) {
          compileSrc = assertInsideBuild(ROOT, path.join(SHADOW_DIR, task.name));
          fs.writeFileSync(compileSrc, transformed.code, "utf8");
          totalShadowedFuncs += transformed.shadowedCount;
          totalHotFuncs += transformed.hotNames.length;
        }
      }
      const res = await runAsync(
        tc.pyExe,
        [tc.emppPy, "-c", compileSrc, "-o", task.out, ...task.flags],
        env
      );
      if (res.status !== 0) {
        failed = new Error(
          `Compile failed for ${task.name} (exit ${res.status}):\n${res.stderr.slice(0, 3000)}`
        );
        return;
      }
      const nm = await runAsync(tc.llvmNm, ["-u", task.out], env);
      if (nm.status !== 0) {
        failed = new Error(`llvm-nm failed on ${task.name}: ${nm.stderr}`);
        return;
      }
      if (nm.stdout.includes("emscripten_return_address")) {
        failed = new Error(`FORBIDDEN emscripten_return_address import detected in ${task.name}`);
        return;
      }
      const objHash = fileSha256(task.out);
      fs.writeFileSync(task.out + ".stamp", `${task.stamp}:${objHash}\n`);
      completed++;
      if (completed % 8 === 0 || completed === stale.length) {
        const dt = ((Date.now() - t0) / 1000).toFixed(1);
        const sz = (fs.statSync(task.out).size / (1024 * 1024)).toFixed(2);
        console.log(
          `[shards] ${completed}/${stale.length} compiled (${dt}s elapsed; latest ${task.name} ${sz} MiB in ${((Date.now() - u0) / 1000).toFixed(1)}s)`
        );
      }
    }
  }

  await Promise.all(Array.from({ length: Math.min(concurrency, Math.max(1, stale.length)) }, worker));
  if (failed) throw failed;

  let totalObjBytes = 0;
  let totalReturnAddrViolations = 0;
  const manifestRel = [];
  const staleSet = new Set(stale.map((t) => t.out));
  for (const t of tasks) {
    const st = fs.statSync(t.out);
    totalObjBytes += st.size;
    manifestRel.push(path.relative(ROOT, t.out).replace(/\\/g, "/"));
    if (!staleSet.has(t.out)) {
      const nm = await runAsync(tc.llvmNm, ["-u", t.out], env);
      if (nm.status !== 0) {
        throw new Error(`llvm-nm failed on cached ${t.name}: ${nm.stderr}`);
      }
      if (nm.stdout.includes("emscripten_return_address")) {
        totalReturnAddrViolations++;
      }
    }
  }
  if (totalReturnAddrViolations > 0) {
    throw new Error(`FORBIDDEN emscripten_return_address import detected in ${totalReturnAddrViolations} cached object(s)`);
  }
  writeObjectManifest(OBJ_DIR, manifestRel);

  const elapsedMs = Date.now() - t0;
  const receipt = {
    schemaVersion: 2,
    builtAt: new Date().toISOString(),
    modulePrefix: MODULE_PREFIX,
    headerStamp: headerHash,
    concurrency,
    unitCount: tasks.length,
    recompiledCount: stale.length,
    totalObjBytes,
    emscriptenReturnAddressCount: totalReturnAddrViolations,
    elapsedMs,
    flags: commonFlags,
    units: tasks.map((t) => ({
      src: path.relative(ROOT, t.src).replace(/\\/g, "/"),
      obj: path.relative(ROOT, t.out).replace(/\\/g, "/"),
      ...(t.flags.join("\n") !== commonFlags.join("\n") ? { flags: t.flags } : {}),
    })),
  };
  fs.writeFileSync(RECEIPT_PATH, JSON.stringify(receipt, null, 2));

  console.log(
    `[shards] SUCCESS: ${tasks.length} objects (${(totalObjBytes / (1024 * 1024)).toFixed(1)} MiB), 0 emscripten_return_address, ${totalHotFuncs} hot vector kernels (${totalShadowedFuncs} leaf-ctx shadowed), ${(elapsedMs / 1000).toFixed(1)}s`
  );
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error("[shards] ERROR:", err.message || err);
    process.exit(1);
  });
}
