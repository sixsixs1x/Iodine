#!/usr/bin/env node

import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  compileStamped,
  hashLinkInputs,
  linkedObjects,
  objectIsCurrent,
  objectStamp,
  removeLinkRecord,
  removeObjectManifest,
  writeLinkRecord,
  writeObjectManifest,
} from "./build-stamp.js";
import {
  assertInsideBuild,
  prepareEmscriptenEnv,
  resolveShiftglueKit,
  resolveShiftglueSdk,
} from "./toolchain.js";
import { ensureWasmPpcHeaders } from "./wasm-ppc-headers.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const TITLE_CONFIG = JSON.parse(fs.readFileSync(path.join(ROOT, "title-config.json"), "utf8"));
const MODULE_PREFIX = String(TITLE_CONFIG.modulePrefix || "iodine_title").trim();
const WASM_EXPORT_NAME = String(TITLE_CONFIG.wasmExportName || "createIodineModule").trim();
const DYNAMIC_MODULES = Array.isArray(TITLE_CONFIG.dynamicModules) ? TITLE_CONFIG.dynamicModules : [];

const HOST_SRC_DIR = path.resolve(ROOT, "tools", "host", "src");
const HOST_INC_DIR = path.resolve(ROOT, "tools", "host", "include");
const KIT_INC_DIR = path.join(resolveShiftglueKit(ROOT), "include");
const SDK_DIR = resolveShiftglueSdk(ROOT);
const SDK_THIRDPARTY_DIR = path.join(SDK_DIR, "thirdparty");
const JS_BRIDGE = path.resolve(ROOT, "tools", "host", "eh_js_bridge.js");

const GAME_BUILD_DIR = assertInsideBuild(ROOT, path.join(ROOT, "build", "game"));
const SHARD_OBJ_DIR = assertInsideBuild(ROOT, path.join(GAME_BUILD_DIR, "obj", "default"));
const HOST_OBJ_DIR = assertInsideBuild(ROOT, path.join(GAME_BUILD_DIR, "obj", "host"));
const OUT_JS = assertInsideBuild(ROOT, path.join(GAME_BUILD_DIR, `${MODULE_PREFIX}.js`));
const OUT_WASM = assertInsideBuild(ROOT, path.join(GAME_BUILD_DIR, `${MODULE_PREFIX}.wasm`));
const LINK_RECEIPT = assertInsideBuild(ROOT, path.join(GAME_BUILD_DIR, "link-receipt.json"));

function walkFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walkFiles(full));
    else if (entry.isFile()) out.push(full);
  }
  return out.sort();
}

function ensureTierBKeysHeader() {
  const keysHeader = assertInsideBuild(ROOT, path.join(GAME_BUILD_DIR, "eh_tier_b_keys.h"));
  const xexSrc = fs.readFileSync(path.join(SDK_DIR, "src", "system", "xex_module.cpp"), "utf8");
  const m = xexSrc.match(/xe_xex2_retail_key\[16\]\s*=\s*\{([^}]+)\}/);
  if (!m) throw new Error("Failed to locate retail key constant in Tier B shiftglue-sdk");
  const content = `#pragma once\n#include <cstdint>\nstatic const uint8_t kEhTierBRetailKey[16] = {${m[1]}};\n`;
  if (!fs.existsSync(keysHeader) || fs.readFileSync(keysHeader, "utf8") !== content) {
    fs.writeFileSync(keysHeader, content, "utf8");
  }
  return keysHeader;
}

function ensureTitleModulesHeader() {
  const headerPath = assertInsideBuild(ROOT, path.join(GAME_BUILD_DIR, "eh_title_modules.h"));
  const esc = (s) => String(s).replace(/\\/g, "\\\\").replace(/"/g, '\\"');
  const lines = [
    "#pragma once",
    "#include <eh_kernel.hpp>",
    "",
  ];
  for (const m of DYNAMIC_MODULES) {
    lines.push(`extern const rex::PPCImageInfo ${m.symbol};`);
  }
  lines.push("");
  lines.push("inline void eh_register_title_modules(eh::EhKernel& k) {");
  if (DYNAMIC_MODULES.length === 0) {
    lines.push("  (void)k;");
  } else {
    for (const m of DYNAMIC_MODULES) {
      lines.push(
        `  k.register_dynamic_module("${esc(m.name)}", "${esc(m.xexVfsPath)}", "${esc(m.xexpVfsPath)}", &${m.symbol});`
      );
    }
  }
  lines.push("}");
  lines.push("");
  const content = lines.join("\n");
  if (!fs.existsSync(headerPath) || fs.readFileSync(headerPath, "utf8") !== content) {
    fs.writeFileSync(headerPath, content, "utf8");
  }
  return headerPath;
}

export function computeHostHeaderStampForRoot(root = ROOT) {
  const hostIncDir = path.resolve(root, "tools", "host", "include");
  const gameBuildDir = assertInsideBuild(root, path.join(root, "build", "game"));
  const incWasmCandidate = assertInsideBuild(root, path.join(gameBuildDir, "inc-wasm"));
  const wasmPpcIncDir = fs.existsSync(incWasmCandidate) ? incWasmCandidate : ensureWasmPpcHeaders(root);
  const h = crypto.createHash("sha256");
  const extra = [
    path.resolve(root, "title-config.json"),
    path.join(gameBuildDir, "eh_tier_b_keys.h"),
    path.join(gameBuildDir, "eh_title_modules.h"),
  ].filter((f) => fs.existsSync(f));
  for (const f of [...walkFiles(hostIncDir), ...walkFiles(wasmPpcIncDir), ...extra]) {
    h.update(path.relative(root, f).replace(/\\/g, "/") + "\n");
    h.update(fs.readFileSync(f));
  }
  return h.digest("hex").slice(0, 16);
}

function computeHostHeaderStamp(wasmPpcIncDir) {
  const h = crypto.createHash("sha256");
  const extra = [
    path.resolve(ROOT, "title-config.json"),
    path.join(GAME_BUILD_DIR, "eh_tier_b_keys.h"),
    path.join(GAME_BUILD_DIR, "eh_title_modules.h"),
  ].filter((f) => fs.existsSync(f));
  for (const f of [...walkFiles(HOST_INC_DIR), ...walkFiles(wasmPpcIncDir), ...extra]) {
    h.update(path.relative(ROOT, f).replace(/\\/g, "/") + "\n");
    h.update(fs.readFileSync(f));
  }
  return h.digest("hex").slice(0, 16);
}

function main() {
  fs.mkdirSync(HOST_OBJ_DIR, { recursive: true });
  ensureTierBKeysHeader();
  ensureTitleModulesHeader();
  const wasmPpcIncDir = ensureWasmPpcHeaders(ROOT);

  const tc = prepareEmscriptenEnv(ROOT);
  const env = { ...tc.env, EMCC_CORES: process.env.EMCC_CORES || "6" };
  const hdrStamp = computeHostHeaderStamp(wasmPpcIncDir);

  const hostSources = [
    path.join(HOST_SRC_DIR, "eh_lzx.cpp"),
    path.join(HOST_SRC_DIR, "eh_xex_loader.cpp"),
    path.join(HOST_SRC_DIR, "eh_gpu_frontend.cpp"),
    path.join(HOST_SRC_DIR, "eh_xma_decoder.cpp"),
    path.join(HOST_SRC_DIR, "eh_kernel_core.cpp"),
    path.join(HOST_SRC_DIR, "eh_kernel_threads.cpp"),
    path.join(HOST_SRC_DIR, "eh_kernel_io_video_audio.cpp"),
    path.join(HOST_SRC_DIR, "eh_xam_net.cpp"),
    path.join(HOST_SRC_DIR, "eh_main.cpp"),
    path.join(HOST_SRC_DIR, "eh_fma.cpp"),
    path.join(SDK_THIRDPARTY_DIR, "crypto", "sha256.cpp"),
  ];

  const hostFlags = [
    "-std=c++23",
    "-O2",
    "-pthread",
    "-msimd128",
    "-mtail-call",
    "-fwasm-exceptions",
    "-mllvm",
    "-wasm-enable-sjlj",
    "-fno-strict-aliasing",
    "-D__builtin_return_address(level)=((void*)0)",
    `-DEH_HOST_HDR_STAMP=${hdrStamp}`,
    "-I",
    HOST_INC_DIR,
    "-I",
    wasmPpcIncDir,
    "-I",
    GAME_BUILD_DIR,
    "-isystem",
    KIT_INC_DIR,
    "-isystem",
    SDK_THIRDPARTY_DIR,
    "-Wno-deprecated-pragma",
    "-Wno-unused-function",
  ];

  removeObjectManifest(HOST_OBJ_DIR);
  const hostManifestRel = [];
  let recompiled = 0;

  for (const src of hostSources) {
    const baseName = path.basename(src, path.extname(src));
    const out = path.join(HOST_OBJ_DIR, baseName + ".o");
    const stamp = objectStamp(ROOT, src, hostFlags);
    if (!objectIsCurrent(out, stamp)) {
      console.log(`[link] Compiling host unit ${path.basename(src)}...`);
      compileStamped(out, stamp, () => {
        const res = spawnSync(tc.pyExe, [tc.emppPy, "-c", src, "-o", out, ...hostFlags], {
          env,
          encoding: "utf8",
          maxBuffer: 16 * 1024 * 1024,
        });
        if (res.status !== 0) {
          throw new Error(`Host compile failed (${path.basename(src)}):\n${res.stderr}`);
        }
        const nm = spawnSync(tc.llvmNm, ["-u", out], { env, encoding: "utf8" });
        if (nm.status !== 0 || nm.stdout.includes("emscripten_return_address")) {
          throw new Error(`emscripten_return_address check failed on ${path.basename(src)}`);
        }
      });
      recompiled++;
    }
    hostManifestRel.push(path.relative(ROOT, out).replace(/\\/g, "/"));
  }
  writeObjectManifest(HOST_OBJ_DIR, hostManifestRel);
  console.log(`[link] Host runtime objects ready (${hostManifestRel.length} units, ${recompiled} recompiled).`);

  const FFMPEG_XMA_OBJ_DIR = assertInsideBuild(ROOT, path.join(GAME_BUILD_DIR, "ffmpeg-xma", "obj"));
  const groups = [{ dir: SHARD_OBJ_DIR, step: "compile-shards" }];
  for (const m of DYNAMIC_MODULES) {
    const key = m.moduleKey || m.name;
    groups.push({
      dir: assertInsideBuild(ROOT, path.join(GAME_BUILD_DIR, "obj", key)),
      step: `compile-shards --module ${key}`,
    });
  }
  groups.push(
    { dir: FFMPEG_XMA_OBJ_DIR, step: "build-ffmpeg-xma" },
    { dir: HOST_OBJ_DIR, step: "link" }
  );

  const { objects, leftovers } = linkedObjects(ROOT, groups);
  if (leftovers.length > 0) {
    throw new Error(`Stale leftover .o files detected: ${leftovers.join(", ")}`);
  }

  const relInputs = [
    ...objects.map((o) => path.relative(ROOT, o).replace(/\\/g, "/")),
    path.relative(ROOT, JS_BRIDGE).replace(/\\/g, "/"),
  ];
  const before = hashLinkInputs(ROOT, relInputs);
  removeLinkRecord(OUT_JS);

  const rspPath = assertInsideBuild(ROOT, path.join(GAME_BUILD_DIR, "link_objects.rsp"));
  fs.writeFileSync(rspPath, objects.map((o) => o.replace(/\\/g, "/")).join("\n") + "\n");

  const linkArgs = [
    tc.emppPy,
    `@${rspPath}`,
    "-o",
    OUT_JS,
    "-O1",
    "--profiling-funcs",
    "-Wl,--allow-multiple-definition",
    "-Wl,--wrap=fma,-u,fma",
    "-pthread",
    "-msimd128",
    "-mtail-call",
    "-fwasm-exceptions",
    "-mllvm",
    "-wasm-enable-sjlj",
    "-sINITIAL_MEMORY=3221225472",
    "-sMAXIMUM_MEMORY=4GB",
    "-sALLOW_MEMORY_GROWTH=0",
    "-sGLOBAL_BASE=16777216",
    "-sSTACK_SIZE=1048576",
    "-sPTHREAD_POOL_SIZE=64",
    "-sMODULARIZE=1",
    "-sEXPORT_ES6=1",
    `-sEXPORT_NAME=${WASM_EXPORT_NAME}`,
    "-sEXIT_RUNTIME=0",
    "-sASSERTIONS=0",
    "-sEXPORTED_FUNCTIONS=[\"_main\",\"_eh_boot_title\",\"_eh_poll_telemetry\",\"_eh_peek_telemetry\",\"_eh_reset_drive_window_metrics\",\"_eh_set_pad_state\",\"_eh_get_gpu_ipc_ptr\",\"_eh_get_audio_ring_ptr\",\"_eh_get_save_ipc_ptr\",\"_eh_get_vd_swaps\",\"_eh_audio_trace_dump\",\"_eh_set_audio_pump_mode\",\"_eh_set_trace_flags\",\"_eh_shutdown\",\"_malloc\",\"_free\"]",
    "-sEXPORTED_RUNTIME_METHODS=[\"UTF8ToString\",\"HEAPU8\",\"HEAPU32\",\"HEAP32\",\"wasmMemory\"]",
    "--js-library",
    JS_BRIDGE,
  ];

  console.log(`[link] Linking ${objects.length} objects into build/game/${MODULE_PREFIX}.{js,wasm}...`);
  const t0 = Date.now();
  const res = spawnSync(tc.pyExe, linkArgs, {
    env,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  const elapsedMs = Date.now() - t0;
  if (res.stdout) process.stdout.write(res.stdout);
  if (res.stderr) process.stderr.write(res.stderr);
  if (res.status !== 0) {
    throw new Error(`Link failed with exit ${res.status} (${elapsedMs} ms)`);
  }

  writeLinkRecord(ROOT, OUT_JS, relInputs, before, [OUT_WASM]);

  const jsBytes = fs.statSync(OUT_JS).size;
  const wasmBytes = fs.statSync(OUT_WASM).size;
  const hostUnits = hostSources.map((src) => ({
    src: path.relative(ROOT, src).replace(/\\/g, "/"),
    obj: path.relative(ROOT, path.join(HOST_OBJ_DIR, path.basename(src, path.extname(src)) + ".o")).replace(/\\/g, "/"),
  }));
  fs.writeFileSync(
    LINK_RECEIPT,
    JSON.stringify(
      {
        schemaVersion: 2,
        linkedAt: new Date().toISOString(),
        modulePrefix: MODULE_PREFIX,
        wasmExportName: WASM_EXPORT_NAME,
        elapsedMs,
        objectCount: objects.length,
        jsBytes,
        wasmBytes,
        hostHeaderStamp: hdrStamp,
        hostFlags,
        hostUnits,
      },
      null,
      2
    )
  );
  console.log(
    `[link] SUCCESS in ${(elapsedMs / 1000).toFixed(1)}s: ${MODULE_PREFIX}.js=${(jsBytes / 1024).toFixed(1)} KiB, ${MODULE_PREFIX}.wasm=${(wasmBytes / (1024 * 1024)).toFixed(1)} MiB`
  );
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main();
}
