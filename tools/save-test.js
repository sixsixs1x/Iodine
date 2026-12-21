#!/usr/bin/env node

import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { assertInsideBuild, prepareEmscriptenEnv, resolveShiftglueKit, resolveShiftglueSdk } from "./toolchain.js";
import { ensureWasmPpcHeaders } from "./wasm-ppc-headers.js";

const root = process.cwd();
const tc = prepareEmscriptenEnv(root);
const wasmPpcIncDir = ensureWasmPpcHeaders(root);
const gameBuildDir = assertInsideBuild(root, path.join(root, "build", "game"));
const outDir = assertInsideBuild(root, path.join(root, "build", "saves-test", "save-test"));
fs.mkdirSync(outDir, { recursive: true });
const outJs = assertInsideBuild(root, path.join(outDir, "save-test.cjs"));

const hostInc = path.resolve(root, "tools", "host", "include");
const kitInc = path.join(resolveShiftglueKit(root), "include");
const sdkThirdparty = path.join(resolveShiftglueSdk(root), "thirdparty");
const rel = (p) => path.relative(root, p).replace(/\\/g, "/");

const cflags = [
  "-std=c++23",
  "-O2",
  "-pthread",
  "-msimd128",
  "-fno-strict-aliasing",
  "-D__builtin_return_address(level)=((void*)0)",
  "-I",
  hostInc,
  "-I",
  wasmPpcIncDir,
  "-I",
  gameBuildDir,
  "-isystem",
  kitInc,
  "-isystem",
  sdkThirdparty,
  "-Wno-deprecated-pragma",
  "-Wno-unused-function",
];

const sources = [
  "tools/save-test-host/save_container_test.cpp",
  "tools/host/src/eh_lzx.cpp",
  "tools/host/src/eh_gpu_frontend.cpp",
  "tools/host/src/eh_kernel_core.cpp",
  "tools/host/src/eh_kernel_threads.cpp",
  "tools/host/src/eh_kernel_io_video_audio.cpp",
  "tools/host/src/eh_xam_net.cpp",
  path.join(sdkThirdparty, "crypto", "sha256.cpp"),
];

const objs = [];
for (const src of sources) {
  const obj = assertInsideBuild(root, path.join(outDir, path.basename(src, ".cpp") + ".o"));
  execFileSync(tc.pyExe, [tc.emppPy, ...cflags, "-c", src, "-o", rel(obj)], {
    cwd: root,
    env: tc.env,
    stdio: "inherit",
  });
  objs.push(rel(obj));
}

execFileSync(
  tc.pyExe,
  [
    tc.emppPy,
    ...objs,
    "-O1",
    "--profiling-funcs",
    "-pthread",
    "-msimd128",
    "-sINITIAL_MEMORY=3221225472",
    "-sMAXIMUM_MEMORY=4GB",
    "-sALLOW_MEMORY_GROWTH=0",
    "-sGLOBAL_BASE=16777216",
    "-sSTACK_SIZE=1048576",
    "-sPTHREAD_POOL_SIZE=12",
    "-sPROXY_TO_PTHREAD=1",
    "-sEXIT_RUNTIME=1",
    "-o",
    rel(outJs),
  ],
  {
    cwd: root,
    env: tc.env,
    stdio: "inherit",
  }
);

let out = "";
let status = 0;
try {
  out = execFileSync(process.execPath, [outJs], {
    cwd: root,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "inherit"],
    timeout: 60000,
  });
} catch (e) {
  out = e.stdout || "";
  status = e.status ?? 1;
}
process.stdout.write(out);
const line = out.split("\n").reverse().find((l) => l.startsWith("{"));
const rep = line ? JSON.parse(line) : null;
const pass = status === 0 && rep?.pass === true;
const shaFile = (p) => crypto.createHash("sha256").update(fs.readFileSync(path.join(root, p))).digest("hex");
const sourceHashes = Object.fromEntries(
  [
    "tools/save-test.js",
    "tools/save-test-host/save_container_test.cpp",
    "tools/host/include/eh_kernel.hpp",
    "tools/host/src/eh_kernel_core.cpp",
    "tools/host/src/eh_kernel_threads.cpp",
    "tools/host/src/eh_kernel_io_video_audio.cpp",
    "tools/host/src/eh_xam_net.cpp",
  ].map((p) => [p, shaFile(p)])
);
const reportPath = assertInsideBuild(root, path.join(outDir, "report.json"));
fs.writeFileSync(
  reportPath,
  JSON.stringify(
    {
      pass,
      passed: rep?.passed ?? 0,
      failed: rep?.failed ?? -1,
      ipcOps: rep?.ipcOps ?? 0,
      flushes: rep?.flushes ?? 0,
      sourceHashes,
      timestamp: new Date().toISOString(),
    },
    null,
    2
  )
);
console.log(`[save-test] Wrote ${rel(reportPath)} pass=${pass} (${rep?.passed ?? 0}/${(rep?.passed ?? 0) + (rep?.failed ?? 0)})`);
process.exit(pass ? 0 : 1);
