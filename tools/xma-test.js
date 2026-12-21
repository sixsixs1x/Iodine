#!/usr/bin/env node

import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { assertInsideBuild, prepareEmscriptenEnv, resolveShiftglueKit } from "./toolchain.js";
import { ensureWasmPpcHeaders } from "./wasm-ppc-headers.js";

const root = process.cwd();
const tc = prepareEmscriptenEnv(root);
const wasmPpcIncDir = ensureWasmPpcHeaders(root);
const outDir = assertInsideBuild(root, path.join(root, "build", "session", "xma-test"));
fs.mkdirSync(outDir, { recursive: true });
const outJs = assertInsideBuild(root, path.join(outDir, "xma-test.cjs"));

const hostInc = path.resolve(root, "tools", "host", "include");
const kitInc = path.join(resolveShiftglueKit(root), "include");
const rel = (p) => path.relative(root, p).replace(/\\/g, "/");

const cflags = [
  "-std=c++23",
  "-O2",
  "-msimd128",
  "-fno-strict-aliasing",
  "-I",
  hostInc,
  "-I",
  wasmPpcIncDir,
  "-isystem",
  kitInc,
  "-Wno-deprecated-pragma",
  "-Wno-unused-function",
];

const objs = [];
for (const src of ["tools/test-host/xma_test.cpp", "tools/host/src/eh_xma_decoder.cpp"]) {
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
    "-msimd128",
    "-sINITIAL_MEMORY=2701131776",
    "-sALLOW_MEMORY_GROWTH=0",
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
  ["tools/xma-test.js", "tools/test-host/xma_test.cpp", "tools/host/src/eh_xma_decoder.cpp", "tools/host/include/eh_xma_decoder.hpp"].map((p) => [p, shaFile(p)])
);
const report = { ranAt: new Date().toISOString(), node: process.version, ...rep, sourceHashes, exitStatus: status, pass };
fs.writeFileSync(assertInsideBuild(root, path.join(outDir, "report.json")), JSON.stringify(report, null, 2));
console.log(`[xma] ${pass ? "PASS" : "FAIL"}`);
process.exit(pass ? 0 : 1);
