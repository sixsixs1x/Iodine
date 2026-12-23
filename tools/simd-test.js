#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { ensureWasmPpcHeaders } from "./wasm-ppc-headers.js";
import { assertInsideBuild, prepareEmscriptenEnv, resolveShiftglueKit } from "./toolchain.js";

const root = process.cwd();
const outDir = assertInsideBuild(root, path.join(root, "build", "session", "simd-test"));
fs.mkdirSync(outDir, { recursive: true });
const outJs = assertInsideBuild(root, path.join(outDir, "simd-test.cjs"));

const wasmInc = ensureWasmPpcHeaders(root);
const tc = prepareEmscriptenEnv(root);
const kitInc = path.join(resolveShiftglueKit(root), "include");
const hostInc = path.join(root, "tools", "host", "include");

execFileSync(
  tc.pyExe,
  [
    tc.emppPy,
    "-std=c++23",
    "-O2",
    "-msimd128",
    "-I", hostInc,
    "-I", wasmInc,
    "-isystem", kitInc,
    "tools/test-host/simd_test.cpp",
    "-o", path.relative(root, outJs).replace(/\\/g, "/"),
  ],
  { cwd: root, env: tc.env, stdio: "inherit" }
);

const stdout = execFileSync(process.execPath, [outJs], { cwd: root, encoding: "utf8" }).trim();
const result = JSON.parse(stdout.split(/\r?\n/).pop());
const reportPath = assertInsideBuild(root, path.join(outDir, "report.json"));
fs.writeFileSync(reportPath, JSON.stringify({ ...result, generatedAt: new Date().toISOString() }, null, 2));
console.log(`[simd-test] passed=${result.passed} fail=${result.fail} cases=${result.cases}`);
if (!result.passed || result.fail !== 0) process.exit(1);
