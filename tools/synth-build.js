import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import {
  objectStamp,
  objectIsCurrent,
  compileStamped,
  writeObjectManifest,
  removeObjectManifest,
  linkedObjects,
  removeLinkRecord,
  hashLinkInputs,
  writeLinkRecord,
} from "./build-stamp.js";
import { assertInsideBuild, prepareEmscriptenEnv } from "./toolchain.js";

const root = process.cwd();
const tc = prepareEmscriptenEnv(root);

const CXX_FLAGS = [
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
  "-Itools/synth-host",
];

const LINK_FLAGS = [
  "-std=c++23",
  "-O2",
  "-pthread",
  "-msimd128",
  "-mtail-call",
  "-fwasm-exceptions",
  "-mllvm",
  "-wasm-enable-sjlj",
  "-sMAXIMUM_MEMORY=4GB",
  "-sALLOW_MEMORY_GROWTH=1",
  "-sINITIAL_MEMORY=67108864",
  "-sPTHREAD_POOL_SIZE=4",
  "-sMODULARIZE=1",
  "-sEXPORT_ES6=1",
  "-sENVIRONMENT=web,worker",
  '-sEXPORTED_FUNCTIONS=["_eh_synth_run_self_tests","_eh_synth_get_report_json","_eh_synth_reset_scene","_eh_synth_step_frame","_eh_synth_get_uniform_ptr"]',
  '-sEXPORTED_RUNTIME_METHODS=["UTF8ToString","HEAPF32"]',
];

const SHARD_SOURCES = ["tools/synth-host/shard_00.cpp", "tools/synth-host/shard_01.cpp"];
const RUNTIME_SOURCES = ["tools/synth-host/main.cpp"];
const HEADER_DEPS = ["tools/synth-host/eh_xenon_mem.hpp", "tools/synth-host/eh_xenon_fiber.hpp"];

function headerStamp() {
  const h = crypto.createHash("sha256");
  for (const rel of HEADER_DEPS) {
    h.update(rel + "\n");
    h.update(fs.readFileSync(path.join(root, rel)));
  }
  return h.digest("hex");
}

function checkNoReturnAddress(objPath) {
  const syms = execFileSync(tc.llvmNm, ["-u", objPath], {
    cwd: root,
    env: tc.env,
    encoding: "utf8",
  });
  if (/emscripten_return_address/.test(syms)) {
    throw new Error(`${objPath} still references emscripten_return_address`);
  }
}

function sh(args, opts = {}) {
  execFileSync(tc.pyExe, [tc.emppPy, ...args], {
    cwd: root,
    env: tc.env,
    stdio: "inherit",
    ...opts,
  });
}

function runStep(step) {
  const shardsDir = assertInsideBuild(root, path.join(root, "build", "synth", "shards"));
  const runtimeDir = assertInsideBuild(root, path.join(root, "build", "synth", "runtime"));
  const outDir = assertInsideBuild(root, path.join(root, "build", "synth"));
  fs.mkdirSync(shardsDir, { recursive: true });
  fs.mkdirSync(runtimeDir, { recursive: true });
  const force = process.env.EH_FORCE === "1";

  if (step === "shards") {
    removeObjectManifest(shardsDir);
    const hdrStamp = headerStamp();
    const files = SHARD_SOURCES;
    const produced = [];
    let compiled = 0;
    let skipped = 0;
    for (const f of files) {
      const src = f;
      const out = path.join("build", "synth", "shards", path.basename(f, ".cpp") + ".o");
      const outAbs = assertInsideBuild(root, path.join(root, out));
      const args = [...CXX_FLAGS, "-c", src.replace(/\\/g, "/"), "-o", out.replace(/\\/g, "/")];
      const shardStamp = objectStamp(root, path.join(root, src), [...args, hdrStamp]);
      produced.push(out.replace(/\\/g, "/"));
      if (!force && objectIsCurrent(outAbs, shardStamp)) {
        skipped++;
        checkNoReturnAddress(outAbs);
        continue;
      }
      compileStamped(outAbs, shardStamp, () => sh(args, {}));
      checkNoReturnAddress(outAbs);
      compiled++;
    }
    writeObjectManifest(shardsDir, produced);
    console.log(`synth shards: compiled=${compiled} skipped=${skipped} total=${produced.length}`);
  } else if (step === "runtime") {
    removeObjectManifest(runtimeDir);
    const hdrStamp = headerStamp();
    const files = RUNTIME_SOURCES;
    const produced = [];
    let compiled = 0;
    let skipped = 0;
    for (const f of files) {
      const srcPath = path.join(root, f);
      const out = assertInsideBuild(root, path.join(runtimeDir, path.basename(f, ".cpp") + ".o"));
      const args = [...CXX_FLAGS, "-c", f.replace(/\\/g, "/"), "-o", path.relative(root, out).replace(/\\/g, "/")];
      const stamp = objectStamp(root, srcPath, [...args, hdrStamp]);
      produced.push(path.relative(root, out).replace(/\\/g, "/"));
      if (!force && objectIsCurrent(out, stamp)) {
        skipped++;
        checkNoReturnAddress(out);
        continue;
      }
      compileStamped(out, stamp, () => sh(args, {}));
      checkNoReturnAddress(out);
      compiled++;
    }
    writeObjectManifest(runtimeDir, produced);
    console.log(`synth runtime: compiled=${compiled} skipped=${skipped} total=${produced.length}`);
  } else if (step === "link") {
    const linkOut = assertInsideBuild(root, path.join(outDir, "eh_synth.js"));
    const wasmOut = assertInsideBuild(root, path.join(outDir, "eh_synth.wasm"));
    removeLinkRecord(linkOut);
    fs.rmSync(linkOut, { force: true });
    fs.rmSync(wasmOut, { force: true });
    const picked = linkedObjects(root, [
      { dir: shardsDir, step: "shards" },
      { dir: runtimeDir, step: "runtime" },
    ]);
    if (picked.leftovers.length) console.warn(`link: not linking ${picked.leftovers.length} leftover object(s)`);
    const objs = [];
    for (const p of picked.objects) {
      checkNoReturnAddress(p);
      objs.push(p);
    }
    const rel = (p) => path.relative(root, p).replace(/\\/g, "/");
    const linkInputs = Object.freeze([...objs.map(rel)]);
    const linkHashes = hashLinkInputs(root, linkInputs);
    sh([...LINK_FLAGS, ...linkInputs, "-o", rel(linkOut)], {});
    if (!fs.existsSync(wasmOut)) {
      throw new Error(`link: expected split wasm output missing: ${wasmOut}`);
    }
    writeLinkRecord(root, linkOut, linkInputs, linkHashes, [wasmOut]);
    console.log(`synth link ok: ${rel(linkOut)} + ${rel(wasmOut)} (EMCC_CORES=${tc.cores})`);
  } else {
    throw new Error(`unknown synth-build step: ${step}`);
  }
}

const arg = process.argv[2] || "all";
if (arg === "all") {
  runStep("shards");
  runStep("runtime");
  runStep("link");
} else {
  runStep(arg);
}
