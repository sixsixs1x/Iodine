import fs from "node:fs";
import path from "node:path";
import {
  objectStamp,
  objectIsCurrent,
  compileStamped,
  writeObjectManifest,
  readObjectManifest,
  removeObjectManifest,
  linkedObjects,
  hashLinkInputs,
  writeLinkRecord,
  readLinkRecord,
  removeLinkRecord,
} from "./build-stamp.js";
import { buildStampProblems, stripComments } from "./build-wiring-check.js";
import { assertInsideBuild } from "./toolchain.js";

const root = process.cwd();
const dir = assertInsideBuild(root, path.join(root, "build", ".tmp", `synth-stamp-fixture-${process.pid}`));
fs.rmSync(dir, { recursive: true, force: true });
fs.mkdirSync(path.join(dir, "base"), { recursive: true });
fs.mkdirSync(path.join(dir, "override"), { recursive: true });
const baseSrc = path.join(dir, "base", "shard_00.cpp");
const overSrc = path.join(dir, "override", "shard_00.cpp");
const out = path.join(dir, "shard_00.o");
const args = ["-std=c++23", "-O2", "-c", "shard_00.cpp"];

let failures = 0;
let passed = 0;
const check = (ok, what) => {
  if (ok) passed++;
  else {
    failures++;
    console.error(`build-stamp: FAIL ${what}`);
  }
};
const throws = (fn) => {
  try {
    fn();
    return false;
  } catch {
    return true;
  }
};

const build = (src, a = args) => {
  const stamp = objectStamp(root, src, a);
  if (objectIsCurrent(out, stamp)) return false;
  compileStamped(out, stamp, () => {
    fs.writeFileSync(out, "obj:" + fs.readFileSync(src, "utf8"));
  });
  return true;
};
const old = new Date("2020-01-01T00:00:00Z");

try {
  fs.writeFileSync(baseSrc, "base body\n");
  fs.utimesSync(baseSrc, old, old);
  fs.writeFileSync(overSrc, "override body\n");
  check(build(overSrc) === true, "first build compiles");
  check(build(overSrc) === false, "unchanged source is kept");

  fs.rmSync(overSrc);
  check(build(baseSrc) === true, "deleting override recompiles older base file");
  check(fs.readFileSync(out, "utf8") === "obj:base body\n", "object reflects base body");
  check(build(baseSrc) === false, "kept afterwards");

  fs.writeFileSync(baseSrc, "edited body\n");
  build(baseSrc);
  fs.writeFileSync(baseSrc, "base body\n");
  fs.utimesSync(baseSrc, old, old);
  check(build(baseSrc) === true, "restoring older bytes with older mtime recompiles");

  fs.writeFileSync(baseSrc, "probe off\n");
  fs.utimesSync(baseSrc, old, old);
  build(baseSrc);
  fs.writeFileSync(baseSrc, "probe on!\n");
  fs.utimesSync(baseSrc, old, old);
  check(build(baseSrc) === true, "same-size same-date byte edit recompiles");
  check(fs.readFileSync(out, "utf8") === "obj:probe on!\n", "object has new bytes");

  check(build(baseSrc, ["-std=c++23", "-O0", "-c", "shard_00.cpp"]) === true, "changed args recompile");
  fs.writeFileSync(overSrc, "probe on!\n");
  check(build(overSrc, ["-std=c++23", "-O0", "-c", "shard_00.cpp"]) === true, "different path recompiles");

  const cur = objectStamp(root, overSrc, ["-std=c++23", "-O0", "-c", "shard_00.cpp"]);
  check(objectIsCurrent(out, cur) === true, "matching stamp + object hash is current");
  const goodObjBytes = fs.readFileSync(out);
  fs.writeFileSync(out, "corrupted object bytes");
  check(objectIsCurrent(out, cur) === false, "corrupted object bytes invalidate stamp");
  check(build(overSrc, ["-std=c++23", "-O0", "-c", "shard_00.cpp"]) === true, "corrupted object triggers recompile");
  check(fs.readFileSync(out).equals(goodObjBytes), "recompile restores valid object bytes");
  fs.rmSync(out);
  check(objectIsCurrent(out, cur) === false, "deleted object is not current");
  fs.writeFileSync(out, "obj");
  fs.rmSync(out + ".stamp");
  check(objectIsCurrent(out, cur) === false, "missing stamp is not current");

  let threw = false;
  fs.writeFileSync(out + ".stamp", cur + ":" + "0".repeat(64) + "\n");
  try {
    compileStamped(out, cur, () => {
      throw new Error("boom");
    });
  } catch {
    threw = true;
  }
  check(threw && !fs.existsSync(out + ".stamp"), "failed compile removes stamp");

  const shD = path.join(dir, "shards");
  const rtD = path.join(dir, "runtime");
  fs.mkdirSync(shD, { recursive: true });
  fs.mkdirSync(rtD, { recursive: true });
  for (const n of ["shard_00.o", "shard_01.o", "stale.o"]) fs.writeFileSync(path.join(shD, n), n);
  fs.writeFileSync(path.join(rtD, "main.o"), "main");
  const rel = (d, n) => path.relative(root, path.join(d, n)).replace(/\\/g, "/");
  writeObjectManifest(shD, [rel(shD, "shard_00.o"), rel(shD, "shard_01.o")]);
  writeObjectManifest(rtD, [rel(rtD, "main.o")]);
  const picked = linkedObjects(root, [
    { dir: shD, step: "shards" },
    { dir: rtD, step: "runtime" },
  ]);
  check(
    JSON.stringify(picked.objects.map((p) => path.basename(p))) ===
      JSON.stringify(["shard_00.o", "shard_01.o", "main.o"]),
    "linkedObjects returns exact manifest list"
  );
  check(picked.leftovers.length === 1 && path.basename(picked.leftovers[0]) === "stale.o", "leftover excluded");

  const fakeOut = path.join(dir, "out.js");
  const fakeWasm = path.join(dir, "out.wasm");
  fs.writeFileSync(fakeOut, "wasm-glue");
  fs.writeFileSync(fakeWasm, "wasm-bytes");
  const inputs = Object.freeze(picked.objects.map((p) => path.relative(root, p).replace(/\\/g, "/")));
  const before = hashLinkInputs(root, inputs);
  writeLinkRecord(root, fakeOut, inputs, before, [fakeWasm]);
  const linkRec = readLinkRecord(fakeOut);
  const wasmRel = path.relative(root, fakeWasm).replace(/\\/g, "/");
  check(linkRec?.output.length === 64, "link record written and readable");
  check(linkRec?.extraOutputs?.[wasmRel]?.length === 64, "link record hashes split wasm extraOutputs");
  fs.writeFileSync(path.join(rtD, "main.o"), "tampered");
  check(throws(() => writeLinkRecord(root, fakeOut, inputs, before, [fakeWasm])), "mid-link input mutation throws");
  removeLinkRecord(fakeOut);
  removeObjectManifest(shD);
  check(throws(() => readObjectManifest(shD, "shards")), "missing manifest throws");
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

const LF = "\n";
for (const [inp, want, what] of [
  ['a = /["\']/; // M();' + LF + "b();", 'a = /["\']/; ' + LF + "b();", "quote in regex"],
  ['x.replace(/\\//g, "_"); // c' + LF + "y();", 'x.replace(/\\//g, "_"); ' + LF + "y();", "// in regex"],
  ["const q = a / b; // c" + LF, "const q = a / b; " + LF, "division before comment"],
  ['s = "// not"; /* c */ t();', 's = "// not";   t();', "comment marker in string"],
]) {
  check(stripComments(inp) === want, `stripComments: ${what}`);
}

const buildSrc = fs.readFileSync(path.join(root, "tools", "synth-build.js"), "utf8").replace(/\r\n/g, "\n");
const real = buildStampProblems(buildSrc);
check(real.length === 0, `real tools/synth-build.js wiring holds${real.length ? ": " + real.join("; ") : ""}`);

const mutants = [
  ["1: drop stamp import", 'from "./build-stamp.js";', 'from "./other.js";'],
  ["2: drop return-address ban flag", '"-D__builtin_return_address(level)=((void*)0)",', '"-DNOOP=1",'],
  ["3: drop -mtail-call", '"-mtail-call",', '"-fno-tail-call",'],
  ["4: drop -fwasm-exceptions", '"-fwasm-exceptions",', '"-fno-exceptions",'],
  ["5: drop -sMAXIMUM_MEMORY=4GB", '"-sMAXIMUM_MEMORY=4GB",', '"-sMAXIMUM_MEMORY=2GB",'],
  ["6: duplicate shards branch", 'if (step === "shards") {', 'if (step === "shards") {} else if (step === "shards") {'],
  ["7: duplicate runtime branch", '} else if (step === "runtime") {', '} else if (step === "runtime") {} else if (step === "runtime") {'],
  ["8: duplicate link branch", '} else if (step === "link") {', '} else if (step === "link") {} else if (step === "link") {'],
  ["9: shards removeObjectManifest dropped", "    removeObjectManifest(shardsDir);\n", ""],
  ["10: runtime removeObjectManifest dropped", "    removeObjectManifest(runtimeDir);\n", ""],
  ["11: shards removeObjectManifest conditional", "    removeObjectManifest(shardsDir);", "    if (force) removeObjectManifest(shardsDir);"],
  ["12: runtime removeObjectManifest conditional", "    removeObjectManifest(runtimeDir);", "    if (force) removeObjectManifest(runtimeDir);"],
  ["13: shards writeObjectManifest commented", "    writeObjectManifest(shardsDir, produced);", "    // writeObjectManifest(shardsDir, produced);"],
  ["14: runtime writeObjectManifest block-commented", "    writeObjectManifest(runtimeDir, produced);", "    /* writeObjectManifest(runtimeDir, produced); */"],
  ["15: shards compile without compileStamped", "      compileStamped(outAbs, shardStamp, () => sh(args, {}));", "      sh(args, {});"],
  ["16: runtime compile without compileStamped", "      compileStamped(out, stamp, () => sh(args, {}));", "      sh(args, {});"],
  ["17: shards reverts to mtimeMs check", "      if (!force && objectIsCurrent(outAbs, shardStamp)) {", "      if (!force && fs.statSync(outAbs).mtimeMs >= fs.statSync(src).mtimeMs) {"],
  ["18: runtime reverts to mtimeMs check", "      if (!force && objectIsCurrent(out, stamp)) {", "      if (!force && fs.statSync(out).mtimeMs >= fs.statSync(srcPath).mtimeMs) {"],
  ["19: shards stamp drops hdrStamp", "objectStamp(root, path.join(root, src), [...args, hdrStamp]);", "objectStamp(root, path.join(root, src), args);"],
  ["20: runtime stamp drops hdrStamp", "objectStamp(root, srcPath, [...args, hdrStamp]);", "objectStamp(root, srcPath, args);"],
  ["21: shards stamp ignores real args", "objectStamp(root, path.join(root, src), [...args, hdrStamp]);", 'objectStamp(root, path.join(root, src), ["-O2"]);'],
  ["22: shards produced.push conditional", '      produced.push(out.replace(/\\\\/g, "/"));', '      if (false) produced.push(out.replace(/\\\\/g, "/"));'],
  ["23: runtime produced.push conditional", '      produced.push(path.relative(root, out).replace(/\\\\/g, "/"));', '      if (false) produced.push(path.relative(root, out).replace(/\\\\/g, "/"));'],
  ["24: shards skips llvm-nm check", "      checkNoReturnAddress(outAbs);\n      compiled++;", "      compiled++;"],
  ["25: link skips llvm-nm check", "      checkNoReturnAddress(p);\n", ""],
  ["26: link scans folder instead of manifest", "    for (const p of picked.objects) {", '    for (const p of fs.readdirSync(shardsDir).filter((n) => n.endsWith(".o"))) {'],
  ["27: link drops shards manifest", '      { dir: shardsDir, step: "shards" },\n', ""],
  ["28: link re-adds leftovers", "      objs.push(p);", "      objs.push(p); objs.unshift(...picked.leftovers);"],
  ["29: linkInputs not frozen", "const linkInputs = Object.freeze([...objs.map(rel)]);", "const linkInputs = [...objs.map(rel)];"],
  ["30: linkInputs mutated before record", "    writeLinkRecord(root, linkOut, linkInputs, linkHashes, [wasmOut]);", "    linkInputs[0] = linkInputs[0];\n    writeLinkRecord(root, linkOut, linkInputs, linkHashes, [wasmOut]);"],
  ["31: removeLinkRecord moved after linkedObjects",
    (src) => src.replace("    removeLinkRecord(linkOut);\n", "").replace("    const objs = [];", "    removeLinkRecord(linkOut);\n    const objs = [];")],
  ["32: link record uses separate array", "    writeLinkRecord(root, linkOut, linkInputs, linkHashes, [wasmOut]);", "    writeLinkRecord(root, linkOut, [...objs.map(rel)], linkHashes, [wasmOut]);"],
  ["33: link record drops split wasmOut", "    writeLinkRecord(root, linkOut, linkInputs, linkHashes, [wasmOut]);", "    writeLinkRecord(root, linkOut, linkInputs, linkHashes);"],
];

let caughtMutants = 0;
for (const m of mutants) {
  const [label, from, to] = m;
  const mutated = typeof from === "function" ? from(buildSrc) : buildSrc.replace(from, to);
  const changed = mutated !== buildSrc;
  const probs = buildStampProblems(mutated);
  const ok = changed && probs.length > 0;
  if (ok) caughtMutants++;
  check(ok, `mutant caught (${label})`);
}

console.log(
  JSON.stringify({
    pass: failures === 0,
    passed,
    failures,
    mutantsTotal: mutants.length,
    mutantsCaught: caughtMutants,
  })
);
if (failures > 0) process.exit(1);
