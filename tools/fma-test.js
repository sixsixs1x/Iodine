import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { assertInsideBuild, prepareEmscriptenEnv } from "./toolchain.js";

const root = process.cwd();
const tc = prepareEmscriptenEnv(root);
const outDir = assertInsideBuild(root, path.join(root, "build", "session", "fma-test"));
fs.mkdirSync(outDir, { recursive: true });
const outJs = assertInsideBuild(root, path.join(outDir, "fma-test.cjs"));

const rel = (p) => path.relative(root, p).replace(/\\/g, "/");
const objs = [];
for (const src of ["tools/test-host/fma_test.cpp", "tools/host/src/eh_fma.cpp"]) {
  const obj = assertInsideBuild(root, path.join(outDir, path.basename(src, ".cpp") + ".o"));
  execFileSync(tc.pyExe, [tc.emppPy, "-std=c++23", "-O2", "-msimd128", "-c", src, "-o", rel(obj)],
    { cwd: root, env: tc.env, stdio: "inherit" });
  objs.push(rel(obj));
}
execFileSync(
  tc.pyExe,
  [
    tc.emppPy,
    ...objs,
    "-O1",
    "-msimd128",
    "--profiling-funcs",
    "-Wl,--wrap=fma,-u,fma",
    "-o",
    rel(outJs),
  ],
  { cwd: root, env: tc.env, stdio: "inherit" }
);

function wasmFunctionNames(buf) {
  let off = 8;
  const leb = () => { let r = 0, sh = 0, b; do { b = buf[off++]; r += (b & 127) * 2 ** sh; sh += 7; } while (b & 128); return r; };
  const names = new Map();
  while (off < buf.length) {
    const id = buf[off++];
    const len = leb();
    const end = off + len;
    if (id === 0) {
      const nl = leb();
      const nm = buf.toString("utf8", off, off + nl);
      off += nl;
      if (nm === "name") {
        while (off < end) {
          const sub = buf[off++];
          const sl = leb();
          const se = off + sl;
          if (sub === 1) {
            const n = leb();
            for (let i = 0; i < n; i++) { const idx = leb(); const l = leb(); names.set(idx, buf.toString("utf8", off, off + l)); off += l; }
          }
          off = se;
        }
      }
    }
    off = end;
  }
  return names;
}
const wasmPath = outJs.replace(/\.cjs$/, ".wasm");
const fnNames = wasmFunctionNames(fs.readFileSync(wasmPath));
const objdump = path.join(path.dirname(tc.llvmNm), process.platform === "win32" ? "llvm-objdump.exe" : "llvm-objdump");
const dis = execFileSync(objdump, ["-d", "--no-show-raw-insn", wasmPath], { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
const callsBy = new Map();
let cur = null;
for (const l of dis.split("\n")) {
  const h = l.match(/^[0-9a-f]+ <(.*)>:$/);
  if (h) { cur = h[1]; callsBy.set(cur, new Set()); continue; }
  const c = l.match(/\scall\s+(\d+)/);
  if (c && cur !== null) callsBy.get(cur).add(fnNames.get(Number(c[1])) ?? `#${c[1]}`);
}
const fnByPrefix = (p) => [...callsBy.keys()].filter((n) => n.startsWith(p));
const routedFns = fnByPrefix("eh_test_routed_fma").filter((n) => n === "eh_test_routed_fma");
const routedfFns = fnByPrefix("eh_test_routed_fmaf");
const routing = {
  routedFunctions: routedFns,
  routedCalls: routedFns.flatMap((n) => [...callsBy.get(n)]),
  routedfCalls: routedfFns.flatMap((n) => [...callsBy.get(n)]),
  wrapFmafPresent: [...fnNames.values()].includes("__wrap_fmaf"),
};
routing.ok = routedFns.length === 1 && routing.routedCalls.includes("__wrap_fma") && !routing.routedCalls.includes("fma") &&
  routedfFns.length === 1 && routing.routedfCalls.includes("fmaf") && !routing.wrapFmafPresent;
console.log("[fma] routing " + JSON.stringify(routing));

let out = "";
let status = 0;
try {
  out = execFileSync(process.execPath, [outJs], { cwd: root, encoding: "utf8", stdio: ["ignore", "pipe", "inherit"] });
} catch (e) {
  out = e.stdout || "";
  status = e.status ?? 1;
}
process.stdout.write(out);
const line = out.split("\n").reverse().find((l) => l.startsWith("{"));
const rep = line ? JSON.parse(line) : null;
const MIN = { random: 4000000, ties: 1000000, "near-tie": 2000000, tiny: 2000000, cancel: 1500000, "zero-product": 1000000, "forced-libc": 200000 };
const secOk = rep && Object.entries(MIN).every(([k, n]) => rep.sections[k] && rep.sections[k].cases >= n && rep.sections[k].routedMismatches === 0);
const pass = status === 0 && !!secOk && rep.fmafLibcRegression === true && rep.fmafBits === "00800000" && rep.forcedLibcMode === 2 &&
  (rep.mode === 1 || rep.mode === 2) && routing.ok;
const shaFile = (p) => crypto.createHash("sha256").update(fs.readFileSync(path.join(root, p))).digest("hex");
const sourceHashes = Object.fromEntries(
  ["tools/fma-test.js", "tools/test-host/fma_test.cpp", "tools/host/src/eh_fma.cpp"].map((p) => [p, shaFile(p)])
);
const report = { ranAt: new Date().toISOString(), node: process.version, ...rep, routing, sourceHashes, exitStatus: status, pass };
fs.writeFileSync(assertInsideBuild(root, path.join(outDir, "report.json")), JSON.stringify(report, null, 2));
console.log(`[fma] ${pass ? "PASS" : "FAIL"} (mode ${rep?.mode}: 1 = fast path allowed, 2 = libc only)`);
process.exit(pass ? 0 : 1);
