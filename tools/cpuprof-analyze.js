#!/usr/bin/env node

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { assertInsideBuild } from "./toolchain.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const opt = (n, d) => {
  const a = args.find((x) => x.startsWith(`--${n}=`));
  return a ? a.slice(n.length + 3) : d;
};
const base = path.join(ROOT, "build", "session", "cpuprof");
let dir = args.find((x) => !x.startsWith("--"));
if (!dir) {
  const runs = fs.existsSync(base) ? fs.readdirSync(base).filter((d) => fs.statSync(path.join(base, d)).isDirectory()).sort() : [];
  dir = runs.length ? path.join(base, runs[runs.length - 1]) : null;
}
if (!dir || !fs.existsSync(dir)) {
  console.error("no profile directory (run a soak with EH_CPU_PROFILE_SEC=N)");
  process.exit(1);
}
const entryHex = opt("entry", null) ? Number(opt("entry", "0")).toString(16).toUpperCase().padStart(8, "0") : null;
const TOP = Number(opt("top", 25));
const SPECIAL = new Set(["(idle)", "(program)", "(garbage collector)", "(root)"]);
const WAITS = new Set(["(idle)", "_do_futex_wait", "emscripten_futex_wait", "__pthread_cond_timedwait", "__timedwait", "__timedwait_cp", "Atomics.wait"]);
const workerOpt = opt("worker", null);

function load(file) {
  const p = JSON.parse(fs.readFileSync(file, "utf8"));
  const byId = new Map();
  for (const n of p.nodes) byId.set(n.id, n);
  const parent = new Map();
  for (const n of p.nodes) for (const c of n.children || []) parent.set(c, n.id);
  const deltas = p.timeDeltas || [];
  const dt = [];
  for (let i = 0; i < p.samples.length; i++) dt.push(i + 1 < deltas.length ? deltas[i + 1] : 0);
  const sorted = deltas.slice(1).sort((a, b) => a - b);
  const med = sorted.length ? sorted[sorted.length >> 1] : 0;
  if (dt.length) dt[dt.length - 1] = med;
  return { p, byId, parent, dt, spanUs: p.endTime - p.startTime };
}
const name = (n) => n.callFrame.functionName || `(anon ${n.callFrame.url.split("/").pop()}:${n.callFrame.lineNumber})`;

const files = fs.readdirSync(dir).filter((f) => f.endsWith(".cpuprofile")).sort();
const workers = [];
for (const f of files) {
  const w = load(path.join(dir, f));
  const self = new Map();
  let busy = 0, idle = 0;
  for (let i = 0; i < w.p.samples.length; i++) {
    const n = w.byId.get(w.p.samples[i]);
    const nm = name(n);
    const t = w.dt[i];
    if (WAITS.has(nm)) idle += t;
    else busy += t;
    self.set(nm, (self.get(nm) || 0) + t);
  }
  const names = new Set(w.p.nodes.map(name));
  const hasEntry = (workerOpt && f.startsWith(workerOpt)) || (entryHex ? [...names].some((x) => x.toUpperCase().includes(entryHex)) : false);
  const topSelf = [...self.entries()].filter(([n]) => !SPECIAL.has(n) && !WAITS.has(n)).sort((a, b) => b[1] - a[1])[0];
  workers.push({ f, w, self, busy, idle, hasEntry, topSelf });
}

console.log(`${path.relative(ROOT, dir)}: ${workers.length} worker profile(s)${entryHex ? `, entry ${entryHex}` : ""}`);
console.log("file              span s  busy%   top self function");
for (const x of workers.sort((a, b) => b.busy - a.busy)) {
  console.log(`${x.f.padEnd(17)} ${(x.w.spanUs / 1e6).toFixed(1).padStart(6)} ${(100 * x.busy / x.w.spanUs).toFixed(1).padStart(6)}  ${x.hasEntry ? "*" : " "} ${x.topSelf ? `${x.topSelf[0]} ${(100 * x.topSelf[1] / x.w.spanUs).toFixed(1)}%` : "-"}`);
}

const report = { dir: path.relative(ROOT, dir), entry: entryHex, workers: [] };
for (const x of workers.filter((y) => y.hasEntry)) {
  const { w, self } = x;
  const incl = new Map();
  for (let i = 0; i < w.p.samples.length; i++) {
    const seen = new Set();
    let id = w.p.samples[i];
    while (id !== undefined) {
      const nm = name(w.byId.get(id));
      if (!seen.has(nm)) {
        seen.add(nm);
        incl.set(nm, (incl.get(nm) || 0) + w.dt[i]);
      }
      id = w.parent.get(id);
    }
  }
  const pct = (t) => (100 * t / w.spanUs).toFixed(1);
  const selfTop = [...self.entries()].filter(([n]) => !WAITS.has(n)).sort((a, b) => b[1] - a[1]).slice(0, TOP);
  const inclTop = [...incl.entries()].filter(([n]) => !SPECIAL.has(n) && !WAITS.has(n)).sort((a, b) => b[1] - a[1]).slice(0, TOP);
  console.log(`\n== ${x.f}: busy ${pct(x.busy)}% of ${(w.spanUs / 1e6).toFixed(1)} s, ${w.p.samples.length} samples`);
  console.log("-- self time (% of wall)");
  for (const [n, t] of selfTop) console.log(`${pct(t).padStart(6)}  ${n}`);
  console.log("-- inclusive time (% of wall)");
  for (const [n, t] of inclTop) console.log(`${pct(t).padStart(6)}  ${n}`);
  report.workers.push({ file: x.f, busyPct: +pct(x.busy), self: selfTop.map(([n, t]) => [n, +pct(t)]), inclusive: inclTop.map(([n, t]) => [n, +pct(t)]) });
}
const out = assertInsideBuild(ROOT, path.join(dir, "hot-functions.json"));
fs.writeFileSync(out, JSON.stringify(report, null, 2));
console.log(`-> ${path.relative(ROOT, out)}`);
