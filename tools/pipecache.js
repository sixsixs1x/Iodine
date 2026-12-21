import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { assertInsideBuild } from "./toolchain.js";

const MAX_POST = 16 * 1024 * 1024;
const HASH_RE = /^[0-9a-f]{16}$/;

export function runStore(root, id) {
  if (!/^verify-[0-9]+-[0-9]+-[a-f0-9]{6}$/.test(id)) throw new Error("Invalid verification run");
  return checkedStore(root, ".tmp", id, "pipecache");
}

export function compareStore(root, id) {
  if (!/^recipe-(?:empty|fixed)-[0-9]+-[a-f0-9]{6}$/.test(id)) throw new Error("Invalid recipe comparison run");
  return checkedStore(root, ".tmp", id, "pipecache");
}

export function checkedStore(root, ...parts) {
  const dir = assertInsideBuild(root, path.join(root, "build", ...parts));
  for (let p = dir; p !== path.resolve(root); p = path.dirname(p)) {
    if (fs.lstatSync(p, { throwIfNoEntry: false })?.isSymbolicLink()) throw new Error("Redirected recipe store");
  }
  return dir;
}

export class PipeCache {
  constructor(root, workerBundlePath, runId) {
    this.root = root;
    this.dir = runId === undefined ? assertInsideBuild(root, path.join(root, "build", "session", "pipecache")) :
      (runId.startsWith("recipe-") ? compareStore(root, runId) : runStore(root, runId));
    this.shaderDir = assertInsideBuild(root, path.join(this.dir, "shaders"));
    this.recipesPath = assertInsideBuild(root, path.join(this.dir, "recipes.jsonl"));
    this.metaPath = assertInsideBuild(root, path.join(this.dir, "meta.json"));
    this.workerBundlePath = workerBundlePath;
    this.bundleSha = null;
    this.added = 0;
    this.knownKeys = null;
  }

  currentBundleSha() {
    if (!this.bundleSha) {
      this.bundleSha = crypto.createHash("sha256").update(fs.readFileSync(this.workerBundlePath)).digest("hex");
    }
    return this.bundleSha;
  }

  ensureFresh() {
    const sha = this.currentBundleSha();
    let meta = null;
    try {
      meta = JSON.parse(fs.readFileSync(this.metaPath, "utf8"));
    } catch {}
    if (!meta || meta.bundleSha !== sha) {
      fs.rmSync(this.dir, { recursive: true, force: true });
      fs.mkdirSync(this.shaderDir, { recursive: true });
      fs.writeFileSync(this.metaPath, JSON.stringify({ bundleSha: sha, createdAt: new Date().toISOString() }));
      this.knownKeys = new Set();
      return false;
    }
    fs.mkdirSync(this.shaderDir, { recursive: true });
    return true;
  }

  ensureKnownKeys() {
    if (this.knownKeys) return this.knownKeys;
    this.knownKeys = new Set();
    if (!fs.existsSync(this.recipesPath)) return this.knownKeys;
    for (const line of fs.readFileSync(this.recipesPath, "utf8").split("\n")) {
      if (!line) continue;
      try {
        const r = JSON.parse(line);
        if (r && typeof r.key === "string") this.knownKeys.add(r.key);
      } catch {}
    }
    return this.knownKeys;
  }

  load() {
    if (!this.ensureFresh() || !fs.existsSync(this.recipesPath)) {
      this.knownKeys = new Set();
      return { recipes: [], shaders: {}, bootCount: 0 };
    }
    const seen = new Set();
    const recipes = [];
    let seq = 0;
    let rawLines = 0;
    for (const line of fs.readFileSync(this.recipesPath, "utf8").split("\n")) {
      if (!line) continue;
      rawLines++;
      let r;
      try {
        r = JSON.parse(line);
      } catch {
        continue;
      }
      if (!r || typeof r.key !== "string" || seen.has(r.key)) continue;
      seen.add(r.key);
      recipes.push({ r, seq: seq++ });
    }
    this.knownKeys = new Set(seen);
    recipes.sort((a, b) => {
      const sa = typeof a.r.firstSwap === "number" ? a.r.firstSwap : Infinity;
      const sb = typeof b.r.firstSwap === "number" ? b.r.firstSwap : Infinity;
      if (sa !== sb) return sa - sb;
      return a.seq - b.seq;
    });
    const shaders = {};
    const usable = [];
    for (const { r } of recipes) {
      let ok = true;
      for (const h of [r.vs, r.ps]) {
        if (h == null) continue;
        if (!HASH_RE.test(h)) {
          ok = false;
          break;
        }
        if (!(h in shaders)) {
          const p = path.join(this.shaderDir, h + ".wgsl");
          if (!fs.existsSync(p)) {
            ok = false;
            break;
          }
          shaders[h] = fs.readFileSync(p, "utf8");
        }
      }
      if (ok) usable.push(r);
    }
    if (recipes.length > 0 && rawLines > recipes.length) {
      const uniqueOrdered = recipes.map(({ r }) => r);
      this.knownKeys = new Set(uniqueOrdered.map((u) => u.key));
      const tmpPath = assertInsideBuild(this.root, path.join(this.dir, `recipes.${process.pid}.tmp`));
      fs.writeFileSync(tmpPath, uniqueOrdered.map((u) => JSON.stringify(u)).join("\n") + "\n");
      fs.renameSync(tmpPath, this.recipesPath);
    }
    const BOOT_SWAP_CUTOFF = 300;
    const MAX_BOOT_RECIPES = 32;
    let bootCount = 0;
    const hasSwapMeta = usable.some((r) => typeof r.firstSwap === "number");
    if (hasSwapMeta) {
      while (bootCount < usable.length && bootCount < MAX_BOOT_RECIPES) {
        const sw = usable[bootCount].firstSwap;
        if (typeof sw === "number" && sw <= BOOT_SWAP_CUTOFF) bootCount++;
        else break;
      }
      if (bootCount === 0 && usable.length > 0) bootCount = Math.min(MAX_BOOT_RECIPES, usable.length);
    } else {
      bootCount = Math.min(MAX_BOOT_RECIPES, usable.length);
    }
    return { recipes: usable, shaders, bootCount };
  }

  add(body) {
    this.ensureFresh();
    const { recipes, shaders } = body || {};
    let wrote = 0;
    if (shaders && typeof shaders === "object") {
      for (const [h, code] of Object.entries(shaders)) {
        if (!HASH_RE.test(h) || typeof code !== "string") continue;
        const p = assertInsideBuild(this.root, path.join(this.shaderDir, h + ".wgsl"));
        if (!fs.existsSync(p)) fs.writeFileSync(p, code);
      }
    }
    if (Array.isArray(recipes)) {
      const known = this.ensureKnownKeys();
      const lines = [];
      for (const r of recipes) {
        if (!r || typeof r.key !== "string" || known.has(r.key) || !HASH_RE.test(r.vs) || (r.ps != null && !HASH_RE.test(r.ps))) continue;
        known.add(r.key);
        lines.push(JSON.stringify(r));
      }
      if (lines.length) fs.appendFileSync(this.recipesPath, lines.join("\n") + "\n");
      wrote = lines.length;
    }
    this.added += wrote;
    return wrote;
  }

  handle(req, res, pathname) {
    if (pathname === "/eh-pipecache/load" && req.method === "GET") {
      const data = this.load();
      data.recipeHash = crypto.createHash("sha256").update(JSON.stringify(data.recipes)).digest("hex");
      console.log(`[pipecache] load: ${data.recipes.length} recipes, ${Object.keys(data.shaders).length} shaders`);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify(data));
      return true;
    }
    if (pathname === "/eh-pipecache/add" && req.method === "POST") {
      const chunks = [];
      let size = 0;
      req.on("data", (c) => {
        size += c.length;
        if (size <= MAX_POST) chunks.push(c);
      });
      req.on("end", () => {
        if (size > MAX_POST) {
          res.writeHead(413);
          res.end();
          return;
        }
        try {
          this.add(JSON.parse(Buffer.concat(chunks).toString("utf8")));
          res.writeHead(204);
        } catch {
          res.writeHead(400);
        }
        res.end();
      });
      return true;
    }
    return false;
  }
}
