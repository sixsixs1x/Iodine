import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

export function objectStamp(root, srcPath, args) {
  const h = crypto.createHash("sha256");
  h.update(path.relative(root, srcPath).replace(/\\/g, "/") + "\n");
  h.update(args.join("\n") + "\n");
  h.update(fs.readFileSync(srcPath));
  return h.digest("hex");
}

export function objectIsCurrent(out, stamp) {
  try {
    if (!fs.existsSync(out)) return false;
    const raw = fs.readFileSync(out + ".stamp", "utf8").trim();
    const sep = raw.indexOf(":");
    if (sep < 0) return false;
    const savedStamp = raw.slice(0, sep);
    const savedObjHash = raw.slice(sep + 1);
    return (
      savedStamp === stamp &&
      savedObjHash.length === 64 &&
      fileSha256(out) === savedObjHash
    );
  } catch {
    return false;
  }
}

export function writeObjectManifest(dir, relPaths) {
  fs.writeFileSync(path.join(dir, ".manifest"), relPaths.join("\n") + "\n");
}

export function removeObjectManifest(dir) {
  fs.rmSync(path.join(dir, ".manifest"), { force: true });
}

export function readObjectManifest(dir, step) {
  const file = path.join(dir, ".manifest");
  if (!fs.existsSync(file)) {
    throw new Error(`link: no object manifest in ${dir} (run: node tools/synth-build.js ${step})`);
  }
  const listed = fs.readFileSync(file, "utf8").split(/\r?\n/).filter(Boolean);
  if (!listed.length) {
    throw new Error(`link: empty object manifest in ${dir} (run: node tools/synth-build.js ${step})`);
  }
  return listed;
}

export function linkedObjects(root, steps) {
  const objects = [];
  const leftovers = [];
  for (const { dir, step } of steps) {
    const listed = readObjectManifest(dir, step).map((p) => path.resolve(root, p));
    const set = new Set(listed);
    for (const n of fs.readdirSync(dir)) {
      if (n.endsWith(".o") && !set.has(path.resolve(dir, n))) {
        leftovers.push(path.join(dir, n));
      }
    }
    objects.push(...listed);
  }
  return { objects, leftovers };
}

export function compileStamped(out, stamp, compile) {
  fs.rmSync(out + ".stamp", { force: true });
  compile();
  const objHash = fileSha256(out);
  fs.writeFileSync(out + ".stamp", `${stamp}:${objHash}\n`);
}

export function fileSha256(file) {
  return crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
}

export function linkRecordPath(output) {
  return output + ".link.json";
}

export function removeLinkRecord(output) {
  fs.rmSync(linkRecordPath(output), { force: true });
}

export function hashLinkInputs(root, inputs) {
  const h = {};
  for (const p of inputs) {
    h[p.split(path.sep).join("/")] = fileSha256(path.join(root, p));
  }
  return h;
}

export function writeLinkRecord(root, output, inputs, before, extraOutputs = []) {
  const after = hashLinkInputs(root, inputs);
  const changed = Object.keys(after).filter((k) => !before || before[k] !== after[k]);
  if (changed.length) {
    throw new Error(
      "link: inputs changed while linking, no link record written: " + changed.slice(0, 5).join(", ")
    );
  }
  const rec = { output: fileSha256(output), inputs: before };
  if (extraOutputs && extraOutputs.length) {
    rec.extraOutputs = {};
    for (const p of extraOutputs) {
      const abs = path.resolve(root, p);
      const rel = path.relative(root, abs).replace(/\\/g, "/");
      rec.extraOutputs[rel] = fileSha256(abs);
    }
  }
  fs.writeFileSync(linkRecordPath(output), JSON.stringify(rec, null, 1) + "\n");
}

export function readLinkRecord(output) {
  try {
    return JSON.parse(fs.readFileSync(linkRecordPath(output), "utf8"));
  } catch {
    return null;
  }
}
