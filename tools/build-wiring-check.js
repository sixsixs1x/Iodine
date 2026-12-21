export function stripComments(src) {
  let out = "";
  let i = 0;
  let quote = null;
  const regexBefore = /[(,=:[!&|?{};+\-*%<>~^]$|^$|\breturn$|\btypeof$/;
  while (i < src.length) {
    const c = src[i];
    const n = src[i + 1];
    if (quote) {
      out += c;
      if (c === "\\") {
        out += n ?? "";
        i += 2;
        continue;
      }
      if (c === quote) quote = null;
      i++;
      continue;
    }
    if (c === '"' || c === "'" || c === "`") {
      quote = c;
      out += c;
      i++;
      continue;
    }
    if (c === "/" && n !== "/" && n !== "*" && regexBefore.test(out.trimEnd())) {
      let j = i + 1;
      let cls = false;
      while (j < src.length && src[j] !== "\n") {
        if (src[j] === "\\") {
          j += 2;
          continue;
        }
        if (src[j] === "[") cls = true;
        else if (src[j] === "]") cls = false;
        else if (src[j] === "/" && !cls) break;
        j++;
      }
      out += src.slice(i, j + 1);
      i = j + 1;
      continue;
    }
    if (c === "/" && n === "/") {
      while (i < src.length && src[i] !== "\n") i++;
      continue;
    }
    if (c === "/" && n === "*") {
      const end = src.indexOf("*/", i + 2);
      i = end < 0 ? src.length : end + 2;
      out += " ";
      continue;
    }
    out += c;
    i++;
  }
  return out;
}

function depthAt(s, at) {
  let d = 0;
  let quote = null;
  for (let i = 0; i < at && i < s.length; i++) {
    const c = s[i];
    if (quote) {
      if (c === "\\") {
        i++;
        continue;
      }
      if (c === quote) quote = null;
      continue;
    }
    if (c === '"' || c === "'" || c === "`") {
      quote = c;
      continue;
    }
    if (c === "{") d++;
    else if (c === "}") d--;
  }
  return d;
}

const squash = (t) => t.replace(/\s+/g, " ");

function section(src, from, to) {
  const a = src.indexOf(from);
  if (a < 0) return null;
  const b = to ? src.indexOf(to, a + from.length) : -1;
  return src.slice(a, b < 0 ? src.length : b);
}

export function buildStampProblems(buildSrc) {
  const s = stripComments(buildSrc.replace(/\r\n/g, "\n"));
  const problems = [];
  const need = (ok, what) => {
    if (!ok) problems.push(what);
  };

  need(
    /import\s*\{[^}]*\bobjectStamp\b[^}]*\}\s*from\s*"\.\/build-stamp\.js"/.test(s),
    "imports the stamp module"
  );
  const cxxFlags = section(s, "const CXX_FLAGS =", "const LINK_FLAGS =");
  const linkFlags = section(s, "const LINK_FLAGS =", "const SHARD_SOURCES =");
  need(
    cxxFlags !== null && cxxFlags.includes('"-D__builtin_return_address(level)=((void*)0)"'),
    "CXX_FLAGS defines __builtin_return_address stripping flag"
  );
  need(
    cxxFlags !== null && cxxFlags.includes('"-mtail-call"') && linkFlags !== null && linkFlags.includes('"-mtail-call"'),
    "CXX_FLAGS and LINK_FLAGS both enable -mtail-call"
  );
  need(
    cxxFlags !== null &&
      cxxFlags.includes('"-fwasm-exceptions"') &&
      linkFlags !== null &&
      linkFlags.includes('"-fwasm-exceptions"'),
    "CXX_FLAGS and LINK_FLAGS both enable -fwasm-exceptions"
  );
  need(linkFlags !== null && linkFlags.includes('"-sMAXIMUM_MEMORY=4GB"'), "LINK_FLAGS sets -sMAXIMUM_MEMORY=4GB");

  const shards = section(s, 'step === "shards"', 'step === "runtime"');
  const runtime = section(s, 'step === "runtime"', 'step === "link"');
  const link = section(s, 'step === "link"', "} else {");
  need(shards !== null, "shards step section present");
  need(runtime !== null, "runtime step section present");
  need(link !== null, "link step section present");

  for (const mk of ['step === "shards"', 'step === "runtime"', 'step === "link"']) {
    need(s.split(mk).length === 2, `${mk} appears exactly once`);
  }

  const plainAt = (sec, at, depth) =>
    at >= 0 && /[;{}]$/.test(sec.slice(0, at).trimEnd()) && depthAt(sec, at) === depth;

  const steps = [
    [
      "shards",
      shards,
      "shardsDir",
      [
        "const shardStamp = objectStamp(root, path.join(root, src), [...args, hdrStamp]);",
        "if (!force && objectIsCurrent(outAbs, shardStamp)) {",
        "compileStamped(outAbs, shardStamp, () => sh(args, {}));",
        "checkNoReturnAddress(outAbs);",
        '"-c", src.replace(/\\\\/g, "/"), "-o", out.replace(/\\\\/g, "/")',
      ],
      'produced.push(out.replace(/\\\\/g, "/"));',
    ],
    [
      "runtime",
      runtime,
      "runtimeDir",
      [
        "const stamp = objectStamp(root, srcPath, [...args, hdrStamp]);",
        "if (!force && objectIsCurrent(out, stamp)) {",
        "compileStamped(out, stamp, () => sh(args, {}));",
        "checkNoReturnAddress(out);",
        '"-c", f.replace(/\\\\/g, "/"), "-o", path.relative(root, out).replace(/\\\\/g, "/")',
      ],
      'produced.push(path.relative(root, out).replace(/\\\\/g, "/"));',
    ],
  ];

  for (const [name, sec, dir, exact, pushLine] of steps) {
    if (sec === null) continue;
    const body = depthAt(sec, sec.indexOf("{") + 1);
    const loop = sec.indexOf("for (const f of files)");
    const rm = sec.indexOf(`removeObjectManifest(${dir})`);
    const wr = sec.indexOf(`writeObjectManifest(${dir}, produced)`);
    need(loop >= 0, `${name}: compile loop present`);
    need(rm >= 0 && rm < loop && plainAt(sec, rm, body), `${name}: removes its manifest first, unconditionally`);
    need(wr > loop && plainAt(sec, wr, body), `${name}: writes its manifest after compiling, unconditionally`);
    const push = sec.indexOf("produced.push(", loop);
    const skip = sec.indexOf("skipped++", loop);
    need(
      push > loop && push < wr && skip > push && plainAt(sec, push, depthAt(sec, loop) + 1),
      `${name}: records every object, unconditionally, before the skip`
    );
    need(
      (sec.match(/produced\.push\(/g) || []).length === 1 && squash(sec).includes(squash(pushLine)),
      `${name}: records exactly the object it compiles`
    );
    need((sec.match(/readdirSync\(/g) || []).length === 0, `${name}: no folder scan adds objects`);
    need(
      (sec.match(/checkNoReturnAddress\(/g) || []).length === 2,
      `${name}: runs llvm-nm zero-return-address check on both cached and freshly compiled objects`
    );
    for (const e of exact) {
      need(
        squash(sec).includes(squash(e)),
        `${name}: ${e.split("(")[0].trim()} uses the step's own source, stamp, and arguments`
      );
    }
    need(!/mtimeMs|statSync/.test(sec), `${name}: no file-date comparison`);
  }

  if (link !== null) {
    need(/linkedObjects\(\s*root\s*,\s*\[/.test(link), "link: picks objects with linkedObjects()");
    need(/step:\s*"shards"/.test(link) && /step:\s*"runtime"/.test(link), "link: reads both shards and runtime manifests");
    need(/for \(const p of picked\.objects\)/.test(link), "link: links only the picked objects");
    need(/checkNoReturnAddress\(p\);/.test(link), "link: runs llvm-nm zero-return-address check on every object");
    need(!/readdirSync|\.endsWith\("\.o"\)/.test(link), "link: does not scan folders for .o files itself");
    need((link.match(/objs\.push\(/g) || []).length === 1, "link: objects added only from picked list");
    need(
      !/objs\.(unshift|splice|concat)\(|objs\s*=[^=]|objs\.length\s*=/.test(link.replace("const objs = [];", "")),
      "link: the object list is not changed any other way"
    );
    const warn = link.match(/if \(picked\.leftovers\.length\)\s*console\.warn\(`link: not linking[^`]*`\);/);
    const rest = warn ? link.replace(warn[0], "") : link;
    need(warn !== null && !/picked\.leftovers|\bleftovers\b/.test(rest), "link: leftovers are only reported");
    need(
      (link.match(/const linkInputs = Object\.freeze\(\[\.\.\.objs\.map\(rel\)\]\);/g) || []).length === 1,
      "link: linkInputs is built once and frozen"
    );
    need((link.match(/\blinkInputs\b/g) || []).length === 4, "link: linkInputs used only to define, hash, link, and record");
    need(
      (link.match(/const linkHashes = hashLinkInputs\(root, linkInputs\);/g) || []).length === 1 &&
        link.indexOf("const linkHashes = hashLinkInputs(root, linkInputs);") < link.indexOf("...linkInputs,"),
      "link: inputs hashed once before link command"
    );
    need(
      link.indexOf("removeLinkRecord(linkOut);") >= 0 &&
        link.indexOf("removeLinkRecord(linkOut);") < link.indexOf("linkedObjects("),
      "link: old link record removed before anything that can fail"
    );
    need(
      (link.match(/\.\.\.linkInputs,/g) || []).length === 1 &&
        (link.match(/writeLinkRecord\(root, linkOut, linkInputs, linkHashes, \[wasmOut\]\);/g) || []).length === 1,
      "link: same input list reaches link command and link record (with split wasmOut hashed)"
    );
  }
  return problems;
}
