import fs from "node:fs";
import path from "node:path";

export function resolveToolchainSubdir(root, ...relParts) {
  const bases = [
    process.env.IODINE_TOOLCHAINS,
    path.join(root, ".toolchains"),
  ].filter(Boolean);
  for (const base of bases) {
    const candidate = path.join(base, ...relParts);
    if (fs.existsSync(candidate)) return candidate;
  }
  throw new Error(
    `Toolchain path '${path.join(...relParts)}' not found (checked: ${bases.join(", ")})`
  );
}

export function resolveShiftglueKit(root) {
  return resolveToolchainSubdir(root, "shiftglue-kit", "shiftglue-kit");
}

export function resolveShiftglueSdk(root) {
  return resolveToolchainSubdir(root, "shiftglue-sdk");
}

export function resolveFfmpegDir(root) {
  return resolveToolchainSubdir(root, "ffmpeg-7.1.1");
}

function resolvePhysicalPath(p) {
  const abs = path.resolve(p);
  const tail = [];
  let cur = abs;
  while (true) {
    try {
      const real = fs.realpathSync(cur);
      return tail.length > 0 ? path.join(real, ...tail.reverse()) : real;
    } catch {
      const parent = path.dirname(cur);
      if (parent === cur) return abs;
      tail.push(path.basename(cur));
      cur = parent;
    }
  }
}

export function assertInsideDir(root, allowedSubdir, targetPath) {
  const realRoot = resolvePhysicalPath(root);
  const allowedDir = path.resolve(root, allowedSubdir);
  const resolved = path.resolve(targetPath);
  const rel = path.relative(allowedDir, resolved);
  if (rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error(`refusing to write outside ${allowedSubdir}/: ${resolved}`);
  }
  const realAllowed = resolvePhysicalPath(allowedDir);
  const allowedRel = path.relative(realRoot, realAllowed);
  if (allowedRel.startsWith("..") || path.isAbsolute(allowedRel)) {
    throw new Error(
      `refusing to write into redirected ${allowedSubdir}/ outside repo root: ${allowedDir} -> ${realAllowed}`
    );
  }
  const realTarget = resolvePhysicalPath(resolved);
  const realRel = path.relative(realAllowed, realTarget);
  if (realRel.startsWith("..") || path.isAbsolute(realRel)) {
    throw new Error(
      `refusing to write outside ${allowedSubdir}/ (symlink/junction escape): ${resolved} -> ${realTarget}`
    );
  }
  return resolved;
}

export function assertInsideBuild(root, targetPath) {
  return assertInsideDir(root, "build", targetPath);
}

export function resolveToolchain({ platform, env, exists, readdir, execPath }) {
  const IS_WIN = platform === "win32";
  const EXE = IS_WIN ? ".exe" : "";
  const paths = IS_WIN ? path.win32 : path.posix;
  const which = (name) => {
    const key = Object.keys(env).find((k) => (IS_WIN ? k.toUpperCase() === "PATH" : k === "PATH"));
    return (env[key] || "")
      .split(paths.delimiter)
      .filter(Boolean)
      .map((dir) => paths.join(dir, name + EXE))
      .find(exists);
  };
  function installed(sdk, tool, binary, fallback) {
    const base = paths.join(sdk, tool);
    let versions;
    try {
      versions = readdir(base);
    } catch {
      versions = [];
    }
    const parts = (v) => v.match(/\d+/g).map(Number);
    versions = versions
      .filter((v) => /^\d+(?:\.\d+)*(?:_\d+bit)?$/.test(v))
      .sort((a, b) => {
        const x = parts(a);
        const y = parts(b);
        for (let i = 0; i < Math.max(x.length, y.length); i++) {
          if ((x[i] || 0) !== (y[i] || 0)) return (y[i] || 0) - (x[i] || 0);
        }
        return a.localeCompare(b);
      });
    return versions.map((v) => paths.join(base, v, binary)).find(exists) || paths.join(base, fallback, binary);
  }
  function emsdkPython(sdk) {
    if (env.EMSDK_PYTHON !== undefined) return env.EMSDK_PYTHON;
    const bundled = installed(sdk, "python", "python" + EXE, "3.13.3_64bit");
    return IS_WIN || exists(bundled)
      ? bundled
      : which("python3") || paths.join(sdk, "python-missing", "python3");
  }
  const emsdkNode = (sdk) => installed(sdk, "node", IS_WIN ? "node.exe" : "bin/node", "24.19.0_64bit");
  function findBrowser() {
    if (env.EH_BROWSER !== undefined) return env.EH_BROWSER;
    const candidates = IS_WIN
      ? ["Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"].flatMap((app) =>
          [env.ProgramFiles || "C:\\Program Files", env["ProgramFiles(x86)"] || "C:\\Program Files (x86)", env.LOCALAPPDATA]
            .filter(Boolean)
            .map((base) => paths.join(base, app))
        )
      : [
          "/usr/bin/google-chrome-stable",
          "/usr/bin/google-chrome",
          "/opt/google/chrome/chrome",
          "/usr/bin/chromium-browser",
          "/usr/bin/chromium",
        ];
    return candidates.find(exists) || (!IS_WIN && (which("google-chrome") || which("chromium"))) || candidates[0];
  }
  return {
    IS_WIN,
    EXE,
    emsdkPython,
    emsdkNode,
    emsdkPythonDir: (sdk) => paths.dirname(emsdkPython(sdk)),
    emsdkNodeDir: (sdk) => paths.dirname(emsdkNode(sdk)),
    BROWSER: findBrowser(),
    esbuildCmd: (bin) => (IS_WIN ? [execPath, [bin]] : [bin, []]),
  };
}

const host = resolveToolchain({
  platform: process.platform,
  env: process.env,
  execPath: process.execPath,
  exists: (file) => {
    try {
      return fs.statSync(file).isFile();
    } catch {
      return false;
    }
  },
  readdir: (dir) => fs.readdirSync(dir),
});

export const { IS_WIN, EXE, emsdkPython, emsdkPythonDir, emsdkNode, emsdkNodeDir, BROWSER } = host;

export function prepareEmscriptenEnv(root) {
  const candidates = [
    process.env.IODINE_EMSDK,
    process.env.EH_EMSDK,
    path.join(root, ".toolchains", "emsdk-main"),
    process.env.IODINE_TOOLCHAINS && path.join(process.env.IODINE_TOOLCHAINS, "emsdk-main"),
  ].filter(Boolean);

  const emsdkDir = candidates.find((d) =>
    fs.existsSync(path.join(d, "upstream", "emscripten", "emcc.py"))
  );
  if (!emsdkDir) {
    throw new Error(`Emscripten SDK not found (checked: ${candidates.join(", ")})`);
  }

  const prebuiltCacheDir = path.join(emsdkDir, "upstream", "emscripten", "cache");
  const useFrozenPrebuilt = fs.existsSync(
    path.join(prebuiltCacheDir, "sysroot", "lib", "wasm32-emscripten", "libc-mt.a")
  );
  const cacheDir = useFrozenPrebuilt
    ? prebuiltCacheDir
    : assertInsideBuild(root, path.join(root, "build", ".em-cache"));
  const portsDir = assertInsideBuild(root, path.join(root, "build", ".em-ports"));
  const tmpDir = assertInsideBuild(root, path.join(root, "build", ".tmp"));
  const pycacheDir = assertInsideBuild(root, path.join(root, "build", ".pycache"));
  const cfgPath = assertInsideBuild(root, path.join(root, "build", ".emscripten"));
  if (!useFrozenPrebuilt) fs.mkdirSync(cacheDir, { recursive: true });
  fs.mkdirSync(portsDir, { recursive: true });
  fs.mkdirSync(tmpDir, { recursive: true });
  fs.mkdirSync(pycacheDir, { recursive: true });

  const pyExe = emsdkPython(emsdkDir);
  const nodeExe = emsdkNode(emsdkDir);
  const llvmRoot = path.join(emsdkDir, "upstream", "bin");
  const binaryenRoot = path.join(emsdkDir, "upstream");
  const emRoot = path.join(emsdkDir, "upstream", "emscripten");
  const emccPy = path.join(emRoot, "emcc.py");
  const emppPy = path.join(emRoot, "em++.py");
  const llvmNm = path.join(llvmRoot, "llvm-nm" + EXE);

  const norm = (p) => p.replace(/\\/g, "/");
  const cfgContent = [
    `NODE_JS = '${norm(nodeExe)}'`,
    `PYTHON = '${norm(pyExe)}'`,
    `LLVM_ROOT = '${norm(llvmRoot)}'`,
    `BINARYEN_ROOT = '${norm(binaryenRoot)}'`,
    `EMSCRIPTEN_ROOT = '${norm(emRoot)}'`,
    `CACHE = '${norm(cacheDir)}'`,
    `PORTS = '${norm(portsDir)}'`,
    `FROZEN_CACHE = ${useFrozenPrebuilt ? "True" : "False"}`,
    "",
  ].join("\n");
  if (!fs.existsSync(cfgPath) || fs.readFileSync(cfgPath, "utf8") !== cfgContent) {
    fs.writeFileSync(cfgPath, cfgContent, "utf8");
  }

  const cores = process.env.EMCC_CORES || "2";
  const env = {
    ...process.env,
    EMSDK: emsdkDir,
    EM_CONFIG: cfgPath,
    EM_CACHE: cacheDir,
    EM_FROZEN_CACHE: useFrozenPrebuilt ? "1" : "0",
    EM_PORTS: portsDir,
    EMSDK_NODE: nodeExe,
    EMSDK_PYTHON: pyExe,
    PYTHONDONTWRITEBYTECODE: "1",
    PYTHONPYCACHEPREFIX: pycacheDir,
    EMCC_CORES: cores,
    TEMP: tmpDir,
    TMP: tmpDir,
    PATH: `${path.dirname(pyExe)}${path.delimiter}${path.dirname(nodeExe)}${path.delimiter}${process.env.PATH || ""}`,
  };

  return { emsdkDir, pyExe, nodeExe, emccPy, emppPy, llvmNm, cacheDir, useFrozenPrebuilt, cfgPath, cores, env };
}
