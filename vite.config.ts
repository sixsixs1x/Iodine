import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";

const INDEX_CSP =
  "default-src 'self'; connect-src 'none'; img-src 'self' data: blob:; media-src 'self' blob:; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; worker-src 'self' blob:; font-src 'none'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'";

const SYNTH_CSP =
  "default-src 'self'; connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; worker-src 'self' blob:; font-src 'none'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'";

const DENIED_URL_PREFIXES = [
  "/tus/",
  "/assets-staging/",
  "/build/",
  "/.toolchains/",
  "/.npm-cache/",
  "/recomp/",
  "/generated/",
  "/shader_cache/",
  "/saves/",
  "/.git/",
  "/@fs/",
];

const DENIED_EXT_RE =
  /\.(iso|xiso|xex|xexp|xbe|god|stfs|pirs|live|xxx|tfc|bik|upk|u|xma|xwb|xsb|hlsl|wgsl|spv|dxil|fsb|fev|carbin|slt|zip)$|\.ini\.xbox$|\/tu_|\/tu[0-9a-f]+_/i;

function isDeniedRequestPath(rawUrl: string): boolean {
  let pathname = rawUrl.split("?")[0] || "/";
  try {
    pathname = decodeURIComponent(pathname);
  } catch {
    return true;
  }
  const normalized = pathname.replace(/\\/g, "/").toLowerCase();
  if (normalized.includes("..")) return true;
  for (const prefix of DENIED_URL_PREFIXES) {
    if (normalized === prefix.slice(0, -1) || normalized.startsWith(prefix)) return true;
  }
  if (DENIED_EXT_RE.test(normalized)) return true;
  return false;
}

function synthBuildStaticPlugin(): Plugin {
  const synthBuildDir = path.resolve(process.cwd(), "build", "synth");
  const attachMiddleware = (middlewares: {
    use: (
      fn: (
        req: { url?: string },
        res: {
          statusCode: number;
          setHeader: (k: string, v: string) => void;
          end: (b?: Buffer | string) => void;
        },
        next: () => void
      ) => void
    ) => void;
  }) => {
    middlewares.use((req, res, next) => {
      const rawUrl = req.url || "/";
      const urlPath = rawUrl.split("?")[0];
      const isSynthRoute =
        urlPath === "/synth.html" ||
        urlPath.startsWith("/synth-build/") ||
        urlPath.includes("synth-webgpu-worker") ||
        urlPath === "/synth-audio-worklet.js";
      res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
      res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
      res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
      res.setHeader("Content-Security-Policy", isSynthRoute ? SYNTH_CSP : INDEX_CSP);

      if (isDeniedRequestPath(rawUrl)) {
        res.statusCode = 403;
        res.end("forbidden");
        return;
      }

      if (!urlPath.startsWith("/synth-build/")) {
        next();
        return;
      }
      const rel = urlPath.slice("/synth-build/".length);
      if (!rel || rel.includes("..") || rel.includes("/") || rel.includes("\\")) {
        res.statusCode = 403;
        res.end("forbidden");
        return;
      }
      const filePath = path.resolve(synthBuildDir, rel);
      if (!filePath.startsWith(synthBuildDir + path.sep) || !fs.existsSync(filePath)) {
        res.statusCode = 404;
        res.end("not found");
        return;
      }
      if (rel.endsWith(".wasm")) res.setHeader("Content-Type", "application/wasm");
      else if (rel.endsWith(".js") || rel.endsWith(".mjs")) {
        res.setHeader("Content-Type", "application/javascript; charset=utf-8");
      } else if (rel.endsWith(".json")) {
        res.setHeader("Content-Type", "application/json; charset=utf-8");
      }
      res.statusCode = 200;
      res.end(fs.readFileSync(filePath));
    });
  };

  return {
    name: "iodine-synth-headers-and-wasm",
    configureServer(server) {
      attachMiddleware(server.middlewares);
    },
    configurePreviewServer(server) {
      attachMiddleware(server.middlewares);
    },
  };
}

export default defineConfig({
  plugins: [synthBuildStaticPlugin()],
  worker: {
    format: "es",
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    fs: {
      strict: true,
      allow: [
        path.resolve(process.cwd(), "index.html"),
        path.resolve(process.cwd(), "synth.html"),
        path.resolve(process.cwd(), "src"),
        path.resolve(process.cwd(), "public"),
        path.resolve(process.cwd(), "node_modules"),
      ],
      deny: [
        ".env",
        ".env.*",
        "*.{crt,pem}",
        "**/.git/**",
        "**/TUs/**",
        "**/assets-staging/**",
        "**/build/**",
        "**/.toolchains/**",
        "**/.npm-cache/**",
        "**/recomp/**",
        "**/saves/**",
        "*.{iso,xiso,xex,xexp,xxx,tfc,bik,upk,xma,xwb,xsb,hlsl,wgsl,stfs,god,zip}",
      ],
    },
    watch: {
      ignored: ["**/build/**", "**/.toolchains/**", "**/assets-staging/**", "**/TUs/**"],
    },
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  preview: {
    host: "127.0.0.1",
    port: 4173,
    strictPort: true,
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  build: {
    target: "es2022",
    sourcemap: false,
    rollupOptions: {
      input: {
        main: path.resolve(process.cwd(), "index.html"),
        synth: path.resolve(process.cwd(), "synth.html"),
      },
    },
  },
});
