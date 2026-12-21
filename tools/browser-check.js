import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { createServer } from "vite";
import { assertInsideBuild } from "./toolchain.js";

const root = process.cwd();
const outDir = assertInsideBuild(root, path.join(root, "build", "browser-check"));
const outPng = assertInsideBuild(root, path.join(outDir, "idle.png"));
const outJson = assertInsideBuild(root, path.join(outDir, "browser-check.json"));
const runId = `${process.pid}-${Date.now()}-${crypto.randomBytes(4).toString("hex")}`;
const profileDir = assertInsideBuild(root, path.join(outDir, `edge-profile-${runId}`));
const tempDir = assertInsideBuild(root, path.join(outDir, `edge-tmp-${runId}`));
fs.mkdirSync(profileDir, { recursive: true });
fs.mkdirSync(tempDir, { recursive: true });

process.env.TEMP = tempDir;
process.env.TMP = tempDir;
process.env.TMPDIR = tempDir;
const { chromium } = await import("playwright-core");

const SOURCE_FILES = [
  "index.html",
  "src/host/style.css",
  "src/host/main.ts",
  "vite.config.ts",
];

function computeSourceHashes() {
  const hashes = {};
  for (const rel of SOURCE_FILES) {
    const data = fs.readFileSync(path.join(root, rel));
    hashes[rel] = crypto.createHash("sha256").update(data).digest("hex");
  }
  return hashes;
}

const server = await createServer({
  root,
  logLevel: "silent",
  server: { host: "127.0.0.1", port: 0, strictPort: false, hmr: false, watch: null },
});

let context = null;
try {
  await server.listen(0);
  const addr = server.httpServer?.address();
  if (!addr || typeof addr === "string") throw new Error("failed to bind localhost port");
  const origin = `http://127.0.0.1:${addr.port}`;

  const deniedProbes = [
    "/TUs/synthetic-probe",
    "/assets-staging/synthetic-probe.xex",
    "/build/synthetic-probe.json",
    "/.toolchains/synthetic-probe",
    "/synthetic-probe.iso",
    "/synthetic-probe.xxx",
  ];
  const denialResults = [];
  for (const probePath of deniedProbes) {
    const r = await fetch(`${origin}${probePath}`);
    denialResults.push({ path: probePath, status: r.status });
  }
  const allDenied403 = denialResults.every((d) => d.status === 403);

  context = await chromium.launchPersistentContext(profileDir, {
    channel: "msedge",
    headless: true,
    viewport: { width: 1280, height: 720 },
    env: { ...process.env, TEMP: tempDir, TMP: tempDir, TMPDIR: tempDir },
  });
  const page = context.pages()[0] || (await context.newPage());

  const requests = [];
  const failedResponses = [];
  const pageErrors = [];
  const consoleMessages = [];
  let docHeaders = {};

  page.on("request", (req) => requests.push(req.url()));
  page.on("response", (res) => {
    if (res.url() === `${origin}/`) docHeaders = res.headers();
    if (res.status() >= 400) failedResponses.push({ url: res.url(), status: res.status() });
  });
  page.on("pageerror", (err) => pageErrors.push(String(err)));
  page.on("console", (msg) => consoleMessages.push({ type: msg.type(), text: msg.text() }));

  await page.goto(`${origin}/`, { waitUntil: "networkidle" });
  await page.waitForTimeout(250);
  await page.screenshot({ path: outPng });

  const dom = await page.evaluate(() => {
    const bodyStyle = getComputedStyle(document.body);
    const idleEl = document.getElementById("idle");
    const canvasEl = document.getElementById("screen");
    return {
      title: document.title,
      crossOriginIsolated: window.crossOriginIsolated,
      hasSharedArrayBuffer: typeof SharedArrayBuffer !== "undefined",
      hasWebGPU: "gpu" in navigator,
      bodyBg: bodyStyle.backgroundColor,
      bodyColor: bodyStyle.color,
      idleText: idleEl ? idleEl.textContent?.trim() || "" : "",
      canvasHidden: canvasEl ? Boolean(canvasEl.hidden) : null,
      canvasWidth: canvasEl ? canvasEl.width : null,
      canvasHeight: canvasEl ? canvasEl.height : null,
    };
  });

  const cspBlockedFetch = await page.evaluate(async () => {
    try {
      await fetch("https://example.com/");
      return false;
    } catch {
      return true;
    }
  });
  await page.waitForTimeout(100);

  const cspViolationObserved = consoleMessages.some(
    (m) =>
      m.type === "error" &&
      m.text.includes("https://example.com/") &&
      m.text.includes("Content Security Policy") &&
      m.text.includes("connect-src 'none'")
  );

  const externalRequests = requests.filter(
    (u) => !u.startsWith(`${origin}/`) && !u.startsWith("data:") && !u.startsWith("blob:")
  );
  const hostLoadedLogged = consoleMessages.some(
    (m) => m.type === "log" && m.text.includes("[iodine] host loaded")
  );

  const report = {
    origin,
    sourceHashes: computeSourceHashes(),
    headers: {
      coop: docHeaders["cross-origin-opener-policy"] || "",
      coep: docHeaders["cross-origin-embedder-policy"] || "",
      csp: docHeaders["content-security-policy"] || "",
    },
    denialResults,
    allDenied403,
    dom,
    hostLoadedLogged,
    cspBlockedFetch,
    cspViolationObserved,
    requestCount: requests.length,
    failedResponses,
    externalRequests,
    pageErrors,
    consoleMessages,
    screenshot: path.relative(root, outPng).replace(/\\/g, "/"),
  };

  const pass =
    report.headers.coop === "same-origin" &&
    report.headers.coep === "require-corp" &&
    report.headers.csp.includes("connect-src 'none'") &&
    !report.headers.csp.split("wasm-unsafe-eval").join("").includes("unsafe-eval") &&
    allDenied403 === true &&
    dom.crossOriginIsolated === true &&
    dom.hasSharedArrayBuffer === true &&
    dom.bodyBg === "rgb(0, 0, 0)" &&
    dom.idleText.includes("4D5308AB") &&
    dom.canvasHidden === true &&
    dom.canvasWidth === 1280 &&
    dom.canvasHeight === 720 &&
    hostLoadedLogged === true &&
    cspBlockedFetch === true &&
    cspViolationObserved === true &&
    failedResponses.length === 0 &&
    externalRequests.length === 0 &&
    pageErrors.length === 0;

  report.pass = pass;
  fs.writeFileSync(outJson, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  process.exitCode = pass ? 0 : 1;
} finally {
  if (context) await context.close();
  await server.close();
  fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  fs.rmSync(tempDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
}
