import { InputLog, PadButton, type FrameInput } from "./input";

interface SynthWasmModule {
  _eh_synth_run_self_tests(): number;
  _eh_synth_get_report_json(): number;
  _eh_synth_reset_scene(): void;
  _eh_synth_step_frame(frameIdx: number, steer: number, throttle: number, brake: number, buttons: number): number;
  _eh_synth_get_uniform_ptr(): number;
  UTF8ToString(ptr: number): string;
  HEAPF32: Float32Array;
}

export interface SynthWasmSelfTestReport {
  pass: boolean;
  failMask: number;
  eaFoldingDirtyMmio: boolean;
  musttail10k: boolean;
  tailHash: number;
  wasmExceptionsSjlj: boolean;
  retAddrStripped: boolean;
  futexFibers: boolean;
}

export interface SynthReplayResult {
  framesRendered: number;
  frameHash: string;
  uniformsHash: string;
  dirtySweepsTotal: number;
  nonBlackRatio: number;
  distinctSampleColors: number;
  retirement: {
    created: number;
    destroyed: number;
    inFlight: number;
    leaked: number;
  };
  finalUniforms: number[];
}

const WIDTH = 1280;
const HEIGHT = 720;

const WGSL_SCENE =  `
struct SceneUniforms {
  state0: vec4<f32>,
  state1: vec4<f32>,
  state2: vec4<f32>,
  state3: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;

struct VsIn {
  @location(0) pos: vec3<f32>,
  @location(1) col: vec3<f32>,
  @location(2) tag: f32,
};

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) color: vec3<f32>,
  @location(1) worldPos: vec3<f32>,
  @location(2) tag: f32,
};

@vertex
fn vs_main(inp: VsIn) -> VsOut {
  var out: VsOut;
  out.tag = inp.tag;

  if (inp.tag < 0.5) {
    out.clipPos = vec4<f32>(inp.pos.xy, 0.999, 1.0);
    out.color = inp.col;
    out.worldPos = inp.pos;
    return out;
  }

  var p = inp.pos;
  var c = inp.col;

  if (inp.tag > 1.5) {
    let cy = u.state3.x;
    let sy = u.state3.y;
    let pitch = (u.state1.z - u.state1.y) * 0.045;
    let yP = p.y * cos(pitch) - p.z * sin(pitch);
    let zP = p.y * sin(pitch) + p.z * cos(pitch);
    let rx = p.x * cy - zP * sy;
    let rz = p.x * sy + zP * cy;
    p = vec3<f32>(rx + u.state0.x, yP, rz - 4.4);
    if (inp.tag > 2.5 && inp.tag < 3.5) {
      c = vec3<f32>(1.0, 0.08, 0.05) * (0.45 + 1.35 * u.state1.w);
    } else if (inp.tag > 3.5) {
      c = mix(vec3<f32>(0.95, 0.65, 0.25), vec3<f32>(0.25, 0.85, 1.0), u.state2.x);
    }
  }

  let camX = u.state0.x * 0.35 + u.state2.y * 1.4;
  let camY = 1.65;
  let camZ = 0.0;
  let rel = p - vec3<f32>(camX, camY, camZ);
  let yawCam = -u.state2.y * 0.22;
  let cc = cos(yawCam);
  let sc = sin(yawCam);
  let vx = rel.x * cc - rel.z * sc;
  let vz = rel.x * sc + rel.z * cc;
  let vy = rel.y + 0.12 * (-vz);

  let aspect = 1280.0 / 720.0;
  let fovScale = 1.55;
  let nearP = 0.2;
  let farP = 80.0;
  let depthZ = max(0.05, -vz);
  let clipX = (vx * fovScale) / aspect;
  let clipY = vy * fovScale;
  let clipZ = (farP * (depthZ - nearP)) / (farP - nearP);

  out.clipPos = vec4<f32>(clipX, clipY, clipZ, depthZ);
  out.color = c;
  out.worldPos = p;
  return out;
}

@fragment
fn fs_main(inp: VsOut) -> @location(0) vec4<f32> {
  if (inp.tag < 0.5) {
    let uv = inp.worldPos.xy;
    let t = clamp((uv.y + 0.15) * 0.9, 0.0, 1.0);
    let horizonCol = vec3<f32>(0.96, 0.42, 0.16);
    let midCol = vec3<f32>(0.42, 0.16, 0.38);
    let topCol = vec3<f32>(0.06, 0.08, 0.22);
    var sky = mix(horizonCol, midCol, smoothstep(0.0, 0.45, t));
    sky = mix(sky, topCol, smoothstep(0.4, 1.0, t));
    let sunPos = vec2<f32>(0.08 - u.state2.y * 0.3, 0.14);
    let d = length((uv - sunPos) * vec2<f32>(1.777, 1.0));
    let sun = smoothstep(0.22, 0.06, d);
    sky = mix(sky, vec3<f32>(1.0, 0.88, 0.55), sun * 0.95);
    return vec4<f32>(sky, 1.0);
  }

  if (inp.tag < 1.5) {
    let x = inp.worldPos.x;
    let z = inp.worldPos.z - u.state0.w * 2.5;
    let distFade = clamp((-inp.worldPos.z) / 55.0, 0.0, 1.0);
    var col = inp.color;
    if (abs(x) < 2.6) {
      col = vec3<f32>(0.11, 0.11, 0.13);
      let dash = fract(z * 0.22);
      if (abs(x) < 0.07 && dash < 0.45) {
        col = vec3<f32>(0.98, 0.78, 0.18);
      } else if (abs(abs(x) - 2.35) < 0.12) {
        let kerb = select(0.0, 1.0, fract(z * 0.4) < 0.5);
        col = mix(vec3<f32>(0.85, 0.15, 0.12), vec3<f32>(0.95, 0.95, 0.95), kerb);
      }
    } else {
      let band = 0.92 + 0.08 * sin(z * 0.35 + x * 0.6);
      col = vec3<f32>(0.44, 0.22, 0.12) * band;
    }
    col = mix(col, vec3<f32>(0.82, 0.38, 0.18), distFade * 0.72);
    return vec4<f32>(col, 1.0);
  }

  let shade = clamp(0.72 + 0.28 * inp.worldPos.y, 0.4, 1.2);
  return vec4<f32>(clamp(inp.color * shade, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

function pushQuad(
  verts: number[],
  a: [number, number, number],
  b: [number, number, number],
  c: [number, number, number],
  d: [number, number, number],
  col: [number, number, number],
  tag: number
): void {
  const emit = (p: [number, number, number]) => {
    verts.push(p[0], p[1], p[2], col[0], col[1], col[2], tag);
  };
  emit(a);
  emit(b);
  emit(c);
  emit(a);
  emit(c);
  emit(d);
}

function pushBox(
  verts: number[],
  cx: number,
  cy: number,
  cz: number,
  hx: number,
  hy: number,
  hz: number,
  col: [number, number, number],
  tag: number
): void {
  const x0 = cx - hx, x1 = cx + hx;
  const y0 = cy - hy, y1 = cy + hy;
  const z0 = cz - hz, z1 = cz + hz;
  const top: [number, number, number] = [col[0] * 1.12, col[1] * 1.12, col[2] * 1.12];
  const side: [number, number, number] = [col[0] * 0.78, col[1] * 0.78, col[2] * 0.78];
  const back: [number, number, number] = [col[0] * 0.92, col[1] * 0.92, col[2] * 0.92];
  pushQuad(verts, [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1], top, tag);
  pushQuad(verts, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], back, tag);
  pushQuad(verts, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], side, tag);
  pushQuad(verts, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], side, tag);
  pushQuad(verts, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], side, tag);
}

function buildSceneVertices(): Float32Array {
  const v: number[] = [];
  pushQuad(v, [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0.5, 0.2, 0.1], 0);
  pushQuad(v, [-30, 0, -60], [30, 0, -60], [30, 0, -0.5], [-30, 0, -0.5], [0.2, 0.15, 0.12], 1);
  pushBox(v, 0, 0.36, 0, 0.82, 0.24, 1.55, [0.88, 0.16, 0.12], 2);
  pushBox(v, 0, 0.72, 0.12, 0.62, 0.20, 0.78, [0.14, 0.18, 0.24], 2);
  pushBox(v, 0, 0.74, 1.40, 0.84, 0.04, 0.18, [0.18, 0.18, 0.20], 2);
  for (const wx of [-0.76, 0.76]) {
    for (const wz of [-0.95, 0.95]) {
      pushBox(v, wx, 0.22, wz, 0.16, 0.22, 0.28, [0.08, 0.08, 0.09], 2);
    }
  }
  pushBox(v, -0.52, 0.44, 1.56, 0.20, 0.07, 0.03, [1.0, 0.1, 0.05], 3);
  pushBox(v, 0.52, 0.44, 1.56, 0.20, 0.07, 0.03, [1.0, 0.1, 0.05], 3);
  pushBox(v, 0, 0.61, 0.0, 0.14, 0.02, 1.50, [0.95, 0.65, 0.25], 4);
  return new Float32Array(v);
}

export function buildSteeredSynthSequence(frameCount = 45): FrameInput[] {
  const log = new InputLog();
  const script = {
    steerPeriodFrames: 36,
    brakeEvery: 20,
    brakeHold: 6,
    buttonEvery: 18,
    buttonHold: 6,
    buttonMask: PadButton.A,
  };
  for (let i = 0; i < frameCount; i++) {
    log.sampleScripted(i, script);
  }
  if (frameCount >= 24 && !InputLog.isNonTrivial(log.log)) {
    throw new Error("steered InputLog sequence must be non-trivial");
  }
  return log.log.map((r) => ({ ...r }));
}

let wasmMod: SynthWasmModule | null = null;
let wasmSelfTestReport: SynthWasmSelfTestReport | null = null;
let device: EHGPUDevice | null = null;
let canvasCtx: EHGPUCanvasContext | null = null;
let canvasFormat = "bgra8unorm";
let depthFormat = "depth32float-stencil8";
let pipeline: EHGPURenderPipeline | null = null;
let vertexBuffer: EHGPUBuffer | null = null;
let vertexCount = 0;
let offscreenColorTex: EHGPUTexture | null = null;
let depthTex: EHGPUTexture | null = null;

const retireQueue: EHGPUBuffer[] = [];
let createdBuffers = 0;
let destroyedBuffers = 0;

function trackCreateBuffer(desc: { size: number; usage: number }): EHGPUBuffer {
  if (!device) throw new Error("WebGPU device not initialized");
  const buf = device.createBuffer(desc);
  createdBuffers++;
  return buf;
}

function trackDestroyBuffer(buf: EHGPUBuffer): void {
  buf.destroy();
  destroyedBuffers++;
}

async function flushRetirement(): Promise<void> {
  if (!device) return;
  await device.queue.onSubmittedWorkDone();
  while (retireQueue.length > 0) {
    const b = retireQueue.shift()!;
    trackDestroyBuffer(b);
  }
}

async function initAll(canvas: OffscreenCanvas, wasmUrl: string): Promise<{
  wasmReport: SynthWasmSelfTestReport;
  gpuFormat: string;
}> {
  const factoryMod = (await import( wasmUrl)) as {
    default: (opts?: Record<string, unknown>) => Promise<SynthWasmModule>;
  };
  const baseDir = wasmUrl.slice(0, wasmUrl.lastIndexOf("/") + 1);
  wasmMod = await factoryMod.default({
    locateFile: (file: string) => baseDir + file,
  });

  const failMask = wasmMod._eh_synth_run_self_tests();
  const reportStr = wasmMod.UTF8ToString(wasmMod._eh_synth_get_report_json());
  wasmSelfTestReport = JSON.parse(reportStr) as SynthWasmSelfTestReport;
  if (failMask !== 0 || !wasmSelfTestReport.pass) {
    throw new Error(`WASM synthetic Xenon self-tests failed: ${reportStr}`);
  }

  if (!navigator.gpu) {
    throw new Error("WebGPU (navigator.gpu) unavailable in worker");
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU adapter unavailable");
  const hasD32S8 = adapter.features.has("depth32float-stencil8");
  depthFormat = hasD32S8 ? "depth32float-stencil8" : "depth24plus-stencil8";
  device = await adapter.requestDevice(
    hasD32S8 ? { requiredFeatures: ["depth32float-stencil8"] } : undefined
  );
  canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  canvasCtx = canvas.getContext("webgpu") as unknown as EHGPUCanvasContext | null;
  if (!canvasCtx) throw new Error("OffscreenCanvas webgpu context unavailable");
  canvasCtx.configure({
    device,
    format: canvasFormat,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
    alphaMode: "opaque",
  });

  const shaderMod = device.createShaderModule({ code: WGSL_SCENE });
  pipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: {
      module: shaderMod,
      entryPoint: "vs_main",
      buffers: [
        {
          arrayStride: 7 * 4,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
            { shaderLocation: 2, offset: 24, format: "float32" },
          ],
        },
      ],
    },
    fragment: {
      module: shaderMod,
      entryPoint: "fs_main",
      targets: [{ format: "rgba8unorm" }],
    },
    primitive: { topology: "triangle-list", cullMode: "none" },
    depthStencil: {
      format: depthFormat,
      depthWriteEnabled: true,
      depthCompare: "less-equal",
    },
  });

  const verts = buildSceneVertices();
  vertexCount = verts.length / 7;
  vertexBuffer = device.createBuffer({
    size: verts.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(vertexBuffer, 0, verts);

  offscreenColorTex = device.createTexture({
    size: [WIDTH, HEIGHT, 1],
    format: "rgba8unorm",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  depthTex = device.createTexture({
    size: [WIDTH, HEIGHT, 1],
    format: depthFormat,
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });

  return { wasmReport: wasmSelfTestReport, gpuFormat: `${canvasFormat}+${depthFormat}` };
}

function presentOffscreenToCanvas(): void {
  if (!device || !canvasCtx || !offscreenColorTex || !depthTex || !vertexBuffer) return;
  const swapTex = canvasCtx.getCurrentTexture();
  const enc = device.createCommandEncoder();
  if (canvasFormat === "rgba8unorm") {
    enc.copyTextureToTexture({ texture: offscreenColorTex }, { texture: swapTex }, [WIDTH, HEIGHT, 1]);
  } else {
    ensurePresentPipeline();
    if (presentPipeline && lastFrameUniformData) {
      const presentBuf = trackCreateBuffer({
        size: 64,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(presentBuf, 0, lastFrameUniformData);
      const bindGroup = device.createBindGroup({
        layout: presentPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: presentBuf } }],
      });
      const pPass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: swapTex.createView(),
            clearValue: { r: 0.04, g: 0.04, b: 0.08, a: 1.0 },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
        depthStencilAttachment: {
          view: depthTex.createView(),
          depthClearValue: 1.0,
          depthLoadOp: "clear",
          depthStoreOp: "store",
          stencilClearValue: 0,
          stencilLoadOp: "clear",
          stencilStoreOp: "store",
        },
      });
      pPass.setPipeline(presentPipeline);
      pPass.setBindGroup(0, bindGroup);
      pPass.setVertexBuffer(0, vertexBuffer);
      pPass.draw(vertexCount);
      pPass.end();
      retireQueue.push(presentBuf);
    }
  }
  device.queue.submit([enc.finish()]);
}

let lastFrameUniformData: Float32Array | null = null;

function renderOneFrame(inp: FrameInput, presentToCanvas: boolean): number {
  if (!wasmMod || !device || !pipeline || !vertexBuffer || !offscreenColorTex || !depthTex) {
    throw new Error("Worker not initialized");
  }
  const dirtyCount = wasmMod._eh_synth_step_frame(
    inp.frame,
    inp.steer,
    inp.throttle,
    inp.brake,
    inp.buttons
  );

  const ptr = wasmMod._eh_synth_get_uniform_ptr() >>> 2;
  const uData = new Float32Array(16);
  uData.set(wasmMod.HEAPF32.subarray(ptr, ptr + 16));
  lastFrameUniformData = uData;

  const frameUniformBuf = trackCreateBuffer({
    size: 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(frameUniformBuf, 0, uData);

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: frameUniformBuf } }],
  });

  const enc = device.createCommandEncoder();
  const pass = enc.beginRenderPass({
    colorAttachments: [
      {
        view: offscreenColorTex.createView(),
        clearValue: { r: 0.04, g: 0.04, b: 0.08, a: 1.0 },
        loadOp: "clear",
        storeOp: "store",
      },
    ],
    depthStencilAttachment: {
      view: depthTex.createView(),
      depthClearValue: 1.0,
      depthLoadOp: "clear",
      depthStoreOp: "store",
      stencilClearValue: 0,
      stencilLoadOp: "clear",
      stencilStoreOp: "store",
    },
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.setVertexBuffer(0, vertexBuffer);
  pass.draw(vertexCount);
  pass.end();

  device.queue.submit([enc.finish()]);

  if (presentToCanvas) {
    presentOffscreenToCanvas();
  }

  retireQueue.push(frameUniformBuf);
  while (retireQueue.length > 2) {
    const old = retireQueue.shift()!;
    trackDestroyBuffer(old);
  }
  return dirtyCount;
}

let presentPipeline: EHGPURenderPipeline | null = null;
function ensurePresentPipeline(): void {
  if (presentPipeline || !device) return;
  const shaderMod = device.createShaderModule({ code: WGSL_SCENE });
  presentPipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: {
      module: shaderMod,
      entryPoint: "vs_main",
      buffers: [
        {
          arrayStride: 7 * 4,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
            { shaderLocation: 2, offset: 24, format: "float32" },
          ],
        },
      ],
    },
    fragment: {
      module: shaderMod,
      entryPoint: "fs_main",
      targets: [{ format: canvasFormat }],
    },
    primitive: { topology: "triangle-list", cullMode: "none" },
    depthStencil: {
      format: depthFormat,
      depthWriteEnabled: true,
      depthCompare: "less-equal",
    },
  });
}

async function runSteeredReplay(
  sequence: FrameInput[],
  presentEveryFrame: boolean
): Promise<SynthReplayResult> {
  if (!wasmMod || !device || !offscreenColorTex) throw new Error("Worker not initialized");

  await flushRetirement();
  createdBuffers = 0;
  destroyedBuffers = 0;
  wasmMod._eh_synth_reset_scene();

  const replayLog = new InputLog();
  replayLog.reset(sequence);

  let dirtySweepsTotal = 0;
  for (let i = 0; i < sequence.length; i++) {
    const frameInput = replayLog.sample(i);
    dirtySweepsTotal += renderOneFrame(frameInput, presentEveryFrame);
    if (presentEveryFrame) {
      await new Promise((r) => setTimeout(r, 16));
    }
  }

  if (typeof requestAnimationFrame === "function") {
    await new Promise<void>((resolve) => {
      requestAnimationFrame(() => {
        presentOffscreenToCanvas();
        resolve();
      });
    });
  } else {
    presentOffscreenToCanvas();
  }

  const bytesPerRow = WIDTH * 4;
  const byteSize = bytesPerRow * HEIGHT;
  const readBuf = trackCreateBuffer({
    size: byteSize,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer(
    { texture: offscreenColorTex },
    { buffer: readBuf, bytesPerRow, rowsPerImage: HEIGHT },
    [WIDTH, HEIGHT, 1]
  );
  device.queue.submit([enc.finish()]);
  await readBuf.mapAsync(GPUMapMode.READ);
  const raw = new Uint8Array(readBuf.getMappedRange());
  const copy = new Uint8Array(raw.byteLength);
  copy.set(raw);
  readBuf.unmap();
  trackDestroyBuffer(readBuf);

  await flushRetirement();

  const digest = await crypto.subtle.digest("SHA-256", copy);
  const frameHash = Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");

  let sampled = 0;
  let nonBlack = 0;
  const colors = new Set<number>();
  for (let i = 0; i < copy.length; i += 64) {
    sampled++;
    const r = copy[i];
    const g = copy[i + 1];
    const b = copy[i + 2];
    if (r > 12 || g > 12 || b > 12) nonBlack++;
    colors.add(((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4));
  }

  const ptr = wasmMod._eh_synth_get_uniform_ptr() >>> 2;
  const finalUniformSlice = new Float32Array(16);
  finalUniformSlice.set(wasmMod.HEAPF32.subarray(ptr, ptr + 16));
  const finalUniforms = Array.from(finalUniformSlice);
  const uDigest = await crypto.subtle.digest("SHA-256", new Uint8Array(finalUniformSlice.buffer));
  const uniformsHash = Array.from(new Uint8Array(uDigest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");

  return {
    framesRendered: sequence.length,
    frameHash,
    uniformsHash,
    dirtySweepsTotal,
    nonBlackRatio: sampled > 0 ? nonBlack / sampled : 0,
    distinctSampleColors: colors.size,
    retirement: {
      created: createdBuffers,
      destroyed: destroyedBuffers,
      inFlight: retireQueue.length,
      leaked: createdBuffers - destroyedBuffers - retireQueue.length,
    },
    finalUniforms,
  };
}

let liveAnimTimer: ReturnType<typeof setInterval> | null = null;
let liveFrameIdx = 0;

function startLiveLoop(): void {
  stopLiveLoop();
  if (!wasmMod) return;
  wasmMod._eh_synth_reset_scene();
  liveFrameIdx = 0;
  const seq = buildSteeredSynthSequence(120);
  liveAnimTimer = setInterval(() => {
    const inp = seq[liveFrameIdx % seq.length];
    renderOneFrame({ ...inp, frame: liveFrameIdx }, true);
    liveFrameIdx++;
  }, 16);
}

function stopLiveLoop(): void {
  if (liveAnimTimer !== null) {
    clearInterval(liveAnimTimer);
    liveAnimTimer = null;
  }
}

if (typeof self !== "undefined") {
  self.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data as {
    id: number;
    type: string;
    canvas?: OffscreenCanvas;
    wasmUrl?: string;
    sequence?: FrameInput[];
    presentEveryFrame?: boolean;
  };
  try {
    if (msg.type === "init") {
      const res = await initAll(msg.canvas!, msg.wasmUrl!);
      self.postMessage({ id: msg.id, ok: true, result: res });
    } else if (msg.type === "replay") {
      stopLiveLoop();
      const seq = msg.sequence ?? buildSteeredSynthSequence(45);
      const res = await runSteeredReplay(seq, Boolean(msg.presentEveryFrame));
      self.postMessage({ id: msg.id, ok: true, result: res });
    } else if (msg.type === "startLive") {
      startLiveLoop();
      self.postMessage({ id: msg.id, ok: true, result: { started: true } });
    } else if (msg.type === "stopLive") {
      stopLiveLoop();
      await flushRetirement();
      self.postMessage({ id: msg.id, ok: true, result: { stopped: true } });
    } else {
      throw new Error(`Unknown worker message: ${msg.type}`);
    }
  } catch (err) {
    self.postMessage({
      id: msg.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
  };
}
