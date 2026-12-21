export const PadButton = {
  DPadUp: 0x0001,
  DPadDown: 0x0002,
  DPadLeft: 0x0004,
  DPadRight: 0x0008,
  Start: 0x0010,
  Back: 0x0020,
  L3: 0x0040,
  R3: 0x0080,
  LB: 0x0100,
  RB: 0x0200,
  A: 0x1000,
  B: 0x2000,
  X: 0x4000,
  Y: 0x8000,
} as const;

export interface FrameInput {
  frame: number;
  steer: number;
  throttle: number;
  brake: number;
  buttons: number;
}

export interface LiveInput {
  steer: number;
  throttle: number;
  brake: number;
  buttons: number;
}

export interface ScriptedInput {
  steerPeriodFrames: number;
  brakeEvery: number;
  brakeHold: number;
  buttonEvery: number;
  buttonHold: number;
  buttonMask?: number;
}

export function clampAxis(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return 0;
  if (value < min) return min;
  if (value > max) return max;
  return value === 0 ? 0 : value;
}

export class InputLog {
  live: LiveInput = { steer: 0, throttle: 0, brake: 0, buttons: 0 };
  private frames: FrameInput[] = [];
  private replayFrom: FrameInput[] | null = null;
  private queuedButtons = 0;

  queueButton(mask: number): void {
    this.queuedButtons = (this.queuedButtons | (mask & 0xffff)) & 0xffff;
  }

  private takeQueued(): number {
    const q = this.queuedButtons;
    this.queuedButtons = 0;
    return q;
  }

  sample(frame: number): FrameInput {
    let f: FrameInput;
    if (this.replayFrom) {
      const r = this.replayFrom[frame];
      f = r
        ? {
            frame,
            steer: clampAxis(r.steer, -1, 1),
            throttle: clampAxis(r.throttle, 0, 1),
            brake: clampAxis(r.brake, 0, 1),
            buttons: r.buttons & 0xffff,
          }
        : { frame, steer: 0, throttle: 0, brake: 0, buttons: 0 };
    } else {
      const queued = this.takeQueued();
      f = {
        frame,
        steer: clampAxis(this.live.steer, -1, 1),
        throttle: clampAxis(this.live.throttle, 0, 1),
        brake: clampAxis(this.live.brake, 0, 1),
        buttons: ((this.live.buttons & 0xffff) | queued) & 0xffff,
      };
    }
    this.frames.push(f);
    return f;
  }

  get log(): readonly FrameInput[] {
    return this.frames;
  }

  sampleScripted(frame: number, s: ScriptedInput): FrameInput {
    const period = Math.max(2, Math.floor(s.steerPeriodFrames));
    const phase = (frame % period) / period;
    const tri = phase < 0.25 ? phase * 4 : phase < 0.75 ? 2 - phase * 4 : phase * 4 - 4;
    const braking = s.brakeEvery > 0 && frame % s.brakeEvery < s.brakeHold;
    const pressing = s.buttonEvery > 0 && frame % s.buttonEvery < s.buttonHold;
    const mask = (s.buttonMask ?? PadButton.A) & 0xffff;
    const f: FrameInput = {
      frame,
      steer: clampAxis(Math.round(tri * 1000) / 1000, -1, 1),
      throttle: braking ? 0 : 0.85,
      brake: braking ? 0.75 : 0,
      buttons: pressing ? mask : 0,
    };
    this.frames.push(f);
    return f;
  }

  static isNonTrivial(log: readonly FrameInput[]): boolean {
    return (
      log.some((f) => f.steer < -0.1) &&
      log.some((f) => f.steer > 0.1) &&
      log.some((f) => f.throttle > 0.1) &&
      log.some((f) => f.brake > 0.1) &&
      log.some((f) => (f.buttons & 0xffff) !== 0)
    );
  }

  static toXInputWire(f: FrameInput): {
    thumbLX: number;
    rightTrigger: number;
    leftTrigger: number;
    buttons: number;
  } {
    const s = clampAxis(f.steer, -1, 1);
    const thumbLX = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
    const rightTrigger = Math.round(clampAxis(f.throttle, 0, 1) * 255);
    const leftTrigger = Math.round(clampAxis(f.brake, 0, 1) * 255);
    return {
      thumbLX,
      rightTrigger,
      leftTrigger,
      buttons: f.buttons & 0xffff,
    };
  }

  reset(replay?: readonly FrameInput[]): void {
    this.frames = [];
    this.replayFrom = replay ? replay.map((f) => ({ ...f })) : null;
    this.queuedButtons = 0;
  }
}

export interface XInputWireState {
  buttons: number;
  lt: number;
  rt: number;
  lx: number;
  ly: number;
  rx: number;
  ry: number;
}

export interface MouseLookConfig {
  pixelsForFullDeflection: number;
  deadzoneCompensation: number;
  curveExponent: number;
  smoothing: number;
  invertY: boolean;
}

export const DEFAULT_MOUSE_LOOK_CONFIG: MouseLookConfig = {
  pixelsForFullDeflection: 42,
  deadzoneCompensation: 0.24,
  curveExponent: 0.85,
  smoothing: 0.18,
  invertY: false,
};

export class MouseLookMapper {
  private accumX = 0;
  private accumY = 0;
  private smoothX = 0;
  private smoothY = 0;
  readonly cfg: MouseLookConfig;

  constructor(cfg: Partial<MouseLookConfig> = {}) {
    this.cfg = { ...DEFAULT_MOUSE_LOOK_CONFIG, ...cfg };
  }

  addDelta(dx: number, dy: number): void {
    if (Number.isFinite(dx)) this.accumX += dx;
    if (Number.isFinite(dy)) this.accumY += dy;
  }

  reset(): void {
    this.accumX = 0;
    this.accumY = 0;
    this.smoothX = 0;
    this.smoothY = 0;
  }

  sample(dtMs = 16.6667): { rx: number; ry: number } {
    const safeDt = Math.max(4, Math.min(50, Number.isFinite(dtMs) ? dtMs : 16.6667));
    const scale = 16.6667 / safeDt;
    const rawX = this.accumX * scale;
    const rawY = this.accumY * scale;
    this.accumX = 0;
    this.accumY = 0;

    const alpha = clampAxis(this.cfg.smoothing, 0, 0.9);
    this.smoothX = this.smoothX * alpha + rawX * (1 - alpha);
    this.smoothY = this.smoothY * alpha + rawY * (1 - alpha);
    if (Math.abs(this.smoothX) < 0.05) this.smoothX = 0;
    if (Math.abs(this.smoothY) < 0.05) this.smoothY = 0;

    const mag = Math.hypot(this.smoothX, this.smoothY);
    if (mag < 0.05) return { rx: 0, ry: 0 };

    const normMag = Math.min(1, mag / Math.max(1, this.cfg.pixelsForFullDeflection));
    const curved = Math.pow(normMag, this.cfg.curveExponent);
    const dz = clampAxis(this.cfg.deadzoneCompensation, 0, 0.5);
    const outMag = Math.min(1, dz + (1 - dz) * curved);
    const nx = (this.smoothX / mag) * outMag;
    const nyRaw = (this.smoothY / mag) * outMag;
    const ny = this.cfg.invertY ? nyRaw : -nyRaw;

    return {
      rx: Math.max(-32767, Math.min(32767, Math.round(nx * 32767))) || 0,
      ry: Math.max(-32767, Math.min(32767, Math.round(ny * 32767))) || 0,
    };
  }
}

export function mapShooterKbmToXInput(
  keys: ReadonlySet<string>,
  mouseButtons: number,
  mouseStick: { rx: number; ry: number } = { rx: 0, ry: 0 }
): XInputWireState {
  let buttons = 0;
  let lt = (mouseButtons & 2) !== 0 ? 255 : 0;
  let rt = (mouseButtons & 1) !== 0 ? 255 : 0;

  let moveX = 0;
  let moveY = 0;
  if (keys.has("KeyA")) moveX -= 1;
  if (keys.has("KeyD")) moveX += 1;
  if (keys.has("KeyW")) moveY += 1;
  if (keys.has("KeyS")) moveY -= 1;
  const moveLen = Math.hypot(moveX, moveY);
  if (moveLen > 1) {
    moveX /= moveLen;
    moveY /= moveLen;
  }
  const lx = Math.round(moveX * 32767);
  const ly = Math.round(moveY * 32767);

  if (keys.has("Space")) buttons |= PadButton.A;
  if (keys.has("KeyF") || keys.has("Backspace")) buttons |= PadButton.B;
  if (keys.has("KeyE")) buttons |= PadButton.X;
  if (keys.has("KeyY") || keys.has("KeyV")) buttons |= PadButton.Y;
  if (keys.has("KeyR")) buttons |= PadButton.RB;
  if (keys.has("KeyQ") || keys.has("ShiftLeft")) buttons |= PadButton.LB;
  if ((mouseButtons & 4) !== 0 || keys.has("KeyZ") || keys.has("KeyC")) buttons |= PadButton.R3;
  if (keys.has("ControlLeft")) buttons |= PadButton.L3;
  if (keys.has("Enter")) buttons |= PadButton.Start;
  if (keys.has("Tab")) buttons |= PadButton.Back;
  if (keys.has("Digit1") || keys.has("ArrowLeft")) buttons |= PadButton.DPadLeft;
  if (keys.has("Digit2") || keys.has("ArrowRight")) buttons |= PadButton.DPadRight;
  if (keys.has("Digit3") || keys.has("ArrowDown")) buttons |= PadButton.DPadDown;
  if (keys.has("Digit4") || keys.has("ArrowUp")) buttons |= PadButton.DPadUp;

  return {
    buttons: buttons & 0xffff,
    lt,
    rt,
    lx,
    ly,
    rx: Math.max(-32767, Math.min(32767, Math.round(mouseStick.rx))),
    ry: Math.max(-32767, Math.min(32767, Math.round(mouseStick.ry))),
  };
}

export interface StandardGamepadLike {
  readonly connected?: boolean;
  readonly buttons?: ReadonlyArray<{ readonly pressed?: boolean; readonly value?: number } | undefined>;
  readonly axes?: ReadonlyArray<number | undefined>;
}

export function mapStandardGamepadToXInput(
  gp: StandardGamepadLike | null | undefined,
  deadzone = 0.08
): XInputWireState {
  if (!gp || !gp.connected) {
    return { buttons: 0, lt: 0, rt: 0, lx: 0, ly: 0, rx: 0, ry: 0 };
  }
  const btns = gp.buttons ?? [];
  const axes = gp.axes ?? [];
  const b = (i: number) => Boolean(btns[i]?.pressed);
  let buttons = 0;
  if (b(0)) buttons |= PadButton.A;
  if (b(1)) buttons |= PadButton.B;
  if (b(2)) buttons |= PadButton.X;
  if (b(3)) buttons |= PadButton.Y;
  if (b(4)) buttons |= PadButton.LB;
  if (b(5)) buttons |= PadButton.RB;
  if (b(8)) buttons |= PadButton.Back;
  if (b(9)) buttons |= PadButton.Start;
  if (b(10)) buttons |= PadButton.L3;
  if (b(11)) buttons |= PadButton.R3;
  if (b(12)) buttons |= PadButton.DPadUp;
  if (b(13)) buttons |= PadButton.DPadDown;
  if (b(14)) buttons |= PadButton.DPadLeft;
  if (b(15)) buttons |= PadButton.DPadRight;

  const lt = Math.round(clampAxis(Number(btns[6]?.value ?? 0), 0, 1) * 255);
  const rt = Math.round(clampAxis(Number(btns[7]?.value ?? 0), 0, 1) * 255);
  const dz = clampAxis(deadzone, 0, 0.5);
  const quantAxis = (raw: number | undefined, invert = false): number => {
    const v0 = clampAxis(Number(raw ?? 0), -1, 1);
    const v = invert ? -v0 : v0;
    if (Math.abs(v) < dz) return 0;
    return Math.max(-32767, Math.min(32767, Math.round(v * 32767))) || 0;
  };

  return {
    buttons: buttons & 0xffff,
    lt,
    rt,
    lx: quantAxis(axes[0], false),
    ly: quantAxis(axes[1], true),
    rx: quantAxis(axes[2], false),
    ry: quantAxis(axes[3], true),
  };
}

export function mergeXInputWireStates(base: XInputWireState, over: XInputWireState): XInputWireState {
  return {
    buttons: (base.buttons | over.buttons) & 0xffff,
    lt: Math.max(base.lt, over.lt),
    rt: Math.max(base.rt, over.rt),
    lx: Math.abs(over.lx) >= Math.abs(base.lx) && over.lx !== 0 ? over.lx : base.lx,
    ly: Math.abs(over.ly) >= Math.abs(base.ly) && over.ly !== 0 ? over.ly : base.ly,
    rx: Math.abs(over.rx) >= Math.abs(base.rx) && over.rx !== 0 ? over.rx : base.rx,
    ry: Math.abs(over.ry) >= Math.abs(base.ry) && over.ry !== 0 ? over.ry : base.ry,
  };
}

export interface ShooterDomInputStats {
  keyEvents: number;
  mouseMoveEvents: number;
  rejectedUnlockedMouseMoves: number;
  mouseLookNonZeroSamples: number;
  kbmNonZeroPushes: number;
  gamepadNonZeroPolls: number;
  pointerLockRequests: number;
  pointerLockAcquired: boolean;
}

export interface ShooterDomEventTarget {
  addEventListener(type: string, listener: (ev: unknown) => void): void;
  removeEventListener(type: string, listener: (ev: unknown) => void): void;
}

export interface ShooterCanvasLike extends ShooterDomEventTarget {
  requestPointerLock?: () => unknown;
}

export interface ShooterDocumentLike extends ShooterDomEventTarget {
  readonly pointerLockElement?: unknown;
  exitPointerLock?: () => unknown;
}

export interface ShooterNavigatorLike {
  getGamepads?: () => ReadonlyArray<StandardGamepadLike | null | undefined>;
}

export interface ShooterDomInputOptions {
  canvas: ShooterCanvasLike | null;
  win: ShooterDomEventTarget;
  doc: ShooterDocumentLike;
  nav?: ShooterNavigatorLike;
  isActive?: () => boolean;
  onSpecialKeyDown?: (ev: { code: string; repeat?: boolean; preventDefault?: () => void }) => boolean;
  mouseLookConfig?: Partial<MouseLookConfig>;
  gamepadDeadzone?: number;
}

export class ShooterDomInput {
  readonly keysDown = new Set<string>();
  readonly mouseLook: MouseLookMapper;
  private mouseButtons = 0;
  private readonly canvas: ShooterCanvasLike | null;
  private readonly win: ShooterDomEventTarget;
  private readonly doc: ShooterDocumentLike;
  private readonly nav: ShooterNavigatorLike | undefined;
  private readonly isActive: () => boolean;
  private readonly onSpecialKeyDown?: ShooterDomInputOptions["onSpecialKeyDown"];
  private readonly gamepadDeadzone: number;
  private readonly counters: ShooterDomInputStats = {
    keyEvents: 0,
    mouseMoveEvents: 0,
    rejectedUnlockedMouseMoves: 0,
    mouseLookNonZeroSamples: 0,
    kbmNonZeroPushes: 0,
    gamepadNonZeroPolls: 0,
    pointerLockRequests: 0,
    pointerLockAcquired: false,
  };

  private readonly onCanvasClick: () => void;
  private readonly onPointerLockChange: () => void;
  private readonly onKeyDown: (raw: unknown) => void;
  private readonly onKeyUp: (raw: unknown) => void;
  private readonly onMouseDown: (raw: unknown) => void;
  private readonly onMouseUp: (raw: unknown) => void;
  private readonly onMouseMove: (raw: unknown) => void;
  private readonly onContextMenu: (raw: unknown) => void;
  private readonly onBlur: () => void;

  constructor(opts: ShooterDomInputOptions) {
    this.canvas = opts.canvas;
    this.win = opts.win;
    this.doc = opts.doc;
    this.nav = opts.nav;
    this.isActive = opts.isActive ?? (() => true);
    this.onSpecialKeyDown = opts.onSpecialKeyDown;
    this.mouseLook = new MouseLookMapper(opts.mouseLookConfig);
    this.gamepadDeadzone = opts.gamepadDeadzone ?? 0.08;

    this.onCanvasClick = () => {
      if (!this.canvas || !this.isActive()) return;
      if (this.doc.pointerLockElement !== this.canvas && typeof this.canvas.requestPointerLock === "function") {
        this.counters.pointerLockRequests++;
        try {
          Promise.resolve(this.canvas.requestPointerLock()).catch(() => {});
        } catch {
        }
      }
    };

    this.onPointerLockChange = () => {
      if (this.canvas && this.doc.pointerLockElement === this.canvas) {
        this.counters.pointerLockAcquired = true;
      }
    };

    this.onKeyDown = (raw: unknown) => {
      const e = raw as { code?: string; repeat?: boolean; preventDefault?: () => void };
      const code = typeof e?.code === "string" ? e.code : "";
      if (!code) return;
      if (this.onSpecialKeyDown && this.onSpecialKeyDown({ code, repeat: e.repeat, preventDefault: e.preventDefault ? () => e.preventDefault!() : undefined })) {
        return;
      }
      if (this.isActive() && (code === "Tab" || code === "Space" || code.startsWith("Arrow"))) {
        e.preventDefault?.();
      }
      this.keysDown.add(code);
      this.counters.keyEvents++;
    };

    this.onKeyUp = (raw: unknown) => {
      const e = raw as { code?: string };
      if (typeof e?.code === "string") this.keysDown.delete(e.code);
    };

    this.onMouseDown = (raw: unknown) => {
      if (!this.isActive()) return;
      const e = raw as { button?: number };
      if (e?.button === 0) this.mouseButtons |= 1;
      else if (e?.button === 2) this.mouseButtons |= 2;
      else if (e?.button === 1) this.mouseButtons |= 4;
    };

    this.onMouseUp = (raw: unknown) => {
      const e = raw as { button?: number };
      if (e?.button === 0) this.mouseButtons &= ~1;
      else if (e?.button === 2) this.mouseButtons &= ~2;
      else if (e?.button === 1) this.mouseButtons &= ~4;
    };

    this.onMouseMove = (raw: unknown) => {
      const e = raw as { movementX?: number; movementY?: number };
      const dx = Number(e?.movementX) || 0;
      const dy = Number(e?.movementY) || 0;
      if (dx === 0 && dy === 0) return;
      if (!this.isActive() || !this.canvas || this.doc.pointerLockElement !== this.canvas) {
        this.counters.rejectedUnlockedMouseMoves++;
        return;
      }
      this.mouseLook.addDelta(dx, dy);
      this.counters.mouseMoveEvents++;
    };

    this.onContextMenu = (raw: unknown) => {
      if (this.isActive()) (raw as { preventDefault?: () => void })?.preventDefault?.();
    };

    this.onBlur = () => {
      this.resetTransientState();
    };

    this.canvas?.addEventListener("click", this.onCanvasClick);
    this.doc.addEventListener("pointerlockchange", this.onPointerLockChange);
    this.win.addEventListener("keydown", this.onKeyDown);
    this.win.addEventListener("keyup", this.onKeyUp);
    this.win.addEventListener("mousedown", this.onMouseDown);
    this.win.addEventListener("mouseup", this.onMouseUp);
    this.win.addEventListener("mousemove", this.onMouseMove);
    this.win.addEventListener("contextmenu", this.onContextMenu);
    this.win.addEventListener("blur", this.onBlur);
  }

  get stats(): ShooterDomInputStats {
    return { ...this.counters };
  }

  resetTransientState(): void {
    this.mouseButtons = 0;
    this.keysDown.clear();
    this.mouseLook.reset();
  }

  exitPointerLock(): void {
    if (this.doc.pointerLockElement && typeof this.doc.exitPointerLock === "function") {
      try {
        this.doc.exitPointerLock();
      } catch {}
    }
  }

  sampleFrame(dtMs: number): XInputWireState {
    if (!this.isActive()) {
      this.mouseLook.reset();
      return { buttons: 0, lt: 0, rt: 0, lx: 0, ly: 0, rx: 0, ry: 0 };
    }
    const stick = this.mouseLook.sample(dtMs);
    if (stick.rx !== 0 || stick.ry !== 0) {
      this.counters.mouseLookNonZeroSamples++;
    }
    let state = mapShooterKbmToXInput(this.keysDown, this.mouseButtons, stick);
    if (state.buttons || state.lt || state.rt || state.lx || state.ly || state.rx || state.ry) {
      this.counters.kbmNonZeroPushes++;
    }
    const pads = typeof this.nav?.getGamepads === "function" ? this.nav.getGamepads() : [];
    if (pads) {
      for (const gp of pads) {
        if (!gp || !gp.connected) continue;
        const gpState = mapStandardGamepadToXInput(gp, this.gamepadDeadzone);
        if (gpState.buttons || gpState.lt || gpState.rt || gpState.lx || gpState.ly || gpState.rx || gpState.ry) {
          this.counters.gamepadNonZeroPolls++;
        }
        state = mergeXInputWireStates(state, gpState);
        break;
      }
    }
    return state;
  }

  dispose(): void {
    this.canvas?.removeEventListener("click", this.onCanvasClick);
    this.doc.removeEventListener("pointerlockchange", this.onPointerLockChange);
    this.win.removeEventListener("keydown", this.onKeyDown);
    this.win.removeEventListener("keyup", this.onKeyUp);
    this.win.removeEventListener("mousedown", this.onMouseDown);
    this.win.removeEventListener("mouseup", this.onMouseUp);
    this.win.removeEventListener("mousemove", this.onMouseMove);
    this.win.removeEventListener("contextmenu", this.onContextMenu);
    this.win.removeEventListener("blur", this.onBlur);
    this.resetTransientState();
  }
}
