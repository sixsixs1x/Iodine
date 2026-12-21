import { describe, expect, it } from "vitest";
import {
  InputLog,
  MouseLookMapper,
  PadButton,
  ShooterDomInput,
  clampAxis,
  mapShooterKbmToXInput,
  mapStandardGamepadToXInput,
  mergeXInputWireStates,
} from "../../src/web-runtime/input";

describe("InputLog analog axes and button press latch", () => {
  it("clamps analog axes and treats NaN/Infinity as 0", () => {
    expect(clampAxis(-2.5, -1, 1)).toBe(-1);
    expect(clampAxis(3.2, -1, 1)).toBe(1);
    expect(clampAxis(Number.NaN, -1, 1)).toBe(0);
    expect(clampAxis(Number.POSITIVE_INFINITY, 0, 1)).toBe(0);

    const log = new InputLog();
    log.live = { steer: 1.8, throttle: -0.4, brake: 2.0, buttons: PadButton.A };
    const f0 = log.sample(0);
    expect(f0).toEqual({ frame: 0, steer: 1, throttle: 0, brake: 1, buttons: PadButton.A });
  });

  it("a queued button tap registers once, even with no held button", () => {
    const log = new InputLog();
    log.queueButton(PadButton.Start);
    expect(log.sample(0).buttons & PadButton.Start).toBe(PadButton.Start);
    expect(log.sample(1).buttons & PadButton.Start).toBe(0);
  });

  it("a held button samples every frame and consumes queued taps cleanly", () => {
    const log = new InputLog();
    log.live.buttons = PadButton.A;
    log.queueButton(PadButton.A);
    expect(log.sample(0).buttons).toBe(PadButton.A);
    expect(log.sample(1).buttons).toBe(PadButton.A);
    log.live.buttons = 0;
    expect(log.sample(2).buttons).toBe(0);
  });

  it("reset clears stale queued buttons", () => {
    const log = new InputLog();
    log.queueButton(PadButton.X);
    log.reset();
    expect(log.sample(0).buttons).toBe(0);
  });
});

describe("InputLog replay authority and scripted driving", () => {
  it("replay returns recorded inputs verbatim, ignoring live state and caller mutation", () => {
    const log = new InputLog();
    log.live = { steer: 0.75, throttle: 0.9, brake: 0, buttons: PadButton.RB };
    log.sample(0);
    const recorded = log.log.map((f) => ({ ...f }));
    log.reset(recorded);

    recorded[0].steer = -1;
    log.live = { steer: -0.9, throttle: 0, brake: 1, buttons: PadButton.B };
    log.queueButton(PadButton.Y);

    const f0 = log.sample(0);
    expect(f0).toEqual({ frame: 0, steer: 0.75, throttle: 0.9, brake: 0, buttons: PadButton.RB });
  });

  it("sampleScripted generates deterministic non-trivial driving input", () => {
    const cfg = {
      steerPeriodFrames: 40,
      brakeEvery: 30,
      brakeHold: 5,
      buttonEvery: 20,
      buttonHold: 2,
      buttonMask: PadButton.A,
    };
    const a = new InputLog();
    const b = new InputLog();
    for (let f = 0; f < 60; f++) {
      a.sampleScripted(f, cfg);
      b.sampleScripted(f, cfg);
    }
    expect(a.log).toEqual(b.log);
    expect(InputLog.isNonTrivial(a.log)).toBe(true);
    expect(
      InputLog.isNonTrivial([{ frame: 0, steer: 0, throttle: 0, brake: 0, buttons: 0 }])
    ).toBe(false);
  });

  it("quantizes FrameInput to XINPUT_GAMEPAD wire bounds", () => {
    expect(
      InputLog.toXInputWire({ frame: 0, steer: -1, throttle: 1, brake: 0.5, buttons: PadButton.A })
    ).toEqual({
      thumbLX: -32768,
      rightTrigger: 255,
      leftTrigger: 128,
      buttons: PadButton.A,
    });
    expect(
      InputLog.toXInputWire({ frame: 1, steer: 1, throttle: 0, brake: 0, buttons: 0 })
    ).toEqual({
      thumbLX: 32767,
      rightTrigger: 0,
      leftTrigger: 0,
      buttons: 0,
    });
  });
});

describe("Pointer-Lock MouseLookMapper & third-person shooter KBM mapping", () => {
  it("compensates deadzone on subtle mouse movement, clamps to int16, and settles cleanly to 0", () => {
    const ml = new MouseLookMapper({ smoothing: 0 });
    expect(ml.sample(16.67)).toEqual({ rx: 0, ry: 0 });

    ml.addDelta(3, -3);
    const subtle = ml.sample(16.67);
    expect(subtle.rx).toBeGreaterThan(5000);
    expect(subtle.ry).toBeGreaterThan(5000);
    expect(ml.sample(16.67)).toEqual({ rx: 0, ry: 0 });

    ml.addDelta(500, 0);
    const flick = ml.sample(16.67);
    expect(flick.rx).toBe(32767);
    expect(flick.ry).toBe(0);
  });

  it("maps WASD (unit-circle diagonal), LMB/RMB triggers, and shooter actions to XInput", () => {
    const keys = new Set(["KeyW", "KeyD", "Space", "KeyR", "KeyF", "KeyE", "KeyQ", "Digit2"]);
    const state = mapShooterKbmToXInput(keys, 3 , { rx: 12000, ry: -6000 });
    expect(state.rt).toBe(255);
    expect(state.lt).toBe(255);
    expect(state.lx).toBe(Math.round(Math.SQRT1_2 * 32767));
    expect(state.ly).toBe(Math.round(Math.SQRT1_2 * 32767));
    expect(state.rx).toBe(12000);
    expect(state.ry).toBe(-6000);
    expect(state.buttons & PadButton.A).toBe(PadButton.A);
    expect(state.buttons & PadButton.RB).toBe(PadButton.RB);
    expect(state.buttons & PadButton.B).toBe(PadButton.B);
    expect(state.buttons & PadButton.X).toBe(PadButton.X);
    expect(state.buttons & PadButton.LB).toBe(PadButton.LB);
    expect(state.buttons & PadButton.DPadRight).toBe(PadButton.DPadRight);
  });

  it("maps W3C Standard Gamepad buttons/triggers/axes with deadzone and Y-up inversion and merges cleanly with KBM", () => {
    expect(mapStandardGamepadToXInput(null)).toEqual({
      buttons: 0, lt: 0, rt: 0, lx: 0, ly: 0, rx: 0, ry: 0,
    });
    expect(mapStandardGamepadToXInput({ connected: false, axes: [1, -1, 1, -1] }).ly).toBe(0);

    const buttons = Array.from({ length: 17 }, () => ({ pressed: false, value: 0 }));
    buttons[0] = { pressed: true, value: 1 };
    buttons[4] = { pressed: true, value: 1 };
    buttons[10] = { pressed: true, value: 1 };
    buttons[11] = { pressed: true, value: 1 };
    buttons[12] = { pressed: true, value: 1 };
    buttons[6] = { pressed: true, value: 0.5 };
    buttons[7] = { pressed: true, value: 1.0 };
    const gpState = mapStandardGamepadToXInput({
      connected: true,
      buttons,
      axes: [0.04 , -1.0 , 0.5, 0.5 ],
    });
    expect(gpState.buttons).toBe(PadButton.A | PadButton.LB | PadButton.L3 | PadButton.R3 | PadButton.DPadUp);
    expect(gpState.lt).toBe(128);
    expect(gpState.rt).toBe(255);
    expect(gpState.lx).toBe(0);
    expect(gpState.ly).toBe(32767);
    expect(gpState.rx).toBe(Math.round(0.5 * 32767));
    expect(gpState.ry).toBe(Math.round(-0.5 * 32767));

    const kbm = mapShooterKbmToXInput(new Set(["KeyD"]), 0, { rx: 4000, ry: 0 });
    const merged = mergeXInputWireStates(kbm, gpState);
    expect(merged.lx).toBe(32767);
    expect(merged.ly).toBe(32767);
    expect(merged.rx).toBe(gpState.rx);
  });

  it("ShooterDomInput enforces Pointer-Lock gating on mousemove, handles async requestPointerLock, and merges Standard Gamepad", async () => {
    const makeEmitter = () => {
      const map = new Map<string, Set<(ev: unknown) => void>>();
      return {
        addEventListener(type: string, fn: (ev: unknown) => void) {
          if (!map.has(type)) map.set(type, new Set());
          map.get(type)!.add(fn);
        },
        removeEventListener(type: string, fn: (ev: unknown) => void) {
          map.get(type)?.delete(fn);
        },
        emit(type: string, ev: unknown = {}) {
          for (const fn of map.get(type) ?? []) fn(ev);
        },
        listenerCount(type: string) {
          return map.get(type)?.size ?? 0;
        },
      };
    };

    const win = makeEmitter();
    const docBase = makeEmitter();
    const canvasBase = makeEmitter();
    let lockedEl: unknown = null;
    let rejectNextLock = true;
    const canvas = Object.assign(canvasBase, {
      requestPointerLock: () => {
        if (rejectNextLock) {
          rejectNextLock = false;
          return Promise.reject(Object.assign(new Error("cooldown"), { name: "SecurityError" }));
        }
        lockedEl = canvas;
        docBase.emit("pointerlockchange");
        return Promise.resolve();
      },
    });
    const doc = {
      ...docBase,
      get pointerLockElement() {
        return lockedEl;
      },
      exitPointerLock() {
        lockedEl = null;
        docBase.emit("pointerlockchange");
      },
    };
    let active = true;
    let livePads: Array<Parameters<typeof mapStandardGamepadToXInput>[0]> = [];
    const domInput = new ShooterDomInput({
      canvas,
      win,
      doc,
      nav: { getGamepads: () => livePads },
      isActive: () => active,
    });

    win.emit("mousemove", { movementX: -30, movementY: 0 });
    expect(domInput.sampleFrame(16.67).rx).toBe(0);
    expect(domInput.stats.rejectedUnlockedMouseMoves).toBe(1);
    expect(domInput.stats.mouseMoveEvents).toBe(0);

    canvas.emit("click");
    await new Promise((r) => setTimeout(r, 0));
    expect(domInput.stats.pointerLockRequests).toBe(1);
    expect(domInput.stats.pointerLockAcquired).toBe(false);

    canvas.emit("click");
    await new Promise((r) => setTimeout(r, 0));
    expect(domInput.stats.pointerLockAcquired).toBe(true);

    win.emit("keydown", { code: "KeyW" });
    win.emit("mousemove", { movementX: -28, movementY: 0 });
    const buttons = Array.from({ length: 17 }, () => ({ pressed: false, value: 0 }));
    buttons[7] = { pressed: true, value: 1 };
    livePads = [{ connected: true, buttons, axes: [0, 0, 0, 0] }];

    const frame = domInput.sampleFrame(16.67);
    expect(frame.ly).toBe(32767);
    expect(frame.rx).toBeLessThan(-8000);
    expect(frame.rt).toBe(255);
    expect(domInput.stats.mouseMoveEvents).toBe(1);
    expect(domInput.stats.mouseLookNonZeroSamples).toBe(1);
    expect(domInput.stats.gamepadNonZeroPolls).toBe(1);

    active = false;
    domInput.exitPointerLock();
    expect(doc.pointerLockElement).toBeNull();
    expect(domInput.sampleFrame(16.67)).toEqual({ buttons: 0, lt: 0, rt: 0, lx: 0, ly: 0, rx: 0, ry: 0 });

    domInput.dispose();
    expect(win.listenerCount("mousemove")).toBe(0);
    expect(canvas.listenerCount("click")).toBe(0);
  });
});
