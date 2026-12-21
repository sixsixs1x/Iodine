import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { describe, expect, it } from "vitest";

const host = readFileSync("tools/host/src/eh_kernel_io_video_audio.cpp", "utf8");
const pump = host.slice(host.indexOf("constexpr double kPeriodUs"), host.indexOf("constexpr auto kFramePeriod"));

function resetPolicy() {
  const constants = [...pump.matchAll(/constexpr (?:double|int32_t|int) (k\w+) = ([\d. /]+);/g)]
    .map(([, name, expr]) => `const ${name} = ${expr};`).join("\n");
  const body = pump.match(/auto reset_debt_us = .*?\{([\s\S]*?)\};/)![1]
    .replace(/const int32_t blocks = (.*?);/, "const blocks = Math.trunc($1);")
    .replace("std::min", "Math.min");
  const step = pump.match(/if \(recovering\) \{\s*next_us \+= ([^;]+);/)![1];
  return runInNewContext(`${constants}
    ({ debt(fill) { ${body} }, step(now, next_us) { return ${step}; },
       period: kPeriodUs, limit: kMaxPerWake, target: kTargetFill })
  `) as { debt(fill: number): number; step(now: number, next: number): number;
    period: number; limit: number; target: number };
}

describe("paced XAudio producer", () => {
  it("retains only whole missing blocks with a hard ceiling, even after a long stall", () => {
    const { debt, period, target } = resetPolicy();
    expect(target).toBe(12288);
    expect(period).toBeCloseTo(256 * 1e6 / 48000);
    for (let fill = 0; fill <= 16384; fill += 128) {
      expect(debt(fill)).toBeCloseTo(Math.min(160000, Math.max(0, Math.floor((12288 - fill) / 256)) * period));
    }
    expect(pump).toContain("recovery_enabled && eh::audio_ring_quanta() > 0 && fill < kLowFill");
    expect(pump).toContain("next_us = now - (depleted ? reset_debt_us(fill) : 0.0)");
    expect(pump).not.toMatch(/reserve_until_us|20480|17408|23040/);
  });

  it("can survive a second drain before paced single callbacks could restore enough audio", () => {
    const { debt, period, limit, target, step } = resetPolicy();
    expect(limit).toBe(8);
    expect(step(0, -160000)).toBeCloseTo(period);
    expect(step(0, 0)).toBeCloseTo(period / 4);
    const fill = target - 224 * 48;
    function remaining(initialDebt: number) {
      let issued = 0;
      let next = -initialDebt;
      let now = 0;
      for (; issued < limit; issued++) {
        now = Math.max(now, next) + 400;
        if (now > 4000) break;
        next += step(now, next);
      }
      return fill + issued * 256 - Math.ceil(68 * 48 / 128) * 128;
    }
    expect(remaining(0)).toBeLessThan(0);
    expect(remaining(debt(fill))).toBeGreaterThan(0);
    expect(pump).toMatch(/if \(issued >= kMaxPerWake\) \{\s*wait_consumer\(1000\.0\)/);
    expect(pump).toContain("g_eh_audio_pump_clock_resets.fetch_add");
  });
});
