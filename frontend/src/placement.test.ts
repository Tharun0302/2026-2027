import { expect, test } from "vitest";
import { PlacementMeter } from "./placement";

function signal(rate: number, fn: (t: number) => number) {
  return Float32Array.from({ length: rate * 6 }, (_, i) => fn(i / rate));
}
const tone = (t: number) => Math.sin(2 * Math.PI * 70 * t);
const burst = (t: number) => Math.exp(-((t / 0.035) ** 2));

test.each([44100, 48000])(
  "checks faint pairs at %i Hz and forgets stale evidence",
  (rate) => {
    const meter = new PlacementMeter(rate);
    const x = signal(rate, (t) => {
      const u = t % 0.8;
      return (
        0.001 * tone(t) * (burst(u - 0.16) + 0.6 * burst(u - 0.405)) +
        0.00002 * Math.sin(2 * Math.PI * 120 * t)
      );
    });
    for (let i = 0; i < x.length; i += 853) {
      expect(meter.read().state).toBe("checking");
      const chunk = x.subarray(i, i + 853);
      meter.push(chunk, chunk);
    }
    expect(meter.read().state).toBe("pairs");
    const quiet = new Float32Array(x.length);
    meter.push(quiet, quiet);
    expect(meter.read().message).toMatch(/faint/);
  },
);

test("silence, clipping, out-of-band noise, hum, single taps and a regular metronome do not pass", () => {
  const rate = 8000;
  const quiet = new Float32Array(6 * rate);
  const check = (x: Float32Array, y = x) => {
    const meter = new PlacementMeter(rate);
    meter.push(x, y);
    expect(meter.read().state).toBe("adjust");
    return meter.read().message;
  };
  expect(check(quiet)).toMatch(/faint/);
  expect(check(quiet.slice().fill(1, 30, 31))).toMatch(/Clipping/);
  const hum = signal(rate, (t) => 0.01 * tone(t));
  expect(
    check(
      hum,
      hum.map((v) => v * 0.05),
    ),
  ).toMatch(/background/);
  expect(check(hum)).toMatch(/Steady/);
  expect(check(signal(rate, (t) => 0.3 * tone(t) * burst(t - 1)))).toMatch(
    /isolated/,
  );
  expect(
    check(signal(rate, (t) => 0.1 * tone(t) * burst((t % 0.4) - 0.2))),
  ).toMatch(/consistent/);
});
