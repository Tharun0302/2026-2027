import { test, expect } from "vitest";
import {
  wav,
  micError,
  captureLevel,
  micConstraints,
  captureBits,
  inputWarning,
} from "./audio";
import { average, Reading } from "./api";
test("lossless mono container and cap", async () => {
  const b = wav([new Float32Array(31 * 2000)], 2000);
  expect(b.size).toBe(120044);
  expect(b.type).toBe("audio/wav");
  expect(new DataView(await b.arrayBuffer()).getUint32(24, true)).toBe(2000);
});
test("missing readings stay missing", () => {
  expect(average([]).mean).toBeNull();
  expect(
    average([{ bpm: null }, { bpm: 65 }, { bpm: 85 }] as Reading[]),
  ).toEqual({ mean: 75, count: 2 });
});

test("24-bit recording preserves faint positive and negative samples", async () => {
  const samples = Float32Array.of(-1, -1 / 2 ** 20, 0, 1 / 2 ** 20, 1);
  const wavFile = wav([samples], 48000, captureBits(48000));
  const view = new DataView(await wavFile.arrayBuffer());
  expect(view.getUint16(34, true)).toBe(24);
  expect(view.getUint32(40, true)).toBe(15);
  expect(view.getUint32(4, true)).toBe(52);
  const values = Array.from(samples, (_, i) => {
    const offset = 44 + 3 * i;
    return view.getUint16(offset, true) + (view.getInt8(offset + 2) << 16);
  });
  expect(values).toEqual([-8388608, -8, 0, 8, 8388607]);
  expect(captureBits(192000)).toBe(16);
});

test("pre-upload warning uses unscaled PCM and ignores DC bias", () => {
  expect(inputWarning(Float32Array.of(0.2, 0.2))).toMatch(/faint/);
  expect(inputWarning(Float32Array.of(0.1, -1))).toMatch(/clipped/);
  expect(inputWarning(Float32Array.of(0.001, -0.001))).toBe("");
});

test("input selection requests unprocessed sound and pins only explicit choices", () => {
  expect(micConstraints("")).not.toHaveProperty("deviceId");
  expect(micConstraints("contact")).toMatchObject({
    deviceId: { exact: "contact" },
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
  });
});

test("steady noise, gaps between bursts and a biased microphone", () => {
  const fs = 48000;
  const tone = Float32Array.from(
    { length: fs * 2 },
    (_, i) => 0.003 * Math.sin((2 * Math.PI * 50 * i) / fs),
  );
  expect(captureLevel(tone, tone, fs).message).toMatch(/Steady/);
  const bursts = tone.map((v, i) => (i % 24000 < 3200 ? v : 0));
  expect(
    captureLevel(
      bursts.map((v) => v + 0.1),
      bursts,
      fs,
    ).message,
  ).toMatch(/present/);
});
test("permission recovery", () =>
  expect(micError({ name: "NotAllowedError" })).toMatch(/Allow microphone/));

test("live indicators separate clipping, silence and out-of-band noise", () => {
  const signal = new Float32Array([0.3, -0.3]);
  const quiet = new Float32Array([0.001, -0.001]);
  expect(captureLevel(signal, signal).message).toMatch(/present/);
  expect(captureLevel(signal, quiet).message).toMatch(/outside/);
  expect(captureLevel(signal, new Float32Array(2)).message).toMatch(/faint/);
  expect(captureLevel(new Float32Array([-1, 0]), quiet).message).toMatch(
    /Clipping/,
  );
});
