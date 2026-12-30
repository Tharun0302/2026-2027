import { test, expect } from "@playwright/test";
import { createHash } from "node:crypto";
import { wav } from "../frontend/src/audio";

test("separate uploads render the input peaks at the real sample times", async ({
  page,
}) => {
  await page.goto("/record");
  for (const start of [1.375, 4.25]) {
    const rate = 48000;
    const samples = new Float32Array(7 * rate);
    samples[start * rate] = -0.75;
    samples[start * rate + 1] = 0.5;
    const buffer = Buffer.from(await wav([samples], rate).arrayBuffer());
    const hash = createHash("sha256").update(buffer).digest("hex");
    await page
      .getByLabel("Upload audio")
      .setInputFiles({ name: "same-name.wav", mimeType: "audio/wav", buffer });
    await expect(page.getByText("Local waveform")).toBeVisible();
    await page.getByLabel(/agree to upload/).check();
    await page.getByText("Analyse", { exact: true }).click();
    await expect(page.getByText(/Upload verified/)).toBeVisible();
    await page.getByText("How was this measured?").click();
    await expect(page.getByText(new RegExp(hash.slice(0, 12)))).toBeVisible();
    const graph = page.locator(".js-plotly-plot");
    await expect(graph).toBeVisible();
    const peaks = await graph.evaluate((el: any) => {
      const { x, y } = el.data[0];
      return [
        x[y.indexOf(Math.min(...y))],
        x[y.indexOf(Math.max(...y))],
        Math.min(...y),
        Math.max(...y),
      ];
    });
    expect(peaks[0]).toBeCloseTo(start, 6);
    expect(peaks[1]).toBeCloseTo(start + 1 / rate, 6);
    expect(peaks[2]).toBeCloseTo(-0.75, 4);
    expect(peaks[3]).toBeCloseTo(0.5, 4);
    await page.getByLabel("Fixed amplitude scale").check();
    await expect
      .poll(() => graph.evaluate((el: any) => el.layout?.yaxis?.range))
      .toEqual([-1, 1]);
    const csv = page.waitForEvent("download");
    await page.getByText("Export plotted samples").click();
    expect((await csv).suggestedFilename()).toBe("CardioSense-traces.csv");
    await expect(page.getByText("Unavailable", { exact: true })).toBeVisible();
    await page.getByText("New recording", { exact: true }).click();
  }
});
test("private session, PDF and local answers", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.setViewportSize({ width: 1440, height: 940 });
  await page.goto("/");
  await page.getByText("How it works").waitFor();
  await page.goto("/profile");
  await page.getByText("Create an account").click();
  const login = async () => {
    await page.getByLabel("Email").fill("tester@example.com");
    await page.getByLabel("Password").fill("Synthetic-Test-Only");
  };
  await login();
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page.getByText("No recordings yet")).toBeVisible();
  await page.goto("/profile");
  await page.getByText("Sign out").click();
  await page.getByText("How it works").waitFor();
  await page.goto("/profile");
  await login();
  await page.getByRole("button", { name: "Sign in" }).click();
  await page.getByText("Make a recording", { exact: false }).click();
  await page.getByLabel("Upload audio").setInputFiles("data/synthetic.wav");
  await expect(page.getByText("Analyse", { exact: true })).toBeDisabled();
  await page.getByLabel(/agree to upload/).check();
  await page.getByLabel(/Save results/).check();
  await page.getByLabel(/Also retain/).check();
  await page.getByText("Analyse", { exact: true }).click();
  await expect(page.getByText("75 BPM", { exact: true })).toBeVisible();
  await expect(page.locator(".js-plotly-plot")).toBeVisible();
  await page.getByText("View saved session").click();
  await page.reload();
  await expect(page.getByText("75 BPM", { exact: true })).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByText("Download PDF").click();
  await (await download).saveAs("data/browser.pdf");
  await page.goto("/chat");
  await page.getByText("Seven-day average").click();
  await expect(page.getByText(/75.0 BPM/)).toBeVisible();
  await page.goto("/history");
  await page.getByText("75 BPM", { exact: true }).click();
  page.on("dialog", (d) => d.accept());
  await page.getByText("Delete session").click();
  await expect(page.getByText("No recordings yet")).toBeVisible();
  expect(errors).toEqual([]);
});
test("narrow browser, capture, preview, retry, cancel and analyse", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/record");
  const start = page.getByText("Start recording");
  await start.waitFor();
  await start.click();
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await page.getByText("Retry", { exact: true }).click();
  const microphone = page.getByRole("combobox", { name: "Microphone" });
  await expect(microphone.locator("option").nth(1)).toBeAttached();
  await microphone.selectOption({ index: 1 });
  await start.click();
  await page.getByRole("button", { name: "Cancel" }).click();
  await start.click();
  await page.getByText("00:09").waitFor();
  await expect(page.getByText(/20–400 Hz preview/)).toBeVisible();
  await expect(page.getByText(/dBFS/)).toBeVisible();
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(page.getByText(/Lossless PCM WAV/)).toBeVisible();
  const bits = await page
    .locator("audio")
    .evaluate(async (a: HTMLAudioElement) => {
      const bytes = await (await fetch(a.src)).arrayBuffer();
      return new DataView(bytes).getUint16(34, true);
    });
  expect(bits).toEqual(24);
  await page.locator("audio").evaluate(async (a: HTMLAudioElement) => {
    await a.play();
    a.pause();
  });
  await page.getByLabel(/agree to upload/).check();
  await page.route("**/api/v1/analysis", (route) => route.abort(), {
    times: 1,
  });
  await page.getByText("Analyse", { exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("Cannot reach");
  await expect(page.locator("audio")).toBeVisible();
  await page.getByText("Analyse", { exact: true }).click();
  await expect(page.locator(".js-plotly-plot")).toBeVisible();
  await expect(page.getByText("75 BPM", { exact: true })).toBeVisible();
  const player = page.locator("audio");
  await player.evaluate((a: HTMLAudioElement) => {
    a.currentTime = 1.5;
  });
  await page.getByLabel("Listen to filtered audio").check();
  await expect
    .poll(() => player.evaluate((a: HTMLAudioElement) => a.currentTime))
    .toBeCloseTo(1.5, 2);
  await player.evaluate(async (a: HTMLAudioElement) => {
    await a.play();
    a.pause();
  });
  const download = page.waitForEvent("download");
  await page.getByText("Download filtered WAV").click();
  expect((await download).suggestedFilename()).toBe("CardioSense-filtered.wav");
  await page.getByLabel("Listen to filtered audio").uncheck();
  await expect(player).toHaveAttribute("src", /^blob:/);
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
});
test("built-in mic check discards practice audio and keeps capture local", async ({
  page,
}) => {
  const uploads: string[] = [];
  page.on("request", (req) => {
    if (req.method() === "POST") uploads.push(req.url());
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/record");
  await page.getByRole("button", { name: "Check placement" }).click();
  await expect(page.getByText(/Practice audio is discarded/)).toBeVisible();
  await expect(page.getByRole("status")).toContainText(
    "Repeating sound pairs",
    { timeout: 14000 },
  );
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.getByRole("button", { name: "Start recording" }).click();
  await page.getByText("00:07").waitFor({ timeout: 12000 });
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  const player = page.locator("audio");
  await expect
    .poll(() => player.evaluate((el: HTMLAudioElement) => el.duration))
    .toBeGreaterThan(6.8);
  expect(
    await player.evaluate((el: HTMLAudioElement) => el.duration),
  ).toBeLessThan(9);
  expect(uploads).toEqual([]);
  await page.getByLabel(/agree to upload/).check();
  await page.getByText("Analyse", { exact: true }).click();
  await expect(page.getByText("75 BPM", { exact: true })).toBeVisible();
  expect(uploads).toHaveLength(1);
});
test("held-out model or explicit setup state", async ({ page, request }) => {
  const info = await (await request.get("/api/v1/research")).json();
  await page.goto("/research");
  if (!info.evaluation) {
    await expect(page.getByText("Model not configured")).toBeVisible();
    return;
  }
  await page.getByText("Run model").click();
  await expect(page.locator("strong[aria-live]")).toHaveText(
    /^(abnormal|normal)$/,
    { timeout: 90000 },
  );
  await page.getByText("Spectrogram").click();
  await expect(page.locator("canvas")).toBeVisible();
  const label = await page.locator("strong[aria-live]").innerText();
  await page.getByText("Test a research recording").click();
  await page
    .getByLabel("Study recording")
    .setInputFiles("data/training-a/" + info.samples[0] + ".wav");
  const study = page.getByText("Classify study clip");
  await expect(study).toBeDisabled();
  await page.getByLabel(/permission to upload/).check();
  await study.click();
  await expect(page.getByRole("status")).toContainText(
    "dataset label · " + label,
    { timeout: 90000 },
  );
});
test("discloses forced processing and compressed capture when PCM fails", async ({
  page,
}) => {
  await page.goto("/record");
  await page.evaluate(() => {
    Object.defineProperty(AudioContext.prototype, "audioWorklet", {
      get: () => undefined,
    });
    const original = MediaStreamTrack.prototype.getSettings;
    MediaStreamTrack.prototype.getSettings = function () {
      return { ...original.call(this), noiseSuppression: true };
    };
  });
  await page.getByText("Start recording").click();
  await expect(page.getByText(/Speech processing is still on/)).toBeVisible();
  await expect(page.getByText(/Compressed fallback/)).toBeVisible();
  await page.getByText("00:02").waitFor();
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(page.getByText("Review audio")).toBeVisible();
  await page.locator("audio").evaluate(async (a: HTMLAudioElement) => {
    await a.play();
    a.pause();
  });
});

test("permission recovery and automatic stop", async ({ page }) => {
  await page.goto("/record");
  await page.evaluate(() => {
    const original = navigator.mediaDevices.getUserMedia.bind(
      navigator.mediaDevices,
    );
    navigator.mediaDevices.getUserMedia = () => {
      navigator.mediaDevices.getUserMedia = original;
      return Promise.reject(new DOMException("Denied", "NotAllowedError"));
    };
  });
  const start = page.getByText("Start recording");
  await start.click();
  await expect(page.getByRole("alert")).toContainText("Allow microphone");
  await start.click();
  await expect(page.getByText("Review audio")).toBeVisible({ timeout: 40000 });
  const player = page.locator("audio");
  await expect
    .poll(() => player.evaluate((a: HTMLAudioElement) => a.duration))
    .toBeCloseTo(30, 4);
});
