export function captureLevel(
  raw: Float32Array,
  filtered: Float32Array,
  rate = 48000,
) {
  let peak = 0,
    input = 0,
    sum = 0,
    band = 0,
    windowPower = 0,
    count = 0;
  const width = Math.round(0.04 * rate);
  const powers: number[] = [];
  for (let i = 0; i < raw.length; i++) {
    if (!Number.isFinite(filtered[i])) continue;
    count++;
    peak = Math.max(peak, Math.abs(raw[i]));
    input += raw[i] ** 2;
    sum += raw[i];
    band += filtered[i] ** 2;
    windowPower += filtered[i] ** 2;
    if (count % width === 0) {
      powers.push(windowPower);
      windowPower = 0;
    }
  }
  // Use two seconds of data so the gaps between bursts don't look like silence.
  const rms = Math.sqrt(band / Math.max(count, 1));
  const ac = input - sum ** 2 / Math.max(count, 1);
  powers.sort((a, b) => a - b);
  const steady =
    powers.length >= 25 &&
    powers[Math.floor(powers.length * 0.95)] <
      3 * powers[Math.floor(powers.length * 0.3)];
  const message =
    peak >= 0.995
      ? "Clipping detected. Reduce input gain or pressure."
      : rms < 0.0001
        ? "Very faint signal. Check the microphone position."
        : band < 0.05 * ac
          ? "Mostly outside the target band. Reduce background noise."
          : steady
            ? "Steady noise dominates. Move away from fans or electrical hum."
            : "Signal present. Hold still and avoid rubbing the microphone.";
  return { rms, message };
}

export function micConstraints(deviceId: string): MediaTrackConstraints {
  return {
    ...(deviceId && { deviceId: { exact: deviceId } }),
    channelCount: { ideal: 1 },
    sampleRate: { ideal: 48000 },
    sampleSize: { ideal: 24 },
    autoGainControl: false,
    noiseSuppression: false,
    echoCancellation: false,
  };
}

// Keep the entire 30 seconds within the upload limit, even at 192 kHz.
export function captureBits(rate: number) {
  return rate * 30 * 3 + 44 <= 15 * 1024 ** 2 ? 24 : 16;
}

// Use the original worklet samples before WAV quantization, automatic chart
// scaling or browser playback resampling can obscure input problems.
export function inputWarning(samples: Float32Array) {
  let sum = 0,
    power = 0,
    clipped = 0;
  for (const value of samples) {
    sum += value;
    power += value * value;
    if (Math.abs(value) >= 0.995) clipped++;
  }
  if (clipped > samples.length * 0.003)
    return "Input clipped. Lower microphone gain or reduce pressure and retry.";
  if (
    !samples.length ||
    power / samples.length - (sum / samples.length) ** 2 < 1e-8
  )
    return "Silent or very faint recording. Check the selected microphone and its position before retrying.";
  return "";
}

export function wav(chunks: Float32Array[], rate: number, bits: 16 | 24 = 16) {
  const width = bits / 8;
  const count = Math.min(
    rate * 30,
    chunks.reduce((n, a) => n + a.length, 0),
  );
  const size = count * width;
  const bytes = new ArrayBuffer(44 + size + (size % 2)),
    v = new DataView(bytes);
  function label(offset: number, s: string) {
    Array.from(s).forEach((c, i) => v.setUint8(offset + i, c.charCodeAt(0)));
  }
  label(0, "RIFF");
  v.setUint32(4, bytes.byteLength - 8, true);
  label(8, "WAVEfmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, rate, true);
  v.setUint32(28, rate * width, true);
  v.setUint16(32, width, true);
  v.setUint16(34, bits, true);
  label(36, "data");
  v.setUint32(40, size, true);
  const range = 2 ** (bits - 1);
  let i = 0;
  for (const frame of chunks)
    for (const s of frame)
      if (i < count) {
        const offset = 44 + width * i++;
        const value = Math.max(
          -range,
          Math.min(range - 1, Math.round(s * range)),
        );
        v.setInt16(offset, value, true);
        if (bits === 24) v.setInt8(offset + 2, value >> 16);
      }
  return new Blob([bytes], { type: "audio/wav" });
}
export const supported = [
  "audio/webm;codecs=opus",
  "audio/mp4;codecs=mp4a.40.2",
  "audio/mp4",
  "audio/webm",
];
export function micError(e: any) {
  return (
    (
      {
        NotAllowedError:
          "Allow microphone access in your browser settings and retry.",
        NotFoundError: "No microphone found. Connect one or upload audio.",
        OverconstrainedError:
          "That microphone is unavailable. Choose another input and retry.",
        NotReadableError:
          "Microphone busy. Close other recording apps and retry.",
        SecurityError: "Use a trusted HTTPS address or localhost.",
      } as Record<string, string>
    )[e.name] ||
    e.message ||
    "Capture failed. Try a WAV upload."
  );
}
