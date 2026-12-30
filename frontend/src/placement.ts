// Local placement feedback only. Never use these peaks for BPM or S1/S2 labels.
const frameMs = 20;
const windowFrames = 6000 / frameMs;

type Frame = { level: number; inputPower: number; clipped: boolean };
export type Placement = {
  state: "checking" | "adjust" | "pairs";
  message: string;
  seconds: number;
};

// A regular single click should not qualify. Look for the same short/long
// spacing over several complete cycles and most of the observed window.
function repeatingPairs(levels: number[], threshold: number) {
  const peaks: number[] = [];
  for (let i = 3; i < levels.length - 3; i++) {
    if (levels[i] < threshold) continue;
    if (levels[i] !== Math.max(...levels.slice(i - 3, i + 4))) continue;
    const previous = peaks.at(-1);
    if (previous !== undefined && (i - previous) * frameMs < 140) {
      if (levels[i] > levels[previous]) peaks[peaks.length - 1] = i;
    } else peaks.push(i);
  }
  const cycles: { start: number; end: number; gap: number; period: number }[] =
    [];
  for (let i = 0; i + 2 < peaks.length; i++) {
    const start = peaks[i],
      end = peaks[i + 2];
    const gap = (peaks[i + 1] - start) * frameMs;
    const period = (end - start) * frameMs;
    if (gap <= 460 && period - 2 * gap >= 60 && period >= 400 && period <= 1540)
      cycles.push({ start, end, gap, period });
  }
  return cycles.some((candidate) => {
    let last = -1,
      covered = 0,
      count = 0;
    for (const cycle of cycles) {
      if (
        cycle.start < last ||
        Math.abs(cycle.gap - candidate.gap) > 60 ||
        Math.abs(cycle.period - candidate.period) > candidate.period * 0.12
      )
        continue;
      covered += cycle.end - cycle.start;
      last = cycle.end;
      count++;
    }
    return (
      count >= 3 &&
      covered >= 0.55 * levels.length &&
      (levels.length - last) * frameMs <= 1600
    );
  });
}

export class PlacementMeter {
  private frames: Frame[] = [];
  private count = 0;
  private sum = 0;
  private power = 0;
  private band = 0;
  private clipped = false;
  private readonly width: number;

  constructor(rate: number) {
    this.width = Math.round((rate * frameMs) / 1000);
  }

  // Keep only short-time statistics. Render frames can have arbitrary lengths.
  push(raw: Float32Array, filtered: Float32Array) {
    for (let i = 0; i < raw.length; i++) {
      this.sum += raw[i];
      this.power += raw[i] ** 2;
      this.band += filtered[i] ** 2;
      this.clipped ||= Math.abs(raw[i]) >= 0.995;
      if (++this.count < this.width) continue;
      this.frames.push({
        level: Math.sqrt(this.band / this.width),
        inputPower: Math.max(
          0,
          this.power / this.width - (this.sum / this.width) ** 2,
        ),
        clipped: this.clipped,
      });
      if (this.frames.length > windowFrames) this.frames.shift();
      this.sum = this.power = this.band = this.count = 0;
      this.clipped = false;
    }
  }

  read(): Placement {
    const frames = this.frames;
    const seconds = Math.floor((frames.length * frameMs) / 1000);
    const adjust = (message: string): Placement => ({
      state: "adjust",
      seconds,
      message,
    });
    if (frames.some((f) => f.clipped))
      return adjust("Clipping detected. Ease the pressure and hold still.");
    if (frames.length < windowFrames)
      return {
        state: "checking",
        seconds,
        message: "Hold still while the microphone checks for repeating sounds.",
      };
    const energy = frames.reduce((v, f) => v + f.level ** 2, 0);
    const total = frames.reduce((v, f) => v + f.inputPower, 0);
    if (total < frames.length * 1e-8 || energy < frames.length * 1e-9)
      return adjust(
        "Too faint. Check the microphone opening and move it slightly.",
      );
    if (energy < 0.05 * total)
      return adjust(
        "Mostly background sound. Move to a quieter spot and keep the microphone still.",
      );
    const levels = frames.map(
      ({ level }, i) =>
        (2 * level +
          (frames[i - 1]?.level ?? level) +
          (frames[i + 1]?.level ?? level)) /
        4,
    );
    const sorted = [...levels].sort((a, b) => a - b);
    const floor = sorted[Math.floor(sorted.length * 0.3)];
    const high = sorted[Math.floor(sorted.length * 0.95)];
    if (sorted[sorted.length - 1] > 8 * high)
      return adjust(
        "Large isolated sound. Avoid tapping or rubbing and wait for it to pass.",
      );
    if (high <= 2.1 * floor)
      return adjust(
        "Steady noise masks the bursts. Reduce nearby noise or try a different position.",
      );
    if (!repeatingPairs(levels, floor + 0.22 * (high - floor)))
      return adjust(
        "No consistent pairs yet. Move the microphone slightly, then hold still for six seconds.",
      );
    return {
      state: "pairs",
      seconds,
      message: "Repeating sound pairs heard. Keep this position.",
    };
  }
}
