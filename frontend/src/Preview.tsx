import { useEffect, useRef, useState } from "react";

// A local, independent view of the selected audio before upload.
export default function Preview({
  clip,
  url,
  fail,
}: {
  clip: Blob;
  url: string;
  fail: (message: string) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const player = useRef<HTMLAudioElement>(null);
  const [duration, setDuration] = useState(0);
  const [position, seek] = useState(0);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    if (!(duration > 0 && duration <= 60.05) || !window.OfflineAudioContext)
      return;
    let active = true;
    async function draw() {
      const context = new OfflineAudioContext(1, 1, 24000);
      const sound = await context.decodeAudioData(await clip.arrayBuffer());
      if (!active || !canvas.current) return;
      const view = canvas.current,
        c = view.getContext("2d");
      if (!c) return;
      const samples = new Float32Array(sound.length);
      for (let i = 0; i < sound.numberOfChannels; i++) {
        const channel = sound.getChannelData(i);
        for (let j = 0; j < samples.length; j++)
          samples[j] += channel[j] / sound.numberOfChannels;
      }
      let peak = 0;
      for (const sample of samples) peak = Math.max(peak, Math.abs(sample));
      const h = view.height / 2,
        scale = (h - 6) / Math.max(peak, 0.0001);
      c.clearRect(0, 0, view.width, view.height);
      c.fillStyle = "#08796e";
      for (let i = 0; i < view.width; i++) {
        const start = Math.floor((i * samples.length) / view.width),
          end = Math.floor(((i + 1) * samples.length) / view.width);
        if (start === end) continue;
        let min = samples[start],
          max = min;
        for (let j = start + 1; j < end; j++) {
          min = Math.min(min, samples[j]);
          max = Math.max(max, samples[j]);
        }
        c.fillRect(i, h - max * scale, 1, Math.max(1, (max - min) * scale));
      }
      setReady(true);
    }
    // Some browser playback codecs do not support decodeAudioData.
    draw().catch(() => setReady(false));
    return () => {
      active = false;
    };
  }, [clip, duration]);
  return (
    <>
      <div className="preview" hidden={!ready}>
        <div className="between">
          <small>Local waveform</small>
          <small>
            {position.toFixed(1)} / {duration.toFixed(1)} s
          </small>
        </div>
        <div style={{ position: "relative" }}>
          <canvas
            ref={canvas}
            width={1100}
            height={172}
            aria-label="Local waveform before upload"
          />
          <i style={{ left: (100 * position) / (duration || 1) + "%" }} />
          <input
            aria-label="Seek through local waveform"
            type="range"
            min={0}
            max={duration}
            step={0.01}
            value={position}
            onChange={(e) => {
              if (player.current) player.current.currentTime = +e.target.value;
            }}
          />
        </div>
      </div>
      <audio
        controls
        src={url}
        ref={player}
        onDurationChange={(e) => setDuration(e.currentTarget.duration)}
        onTimeUpdate={(e) => seek(e.currentTarget.currentTime)}
        onError={() =>
          fail("Playback unsupported. Export to PCM WAV for preview.")
        }
      />
      {duration > 0 && duration < 6 ? (
        <p className="warn">
          Under 6 seconds. Retry for a longer recording to check sound pairs.
        </p>
      ) : (
        <small>Original audio · Analyse to hear the filtered version.</small>
      )}
    </>
  );
}
