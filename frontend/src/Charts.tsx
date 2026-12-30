import { useEffect, useRef, useState } from "react";
import { Reading, bpm, day, ago, average, stamp } from "./api";
import { Maximize, Download } from "lucide-react";
import { root, offset } from "./api";

function Graph({
  item,
  trend,
  seekable,
}: {
  item?: Reading;
  seekable?: boolean;
  trend?: { x: string[]; y: (number | null)[] };
}) {
  const div = useRef<HTMLDivElement>(null);
  const [error, fail] = useState(false);
  const [fixed, setFixed] = useState(false);
  useEffect(() => {
    const el = div.current!,
      player = el.closest("section")?.querySelector("audio");
    let active = true,
      plot: any;
    const cursor = () => {
      if (plot && player && item)
        plot.relayout(el, {
          "shapes[0].x0": player.currentTime,
          "shapes[0].x1": player.currentTime,
        });
    };
    import("plotly.js-basic-dist-min")
      .then(async (module) => {
        if (!active) return;
        plot = module.default;
        const axis = {
          gridcolor: "#e1ecef",
          zerolinecolor: "#a0b9bc",
          automargin: true,
          fixedrange: true,
        };
        const layout: any = {
          height: item ? 415 : 245,
          margin: { l: 56, r: 14, t: 25, b: 50 },
          font: { family: "Arial", size: 11, color: "#476076" },
          showlegend: false,
          xaxis: {
            ...axis,
            fixedrange: false,
            title: { text: item ? "Time (seconds)" : "Date" },
            tickformat: item ? undefined : "%d %b",
            type: item ? "linear" : "date",
          },
          yaxis: { ...axis, title: { text: "BPM" } },
          dragmode: "zoom",
          hovermode: "x",
        };
        let traces: any[] = [];
        if (item) {
          layout.xaxis.anchor = "y3";
          layout.xaxis.range = [0, item.duration];
          layout.xaxis.nticks = 7;
          const series = [item.raw, item.filtered, item.envelope];
          layout.annotations = [];
          series.forEach((y, i) => {
            const suffix = i ? i + 1 : "",
              name = ["Raw sound", "Filtered PCG", "Energy envelope"][i];
            layout["yaxis" + suffix] = {
              ...axis,
              domain: [0.71 - i * 0.35, 0.97 - i * 0.35],
              nticks: 6,
              ...(fixed ? { range: [i === 2 ? 0 : -1, 1] } : {}),
            };
            layout.annotations.push({
              xref: "paper",
              yref: "paper",
              x: 0,
              y: 1.06 - i * 0.35,
              text: name,
              showarrow: false,
              xanchor: "left",
              yanchor: "top",
            });
            traces.push({
              type: "scatter",
              mode: "lines",
              name,
              x:
                item.trace_times?.[["raw", "filtered", "envelope"][i]] ??
                y.map((_, j) => j * item.step),
              hovertemplate:
                "%{x:.4f} s · %{y:.5g}<extra>%{fullData.name}</extra>",
              y,
              yaxis: "y" + suffix,
              line: { width: 1.2, color: ["#486993", "#007669", "#bc6422"][i] },
            });
          });
          if (item.events.length)
            traces.push({
              x: item.events.map((e) => e.t),
              y: item.events.map(
                (e) =>
                  e.amplitude ??
                  item.envelope[
                    Math.min(
                      item.envelope.length - 1,
                      Math.round(e.t / item.step),
                    )
                  ],
              ),
              yaxis: "y3",
              mode: "markers",
              name: "Candidate",
              text: item.events.map((e) => e.kind),
              marker: {
                color: item.events.map((e) =>
                  e.kind === "S1" ? "#06796b" : "#18376a",
                ),
                size: 6,
              },
            });
          layout.shapes = [
            {
              type: "line",
              x0: 0,
              x1: 0,
              y0: 0,
              y1: 1,
              yref: "paper",
              line: { color: "#db5944", width: 1.4 },
            },
          ];
        } else
          traces = [
            {
              ...trend,
              name: "Mean BPM",
              type: "scatter",
              mode: "lines+markers",
              connectgaps: false,
              line: { color: "#08786d" },
              marker: { size: 8 },
            },
          ];
        await plot.newPlot(el, traces, layout, {
          displaylogo: false,
          responsive: true,
          displayModeBar: false,
        });
        if (active && player && item) {
          player.addEventListener("timeupdate", cursor);
          if (player.currentTime > 0) cursor();
          (el as any).on("plotly_click", ({ points }: any) => {
            const seconds = points?.[0]?.x;
            if (Number.isFinite(seconds)) player.currentTime = seconds;
          });
        }
      })
      .catch(() => fail(true));
    return () => {
      active = false;
      player?.removeEventListener("timeupdate", cursor);
      if (plot) plot.purge(el);
    };
  }, [item, trend, fixed]);
  return (
    <>
      {error && <p role="alert">Chart unavailable. Reload to retry.</p>}
      <div
        className="chart"
        ref={div}
        aria-label={item ? "Aligned sound traces" : "Daily estimated BPM"}
      />
      <div className="between">
        {item && (
          <label>
            <input
              type="checkbox"
              checked={fixed}
              onChange={(e) => setFixed(e.target.checked)}
            />
            Fixed amplitude scale
          </label>
        )}
        <small>
          Drag to zoom ·{" "}
          {item ? "Relative amplitude" : "Gaps indicate missing readings"}
          {seekable && " · Tap a trace to seek"}
        </small>
        <button
          className="plain"
          onClick={async () => {
            const p = await import("plotly.js-basic-dist-min");
            p.default.relayout(div.current, { "xaxis.autorange": true });
          }}
        >
          <Maximize />
          Reset
        </button>
      </div>
    </>
  );
}
export function Trend({ rows, days }: { rows: Reading[]; days: number }) {
  const x = Array.from({ length: days }, (_, i) => ago(days - 1 - i));
  const y = x.map(
    (d) => average(rows.filter((r) => day(new Date(r.created)) === d)).mean,
  );
  return y.some((v) => v != null) ? (
    <Graph trend={{ x, y }} />
  ) : (
    <p>No usable estimates in this period.</p>
  );
}
export function Report({ query }: { query: string }) {
  const [notes, toggle] = useState(false);
  return (
    <div className="actions">
      <label>
        <input
          type="checkbox"
          checked={notes}
          onChange={(e) => toggle(e.target.checked)}
        />
        Include notes
      </label>
      <a
        className="secondary"
        href={
          root + "/reports?" + query + "&offset=" + offset + "&notes=" + notes
        }
        download
      >
        <Download />
        Download PDF
      </a>
    </div>
  );
}
function SignalDetails({ item }: { item: Reading }) {
  if (!item.sample_rate)
    return <small>Saved with the earlier waveform format.</small>;
  function exportTrace() {
    const rows = ["trace,seconds,amplitude"];
    for (const key of ["raw", "filtered", "envelope"] as const) {
      item[key].forEach((value, i) =>
        rows.push([key, item.trace_times![key][i], value].join(",")),
      );
    }
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([rows.join("\n")], { type: "text/csv" }),
    );
    link.download = "CardioSense-traces.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  return (
    <div className="evidence">
      <small>
        {item.verified && <strong>Upload verified · </strong>}
        {item.sample_rate.toLocaleString()} Hz ·{" "}
        {item.sample_count?.toLocaleString()} mono samples
      </small>
      {!!item.hum_removed_hz?.length && (
        <small>
          Steady {item.hum_removed_hz.join(" and ")} Hz hum removed from the
          filtered trace. Original audio preserved for this analysis.
        </small>
      )}
      {item.cycles && (
        <p>
          {item.cycles} complete cycles matched across {item.matched_seconds} s.
          Median interval {(item.median_interval! * 1000).toFixed(1)} ms.
        </p>
      )}
      <details>
        <summary>How was this measured?</summary>
        <p>
          Raw sound uses the decoded clip. The filtered trace keeps the 20–400
          Hz band. The envelope follows its energy. Each graph keeps the lowest
          and highest values in short time intervals at their original
          timestamps.
        </p>
        <p>
          Peak {item.peak?.toPrecision(4)} · RMS {item.rms?.toPrecision(4)} ·
          Clipped {((item.clipped ?? 0) * 100).toFixed(2)}%
        </p>
        {item.windows_used && (
          <p>
            Timing agreed in {item.windows_used} of {item.windows_total}{" "}
            sections. Estimated BPM is 60 divided by the median interval between
            matched first sounds.
          </p>
        )}
        {item.verified && (
          <small>
            The browser and server matched the uploaded bytes using SHA-256.
          </small>
        )}
        {item.audio_sha256 && (
          <small>
            Clip ID {item.audio_sha256.slice(0, 12)} · {item.detector}
          </small>
        )}
        {item.trace_times && (
          <button className="plain" onClick={exportTrace}>
            <Download />
            Export plotted samples
          </button>
        )}
      </details>
    </div>
  );
}
function Playback({ item, original }: { item: Reading; original: string }) {
  const [filtered, setFiltered] = useState(false);
  const player = useRef<HTMLAudioElement>(null);
  const position = useRef(0);
  const copy =
    item.listening_wav && "data:audio/wav;base64," + item.listening_wav;
  return (
    <>
      {copy && (
        <div className="between playback">
          <label>
            <input
              type="checkbox"
              checked={filtered}
              onChange={(e) => {
                position.current = player.current?.currentTime ?? 0;
                setFiltered(e.target.checked);
              }}
            />
            Listen to filtered audio
          </label>
          <a href={copy} download="CardioSense-filtered.wav">
            Download filtered WAV
          </a>
        </div>
      )}
      <audio
        ref={player}
        controls
        preload="metadata"
        src={filtered && copy ? copy : original}
        onLoadedMetadata={(e) => {
          if (position.current) e.currentTarget.currentTime = position.current;
          position.current = 0;
        }}
      />
      {copy && (
        <small>
          {filtered ? "Filtered · 20–400 Hz" : "Original recording"} ·{" "}
          {item.identifiable
            ? "Filtered playback adjusts the volume. Start low."
            : "No added gain for unclear recordings."}{" "}
          The filtered copy is available only on this page.
        </small>
      )}
    </>
  );
}

export function Result({ item, src }: { item: Reading; src?: string }) {
  return (
    <section className="panel">
      <div className="between">
        <h2>{item.created ? stamp(item.created) : "Audio captured"}</h2>
        <span className="tag">Research prototype</span>
      </div>
      <div className="metrics">
        <div>
          Estimated rate<strong>{bpm(item.bpm)}</strong>
        </div>
        <div>
          Sound pairs<strong>{item.bpm ? "Identifiable" : "Unclear"}</strong>
        </div>
        <div>
          Duration<strong>{item.duration.toFixed(1)} sec</strong>
        </div>
      </div>
      <p className={item.bpm ? "hint" : "warn"}>{item.reason}</p>
      <SignalDetails item={item} />
      {src || item.retained ? (
        <Playback
          item={item}
          original={src || root + "/recordings/" + item.id + "/audio"}
        />
      ) : (
        <small>
          Playback unavailable because the original audio was discarded.
        </small>
      )}
      <Graph item={item} seekable={!!src || item.retained} />
      {item.events.length > 0 && (
        <small>Candidate sounds · Teal S1 · Navy S2</small>
      )}
      <p>{item.model} · This sound recording cannot diagnose a condition.</p>
      {item.note && <p className="hint">{item.note}</p>}
      {item.id && <Report query={"rid=" + item.id} />}
    </section>
  );
}
