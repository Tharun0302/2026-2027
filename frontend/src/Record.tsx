import { useEffect, useRef, useState } from "react";
import {
  Mic,
  Upload,
  Square,
  RotateCcw,
  ShieldCheck,
  Headphones,
  AudioLines,
} from "lucide-react";
import { Link } from "react-router-dom";
import {
  wav,
  supported,
  micError,
  captureLevel,
  captureBits,
  micConstraints,
  inputWarning,
} from "./audio";
import { api, Reading } from "./api";
import { Result } from "./Charts";
import Preview from "./Preview";
import { PlacementMeter, type Placement } from "./placement";

export default function RecordPage({ signed }: { signed: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null),
    generation = useRef(0),
    begin = useRef(() => {}),
    stop = useRef((_cancel: boolean) => {});
  const [phase, set] = useState("idle"),
    [elapsed, tick] = useState(0),
    [level, meter] = useState(""),
    [placement, guide] = useState<Placement>(),
    [headset, setHeadset] = useState(false),
    [error, fail] = useState(""),
    [devices, listDevices] = useState<MediaDeviceInfo[]>([]),
    [deviceId, selectDevice] = useState(""),
    [processing, warn] = useState(false),
    [warning, setWarning] = useState(""),
    [settings, info] = useState("");
  const [clip, choose] = useState<Blob>(),
    [url, src] = useState(""),
    [result, show] = useState<Reading>();
  const [save, keep] = useState(false),
    [audio, retain] = useState(false),
    [consent, agree] = useState(false),
    [note, write] = useState("");
  const id = useRef("");
  async function refreshDevices() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      listDevices(devices.filter((d) => d.kind === "audioinput" && d.deviceId));
    } catch {
      // Enumeration can be restricted even when default capture is permitted.
    }
  }
  useEffect(() => {
    void refreshDevices();
    navigator.mediaDevices?.addEventListener?.("devicechange", refreshDevices);
    return () =>
      navigator.mediaDevices?.removeEventListener?.(
        "devicechange",
        refreshDevices,
      );
  }, []);
  useEffect(
    () => () => {
      generation.current++;
      stop.current(true);
    },
    [],
  );
  useEffect(() => {
    if (!clip) return;
    const u = URL.createObjectURL(clip);
    src(u);
    return () => URL.revokeObjectURL(u);
  }, [clip]);
  function reset() {
    generation.current++;
    stop.current(true);
    stop.current = () => {};
    begin.current = () => {};
    guide(undefined);
    setHeadset(false);
    tick(0);
    meter("");
    choose(undefined);
    src("");
    set("idle");
    fail("");
    warn(false);
    setWarning("");
    info("");
    show(undefined);
    agree(false);
    retain(false);
    keep(false);
    write("");
  }
  function review(b: Blob) {
    if (!b.size || b.size > 15 * 1024 ** 2) {
      set("idle");
      fail("Choose a nonempty WAV, WebM or MP4 up to 15 MB.");
      return;
    }
    id.current = Array.from(crypto.getRandomValues(new Uint8Array(16)), (n) =>
      n.toString(16).padStart(2, "0"),
    ).join("");
    choose(b);
    set("review");
  }
  async function start(checkFirst: boolean) {
    reset();
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      fail(
        "Open in a modern browser on localhost or trusted HTTPS, or upload audio.",
      );
      return;
    }
    const token = generation.current;
    set("pending");
    let ctx: AudioContext | undefined,
      stream: MediaStream | undefined,
      node: AudioWorkletNode | undefined,
      rec: MediaRecorder | undefined;
    let frameId = 0,
      timer = 0,
      done = false,
      stopping = false,
      cancelled = false;
    const encoded: Blob[] = [];
    function release() {
      begin.current = () => {};
      cancelAnimationFrame(frameId);
      clearTimeout(timer);
      stream?.getTracks().forEach((t) => {
        t.onended = null;
        t.onmute = null;
        t.stop();
      });
      node?.port.close();
      node?.disconnect();
      if (ctx && ctx.state !== "closed") void ctx.close();
    }
    function finish(cancel: boolean) {
      if (done) return;
      if (!cancel && node) {
        if (stopping) return;
        stopping = true;
        set("finishing");
        clearTimeout(timer);
        timer = window.setTimeout(interrupted, 2000);
        node.port.postMessage("stop");
        return;
      }
      done = true;
      cancelled = cancel;
      if (rec?.state === "recording") rec.stop();
      release();
    }
    function interrupted() {
      if (!done) {
        finish(true);
        set("idle");
        fail("Recording interrupted. Keep this page open and retry.");
      }
    }
    stop.current = finish;
    try {
      ctx = new AudioContext();
      await ctx.resume();
      if (done) return;
      stream = await navigator.mediaDevices.getUserMedia({
        video: false,
        audio: micConstraints(deviceId),
      });
      if (done) {
        release();
        return;
      }
      void refreshDevices();
      const track = stream.getAudioTracks()[0];
      const hasProcessing = (s: MediaTrackSettings) =>
        !!(s.echoCancellation || s.noiseSuppression || s.autoGainControl);
      if (hasProcessing(track.getSettings()) && track.applyConstraints) {
        // Try each as an optional constraint so a fixed-on setting cannot
        // prevent a different, adjustable processor from being disabled.
        await track
          .applyConstraints({
            ...micConstraints(deviceId),
            advanced: [
              { echoCancellation: false },
              { noiseSuppression: false },
              { autoGainControl: false },
            ],
          })
          .catch(() => {});
        if (done) return;
      }
      const s = track.getSettings();
      warn(hasProcessing(s));
      setHeadset(
        /headset|bluetooth|airpods|hands.free|earbuds/i.test(track.label),
      );
      const input = ctx.createMediaStreamSource(stream),
        analyser = ctx.createAnalyser(),
        monitor = ctx.createAnalyser(),
        high = ctx.createBiquadFilter(),
        low = ctx.createBiquadFilter();
      // The monitoring branch never feeds the recorder or the speakers.
      high.type = "highpass";
      high.frequency.value = 20;
      low.type = "lowpass";
      low.frequency.value = 400;
      high.Q.value = low.Q.value = -3;
      analyser.fftSize = monitor.fftSize = 8192;
      input.connect(analyser);
      input.connect(high).connect(low).connect(monitor);
      track.onended = interrupted;
      track.onmute = interrupted;
      ctx.onstatechange = () => {
        if (ctx?.state !== "running" && !done) interrupted();
      };
      try {
        await ctx.audioWorklet.addModule("/pcm.js?v=2");
        if (done) return;
        node = new AudioWorkletNode(ctx, "capture", {
          channelCount: 1,
          channelCountMode: "explicit",
        });
        node.port.onmessage = (e: MessageEvent<Float32Array>) => {
          if (done || !ctx || generation.current !== token) return;
          const rate = ctx.sampleRate;
          done = true;
          release();
          if (!e.data.length) {
            set("idle");
            fail("No audio received. Check the input and try again.");
            return;
          }
          setWarning(inputWarning(e.data));
          review(wav([e.data], rate, captureBits(rate)));
        };
        node.onprocessorerror = interrupted;
      } catch {
        if (done) return;
        node?.port.close();
        node?.disconnect();
        node = undefined;
        const mime =
          window.MediaRecorder &&
          supported.find((m) => MediaRecorder.isTypeSupported(m));
        if (!mime)
          throw Error(
            "This browser cannot record a supported format. Upload a WAV file.",
          );
        rec = new MediaRecorder(stream, {
          mimeType: mime,
          audioBitsPerSecond: 192000,
        });
        rec.ondataavailable = (e) => encoded.push(e.data);
        rec.onerror = interrupted;
        rec.onstop = () => {
          if (!done) {
            interrupted();
            return;
          }
          if (!cancelled && token === generation.current)
            review(
              new Blob(encoded, {
                type: rec?.mimeType || encoded[0]?.type || mime,
              }),
            );
        };
      }
      if (done) return;
      const mode = (value?: boolean) =>
        value === undefined ? "unknown" : value ? "on" : "off";
      info(
        [
          track.label || "Microphone",
          node
            ? `Lossless PCM WAV · ${captureBits(ctx.sampleRate)}-bit · ${ctx.sampleRate} Hz`
            : "Compressed fallback · " + rec?.mimeType,
          s.sampleRate ? s.sampleRate + " Hz input" : "Input rate unknown",
          (s.channelCount || "?") + " ch input",
          "Gain control " + mode(s.autoGainControl),
          "Noise suppression " + mode(s.noiseSuppression),
          "Echo cancellation " + mode(s.echoCancellation),
        ].join(" · "),
      );
      const data = new Float32Array(analyser.fftSize),
        band = new Float32Array(monitor.fftSize),
        rate = ctx.sampleRate,
        history = new Float32Array(2 * rate).fill(NaN),
        rawHistory = new Float32Array(2 * rate);
      let placementMeter = new PlacementMeter(rate),
        last = ctx.currentTime,
        lastMeter = 0,
        t0 = 0,
        scale = 1;
      function record() {
        if (done || !ctx) return;
        try {
          // The preview branch is independent. Neither recorder receives
          // placement checks or the tap that starts guided capture.
          if (node) {
            input.connect(node);
            node.connect(ctx.destination);
          } else rec!.start();
        } catch (error) {
          finish(true);
          set("idle");
          fail(micError(error));
          return;
        }
        history.fill(NaN);
        rawHistory.fill(0);
        placementMeter = new PlacementMeter(rate);
        guide(undefined);
        meter("");
        last = lastMeter = ctx.currentTime;
        t0 = performance.now();
        set("live");
        // Keep a watchdog for a stalled audio thread. PCM stops at 30 s of samples.
        timer = node
          ? window.setTimeout(interrupted, 32000)
          : window.setTimeout(() => finish(false), 30000);
      }
      if (checkFirst) {
        set("checking");
        timer = window.setTimeout(() => {
          if (done) return;
          finish(true);
          set("idle");
          fail(
            "Microphone check ended after one minute. Start again when ready.",
          );
        }, 60000);
        begin.current = () => {
          if (done) return;
          begin.current = () => {};
          clearTimeout(timer);
          set("settling");
          timer = window.setTimeout(record, 1200);
        };
      } else record();
      function draw() {
        if (done || stopping || !ctx) return;
        if (t0) tick(Math.min(30, Math.floor((performance.now() - t0) / 1000)));
        const c = canvas.current?.getContext("2d");
        if (c) {
          analyser.getFloatTimeDomainData(data);
          monitor.getFloatTimeDomainData(band);
          const now = ctx.currentTime;
          const count = Math.min(
            history.length,
            Math.round((now - last) * rate),
          );
          last = now;
          if (count > 0) {
            history.copyWithin(0, count);
            rawHistory.copyWithin(0, count);
            if (count > band.length) {
              history.fill(NaN, history.length - count);
              // Never join separated bursts across missing preview samples.
              placementMeter = new PlacementMeter(rate);
            }
            const tail = band.subarray(Math.max(0, band.length - count));
            const rawTail = data.subarray(data.length - tail.length);
            placementMeter.push(rawTail, tail);
            history.set(tail, history.length - tail.length);
            rawHistory.set(rawTail, history.length - tail.length);
          }
          if (now - lastMeter >= 0.25) {
            const { rms, message } = captureLevel(rawHistory, history, rate);
            const db =
              rms > 0 ? Math.round(20 * Math.log10(rms)) + " dBFS" : "Silent";
            meter(db + " · " + message);
            guide(placementMeter.read());
            lastMeter = now;
          }
          c.clearRect(0, 0, 900, 170);
          c.strokeStyle = "#087b74";
          c.lineWidth = 2;
          c.beginPath();
          let peak = 0.0005;
          for (const n of history) if (Math.abs(n) > peak) peak = Math.abs(n);
          scale = Math.min(78 / peak, scale * 1.15);
          for (let i = 0; i < 900; i++) {
            let min = Infinity,
              max = -Infinity;
            for (
              let j = Math.floor((i * history.length) / 900);
              j < Math.floor(((i + 1) * history.length) / 900);
              j++
            ) {
              min = Math.min(min, history[j]);
              max = Math.max(max, history[j]);
            }
            if (!Number.isFinite(min)) continue;
            c.moveTo(i, 85 - max * scale);
            c.lineTo(i, 86 - min * scale);
          }
          c.stroke();
        }
        frameId = requestAnimationFrame(draw);
      }
      draw();
    } catch (e) {
      finish(true);
      if (token === generation.current) {
        set("idle");
        fail(micError(e));
      }
    }
  }
  async function submit() {
    set("sending");
    fail("");
    const data = new FormData();
    data.append("file", clip!, "clip");
    data.append("request_id", id.current);
    data.append("consent", String(consent));
    data.append("listen", "true");
    data.append("save", String(save));
    data.append("retain", String(save && audio));
    data.append("note", save ? note : "");
    try {
      const verified = !!crypto.subtle;
      const digest = verified
        ? Array.from(
            new Uint8Array(
              await crypto.subtle.digest("SHA-256", await clip!.arrayBuffer()),
            ),
            (v) => v.toString(16).padStart(2, "0"),
          ).join("")
        : null;
      const reading: Reading = await api("/analysis", {
        method: "POST",
        body: data,
      });
      if (verified && digest !== reading.audio_sha256)
        throw Error(
          "The returned analysis does not match this clip. Please retry.",
        );
      show({ ...reading, verified });
      set("result");
    } catch (e: any) {
      fail(e.message);
      set("review");
    }
  }
  return (
    <>
      <h1>{result ? "Your analysis" : "Record heart sounds"}</h1>
      {error && <p role="alert">{error}</p>}
      {result ? (
        <>
          <Result item={result} src={url} />
          <div className="actions">
            <button onClick={reset}>
              <Mic />
              New recording
            </button>
            {result.id && (
              <Link className="secondary" to={"/history/" + result.id}>
                View saved session
              </Link>
            )}
          </div>
        </>
      ) : (
        <div className="columns">
          <section className="panel capture">
            {!clip ? (
              <>
                {["checking", "settling", "live"].includes(phase) ? (
                  <>
                    {phase === "live" ? (
                      <>
                        <span className="tag">
                          Recording · {30 - elapsed}s left
                        </span>
                        <strong className="time">
                          00:{String(elapsed).padStart(2, "0")}
                        </strong>
                      </>
                    ) : (
                      <>
                        <span className="tag">
                          Microphone check · On this device only
                        </span>
                        <h2>
                          {phase === "settling"
                            ? "Hold still. Starting shortly…"
                            : "Check your microphone position"}
                        </h2>
                        <small>
                          Practice audio is discarded. This check stops after
                          one minute.
                        </small>
                      </>
                    )}
                    <canvas
                      ref={canvas}
                      width="900"
                      height="170"
                      aria-label="Live band-limited microphone waveform"
                    />
                    <small>
                      20–400 Hz preview · Last 2 seconds · Auto scale
                    </small>
                    {phase !== "settling" && (
                      <>
                        <small>{level || "Checking input level…"}</small>
                        {placement && (
                          <div className="placement">
                            {placement.seconds < 6 && (
                              <progress
                                aria-label="Placement check"
                                max={6}
                                value={placement.seconds}
                              />
                            )}
                            <p
                              role="status"
                              className={
                                placement.state === "adjust" ? "warn" : "hint"
                              }
                            >
                              {placement.message}
                            </p>
                            <small>
                              Sound patterns alone cannot confirm a heartbeat.
                            </small>
                          </div>
                        )}
                      </>
                    )}
                    {phase === "live" ? (
                      <button onClick={() => stop.current(false)}>
                        <Square />
                        Stop
                      </button>
                    ) : (
                      phase === "checking" && (
                        <button onClick={() => begin.current()}>
                          <Mic />
                          Start recording
                        </button>
                      )
                    )}
                  </>
                ) : phase === "finishing" ? (
                  <p>Preparing audio…</p>
                ) : phase === "pending" ? (
                  <p>Waiting for microphone access…</p>
                ) : (
                  <>
                    <div className="halo">
                      <Mic size={46} />
                    </div>
                    <h2>Record with your microphone</h2>
                    <p>Check the position first or record for 30 seconds.</p>
                    <label className="mic-input">
                      Microphone
                      <select
                        value={deviceId}
                        onChange={(e) => selectDevice(e.target.value)}
                      >
                        <option value="">System default</option>
                        {deviceId &&
                          !devices.some((d) => d.deviceId === deviceId) && (
                            <option value={deviceId}>
                              Selected input unavailable
                            </option>
                          )}
                        {devices.map((device, i) => (
                          <option key={device.deviceId} value={device.deviceId}>
                            {device.label || "Microphone " + (i + 1)}
                          </option>
                        ))}
                      </select>
                    </label>
                    {!devices.length && (
                      <small>
                        More inputs may appear after you allow microphone
                        access.
                      </small>
                    )}
                    <button onClick={() => start(true)}>
                      <AudioLines />
                      Check placement
                    </button>
                    <button className="secondary" onClick={() => start(false)}>
                      <Mic />
                      Start recording
                    </button>
                    <label className="secondary file">
                      <Upload />
                      Upload audio
                      <input
                        aria-label="Upload audio"
                        type="file"
                        accept=".wav,.webm,.mp4,.m4a,audio/wav,audio/webm,audio/mp4"
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          e.target.value = "";
                          if (f) {
                            reset();
                            info(f.name);
                            review(f);
                          }
                        }}
                      />
                    </label>
                    <small>WAV, WebM or MP4 · Up to 60 sec and 15 MB</small>
                  </>
                )}
                {phase !== "idle" && (
                  <button className="plain" onClick={reset}>
                    Cancel
                  </button>
                )}
              </>
            ) : (
              <>
                <Headphones size={32} />
                <h2>Review audio</h2>
                {warning && (
                  <p className="warn" role="status">
                    {warning}
                  </p>
                )}
                {url && <Preview clip={clip} url={url} fail={fail} />}
                <fieldset disabled={phase === "sending"}>
                  <label>
                    <input
                      type="checkbox"
                      checked={consent}
                      onChange={(e) => agree(e.target.checked)}
                    />
                    I agree to upload this clip for processing.
                  </label>
                  {signed ? (
                    <>
                      <label>
                        <input
                          type="checkbox"
                          checked={save}
                          onChange={(e) => keep(e.target.checked)}
                        />
                        Save results, graph and notes to my private history
                      </label>
                      {save && (
                        <>
                          <label>
                            <input
                              type="checkbox"
                              checked={audio}
                              onChange={(e) => retain(e.target.checked)}
                            />
                            Also retain original audio for later playback
                          </label>
                          <textarea
                            placeholder="Optional session notes"
                            aria-label="Session notes"
                            maxLength={600}
                            value={note}
                            onChange={(e) => write(e.target.value)}
                          />
                        </>
                      )}
                    </>
                  ) : (
                    <small>
                      Guest analysis is temporary. Sign in before recording to
                      save.
                    </small>
                  )}
                  <small>
                    {save && audio
                      ? "Delete the session to remove the audio and results."
                      : "Original audio is discarded after processing. No later playback."}
                  </small>
                  <div className="actions">
                    <button disabled={!consent} onClick={submit}>
                      <AudioLines />
                      {phase === "sending" ? "Analysing…" : "Analyse"}
                    </button>
                    <button className="secondary" onClick={reset}>
                      <RotateCcw />
                      Retry
                    </button>
                  </div>
                </fieldset>
              </>
            )}
            {processing && (
              <p className="warn">
                Speech processing is still on. It can change quiet sounds.
                Disable microphone enhancements in your device settings if
                available.
              </p>
            )}
            {headset && (
              <p className="warn">
                This input appears to be a headset. Disconnect it and choose
                your device’s built-in microphone.
              </p>
            )}
            <small>{settings}</small>
          </section>
          <aside className="panel">
            <h2>For clearer audio</h2>
            <ol>
              <li>
                Choose a quiet room. Turn off fans and music. Disconnect
                headsets so the phone uses its own microphone.
              </li>
              <li>
                Find the small microphone opening, often near the charging port.
                Keep it clear of the case.
              </li>
              <li>
                Rest the microphone end gently against your chest, away from
                clothing. Avoid rubbing or pressing hard.
              </li>
              <li>
                Check the position. Breathe normally and hold still for six
                seconds after each adjustment. Stop if uncomfortable.
              </li>
              <li>
                When sound pairs repeat, start the recording and keep the same
                position.
              </li>
            </ol>
            <p className="hint">
              <ShieldCheck />
              If the sound stays faint, check the selected microphone and move
              it slightly. Some built-in microphones filter out low sounds.
            </p>
          </aside>
        </div>
      )}
    </>
  );
}
