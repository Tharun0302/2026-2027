import { useState, useEffect, useRef } from "react";
import { Link } from "react-router-dom";
import { api, post, root, Reading, stamp, useLoad, offset } from "./api";
import { Result } from "./Charts";
import { Bot, Send, FlaskConical } from "lucide-react";

type Reply = { question: string; answer: string; sources: Reading[] };
export function Chat() {
  const [replies, update] = useState<Reply[]>([]),
    [q, edit] = useState(""),
    [busy, wait] = useState(false);
  async function ask(question: string) {
    if (!question.trim() || busy) return;
    wait(true);
    edit("");
    try {
      const data = await post("/chat", { question, offset });
      update([{ question, ...data }, ...replies]);
    } catch (e: any) {
      update([{ question, answer: e.message, sources: [] }, ...replies]);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <h1>CardioBot</h1>
      <section className="panel">
        <h2>
          <Bot />
          Ask about saved sessions
        </h2>
        <p>
          Answers are calculated locally from your history. Messages last until
          you leave this page.
        </p>
        <div className="actions">
          {[
            "Last usable reading",
            "Seven-day average",
            "Compare today with yesterday",
            "Why was the last recording rejected?",
            "How many sessions?",
            "Explain my report",
            "Do I need a doctor?",
          ].map((t) => (
            <button
              key={t}
              className="secondary"
              disabled={busy}
              onClick={() => ask(t)}
            >
              {t}
            </button>
          ))}
        </div>
        <form
          className="ask"
          onSubmit={(e) => {
            e.preventDefault();
            ask(q);
          }}
        >
          <input
            required
            maxLength={400}
            aria-label="Question"
            placeholder="Ask about a recording…"
            value={q}
            onChange={(e) => edit(e.target.value)}
          />
          <button disabled={busy}>
            <Send />
            Ask
          </button>
        </form>
        {busy && <p>Checking history…</p>}
        <div aria-live="polite">
          {replies.map((r, i) => (
            <div className="reply" key={i}>
              <b>{r.question}</b>
              <p>{r.answer}</p>
              {!!r.sources.length && (
                <details>
                  <summary>Supporting sessions ({r.sources.length})</summary>
                  {r.sources.map((s) => (
                    <div key={s.id}>
                      <Link to={"/history/" + s.id}>
                        #{s.id} · {stamp(s.created)}{" "}
                        {s.bpm && " · " + s.bpm + " BPM"}
                      </Link>
                    </div>
                  ))}
                </details>
              )}
            </div>
          ))}
        </div>
        {!!replies.length && (
          <button
            className="plain"
            disabled={busy}
            onClick={() => {
              update([]);
              void api("/chat", { method: "DELETE" }).catch(() => {});
            }}
          >
            Clear chat
          </button>
        )}
      </section>
    </>
  );
}

type Catalogue = {
  samples: string[];
  evaluation?: {
    selected: string;
    runs: Record<
      string,
      {
        validation: { accuracy: number; count: number; specificity: number };
        eligible_test?: { accuracy: number; count: number };
        test: {
          auc: number;
          accuracy: number;
          balanced_accuracy: number;
          confusion: number[][];
          count: number;
          sensitivity: number;
          specificity: number;
        };
      }
    >;
  };
};
function Spectrum({ bins, duration }: { bins: number[][]; duration: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    bins.forEach((row, i) =>
      row.forEach((v, j) => {
        ctx.fillStyle =
          "rgb(" +
          Math.max(10, 3 * v - 480) +
          "," +
          Math.min(245, 30 + v) +
          "," +
          (65 + v * 0.5) +
          ")";
        ctx.fillRect(j, bins.length - 1 - i, 1, 1);
      }),
    );
  }, [bins]);
  return (
    <details className="panel">
      <summary>Spectrogram</summary>
      <small>500 Hz · Brighter areas indicate more energy</small>
      <canvas
        aria-label="Sound energy from zero to 500 Hz"
        ref={ref}
        height={bins.length}
        width={bins[0].length}
        style={{ height: 170 }}
      />
      <div className="between">
        <small>0 Hz · 0 seconds</small>
        <small>{duration} seconds</small>
      </div>
    </details>
  );
}
function StudyUpload() {
  const [file, select] = useState<File>();
  const [url, src] = useState("");
  const [consent, agree] = useState(false);
  const [busy, wait] = useState(false);
  const [error, fail] = useState("");
  const [result, show] = useState<Reading & { prediction: string | null }>();
  useEffect(() => {
    if (!file) return;
    const link = URL.createObjectURL(file);
    src(link);
    return () => URL.revokeObjectURL(link);
  }, [file]);
  async function run() {
    if (!file || !consent) return;
    const body = new FormData();
    body.append("file", file, "study");
    body.append("consent", "true");
    wait(true);
    fail("");
    show(undefined);
    try {
      show(await api("/research/study", { method: "POST", body }));
    } catch (e: any) {
      fail(e.message);
    } finally {
      wait(false);
    }
  }
  return (
    <details>
      <summary>Test a research recording</summary>
      <p>
        Use a de-identified study clip, 6–60 seconds, up to 15 MB. The server
        processes it temporarily and never adds it to training or history. Keep
        personal recordings on the Record page.
      </p>
      <fieldset disabled={busy}>
        <input
          type="file"
          aria-label="Study recording"
          accept=".wav,.mp4,.m4a,.webm"
          onChange={(e) => {
            select(e.target.files?.[0]);
            show(undefined);
            agree(false);
            fail("");
          }}
        />
        <label>
          <input
            type="checkbox"
            checked={consent}
            disabled={!file}
            onChange={(e) => agree(e.target.checked)}
          />
          I have permission to upload this study clip for experimental
          classification.
        </label>
        <button disabled={!consent || !file} onClick={run}>
          {busy ? "Processing study clip…" : "Classify study clip"}
        </button>
      </fieldset>
      {error && <p role="alert">{error}</p>}
      {result && (
        <>
          <p className="warn" role="status">
            {result.prediction
              ? "Experimental dataset label · " + result.prediction
              : "Prediction withheld · unclear recording"}
            . This model can miss abnormalities and flag normal sounds. Do not
            use it for health decisions.
          </p>
          <Result item={result} src={url} />
        </>
      )}
    </details>
  );
}

export function Research() {
  const { data, error } = useLoad<Catalogue>("/research");
  const [selected, choose] = useState(""),
    [prediction, show] = useState(""),
    [busy, wait] = useState(false);
  const key = selected || data?.samples[0],
    path = key ? "/research/" + key : "";
  const { data: item, error: issue } = useLoad<
    Reading & { spectrum: number[][] }
  >(path);
  const model = data?.evaluation,
    runInfo = model?.runs[model.selected],
    score = runInfo?.test;
  async function run() {
    wait(true);
    show("");
    try {
      const result = await post(path + "/predict");
      show(result.prediction || result.reason);
    } catch (e: any) {
      show(e.message);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <h1>Research demo</h1>
      <section className="panel">
        <h2>
          <FlaskConical />
          PhysioNet / CinC 2016
        </h2>
        <p>
          Explore held-out{" "}
          <a href="https://physionet.org/content/challenge-2016/1.0.0/">
            public recordings
          </a>
          . Labels describe the dataset. The Record page and saved sessions stay
          separate from this experiment.
        </p>
        {error && <p role="alert">{error}</p>}
        {!data ? (
          "Loading catalogue…"
        ) : (
          <>
            {!model && (
              <div className="warn">
                <b>Model not configured</b>
                <p>
                  Use the research setup in README to import samples, train the
                  models and load weights.
                </p>
              </div>
            )}
            {score && (
              <div className="warn">
                <b>Experimental model · {model?.selected}</b>
                <p>
                  On {score.count} held-out recordings, the model missed{" "}
                  {score.confusion[1][0]} abnormal examples and flagged{" "}
                  {score.confusion[0][1]} normal examples as abnormal. Do not
                  use it for screening.
                </p>
                <details>
                  <summary>Evaluation details</summary>
                  <p>
                    Accuracy {(100 * score.accuracy).toFixed(1)}% · Balanced
                    accuracy {(100 * score.balanced_accuracy).toFixed(1)}% ·
                    ROC-AUC {score.auc.toFixed(3)} · Sensitivity{" "}
                    {(100 * score.sensitivity).toFixed(1)}% · Specificity{" "}
                    {(100 * score.specificity).toFixed(1)}%. Patient
                    independence is unverified. This evaluation includes
                    recordings that the demo skips for unclear cycles.
                  </p>
                  {runInfo?.eligible_test && (
                    <p>
                      Accuracy on the {runInfo.eligible_test.count} clips that
                      passed the sound quality check was{" "}
                      {(100 * runInfo.eligible_test.accuracy).toFixed(1)}%.
                    </p>
                  )}
                  {runInfo?.validation && (
                    <p>
                      Results vary by recording source. On the{" "}
                      {runInfo.validation.count} validation clips used for
                      tuning, accuracy was{" "}
                      {(100 * runInfo.validation.accuracy).toFixed(1)}% and
                      specificity was{" "}
                      {(100 * runInfo.validation.specificity).toFixed(1)}%. The
                      test set has been reused during development.
                    </p>
                  )}
                </details>
              </div>
            )}
            {model && <StudyUpload />}
            {key ? (
              <>
                <div className="actions">
                  <label>
                    Held-out sample{" "}
                    <select
                      aria-label="Held-out sample"
                      value={key}
                      disabled={busy}
                      onChange={(e) => {
                        choose(e.target.value);
                        show("");
                      }}
                    >
                      {data.samples.map((k) => (
                        <option key={k}>{k}</option>
                      ))}
                    </select>
                  </label>
                  <button
                    onClick={run}
                    disabled={!item?.sqi || !item.bpm || !model || busy}
                  >
                    {busy ? "Running model…" : "Run model"}
                  </button>
                </div>
                {item ? (
                  <div className="metrics">
                    <div>
                      Dataset reference<strong>{item.reference}</strong>
                    </div>
                    <div>
                      Model prediction
                      <strong aria-live="polite">
                        {prediction ||
                          (!item.sqi || !item.bpm
                            ? "Skipped · quality check"
                            : "Not run")}
                      </strong>
                    </div>
                  </div>
                ) : (
                  issue || "Loading recording…"
                )}
              </>
            ) : (
              <p>Run the dataset import to list held-out examples.</p>
            )}
          </>
        )}
      </section>
      {item && (
        <>
          <Result item={item} src={root + path + "/audio"} />
          <Spectrum bins={item.spectrum} duration={item.duration} />
        </>
      )}
    </>
  );
}
