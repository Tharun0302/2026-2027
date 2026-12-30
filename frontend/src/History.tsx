import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { Reading, api, average, bpm, day, ago, stamp, useLoad } from "./api";
import { Result, Trend, Report } from "./Charts";
import { Mic, ArrowRight, Trash2, CalendarDays } from "lucide-react";

export function Detail() {
  const { id } = useParams(),
    nav = useNavigate();
  const { data, error } = useLoad<Reading>("/recordings/" + id);
  const [issue, fail] = useState("");
  async function remove() {
    if (!confirm("Permanently delete this recording, notes, graph and audio?"))
      return;
    try {
      await api("/recordings/" + id, { method: "DELETE" });
      nav("/history");
    } catch (e: any) {
      fail(e.message);
    }
  }
  return data ? (
    <>
      <Link to="/history">← All sessions</Link>
      <h1>Session #{data.id}</h1>
      <Result item={data} />
      <button className="danger" onClick={remove}>
        <Trash2 />
        Delete session
      </button>
      {issue && <p role="alert">{issue}</p>}
    </>
  ) : (
    <p>{error || "Loading session…"}</p>
  );
}
export function Sessions({ dashboard = false }: { dashboard?: boolean }) {
  const { data: rows, error } = useLoad<Reading[]>("/recordings");
  const [start, from] = useState(""),
    [end, until] = useState(""),
    [quality, filter] = useState(""),
    [page, turn] = useState(0);
  const [days, range] = useState(7),
    [ids, select] = useState<number[]>([]);
  const compare = useLoad<Reading[]>(
    ids.length === 2 ? "/compare?first=" + ids[0] + "&second=" + ids[1] : "",
  );
  const latest = rows?.find((r) => r.bpm != null);
  const subset = (rows || []).filter((r) => {
    const d = day(new Date(r.created));
    return (
      (!start || d >= start) &&
      (!end || d <= end) &&
      (!quality || r.quality === quality)
    );
  });
  const params = new URLSearchParams();
  if (start) params.set("start", start);
  if (end) params.set("end", end);
  if (quality) params.set("quality", quality);
  const stats = average(subset);
  return (
    <>
      <div className="between">
        <h1>{dashboard ? "Dashboard" : "History"}</h1>
        <Link className="primary" to="/record">
          <Mic />
          Record
        </Link>
      </div>
      {!rows ? (
        <p>{error || "Loading recordings…"}</p>
      ) : !rows.length ? (
        <section className="panel empty">
          <CalendarDays size={38} />
          <h2>No recordings yet</h2>
          <p>
            Choose “Save results” after recording to see your sessions here.
          </p>
          <Link to="/record">Make a recording →</Link>
        </section>
      ) : (
        <>
          {dashboard ? (
            <>
              <section className="metrics panel">
                <div>
                  Latest usable estimate
                  <strong>{bpm(latest?.bpm ?? null)}</strong>
                  <small>{latest && stamp(latest.created)}</small>
                </div>
                <div>
                  Latest quality check
                  <strong>
                    {rows[0].quality === "usable" ? "Usable" : "Retry"}
                  </strong>
                  <small>{stamp(rows[0].created)}</small>
                </div>
                <div>
                  Saved sessions<strong>{rows.length}</strong>
                </div>
              </section>
              <section className="panel">
                <div className="between">
                  <h2>Daily averages</h2>
                  <select
                    aria-label="Trend period"
                    value={days}
                    onChange={(e) => range(+e.target.value)}
                  >
                    <option value="7">7 days</option>
                    <option value="30">30 days</option>
                  </select>
                </div>
                <Trend rows={rows} days={days} />
              </section>
            </>
          ) : (
            <section className="panel">
              <div className="actions">
                {[1, 7, 30, 0].map((n) => (
                  <button
                    className="secondary"
                    key={n}
                    onClick={() => {
                      from(n ? ago(n - 1) : "");
                      until(n ? ago(0) : "");
                      turn(0);
                    }}
                  >
                    {n === 1 ? "Today" : n ? n + " days" : "All dates"}
                  </button>
                ))}
              </div>
              <div className="filters">
                <label>
                  From
                  <input
                    type="date"
                    value={start}
                    onChange={(e) => {
                      from(e.target.value);
                      turn(0);
                    }}
                  />
                </label>
                <label>
                  Through
                  <input
                    type="date"
                    value={end}
                    onChange={(e) => {
                      until(e.target.value);
                      turn(0);
                    }}
                  />
                </label>
                <label>
                  Quality
                  <select
                    value={quality}
                    onChange={(e) => {
                      filter(e.target.value);
                      turn(0);
                    }}
                  >
                    <option value="">All</option>
                    <option value="usable">Usable</option>
                    <option value="retry">Retry</option>
                  </select>
                </label>
              </div>
              <div className="between">
                <p>
                  {subset.length} sessions · Mean {bpm(stats.mean)} (
                  {stats.count} usable)
                </p>
                {subset.length > 0 && <Report query={params.toString()} />}
              </div>
            </section>
          )}
          <section className="panel">
            <div className="between">
              <h2>{dashboard ? "Recent sessions" : "Sessions"}</h2>
              {dashboard ? (
                <Link to="/history">See all</Link>
              ) : (
                <small>Select two to compare</small>
              )}
            </div>
            {!subset.length && <p>No sessions match these filters.</p>}
            {subset.slice(page * 8, page * 8 + (dashboard ? 4 : 8)).map((r) => (
              <div className="row" key={r.id}>
                {!dashboard && (
                  <input
                    type="checkbox"
                    aria-label={"Compare session " + r.id}
                    checked={ids.includes(r.id)}
                    disabled={ids.length === 2 && !ids.includes(r.id)}
                    onChange={() =>
                      select(
                        ids.includes(r.id)
                          ? ids.filter((id) => id !== r.id)
                          : [...ids, r.id],
                      )
                    }
                  />
                )}
                <Link to={"/history/" + r.id}>
                  <span>
                    {stamp(r.created)}
                    <small>
                      #{r.id} · {r.quality}
                    </small>
                  </span>
                  <strong>{bpm(r.bpm)}</strong>
                  <ArrowRight />
                </Link>
              </div>
            ))}
            {!dashboard && subset.length > 8 && (
              <div className="between">
                <button
                  className="plain"
                  disabled={!page}
                  onClick={() => turn(page - 1)}
                >
                  Previous
                </button>
                {page + 1} / {Math.ceil(subset.length / 8)}
                <button
                  className="plain"
                  disabled={(page + 1) * 8 >= subset.length}
                  onClick={() => turn(page + 1)}
                >
                  Next
                </button>
              </div>
            )}
          </section>
          {ids.length === 2 && (
            <>
              <h2>Compare sessions</h2>
              <div className="compare">
                {compare.data?.map((r) => <Result key={r.id} item={r} />) ||
                  compare.error ||
                  "Loading comparison…"}
              </div>
            </>
          )}
        </>
      )}
    </>
  );
}
