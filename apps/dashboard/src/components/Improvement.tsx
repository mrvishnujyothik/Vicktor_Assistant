import { useCallback, useEffect, useState } from "react";
import { getJson, post } from "../lib/api";

interface Daie {
  enabled?: boolean;
  level?: number;
  working?: boolean;
  why_not?: string;
  kill?: { on: boolean; reason: string };
  safe_mode?: boolean;
  usage?: Record<string, { used: number; limit: number }> | null;
  backlog?: Record<string, number> | null;
  waiting_upgrade?: { branch: string; request: string; staged?: boolean } | null;
  jobs?: { name: string; last_run: number | null; last_result: string }[];
  evolution?: { time: string; kind: string; title: string }[];
  adjustments?: { id: string; key: string; old: number; new: number; status: string }[] | null;
}

const LEVEL = ["", "learns from you", "adjusts one setting, reversibly", "builds candidates in a sandbox", "deploys with your approval"];

/** Real self-improvement state only. Every value comes from /api/daie; nothing here is filled in by the page. */
export function Improvement() {
  const [d, setD] = useState<Daie | null | undefined>(undefined);
  const [msg, setMsg] = useState("");
  const load = useCallback(async () => setD(await getJson<Daie>("/api/daie")), []);
  useEffect(() => {
    void load();
    const t = window.setInterval(() => void load(), 15000);
    return () => window.clearInterval(t);
  }, [load]);

  const stop = async () => {
    const r = await post("/api/daie/stop");
    setMsg(r.ok ? "Stopped. Resuming needs scripts/daie.py release at the keyboard." : "Not delivered: couldn't reach the assistant.");
    void load();
  };

  if (d === undefined) return <section className="card"><h3>Self-improvement</h3><p className="muted">Loading…</p></section>;
  if (d === null) return <section className="card"><h3>Self-improvement</h3><p className="muted">Couldn't read its state.</p></section>;
  if (d.enabled === false) return <section className="card"><h3>Self-improvement</h3><p className="muted">Not set up in this build.</p></section>;

  const counts = d.backlog ? Object.entries(d.backlog).filter(([, n]) => n > 0).map(([s, n]) => `${n} ${s}`).join(", ") : "";
  return (
    <section className="card" aria-label="Self-improvement">
      <h3>Self-improvement</h3>
      {d.safe_mode && <p className="warn">Safe mode: the last starts failed, so nothing runs on its own.</p>}
      {d.kill?.on && <p className="warn">Stopped{d.kill.reason ? `: ${d.kill.reason}` : ""}. Resume with scripts/daie.py release.</p>}
      <dl>
        <dt>Autonomy</dt><dd>Level {d.level} — {LEVEL[d.level ?? 1]}</dd>
        <dt>Idle work</dt><dd>{d.working ? "allowed now" : `not now: ${d.why_not || "unknown"}`}</dd>
        {d.usage && <><dt>Today</dt><dd>{Object.entries(d.usage).map(([k, v]) => `${k} ${v.used}/${v.limit}`).join(" · ")}</dd></>}
        <dt>Open issues</dt><dd>{counts || "none recorded"}</dd>
        <dt>Waiting upgrade</dt><dd>{d.waiting_upgrade ? `${d.waiting_upgrade.staged ? "staged" : "held"}: ${d.waiting_upgrade.request.slice(0, 80)}` : "none"}</dd>
        {d.adjustments && d.adjustments.length > 0 && <><dt>Adjustments</dt><dd>{d.adjustments.slice(-3).map((a) => `${a.key} ${a.old}→${a.new} (${a.status})`).join("; ")}</dd></>}
      </dl>
      <h3 style={{ marginTop: 14 }}>Recent history</h3>
      {d.evolution && d.evolution.length > 0 ? (
        <ul className="plain">{d.evolution.slice().reverse().map((e, i) => <li key={i}><span className="muted small">{e.time}</span> {e.kind}: {e.title}</li>)}</ul>
      ) : <p className="muted">Nothing recorded yet. Nothing has been invented.</p>}
      {!d.kill?.on && <button className="btn" onClick={stop}>Stop all self-improvement</button>}
      {msg && <p className="muted small" role="status">{msg}</p>}
    </section>
  );
}
