import type { ViewState } from "../lib/types";

function Meter({ label, value }: { label: string; value: number }) {
  return (
    <div className="gauge">
      <div className="row"><span>{label}</span><span className="num">{value.toFixed(0)}%</span></div>
      <div className="track"><i style={{ width: `${Math.min(100, value)}%` }} className={value > 85 ? "hot" : ""} /></div>
    </div>
  );
}

export function Panels({ view }: { view: ViewState }) {
  const d = view.devices;
  return (
    <aside className="panels">
      <section className="card">
        <h3>Audio</h3>
        <dl>
          <dt>Microphone</dt><dd>{d.mic ?? "—"}</dd>
          <dt>Speaker</dt><dd>{d.speaker ?? "—"}</dd>
          <dt>Talk-over</dt><dd>{d.duplex ? "On — you can interrupt" : "Off — mic muted while it speaks"}</dd>
        </dl>
      </section>
      <section className="card">
        <h3>Identity</h3>
        <dl>
          <dt>Voice gate</dt><dd>{view.gate.enabled ? `On — ${view.gate.profile ?? "owner"} only` : "Off — any voice"}</dd>
          <dt>Brain</dt><dd>{d.brain ?? "—"}</dd>
        </dl>
      </section>
      <section className="card">
        <h3>Task</h3>
        {view.task ? (
          <div className={`task ${view.task.status}`}>
            <span className="tag">{view.task.status === "running" ? "RUNNING" : "DONE"}</span>
            <p>{view.task.text}</p>
          </div>
        ) : <p className="muted">No coding task running.</p>}
      </section>
      <section className="card">
        <h3>This Mac</h3>
        {view.system ? (<><Meter label="CPU" value={view.system.cpu} /><Meter label="Memory" value={view.system.mem} /></>) : <p className="muted">—</p>}
      </section>
      <section className="card tips">
        <h3>Try saying</h3>
        <ul>
          <li>“Doom, explain how SQL injection works”</li>
          <li>“Vicktor, open Safari”</li>
          <li>“Ask Claude to fix the failing tests”</li>
          <li>“Switch to Doom”</li>
          <li>“Emergency stop”</li>
        </ul>
      </section>
    </aside>
  );
}
