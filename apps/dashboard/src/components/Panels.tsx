import type { ViewState } from "../lib/types";

function Meter({ label, value }: { label: string; value: number }) {
  return (
    <div className="gauge">
      <div className="row"><span>{label}</span><span className="num">{value.toFixed(0)}%</span></div>
      <div className="track"><i style={{ width: `${Math.min(100, value)}%` }} className={value > 85 ? "hot" : ""} /></div>
    </div>
  );
}

export function Panels({ view, onPick }: { view: ViewState; onPick: (t: string) => void }) {
  const d = view.devices;
  const off = !view.connected;
  const unk = "Unknown — not connected";
  return (
    <aside className="panels">
      <section className="card">
        <h3>Audio</h3>
        <dl>
          <dt>Microphone</dt><dd>{off ? unk : d.mic ?? "—"}</dd>
          <dt>Speaker</dt><dd>{off ? unk : d.speaker ?? "—"}</dd>
          <dt title="Whether you can interrupt by speaking while it talks">Talk-over</dt><dd>{off ? unk : d.duplex ? "On — you can interrupt" : "Off — mic muted while it speaks"}</dd>
        </dl>
      </section>
      <section className="card">
        <h3>Identity</h3>
        <dl>
          <dt>Voice gate</dt><dd>{off ? unk : view.gate.enabled ? `On — ${view.gate.profile ?? "owner"} only` : "Off — any voice"}</dd>
          {!off && view.gate.enabled && view.gate.threshold !== undefined && (<><dt>Match threshold</dt><dd>{view.gate.threshold.toFixed(2)} <span className="muted small">(higher = stricter)</span></dd></>)}
          <dt>Brain</dt><dd>{off ? unk : d.brain ?? "—"}</dd>
        </dl>
      </section>
      <section className="card">
        <h3>Task</h3>
        {off ? <p className="muted">{unk}</p> : view.task ? (
          <div className={`task ${view.task.status}`}>
            <span className="tag">{view.task.status === "running" ? "RUNNING" : "DONE"}</span>
            <p>{view.task.text}</p>
          </div>
        ) : <p className="muted">No coding task running.</p>}
      </section>
      <section className="card">
        <h3>This Mac</h3>
        {off ? <p className="muted">{unk}</p> : view.system ? (<><Meter label="CPU" value={view.system.cpu} /><Meter label="Memory" value={view.system.mem} /></>) : <p className="muted">—</p>}
      </section>
      <section className="card tips">
        <h3>Try typing</h3>
        <ul>
          {["Explain how SQL injection works", "What time is it?", "Run the tests", "Switch to Doom", "Take a screenshot"].map((t) => (
            <li key={t}><button className="linkbtn" onClick={() => onPick(t)} aria-label={`Use example: ${t}`} title="Put this in the command box (when it is empty)">“{t}”</button></li>
          ))}
        </ul>
      </section>
    </aside>
  );
}
