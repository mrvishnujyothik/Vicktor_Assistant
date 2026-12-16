import type { ViewState } from "../lib/types";

function Meter({ label, value }: { label: string; value: number }) {
  return (
    <div className="gauge">
      <div className="row"><span>{label}</span><span className="num">{value.toFixed(0)}%</span></div>
      <div className="track"><i style={{ width: `${Math.min(100, value)}%` }} className={value > 85 ? "hot" : ""} /></div>
    </div>
  );
}

const ms = (x?: number) => (x === undefined ? "—" : `${(x * 1000).toFixed(0)} ms`);

function LatencyCard({ view }: { view: ViewState }) {
  const m = view.metrics;
  const rows: [string, string][] = [["first_audio", "First audio (target 1.5 s)"], ["claude_first", "Claude first words"], ["stt", "Speech recognition"]];
  return (
    <section className="card">
      <h3>Latency <span className="muted small">(measured)</span></h3>
      {!m || Object.keys(m.stages).length === 0 ? <p className="muted">No samples yet — talk to it.</p> : (
        <dl>
          {rows.filter(([k]) => m.stages[k]).map(([k, label]) => (
            <><dt key={k + "l"}>{label}</dt><dd key={k}>p50 {ms(m.stages[k].p50)} · p95 {ms(m.stages[k].p95)} <span className="muted small">(n={m.stages[k].n})</span></dd></>
          ))}
          {m.within_target !== null && (<><dt>Within 1.5 s</dt><dd>{(m.within_target * 100).toFixed(0)}% of replies</dd></>)}
        </dl>
      )}
      {m && m.errors.length > 0 && <p className="small warn">Last problem: {m.errors[m.errors.length - 1].what} ({m.errors[m.errors.length - 1].t})</p>}
    </section>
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
        <h3>Mode &amp; mood</h3>
        {off ? <p className="muted">{unk}</p> : (
          <dl>
            <dt>Voice mode</dt><dd>{view.mode.label}</dd>
            <dt title="A tentative guess from your voice and words. Say how you feel and that wins; say 'stop analysing my mood' to turn it off.">Mood (estimate)</dt>
            <dd>{view.mood.label === "unclear" ? "unclear" : view.mood.stated ? `${view.mood.label} (you said)` : `maybe ${view.mood.label} (${Math.round(view.mood.confidence * 100)}%)`}</dd>
            <dt>Claude</dt><dd className={view.brainOk ? "" : "warn"}>{view.brainOk ? "Reachable" : "Unreachable — retrying when you ask"}</dd>
            <dt>Shared memory</dt><dd>{view.memoryCount} item{view.memoryCount === 1 ? "" : "s"}</dd>
          </dl>
        )}
      </section>
      {!off && <LatencyCard view={view} />}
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
          {["Explain how SQL injection works", "What time is it?", "Switch to developer mode", "Remember this idea: a voice diary app", "What do you remember about voice?", "Take a screenshot"].map((t) => (
            <li key={t}><button className="linkbtn" onClick={() => onPick(t)} aria-label={`Use example: ${t}`} title="Put this in the command box (when it is empty)">“{t}”</button></li>
          ))}
        </ul>
      </section>
    </aside>
  );
}
