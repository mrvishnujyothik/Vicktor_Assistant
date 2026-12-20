import { useState } from "react";
import { api, postJson } from "../lib/api";
import { Improvement } from "./Improvement";
import type { AudioEvent, AudioStatus, ViewState } from "../lib/types";

function Meter({ label, value }: { label: string; value: number }) {
  return (
    <div className="gauge">
      <div className="row"><span>{label}</span><span className="num">{value.toFixed(0)}%</span></div>
      <div className="track"><i style={{ width: `${Math.min(100, value)}%` }} className={value > 85 ? "hot" : ""} /></div>
    </div>
  );
}

const KIND: Record<string, string> = {
  fallback: "Switched speaker", output_failed: "Speaker failed", input_unavailable: "No microphone", output_unavailable: "No speaker",
  device_connected: "Connected", device_disconnected: "Disconnected", input_active: "Microphone in use", output_active: "Speaker in use",
  error: "Device error", text_fallback: "Shown as text", selection: "Selection changed", test_input: "Mic test", test_output: "Speaker test",
};
const BAD = new Set(["output_failed", "input_unavailable", "output_unavailable", "device_disconnected", "error", "text_fallback"]);
function evText(e: AudioEvent & { mode?: string; input?: string | null; output?: string | null }): string {
  if (e.kind === "selection") {
    const m = e.mode === "manual" ? "Manual" : e.mode === "preferred" ? "Preferred" : "Automatic";
    return `${m}${e.mode === "manual" ? `: mic ${e.input ?? "auto"}, speaker ${e.output ?? "auto"}` : ""}`;
  }
  const who = e.name ?? e.failed ?? "";
  const to = e.to ? ` → ${e.to}` : "";
  const res = e.ok === undefined ? "" : e.ok ? " ✓" : ` ✗${e.error ? ` (${e.error})` : ""}`;
  return `${KIND[e.kind] ?? e.kind}${who ? `: ${who}` : ""}${to}${res}`;
}

function AudioCard({ a, off, muted }: { a: AudioStatus | null; off: boolean; muted: boolean }) {
  const [busy, setBusy] = useState("");
  const [result, setResult] = useState("");
  if (off || !a) return <section className="card"><h3>Audio</h3><p className="muted">Unknown — not connected</p></section>;
  const ins = a.devices.filter((d) => d.input);
  const outs = a.devices.filter((d) => d.output);
  const choose = async (mode: string, input: string | null, output: string | null) => {
    const r = await postJson("/api/audio/select", { mode, input, output });
    setResult(r.ok ? "" : "Could not change the device.");
  };
  const test = async (kind: "input" | "output") => {
    setBusy(kind); setResult("");
    const r = await postJson<{ ok: boolean; device?: string; level_dbfs?: number; silent?: boolean; error?: string }>("/api/audio/test", { kind });
    setBusy("");
    const d = r.data;
    if (!d) { setResult("Test was not delivered."); return; }
    setResult(kind === "input"
      ? d.ok ? `Mic heard ${d.level_dbfs} dBFS${d.silent ? " — almost silence: say something while testing, or check mute/gain (speakerphones gate quiet rooms)" : ""}` : `Mic test failed: ${d.error}`
      : d.ok ? `Chime sent to ${d.device} — did you hear it?` : `Speaker test failed: ${d.error}`);
  };
  const manual = a.mode === "manual";
  return (
    <section className="card">
      <h3>Audio devices</h3>
      <dl>
        <dt>Microphone</dt><dd className={a.input ? "" : "warn"}>{a.input ? `${a.input} (${a.input_transport})` : "None — not listening"}</dd>
        <dt>Speaker</dt><dd className={a.output ? "" : "warn"}>{a.output ? `${a.output} (${a.output_transport})` : "None — answers appear as text"}</dd>
      </dl>
      <div className="audio-ctl">
        <label className="small muted" htmlFor="amode">Selection</label>
        <select id="amode" value={a.mode} onChange={(e) => choose(e.target.value, a.input, a.output)} aria-label="Audio selection mode">
          <option value="auto">Automatic — follow the Mac, fall back if lost</option>
          <option value="preferred">Preferred — my saved devices first</option>
          <option value="manual">Manual — exactly what I pick</option>
        </select>
        {manual && (<>
          <label className="small muted" htmlFor="ain">Microphone</label>
          <select id="ain" value={a.chosen.input ?? ""} onChange={(e) => choose("manual", e.target.value || null, a.chosen.output)}>
            <option value="">Automatic</option>{ins.map((d) => <option key={"i" + d.name} value={d.name}>{d.name} ({d.transport})</option>)}
          </select>
          <label className="small muted" htmlFor="aout">Speaker</label>
          <select id="aout" value={a.chosen.output ?? ""} onChange={(e) => choose("manual", a.chosen.input, e.target.value || null)}>
            <option value="">Automatic</option>{outs.map((d) => <option key={"o" + d.name} value={d.name}>{d.name} ({d.transport})</option>)}
          </select>
        </>)}
        <div className="row-btns">
          <button className="btn ghost" disabled={!!busy || muted} onClick={() => test("input")} title={muted ? "Unmute the mic to test it" : "Record 1.5 s from the active microphone"}>{busy === "input" ? "Listening…" : "Test mic"}</button>
          <button className="btn ghost" disabled={!!busy} onClick={() => test("output")} title="Play a short chime through the active speaker">{busy === "output" ? "Playing…" : "Test speaker"}</button>
        </div>
        {result && <p className="small" role="status">{result}</p>}
      </div>
      {a.events.length > 0 && (
        <details className="events">
          <summary className="small muted">Device history ({a.events.length})</summary>
          <ul>{[...a.events].reverse().map((e, i) => <li key={i} className={BAD.has(e.kind) ? "warn small" : "small"}><span className="muted">{e.t}</span> {evText(e)}</li>)}</ul>
        </details>
      )}
    </section>
  );
}

const ms = (x?: number) => (x === undefined ? "—" : `${(x * 1000).toFixed(0)} ms`);

function LatencyCard({ view }: { view: ViewState }) {
  const m = view.metrics;
  const rows: [string, string][] = [["first_audio", "First audio (target 1.5 s)"], ["claude_first", "Claude first words"], ["stt", "Speech recognition"]];
  return (
    <section className="card">
      <h3>Latency <span className="muted small">(since this start)</span></h3>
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
  if (off) {                                   // one clear card, not nine that all say the same thing
    return (
      <aside className="panels">
        <section className="card">
          <h3>Not connected</h3>
          <p className="muted">The assistant isn't reachable, so nothing below can show real values.
            {view.lastConnected ? ` Last connected ${new Date(view.lastConnected).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}.` : ""}</p>
          <p className="muted small">Start it with <code>.venv/bin/python scripts/assistant.py --open</code> or press Retry now above.</p>
        </section>
      </aside>
    );
  }
  return (
    <aside className="panels">
      <Improvement />
      <section className="card">
        <h3>Conversation</h3>
        {off || !view.conv ? <p className="muted">{off ? "Unknown — not connected" : "No conversation yet"}</p> : (
          <dl>
            <dt>State</dt><dd>{view.conv.state.toLowerCase().replace(/_/g, " ")}</dd>
            <dt>Topic</dt><dd>{view.conv.topic ?? "—"}</dd>
            {view.conv.suspended.length > 0 && (<><dt>Set aside</dt><dd>{view.conv.suspended.join("; ")}</dd></>)}
            {view.conv.decisions.length > 0 && (<><dt>Decided</dt><dd>{view.conv.decisions.slice(-2).join("; ")}</dd></>)}
          </dl>
        )}
      </section>
      <section className="card">
        <h3>Speech accuracy</h3>
        {off || !view.utterance ? <p className="muted">{off ? "Unknown — not connected" : "Nothing heard yet"}</p> : (() => {
          const u = view.utterance;
          const a = u.audio;
          return (
            <dl>
              <dt>Utterance</dt><dd>{u.id} · {u.outcome}{u.reason ? ` (${u.reason})` : ""}</dd>
              {u.text ? (<><dt>Heard</dt><dd>“{u.text}”</dd></>) : null}
              {a && (<><dt>Audio</dt><dd>{a.seconds}s · {a.rms_dbfs} dBFS · peak {a.peak}{a.clipped > 0 ? ` · clipped ${(a.clipped * 100).toFixed(1)}%` : ""}</dd></>)}
              {u.confidence !== undefined && (<><dt>Confidence</dt><dd>{Math.round(u.confidence * 100)}%{u.quality === "low" ? " — unsure, will ask" : ""}{u.models_agree === false ? " · models disagreed" : ""}</dd></>)}
              {u.stt_seconds !== undefined && (<><dt>Transcribed in</dt><dd>{u.stt_seconds}s{u.language ? ` · ${u.language}` : ""}</dd></>)}
              {u.stats && (<><dt>Since start</dt><dd>{u.stats.heard} heard · {u.stats.rejected} rejected as not speech · {u.stats.low} unsure</dd></>)}
              <dt>Dropped audio</dt><dd>{u.dropped_frames ?? 0} frames</dd>
            </dl>
          );
        })()}
      </section>
      <section className="card">
        <h3>Privacy &amp; usage</h3>
        {off || !view.privacy ? <p className="muted">Unknown — not connected</p> : (() => {
          const p = view.privacy, u = p.usage?.providers?.claude, lim = p.usage?.limits?.claude;
          return (
            <dl>
              <dt>Your voice</dt><dd className={p.audio_leaves_mac ? "warn" : ""}>{p.audio_leaves_mac ? `Cloud processing ON: ${p.cloud_audio_providers?.join(", ")}` : "Stays on this Mac"}</dd>
              <dt>Your words (text)</dt><dd>{p.text_to ? `Sent to ${p.text_to}` : "Not sent anywhere"}</dd>
              <dt title="Counted since midnight. The self-review in chat covers the last 24 hours, so the two can differ.">Claude today</dt><dd>{Number(u?.requests ?? 0)} request{Number(u?.requests ?? 0) === 1 ? "" : "s"}{lim ? ` of ${lim}` : " (no limit set)"}</dd>
            </dl>
          );
        })()}
      </section>
      <AudioCard a={view.audio} off={off} muted={view.muted} />
      <section className="card">
        <h3>Talk-over</h3>
        <dl><dt>Interrupting</dt><dd>{off ? unk : d.duplex === undefined ? "Unknown" : d.duplex ? "On" : "Off"}</dd></dl>
        {!off && d.duplex !== undefined && (
          <button className="btn" onClick={() => { void api.talkOver(!d.duplex); }}>{d.duplex ? "Turn off" : "Turn on"}</button>
        )}
        <p className="muted small">On: speak over a reply to interrupt it. Off: the mic pauses while it speaks, so a separate speaker doesn't echo into it.</p>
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
