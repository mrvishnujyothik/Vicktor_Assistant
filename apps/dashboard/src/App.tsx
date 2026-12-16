import { FormEvent, useEffect, useRef, useState } from "react";
import { api } from "./lib/api";
import { useAssistant } from "./lib/useAssistant";
import type { AssistantState } from "./lib/types";
import { Orb } from "./components/Orb";
import { Conversation } from "./components/Conversation";
import { Approval } from "./components/Approval";
import { Panels } from "./components/Panels";

const LABEL: Record<AssistantState, string> = {
  starting: "Starting…", standby: "Silent", listening: "Listening", thinking: "Thinking…", speaking: "Speaking", muted: "Microphone muted",
};
const HINT: Record<AssistantState, string> = {
  starting: "Loading voices and models.",
  standby: "Say “Hello Vicktor” or “Hello Doom”. Everything else is ignored.",
  listening: "Awake. Talk normally; say “stop” to silence me.",
  thinking: "Working on your request.",
  speaking: "Talk over me to interrupt.",
  muted: "The microphone is off. Typing still works.",
};

export function App() {
  const { view, meter } = useAssistant();
  const [text, setText] = useState("");
  const [showIgnored, setShowIgnored] = useState(() => localStorage.getItem("show-ignored") === "1");
  const input = useRef<HTMLInputElement>(null);
  const doom = view.persona === "doom";
  const name = doom ? "Doom" : "Vicktor";

  useEffect(() => { document.title = `${name} Console`; }, [name]);
  useEffect(() => { localStorage.setItem("show-ignored", showIgnored ? "1" : "0"); }, [showIgnored]);

  useEffect(() => {                         // keyboard: M mute, Esc emergency stop, / focus the box
    const onKey = (e: KeyboardEvent) => {
      const typing = document.activeElement instanceof HTMLInputElement;
      if (e.key === "Escape") { api.stop(); input.current?.blur(); }
      else if (!typing && (e.key === "m" || e.key === "M")) api.mute(!view.muted);
      else if (!typing && e.key === "/") { e.preventDefault(); input.current?.focus(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [view.muted]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const t = text.trim();
    if (!t) return;
    setText("");
    api.say(t);
  };
  const ignoredCount = view.entries.filter((e) => e.kind === "user" && e.ignored).length;

  return (
    <div className="app" data-persona={view.persona}>
      <header>
        <div className="brand"><span className="dot" />{name} <small>console</small></div>
        <div className="seg" role="tablist" aria-label="Voice">
          <button role="tab" aria-selected={!doom} className={!doom ? "on" : ""} onClick={() => api.persona("vicktor")} title="Vicktor: calm, quick, Jarvis-style assistant">Vicktor</button>
          <button role="tab" aria-selected={doom} className={doom ? "on" : ""} onClick={() => api.persona("doom")} title="Doom: deeper, more thorough assistant for analysis and security">Doom</button>
        </div>
        <div className="hdr-right">
          {view.muted && <span className="conn bad">Mic muted</span>}
          <div className={`conn ${view.connected ? "ok" : "bad"}`}>{view.connected ? "Connected" : "Reconnecting…"}</div>
        </div>
      </header>

      <main>
        <section className="stage">
          <Orb meter={meter} state={view.state} persona={view.persona} />
          <div className={`status s-${view.state}`} aria-live="polite">{LABEL[view.state]}</div>
          <div className="hint">{HINT[view.state]}</div>
          <div className="controls">
            <button className={`btn ${view.muted ? "warnbtn" : "ghost"}`} onClick={() => api.mute(!view.muted)} aria-pressed={view.muted} title="Shortcut: M">
              {view.muted ? "Unmute mic" : "Mute mic"}
            </button>
            <button className="btn danger" onClick={() => api.stop()} aria-label="Emergency stop" aria-describedby="estop-desc" title="Shortcut: Esc">
              Emergency stop
            </button>
            <span id="estop-desc" className="sr">Cancels speech, replies and any running task.</span>
          </div>
        </section>

        <section className="chat">
          {view.pending && <Approval key={view.pending.at} pending={view.pending} />}
          <div className="chat-head">
            <span className="muted small">Conversation</span>
            <label className="toggle small">
              <input type="checkbox" checked={showIgnored} onChange={(e) => setShowIgnored(e.target.checked)} />
              Show ignored lines{ignoredCount ? ` (${ignoredCount})` : ""}
            </label>
          </div>
          <Conversation entries={view.entries} threshold={view.gate.threshold} showIgnored={showIgnored} />
          <form className="composer" onSubmit={submit}>
            <input ref={input} value={text} onChange={(e) => setText(e.target.value)} placeholder={`Type a command for ${name}…  ( / to focus)`}
                   aria-label="Type a command" maxLength={600} autoComplete="off" />
            <button className="btn primary" type="submit" disabled={!text.trim() || !view.connected}>Send</button>
          </form>
        </section>

        <Panels view={view} onPick={(t) => { setText(t); input.current?.focus(); }} />
      </main>
    </div>
  );
}
