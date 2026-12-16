import { FormEvent, useState } from "react";
import { api } from "./lib/api";
import { useAssistant } from "./lib/useAssistant";
import type { AssistantState } from "./lib/types";
import { Orb } from "./components/Orb";
import { Conversation } from "./components/Conversation";
import { Approval } from "./components/Approval";
import { Panels } from "./components/Panels";

const LABEL: Record<AssistantState, string> = {
  starting: "Starting…", standby: "Silent — say “Hello Vicktor” or “Hello Doom”", listening: "Listening", thinking: "Thinking…", speaking: "Speaking", muted: "Microphone muted",
};

export function App() {
  const { view, meter } = useAssistant();
  const [text, setText] = useState("");
  const doom = view.persona === "doom";

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const t = text.trim();
    if (!t) return;
    setText("");
    api.say(t);
  };

  return (
    <div className="app" data-persona={view.persona}>
      <header>
        <div className="brand"><span className="dot" />Vicktor <small>console</small></div>
        <div className="seg" role="tablist" aria-label="Voice">
          <button role="tab" aria-selected={!doom} className={!doom ? "on" : ""} onClick={() => api.persona("vicktor")}>Vicktor</button>
          <button role="tab" aria-selected={doom} className={doom ? "on" : ""} onClick={() => api.persona("doom")}>Doom</button>
        </div>
        <div className={`conn ${view.connected ? "ok" : "bad"}`}>{view.connected ? "Connected" : "Reconnecting…"}</div>
      </header>

      <main>
        <section className="stage">
          <Orb meter={meter} state={view.state} persona={view.persona} />
          <div className={`status s-${view.state}`} aria-live="polite">{LABEL[view.state]}</div>
          <div className="controls">
            <button className={`btn ${view.muted ? "warnbtn" : "ghost"}`} onClick={() => api.mute(!view.muted)} aria-pressed={view.muted}>
              {view.muted ? "Unmute mic" : "Mute mic"}
            </button>
            <button className="btn danger" onClick={() => api.stop()} title="Cancels speech, replies and any running task">Emergency stop</button>
          </div>
        </section>

        <section className="chat">
          {view.pending && <Approval key={view.pending.at} pending={view.pending} />}
          <Conversation entries={view.entries} />
          <form className="composer" onSubmit={submit}>
            <input value={text} onChange={(e) => setText(e.target.value)} placeholder={`Type a command for ${doom ? "Doom" : "Vicktor"}…`}
                   aria-label="Type a command" maxLength={600} autoComplete="off" />
            <button className="btn primary" type="submit" disabled={!text.trim() || !view.connected}>Send</button>
          </form>
        </section>

        <Panels view={view} />
      </main>
    </div>
  );
}
