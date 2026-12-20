import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { api, type Result } from "./lib/api";
import { useAssistant } from "./lib/useAssistant";
import type { AssistantState, Persona } from "./lib/types";
import { Orb } from "./components/OrbGL";
import { Conversation } from "./components/Conversation";
import { Approval } from "./components/Approval";
import { Panels } from "./components/Panels";

/** Short, calm status words. Vicktor is personal and warm; Doom is terse and exact. */
const LABEL: Record<Persona, Record<AssistantState, string>> = {
  vicktor: { starting: "One moment", standby: "Ready when you are", listening: "I’m listening", thinking: "Let me think", speaking: "Speaking", muted: "Microphone off" },
  doom: { starting: "Initialising", standby: "Awaiting input", listening: "Listening", thinking: "Processing", speaking: "Responding", muted: "Microphone off" },
};
const OFFLINE_LABEL: Record<Persona, string> = { vicktor: "Not connected", doom: "Connection lost" };
const HINT: Record<AssistantState, string> = {
  starting: "Loading voices and models.",
  standby: "Say “Hello Vicktor” or “Hello Doom”. Everything else is ignored.",
  listening: "Talk normally. Say “stop” to silence me.",
  thinking: "Working on your request.",
  speaking: "Talk over me to interrupt.",
  muted: "The microphone is off. Typing still works.",
};
const MAX_TEXT = 600;                                   // the server refuses anything longer, so say so instead of cutting it
type Theme = "auto" | "light" | "dark";
const NEXT_THEME: Record<Theme, Theme> = { auto: "light", light: "dark", dark: "auto" };
const THEME_ICON: Record<Theme, string> = { auto: "◐", light: "☀", dark: "☾" };
const SHORTCUTS: Array<[string, string]> = [
  ["M", "Mute / unmute the microphone"], ["Esc", "Emergency stop (inside the command box: clear it, then leave it)"],
  ["Shift + Esc", "Emergency stop, even while typing"], ["/", "Focus the command box"], ["?", "Show this list"],
];
const hhmm = (ts: number) => new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

interface Toast { id: number; text: string; bad: boolean }
let toastId = 1;

export function App() {
  const { view, meter, retry } = useAssistant();
  const [text, setText] = useState("");
  const [showIgnored, setShowIgnored] = useState(() => localStorage.getItem("show-ignored") === "1");
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [help, setHelp] = useState(false);
  const [stuck, setStuck] = useState(false);
  const [details, setDetails] = useState(false);
  const [theme, setTheme] = useState<Theme>(() => (["light", "dark"].includes(localStorage.getItem("theme") || "") ? (localStorage.getItem("theme") as Theme) : "auto"));
  const [systemDark, setSystemDark] = useState(() => window.matchMedia("(prefers-color-scheme: dark)").matches);
  const input = useRef<HTMLInputElement>(null);
  const doom = view.persona === "doom";
  const name = doom ? "Doom" : "Vicktor";
  const offline = !view.connected;

  const toast = useCallback((t: string, bad = false) => {
    const id = toastId++;
    setToasts((x) => [...x.slice(-3), { id, text: t, bad }]);
    window.setTimeout(() => setToasts((x) => x.filter((y) => y.id !== id)), bad ? 6000 : 3000);
  }, []);

  /** Run a control. If it did not reach the assistant, say so loudly (a silent Stop button is dangerous). */
  const act = useCallback(async (what: string, fn: () => Promise<Result>) => {
    const r = await fn();
    if (r.ok) return true;
    toast(r.status === 401 ? `${what}: not delivered — session expired. Open the link from your terminal.`
      : r.status === 0 ? `${what}: not delivered — not connected.` : `${what}: not delivered (error ${r.status}).`, true);
    return false;
  }, [toast]);

  const dark = theme === "auto" ? systemDark : theme === "dark";
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const on = () => setSystemDark(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  useEffect(() => {                                       // brand + theme are two attributes on <html>; every colour in styles.css derives from them
    const el = document.documentElement;
    el.dataset.persona = view.persona;
    el.dataset.theme = dark ? "dark" : "light";
  }, [view.persona, dark]);
  useEffect(() => { localStorage.setItem("theme", theme); }, [theme]);
  useEffect(() => { document.title = `${name} Console`; }, [name]);
  useEffect(() => { localStorage.setItem("show-ignored", showIgnored ? "1" : "0"); }, [showIgnored]);

  // "Starting…" that never ends: after 20 s say what to check.
  useEffect(() => {
    setStuck(false);
    if (!view.connected || view.state !== "starting") return;
    const id = window.setTimeout(() => setStuck(true), 20000);
    return () => window.clearTimeout(id);
  }, [view.connected, view.state]);

  const stop = useCallback(() => act("Emergency stop", api.stop), [act]);
  const mute = useCallback(() => act(view.muted ? "Unmute" : "Mute", () => api.mute(!view.muted)), [act, view.muted]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = document.activeElement;
      const typing = el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement;
      if (e.key === "Escape") {
        if (help) { setHelp(false); return; }
        if (details) { setDetails(false); return; }
        if (typing && !e.shiftKey) {                  // in the box: Esc clears it, then leaves it. It never stops the assistant.
          if (text) setText(""); else (el as HTMLElement).blur();
          return;
        }
        stop();
      } else if (!typing && !e.metaKey && !e.ctrlKey && !e.altKey) {
        if (e.key === "m" || e.key === "M") mute();
        else if (e.key === "/") { e.preventDefault(); input.current?.focus(); }
        else if (e.key === "?") setHelp((h) => !h);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [stop, mute, text, help, details]);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const t = text.trim();
    if (!t || t.length > MAX_TEXT) return;
    setText("");                                          // clear at once so a quick second message is not wiped by the first one's reply
    if (!(await act("Command", () => api.say(t)))) setText((cur) => cur || t);      // not delivered: give it back (unless you already typed something new)
  };
  const ignoredCount = view.entries.filter((e) => e.kind === "user" && e.ignored).length;
  const noMic = view.connected && view.audio && view.audio.input === null;
  const noSpk = view.connected && view.audio && view.audio.output === null;
  const banner = view.authFailed
    ? { bad: true, text: "Session expired — open the link from your terminal.", retry: false }
    : offline
      ? { bad: true, text: view.serverUp === false ? "The assistant isn’t running (or is restarting)." : "Reconnecting to the assistant…", retry: true }
      : noMic ? { bad: true, text: "No microphone available — I can't hear you. Connect one, or pick another input in the Audio card.", retry: false }
      : noSpk ? { bad: false, text: "No speaker available — my answers appear here as text (and as macOS notifications).", retry: false }
      : stuck ? { bad: false, text: "Still starting after 20 s. Check the terminal for errors (a voice or model may be failing to load).", retry: true } : null;

  const shown: AssistantState = view.muted && view.state !== "starting" ? "muted" : view.state;      // a muted mic is never "listening"
  return (
    <div className={`app${offline ? " offline" : ""}`} data-persona={view.persona}>
      <header>
        <div className="brand"><span className="dot" />{name} <small>console</small></div>
        <div className="seg" role="tablist" aria-label="Voice">
          <button role="tab" aria-selected={!doom} className={!doom ? "on" : ""} onClick={() => act("Switch voice", () => api.persona("vicktor"))} title="Vicktor: calm, quick, Jarvis-style assistant">Vicktor</button>
          <button role="tab" aria-selected={doom} className={doom ? "on" : ""} onClick={() => act("Switch voice", () => api.persona("doom"))} title="Doom: deeper, more thorough assistant for analysis and security">Doom</button>
        </div>
        <div className="hdr-right">
          {view.muted && <span className="conn bad">Mic muted</span>}
          <button className="iconbtn" onClick={() => setTheme(NEXT_THEME[theme])} aria-label={`Theme: ${theme}. Switch to ${NEXT_THEME[theme]}`} title={`Theme: ${theme} (click to change)`}>{THEME_ICON[theme]}</button>
          <button className="iconbtn" onClick={() => setDetails(true)} aria-label="Open details" aria-expanded={details} title="System details: audio, identity, tasks, this Mac">Details</button>
          <button className="iconbtn" onClick={() => setHelp(true)} aria-label="Keyboard shortcuts" title="Keyboard shortcuts (?)">?</button>
          <div className={`conn ${view.connected ? "ok" : "bad"}`} title={view.lastConnected ? `Last connected ${hhmm(view.lastConnected)}` : undefined}>
            {view.connected ? "Connected" : view.authFailed ? "Not authorised" : `Offline${view.lastConnected ? ` · last connected ${hhmm(view.lastConnected)}` : ""}`}
          </div>
        </div>
      </header>

      {banner && (
        <div className={`banner ${banner.bad ? "bad" : "warn"}`} role="alert">
          <span>{banner.text}</span>
          {banner.retry && <button className="btn ghost" onClick={retry}>Retry now</button>}
        </div>
      )}

      <main>
        <section className="stage">
          <Orb meter={meter} state={shown} persona={view.persona} offline={offline} dark={dark} />
          <div className={`status s-${offline ? "offline" : shown}`} aria-live="polite">{offline ? OFFLINE_LABEL[view.persona] : LABEL[view.persona][shown]}</div>
          <div className="hint">{offline ? "Controls are unavailable until the connection is back." : HINT[shown]}</div>
          <div className="controls">
            <button className={`btn ${view.muted ? "warnbtn" : "ghost"}`} onClick={mute} disabled={offline} aria-label={view.muted ? "Unmute mic" : "Mute mic"}
                    aria-keyshortcuts="M" aria-pressed={view.muted} title={offline ? "Not connected" : "Shortcut: M"}>
              {view.muted ? "Unmute mic" : "Mute mic"}
            </button>
            {/* never disabled: if it cannot be delivered it says so, loudly */}
            <button className="btn danger" onClick={stop} aria-label="Emergency stop" aria-keyshortcuts="Escape" aria-describedby="estop-desc" title="Shortcut: Esc">
              Emergency stop
            </button>
            <span id="estop-desc" className="sr">Cancels speech, replies and any running task.</span>
          </div>
        </section>

        <section className="chat">
          {view.pending && <Approval key={view.pending.at} pending={view.pending} onResult={(ok) => act(ok ? "Approve" : "Deny", () => api.confirm(ok))} />}
          <div className="chat-head">
            <span className="muted small">Conversation</span>
            <label className="toggle small" htmlFor="show-ignored">
              <input id="show-ignored" type="checkbox" checked={showIgnored} onChange={(e) => setShowIgnored(e.target.checked)} aria-label="Show ignored lines" />
              Show ignored lines{ignoredCount ? ` (${ignoredCount})` : ""}
            </label>
          </div>
          <Conversation entries={view.entries} threshold={view.gate.threshold} showIgnored={showIgnored} thinking={!offline && view.state === "thinking"} persona={view.persona} />
          <form className="composer" onSubmit={submit}>
            <input ref={input} value={text} onChange={(e) => setText(e.target.value)} placeholder={`Type a command for ${name}…  ( / to focus)`}
                   aria-label="Type a command" autoComplete="off" aria-invalid={text.length > MAX_TEXT} />
            {text.length > MAX_TEXT - 120 && <span className={`count${text.length > MAX_TEXT ? " over" : ""}`} role="status">{text.length}/{MAX_TEXT}{text.length > MAX_TEXT ? " — too long, shorten it" : ""}</span>}
            <button className="btn primary" type="submit" disabled={!text.trim() || offline || text.length > MAX_TEXT} title={offline ? "Not connected" : !text.trim() ? "Type a command first" : text.length > MAX_TEXT ? `Too long (max ${MAX_TEXT})` : "Send"}>Send</button>
          </form>
        </section>

      </main>

      {details && (
        <>
          <div className="drawer-scrim" onClick={() => setDetails(false)} />
          <aside className="drawer" role="dialog" aria-label="System details">
            <div className="drawer-head"><span>Details</span><button className="iconbtn" onClick={() => setDetails(false)} aria-label="Close details">Close</button></div>
            <Panels view={view} onPick={(t) => {
              if (text.trim()) { toast("The command box isn’t empty — clear it first."); return; }
              setText(t); setDetails(false); input.current?.focus();
            }} />
          </aside>
        </>
      )}

      <footer>
        <span>{view.server ? `Server ${view.server.version} · up since ${hhmm(view.server.started * 1000)}` : "Server version unknown"}</span>
        <span>Press <kbd>?</kbd> for shortcuts</span>
      </footer>

      <div className="toasts" aria-live="assertive">
        {toasts.map((t) => <div key={t.id} className={`toast${t.bad ? " bad" : ""}`} role="status">{t.text}</div>)}
      </div>

      {help && (
        <div className="overlay" role="dialog" aria-modal="true" aria-label="Keyboard shortcuts" onClick={() => setHelp(false)}>
          <div className="sheet" onClick={(e) => e.stopPropagation()}>
            <h2>Keyboard shortcuts</h2>
            <dl>{SHORTCUTS.map(([k, v]) => (<div key={k} className="srow"><dt><kbd>{k}</kbd></dt><dd>{v}</dd></div>))}</dl>
            <button className="btn primary" onClick={() => setHelp(false)} autoFocus>Close</button>
          </div>
        </div>
      )}
    </div>
  );
}
