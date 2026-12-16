import { useEffect, useRef } from "react";
import type { Entry } from "../lib/types";

const hhmm = (ts: number) => new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

export function Conversation({ entries }: { entries: Entry[] }) {
  const end = useRef<HTMLDivElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const stick = useRef(true);

  useEffect(() => {
    if (stick.current) end.current?.scrollIntoView({ block: "end" });
  }, [entries]);

  return (
    <div
      className="convo"
      ref={box}
      role="log"
      aria-live="polite"
      aria-label="Conversation"
      onScroll={(e) => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
      }}
    >
      {entries.length === 0 && (
        <div className="empty">
          <p>Say <b>“Hello Vicktor”</b> or <b>“Hello Doom”</b> to wake me, <b>“stop”</b> to silence me.</p>
          <p className="muted">Or type a command below. Everything you say and everything they answer shows up here.</p>
        </div>
      )}
      {entries.map((e) => {
        if (e.kind === "user")
          return (
            <div key={e.id} className={`msg user${e.ignored ? " ignored" : ""}`}>
              <div className="meta">
                {e.speaker ? "You" : "Unrecognised voice"} · {hhmm(e.ts)}
                {e.score > 0 && <span className="chip" title="Voice match score"> match {e.score.toFixed(2)}</span>}
                {e.ignored && <span className="chip warn">ignored</span>}
              </div>
              <div className="bubble">{e.text}</div>
            </div>
          );
        if (e.kind === "assistant")
          return (
            <div key={e.id} className={`msg bot ${e.persona}`}>
              <div className="meta">{e.persona === "doom" ? "Doom" : "Vicktor"} · {hhmm(e.ts)}</div>
              <div className="bubble">{e.text}</div>
            </div>
          );
        if (e.kind === "action")
          return (
            <div key={e.id} className="msg action">
              <div className="bubble"><span className="tag">ACTION</span> {e.label}{e.text ? ` — ${e.text}` : ""}</div>
            </div>
          );
        return (
          <div key={e.id} className={`msg note${e.warn ? " warn" : ""}`}>
            <div className="bubble">{e.text}</div>
          </div>
        );
      })}
      <div ref={end} />
    </div>
  );
}
