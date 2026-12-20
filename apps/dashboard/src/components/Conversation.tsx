import { useEffect, useMemo, useRef, useState } from "react";
import type { Entry } from "../lib/types";
import { Markdown } from "./Markdown";

const hhmm = (ts: number) => new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const dayLabel = (ts: number) => {
  const d = new Date(ts), t = new Date();
  return d.toDateString() === t.toDateString() ? "" : d.toLocaleDateString([], { day: "numeric", month: "short" });
};

type UserEntry = Extract<Entry, { kind: "user" }>;
type Row = { kind: "entry"; e: Entry } | { kind: "group"; id: number; items: UserEntry[] };

/** Fold runs of ignored lines into one row; with showIgnored they are listed (faded) instead. */
function toRows(entries: Entry[], showIgnored: boolean): Row[] {
  const rows: Row[] = [];
  for (const e of entries) {
    const ignored = e.kind === "user" && e.ignored;
    if (!ignored) { rows.push({ kind: "entry", e }); continue; }
    if (showIgnored) { rows.push({ kind: "entry", e }); continue; }
    const last = rows[rows.length - 1];
    if (last && last.kind === "group") last.items.push(e as UserEntry);
    else rows.push({ kind: "group", id: e.id, items: [e as UserEntry] });
  }
  return rows;
}

function MatchBadge({ score, threshold, status }: { score: number; threshold?: number; status?: string }) {
  if (score <= 0) {
    const why = status === "too_short" ? ["too short to check", "Too little speech to compare with your voice, so the voice gate could not score it."]
      : status === "unchecked" ? ["not checked", "The voice gate did not check this line."] : ["no score", "No voice match score was recorded for this line."];
    return <span className="chip" title={why[1]}>{why[0]}</span>;
  }
  const th = threshold ?? 0.4;
  const tone = score >= th ? "good" : score >= th - 0.1 ? "near" : "low";
  return (
    <span className={`chip match ${tone}`} title={`Voice match ${score.toFixed(2)}. Accepted at ${th.toFixed(2)} or higher; ${(th - 0.1).toFixed(2)}–${th.toFixed(2)} is borderline.`}>
      match {score.toFixed(2)}
    </span>
  );
}

const WHY: Record<string, string> = { standby: "waiting for “Hello …”", voice: "not your voice", short: "too short to identify", unclear: "voice unclear" };

export function Conversation({ entries, threshold, showIgnored, thinking = false, persona = "vicktor" }: { entries: Entry[]; threshold?: number; showIgnored: boolean; thinking?: boolean; persona?: string }) {
  const isLast = (e: Entry) => thinking && entries[entries.length - 1]?.id === e.id;
  const end = useRef<HTMLDivElement>(null);
  const [stuck, setStuck] = useState(true);
  const [open, setOpen] = useState<Record<number, boolean>>({});
  const rows = useMemo(() => toRows(entries, showIgnored), [entries, showIgnored]);

  useEffect(() => {
    if (stuck) end.current?.scrollIntoView({ block: "end" });
  }, [rows, stuck]);

  const renderUser = (e: UserEntry) => (
    <div key={e.id} className={`msg user${e.ignored ? " ignored" : ""}`}>
      <div className="meta">
        {e.typed ? "You" : e.speaker ? "You" : "Unrecognised voice"} · {dayLabel(e.ts)} {hhmm(e.ts)}
        {e.typed ? <span className="chip">typed</span> : <MatchBadge score={e.score} threshold={threshold} status={e.status} />}
        {e.ignored && <span className="chip warn">ignored{WHY[e.reason] ? ` — ${WHY[e.reason]}` : ""}</span>}
      </div>
      <div className="bubble">{e.text}</div>
    </div>
  );

  return (
    <div className="convo-wrap">
      <div
        className="convo"
        role="log"
        aria-live="polite"
        aria-relevant="additions"
        aria-label="Conversation"
        onScroll={(ev) => {
          const el = ev.currentTarget;
          setStuck(el.scrollHeight - el.scrollTop - el.clientHeight < 80);
        }}
      >
        {entries.length === 0 && (
          <div className="empty">
            <p>Say <b>“Hello Vicktor”</b> or <b>“Hello Doom”</b> to wake me, <b>“stop”</b> to silence me.</p>
            <p className="muted">Or type a command below. Everything you say and everything they answer shows up here.</p>
          </div>
        )}
        {rows.map((r) => {
          if (r.kind === "group") {
            const first = r.items[0], last = r.items[r.items.length - 1];
            const isOpen = open[r.id];
            return (
              <div key={`g${r.id}`} className="msg group" aria-live="off">
                <button className="groupbtn" onClick={() => setOpen((o) => ({ ...o, [r.id]: !o[r.id] }))} aria-expanded={!!isOpen}>
                  {isOpen ? "▾" : "▸"} {r.items.length} ignored {r.items.length === 1 ? "line" : "lines"} · {hhmm(first.ts)}{first.ts !== last.ts ? `–${hhmm(last.ts)}` : ""}
                </button>
                {isOpen && r.items.map(renderUser)}
              </div>
            );
          }
          const e = r.e;
          if (e.kind === "user") return renderUser(e);
          if (e.kind === "assistant")
            return (
              <div key={e.id} className={`msg bot ${e.persona}`}>
                <div className="meta">{e.persona === "doom" ? "Doom" : "Vicktor"} · {dayLabel(e.ts)} {hhmm(e.ts)}</div>
                <div className="bubble"><Markdown text={e.text} streaming={isLast(e)} /></div>
              </div>
            );
          if (e.kind === "action")
            return (
              <div key={e.id} className="msg action">
                {(() => {
                  const [first, ...rest] = String(e.text || "").split("\n");     // a list result (files, abilities): first line inline, the rest as a list
                  const items = rest.map((r) => r.replace(/^[-\d.)\s]+/, "").trim()).filter(Boolean);
                  return (
                    <div className="bubble">
                      <span className="tag">ACTION</span> {(e.label || "").replace(/\.+$/, "")}{first ? ` — ${first.replace(/^\.+/, "")}` : ""}
                      {items.length > 0 && <ul className="hits">{items.map((t, i) => <li key={i}>{t}</li>)}</ul>}
                    </div>
                  );
                })()}
              </div>
            );
          return (
            <div key={e.id} className={`msg note${e.warn ? " warn" : ""}`}>
              <div className="bubble">{e.text}</div>
            </div>
          );
        })}
        {thinking && entries[entries.length - 1]?.kind !== "assistant" && (
          <div className={`msg bot ${persona} pending`} aria-label="Working on a reply" role="status"><div className="typing"><i /><i /><i /></div></div>
        )}
        <div ref={end} />
      </div>
      {!stuck && (
        <button className="jump" onClick={() => { setStuck(true); end.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }}>
          ↓ Jump to latest
        </button>
      )}
    </div>
  );
}
