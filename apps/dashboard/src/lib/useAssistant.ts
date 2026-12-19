import { useEffect, useRef, useState } from "react";
import { getToken, health } from "./api";
import type { Entry, Persona, ViewState } from "./types";

export interface Meter {
  level: number; // smoothed 0..1
  bars: number[]; // rolling history for the waveform strip
}

const INITIAL: ViewState = {
  connected: false,
  authFailed: false,
  serverUp: null,
  lastConnected: null,
  server: null,
  state: "starting",
  persona: "vicktor",
  muted: false,
  devices: {},
  gate: {},
  pending: null,
  task: null,
  system: null,
  audio: null,
  conv: null,
  utterance: null,
  privacy: null,
  mode: { key: "normal", label: "Normal" },
  mood: { label: "unclear", confidence: 0, stated: false },
  metrics: null,
  brainOk: true,
  memoryCount: 0,
  entries: [],
};

let nextId = 1;
type Raw = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any

function toEntries(history: Raw[]): Entry[] {
  const out: Entry[] = [];
  for (const ev of history) apply(out, ev);
  return out;
}

/** Fold one history/live event into the conversation list. */
function apply(entries: Entry[], ev: Raw): Entry[] {
  const ts = (ev.ts ?? Date.now() / 1000) * 1000;
  switch (ev.type) {
    case "heard":
      entries.push({
        id: nextId++, kind: "user", text: String(ev.text ?? ""), ts, speaker: ev.speaker ?? null,
        score: Number(ev.score ?? 0), status: String(ev.status ?? ""), ignored: ev.accepted === false,
        reason: String(ev.reason ?? ""), typed: !!ev.typed,
      });
      break;
    case "reply": {
      const last = entries[entries.length - 1];
      const persona = (ev.persona === "doom" ? "doom" : "vicktor") as Persona;
      if (ev.partial && last && last.kind === "assistant" && ts - last.ts < 20000) {
        entries[entries.length - 1] = { ...last, text: last.text.endsWith("\n") ? `${last.text}${ev.text}` : `${last.text} ${ev.text}`, ts };
      } else {
        entries.push({ id: nextId++, kind: "assistant", text: String(ev.text ?? ""), ts, persona });
      }
      break;
    }
    case "action":
      entries.push({ id: nextId++, kind: "action", text: String(ev.result ?? ""), ts, label: String(ev.describe ?? ev.kind ?? "") });
      break;
    case "note":
      entries.push({ id: nextId++, kind: "note", text: String(ev.text ?? ""), ts, warn: ev.level === "warn" });
      break;
  }
  return entries.slice(-200);
}

export function useAssistant(): { view: ViewState; meter: React.MutableRefObject<Meter>; retry: () => void } {
  const [view, setView] = useState<ViewState>(INITIAL);
  const meter = useRef<Meter>({ level: 0, bars: new Array(96).fill(0) });
  const [nonce, setNonce] = useState(0);
  const retry = () => setNonce((n) => n + 1);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: number | undefined;
    let closed = false;
    let attempt = 0;
    setView((v) => ({ ...v, authFailed: false }));

    const connect = () => {
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${window.location.host}/ws?token=${encodeURIComponent(getToken())}`);
      ws.onopen = () => {
        attempt = 0;
        setView((v) => ({ ...v, connected: true, authFailed: false, serverUp: true, lastConnected: Date.now() }));
      };
      ws.onclose = (ev) => {
        const authFailed = ev.code === 4401 || ev.code === 4403;   // the server said no: retrying cannot help
        setView((v) => ({ ...v, connected: false, authFailed, state: "starting", lastConnected: v.connected ? Date.now() : v.lastConnected }));
        if (closed || authFailed) return;
        health().then((h) => setView((v) => ({ ...v, serverUp: !!h, server: h ?? v.server })));
        attempt += 1;
        timer = window.setTimeout(connect, Math.min(5000, 400 * attempt));
      };
      ws.onmessage = (m) => {
        const ev: Raw = JSON.parse(m.data);
        if (ev.type === "level") {
          meter.current.level = Number(ev.v ?? 0);
          return;
        }
        setView((v) => {
          switch (ev.type) {
            case "snapshot": {
              const s = ev.state ?? {};
              return {
                ...v, connected: true, state: s.state ?? v.state, persona: s.persona ?? v.persona, muted: !!s.muted,
                devices: s.devices ?? {}, gate: s.gate ?? {}, task: s.task ?? null,
                pending: s.pending ? { ...s.pending, at: Date.now() } : null, entries: toEntries(ev.history ?? []),
                mode: s.mode ?? v.mode, mood: s.mood ?? v.mood, metrics: s.metrics ?? null, brainOk: s.brain ? !!s.brain.ok : true,
                memoryCount: s.memory?.count ?? 0, audio: s.audio ?? null, conv: s.conv ?? null, utterance: s.utterance ?? null, privacy: s.privacy ?? null,
              };
            }
            case "state": return { ...v, state: ev.value };
            case "persona": return { ...v, persona: ev.value };
            case "muted": return { ...v, muted: !!ev.value };
            case "devices": return { ...v, devices: ev.value ?? {} };
            case "gate": return { ...v, gate: ev.value ?? {} };
            case "pending": return { ...v, pending: ev.value ? { ...ev.value, at: Date.now() } : null };
            case "task": return { ...v, task: ev.value ?? null };
            case "privacy": return { ...v, privacy: ev.value ?? null };
            case "conv": return { ...v, conv: ev.value ?? null };
            case "utterance": return { ...v, utterance: ev.value ?? null };
            case "audio": return { ...v, audio: ev.value ?? null };
            case "mode": return { ...v, mode: ev.value };
            case "mood": return { ...v, mood: ev.value };
            case "metrics": return { ...v, metrics: ev.value };
            case "brain": return { ...v, brainOk: !!ev.value?.ok };
            case "memory": return { ...v, memoryCount: ev.value?.count ?? 0 };
            case "system": return { ...v, system: { cpu: ev.cpu, mem: ev.mem } };
            default: return { ...v, entries: apply([...v.entries], ev) };
          }
        });
      };
    };
    connect();
    health().then((h) => h && setView((v) => ({ ...v, server: h, serverUp: true })));

    // sample the level into the waveform history at a steady rate
    const sampler = window.setInterval(() => {
      const m = meter.current;
      m.bars.push(m.level);
      m.bars.shift();
      m.level *= 0.82; // decay if no new frames arrive
    }, 50);

    return () => {
      closed = true;
      window.clearTimeout(timer);
      window.clearInterval(sampler);
      ws?.close();
    };
  }, [nonce]);

  return { view, meter, retry };
}
