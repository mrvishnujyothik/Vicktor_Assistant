import { useEffect, useRef } from "react";
import type { Meter } from "../lib/useAssistant";
import type { AssistantState, Persona } from "../lib/types";

const COLORS: Record<Persona, [number, number, number]> = {
  vicktor: [54, 224, 200],
  doom: [123, 216, 143],
};

/** Live voice orb + rolling waveform. Reads the meter ref every frame, so React never re-renders at audio rate. */
export function Orb({ meter, state, persona, offline }: { meter: React.MutableRefObject<Meter>; state: AssistantState; persona: Persona; offline: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const stateRef = useRef(state);
  const personaRef = useRef(persona);
  const offlineRef = useRef(offline);
  offlineRef.current = offline;
  stateRef.current = state;
  personaRef.current = persona;

  useEffect(() => {
    const cv = ref.current!;
    const ctx = cv.getContext("2d")!;
    let raf = 0;
    let t = 0;
    let smooth = 0;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const fit = () => {
      const r = cv.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      cv.width = Math.round(r.width * dpr);
      cv.height = Math.round(r.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(cv);

    const draw = () => {
      const w = cv.clientWidth, h = cv.clientHeight;
      const st = stateRef.current;
      const [r, g, b] = offlineRef.current ? ([120, 128, 140] as [number, number, number]) : COLORS[personaRef.current];
      t += 0.016;
      const raw = meter.current.level;
      // the orb breathes by itself when speaking/thinking (the mic is muted or irrelevant then)
      const synthetic = st === "speaking" ? 0.35 + 0.25 * Math.sin(t * 7) * Math.sin(t * 2.3) : st === "thinking" ? 0.12 + 0.06 * Math.sin(t * 3) : 0;
      const target = offlineRef.current || st === "muted" || st === "starting" ? 0 : Math.max(raw, synthetic);
      smooth += (target - smooth) * 0.18;

      ctx.clearRect(0, 0, w, h);
      const cx = w / 2, cy = h * 0.42;
      const base = Math.min(w, h * 0.8) * 0.2;
      const rad = base * (1 + smooth * 0.55) * (reduce ? 1 : 1 + 0.02 * Math.sin(t * 1.6));

      const glow = ctx.createRadialGradient(cx, cy, rad * 0.2, cx, cy, rad * 3.2);
      glow.addColorStop(0, `rgba(${r},${g},${b},${0.28 + smooth * 0.3})`);
      glow.addColorStop(1, `rgba(${r},${g},${b},0)`);
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);

      for (let i = 0; i < 3; i++) {                         // wobbling rings
        ctx.beginPath();
        for (let a = 0; a <= 64; a++) {
          const ang = (a / 64) * Math.PI * 2;
          const wob = reduce ? 0 : Math.sin(ang * (3 + i) + t * (1.2 + i * 0.5)) * smooth * 9;
          const rr = rad * (1 + i * 0.16) + wob;
          const x = cx + Math.cos(ang) * rr, y = cy + Math.sin(ang) * rr;
          a === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.strokeStyle = `rgba(${r},${g},${b},${0.5 - i * 0.14})`;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      const core = ctx.createRadialGradient(cx - rad * 0.3, cy - rad * 0.3, rad * 0.1, cx, cy, rad);
      core.addColorStop(0, `rgba(${Math.min(255, r + 90)},${Math.min(255, g + 90)},${Math.min(255, b + 90)},0.95)`);
      core.addColorStop(1, `rgba(${r},${g},${b},0.55)`);
      ctx.fillStyle = core;
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.fill();

      // rolling waveform strip
      const bars = meter.current.bars, n = bars.length;
      const baseY = h - 34, bw = w / n;
      for (let i = 0; i < n; i++) {
        const v = Math.min(1, bars[i]);
        const bh = 2 + v * 40;
        ctx.fillStyle = `rgba(${r},${g},${b},${0.25 + v * 0.65})`;
        ctx.fillRect(i * bw + 1, baseY - bh / 2, Math.max(1, bw - 2), bh);
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, [meter]);

  return <canvas ref={ref} className="orb" role="img" aria-label={offline ? "Voice activity: offline" : `Voice activity: ${state}`} />;
}
