import { useEffect, useRef } from "react";
import type { Meter } from "../lib/useAssistant";
import type { AssistantState, Persona } from "../lib/types";

type RGB = [number, number, number];
interface Palette { core: RGB; mid: RGB; soft: RGB }

/** Brand lights. Vicktor is blue, Doom is emerald; both come from the design tokens in styles.css. */
const PALETTE: Record<Persona, Palette> = {
  vicktor: { core: [37, 99, 235], mid: [59, 130, 246], soft: [191, 219, 254] },
  doom: { core: [22, 163, 74], mid: [16, 185, 129], soft: [187, 247, 208] },
};
const GREY: Palette = { core: [88, 98, 114], mid: [120, 130, 146], soft: [186, 194, 206] };
const rgba = (c: RGB, a: number) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const N_PARTICLES = 26;

/**
 * The assistant's presence. Everything that reacts to sound reads the real microphone meter; nothing pretends to listen.
 *  standby   slow breathing                          listening  sphere + ripples follow the live mic level
 *  thinking  two arcs orbit the sphere               speaking   a gentle pulse (there is no output meter, so this one is a cue, not a measurement)
 *  muted     greyed, slashed                         offline    greyed, dashed ring (the connection is gone)
 * Vicktor is smooth (soft ripples); Doom is precise (a segmented ring), so they are not one design in two colours.
 */
export function OrbCanvas({ meter, state, persona, offline, dark }: { meter: React.MutableRefObject<Meter>; state: AssistantState; persona: Persona; offline: boolean; dark: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const live = useRef({ state, persona, offline, dark });
  live.current = { state, persona, offline, dark };

  useEffect(() => {
    const cv = ref.current!;
    const ctx = cv.getContext("2d")!;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let raf = 0, t = 0, level = 0, glowK = 0.5, spin = 0, last = performance.now();
    const ripples: { born: number }[] = [];
    let lastRipple = -9;
    const parts = Array.from({ length: N_PARTICLES }, (_, i) => ({ a: (i / N_PARTICLES) * Math.PI * 2, r: 1.35 + ((i * 37) % 17) / 17 * 0.9, s: 0.12 + ((i * 53) % 11) / 11 * 0.18, z: 0.5 + ((i * 29) % 7) / 7 }));

    const fit = () => {
      const r = cv.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    fit();
    const ro = new ResizeObserver(fit); ro.observe(cv);

    const draw = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000); last = now; t += dt;
      const { state: st, persona: who, offline: off, dark: isDark } = live.current;
      const w = cv.clientWidth, h = cv.clientHeight;
      const quiet = off || st === "muted" || st === "starting";
      const pal = off || st === "muted" ? GREY : PALETTE[who];
      const doom = who === "doom";

      // how strongly the sphere is driven: real mic when listening/standby, a soft cue when thinking/speaking, nothing when quiet
      const raw = meter.current.level;
      const cue = st === "speaking" ? 0.34 + 0.2 * Math.sin(t * 6.4) * Math.sin(t * 2.1) : st === "thinking" ? 0.1 + 0.05 * Math.sin(t * 2.6) : 0;
      const target = quiet ? 0 : Math.max(st === "speaking" || st === "thinking" ? 0 : raw, cue);
      level += (target - level) * Math.min(1, dt * 11);
      const glowTarget = off ? 0.12 : st === "muted" ? 0.15 : st === "standby" ? 0.42 : st === "starting" ? 0.3 : 0.62;
      glowK += (glowTarget - glowK) * Math.min(1, dt * 3);
      spin += dt * (st === "thinking" ? 2.2 : 0.35);

      ctx.clearRect(0, 0, w, h);
      const cx = w / 2, cy = h * 0.47, R = Math.min(w * 0.3, h * 0.34);
      const breathe = reduce ? 1 : 1 + 0.018 * Math.sin(t * (st === "standby" ? 1.1 : 1.8));
      const rad = R * breathe * (1 + level * 0.16);

      // 1. ambient light on the "floor" behind the sphere
      const haloR = Math.min(rad * 3.1, Math.min(cx, w - cx, cy, h - cy) * 0.98);       // fade to nothing before the canvas edge, so no box shows
      const halo = ctx.createRadialGradient(cx, cy, rad * 0.4, cx, cy, haloR);
      halo.addColorStop(0, rgba(pal.mid, (isDark ? 0.34 : 0.22) * glowK + level * 0.18));
      halo.addColorStop(0.55, rgba(pal.core, (isDark ? 0.1 : 0.06) * glowK));
      halo.addColorStop(1, rgba(pal.core, 0));
      ctx.fillStyle = halo; ctx.fillRect(0, 0, w, h);

      // 2. listening ripples: emitted by real voice energy, never on a timer
      if (!quiet && st === "listening" && level > 0.12 && t - lastRipple > 0.42 && !reduce) { ripples.push({ born: t }); lastRipple = t; }
      for (let i = ripples.length - 1; i >= 0; i--) {
        const age = (t - ripples[i].born) / 1.6;
        if (age >= 1) { ripples.splice(i, 1); continue; }
        const rr = rad * (1.05 + age * 0.9);
        ctx.strokeStyle = rgba(pal.soft, (1 - age) * (isDark ? 0.34 : 0.45)); ctx.lineWidth = 1.2;
        if (doom) { ctx.beginPath(); for (let k = 0; k < 6; k++) { const a = (k / 6) * Math.PI * 2 + Math.PI / 6; const x = cx + Math.cos(a) * rr, y = cy + Math.sin(a) * rr; k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); } ctx.closePath(); ctx.stroke(); }
        else { ctx.beginPath(); ctx.arc(cx, cy, rr, 0, Math.PI * 2); ctx.stroke(); }
      }

      // 3. fine particles on slow orbits (back half first, so the sphere can cover them)
      const drawParticles = (front: boolean) => {
        if (quiet || reduce) return;
        for (const p of parts) {
          const ang = p.a + t * p.s * (st === "thinking" ? 3 : 1), depth = Math.sin(ang);
          if ((depth > 0) !== front) continue;
          const x = cx + Math.cos(ang) * rad * p.r, y = cy + depth * rad * p.r * 0.38 + Math.sin(t * 0.6 + p.a * 3) * 2;
          ctx.fillStyle = rgba(pal.soft, (front ? 0.55 : 0.22) * p.z * (0.5 + glowK));
          ctx.beginPath(); ctx.arc(x, y, front ? 1.5 * p.z : 1.1 * p.z, 0, Math.PI * 2); ctx.fill();
        }
      };
      drawParticles(false);

      // 4. the sphere: glass body, inner light, rim, specular
      const body = ctx.createRadialGradient(cx - rad * 0.32, cy - rad * 0.38, rad * 0.05, cx, cy, rad);
      body.addColorStop(0, rgba(pal.soft, isDark ? 0.95 : 0.98));
      body.addColorStop(0.32, rgba(pal.mid, isDark ? 0.9 : 0.88));
      body.addColorStop(1, rgba(pal.core, isDark ? 0.82 : 0.9));
      ctx.save(); ctx.shadowColor = rgba(pal.mid, (isDark ? 0.55 : 0.4) * glowK + level * 0.3); ctx.shadowBlur = rad * 0.55; ctx.shadowOffsetY = rad * 0.08;
      ctx.fillStyle = body; ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.fill(); ctx.restore();
      const inner = ctx.createRadialGradient(cx + rad * 0.2, cy + rad * 0.55, rad * 0.05, cx + rad * 0.2, cy + rad * 0.55, rad * 0.95);   // light bouncing up from below
      inner.addColorStop(0, rgba(pal.soft, 0.38)); inner.addColorStop(1, rgba(pal.soft, 0));
      ctx.save(); ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.clip(); ctx.fillStyle = inner; ctx.fillRect(cx - rad, cy - rad, rad * 2, rad * 2);
      if (st === "listening" && !quiet) {                       // a thin band of light whose height follows the voice
        const bh = rad * (0.08 + level * 0.5);
        const band = ctx.createLinearGradient(0, cy - bh, 0, cy + bh); band.addColorStop(0, rgba(pal.soft, 0)); band.addColorStop(0.5, rgba(pal.soft, 0.4)); band.addColorStop(1, rgba(pal.soft, 0));
        ctx.fillStyle = band; ctx.fillRect(cx - rad, cy - bh, rad * 2, bh * 2);
      }
      ctx.restore();
      const rim = ctx.createLinearGradient(cx - rad, cy - rad, cx + rad, cy + rad); rim.addColorStop(0, "rgba(255,255,255,.7)"); rim.addColorStop(0.45, "rgba(255,255,255,.06)"); rim.addColorStop(1, rgba(pal.soft, 0.35));
      ctx.strokeStyle = rim; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(cx, cy, rad - 0.6, 0, Math.PI * 2); ctx.stroke();
      ctx.save(); ctx.translate(cx - rad * 0.3, cy - rad * 0.46); ctx.rotate(-0.55);                  // specular highlight
      const spec = ctx.createRadialGradient(0, 0, 0, 0, 0, rad * 0.46); spec.addColorStop(0, "rgba(255,255,255,.62)"); spec.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = spec; ctx.beginPath(); ctx.ellipse(0, 0, rad * 0.4, rad * 0.2, 0, 0, Math.PI * 2); ctx.fill(); ctx.restore();

      // 5. identity ring: Doom is a precise segmented ring, Vicktor a single fine circle
      const ringR = rad * 1.22;
      if (doom) {
        const seg = 48;
        for (let i = 0; i < seg; i++) {
          const a = (i / seg) * Math.PI * 2 + spin * 0.25, major = i % 4 === 0;
          const lit = !quiet && (st === "listening" ? (i / seg) < 0.15 + level * 1.4 : st === "thinking" ? ((i - spin * 8) % seg + seg) % seg < 10 : true);
          ctx.strokeStyle = rgba(pal.soft, lit ? (major ? 0.8 : 0.4) : 0.13); ctx.lineWidth = major ? 1.6 : 1;
          const r0 = ringR, r1 = ringR + (major ? 9 : 5);
          ctx.beginPath(); ctx.moveTo(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0); ctx.lineTo(cx + Math.cos(a) * r1, cy + Math.sin(a) * r1); ctx.stroke();
        }
      } else {
        ctx.strokeStyle = rgba(pal.soft, quiet ? 0.12 : 0.3); ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, ringR + 3, 0, Math.PI * 2); ctx.stroke();
        if (st === "thinking") for (let k = 0; k < 2; k++) {
          const a0 = spin * (k ? -1 : 1) + k * Math.PI; ctx.strokeStyle = rgba(pal.soft, 0.75); ctx.lineWidth = 2; ctx.lineCap = "round";
          ctx.beginPath(); ctx.arc(cx, cy, ringR + 3, a0, a0 + 0.9); ctx.stroke();
        }
      }
      drawParticles(true);

      // 6. states that need a mark: muted = slash, offline = dashed ring
      if (st === "muted" && !off) { ctx.strokeStyle = "rgba(245,165,36,.95)"; ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(cx - rad * 0.55, cy + rad * 0.55); ctx.lineTo(cx + rad * 0.55, cy - rad * 0.55); ctx.stroke(); }
      if (off) { ctx.setLineDash([3, 7]); ctx.strokeStyle = rgba(GREY.soft, 0.5); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.arc(cx, cy, ringR + 14, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]); }

      // 7. the real microphone, drawn under the sphere: smooth line for Vicktor, stepped bars for Doom
      const bars = meter.current.bars, n = bars.length, baseY = Math.min(h - 18, cy + rad * 1.95), span = Math.min(w * 0.7, 360), x0 = cx - span / 2, bw = span / n;
      if (!quiet) {
        ctx.strokeStyle = rgba(pal.mid, 0.9); ctx.fillStyle = rgba(pal.mid, 0.85); ctx.lineWidth = 1.6; ctx.lineJoin = "round";
        if (doom) for (let i = 0; i < n; i++) { const v = Math.min(1, bars[i]); const bh = 2 + v * 26; ctx.globalAlpha = 0.25 + v * 0.7; ctx.fillRect(x0 + i * bw + 1, baseY - bh / 2, Math.max(1, bw - 2.5), bh); }
        else {                                                  // a smooth mirrored envelope of the live level, not a zig-zag
          const ys = Array.from({ length: n }, (_, i) => { const a = bars[Math.max(0, i - 1)], b2 = bars[i], c = bars[Math.min(n - 1, i + 1)]; return Math.min(1, (a + 2 * b2 + c) / 4) * 15; });
          for (const sign of [-1, 1]) {
            ctx.beginPath();
            for (let i = 0; i < n; i++) { const x = x0 + i * bw, y = baseY + sign * ys[i]; if (i === 0) ctx.moveTo(x, y); else { const px = x0 + (i - 1) * bw, py = baseY + sign * ys[i - 1]; ctx.quadraticCurveTo(px, py, (px + x) / 2, (py + y) / 2); } }
            ctx.globalAlpha = 0.8; ctx.stroke();
          }
        }
        ctx.globalAlpha = 1;
      } else { ctx.strokeStyle = rgba(GREY.soft, 0.25); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, baseY); ctx.lineTo(x0 + span, baseY); ctx.stroke(); }

      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, [meter]);

  return <canvas ref={ref} className="orb" role="img" aria-label={offline ? "Assistant presence: offline" : `Assistant presence: ${state}`} />;
}
