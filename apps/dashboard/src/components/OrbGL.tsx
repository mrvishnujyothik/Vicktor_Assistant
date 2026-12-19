import { useEffect, useRef, useState } from "react";
import type { Meter } from "../lib/useAssistant";
import type { AssistantState, Persona } from "../lib/types";
import { OrbCanvas } from "./Orb";

/**
 * The assistant as a rendered object, in WebGL (no library): Vicktor is a deep-blue translucent sculpted shell with bright edge light;
 * Doom is an emerald glass sphere full of swirling light ribbons, a hot core and gold sparks. Both sit on black.
 * Everything that reacts to sound reads the real microphone meter. Speaking has no output meter, so its pulse is a cue, not a measurement.
 * If WebGL is unavailable, the previous 2D orb is shown instead.
 */
const VERT = `attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }`;

const FRAG = `
precision highp float;
uniform vec2 u_res; uniform float u_t, u_clock, u_level, u_think, u_gray, u_dim, u_persona, u_muted;

float hash(vec3 p){ p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x){
  vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
mat3 rotY(float a){ float c = cos(a), s = sin(a); return mat3(c,0.,-s, 0.,1.,0., s,0.,c); }
mat3 rotX(float a){ float c = cos(a), s = sin(a); return mat3(1.,0.,0., 0.,c,-s, 0.,s,c); }

vec3 vicktor(vec3 n, vec3 q, float z, vec2 pp, float lv){
  float fres = pow(1.0 - z, 1.55);
  float lon = atan(q.x, q.z), lat = q.y;
  float warp = 1.3 * sin(lat * 3.0 + u_t * 0.3) + 0.8 * sin(lon * 2.0 - u_t * 0.2) + 0.8 * noise(q * 2.0 + u_t * 0.07);
  float sf = fract((lon * 5.0 + warp * 1.4) / 6.2831853);                   // about five folds wrap the shell
  float petal = smoothstep(0.0, 0.06, sf) * (1.0 - smoothstep(0.04, 0.9, sf));   // each fold is lit on its leading edge and fades into the dark
  float crease = exp(-pow(sf / 0.022, 2.0));                                  // the thin bright crease where a fold turns
  float sf2 = fract((lon * 8.0 - warp * 1.5 + lat * 2.6 + 1.7) / 6.2831853);
  float crease2 = exp(-pow((sf2 - 0.5) / 0.018, 2.0));
  float haze = noise(q * 3.0 + u_t * 0.08);
  vec3 deep = vec3(0.01, 0.04, 0.95), mid = vec3(0.22, 0.38, 1.0), hi = vec3(0.8, 0.87, 1.0);
  float body = fres * (0.3 + 1.0 * petal) + 0.16 * petal * haze * (1.0 - fres);
  vec3 col = vec3(0.0, 0.003, 0.03) + deep * body * 3.4;
  col += mid * (crease * (0.3 + fres * 2.2) + crease2 * (0.1 + fres) * 0.9);
  col += hi * (crease * (0.15 + fres * fres * 1.7) + pow(fres, 2.5) * petal * 0.9);
  col *= 0.88 + 0.6 * lv;
  return col;
}

vec3 swirl(vec3 q, float k, float t){          // twist the sphere about a drifting axis: ribbons curl instead of lying flat
  vec3 ax = normalize(vec3(sin(t * 0.07) , 0.8, cos(t * 0.05)));
  float a = k * dot(q, ax) + 0.6 * sin(t * 0.2);
  float c = cos(a), s = sin(a);
  return q * c + cross(ax, q) * s + ax * dot(ax, q) * (1.0 - c);
}

vec3 doom(vec3 n, vec3 q0, float z, vec2 pp, float lv){
  vec3 q = swirl(q0, 2.2 + 0.8 * sin(u_t * 0.15), u_t);
  float rim = pow(1.0 - z, 3.0);
  float depth = 0.55 * noise(q * 2.2 + u_t * 0.07) + 0.45 * noise(q * 5.0 - u_t * 0.05);
  vec3 col = mix(vec3(0.0, 0.025, 0.02), vec3(0.0, 0.3, 0.19), pow(z, 0.8) * 0.55 + 0.45 * depth);       // deep teal glass body
  col += vec3(0.0, 0.8, 0.3) * rim * 0.8;                                                            // glass edge
  vec3 rb = vec3(0.0);
  for (int i = 0; i < 6; i++) {                                           // broad glowing ribbons
    float fi = float(i);
    vec3 ax = normalize(vec3(sin(fi * 2.399 + 0.7), cos(fi * 1.713 + 1.1), sin(fi * 3.17 + 2.3)));
    float off = 0.62 * sin(u_t * (0.17 + 0.045 * fi) + fi * 1.9);
    float dd = dot(q, ax) - off + 0.10 * (noise(q * 3.0 + fi * 7.0 + u_t * 0.12) - 0.5);
    float w = 0.018 + 0.03 * fract(fi * 0.618);
    float flow = 0.5 + 0.5 * sin(atan(dot(q, cross(ax, vec3(0.2, 1.0, 0.3))), dot(q, normalize(cross(ax, cross(ax, vec3(0.2, 1.0, 0.3)))))) * 2.0 + u_t * (0.6 + 0.15 * fi) + fi * 2.0);
    rb += vec3(0.0, 1.0, 0.3) * (exp(-dd * dd / (w * w)) * flow * (2.6 + 0.9 * u_think + 1.6 * lv) + exp(-dd * dd / (w * w * 8.0)) * 0.2 * flow);
  }
  for (int k = 0; k < 14; k++) {                                          // many fine light threads crossing in every direction
    float fk = float(k) + 11.0;
    vec3 ax = normalize(vec3(sin(fk * 2.17 + 0.3), cos(fk * 1.37 + 2.1), sin(fk * 3.71 + 0.9)));
    float off = 0.8 * sin(u_t * (0.13 + 0.03 * fract(fk * 0.37)) + fk * 2.3);
    float dd = dot(q, ax) - off + 0.045 * (noise(q * 5.5 + fk * 3.0 + u_t * 0.1) - 0.5);
    float w = 0.004 + 0.007 * fract(fk * 0.71);
    float flick = 0.55 + 0.45 * sin(dot(q, vec3(5.0, 3.0, 4.0)) * 2.0 + u_t * 0.9 + fk);
    rb += vec3(0.1, 1.0, 0.45) * exp(-dd * dd / (w * w)) * flick * (2.1 + 1.3 * lv);
  }
  col += rb;
  float dEdge = length(pp);
  col += vec3(0.1, 1.0, 0.55) * smoothstep(0.935, 0.99, dEdge) * smoothstep(1.0, 0.985, dEdge) * 1.1;   // the crisp edge of the glass
  vec3 L = normalize(vec3(-0.42, 0.14, 0.9));
  float h = pow(max(dot(n, L), 0.0), 9.0);
  float streak = exp(-abs(dot(pp, vec2(0.62, 0.78)) + 0.04) * 8.0) * exp(-abs(dot(pp, vec2(0.78, -0.62)) + 0.2) * 2.0);
  col += vec3(0.35, 1.0, 0.3) * h * 1.5 * (0.75 + 0.6 * lv) + vec3(1.0, 1.0, 0.8) * pow(max(dot(n, L), 0.0), 70.0) * 2.4 * (0.8 + 0.6 * lv);                                           // hot core, green before it turns white
  col += vec3(1.0, 1.0, 0.75) * streak * streak * 2.2 * (0.7 + 0.6 * lv);
  vec3 sq = q0 * 34.0;
  vec3 cell = floor(sq);
  float hs = hash(cell);
  vec3 fp = fract(sq) - vec3(0.5) + 0.25 * (vec3(hash(cell + 3.1), hash(cell + 7.7), hash(cell + 1.3)) - 0.5);
  float spark = step(0.972, hs) * smoothstep(0.3, 0.02, length(fp)) * (0.45 + 0.55 * sin(u_clock * 2.6 + hs * 60.0));
  col += vec3(1.0, 0.5, 0.06) * spark * (1.2 + 3.0 * streak + 1.6 * h) * 2.2;                            // round gold sparks, brightest near the core
  return col;
}

void main(){
  float m = min(u_res.x, u_res.y);
  vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / (0.5 * m);
  float px = 2.0 / m;
  float R = 0.80;
  float ang = atan(uv.y, uv.x);
  float lv = u_level;
  if (u_persona < 0.5) {
    float wob = 0.03 * sin(2.0 * ang + u_t * 0.55) + 0.026 * sin(3.0 * ang - u_t * 0.41 + 1.3) + 0.018 * sin(5.0 * ang + u_t * 0.8);
    R *= 1.0 + wob * (1.0 + 2.2 * lv) + 0.05 * lv;
  } else {
    R *= 1.0 + 0.04 * lv;
  }
  float d = length(uv) / R;
  float cover = 1.0 - smoothstep(1.0 - 1.6 * px / R, 1.0, d);
  vec3 col = vec3(0.0);
  float halo = exp(-max(d - 1.0, 0.0) * 9.0) * 0.10 * (0.5 + lv);
  if (d < 1.0) {
    float z = sqrt(max(0.0, 1.0 - d * d));
    vec2 pp = uv / R;
    vec3 n = vec3(pp, z);
    vec3 q = rotX(0.3) * rotY(u_t * 0.16) * n;
    col = u_persona < 0.5 ? vicktor(n, q, z, pp, lv) : doom(n, q, z, pp, lv);
  }
  vec3 haloCol = u_persona < 0.5 ? vec3(0.08, 0.2, 1.0) : vec3(0.1, 0.9, 0.5);
  col = col * cover + haloCol * halo * (1.0 - cover);
  col = 1.0 - exp(-col * 1.05);                                      // tone map: highlights bloom instead of clipping
  float g = dot(col, vec3(0.3, 0.55, 0.15));
  col = mix(col, vec3(g * 0.8, g * 0.85, g * 0.95), u_gray) * u_dim;
  if (u_muted > 0.5 && d < 0.96) {                                    // a muted microphone: an amber slash
    float sl = 1.0 - smoothstep(0.0, px * 2.6, abs(uv.x + uv.y) * 0.7071);
    col = mix(col, vec3(0.96, 0.62, 0.16), sl * 0.95);
  }
  float a = clamp(max(cover, halo * 2.0), 0.0, 1.0);
  gl_FragColor = vec4(col, a);
}`;

const STATE_SPEED: Record<AssistantState, number> = { starting: 0.25, standby: 0.4, listening: 0.7, thinking: 1.5, speaking: 1.0, muted: 0.15 };

export function Orb(props: { meter: React.MutableRefObject<Meter>; state: AssistantState; persona: Persona; offline: boolean; dark: boolean }) {
  const [failed, setFailed] = useState(false);
  return failed ? <OrbCanvas {...props} /> : <OrbGL {...props} onFail={() => setFailed(true)} />;
}

function OrbGL({ meter, state, persona, offline, onFail }: { meter: React.MutableRefObject<Meter>; state: AssistantState; persona: Persona; offline: boolean; dark: boolean; onFail: () => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const live = useRef({ state, persona, offline });
  live.current = { state, persona, offline };
  const failRef = useRef(onFail);
  failRef.current = onFail;                         // the effect below must not restart just because the parent re-rendered

  useEffect(() => {
    const cv = ref.current!;
    const gl = cv.getContext("webgl", { alpha: true, premultipliedAlpha: true, antialias: false, powerPreference: "high-performance" });
    if (!gl) { console.warn("Orb: WebGL is not available, using the 2D orb"); failRef.current(); return; }
    const sh = (type: number, src: string) => { const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s); if (gl.getShaderParameter(s, gl.COMPILE_STATUS)) return s; console.warn("Orb shader did not compile:", gl.getShaderInfoLog(s)); return null; };
    const vs = sh(gl.VERTEX_SHADER, VERT), fs = sh(gl.FRAGMENT_SHADER, FRAG);
    const prog = gl.createProgram()!;
    if (!vs || !fs) { failRef.current(); return; }
    gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { console.warn("Orb shader did not link:", gl.getProgramInfoLog(prog)); failRef.current(); return; }
    gl.useProgram(prog);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "p");
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    const U = (n: string) => gl.getUniformLocation(prog, n);
    const u = { res: U("u_res"), t: U("u_t"), clock: U("u_clock"), level: U("u_level"), think: U("u_think"), gray: U("u_gray"), dim: U("u_dim"), persona: U("u_persona"), muted: U("u_muted") };
    gl.clearColor(0, 0, 0, 0);

    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let raf = 0, phase = 0, clock = 0, level = 0, gray = 0, dim = 1, think = 0, last = performance.now(), scale = 1, slow = 0, frames = 0, lost = false;
    const dprMax = () => Math.min(window.devicePixelRatio || 1, window.innerWidth < 700 ? 1.5 : 2);
    const fit = () => {
      const r = cv.getBoundingClientRect();
      const k = dprMax() * scale;
      cv.width = Math.max(2, Math.round(r.width * k)); cv.height = Math.max(2, Math.round(r.height * k));
      gl.viewport(0, 0, cv.width, cv.height);
    };
    fit();
    const ro = new ResizeObserver(fit); ro.observe(cv);

    const draw = (now: number) => {
      raf = reduce ? window.setTimeout(() => draw(performance.now()), 500) as unknown as number : requestAnimationFrame(draw);
      if (document.hidden || lost) { last = now; return; }
      const dt = Math.min(0.05, (now - last) / 1000); last = now;
      const { state: st, persona: who, offline: off } = live.current;
      const quiet = off || st === "muted" || st === "starting";
      // the sphere is driven by the real mic when listening/standby, by a soft cue when speaking/thinking, and by nothing when quiet
      const cue = st === "speaking" ? 0.34 + 0.2 * Math.sin(clock * 6.4) * Math.sin(clock * 2.1) : st === "thinking" ? 0.12 + 0.06 * Math.sin(clock * 2.6) : 0;
      const raw = meter.current.level;
      const target = quiet ? 0 : Math.max(st === "speaking" || st === "thinking" ? 0 : raw, cue);
      level += (target - level) * Math.min(1, dt * 11);
      gray += ((off || st === "muted" ? 1 : 0) - gray) * Math.min(1, dt * 6);
      dim += ((off ? 0.4 : st === "muted" ? 0.5 : st === "starting" ? 0.6 : 1) - dim) * Math.min(1, dt * 6);
      think += ((st === "thinking" ? 1 : 0) - think) * Math.min(1, dt * 4);
      if (!reduce) { phase += dt * (STATE_SPEED[off ? "muted" : st] + 1.7 * level); clock += dt; }
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform2f(u.res, cv.width, cv.height);
      gl.uniform1f(u.t, phase + 3.0); gl.uniform1f(u.clock, clock);
      gl.uniform1f(u.level, Math.min(1, level)); gl.uniform1f(u.think, think);
      gl.uniform1f(u.gray, gray); gl.uniform1f(u.dim, dim);
      gl.uniform1f(u.persona, who === "doom" ? 1 : 0); gl.uniform1f(u.muted, st === "muted" && !off ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      // keep it smooth: if frames are slow for a while, render at a lower resolution
      if (dt > 0.024) slow++; else slow = Math.max(0, slow - 1);
      if (++frames > 90 && slow > 45 && scale > 0.6) { scale = scale > 0.8 ? 0.75 : 0.6; slow = 0; frames = 0; fit(); }
    };
    raf = reduce ? window.setTimeout(() => draw(performance.now()), 0) as unknown as number : requestAnimationFrame(draw);
    const onLost = (e: Event) => { e.preventDefault(); lost = true; failRef.current(); };
    cv.addEventListener("webglcontextlost", onLost);
    return () => { reduce ? clearTimeout(raf) : cancelAnimationFrame(raf); ro.disconnect(); cv.removeEventListener("webglcontextlost", onLost); };
  }, [meter]);

  const label = offline ? "disconnected" : state;
  return <canvas ref={ref} className="orb" role="img" aria-label={`Assistant presence: ${label}`} />;
}
