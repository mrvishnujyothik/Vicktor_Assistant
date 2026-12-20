const KEY = "vicktor-token";

export function getToken(): string {
  const fromUrl = new URLSearchParams(window.location.search).get("token");
  if (fromUrl) {
    localStorage.setItem(KEY, fromUrl); // the token is stable across restarts, so keep it for reloads
    window.history.replaceState({}, "", window.location.pathname); // and out of the address bar / history
    return fromUrl;
  }
  return localStorage.getItem(KEY) ?? "";
}

export interface Result {
  ok: boolean;
  status: number; // 0 = could not reach the server
}

export async function post(path: string, body?: unknown): Promise<Result> {
  try {
    const r = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Vicktor-Token": getToken() },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    return { ok: r.ok, status: r.status };
  } catch {
    return { ok: false, status: 0 };
  }
}

export async function health(): Promise<{ version: string; started: number } | null> {
  try {
    const r = await fetch("/api/health", { cache: "no-store" });
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

export const api = {
  persona: (key: "vicktor" | "doom") => post("/api/persona", { key }),
  stop: () => post("/api/stop"),
  mute: (muted: boolean) => post("/api/mute", { muted }),
  talkOver: (on: boolean) => post("/api/talkover", { on }),
  confirm: (ok: boolean) => post("/api/confirm", { ok }),
  say: (text: string) => post("/api/say", { text }),
};

export async function postJson<T = unknown>(path: string, body?: unknown): Promise<{ ok: boolean; status: number; data: T | null }> {
  try {
    const r = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Vicktor-Token": getToken() },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    return { ok: r.ok, status: r.status, data: r.ok ? ((await r.json()) as T) : null };
  } catch {
    return { ok: false, status: 0, data: null };
  }
}

export async function getJson<T = unknown>(path: string): Promise<T | null> {
  try {
    const r = await fetch(path, { headers: { "X-Vicktor-Token": getToken() }, cache: "no-store" });
    return r.ok ? ((await r.json()) as T) : null;
  } catch {
    return null;
  }
}
