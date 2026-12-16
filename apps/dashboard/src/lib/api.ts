const KEY = "vicktor-token";

export function getToken(): string {
  const fromUrl = new URLSearchParams(window.location.search).get("token");
  if (fromUrl) {
    sessionStorage.setItem(KEY, fromUrl);
    // keep the secret out of the address bar / history once captured
    window.history.replaceState({}, "", window.location.pathname);
    return fromUrl;
  }
  return sessionStorage.getItem(KEY) ?? "";
}

export async function post(path: string, body?: unknown): Promise<boolean> {
  try {
    const r = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Vicktor-Token": getToken() },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    return r.ok;
  } catch {
    return false;
  }
}

export const api = {
  persona: (key: "vicktor" | "doom") => post("/api/persona", { key }),
  stop: () => post("/api/stop"),
  mute: (muted: boolean) => post("/api/mute", { muted }),
  confirm: (ok: boolean) => post("/api/confirm", { ok }),
  say: (text: string) => post("/api/say", { text }),
};
