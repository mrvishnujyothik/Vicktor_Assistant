import { useEffect, useState } from "react";
import type { Pending } from "../lib/types";

/** Spoken-confirmation request mirrored on screen, so you can also approve with one click. */
export function Approval({ pending, onResult }: { pending: Pending; onResult: (ok: boolean) => void }) {
  const [left, setLeft] = useState(pending.expires);
  useEffect(() => {
    const tick = () => setLeft(Math.max(0, Math.ceil(pending.expires - (Date.now() - pending.at) / 1000)));
    tick();
    const id = window.setInterval(tick, 250);
    return () => window.clearInterval(id);
  }, [pending]);

  return (
    <div className="approval" role="alertdialog" aria-label="Approval needed">
      <div>
        <div className="approval-title">Approval needed <span className="chip">{left}s</span></div>
        <div className="approval-text">{pending.describe}</div>
        <div className="muted small">Say “yes” or “no”, or use the buttons.</div>
      </div>
      <div className="approval-actions">
        <button className="btn ghost" onClick={() => onResult(false)}>Deny</button>
        <button className="btn primary" onClick={() => onResult(true)}>Approve</button>
      </div>
      <div className="approval-bar"><i style={{ width: `${(left / pending.expires) * 100}%` }} /></div>
    </div>
  );
}
