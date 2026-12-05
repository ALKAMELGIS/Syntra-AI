// The interface is newer than the running engine (new routes it lacks): one bar
// that says so and, when start-local.bat runs the engine, restarts it in place.
import React, { useEffect, useState } from "react";
import { API_BASE, ENGINE_API } from "../../api/client.js";
import { IconInfo } from "../ui/Icons.jsx";

const health = () => fetch(`${API_BASE}/health`).then((r) => r.json());

export default function EngineUpdate() {
  const [h, setH] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  useEffect(() => {
    const check = () => health().then(setH).catch(() => {});
    check();
    window.addEventListener("focus", check);
    return () => window.removeEventListener("focus", check);
  }, []);
  if (!h || (h.api || 0) >= ENGINE_API) return null;

  async function restart() {
    setBusy(true); setErr(null);
    try {
      const r = await fetch(`${API_BASE}/engine/restart`, { method: "POST" });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
      for (let i = 0; i < 90; i++) {
        await new Promise((ok) => setTimeout(ok, 1000));
        const n = await health().catch(() => null);
        if (n && (n.api || 0) >= ENGINE_API) { window.location.reload(); return; }
      }
      throw new Error("The engine didn't come back: look at the Syntra engine window");
    } catch (e) { setErr(e.message); setBusy(false); }
  }

  return (
    <div className="engine-update" role="status">
      <IconInfo />
      <span>{h.restart ? "The engine needs a restart for this update" : "Engine out of date · close the Syntra windows and run start-local.bat"}</span>
      {h.restart && <button type="button" className="quiet-button" disabled={busy} onClick={restart}>{busy ? "Restarting…" : "Restart engine"}</button>}
      {err && <span className="engine-update-err">{err}</span>}
    </div>
  );
}
