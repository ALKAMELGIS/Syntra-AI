// Source image > Basemap: draw an area, pick what to find, Run. The imagery comes
// from the organisation's service (SYNTRA_IMAGERY_URL on the engine) or one pasted
// here, at the finest zoom that fits; then the model runs on it.
import React, { useEffect, useMemo, useState } from "react";
import { api } from "../../api/client.js";
import { IconPlay, IconRectangle } from "../ui/Icons.jsx";
import { fmtAreaKm2 } from "../../lib/prefs.js";

const URL_KEY = "syntra_basemap_url";

function bboxOf(aoi) {
  const pts = [];
  const walk = (c) => (typeof c[0] === "number" ? pts.push(c) : c.forEach(walk));
  walk(aoi?.geometry?.coordinates || aoi?.features?.[0]?.geometry?.coordinates || []);
  if (!pts.length) return null;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

function km2(b) {
  const k = 111.32 * Math.cos((((b[1] + b[3]) / 2) * Math.PI) / 180);
  return (b[2] - b[0]) * k * (b[3] - b[1]) * 111.32;
}

export default function BasemapDetect({ aoi, models, onImage, onRun }) {
  const [srcs, setSrcs] = useState(null);
  const [url, setUrlState] = useState(() => { try { return localStorage.getItem(URL_KEY) || ""; } catch { return ""; } });
  const [editUrl, setEditUrl] = useState(false);
  const [model, setModel] = useState(null);
  const [busy, setBusy] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => { api.basemapSources().then(setSrcs).catch((e) => setErr(e.message)); }, []);
  const setUrl = (v) => { setUrlState(v); try { localStorage.setItem(URL_KEY, v); } catch { /* private mode */ } };

  const runnable = (models || []).filter((m) => m.status === "ready" || m.status === "validation");
  useEffect(() => {
    if (model && runnable.some((m) => m.model_id === model)) return;
    const palm = runnable.find((m) => /palm/i.test(`${m.model_id} ${m.name}`));
    setModel((palm || runnable[0])?.model_id || null);
  }, [models]);

  const box = useMemo(() => bboxOf(aoi), [aoi]);
  const org = srcs?.sources.find((s) => s.id === "org");
  const useUrl = !org || editUrl;
  const ready = box && model && (org && !editUrl ? true : url.trim());

  async function run() {
    setErr(null); setBusy("Getting the imagery…");
    try {
      const img = await api.fromBasemap(useUrl ? { source: "custom", url, bbox: box } : { source: "org", bbox: box });
      onImage(img);
      setBusy("Detecting…");
      await onRun([img], [model]);
    } catch (e) { setErr(e.detail?.message || e.detail || e.message); }
    setBusy(null);
  }

  return (
    <div className="bm-detect">
      <div className="bm-row">
        <button type="button" className="quiet-button bm-draw" onClick={() => window.dispatchEvent(new CustomEvent("syntra:draw", { detail: "rect" }))}>
          <IconRectangle /> {box ? "Redraw area" : "Draw area"}
        </button>
        {box && <span className="mono train-dim">{fmtAreaKm2(km2(box), 2)}</span>}
      </div>
      <label className="bm-field"><span>Find</span>
        <select className="train-select" value={model || ""} onChange={(e) => setModel(e.target.value)}>
          {!runnable.length && <option value="">No model ready</option>}
          {runnable.map((m) => <option key={m.model_id} value={m.model_id}>{m.name}</option>)}
        </select>
      </label>
      <div className="bm-field"><span>Imagery</span>
        {useUrl ? (
          <input className="train-input mono" value={url} onChange={(e) => setUrl(e.target.value)} spellCheck={false}
                 placeholder="https://…/MapServer" aria-label="Imagery service" />
        ) : (
          <span className="bm-src">{org.label}
            <button type="button" className="link-button" onClick={() => setEditUrl(true)}>Change</button>
          </span>
        )}
      </div>
      {!runnable.some((m) => /palm/i.test(`${m.model_id} ${m.name}`)) && <p className="bm-note">Date palms: Install it in the list below</p>}
      <button type="button" className="run-button" disabled={!ready || Boolean(busy)} onClick={run}>
        {busy || <><IconPlay /> Run</>}
      </button>
      {err && <p className="train-error">{err}</p>}
    </div>
  );
}
