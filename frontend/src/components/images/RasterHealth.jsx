import React, { useEffect, useRef, useState } from "react";
import InfoNote from "../ui/InfoNote.jsx";
import { IconCheck } from "../ui/Icons.jsx";
import { api } from "../../api/client.js";

// The raster check as one small icon in the corner of the image box, coloured
// by its result (ready / to review / error). Hovering or clicking it opens a
// small message with the facts an analyst checks before trusting a run (CRS,
// resolution, data, bands, layout) and one line per thing worth knowing.
// Data comes from the backend's check_raster().

const LEVEL_ORDER = { error: 0, warning: 1, info: 2, ok: 3 };
const SHOWN_IN_FACTS = new Set(["crs", "gsd"]);   // "ok" findings the facts already say

function fmtGsd(m) {
  if (m == null) return "—";
  return m < 1 ? `${(m * 100).toFixed(0)} cm` : `${m.toFixed(2)} m`;
}

function bboxOf(aoi) {
  const pts = [];
  const walk = (c) => (typeof c[0] === "number" ? pts.push(c) : c.forEach(walk));
  walk(aoi?.geometry?.coordinates || aoi?.features?.[0]?.geometry?.coordinates || []);
  if (!pts.length) return null;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

// An image with no CRS (a picture saved as .tif): its edges, from the drawn area
// or typed, make a placed copy in the library.
function PlaceOnMap({ imageId, aoi, onPlaced, onFocus }) {
  const box = bboxOf(aoi);
  const [edges, setEdges] = useState(() => (box ? box.map((v) => v.toFixed(6)) : ["", "", "", ""]));
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const n = edges.map((v) => parseFloat(String(v).replace(",", ".")));
  const ok = n.every(Number.isFinite) && n[0] < n[2] && n[1] < n[3];
  async function go() {
    setBusy(true); setErr(null);
    try { onPlaced?.(await api.georeference(imageId, { bounds: n })); } catch (e) { setErr(e.detail?.message || e.detail || e.message); }
    setBusy(false);
  }
  return (
    <div className="rh-place" onFocus={onFocus}>
      <div className="pic-edges">
        {["West", "South", "East", "North"].map((l, i) => (
          <input key={l} className="train-input mono" inputMode="decimal" placeholder={l} aria-label={l}
                 value={edges[i]} onChange={(e) => setEdges(edges.map((v, k) => (k === i ? e.target.value : v)))} />
        ))}
      </div>
      <div className="train-row">
        {box && <button type="button" className="link-button" onClick={() => setEdges(box.map((v) => v.toFixed(6)))}>Drawn area</button>}
        <button type="button" className="quiet-button" disabled={!ok || busy} onClick={go}>{busy ? "Placing…" : "Place on map"}</button>
      </div>
      {err && <p className="train-error">{err}</p>}
    </div>
  );
}

export default function RasterHealth({ health, optimizing = null, imageId = null, aoi = null, onPlaced = null }) {
  const [pinned, setPinned] = useState(false);
  const [hover, setHover] = useState(false);
  const ref = useRef(null);
  useEffect(() => {
    if (!pinned) return;
    const down = (e) => { if (ref.current && !ref.current.contains(e.target)) setPinned(false); };
    const key = (e) => { if (e.key === "Escape") setPinned(false); };
    document.addEventListener("mousedown", down);
    window.addEventListener("keydown", key);
    return () => { document.removeEventListener("mousedown", down); window.removeEventListener("keydown", key); };
  }, [pinned]);
  if (!health) return null;
  const findings = [...(health.findings || [])]
    .filter((f) => !(f.level === "ok" && SHOWN_IN_FACTS.has(f.code)))
    // being fixed right now: the Layout row already says so
    .filter((f) => !(optimizing?.pct != null && (f.code === "striped" || f.code === "no_overviews")))
    .sort((a, b) => LEVEL_ORDER[a.level] - LEVEL_ORDER[b.level]);
  const issues = findings.filter((f) => f.level === "error" || f.level === "warning").length;

  const level = health.status === "ok" ? "ready" : health.status === "warning" ? "warn" : "error";
  const busy = optimizing?.pct != null;
  const summary = busy ? `Optimising ${optimizing.pct}%` : issues === 0 ? "Ready" : `${issues} to review`;
  const open = pinned || hover;

  return (
    <div className="rh" ref={ref} onMouseEnter={() => setHover(true)} onMouseLeave={() => setHover(false)}
         onClick={(e) => e.stopPropagation()}>
      <button type="button" className={`rh-btn rh-${level} ${busy ? "busy" : ""}`} aria-expanded={open}
              aria-label={`Raster check: ${summary}`} onClick={() => setPinned((v) => !v)}>
        {level === "ready" ? <IconCheck /> : <span className="rh-mark">!</span>}
      </button>
      {open && (
      <div className={`rh-pop raster-health-${health.status}`} role="dialog" aria-label="Raster check">
      <div className="raster-health-head">
        <span className={`raster-health-dot dot-${level === "ready" ? "ready" : level}`} />
        <span className="raster-health-title">Raster check</span>
        <span className="raster-health-summary">{summary}</span>
      </div>

      <dl className="raster-health-facts mono">
        <dt>CRS</dt><dd title={health.crs_name || ""}>{health.crs || "none"}</dd>
        <dt>GSD</dt><dd>{fmtGsd(health.gsd_m)}</dd>
        <dt>Data</dt><dd>{health.dtype} · {health.bands} band{health.bands > 1 ? "s" : ""}</dd>
        {health.rgb_bands && health.bands > 1 && (<><dt>RGB</dt><dd>{health.rgb_bands.join(" · ")}</dd></>)}
        <dt>Layout</dt>
        {optimizing?.pct != null ? (
          <dd className="raster-health-busy" title="Rewriting as tiles with overviews, like a Cloud-Optimized GeoTIFF. You can keep working.">
            tiling · {optimizing.pct}%
          </dd>
        ) : (
          <dd>{health.tiled ? "tiled" : "stripped"}{health.overviews?.length ? ` · ${health.overviews.length} overviews` : " · no overviews"}</dd>
        )}
      </dl>

      {imageId && health.findings?.some((f) => f.code === "no_crs") && (
        <PlaceOnMap imageId={imageId} aoi={aoi} onPlaced={(img) => { setPinned(false); onPlaced?.(img); }} onFocus={() => setPinned(true)} />
      )}
      {optimizing?.failed && (
        <div className="raster-health-notes">
          <InfoNote level="warning" title="Couldn't optimise for fast reading" detail={optimizing.error} />
        </div>
      )}
      {findings.length > 0 && (
        <div className="raster-health-notes">
          {findings.map((f) => (
            <InfoNote key={f.code} level={f.level} title={f.title} detail={f.detail}
                      fix={f.level !== "ok" ? f.fix : null} />
          ))}
        </div>
      )}
    </div>
      )}
    </div>
  );
}
