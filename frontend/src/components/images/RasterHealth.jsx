import React, { useEffect, useRef, useState } from "react";
import InfoNote from "../ui/InfoNote.jsx";
import { IconCheck, IconPin } from "../ui/Icons.jsx";
import { api } from "../../api/client.js";
import { crsLabel } from "../../lib/crs.js";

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

// An image with no CRS (a picture saved as .tif) placed on the map, making a
// placed copy in the library: by its centre (typed lon/lat or a pin on the map)
// and its width on the ground, or by its four edges (the drawn area fills them).
function PlaceOnMap({ imageId, size, aoi, onPlaced, onFocus }) {
  const box = bboxOf(aoi);
  const [how, setHow] = useState("centre");
  const [c, setC] = useState({ lng: "", lat: "", w: "" });
  const [edges, setEdges] = useState(() => (box ? box.map((v) => v.toFixed(6)) : ["", "", "", ""]));
  const [picking, setPicking] = useState(false);
  const [view, setView] = useState(() => window.syntraView || null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  useEffect(() => {
    const got = (e) => { setPicking(false); setC((v) => ({ ...v, lng: e.detail.lng.toFixed(6), lat: e.detail.lat.toFixed(6) })); };
    const seen = (e) => setView(e.detail);
    window.addEventListener("syntra:point-picked", got);
    window.addEventListener("syntra:view", seen);
    return () => { window.removeEventListener("syntra:point-picked", got); window.removeEventListener("syntra:view", seen); window.dispatchEvent(new Event("syntra:pick-clear")); };
  }, []);
  const num = (v) => parseFloat(String(v).replace(",", "."));
  let bounds = null;
  if (how === "edges") {
    const n = edges.map(num);
    if (n.every(Number.isFinite) && n[0] < n[2] && n[1] < n[3]) bounds = n;
  } else {
    // left empty: the map's view gives the centre and the width (zoom the map to the picture's area)
    const lng = c.lng === "" ? view?.lng : num(c.lng), lat = c.lat === "" ? view?.lat : num(c.lat);
    const w = c.w === "" ? view?.widthM : num(c.w);
    if ([lng, lat, w].every(Number.isFinite) && w > 0 && Math.abs(lat) < 85 && size?.[0] && size?.[1]) {
      const h = (w * size[1]) / size[0];
      const dLng = w / 2 / (111320 * Math.cos((lat * Math.PI) / 180)), dLat = h / 2 / 110574;
      bounds = [lng - dLng, lat - dLat, lng + dLng, lat + dLat];
    }
  }
  async function go() {
    setBusy(true); setErr(null);
    try { onPlaced?.(await api.georeference(imageId, { bounds })); } catch (e) {
      // an engine started before this feature answers 404: it needs a restart
      setErr(e.status === 404 ? "Engine out of date · close the Syntra windows and run start-local.bat" : e.detail?.message || e.detail || e.message);
    }
    setBusy(false);
  }
  const field = (k, l, hint) => (
    <input className="train-input mono" inputMode="decimal" placeholder={hint || l} aria-label={l}
           value={c[k]} onChange={(e) => setC({ ...c, [k]: e.target.value })} />
  );
  return (
    <div className="rh-place" onFocus={onFocus}>
      <div className="train-seg">
        <button type="button" className={how === "centre" ? "selected" : ""} onClick={() => setHow("centre")}>Centre</button>
        <button type="button" className={how === "edges" ? "selected" : ""} onClick={() => setHow("edges")}>Edges</button>
      </div>
      {how === "centre" ? (
        <div className="pic-centre">
          {field("lng", "Longitude", view && `${view.lng.toFixed(5)}`)}
          {field("lat", "Latitude", view && `${view.lat.toFixed(5)}`)}
          <button type="button" className={`rh-pin ${picking ? "on" : ""}`} aria-label="Pin on the map" title="Pin on the map"
                  onClick={() => { onFocus?.(); setPicking(true); window.dispatchEvent(new Event("syntra:pick-point")); }}><IconPin /></button>
          {field("w", "Width on the ground", view && `Width ${Math.round(view.widthM)}`)}
          <span className="train-dim mono">m</span>
        </div>
      ) : (
        <div className="pic-edges">
          {["West", "South", "East", "North"].map((l, i) => (
            <input key={l} className="train-input mono" inputMode="decimal" placeholder={l} aria-label={l}
                   value={edges[i]} onChange={(e) => setEdges(edges.map((v, k) => (k === i ? e.target.value : v)))} />
          ))}
          {box && <button type="button" className="link-button" onClick={() => setEdges(box.map((v) => v.toFixed(6)))}>Drawn area</button>}
        </div>
      )}
      <button type="button" className="quiet-button" disabled={!bounds || busy} onClick={go}>{busy ? "Placing…" : "Place on map"}</button>
      {err && <p className="train-error">{err}</p>}
    </div>
  );
}

export default function RasterHealth({ health, optimizing = null, imageId = null, size = null, aoi = null, onPlaced = null, georefImage = null }) {
  const [pinned, setPinned] = useState(false);
  const [hover, setHover] = useState(false);
  const ref = useRef(null);
  const picking = useRef(false);            // a pin is being placed on the map: a map click doesn't close this
  useEffect(() => {
    const on = () => { picking.current = true; };
    const off = () => { setTimeout(() => { picking.current = false; }, 0); };
    window.addEventListener("syntra:pick-point", on);
    window.addEventListener("syntra:point-picked", off);
    return () => { window.removeEventListener("syntra:pick-point", on); window.removeEventListener("syntra:point-picked", off); };
  }, []);
  useEffect(() => {
    if (!pinned) return;
    const down = (e) => { if (!picking.current && ref.current && !ref.current.contains(e.target)) setPinned(false); };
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
        <dt>CRS</dt><dd title={health.crs_name || health.crs || ""}>{health.crs ? crsLabel(health.crs) : "none"}</dd>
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
        <>
          <button type="button" className="quiet-button rh-georef" onClick={() => { setPinned(false); setHover(false); window.dispatchEvent(new CustomEvent("syntra:georef-open", { detail: georefImage })); }}>
            Georeference
          </button>
          <PlaceOnMap imageId={imageId} size={size} aoi={aoi} onPlaced={(img) => { setPinned(false); onPlaced?.(img); }} onFocus={() => setPinned(true)} />
        </>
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
