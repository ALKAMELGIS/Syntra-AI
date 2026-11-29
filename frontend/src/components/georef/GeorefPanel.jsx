// Georeference (as in ArcGIS Pro): place a picture that has no coordinates.
//   Prepare    Fit to view, Move, Scale, Rotate, Flip, Centre
//   Adjust     Add points (picture, then map), Auto (matched with a georeferenced
//              library image), Import / Export points (x y X Y a line)
//   Transform  Similarity 2, 1st order 3, Projective 4, 2nd order 6 points
//   Review     each point's residual (m), RMS; Save makes a georeferenced copy
import React, { useEffect, useRef, useState } from "react";
import L from "leaflet";
import { api } from "../../api/client.js";
import {
  IconClose, IconMaximize, IconMove, IconScale, IconRotate, IconFlip, IconPin, IconCrosshair, IconWand, IconUpload, IconDownload,
} from "../ui/Icons.jsx";

const KINDS = [["similarity", "Similarity", 2], ["affine", "1st order", 3], ["projective", "Projective", 4], ["poly2", "2nd order", 6]];
const need = (k) => KINDS.find((x) => x[0] === k)?.[2] || 3;

function parsePoints(text) {
  const out = [];
  for (const line of text.split(/\r?\n/)) {
    const n = line.trim().split(/[\s,;]+/).map(Number).filter(Number.isFinite);
    if (n.length < 4) continue;
    let [x, y, X, Y] = n.slice(-4);
    if (y < 0) y = -y;                                   // ArcGIS writes picture rows as negative y
    if (Math.abs(X) > 180 || Math.abs(Y) > 90) {          // Web Mercator metres -> lon/lat
      X = (X / 6378137) * (180 / Math.PI);
      Y = (2 * Math.atan(Math.exp(Y / 6378137)) - Math.PI / 2) * (180 / Math.PI);
    }
    out.push({ px: [x, y], ll: L.latLng(Y, X) });
  }
  return out;
}

export default function GeorefPanel({ geo, onGeo, onClose, onSaved }) {
  const [busy, setBusy] = useState(null);
  const [err, setErr] = useState(null);
  const fileRef = useRef(null);
  const pts = geo.points || [];
  const kind = geo.transform || "affine";
  const enough = pts.length >= need(kind);

  // fit as points change (Auto apply): residuals, RMS, and the corners follow
  useEffect(() => {
    if (!enough) { onGeo({ fit: null }); return undefined; }
    let gone = false;
    const body = { transform: kind, points: pts.map((p) => ({ px: p.px, lonlat: [p.ll.lng, p.ll.lat] })) };
    api.georefFit(geo.image.image_id, body).then((r) => {
      if (gone) return;
      setErr(null);
      onGeo({ fit: r, corners: r.corners.map(([lng, lat]) => L.latLng(lat, lng)) });
    }).catch((e) => { if (!gone) { setErr(e.detail || e.message); onGeo({ fit: null }); } });
    return () => { gone = true; };
  }, [pts, kind]);

  const tool = (id) => onGeo({ mode: geo.mode === id ? null : id, pending: null });
  const flip = () => geo.corners && onGeo({ corners: [geo.corners[1], geo.corners[0], geo.corners[3], geo.corners[2]],
                                            points: pts.map((p) => ({ ...p, px: [geo.image.width - p.px[0], p.px[1]] })) });
  async function auto() {
    if (!geo.corners) { setErr("Place the picture roughly first: Fit to view, then Move, Scale, Rotate"); return; }
    setBusy("auto"); setErr(null);
    try {
      const r = await api.georefAuto(geo.image.image_id, { corners: geo.corners.map((c) => [c.lng, c.lat]) });
      onGeo({ points: [...pts, ...r.points.map((p) => ({ px: p.px, ll: L.latLng(p.lonlat[1], p.lonlat[0]), auto: true }))], mode: null });
    } catch (e) { setErr(e.detail || e.message); }
    setBusy(null);
  }
  function exportPoints() {
    const text = pts.map((p) => `${p.px[0].toFixed(3)}\t${(-p.px[1]).toFixed(3)}\t${p.ll.lng.toFixed(8)}\t${p.ll.lat.toFixed(8)}`).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text + "\n"], { type: "text/plain" }));
    a.download = `${(geo.image.filename || "picture").replace(/\.[^.]+$/, "")}_points.txt`;
    a.click();
    URL.revokeObjectURL(a.href);
  }
  async function save() {
    setBusy("save"); setErr(null);
    try {
      const body = enough
        ? { transform: kind, points: pts.map((p) => ({ px: p.px, lonlat: [p.ll.lng, p.ll.lat] })) }
        : { corners: geo.corners.map((c) => [c.lng, c.lat]) };
      onSaved(await api.georeference(geo.image.image_id, body));
    } catch (e) {
      setErr(e.status === 404 ? "Engine out of date · close the Syntra windows and run start-local.bat" : e.detail || e.message);
    }
    setBusy(null);
  }

  const T = ({ id, Icon, label, onClick, on }) => (
    <button type="button" className={`georef-tool-btn ${on ?? geo.mode === id ? "on" : ""}`} onClick={onClick || (() => tool(id))}>
      <Icon />{label}
    </button>
  );
  const res = geo.fit?.residuals_m || [];
  const worst = res.length ? Math.max(...res) : 0;

  return (
    <section className="layers-panel georef-panel" aria-label="Georeference">
      <header className="georef-head">
        <span>Georeference</span>
        <span className="mono train-dim georef-name" title={geo.image.filename}>{geo.image.filename}</span>
        <button type="button" className="panel-close-btn" onClick={onClose} aria-label="Close"><IconClose /></button>
      </header>
      <div className="georef-body">
        <p className="train-label">Prepare</p>
        <div className="georef-grid">
          <T id="fit" Icon={IconMaximize} label="Fit to view" on={false} onClick={() => window.dispatchEvent(new Event("syntra:georef-fit"))} />
          <T id="move" Icon={IconMove} label="Move" />
          <T id="scale" Icon={IconScale} label="Scale" />
          <T id="rotate" Icon={IconRotate} label="Rotate" />
          <T id="flip" Icon={IconFlip} label="Flip" on={false} onClick={flip} />
          <T id="centre" Icon={IconPin} label="Centre" />
        </div>
        <label className="georef-row">See-through
          <input type="range" min="0.1" max="1" step="0.05" value={geo.opacity ?? 0.6} onChange={(e) => onGeo({ opacity: Number(e.target.value) })} />
        </label>

        <p className="train-label">Adjust</p>
        <div className="georef-grid">
          <T id="points" Icon={IconCrosshair} label="Add points" />
          <T id="auto" Icon={IconWand} label={busy === "auto" ? "Matching…" : "Auto"} on={false} onClick={auto} />
          <T id="import" Icon={IconUpload} label="Import" on={false} onClick={() => fileRef.current?.click()} />
        </div>
        <input ref={fileRef} type="file" hidden accept=".txt,.csv,.tsv"
               onChange={async (e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) onGeo({ points: [...pts, ...parsePoints(await f.text())] }); }} />
        {geo.mode === "points" && <p className="train-dim georef-hint">{geo.pending ? "Now the same place on the map" : "Click a place on the picture"}</p>}

        <label className="georef-row">Transformation
          <select className="train-select" value={kind} onChange={(e) => onGeo({ transform: e.target.value })}>
            {KINDS.map(([id, l, n]) => <option key={id} value={id}>{l} · {n}+</option>)}
          </select>
        </label>

        {pts.length > 0 && (
          <div className="georef-table mono" role="table">
            <div className="georef-tr georef-th" role="row"><span>#</span><span>Picture</span><span>Map</span><span>Res. m</span><span /></div>
            {pts.map((p, i) => (
              <div key={i} className="georef-tr" role="row">
                <span>{i + 1}</span>
                <span>{Math.round(p.px[0])} · {Math.round(p.px[1])}</span>
                <span>{p.ll.lng.toFixed(5)} · {p.ll.lat.toFixed(5)}</span>
                <span className={res[i] != null && res[i] === worst && res.length > need(kind) ? "train-warn" : ""}>{res[i] != null ? res[i].toFixed(2) : "—"}</span>
                <button type="button" className="georef-x" aria-label={`Remove point ${i + 1}`} onClick={() => onGeo({ points: pts.filter((_, k) => k !== i) })}><IconClose /></button>
              </div>
            ))}
            <div className="georef-tr georef-rms" role="row"><span /><span>RMS</span><span />
              <span>{geo.fit ? geo.fit.rms_m.toFixed(2) : `${pts.length}/${need(kind)}`}</span>
              <button type="button" className="georef-x" aria-label="Export points" title="Export points" onClick={exportPoints}><IconDownload /></button>
            </div>
          </div>
        )}
        {err && <p className="train-error">{String(err)}</p>}
      </div>
      <footer className="georef-foot">
        <button type="button" className="link-button" onClick={() => onGeo({ points: [], pending: null, fit: null, mode: null })}>Reset</button>
        <button type="button" className="quiet-button" disabled={!geo.corners || busy === "save"} onClick={save}>
          {busy === "save" ? "Saving…" : "Save GeoTIFF"}
        </button>
      </footer>
    </section>
  );
}
