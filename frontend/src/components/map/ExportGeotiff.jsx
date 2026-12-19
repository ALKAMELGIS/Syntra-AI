// Export to GeoTIFF: the drawn area cut out of imagery you may use. Your library
// images (cut, same pixels) and your organisation's imagery service (saved at its
// finest zoom); Esri and Google basemaps are display only, so they are listed but off.
import React, { useEffect, useState } from "react";
import { api, API_BASE, withKey } from "../../api/client.js";
import { IconChevronLeft, IconClose, IconDownload } from "../ui/Icons.jsx";

const touches = (b, ib) => ib && !(b[2] < ib.west || b[0] > ib.east || b[3] < ib.south || b[1] > ib.north);

export default function ExportGeotiff({ layer, image, onBack, onClose }) {
  const feature = layer.geojson?.features?.[0];
  const geometry = feature?.geometry;
  const pts = [];
  const walk = (c) => (typeof c?.[0] === "number" ? pts.push(c) : (c || []).forEach(walk));
  walk(geometry?.coordinates);
  const bbox = pts.length ? [Math.min(...pts.map((p) => p[0])), Math.min(...pts.map((p) => p[1])), Math.max(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[1]))] : null;

  const [images, setImages] = useState([]);
  const [org, setOrg] = useState(null);
  const [pick, setPick] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const [done, setDone] = useState(null);
  const [url, setUrl] = useState(() => { try { return localStorage.getItem("syntra_imagery_url") || ""; } catch { return ""; } });
  useEffect(() => {
    api.listImages().then((l) => {
      const hit = (l || []).filter((e) => bbox && touches(bbox, e.bounds_wgs84));
      setImages(hit);
      setPick((p) => p || (hit.find((e) => e.image_id === image?.image_id) || hit[0]) && `img:${(hit.find((e) => e.image_id === image?.image_id) || hit[0]).image_id}`);
    }).catch(() => setImages([]));
    api.basemapSources().then((r) => {
      const o = (r.sources || []).find((s) => s.id === "org");
      setOrg(o || null);
      setPick((p) => p || (o ? "org" : "url"));
    }).catch(() => setOrg(null));
  }, []);

  async function run() {
    setBusy(true); setErr(null); setDone(null);
    try {
      let out;
      if (pick === "org") out = await api.fromBasemap({ source: "org", bbox, name: `${org.label || "imagery"}-area` });
      else if (pick === "url") {
        try { localStorage.setItem("syntra_imagery_url", url.trim()); } catch { /* private mode */ }
        out = await api.fromBasemap({ source: "custom", url: url.trim(), bbox, name: "imagery-area" });
      } else out = await api.clipImage(pick.slice(4), { geometry });
      setDone(out);
      window.dispatchEvent(new Event("syntra:library-changed"));
    } catch (e) { setErr(e.status === 404 ? "Engine out of date · Restart engine" : e.detail || e.message); }
    setBusy(false);
  }

  const Row = ({ id, name, meta, off }) => (
    <label className={`gx-row ${off ? "off" : ""}`}>
      <input type="radio" name="gx-src" disabled={off} checked={pick === id} onChange={() => setPick(id)} />
      <span className="gx-name" title={name}>{name}</span>
      <span className="mono gx-meta">{meta}</span>
    </label>
  );
  return (
    <>
      <header className="lp-head">
        <button type="button" className="lp-icon" onClick={onBack} aria-label="Back to layers"><IconChevronLeft /></button>
        <span className="lp-title">Export to GeoTIFF</span><span className="lp-sub">{layer.name}</span>
        <button type="button" className="lp-icon" onClick={onClose} aria-label="Close"><IconClose /></button>
      </header>
      <div className="lp-body gx">
        <p className="lp-group-label">From</p>
        {images.map((e) => (
          <Row key={e.image_id} id={`img:${e.image_id}`} name={e.filename}
               meta={e.raster_meta?.gsd_x_m ? `${Math.round(e.raster_meta.gsd_x_m * 100)} cm` : ""} />
        ))}
        {org && <Row id="org" name={org.label || "Imagery service"} meta={`z${org.max_zoom}`} />}
        <Row id="url" name="Imagery service you may use" meta="URL" />
        {pick === "url" && (
          <input className="train-input gx-url" value={url} onChange={(e) => setUrl(e.target.value)} spellCheck={false}
                 placeholder="https://…/MapServer or …/{z}/{y}/{x}" aria-label="Imagery service URL" />
        )}
        <Row id="esri" name="Esri, Google basemaps" meta="display only" off />
        {!images.length && !org && (
          <button type="button" className="link-button gx-upload" onClick={() => window.dispatchEvent(new Event("syntra:upload"))}>
            Upload a GeoTIFF of this area
          </button>
        )}
        {err && <p className="train-error">{String(err)}</p>}
        {done ? (
          <div className="gx-done">
            <span className="gx-name" title={done.filename}>{done.filename}</span>
            <span className="mono gx-meta">{done.raster_meta ? `${done.raster_meta.width} × ${done.raster_meta.height}` : ""}</span>
            <a className="quiet-button gx-go" href={withKey(`${API_BASE}/images/${done.image_id}/download`)} download><IconDownload /> Download</a>
            <span className="gx-note">Saved in Images: open it there to detect on it</span>
          </div>
        ) : (
          <button type="button" className="quiet-button gx-go" disabled={!pick || pick === "esri" || (pick === "url" && !url.trim()) || busy || !bbox} onClick={run}>
            <IconDownload /> {busy ? "Exporting…" : "Export GeoTIFF"}
          </button>
        )}
      </div>
    </>
  );
}
