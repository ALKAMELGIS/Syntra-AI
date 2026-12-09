// Buildings from open data on the image: Download (a Run, so it lands in Analysis)
// or Use as samples (aligned, snapped with SAM, cleaned, written as labels of class
// "building" with training areas, ready for Train).
import React, { useEffect, useRef, useState } from "react";
import { api } from "../../api/client.js";
import { IconBuilding, IconDownload, IconMove, IconWand, IconFilter, IconInfo, IconTrain, IconDatabase } from "../ui/Icons.jsx";

const SRC_KEY = "syntra_footprints_source";
const STEPS = { queued: "Starting", footprints: "Getting buildings", align: "Aligning", snap: "Snapping with SAM", done: "Done" };

function addPreview(res) {
  const by = (st) => ({ type: "FeatureCollection", features: (res?.preview?.features || []).filter((f) => f.properties.status === st) });
  window.dispatchEvent(new CustomEvent("syntra:add-layer", { detail: { key: "fp:unsure", name: "Unsure", color: "#e0a43a", geojson: by("unsure") } }));
  window.dispatchEvent(new CustomEvent("syntra:add-layer", { detail: { key: "fp:dropped", name: "Dropped", color: "#e5484d", geojson: by("dropped") } }));
}

export default function OpenBuildings({ image, onRun, onTrain, running }) {
  const [sources, setSources] = useState([]);
  const [src, setSrcState] = useState(() => { try { return localStorage.getItem(SRC_KEY) || "overture"; } catch { return "overture"; } });
  const [use, setUse] = useState("download");
  const [job, setJob] = useState(null);
  const [err, setErr] = useState(null);
  const timer = useRef(null);
  // the sources for this image; a chosen one with no buildings here gives way to one that has them
  useEffect(() => {
    api.footprintSources(image?.image_id).then((r) => {
      const list = r.sources || [];
      setSources(list);
      const ok = (x) => x && x.available && x.covers !== false;
      setSrcState((cur) => (ok(list.find((x) => x.id === cur)) ? cur
        : (list.find((x) => x.id === "overture" && ok(x)) || list.find(ok) || { id: cur }).id));
    }).catch(() => setSources([]));
  }, [image?.image_id]);
  useEffect(() => () => clearInterval(timer.current), []);
  useEffect(() => { setJob(null); setErr(null); }, [image?.image_id]);
  const setSrc = (v) => { setSrcState(v); try { localStorage.setItem(SRC_KEY, v); } catch { /* private mode */ } };
  const cur = sources.find((s) => s.id === src);
  const [installing, setInstalling] = useState(false);
  const [saved, setSaved] = useState(null);             // the export job: progress, then group + version
  useEffect(() => { setSaved(null); }, [image?.image_id, job?.job_id]);
  // the samples (labels on this image) become a dataset version in the library, for Train
  async function saveToLibrary() {
    setErr(null);
    try {
      const { job_id } = await api.exportDataset({ image_id: image.image_id, task: "segment", tile: 640, overlap: 64, val_split: 0.2, neg_ratio: 0.1 });
      setSaved({ status: "queued", progress: 0 });
      for (;;) {
        await new Promise((ok) => setTimeout(ok, 1500));
        const j = await api.exportDatasetStatus(job_id);
        setSaved(j);
        if (j.status === "completed") break;
        if (j.status === "error" || j.status === "interrupted") throw new Error(j.error || "Stopped");
      }
    } catch (e) { setErr(e.detail || e.message); setSaved(null); }
  }
  async function installDuck() {
    setInstalling(true); setErr(null);
    try {
      const { job_id } = await api.startEnvironmentAction("install", "auto", ["duckdb"]);
      for (;;) {
        await new Promise((ok) => setTimeout(ok, 2000));
        const j = await api.environmentActionStatus(job_id);
        if (j.status === "completed") break;
        if (j.status === "error" || j.status === "interrupted") throw new Error((j.log_tail || []).slice(-1)[0] || j.error || "pip failed");
      }
      const r = await api.footprintSources(image?.image_id);
      setSources(r.sources || []);
    } catch (e) { setErr(e.detail || e.message); }
    setInstalling(false);
  }
  const busy = job && !["completed", "error", "interrupted"].includes(job.status);

  async function samples() {
    setErr(null); setJob({ status: "queued", step: "queued" });
    try {
      const { job_id } = await api.startFootprintSamples({ image_id: image.image_id, source: src });
      clearInterval(timer.current);
      timer.current = setInterval(async () => {
        try {
          const j = await api.footprintSamplesStatus(job_id);
          setJob(j);
          if (j.status === "completed") { clearInterval(timer.current); addPreview(j.result); window.dispatchEvent(new Event("syntra:labels-reload")); }
          if (j.status === "error" || j.status === "interrupted") { clearInterval(timer.current); setErr(j.error || "Stopped"); }
        } catch (e) { clearInterval(timer.current); setErr(e.message); setJob(null); }
      }, 1000);
    } catch (e) { setErr(e.status === 404 ? "Engine out of date · close the Syntra windows and run start-local.bat" : e.detail || e.message); setJob(null); }
  }

  const r = job?.status === "completed" ? job.result : null;
  return (
    <section className="ob">
      <p className="section-title section-title-icon"><IconBuilding /> Buildings · open data</p>
      <label className="bm-field"><span>Source</span>
        <select className="train-select" value={src} onChange={(e) => { setSrc(e.target.value); setJob(null); setErr(null); }}>
          {(sources.length ? sources : [{ id: "microsoft", name: "Microsoft", available: true }]).map((s) => (
            <option key={s.id} value={s.id} disabled={s.covers === false}>
              {s.name}{s.covers === false ? " · no buildings here" : s.available ? "" : " · needs DuckDB"}
            </option>
          ))}
        </select>
      </label>
      <div className="source-mode-tabs ob-tabs">
        <button type="button" className={`source-mode-tab ${use === "download" ? "active" : ""}`} onClick={() => setUse("download")}>Download</button>
        <button type="button" className={`source-mode-tab ${use === "samples" ? "active" : ""}`} onClick={() => setUse("samples")}>Use as samples</button>
      </div>
      {use === "download" ? (
        <button type="button" className="quiet-button ob-go" disabled={!image || running || (cur && !cur.available)} onClick={() => onRun([image], [`footprints_${src}`])}>
          <IconDownload /> Get buildings
        </button>
      ) : (
        <>
          {(busy || r) && (
            <ul className="ob-steps">
              <li><IconBuilding /><span>Footprints</span><b className="mono">{job.footprints ?? r?.footprints ?? "…"}</b></li>
              <li><IconMove /><span>Align</span><b className="mono">{r ? (r.shift_m ? `${r.shift_m} m ${r.shift_dir}` : "0 m") : job.step === "align" ? "…" : ""}</b></li>
              <li><IconWand /><span>Snap SAM</span><b className="mono">{r ? (r.snapped ? r.samples.toLocaleString("en-US") : "Not installed") : job.step === "snap" ? `${Math.round((job.step_progress || 0) * 100)}%` : ""}</b></li>
              {r && <li><IconFilter /><span>Dropped</span><b className="mono">{r.dropped}</b></li>}
              {r && <li><IconInfo /><span>Unsure</span><b className={`mono ${r.unsure ? "train-warn" : ""}`}>{r.unsure}</b></li>}
              {r && <li><IconBuilding /><span>Samples</span><b className="mono">{r.samples.toLocaleString("en-US")}</b></li>}
            </ul>
          )}
          {r ? (saved?.status === "completed" ? (
            <>
              <p className="ob-saved mono">Saved · {saved.dataset_group} {saved.dataset_version}</p>
              <button type="button" className="quiet-button ob-go" onClick={() => onTrain?.()}><IconTrain /> Train</button>
            </>
          ) : (
            <button type="button" className="quiet-button ob-go" disabled={Boolean(saved)} onClick={saveToLibrary}>
              <IconDatabase /> {saved ? `Saving… ${Math.round(saved.progress || 0)}%` : `Save ${r.samples.toLocaleString("en-US")} to library`}
            </button>
          )
          ) : (
            <button type="button" className="quiet-button ob-go" disabled={!image || busy || (cur && !cur.available)} onClick={samples}>
              <IconBuilding /> {busy ? `${STEPS[job.step] || "Working"}…` : "Make samples"}
            </button>
          )}
          {r && <p className="ob-licence mono" title={r.attribution}>{r.licence} · {cur?.name || src}</p>}
        </>
      )}
      {cur && !cur.available && (
        <button type="button" className="link-button ob-install" disabled={installing} onClick={installDuck}>
          {installing ? "Installing DuckDB…" : "Install DuckDB for Overture"}
        </button>
      )}
      {err && <p className="train-error">{String(err)}</p>}
    </section>
  );
}
