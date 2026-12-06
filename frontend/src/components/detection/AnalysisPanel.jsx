import { formatDuration } from "../../api/client.js";
import React, { useEffect, useState } from "react";
import { api } from "../../api/client.js";
import ReviewList from "./ReviewList.jsx";
import { IconClose } from "../ui/Icons.jsx";

// Floating results panel that opens over the map, to the left of the map
// toolbar. Each run is one compact row: colour, model, count, then a single
// muted line of facts. Long explanations (model notes, full error text) live
// in tooltips, not on the card.

const TERMINAL = new Set(["completed", "error", "interrupted"]);

function progressPct(job) {
  if (job.status === "queued") return 4;
  if (!job.tiles_total) return null;
  return Math.min(100, Math.round((100 * (job.tiles_processed || 0)) / job.tiles_total));
}

function stripUuid(name) {
  return (name || "").replace(/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}_/, "");
}

// A finished run of countable objects (palms, trees, cars): how many, how many a
// hectare, their usual size, and how many the model wasn't sure of (score under
// UNSURE), the ones Review shows first.
const UNSURE = 0.5;
const statsCache = new Map();

function featureSize(f) {
  const p = f.properties || {};
  if (p.length_m != null && p.width_m != null) return (p.length_m + p.width_m) / 2;
  let a = p.area_m2;
  if (a == null && f.geometry?.type === "Polygon") {
    const ring = f.geometry.coordinates[0];
    const lat0 = (ring.reduce((s, c) => s + c[1], 0) / ring.length) * (Math.PI / 180);
    const kx = 111320 * Math.cos(lat0), ky = 110574;
    let s = 0;
    for (let i = 0; i < ring.length - 1; i++) s += ring[i][0] * kx * ring[i + 1][1] * ky - ring[i + 1][0] * kx * ring[i][1] * ky;
    a = Math.abs(s / 2);
  }
  return a ? 2 * Math.sqrt(a / Math.PI) : null;        // the diameter of a circle that big
}

function useRunStats(job) {
  const ok = job.status === "completed" && !job.result?.summary && job.result?.final_detection_count > 0;
  const key = `${job.job_id}|${job.model_id}`;
  const [stats, setStats] = useState(() => statsCache.get(key) || null);
  useEffect(() => {
    if (!ok || statsCache.has(key)) return undefined;
    let live = true;
    api.getGeojson(job.job_id, job.model_id).then((fc) => {
      const fs = fc.features || [];
      const sizes = fs.map(featureSize).filter((v) => v != null && Number.isFinite(v)).sort((a, b) => a - b);
      const score = (f) => f.properties?.confidence ?? f.properties?.score;
      const areas = fs.map((f) => f.properties?.area_m2).filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
      const st = {
        n: fs.length,
        medianArea: areas.length ? areas[Math.floor(areas.length / 2)] : null,
        totalArea: areas.reduce((a, b) => a + b, 0),
        licence: fc.licence || null,
        perHa: job.area_km2 ? fs.length / (job.area_km2 * 100) : null,
        size: sizes.length ? sizes[Math.floor(sizes.length / 2)] : null,
        unsure: fs.filter((f) => score(f) != null && score(f) < UNSURE).length,
      };
      statsCache.set(key, st);
      if (live) setStats(st);
    }).catch(() => {});
    return () => { live = false; };
  }, [ok, key]);
  return ok ? stats : null;
}

function JobRow({ entry, color, shown, onReview, onRemove }) {
  const stats = useRunStats(entry.job);
  const { job, modelMeta, imageName } = entry;
  const running = !TERMINAL.has(job.status);
  const pct = running ? progressPct(job) : null;
  const f1 = modelMeta?.accuracy_f1;
  const unvalidated = job.status === "completed" && modelMeta && modelMeta.status !== "ready" && f1 == null;

  let meta;
  if (job.status === "completed" && job.result) meta = `${job.result.duration_seconds} s`;
  else if (job.status === "queued") meta = "Queued";
  else if (running) meta = job.tiles_total
    ? `${pct ?? 0}%${job.eta_seconds ? ` · ${formatDuration(job.eta_seconds)} left` : ""}`
    : "Running";
  else if (job.status === "interrupted") meta = job.error === "Stopped" ? "Stopped" : "Interrupted";
  else meta = "Failed";

  return (
    <li className={`analysis-row analysis-row-${job.status}`} title={job.error || modelMeta?.notes || ""}>
      <div className="analysis-row-main">
        <span className="analysis-swatch" style={{ background: color }} />
        <span className="analysis-name">{modelMeta?.name || job.model_id}</span>
        {onRemove && TERMINAL.has(job.status) && job.status !== "completed" && (
          <button type="button" className="analysis-remove" title="Remove" aria-label="Remove this failed run" onClick={onRemove}><IconClose /></button>
        )}
        {job.status === "completed" && job.result && (
          <span className="analysis-count mono">
            {job.result.summary?.vegetation_area_ha != null ? `${job.result.summary.vegetation_area_ha} ha`
              : shown != null && shown !== job.result.final_detection_count ? `${shown} of ${job.result.final_detection_count}`
              : job.result.final_detection_count}
          </span>
        )}
      </div>
      <div className="analysis-row-meta">
        <span className="analysis-file">{stripUuid(imageName)}</span>
        {job.has_aoi && <span className="analysis-tag" title="Only the drawn area">Area</span>}
        {job.result?.summary?.tree_candidates != null && (
          <span className="analysis-meta mono" title="Estimated tree crowns">{job.result.summary.tree_candidates} trees</span>
        )}
        <span className="analysis-meta mono" title={running && job.tiles_total ? `${(job.tiles_processed ?? 0).toLocaleString("en-US")} of ${job.tiles_total.toLocaleString("en-US")} tiles` : undefined}>{job.stopping ? "Stopping…" : meta}</span>
        {running && job.job_id && !job.stopping && (
          <button type="button" className="link-button analysis-review" onClick={() => api.stopRun(job.job_id).catch(() => {})}>Stop</button>
        )}
        {f1 != null && job.status === "completed" && <span className="analysis-meta mono" title="F1 on your accuracy areas">F1 {f1.toFixed(2)}</span>}
        {unvalidated && <span className="model-unchecked" title="Not yet checked on your imagery" aria-label="Not yet checked on your imagery" />}
        {onReview && job.status === "completed" && !job.result?.summary && job.result?.final_detection_count > 0 && (
          <button type="button" className="link-button analysis-review" onClick={onReview}>{stats?.unsure ? `Review ${stats.unsure}` : "Review"}</button>
        )}
      </div>
      {stats && (
        <div className="run-stats">
          <div><span>Count</span><b className="mono">{stats.n.toLocaleString("en-US")}</b></div>
          <div><span>Per hectare</span><b className="mono">{stats.perHa == null ? "–" : stats.perHa < 10 ? stats.perHa.toFixed(1) : Math.round(stats.perHa)}</b></div>
          {job.model_id?.startsWith("footprints_") ? <>
            <div><span>Median</span><b className="mono">{stats.medianArea == null ? "–" : `${Math.round(stats.medianArea)} m²`}</b></div>
            <div><span>Roof area</span><b className="mono">{stats.totalArea >= 1e5 ? `${(stats.totalArea / 1e6).toFixed(2)} km²` : `${(stats.totalArea / 1e4).toFixed(1)} ha`}</b></div>
          </> : <>
            <div><span>Size</span><b className="mono">{stats.size == null ? "–" : `${stats.size.toFixed(1)} m`}</b></div>
            <div><span>Unsure</span><b className={`mono ${stats.unsure ? "run-unsure" : ""}`}>{stats.unsure}</b></div>
          </>}
        </div>
      )}
      {stats?.licence && <p className="analysis-licence mono">{stats.licence}</p>}
      {job.status === "error" && job.error && <p className="analysis-error">{job.error}</p>}
      {running && (
        <div className="progress-bar analysis-progress">
          <div
            className={`progress-fill${pct === null ? " progress-fill-indeterminate" : ""}`}
            style={pct === null ? undefined : { width: `${pct}%` }}
          />
        </div>
      )}
    </li>
  );
}

export default function AnalysisPanel({ entries, colorFor, onClose, minScore = 0, onMinScore, shownCount, onFocus, onRemove }) {
  const hasScores = entries?.some((e) => e.job.status === "completed" && !e.job.result?.summary);
  const [reviewing, setReviewing] = useState(null);           // entry key
  const reviewEntry = reviewing && entries?.find((e) => e.key === reviewing);
  if (reviewEntry) {
    return (
      <section className="analysis-flyout review-flyout" aria-label="Review results">
        <ReviewList entry={reviewEntry} color={colorFor(reviewEntry.job.model_id)}
                    onBack={() => setReviewing(null)} onFocus={onFocus} onClose={onClose} />
      </section>
    );
  }
  return (
    <section className="analysis-flyout" aria-label="Analysis results">
      <header className="analysis-head">
        <span className="analysis-title">Analysis</span>
        {entries?.length > 0 && <span className="analysis-total mono">{entries.length}</span>}
        <button className="panel-close-btn" title="Close" onClick={onClose}>
          <IconClose />
        </button>
      </header>
      {hasScores && onMinScore && (
        <label className="analysis-score">
          <span>Min score</span>
          <input type="range" className="gauge" min="0" max="0.95" step="0.05" value={minScore}
                 style={{ "--fill": `${(minScore / 0.95) * 100}%` }}
                 onChange={(e) => onMinScore(parseFloat(e.target.value))} aria-label="Minimum detection score" />
          <span className="mono">{minScore.toFixed(2)}</span>
        </label>
      )}
      {!entries || entries.length === 0 ? (
        <p className="analysis-empty">No runs yet</p>
      ) : (
        <ul className="analysis-list">
          {[...entries].sort((a, b) => Number(a.job.status === "error" || a.job.status === "interrupted") - Number(b.job.status === "error" || b.job.status === "interrupted")).map((entry) => (
            <JobRow key={entry.key} entry={entry} shown={shownCount?.(entry.key)} color={colorFor(entry.job.model_id)}
                    onReview={() => setReviewing(entry.key)} onRemove={onRemove && (() => onRemove(entry.key))} />
          ))}
        </ul>
      )}
    </section>
  );
}
