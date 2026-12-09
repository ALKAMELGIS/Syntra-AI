import BasemapDetect from "./BasemapDetect.jsx";
import RasterHealth from "../images/RasterHealth.jsx";
import ModelList from "../detection/ModelList.jsx";
import OpenBuildings from "../detection/OpenBuildings.jsx";
import { OPEN_BUILDINGS } from "../../lib/features.js";
import LocalBrowser from "../images/LocalBrowser.jsx";
import InfoNote, { splitMessage } from "../ui/InfoNote.jsx";
import { useOptimizeJob } from "../detection/OptimizeNote.jsx";
import React, { useEffect, useRef, useState } from "react";
import { api, formatDuration } from "../../api/client.js";
import { IconUpload, IconFolder, IconPlay, IconClose, IconDashboard } from "../ui/Icons.jsx";
import { fmtAreaKm2 } from "../../lib/prefs.js";

function formatBytes(bytes) {
  const mb = bytes / (1024 * 1024);
  return mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(1)} MB`;
}

// Long scene names (SVN3-20241127_L2A0000211147_03_...Cloud.tiff) have no
// spaces to wrap at. Keep them on one line inside the box: cut the middle,
// keep the start and the last characters with the extension; full name on hover.
function FileName({ name }) {
  const tail = name.length > 24 ? name.slice(-14) : "";
  return (
    <span className="dropzone-name mono" title={name}>
      <span className="dropzone-name-head">{tail ? name.slice(0, -14) : name}</span>
      {tail && <span className="dropzone-name-tail">{tail}</span>}
    </span>
  );
}

// Area and expected time for the selected models: the time comes only from
// runs measured on this computer, so before the first run only the area shows.
function useRunEstimate(image, selectedModels, aoi) {
  const [est, setEst] = useState(null);
  const key = `${image?.image_id}|${selectedModels.join(",")}|${aoi ? JSON.stringify(aoi).length : 0}`;
  useEffect(() => {
    if (!image?.image_id || !selectedModels.length) { setEst(null); return; }
    let live = true;
    const t = setTimeout(() => {
      Promise.all(selectedModels.map((m) => api.estimate({ image_id: image.image_id, model_id: m, aoi: aoi || null }).catch(() => null)))
        .then((rs) => {
          if (!live) return;
          const ok = rs.filter(Boolean);
          if (!ok.length) return setEst(null);
          const seconds = ok.length === rs.length && ok.every((r) => r.seconds != null) ? ok.reduce((a, r) => a + r.seconds, 0) : null;
          const credits = ok.every((r) => r.credits != null) ? ok.reduce((a, r) => a + r.credits, 0) : null;
          setEst({ area_km2: ok[0].area_km2, seconds, device: ok[0].device, credits });
        });
    }, 300);
    return () => { live = false; clearTimeout(t); };
  }, [key]);
  return est;
}

export default function Sidebar({ models, selectedModels, onToggleModel, onModelsChanged, onTrain, image, onImageUploaded, onRun, onRunArea, running, hasAoi = false, onClearAoi, aoi = null }) {
  const optimizing = useOptimizeJob(image, onImageUploaded);
  const fileInput = useRef(null);
  const batchInput = useRef(null);
  const [mode, setMode] = useState("single"); // "single" | "local" | "batch" | "basemap"
  // A Run covers the drawn area when there is one on the image, else the whole image
  const aoiOnImage = (() => {
    const pts = [];
    const walk = (c) => (typeof c?.[0] === "number" ? pts.push(c) : (c || []).forEach(walk));
    walk(aoi?.geometry?.coordinates || aoi?.features?.[0]?.geometry?.coordinates);
    const b = image?.bounds_wgs84;
    if (!pts.length || !b || mode === "batch") return false;
    const xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
    return !(Math.max(...xs) < b.west || Math.min(...xs) > b.east || Math.max(...ys) < b.south || Math.min(...ys) > b.north);
  })();
  const estimate = useRunEstimate(image, selectedModels, aoiOnImage ? aoi : null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [dragOver, setDragOver] = useState(false);
  const [uploadError, setUploadError] = useState(null);
  const [batchQueue, setBatchQueue] = useState([]); // [{filename, status: "uploading"|"done"|"error", image?, error?, progress?}]
  const [pendingFiles, setPendingFiles] = useState([]); // picked but not yet uploaded

  // Pick the image and, if present, its product .xml (same name or any one xml).
  function splitPick(fileList) {
    const files = Array.from(fileList || []);
    const tif = files.find((f) => /\.tiff?$/i.test(f.name));
    const stem = tif ? tif.name.replace(/\.tiff?$/i, "") : "";
    const xmls = files.filter((f) => /\.xml$/i.test(f.name));
    const xml = xmls.find((f) => f.name.replace(/\.xml$/i, "") === stem) || (xmls.length === 1 ? xmls[0] : null);
    return { tif, xml };
  }

  async function doUpload(fileList) {
    const { tif: file, xml } = splitPick(fileList);
    if (!file) {
      setUploadError("Choose a .tif or .tiff file.");
      return;
    }
    setUploadError(null);
    setUploading(true);
    setUploadProgress(0);
    try {
      const result = await api.uploadImage(file, setUploadProgress, xml);
      onImageUploaded(result);
    } catch (err) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
    }
  }

  function handleFile(e) {
    doUpload(e.target.files);
    e.target.value = "";
  }

  function handleDrop(e) {
    e.preventDefault();
    setDragOver(false);
    doUpload(e.dataTransfer.files);
  }

  async function handleBatchFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) => /\.tiff?$/i.test(f.name));
    if (files.length === 0) return;
    const initial = files.map((f) => ({ filename: f.name, status: "uploading" }));
    setBatchQueue((q) => [...q, ...initial]);
    for (const file of files) {
      try {
        const result = await api.uploadImage(file, (p) => {
          setBatchQueue((q) =>
            q.map((item) => (item.filename === file.name && item.status === "uploading" ? { ...item, progress: p } : item))
          );
        });
        setBatchQueue((q) =>
          q.map((item) => (item.filename === file.name && item.status === "uploading" ? { ...item, status: "done", image: result } : item))
        );
      } catch (err) {
        setBatchQueue((q) =>
          q.map((item) => (item.filename === file.name && item.status === "uploading" ? { ...item, status: "error", error: err.message } : item))
        );
      }
    }
  }

  function removeBatchItem(filename) {
    setBatchQueue((q) => q.filter((item) => item.filename !== filename));
  }

  function handlePickFolder(fileList) {
    const files = Array.from(fileList || []).filter((f) => /\.tiff?$/i.test(f.name));
    setPendingFiles(files); // counting only — nothing uploads until "Upload" is clicked
  }

  function confirmUploadPending() {
    handleBatchFiles(pendingFiles);
    setPendingFiles([]);
  }

  function clearPending() {
    setPendingFiles([]);
  }

  const pendingBytes = pendingFiles.reduce((sum, f) => sum + f.size, 0);

  const batchImages = batchQueue.filter((q) => q.status === "done").map((q) => q.image);
  const canRun =
    mode !== "batch"
      ? !!image && selectedModels.length > 0 && !running
      : batchImages.length > 0 && selectedModels.length > 0 && !running;

  // an area drawn off the image: a Run there can only be open buildings (no imagery to analyse)
  const aoiBox = (() => {
    const pts = [];
    const walk = (c) => (typeof c?.[0] === "number" ? pts.push(c) : (c || []).forEach(walk));
    walk(aoi?.geometry?.coordinates || aoi?.features?.[0]?.geometry?.coordinates);
    if (!pts.length) return null;
    const xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  })();
  const ib = image?.bounds_wgs84;
  const aoiOff = aoiBox && ib && (aoiBox[2] < ib.west || aoiBox[0] > ib.east || aoiBox[3] < ib.south || aoiBox[1] > ib.north);
  const aoiPartly = aoiBox && ib && !aoiOff && (aoiBox[0] < ib.west || aoiBox[2] > ib.east || aoiBox[1] < ib.south || aoiBox[3] > ib.north);
  const [areaBusy, setAreaBusy] = useState(false);
  const [areaErr, setAreaErr] = useState(null);
  async function buildingsInArea() {
    setAreaBusy(true); setAreaErr(null);
    try { await onRunArea("footprints_overture", aoiBox); } catch (e) { setAreaErr(e.detail || e.message); }
    setAreaBusy(false);
  }

  // "Upload a GeoTIFF of this area" from elsewhere (Export to GeoTIFF)
  useEffect(() => {
    const up = () => { setMode("single"); setTimeout(() => fileInput.current?.click(), 0); };
    window.addEventListener("syntra:upload", up);
    return () => window.removeEventListener("syntra:upload", up);
  }, []);

  function handleRunClick() {
    if (mode === "single") {
      onRun([image], selectedModels, { inArea: aoiOnImage });
    } else {
      onRun(batchImages);
    }
  }

  return (
    <div className="panel">
      <p className="section-title section-title-icon"><IconUpload /> Source image</p>

      <div className="source-mode-tabs">
        <button className={`source-mode-tab ${mode === "single" ? "active" : ""}`} onClick={() => setMode("single")}>
          Upload
        </button>
        <button className={`source-mode-tab ${mode === "local" ? "active" : ""}`} onClick={() => setMode("local")}
                title="Open a GeoTIFF from this computer's folders, without uploading it">
          This PC
        </button>
        <button className={`source-mode-tab ${mode === "batch" ? "active" : ""}`} onClick={() => setMode("batch")}>
          Batch
        </button>
        <button className={`source-mode-tab ${mode === "basemap" ? "active" : ""}`} onClick={() => setMode("basemap")}
                title="Draw an area on the map and take it from an imagery service">
          Basemap
        </button>
      </div>

      {mode === "basemap" && (
        <BasemapDetect aoi={aoi} models={models} onImage={onImageUploaded} onRun={onRun} onRunArea={onRunArea}
                       onUseFile={() => { setMode("single"); setTimeout(() => fileInput.current?.click(), 0); }} />
      )}

      {mode === "local" && (
        <>
          <LocalBrowser onImported={(entry) => { onImageUploaded(entry); setMode("single"); }} />
        </>
      )}
      {mode === "local" || mode === "basemap" ? null : mode === "single" ? (
        <>
          <div className="dropzone-wrap">
          {image?.health && !uploading && <RasterHealth health={image.health} optimizing={optimizing} imageId={image.image_id} size={[image.width, image.height]} aoi={aoi} onPlaced={onImageUploaded} georefImage={image} />}
          <div
            className={`dropzone ${dragOver ? "drag-over" : ""}`}
            onClick={() => fileInput.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
          >
            <input ref={fileInput} type="file" accept=".tif,.tiff,.xml" multiple hidden onChange={handleFile} />
            <IconUpload className="dropzone-icon" />
            {image && !uploading ? (
              <>
                <FileName name={image.filename} />
                <span className="dropzone-meta mono">
                  {[image.size_bytes ? formatBytes(image.size_bytes) : null,
                    image.width ? `${image.width} × ${image.height} px` : null,
                    image.gsd_x_m && !image.health ? `${(image.gsd_x_m * 100).toFixed(0)} cm GSD` : null]
                    .filter(Boolean).join(" · ")}
                </span>
              </>
            ) : (
              <span>
                {uploading
                  ? (uploadProgress >= 1 ? "Reading the image…" : `Uploading… ${Math.round(uploadProgress * 100)}%`)
                  : "Drop a GeoTIFF, with its .xml if you have it"}
              </span>
            )}
          </div>
          </div>
          {uploading && (
            <div className="upload-progress-bar">
              <div className="upload-progress-fill" style={{ width: `${Math.round(uploadProgress * 100)}%` }} />
            </div>
          )}
          {uploadError && <InfoNote level="error" title={splitMessage(uploadError)[0]} detail={splitMessage(uploadError)[1]} />}
        </>
      ) : (
        <>
          <input
            ref={batchInput}
            type="file"
            accept=".tif,.tiff"
            multiple
            webkitdirectory=""
            hidden
            onChange={(e) => {
              handlePickFolder(e.target.files);
              e.target.value = "";
            }}
          />

          {pendingFiles.length === 0 ? (
            <div className="folder-pick-zone" onClick={() => batchInput.current?.click()}>
              <IconFolder className="folder-pick-icon" />
              <div className="folder-pick-title">Pick a folder</div>
              <div className="folder-pick-hint">Counts .tif/.tiff files (incl. subdirs). Nothing uploads yet.</div>
            </div>
          ) : (
            <div className="folder-pick-confirm-row">
              <span className="note">
                {pendingFiles.length} .tif/.tiff file{pendingFiles.length === 1 ? "" : "s"} found · {formatBytes(pendingBytes)}
              </span>
              <div style={{ display: "flex", gap: 6 }}>
                <button className="batch-queue-remove" onClick={clearPending} title="Clear selection"><IconClose /></button>
                <button className="import-button" style={{ padding: "4px 10px" }} onClick={confirmUploadPending}>
                  Upload {pendingFiles.length}
                </button>
              </div>
            </div>
          )}

          <div className="note" style={{ marginBottom: 8 }}>
            {batchQueue.length === 0
              ? "No files uploaded yet."
              : `${batchImages.length}/${batchQueue.length} uploaded`}
          </div>
          <div className="batch-queue-list">
            {batchQueue.map((item) => (
              <div key={item.filename} className="batch-queue-row">
                <span className={`model-status-dot ${item.status === "done" ? "dot-ready" : item.status === "error" ? "dot-error" : "dot-info"}`} />
                <span className="batch-queue-name">{item.filename}</span>
                {item.status === "uploading" && item.progress != null && (
                  <span className="note" style={{ margin: 0 }}>{Math.round(item.progress * 100)}%</span>
                )}
                {item.status === "error" && <InfoNote level="error" title={splitMessage(item.error)[0]} detail={splitMessage(item.error)[1]} />}
                <button className="batch-queue-remove" onClick={() => removeBatchItem(item.filename)}><IconClose /></button>
              </div>
            ))}
          </div>
        </>
      )}

      <p className="section-title section-title-icon" style={{ marginTop: 20 }}>
        <IconDashboard /> Detection models
      </p>
      <ModelList
        models={models.filter((m) => m.model_type !== "footprints")}
        selectedModels={selectedModels}
        onToggleModel={onToggleModel}
        onModelsChanged={onModelsChanged}
        onTrain={onTrain}
        imageGsd={image?.health?.gsd_m ?? null}
      />

      {OPEN_BUILDINGS && mode !== "basemap" && mode !== "batch" && image && <OpenBuildings image={image} onRun={onRun} onTrain={onTrain} running={running} />}

      {mode !== "basemap" && <div className="run-dock">
      {OPEN_BUILDINGS && aoiPartly && mode !== "batch" && onRunArea && (
        <div className="run-area-note">
          <span>Part of the drawn area is off the image</span>
          <button type="button" className="quiet-button" disabled={areaBusy} onClick={buildingsInArea}>
            {areaBusy ? "Getting buildings…" : "Buildings in the area · Overture"}
          </button>
        </div>
      )}
      {areaErr && <p className="train-error">{areaErr}</p>}
      {mode !== "batch" && image && (
        <div className="run-scope">
          <span className={`run-scope-dot ${aoiOnImage ? "area" : ""}`} aria-hidden="true" />
          <span>{aoiOnImage ? (aoiPartly ? "Drawn area, on the image" : "Drawn area") : aoiOff ? "Whole image · the drawn area is off it" : "Whole image"}</span>
          {aoiOnImage && onClearAoi && <button type="button" className="link-button" onClick={onClearAoi}>Whole image</button>}
        </div>
      )}
      {mode !== "batch" && estimate && !running && (
        <p className="run-estimate mono" title={estimate.seconds == null ? "The time shows after this model has run once on this computer" : `Measured on this computer (${estimate.device})`}>
          {[estimate.area_km2 != null ? fmtAreaKm2(estimate.area_km2, estimate.area_km2 < 10 ? 2 : 0) : null,
            estimate.seconds != null ? `about ${formatDuration(estimate.seconds)}` : null,
            estimate.credits ? `${estimate.credits.toLocaleString("en-US")} credits` : null].filter(Boolean).join(" · ")}
        </p>
      )}
      {OPEN_BUILDINGS && aoiOff && onRunArea && mode !== "batch" ? (
        <>
          <button className="run-button" disabled={areaBusy} onClick={buildingsInArea}>
            {areaBusy ? "Getting buildings…" : <><IconPlay /> Buildings in the drawn area</>}
          </button>
          <button type="button" className="link-button run-image-instead" disabled={!canRun} onClick={handleRunClick}>
            {running ? "Running on the image…" : `Run the models on ${image?.filename || "the image"} instead`}
          </button>
        </>
      ) : (
        <button className="run-button" disabled={!canRun} onClick={handleRunClick}>
          {running ? "Running…" : <><IconPlay /> {aoiOnImage ? "Run on the drawn area" : "Run prediction"}</>}
        </button>
      )}
      </div>}
    </div>
  );
}
