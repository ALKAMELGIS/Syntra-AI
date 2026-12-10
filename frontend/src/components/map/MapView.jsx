// The map: Leaflet with the image, result layers, AOI and the remote sensing layer, plus the panels beside the toolbar.
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import { api } from "../../api/client";
import { MapContainer, TileLayer, WMSTileLayer, GeoJSON, ImageOverlay, Popup, useMap } from "react-leaflet";
import MapDrawTools from "./MapDrawTools.jsx";
import PointPicker from "./PointPicker.jsx";
import GeorefLayer from "../georef/GeorefLayer.jsx";
import GeorefPanel from "../georef/GeorefPanel.jsx";
import AnnotationLayer from "../labels/AnnotationTool.jsx";
import ShapeMenu from "../labels/ShapeMenu.jsx";
import LabelRail from "../labels/LabelRail.jsx";
import ImageLibrary from "../images/ImageLibrary.jsx";
import SettingsPanel from "../settings/SettingsPanel.jsx";
import { usePref } from "../../lib/prefs.js";
import { IconZoomTo, IconTable } from "../ui/Icons.jsx";
import RemoteSensingPanel from "../remote-sensing/RemoteSensingPanel.jsx";
import LayersPanel from "./LayersPanel.jsx";
import AttributeTable from "./AttributeTable.jsx";
import { featuresBounds, fieldsOf, fmtValue } from "./layerUtils.js";
import { BASEMAPS, BASEMAP_ORDER } from "./basemaps.js";
import { FallbackTileLayer } from "../../lib/fallbackTiles.js";

// a tile that failed: transparent, never the browser's broken-image box
const NO_TILE = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
import MapToolbar from "./MapToolbar.jsx";

const STYLE_KEY = "syntra_layer_styles";
import { MAX_ZOOM, LAYER_KEY, ADDED_COLOURS, SourceImage, FocusFeature, ImageFootprint, AutoFitSourceImage, VectorLayer, SelectionLayer, SelectTools, ViewTracker } from "./mapLayers.jsx";

// Esri basemaps: a tile Esri has no imagery for comes from a coarser zoom, never its grey
// "Map data not yet available" picture
function FallbackBasemap({ bm, onTile }) {
  const map = useMap();
  const cb = useRef(onTile);
  cb.current = onTile;
  useEffect(() => {
    const layer = new FallbackTileLayer(bm.url, { attribution: bm.attribution, maxZoom: MAX_ZOOM, maxNativeZoom: bm.maxNativeZoom, zIndex: 1 });
    layer.on("tileload", () => cb.current?.());
    layer.addTo(map);
    return () => { layer.remove(); };
  }, [map, bm.url]);
  return null;
}

export default function MapView({
  panel = null, onPanel,
  onRemoveImage, onRemoveResult, onLabelsImported,
  layers, detectionsVisible = true, onToggleDetections,
  aoi, onAoiChange, measurement, onMeasurementChange,
  trainOpen, onToggleTrain, onAnnotate, labelling = false, labels, labelRail, trainPanel, perfOpen, onTogglePerf, perfPanel, libOpen, onToggleLib, libPanel,
  onSelectLibraryImage, currentImageId, sourceImage,
  analysisOpen, onToggleAnalysis, analysisCount, analysisRunning, analysisPanel, focusFeature = null,
}) {
  const [basemap, setBasemap] = usePref("basemap");
  // the organisation's imagery (SYNTRA_IMAGERY_URL on the engine) becomes the first
  // basemap and, once, the one shown: detection in Source image > Basemap uses it
  const [, setOrgReady] = useState(false);
  useEffect(() => {
    api.basemapSources().then((r) => {
      const org = r?.sources?.find((x) => x.id === "org" && x.tiles);
      if (!org) return;
      BASEMAPS.org = { label: org.label, url: org.tiles, attribution: org.label, maxNativeZoom: org.max_zoom || 20 };
      if (!BASEMAP_ORDER.includes("org")) BASEMAP_ORDER.unshift("org");
      setOrgReady(true);

    }).catch(() => {});
  }, []);
  // the panel beside the toolbar is App's `panel`: opening one closes the others
  const usePanel = (name) => [panel === name, (v) => {
    const cur = panel === name;
    const next = typeof v === "function" ? v(cur) : v;
    if (next === cur) return;
    if (next) {                                        // App's panels close through their own setters (side effects)
      if (analysisOpen) onToggleAnalysis?.();
      if (trainOpen) onToggleTrain?.();
      if (perfOpen) onTogglePerf?.();
      if (libOpen) onToggleLib?.();
    }
    onPanel?.((p) => (next ? name : p === name ? null : p));
  }];
  const [legendOpen, setLegendOpen] = usePanel("layers");
  // Georeference: a picture with no coordinates, placed by hand and control points
  const [geo, setGeo] = useState(null);
  const patchGeo = useCallback((p) => setGeo((g) => (g ? { ...g, ...p } : g)), []);
  useEffect(() => {
    const open = (e) => {
      setGeo({ image: e.detail, corners: null, points: [], transform: "affine", opacity: 0.6, mode: null });
      setTimeout(() => window.dispatchEvent(new Event("syntra:georef-fit")), 50);
    };
    window.addEventListener("syntra:georef-open", open);
    return () => window.removeEventListener("syntra:georef-open", open);
  }, []);
  const [imageLayer, setImageLayerRaw] = useState(() => {
    try { return { visible: true, opacity: 1, ...JSON.parse(localStorage.getItem(LAYER_KEY) || "{}") }; } catch { return { visible: true, opacity: 1 }; }
  });
  const setImageLayer = (v) => {
    setImageLayerRaw(v);
    try { localStorage.setItem(LAYER_KEY, JSON.stringify(v)); } catch { /* storage unavailable */ }
  };
  // A newly opened image starts fully visible with no display changes; the
  // settings belong to the image they were made on and come back with it.
  useEffect(() => {
    const id = sourceImage?.image_id;
    if (!id || imageLayer.forImage === id) return;
    setImageLayer({ visible: true, opacity: 1, contrast: 0, brightness: 0, bands: null, stretch: null, displayFor: id, forImage: id });
  }, [sourceImage?.image_id]);  

  useEffect(() => {
    if (!legendOpen) return;
    const onKey = (e) => { if (e.key === "Escape") setLegendOpen(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [legendOpen]);

  const toggleLegend = () => setLegendOpen((o) => !o);
  // a menu from the toolbar (edit, basemap) opens alone: close whatever panel is open
  const closePanels = () => {
    if (analysisOpen) onToggleAnalysis?.();
    if (trainOpen) onToggleTrain?.();
    if (perfOpen) onTogglePerf?.();
    if (libOpen) onToggleLib?.();
    onPanel?.(null);
  };
  const [libraryOpen, setLibraryOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = usePanel("settings");
  const [rsOpen, setRsOpen] = usePanel("rs");
  const [rsOverlay, setRsOverlay] = useState(null);      // {image, bounds, opacity, stats, index}
  const [rsVisible, setRsVisible] = useState(true);
  const [geoOverride, setGeoOverride] = useState({});    // key -> geojson re-read after values were added

  // --- Layers: per-layer state, order, removed layers, attribute table, pop-up ---
  const [map, setMap] = useState(null);
  const [shapeMenu, setShapeMenu] = useState(null);      // { id, latlng } for a right-clicked label
  // key -> {visible, opacity, color, name, minScore, labels, popups, symbology}; the style of
  // result layers is kept across reloads (added files are not, so neither are theirs)
  const [layerState, setLayerState] = useState(() => {
    try { return JSON.parse(localStorage.getItem(STYLE_KEY) || "{}") || {}; } catch { return {}; }
  });
  useEffect(() => {
    const keep = {};
    for (const [k, v] of Object.entries(layerState).slice(-200)) {
      if (k.startsWith("added:")) continue;
      const { task, taskError, accuracy, ...style } = v;          // eslint-disable-line no-unused-vars
      keep[k] = style;
    }
    try { localStorage.setItem(STYLE_KEY, JSON.stringify(keep)); } catch { /* storage full or off: styles last this session */ }
  }, [layerState]);
  const [order, setOrder] = useState([]);                // keys, top of the list first (drawn last)
  const [removed, setRemoved] = useState({});            // key -> the geojson it was removed with

  const [tableOpen, setTableOpen] = useState(false);
  const [tableKey, setTableKey] = useState(null);
  const [selection, setSelection] = useState({});        // key -> Set of feature ids
  const [view, setView] = useState(null);
  const [popup, setPopup] = useState(null);              // {key, id, latlng}
  const [tableH, setTableH] = useState(260);
  const [added, setAdded] = useState([]);                // files the user added: {key, name, color, geojson, value, version}
  const [services, setServices] = useState([]);          // XYZ / WMS: {key, kind, url, layers, name, visible, opacity}

  // the drawn area of interest is a layer like the others (menu, symbology, table, export, remove)
  const aoiLayer = useMemo(() => (aoi ? {
    key: "aoi", name: "Area of interest", color: "#ffcf5c", isAoi: true, version: JSON.stringify(aoi.geometry || aoi).length,
    geojson: aoi.type === "FeatureCollection" ? aoi : { type: "FeatureCollection", features: [aoi] }, value: "1",
  } : null), [aoi]);
  const allLayers = useMemo(() => [...layers, ...added, ...(aoiLayer ? [aoiLayer] : [])].map((l) => (geoOverride[l.key] ? { ...l, geojson: geoOverride[l.key] } : l)),
    [layers, added, aoiLayer, geoOverride]);
  useEffect(() => {
    const keys = allLayers.map((l) => l.key);
    setOrder((o) => [...keys.filter((k) => !o.includes(k)), ...o.filter((k) => keys.includes(k))]);
  }, [allLayers]);

  const featuresByKey = useMemo(() => {
    const out = {};
    for (const l of allLayers) out[l.key] = (l.geojson?.features || []).map((f, i) => ({ ...f, id: i + 1 }));
    return out;
  }, [allLayers]);

  const vlayers = useMemo(() => order
    .map((k) => allLayers.find((l) => l.key === k))
    .filter((l) => l && l.geojson && removed[l.key] !== l.geojson)
    .map((l) => {
      const st = layerState[l.key] || {};
      const features = featuresByKey[l.key] || [];
      const minScore = st.minScore ?? 0;
      const shown = minScore > 0 ? features.filter((f) => typeof f.properties?.score !== "number" || f.properties.score >= minScore) : features;
      return {
        ...l, baseName: l.name, name: st.name || l.name, color: st.color || l.color,
        visible: st.visible ?? true, opacity: st.opacity ?? 1, minScore, labels: st.labels ?? false, popups: st.popups ?? !l.isAoi,
        minZoom: st.minZoom ?? null, maxZoom: st.maxZoom ?? null, symbology: st.symbology || null,
        task: st.task || null, taskError: st.taskError || null, accuracy: st.accuracy || null,
        isArea: l.key.endsWith("vegetation_index"), features, shown, count: shown.length,
        value: /ha$/.test(l.value || "") ? l.value : String(shown.length),
      };
    }), [order, allLayers, layerState, removed, featuresByKey]);

  const patchLayer = (key, p) => setLayerState((s) => ({ ...s, [key]: { ...(s[key] || {}), ...p } }));
  const moveLayer = (key, d) => setOrder((o) => {
    const vis = o.filter((k) => vlayers.some((l) => l.key === k));
    const i = vis.indexOf(key), j = i + d;
    if (i < 0 || j < 0 || j >= vis.length) return o;
    const next = [...vis]; [next[i], next[j]] = [next[j], next[i]];
    return [...next, ...o.filter((k) => !vis.includes(k))];
  });
  const removeLayer = (key) => {
    if (key === "aoi") { onAoiChange?.(null); if (popup?.key === key) setPopup(null); return; }
    if (key.startsWith("added:")) setAdded((a) => a.filter((x) => x.key !== key));
    else onRemoveResult?.(key);                          // a run's layer: not restored after a reload either
    const l = allLayers.find((x) => x.key === key);
    if (l) setRemoved((r) => ({ ...r, [key]: l.geojson }));
    setSelection((s) => ({ ...s, [key]: new Set() }));
    if (popup?.key === key) setPopup(null);
  };
  const zoomTo = (features) => {
    const b = featuresBounds(features);
    if (map && b) map.flyToBounds(b, { padding: [48, 48], maxZoom: 19, duration: 0.4 });
  };
  const zoomNow = view?.zoom ?? null;
  const inRange = (l) => zoomNow == null || ((l.minZoom == null || zoomNow >= l.minZoom) && (l.maxZoom == null || zoomNow <= l.maxZoom));
  // a layer handed over by another panel (e.g. footprints left out of the samples): replaced by key
  useEffect(() => {
    const add = (e) => {
      const d = e.detail || {};
      if (!d.key || !d.geojson) return;
      setAdded((a) => {
        const rest = a.filter((x) => x.key !== d.key);
        if (!d.geojson.features?.length) return rest;
        return [...rest, { key: d.key, name: d.name, color: d.color, geojson: d.geojson, value: String(d.geojson.features.length),
                           version: Date.now(), modelId: null, imageName: null, ranAt: null }];
      });
    };
    window.addEventListener("syntra:add-layer", add);
    return () => window.removeEventListener("syntra:add-layer", add);
  }, []);
  async function addFile(file) {
    const r = await api.vectorRead(file);
    const n = added.length;
    const key = `added:${Date.now()}`;
    const features = r.geojson?.features || [];
    setAdded((a) => [...a, { key, name: r.name, color: ADDED_COLOURS[n % ADDED_COLOURS.length], geojson: r.geojson,
                             value: String(r.count), version: 0, modelId: null, imageName: file.name,
                             ranAt: null, sourceCrs: r.source_crs, note: r.note }]);
    zoomTo(features);
  }
  // a copy of a layer as it is shown now (filter applied), with its own settings
  const duplicateLayer = (key) => {
    const l = vlayers.find((x) => x.key === key);
    if (!l) return;
    const n = added.length;
    const features = l.shown.map(({ id, ...f }) => f);
    setAdded((a) => [...a, { key: `added:${Date.now()}`, name: `${l.name} copy`, color: ADDED_COLOURS[n % ADDED_COLOURS.length],
                             geojson: { type: "FeatureCollection", features }, value: String(features.length), version: 0,
                             modelId: l.modelId, modelVersion: l.modelVersion, imageName: l.imageName, ranAt: l.ranAt }]);
  };
  // SAM 2.1 traces every object again inside its box; the result is a new layer beside the original
  async function refineLayer(key) {
    const l = vlayers.find((x) => x.key === key);
    if (!l?.jobId) return;
    const say = (task) => patchLayer(key, { task });
    try {
      patchLayer(key, { task: "Refining…", taskError: null });
      const { job_id: rid } = await api.refineResult(l.jobId, l.resultId);
      let j;
      for (;;) {
        await new Promise((r) => setTimeout(r, 800));
        j = await api.job(rid);
        if (["completed", "error", "failed", "interrupted"].includes(j.status)) break;
        if (j.total) say(`Refining ${j.done}/${j.total}`);
      }
      if (j.status !== "completed") throw new Error(j.error || "Refining stopped");
      const gj = await api.getGeojson(l.jobId, j.result_model_id);
      const st = j.stats || {};
      const n = added.length;
      setAdded((a) => [...a, { key: `added:${Date.now()}`, name: `${l.name} · refined`, color: ADDED_COLOURS[n % ADDED_COLOURS.length],
        geojson: gj, value: String(gj.features?.length ?? 0), version: 0, modelId: l.modelId, modelVersion: l.modelVersion,
        imageName: l.imageName, ranAt: l.ranAt, jobId: l.jobId, resultId: j.result_model_id,
        note: `SAM 2.1 outlines: ${st.refined ?? 0} of ${st.objects ?? 0} refined, ${st.kept ?? 0} kept from the detector`
          + (st.reasons && Object.keys(st.reasons).length ? ` (${Object.entries(st.reasons).map(([k, v]) => `${v} ${k}`).join(", ")})` : "") }]);
      say(null);
    } catch (err) {
      say(null);
      patchLayer(key, { taskError: err.detail || err.message });
    }
  }
  // a layer's polygons become training labels of one class on the open image (clipped, duplicates skipped)
  async function toLabels(key, cls) {
    const l = vlayers.find((x) => x.key === key);
    if (!l || !sourceImage?.image_id) { patchLayer(key, { taskError: "Open the image first" }); return; }
    patchLayer(key, { task: "Labelling…", taskError: null });
    try {
      const gj = { type: "FeatureCollection", features: (l.shown || []).map(({ id, ...f }) => f) };
      const file = new File([JSON.stringify(gj)], `${l.name}.geojson`, { type: "application/geo+json" });
      const r = await api.importLabels(sourceImage.image_id, file, { fixed_class: cls });
      onLabelsImported?.(r.annotations || []);
      patchLayer(key, { task: `+${r.added} labels` });
      setTimeout(() => patchLayer(key, { task: null }), 4000);
    } catch (err) {
      patchLayer(key, { task: null, taskError: err.detail || err.message });
    }
  }
  // the layer against the labels drawn inside the image's accuracy areas
  async function scoreLayer(key) {
    const l = vlayers.find((x) => x.key === key);
    if (!l?.jobId) return;
    patchLayer(key, { task: "Measuring…", taskError: null });
    try {
      const res = await api.scoreResult(l.jobId, l.resultId);
      patchLayer(key, { task: null, accuracy: { ...res, at: new Date().toLocaleString("sv").slice(0, 16) } });
    } catch (err) {
      patchLayer(key, { task: null, taskError: err.detail || err.message });
    }
  }
  const addService = (sv) => setServices((s) => [...s, { ...sv, key: `svc:${Date.now()}`, visible: true, opacity: 1 }]);
  const patchService = (key, p) => setServices((s) => s.map((x) => (x.key === key ? { ...x, ...p } : x)));
  const removeService = (key) => setServices((s) => s.filter((x) => x.key !== key));
  const openTable = (key) => { setTableKey(key); setTableOpen(true); };
  const onPick = (key, id, latlng, add = false) => {
    const l = vlayers.find((x) => x.key === key);
    setSelection((s) => {
      if (!add) return { [key]: new Set([id]) };
      const next = new Set(s[key] || []);
      if (next.has(id)) next.delete(id); else next.add(id);
      return { ...s, [key]: next };
    });
    if (tableOpen) setTableKey(key);
    if (l?.popups && !add) setPopup({ key, id, latlng });
  };
  // the box from SelectTools: features of the visible layers whose shape meets it
  const selectBox = useCallback((b, add) => {
    setSelection((s) => {
      const out = add ? { ...s } : {};
      for (const l of vlayers) {
        if (!l.visible || !detectionsVisible) continue;
        const hit = l.shown.filter((f) => { try { return L.geoJSON(f).getBounds().intersects(b); } catch { return false; } }).map((f) => f.id);
        if (hit.length) out[l.key] = new Set([...(add ? s[l.key] || [] : []), ...hit]);
      }
      return out;
    });
    setPopup(null);
  }, [vlayers, detectionsVisible]);
  const clearSelection = useCallback(() => setSelection((s) => (Object.values(s).some((x) => x?.size) ? {} : s)), []);
  // a selection made in the table: bring it into view without changing the zoom
  const selectFromTable = (key, set) => {
    setSelection((s) => ({ ...s, [key]: set }));
    const l = vlayers.find((x) => x.key === key);
    if (!map || !l || !set.size) return;
    const fs = l.shown.filter((f) => set.has(f.id));
    try {
      const b = L.geoJSON({ type: "FeatureCollection", features: fs }).getBounds();
      if (b.isValid() && !map.getBounds().intersects(b)) map.panTo(b.getCenter(), { animate: true, duration: 0.3 });
    } catch { /* geometry without bounds */ }
  };
  const selectedFeatures = useMemo(() => vlayers.filter((l) => l.visible && detectionsVisible).flatMap((l) => {
    const sel = selection[l.key];
    return sel?.size ? l.shown.filter((f) => sel.has(f.id)).map((f) => ({ ...f, _layer: l.key })) : [];
  }), [vlayers, selection, detectionsVisible]);
  const popLayer = popup && vlayers.find((l) => l.key === popup.key);
  const popFeature = popLayer && popLayer.features.find((f) => f.id === popup.id);
  const imgFilter = `contrast(${1 + (imageLayer.contrast || 0) / 100}) brightness(${1 + (imageLayer.brightness || 0) / 100})`;
  const toggleRs = () => setRsOpen((o) => !o);
  async function reloadLayer(l) {
    try {
      const gj = await api.getGeojson(l.jobId, l.resultId);
      setGeoOverride((g) => ({ ...g, [l.key]: gj }));
    } catch { /* the values are saved; the next refresh shows them */ }
  }
  // a basemap that no longer exists (an imagery service taken off the engine) shows Imagery
  const bm = BASEMAPS[basemap] || BASEMAPS.satellite;
  // Basemap health: tiles that never load (offline, firewall) leave the map
  // black with no explanation; say so in one line.
  const [tiles, setTiles] = useState({ ok: false, failed: 0 });
  useEffect(() => setTiles({ ok: false, failed: 0 }), [basemap]);
  // a basemap whose tiles never load falls back to Imagery, with a note, rather than a black map
  const [fellBack, setFellBack] = useState(null);
  useEffect(() => {
    if (tiles.ok || tiles.failed < 4 || basemap === "satellite" || bm?.needsKey) return;
    setFellBack(bm?.label || basemap);
    setBasemap("satellite");
  }, [tiles, basemap]);
  useEffect(() => { if (!fellBack) return undefined; const t = setTimeout(() => setFellBack(null), 8000); return () => clearTimeout(t); }, [fellBack]);
  const aoiLabel = measurement != null ? String(measurement) : null;
  // The preview is drawn in Web Mercator; only its own corners place it exactly.
  // (Without them the overlay is not drawn: the old lat/lon box misplaced it.)
  const overlayBounds = sourceImage?.preview_bounds_wgs84 || null;

  return (
    <div className={`map-area ${libraryOpen ? "library-open" : ""} ${tableOpen && vlayers.length ? "table-open" : ""}`}
         style={{ "--raster-filter": imgFilter, ...(tableOpen && vlayers.length ? { "--dock-h": `${tableH}px` } : {}) }}>
      <MapContainer center={[24.7, 46.7]} zoom={5} maxZoom={MAX_ZOOM} scrollWheelZoom ref={setMap}>
        {bm?.fallback && <FallbackBasemap key={basemap} bm={bm} onTile={() => setTiles((t) => (t.ok ? t : { ...t, ok: true }))} />}
        {bm && !bm.fallback && <TileLayer
          key={basemap}
          attribution={bm.attribution}
          url={bm.url}
          maxZoom={MAX_ZOOM}
          maxNativeZoom={bm.maxNativeZoom}
          errorTileUrl={NO_TILE}
          eventHandlers={{
            tileload: () => setTiles((t) => (t.ok ? t : { ...t, ok: true })),
            tileerror: () => setTiles((t) => ({ ...t, failed: t.failed + 1 })),
          }}
        />}
        {bm?.overlay && <TileLayer key={`${basemap}-ref`} url={bm.overlay} maxZoom={MAX_ZOOM} maxNativeZoom={bm.maxNativeZoom} zIndex={2} />}
        {overlayBounds && sourceImage?.image_id && imageLayer.visible && <SourceImage image={sourceImage} bounds={overlayBounds} opacity={imageLayer.opacity}
                       display={imageLayer.displayFor === sourceImage.image_id ? { bands: imageLayer.bands || null, stretch: imageLayer.stretch || null } : null} />}
        <ImageFootprint image={sourceImage} />
        <FocusFeature feature={focusFeature} />
        <AutoFitSourceImage sourceImage={sourceImage} />
        {[...vlayers].reverse().map((l) => (l.visible && inRange(l) && (detectionsVisible || l.isAoi) ? <VectorLayer key={l.key} layer={l} onPick={onPick} /> : null))}
        {services.filter((sv) => sv.visible).map((sv, i) => (sv.kind === "wms"
          ? <WMSTileLayer key={sv.key} url={sv.url} params={{ layers: sv.layers, format: "image/png", transparent: true }} opacity={sv.opacity} zIndex={20 + i} maxZoom={MAX_ZOOM} />
          : <TileLayer key={sv.key} url={sv.url} opacity={sv.opacity} zIndex={20 + i} maxZoom={MAX_ZOOM} />))}
        {rsOverlay?.image && aoi && rsVisible && (
          <ImageOverlay key={rsOverlay.image.length + rsOverlay.time + rsOverlay.index?.id} url={rsOverlay.image}
                        bounds={[[rsOverlay.bounds[0], rsOverlay.bounds[1]], [rsOverlay.bounds[2], rsOverlay.bounds[3]]]}
                        opacity={rsOverlay.opacity ?? 0.85} zIndex={15} className="rs-overlay" />
        )}
        <SelectionLayer features={selectedFeatures} />
        <SelectTools onBox={selectBox} onClear={clearSelection} />
        <ViewTracker onView={setView} />
        {popFeature && (
          <Popup position={popup.latlng} eventHandlers={{ remove: () => setPopup(null) }} className="feature-popup" maxWidth={320} minWidth={260} autoPanPaddingTopLeft={[64, 64]} autoPanPaddingBottomRight={[64, 64]}>
            <div className="fp-head">
              <span className="lp-swatch" style={{ borderColor: popLayer.color }} aria-hidden="true" />
              <b>{popFeature.properties?.class ?? popLayer.name}</b><span className="mono">OID {popFeature.id}</span>
            </div>
            <dl className="fp-attrs">
              {fieldsOf([popFeature]).filter((k) => k !== "class").map((k) => (
                <React.Fragment key={k}><dt>{k}</dt><dd className="mono">{fmtValue(k, popFeature.properties[k])}</dd></React.Fragment>
              ))}
            </dl>
            <div className="fp-actions">
              <button type="button" onClick={() => zoomTo([popFeature])}><IconZoomTo />Zoom to</button>
              <button type="button" onClick={() => openTable(popLayer.key)}><IconTable />Show in table</button>
            </div>
          </Popup>
        )}
        <MapToolbar
          layers={layers}
          sourceImage={sourceImage}
          basemap={basemap}
          onBasemapChange={setBasemap}
          legendOpen={legendOpen}
          onLegendToggle={toggleLegend}
          onOpenLibrary={() => setLibraryOpen(true)}
          onOpenSettings={() => setSettingsOpen((o) => !o)}
          analysisOpen={analysisOpen}
          onToggleAnalysis={onToggleAnalysis}
          analysisCount={analysisCount}
          analysisRunning={analysisRunning}
          detectionsVisible={detectionsVisible}
          onToggleDetections={onToggleDetections}
          trainOpen={trainOpen}
          onToggleTrain={onToggleTrain}
          perfOpen={perfOpen}
          onTogglePerf={onTogglePerf}
          libOpen={libOpen}
          onToggleLib={onToggleLib}
          rsOpen={rsOpen}
          onMenuOpen={closePanels}
          onToggleRs={toggleRs}
          rsLayer={Boolean(rsOverlay?.image && aoi)}
          rsVisible={rsVisible}
          onToggleRsVisible={() => setRsVisible((v) => !v)}
          editMenu={
            <MapDrawTools
              aoi={aoi}
              onAoiChange={onAoiChange}
              measurement={measurement}
              onMeasurementChange={onMeasurementChange}
              annotateOpen={labelling}
              onToggleAnnotate={onAnnotate}
              canAnnotate={Boolean(sourceImage?.image_id)}
              otherPanelOpen={panel != null}
              onMenuOpen={closePanels}
            />
          }
        />
        <AnnotationLayer {...labels} onShapeContextMenu={(id, latlng) => setShapeMenu({ id, latlng })} />
        {shapeMenu && (() => {
          const a = labels.annotations?.find((x) => x.id === shapeMenu.id);
          if (!a) return null;
          return (
            <Popup position={shapeMenu.latlng} className="shape-menu-popup" closeButton={false}
                   eventHandlers={{ remove: () => setShapeMenu(null) }} autoPanPaddingTopLeft={[64, 64]} autoPanPaddingBottomRight={[64, 64]}>
              <ShapeMenu
                annotation={a}
                onEditVertices={() => { labels.onSelect?.([]); labels.onEdit?.(a.id); setShapeMenu(null); }}
                onReshape={() => { labels.onSelect?.([a.id]); labelRail?.onMode?.("reshape"); setShapeMenu(null); }}
                onSplit={() => { labels.onSelect?.([a.id]); labelRail?.onMode?.("split"); setShapeMenu(null); }}
                onZoomTo={() => {
                  const b = L.latLngBounds(a.points_lonlat.map(([lon, lat]) => [lat, lon]));
                  if (map) map.flyToBounds(b, { padding: [48, 48], maxZoom: 19, duration: 0.4 });
                  setShapeMenu(null);
                }}
                onCopyCoordinates={() => {
                  const lons = a.points_lonlat.map((p) => p[0]), lats = a.points_lonlat.map((p) => p[1]);
                  const lon = lons.reduce((s, x) => s + x, 0) / lons.length, lat = lats.reduce((s, x) => s + x, 0) / lats.length;
                  navigator.clipboard?.writeText(`${lat.toFixed(6)}, ${lon.toFixed(6)}`);
                  setShapeMenu(null);
                }}
                onDelete={() => { labels.onDeleteSelected?.([a.id]); setShapeMenu(null); }}
              />
            </Popup>
          );
        })()}
        <PointPicker />
        {geo && <GeorefLayer geo={geo} onGeo={patchGeo} />}
      </MapContainer>
      {fellBack && <p className="basemap-note" role="status">{fellBack} can't load from this computer: showing Imagery</p>}
      {bm && !tiles.ok && tiles.failed >= 4 && !fellBack && (basemap === "satellite" || bm.needsKey) && (
        <p className="basemap-note" role="status">
          {bm.needsKey ? "Google base map needs a working key: Layers > Basemap" : `${bm.label} base map can't load: this computer can't reach its tile server`}
        </p>
      )}
      {analysisOpen && analysisPanel}
      {labelRail && <LabelRail {...labelRail} />}
      {trainPanel}
      {perfPanel}
      {libPanel}
      <ImageLibrary
        open={libraryOpen}
        onClose={() => setLibraryOpen(false)}
        onSelectImage={(img) => {
          onSelectLibraryImage?.(img);
          setLibraryOpen(false);
        }}
        currentImageId={currentImageId}
        view={view}
        onImageDeleted={onRemoveImage}
      />
      <RemoteSensingPanel
        open={rsOpen} onClose={() => setRsOpen(false)} aoi={aoi} layers={vlayers}
        overlay={rsOverlay} onOverlay={(o) => { setRsOverlay(o); if (o) setRsVisible(true); }} onLayerValues={reloadLayer}
        onShowAoi={() => {
          if (!map || !aoi) return;
          const b = L.geoJSON(aoi).getBounds();
          if (b.isValid()) map.flyToBounds(b, { padding: [48, 48], duration: 0.4 });
        }}
        onUseView={() => {
          if (!map) return;
          const b = map.getBounds().pad(-0.08);
          const [w, s, e, n] = [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()];
          onAoiChange?.({ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] } });
        }}
        onZoom={() => { const b = rsOverlay?.bounds; if (map && b) map.flyToBounds([[b[0], b[1]], [b[2], b[3]]], { padding: [40, 40], duration: 0.4 }); }}
      />
      <SettingsPanel
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
      />
      {geo && (
        <GeorefPanel geo={geo} onGeo={patchGeo} onClose={() => setGeo(null)}
                     onSaved={(img) => { setGeo(null); window.dispatchEvent(new CustomEvent("syntra:georef-saved", { detail: img })); }} />
      )}
      <LayersPanel
        open={legendOpen} onClose={() => setLegendOpen(false)}
        layers={vlayers} onPatch={patchLayer} onMove={moveLayer} onRemove={removeLayer} onZoom={zoomTo} onTable={openTable}
        onDuplicate={duplicateLayer} onRefine={refineLayer} onScore={scoreLayer} onToLabels={toLabels} onRemoveImage={onRemoveImage}
        allVisible={detectionsVisible} onToggleAll={onToggleDetections}
        aoiLabel={aoiLabel}
        image={sourceImage} imageLayer={imageLayer} onImageLayer={setImageLayer}
        onZoomImage={() => { const b = sourceImage?.bounds_wgs84; if (map && b) map.flyToBounds([[b.south, b.west], [b.north, b.east]], { padding: [40, 40], duration: 0.4 }); }}
        zoom={zoomNow} onAddFile={addFile} onAddService={addService}
        services={services} onServicePatch={patchService} onServiceRemove={removeService}
      />
      <AttributeTable
        open={tableOpen && vlayers.length > 0} layers={vlayers} activeKey={tableKey} onActive={setTableKey}
        selection={selection} onSelect={selectFromTable}
        view={view} onZoom={zoomTo} onClose={() => setTableOpen(false)} height={tableH} onHeight={setTableH}
      />
    </div>
  );
}
