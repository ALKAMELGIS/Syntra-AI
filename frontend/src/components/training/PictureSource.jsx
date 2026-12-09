// Label > Image > Picture: a PNG or JPEG made into a GeoTIFF. Its place comes from
// a world file (+ .prj) or .aux.xml picked with it, else from its edges (lon/lat;
// the drawn area fills them in).
import React, { useMemo, useRef, useState } from "react";
import { api } from "../../api/client.js";

const WORLD = /\.(pgw|pngw|jgw|jpgw|wld|tfw)$/i;
const CRS = [["EPSG:4326", "WGS 84 (lon/lat)"], ["EPSG:3857", "Web Mercator"], ["EPSG:32640", "UTM 40N"], ["EPSG:32639", "UTM 39N"]];

function bboxOf(aoi) {
  const pts = [];
  const walk = (c) => (typeof c[0] === "number" ? pts.push(c) : c.forEach(walk));
  walk(aoi?.geometry?.coordinates || aoi?.features?.[0]?.geometry?.coordinates || []);
  if (!pts.length) return null;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

export default function PictureSource({ aoi, onImage }) {
  const input = useRef(null);
  const [files, setFiles] = useState([]);
  const [edges, setEdges] = useState(["", "", "", ""]);
  const [crs, setCrs] = useState("EPSG:4326");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const box = useMemo(() => bboxOf(aoi), [aoi]);

  const pic = files.find((f) => /\.(png|jpe?g)$/i.test(f.name));
  const world = files.find((f) => WORLD.test(f.name));
  const prj = files.find((f) => /\.prj$/i.test(f.name));
  const aux = files.find((f) => /\.aux\.xml$/i.test(f.name));
  const placed = world || aux;
  const nums = edges.map((v) => parseFloat(String(v).replace(",", ".")));
  const edgesOk = nums.every(Number.isFinite) && nums[0] < nums[2] && nums[1] < nums[3];

  function choose(list) {
    setFiles(list); setErr(null);
    if (box && !edges.some(Boolean)) setEdges(box.map((v) => v.toFixed(6)));
  }
  async function make() {
    const fd = new FormData();
    fd.append("file", pic);
    if (world) fd.append("world", world);
    if (prj) fd.append("prj", prj);
    if (aux) fd.append("aux", aux);
    if (world && !prj) fd.append("crs", crs);
    if (!placed) fd.append("bounds", JSON.stringify(nums));
    setBusy(true); setErr(null);
    try { onImage(await api.fromPicture(fd)); } catch (e) { setErr(e.detail?.message || e.detail || e.message); }
    setBusy(false);
  }

  return (
    <div className="basemap-src">
      <input ref={input} type="file" hidden multiple accept=".png,.jpg,.jpeg,.pgw,.pngw,.jgw,.jpgw,.wld,.tfw,.prj,.xml"
             onChange={(e) => choose([...(e.target.files || [])])} />
      <button type="button" className="quiet-button" onClick={() => input.current?.click()}>
        {pic ? pic.name : "Choose picture"}{world ? ` + ${world.name}` : ""}{prj ? ` + .prj` : ""}{aux ? " + aux.xml" : ""}
      </button>
      {pic && world && !prj && (
        <label className="train-field">World file in
          <select className="train-select" value={crs} onChange={(e) => setCrs(e.target.value)}>
            {CRS.map(([id, l]) => <option key={id} value={id}>{l}</option>)}
          </select>
        </label>
      )}
      {pic && !placed && (
        <div className="pic-edges">
          {["West", "South", "East", "North"].map((l, i) => (
            <input key={l} className="train-input mono" inputMode="decimal" placeholder={l} aria-label={l}
                   value={edges[i]} onChange={(e) => setEdges(edges.map((v, k) => (k === i ? e.target.value : v)))} />
          ))}
          {box && <button type="button" className="link-button" onClick={() => setEdges(box.map((v) => v.toFixed(6)))}>Drawn area</button>}
        </div>
      )}
      <button type="button" className="quiet-button" disabled={!pic || busy || (!placed && !edgesOk)} onClick={make}>
        {busy ? "Making GeoTIFF…" : "Make GeoTIFF"}
      </button>
      {err && <p className="train-error">{err}</p>}
    </div>
  );
}
