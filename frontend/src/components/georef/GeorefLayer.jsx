// The picture being georeferenced, laid on the map by its four corners (see-through),
// and the map side of the Georeference tools: move, scale, rotate, centre, and
// control points (a click on the picture, then one on the map).
import { useEffect, useRef } from "react";
import L from "leaflet";
import { useMap } from "react-leaflet";
import { api } from "../../api/client.js";
import { matrix3d, pointAt, unitAt } from "../../lib/homography.js";

const dot = (cls, n) => L.divIcon({ className: `georef-pt ${cls}`, html: n ? `<span>${n}</span>` : "", iconSize: [14, 14], iconAnchor: [7, 7] });

export default function GeorefLayer({ geo, onGeo }) {
  const map = useMap();
  const live = useRef();
  live.current = { geo, onGeo };
  const img = useRef(null);
  const placeRef = useRef(null);
  const marks = useRef(null);

  // the picture element, in its own pane above the imagery
  useEffect(() => {
    if (!geo?.image) return undefined;
    const pane = map.getPane("georef") || map.createPane("georef");
    pane.style.zIndex = 450;
    pane.style.pointerEvents = "none";
    const el = document.createElement("img");
    el.className = "georef-img";
    el.src = api.imagePreviewUrl(geo.image.image_id);
    el.style.position = "absolute";
    el.style.left = "0";
    el.style.top = "0";
    el.style.transformOrigin = "0 0";
    el.onload = () => place();
    pane.appendChild(el);
    img.current = el;
    marks.current = L.layerGroup().addTo(map);
    // Pinned to the map like Leaflet's own image overlays: its layer position only
    // changes with the zoom (panning moves the whole pane), and during the zoom
    // animation it is moved to where the new zoom puts it, with the same easing.
    el.classList.add("leaflet-zoom-animated");
    function draw(toLayer) {
      const g = live.current.geo;
      if (!el.naturalWidth || !g?.corners) { el.style.display = "none"; return; }
      el.style.display = "";
      el.style.width = `${el.naturalWidth}px`;
      el.style.height = `${el.naturalHeight}px`;
      el.style.transform = matrix3d(el.naturalWidth, el.naturalHeight, g.corners.map(toLayer));
      el.style.opacity = String(g.opacity ?? 0.6);
    }
    const place = () => draw((c) => map.latLngToLayerPoint(c));
    const animate = (e) => draw((c) => map._latLngToNewLayerPoint(c, e.zoom, e.center));
    placeRef.current = place;
    map.on("zoomend viewreset", place);
    map.on("zoomanim", animate);
    return () => { map.off("zoomend viewreset", place); map.off("zoomanim", animate); el.remove(); marks.current?.remove(); };
  }, [map, geo?.image?.image_id]);

  useEffect(() => { placeRef.current?.(); }, [geo?.corners, geo?.opacity]);

  // control points: red on the picture, green on the map, joined by a dashed line
  useEffect(() => {
    const g = marks.current;
    if (!g) return;
    g.clearLayers();
    (geo?.points || []).forEach((p, i) => {
      const from = picLatLng(map, geo, p.px);
      if (from) L.marker(from, { icon: dot("from", i + 1), interactive: false }).addTo(g);
      L.marker(p.ll, { icon: dot("to"), interactive: false }).addTo(g);
      if (from) L.polyline([from, p.ll], { color: "#fff", weight: 1, dashArray: "3 3", interactive: false }).addTo(g);
    });
    if (geo?.pending) {
      const from = picLatLng(map, geo, geo.pending);
      if (from) L.marker(from, { icon: dot("from pending"), interactive: false }).addTo(g);
    }
  }, [geo?.points, geo?.pending, geo?.corners]);

  // the tools
  useEffect(() => {
    const mode = geo?.mode;
    if (!geo?.image || !mode) return undefined;
    const box = map.getContainer();
    box.classList.add("georef-tool", `georef-${mode}`);
    let drag = null;
    const cp = (ll) => map.latLngToContainerPoint(ll);
    const centreOf = (q) => ({ x: (q[0].x + q[1].x + q[2].x + q[3].x) / 4, y: (q[0].y + q[1].y + q[2].y + q[3].y) / 4 });
    // move, scale, rotate: drags on the map, caught before Leaflet pans it
    function down(ev) {
      const g = live.current.geo;
      if (!["move", "scale", "rotate"].includes(g.mode) || !g.corners || ev.button !== 0) return;
      if (ev.target.closest(".leaflet-control")) return;
      ev.preventDefault(); ev.stopPropagation();
      drag = { start: map.mouseEventToContainerPoint(ev), q: g.corners.map(cp) };
      window.addEventListener("pointermove", moveTo);
      window.addEventListener("pointerup", up);
    }
    function moveTo(ev) {
            if (!drag) return;
      const g = live.current.geo;
      const p = map.mouseEventToContainerPoint(ev), s = drag.start, q = drag.q, c = centreOf(q);
      let out;
      if (g.mode === "move") out = q.map((v) => ({ x: v.x + p.x - s.x, y: v.y + p.y - s.y }));
      else if (g.mode === "scale") {
        const k = Math.max(0.05, Math.hypot(p.x - c.x, p.y - c.y) / (Math.hypot(s.x - c.x, s.y - c.y) || 1));
        out = q.map((v) => ({ x: c.x + (v.x - c.x) * k, y: c.y + (v.y - c.y) * k }));
      } else {
        const a = Math.atan2(p.y - c.y, p.x - c.x) - Math.atan2(s.y - c.y, s.x - c.x);
        const cos = Math.cos(a), sin = Math.sin(a);
        out = q.map((v) => ({ x: c.x + (v.x - c.x) * cos - (v.y - c.y) * sin, y: c.y + (v.x - c.x) * sin + (v.y - c.y) * cos }));
      }
      live.current.onGeo({ corners: out.map((v) => map.containerPointToLatLng(L.point(v.x, v.y))) });
    }
    function up() { drag = null; window.removeEventListener("pointermove", moveTo); window.removeEventListener("pointerup", up); }
    function click(e) {
      const g = live.current.geo;
      if (g.mode === "centre" && g.corners) {
        const q = g.corners.map(cp), c = centreOf(q), p = e.containerPoint;
        live.current.onGeo({ corners: q.map((v) => map.containerPointToLatLng(L.point(v.x + p.x - c.x, v.y + p.y - c.y))), mode: null });
      } else if (g.mode === "points") {
        if (!g.pending) {
          const u = g.corners && unitAt(g.corners.map(cp), e.containerPoint);
          if (!u) return;                                   // first click: on the picture
          live.current.onGeo({ pending: [u.x * g.image.width, u.y * g.image.height] });
        } else {
          live.current.onGeo({ points: [...(g.points || []), { px: g.pending, ll: e.latlng }], pending: null });
        }
      }
    }
    function key(e) {
      if (e.key === "Escape") live.current.onGeo(live.current.geo.pending ? { pending: null } : { mode: null });
    }
    box.addEventListener("pointerdown", down, true);
    map.on("click", click);
    window.addEventListener("keydown", key);
    return () => {
      box.classList.remove("georef-tool", `georef-${mode}`);
      box.removeEventListener("pointerdown", down, true); up(); map.off("click", click);
      window.removeEventListener("keydown", key);
    };
  }, [map, geo?.image?.image_id, geo?.mode]);

  // Fit to view asked for by the panel (it has no map)
  useEffect(() => {
    const fit = () => {
      const g = live.current.geo;
      if (!g?.image) return;
      // the part of the map not under the panel (on the right), with a margin
      const size = map.getSize();
      const panel = document.querySelector(".georef-panel")?.getBoundingClientRect();
      const right = panel ? Math.max(0, map.getContainer().getBoundingClientRect().right - panel.left) : 0;
      const w = (size.x - right) * 0.8, h = size.y * 0.8;
      const k = Math.min(w / g.image.width, h / g.image.height);
      const cc = { x: (size.x - right) / 2, y: size.y / 2 }, hw = (g.image.width * k) / 2, hh = (g.image.height * k) / 2;
      const q = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]].map(([x, y]) => map.containerPointToLatLng(L.point(cc.x + x, cc.y + y)));
      live.current.onGeo({ corners: q });
    };
    window.addEventListener("syntra:georef-fit", fit);
    return () => window.removeEventListener("syntra:georef-fit", fit);
  }, [map]);

  return null;
}

// where a picture pixel sits on the map now, through the corners
function picLatLng(map, geo, px) {
  if (!geo?.corners || !geo.image?.width) return null;
  const q = geo.corners.map((c) => map.latLngToContainerPoint(c));
  const p = pointAt(q, px[0] / geo.image.width, px[1] / geo.image.height);
  return map.containerPointToLatLng(L.point(p.x, p.y));
}
