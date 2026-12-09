// A tile layer that never shows a service's "no data" picture: a tile the service
// has nothing for (404, asked with blankTile=false) is drawn from the nearest coarser
// tile it does have, cropped and enlarged, like Leaflet.TileLayer.Fallback (MIT).
import L from "leaflet";
import { parentOf } from "./tileMath.js";

export const FallbackTileLayer = L.TileLayer.extend({
  options: { maxFallback: 8 },
  _urlFor(c) {
    return L.Util.template(this._url, L.Util.extend({ r: "", s: this._getSubdomain(c), x: c.x, y: c.y, z: c.z }, this.options));
  },
  createTile(coords, done) {
    const box = document.createElement("div");
    const img = document.createElement("img");
    img.alt = "";
    img.setAttribute("role", "presentation");
    img.style.cssText = "position:absolute;left:0;top:0;width:100%;height:100%;max-width:none;";
    // the box clips a coarser tile to its part; mix-blend-mode (the class) closes the
    // hairline seams at fractional positions, as Leaflet does for its own <img> tiles
    box.className = "fallback-tile";
    box.style.overflow = "hidden";
    box.appendChild(img);
    let depth = 0;
    img.onload = () => done(null, box);
    img.onerror = () => {
      depth += 1;
      const p = parentOf(coords, depth);
      if (depth > this.options.maxFallback || p.z < 1) { img.style.display = "none"; done(null, box); return; }
      Object.assign(img.style, { width: `${p.size}%`, height: `${p.size}%`, left: `${p.left}%`, top: `${p.top}%` });
      img.src = this._urlFor(p);
    };
    img.src = this._urlFor(coords);
    return box;
  },
});
