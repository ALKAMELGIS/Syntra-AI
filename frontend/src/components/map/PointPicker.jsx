// One point picked on the map for a panel outside it: a "syntra:pick-point" event
// arms it, the next click answers with "syntra:point-picked" {lat, lng} and drops a
// pin there. Esc cancels.
import { useEffect } from "react";
import L from "leaflet";
import { useMap } from "react-leaflet";

const PIN = L.divIcon({ className: "pick-pin", iconSize: [14, 14], iconAnchor: [7, 7] });

export default function PointPicker() {
  const map = useMap();
  useEffect(() => {
    let pin = null;
    let armed = false;
    const box = map.getContainer();
    const stop = () => { armed = false; box.classList.remove("picking"); map.off("click", click); window.removeEventListener("keydown", key); };
    function click(e) {
      stop();
      if (pin) pin.remove();
      pin = L.marker(e.latlng, { icon: PIN, interactive: false }).addTo(map);
      window.dispatchEvent(new CustomEvent("syntra:point-picked", { detail: { lat: e.latlng.lat, lng: e.latlng.lng } }));
    }
    function key(e) { if (e.key === "Escape") stop(); }
    function arm() {
      if (armed) return;
      armed = true;
      box.classList.add("picking");
      map.once("click", click);
      window.addEventListener("keydown", key);
    }
    const clear = () => { if (pin) { pin.remove(); pin = null; } };
    // the visible view, for panels that place things by it ("syntra:view")
    const view = () => {
      const b = map.getBounds(), c = map.getCenter();
      window.syntraView = { west: b.getWest(), east: b.getEast(), south: b.getSouth(), north: b.getNorth(),
                            lat: c.lat, lng: c.lng, widthM: map.distance([c.lat, b.getWest()], [c.lat, b.getEast()]) };
      window.dispatchEvent(new CustomEvent("syntra:view", { detail: window.syntraView }));
    };
    view();
    map.on("moveend", view);
    window.addEventListener("syntra:pick-point", arm);
    window.addEventListener("syntra:pick-clear", clear);
    return () => { map.off("moveend", view); stop(); clear(); window.removeEventListener("syntra:pick-point", arm); window.removeEventListener("syntra:pick-clear", clear); };
  }, [map]);
  return null;
}
