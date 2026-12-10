// A drawn label's own right-click menu on the map (distinct from a class's
// right-click menu in the Classes panel, LabelTools.jsx's ClassMenu): the
// user asked for the same kind of menu a GIS layer panel shows when you
// right-click a feature on the map itself (Delete, Edit vertices, Reshape,
// Split, Zoom to, Copy coordinates, Attributes). Every action here already
// exists as a toolbar button or keyboard shortcut elsewhere (LabelRail.jsx);
// this just gathers them at the point the user actually clicked, like the
// reference menu does, instead of asking them to find the matching button.
// Rendered inside a Leaflet <Popup> (see MapView.jsx), which already closes
// itself on an outside map click -- no extra "click outside" handling needed.
import React, { useState } from "react";
import { fmtArea, ringAreaLonLat } from "./AnnotationTool.jsx";
import { IconPencil, IconReshape, IconSplit, IconZoomTo, IconTrash, IconDatabase } from "../ui/Icons.jsx";

export default function ShapeMenu({
  annotation, onEditVertices, onReshape, onSplit, onZoomTo, onCopyCoordinates, onDelete,
}) {
  const [view, setView] = useState("menu");   // menu | attributes

  if (view === "attributes") {
    return (
      <div className="shape-menu shape-menu-attrs">
        <dl className="fp-attrs">
          <dt>class</dt><dd className="mono">{annotation.class_name.replace(/_/g, " ")}</dd>
          <dt>area</dt><dd className="mono">{fmtArea(ringAreaLonLat(annotation.points_lonlat))}</dd>
          <dt>vertices</dt><dd className="mono">{annotation.points_lonlat.length}</dd>
          <dt>id</dt><dd className="mono">{annotation.id}</dd>
        </dl>
        <button type="button" className="file-menu-item" onClick={() => setView("menu")}>Back</button>
      </div>
    );
  }
  return (
    <div className="shape-menu" role="menu" aria-label={`Options for this ${annotation.class_name.replace(/_/g, " ")}`}>
      <button type="button" role="menuitem" className="file-menu-item" onClick={onEditVertices}><IconPencil /> Edit vertices</button>
      <button type="button" role="menuitem" className="file-menu-item" onClick={onReshape}><IconReshape /> Reshape</button>
      <button type="button" role="menuitem" className="file-menu-item" onClick={onSplit}><IconSplit /> Split</button>
      <div className="file-menu-divider" />
      <button type="button" role="menuitem" className="file-menu-item" onClick={onZoomTo}><IconZoomTo /> Zoom to</button>
      <button type="button" role="menuitem" className="file-menu-item" onClick={onCopyCoordinates}>Copy coordinates</button>
      <button type="button" role="menuitem" className="file-menu-item" onClick={() => setView("attributes")}><IconDatabase /> Attributes</button>
      <div className="file-menu-divider" />
      <button type="button" role="menuitem" className="file-menu-item danger" onClick={onDelete}><IconTrash /> Delete</button>
    </div>
  );
}
