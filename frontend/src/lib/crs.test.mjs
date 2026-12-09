import test from "node:test";
import assert from "node:assert/strict";
import { crsLabel } from "./crs.js";

const COMPD = 'COMPD_CS["WGS 84 / Pseudo-Mercator + EGM96 height",PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],PROJECTION["Mercator_1SP"],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","3857"]],VERT_CS["EGM96 height",VERT_DATUM["EGM96 geoid",2005,AUTHORITY["EPSG","5171"]],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","5773"]]]';
test("a CRS becomes a short label", () => {
  assert.equal(crsLabel("EPSG:32640"), "EPSG:32640");
  assert.equal(crsLabel(COMPD), "EPSG:3857");
  assert.equal(crsLabel('PROJCS["My local grid",GEOGCS["x",DATUM["y"]],UNIT["metre",1]]'), "My local grid");
  assert.equal(crsLabel(null), "");
});
