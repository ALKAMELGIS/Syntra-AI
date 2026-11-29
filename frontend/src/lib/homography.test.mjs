import test from "node:test";
import assert from "node:assert/strict";
import { unitAt, pointAt } from "./homography.js";

const q = [{ x: 10, y: 20 }, { x: 110, y: 30 }, { x: 100, y: 140 }, { x: 0, y: 120 }];
test("unit square corners land on the quad and come back", () => {
  const near = (a, b) => Math.abs(a.x - b.x) < 1e-9 && Math.abs(a.y - b.y) < 1e-9;
  assert.ok(near(pointAt(q, 0, 0), q[0]) && near(pointAt(q, 1, 0), q[1]) && near(pointAt(q, 1, 1), q[2]) && near(pointAt(q, 0, 1), q[3]));
  const p = pointAt(q, 0.3, 0.7);
  const u = unitAt(q, p);
  assert.ok(Math.abs(u.x - 0.3) < 1e-9 && Math.abs(u.y - 0.7) < 1e-9);
  assert.equal(unitAt(q, { x: 500, y: 500 }), null);
});
