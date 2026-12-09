import test from "node:test";
import assert from "node:assert/strict";

import { parentOf } from "./tileMath.js";

test("a missing tile is the matching quarter of its parent", () => {
  assert.deepEqual(parentOf({ x: 5, y: 6, z: 19 }, 1), { x: 2, y: 3, z: 18, size: 200, left: -100, top: -0 });
  const p = parentOf({ x: 13, y: 6, z: 19 }, 2);              // 4 x 4 of the grandparent
  assert.equal(p.z, 17); assert.equal(p.size, 400); assert.equal(p.left, -100); assert.equal(p.top, -200);
});
