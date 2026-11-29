// Projective maps between quadrilaterals: used to lay a picture on the map by its
// four corners (CSS matrix3d) and to find which picture pixel is under the cursor.

// 3x3 homography taking the unit square's corners (0,0) (1,0) (1,1) (0,1) to q[0..3]
function squareTo(q) {
  const [p0, p1, p2, p3] = q;
  const dx1 = p1.x - p2.x, dx2 = p3.x - p2.x, dy1 = p1.y - p2.y, dy2 = p3.y - p2.y;
  const sx = p0.x - p1.x + p2.x - p3.x, sy = p0.y - p1.y + p2.y - p3.y;
  const den = dx1 * dy2 - dx2 * dy1 || 1e-12;
  const g = (sx * dy2 - dx2 * sy) / den, h = (dx1 * sy - sx * dy1) / den;
  return [
    [p1.x - p0.x + g * p1.x, p3.x - p0.x + h * p3.x, p0.x],
    [p1.y - p0.y + g * p1.y, p3.y - p0.y + h * p3.y, p0.y],
    [g, h, 1],
  ];
}

function inv3(m) {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C || 1e-12;
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ];
}

const apply = (m, x, y) => {
  const w = m[2][0] * x + m[2][1] * y + m[2][2];
  return { x: (m[0][0] * x + m[0][1] * y + m[0][2]) / w, y: (m[1][0] * x + m[1][1] * y + m[1][2]) / w };
};

// CSS transform putting a w x h element's corners on q (points in its parent's pixels)
export function matrix3d(w, h, q) {
  const m = squareTo(q);
  // scale the element to the unit square first
  const t = [
    [m[0][0] / w, m[0][1] / h, m[0][2]],
    [m[1][0] / w, m[1][1] / h, m[1][2]],
    [m[2][0] / w, m[2][1] / h, m[2][2]],
  ];
  const v = [t[0][0], t[1][0], 0, t[2][0], t[0][1], t[1][1], 0, t[2][1], 0, 0, 1, 0, t[0][2], t[1][2], 0, t[2][2]];
  return `matrix3d(${v.join(",")})`;
}

// the picture position (0..1, 0..1) under point p, for the quad q; null outside
export function unitAt(q, p) {
  const u = apply(inv3(squareTo(q)), p.x, p.y);
  return u.x >= 0 && u.x <= 1 && u.y >= 0 && u.y <= 1 ? u : null;
}

// the point of the quad q at picture position (u, v) in 0..1
export function pointAt(q, u, v) {
  return apply(squareTo(q), u, v);
}
