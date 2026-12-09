// Which coarser tile holds a given tile, and where in it (CSS % of the tile).
export function parentOf(c, depth) {
  const k = 2 ** depth;
  const px = Math.floor(c.x / k), py = Math.floor(c.y / k);
  // the part of the parent this tile is, as CSS: size and offset in % of the tile
  return { x: px, y: py, z: c.z - depth, size: k * 100, left: -(c.x - px * k) * 100, top: -(c.y - py * k) * 100 };
}

