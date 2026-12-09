// A CRS as a short label: "EPSG:32640" as it is; a WKT (often a compound one from
// drone software) as its EPSG code, else its name. The full text goes in a title.
export function crsLabel(crs) {
  if (!crs) return "";
  const s = String(crs).trim();
  if (/^[A-Z]+:\d+$/i.test(s)) return s.toUpperCase();
  // the horizontal part's code: the first PROJCS/GEOGCS block's own AUTHORITY
  const head = s.match(/^(?:COMPD_CS\[[^,]*,)?(PROJCS|GEOGCS)\[/);
  if (head) {
    const start = s.indexOf(head[1] + "[");
    let depth = 0;
    for (let i = start; i < s.length; i++) {
      if (s[i] === "[") depth++;
      else if (s[i] === "]" && --depth === 0) {
        const block = s.slice(start, i + 1);
        const own = block.match(/AUTHORITY\["EPSG","(\d+)"\]\]$/);
        if (own) return `EPSG:${own[1]}`;
        break;
      }
    }
  }
  const name = s.match(/^[A-Z_]+\["([^"]+)"/);
  return name ? name[1] : s.slice(0, 32);
}
