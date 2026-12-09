// npm run dev: the interface on port 5291, or, when Syntra already runs there,
// say so and where to open it instead of Vite's "Port 5291 is already in use".
import { spawn } from "node:child_process";
import net from "node:net";

const PORT = 5291;
const busy = await new Promise((done) => {
  const s = net.connect({ port: PORT, host: "127.0.0.1" });
  s.once("connect", () => { s.destroy(); done(true); });
  s.once("error", () => done(false));
  s.setTimeout(800, () => { s.destroy(); done(false); });
});

if (busy) {
  let syntra = false;
  try { syntra = /Syntra/i.test(await (await fetch(`http://127.0.0.1:${PORT}/`)).text()); } catch { /* something else */ }
  console.log(syntra
    ? `\nSyntra is already running: open http://localhost:${PORT}\nTo restart it with the latest code, run start-local.bat.\n`
    : `\nPort ${PORT} is used by another program. Close it, or run start-local.bat, which frees the port.\n`);
  process.exit(0);
}
const vite = spawn(process.execPath, ["node_modules/vite/bin/vite.js", ...process.argv.slice(2)], { stdio: "inherit" });
vite.on("exit", (code) => process.exit(code ?? 0));
