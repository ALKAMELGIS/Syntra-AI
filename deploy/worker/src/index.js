// Syntra AI no longer runs on hosted infrastructure: the engine (FastAPI +
// GDAL/rasterio) runs only on the owner's own computer now (docs/SETUP.md --
// start-local.bat, http://localhost:5291), and the Render service this
// Worker used to proxy to (syntra-ai-engine.onrender.com) has been
// suspended. Proxying to a suspended backend would just forward every
// request into an error, so this answers directly instead: a short notice,
// no network call out.
export default {
  async fetch() {
    return new Response(
      `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Syntra AI</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { font: 16px/1.5 system-ui, sans-serif; background: #111; color: #e8e8e8;
         display: flex; min-height: 100vh; align-items: center; justify-content: center; margin: 0; }
  main { max-width: 32em; padding: 2em; }
  code { background: #222; padding: 0.15em 0.4em; border-radius: 4px; }
</style>
</head>
<body>
<main>
<h1>Syntra AI now runs locally</h1>
<p>This system no longer runs on a public server. It runs only on its owner's
own computer: see <code>docs/SETUP.md</code> in the repository, run
<code>start-local.bat</code>, then open
<code>http://localhost:5291</code> on that machine.</p>
</main>
</body>
</html>`,
      { status: 404, headers: { "content-type": "text/html; charset=utf-8" } },
    );
  },
};
