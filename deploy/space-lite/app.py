"""
Syntra engine on a free Hugging Face Space (Gradio SDK, CPU basic).

The Space holds only this file, requirements.txt and README.md. At every start it
downloads the latest main from github.com/ALKAMELGIS/Syntra-AI and runs
deploy/space/app.py from it, so "Restart this Space" picks up new code.
The interface is served by GitHub Pages (alkamelgis.github.io/Syntra-AI), which calls this engine.
"""
import io
import os
import runpy
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
URL = "https://codeload.github.com/ALKAMELGIS/Syntra-AI/tar.gz/refs/heads/main"

os.environ.setdefault("SYNTRA_GRADIO_PAGE", "0")      # Pages calls this engine with cookies: no Gradio CORS layer
os.environ.setdefault("SYNTRA_DATA_DIR", str(HERE / "data"))
Path(os.environ["SYNTRA_DATA_DIR"]).mkdir(parents=True, exist_ok=True)

print("Downloading Syntra from GitHub …", flush=True)
data = urllib.request.urlopen(URL, timeout=180).read()
shutil.rmtree(SRC, ignore_errors=True)
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    try:
        t.extractall(SRC, filter="data")
    except TypeError:                  # Python before 3.11.4
        t.extractall(SRC)
root = next(SRC.iterdir())
shutil.copy(root / "deploy" / "space" / "app.py", root / "app.py")
sys.argv = [str(root / "app.py")]
runpy.run_path(str(root / "app.py"), run_name="__main__")
