# Free Hugging Face Space for the engine

Space: https://huggingface.co/spaces/Alkamelgis/syntra-engine (Gradio SDK, ZeroGPU free tier, public).
It holds only `app.py` and `requirements.txt` from this folder (plus the generated README).
At each start `app.py` downloads main from GitHub and runs `deploy/space/app.py`, so
"Restart this Space" deploys new code. GitHub Pages (`deploy-pages.yml`) points the
interface at https://alkamelgis-syntra-engine.hf.space/api.

Secrets: SYNTRA_OWNER_EMAIL (owner account). Optional for keeping data across restarts:
SYNTRA_SYNC_REPO + HF_TOKEN (see deploy/space/app.py).
