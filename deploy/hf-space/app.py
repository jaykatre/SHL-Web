"""Hugging Face Space (Gradio SDK): the public API, plus a small Gradio UI.

The Space holds only this file, requirements.txt and README.md. At startup it clones
the project repo for the code and data, builds the search index (about a minute on
the first start), then serves on port 7860:
  /          -> redirects to /docs (interactive API docs)
  /recommend, /recommend/stream, /health   the FastAPI service (rate limited)
  /ui        a minimal Gradio front end
Every restart re-clones main, so a Space restart deploys the latest code. A change to
requirements.txt needs a rebuild instead.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/jaykatre/SHL-Web"
ROOT = Path(__file__).resolve().parent / "shl-web"

if not ROOT.exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(ROOT)], check=True)
# Must be set before shl_rec.config is imported: it resolves data paths at import time.
os.environ.setdefault("SHL_PROJECT_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
(ROOT / "artifacts").mkdir(exist_ok=True)
if (ROOT / "eval" / "llm_cache.json").exists():  # warm LLM cache: eval queries answer instantly
    shutil.copy(ROOT / "eval" / "llm_cache.json", ROOT / "artifacts" / "llm_cache.json")

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402

from shl_rec.api import build_recommender, create_app, start_background_refresh  # noqa: E402
from shl_rec.config import get_settings  # noqa: E402
from shl_rec.generate import Explanation, GroundingReport  # noqa: E402
from shl_rec.retrieval import Filters  # noqa: E402

settings = get_settings()
rec = build_recommender(settings, build_index_if_missing=True)
if settings.live_refresh_on_startup:
    start_background_refresh(rec, settings.live_max_age_hours)
app = create_app(rec)


def render(result, reasons: dict[str, str], summary: str | None) -> str:
    lines = []
    for i, r in enumerate(result.recommendations, 1):
        a = r.assessment
        mins = f"{a.duration_minutes} min" if a.duration_minutes is not None else "duration n/a"
        lines.append(
            f"**{i}. [{a.name}]({a.url})**  \n{mins} · "
            f"{'remote' if a.remote_testing else 'on-site'} · {', '.join(a.test_type_names)}"
        )
        if a.id in reasons:
            lines.append(f"> *Why it fits:* {reasons[a.id]}")
    if summary:
        lines.append(f"**Suggested battery:** {summary}")
    return "\n\n".join(lines) or "No assessments match these filters."


def recommend(query: str, top_k: int, max_minutes: float, remote_only: bool):
    if not query.strip():
        yield "Type a role or job description first."
        return
    filters = Filters(max_duration=int(max_minutes) or None, remote_only=remote_only)
    result = rec.recommend(query.strip(), int(top_k), filters)
    reasons: dict[str, str] = {}
    summary = None
    yield render(result, reasons, summary)  # ranked results first, explanations stream in
    for event in rec.explain(result, GroundingReport()):
        if isinstance(event, Explanation):
            reasons[event.assessment_id] = event.reason
        else:
            summary = event.text
        yield render(result, reasons, summary)


with gr.Blocks(title="SHL Assessment Recommender") as demo:
    gr.Markdown(
        "# SHL Assessment Recommender\nAPI docs: [/docs](/docs) · "
        f"[Source]({REPO_URL})"
    )
    query = gr.Textbox(label="Job description or keywords", lines=3)
    with gr.Row():
        top_k = gr.Slider(1, 10, value=5, step=1, label="Results")
        max_minutes = gr.Slider(0, 90, value=0, step=5, label="Max minutes (0 = any)")
        remote_only = gr.Checkbox(label="Remote only")
    button = gr.Button("Recommend", variant="primary")
    output = gr.Markdown()
    button.click(recommend, [query, top_k, max_minutes, remote_only], output)

app = gr.mount_gradio_app(app, demo, path="/ui")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), proxy_headers=True,
                forwarded_allow_ips="*")
