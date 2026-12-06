"""Streamlit UI: the public demo.

Run: streamlit run ui/streamlit_app.py

The page renders in this order, so the visitor never stares at a blank screen:
  1. ranked results, about 0.5 s (query understanding is capped at a few seconds)
  2. a "why it fits" line per result, streamed in as Gemini writes them
"""

import csv
import html
import io
import sys
from pathlib import Path

# Import shl_rec from this checkout, not an installed copy. Streamlit Cloud installs
# the package once and reinstalls only when requirements.txt changes, so after a
# git push the installed copy would be stale while this UI file is new.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st

from shl_rec.config import get_settings
from shl_rec.data import TEST_TYPE_NAMES
from shl_rec.generate import Explanation, GroundingReport
from shl_rec.llm import make_client
from shl_rec.recommender import Recommender
from shl_rec.retrieval import Filters

REPO_URL = "https://github.com/jaykatre/SHL-Web"
API_URL = "https://shl-recommender-api-l02e.onrender.com/docs"
# One colour per SHL test type. Translucent backgrounds read well in light and dark mode.
TYPE_COLORS = {
    "A": "#2563EB", "B": "#9333EA", "C": "#0891B2", "D": "#CA8A04",
    "E": "#EA580C", "K": "#0F766E", "P": "#DB2777", "S": "#16A34A",
}
CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 860px;}
.hero h1 {font-size: 2.1rem; margin-bottom: 0.1rem;}
.hero p {opacity: 0.75; margin-top: 0;}
.card-title {font-size: 1.08rem; font-weight: 650; margin-bottom: 0.35rem;}
.card-title a {text-decoration: none;}
.card-title .rank {opacity: 0.55; margin-right: 0.35rem;}
.badges {display: flex; flex-wrap: wrap; gap: 0.35rem; margin-bottom: 0.5rem;}
.badge {font-size: 0.74rem; font-weight: 600; padding: 0.12rem 0.55rem; border-radius: 999px;
        border: 1px solid var(--c); color: var(--c);
        background: color-mix(in srgb, var(--c) 12%, transparent);}
.badge.neutral {--c: #64748B;}
.desc {font-size: 0.92rem; opacity: 0.88; margin-bottom: 0.4rem;}
.links {font-size: 0.8rem; opacity: 0.75;}
</style>
"""
EXAMPLES = {
    "Java developer":"Java developer who works with business teams, under 40 minutes",
    "Call center agent": "Customer service representative for a call center, "
    "good spoken English, remote",
    "Graduate analyst": "Graduate analyst at a bank: numerical reasoning and attention to detail",
    "Sales manager": "Sales manager who leads a team and negotiates with key accounts",
}
DESCRIPTION_CHARS = 260

st.set_page_config(page_title="SHL Assessment Recommender", page_icon="🔍", layout="centered")


@st.cache_resource(show_spinner="Loading models (first start after a deploy: ~2 minutes)...")
def load_recommender() -> Recommender:
    # Cached across reruns and sessions. v1 reloaded the model on every interaction.
    s = get_settings()
    rec = Recommender.from_paths(
        s.catalog_path,
        s.index_dir,
        s.embedding_model,
        s.live_data_path,
        mode=s.retrieval_mode,
        reranker_model=s.reranker_model or None,
        rerank_k=s.rerank_k,
        reranker_backend=s.reranker_backend,
        reranker_onnx_file=s.reranker_onnx_file,
        build_index_if_missing=True,  # Streamlit Cloud deploys from git, without artifacts/
        model_runtime=s.model_runtime,
    )
    rec.llm = make_client(s)  # None without GEMINI_API_KEY: retrieval-only mode
    rec.use_query_understanding = s.query_understanding
    rec.understand_budget_s = s.understand_budget_s
    return rec


def use_example(text: str) -> None:
    st.session_state.query = text


def archived(a) -> str:
    """Wayback Machine copy of the original page (same as Assessment.archived_url).

    Built here from a.url, because Streamlit Cloud keeps already-imported modules and
    cached objects across redeploys, so a new Assessment attribute can be missing
    until the app is rebooted.
    """
    return f"https://web.archive.org/web/20250101000000/{a.url}"


def short(text: str, n: int = DESCRIPTION_CHARS) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def badge(text: str, color: str | None = None) -> str:
    style = f' style="--c:{color}"' if color else ""
    cls = "badge" if color else "badge neutral"
    return f'<span class="{cls}"{style}>{html.escape(text)}</span>'


def card_html(rank: int, r) -> str:
    """Title, badges and description of one result (all catalog text escaped)."""
    a = r.assessment
    mins = a.duration_minutes
    badges = [badge(f"⏱ {mins} min" if mins is not None else "⏱ length not listed")]
    badges += [badge("🌐 Remote" if a.remote_testing else "On-site")]
    if a.adaptive_irt:
        badges.append(badge("Adaptive"))
    badges += [
        badge(TEST_TYPE_NAMES.get(code, code), TYPE_COLORS.get(code)) for code in a.test_types
    ]
    links = f'<a href="{html.escape(archived(a))}" target="_blank">Original page (archived)</a>'
    if r.live_page:
        links += (
            f' · Current SHL page: <a href="{html.escape(r.live_page.url)}" target="_blank">'
            f"{html.escape(r.live_page.title)}</a>"
        )
    return (
        f'<div class="card-title"><span class="rank">{rank}.</span>'
        f'<a href="{html.escape(archived(a))}" target="_blank">{html.escape(a.name)}</a></div>'
        f'<div class="badges">{"".join(badges)}</div>'
        f'<div class="desc">{html.escape(short(a.description))}</div>'
        f'<div class="links">🔗 {links}</div>'
    )


def shortlist_csv(recommendations) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["rank", "name", "minutes", "remote", "adaptive", "test types", "archived page"])
    for i, r in enumerate(recommendations, 1):
        a = r.assessment
        w.writerow([i, a.name, a.duration_minutes or "", "yes" if a.remote_testing else "no",
                    "yes" if a.adaptive_irt else "no", "; ".join(a.test_type_names), archived(a)])
    return buf.getvalue()


rec = load_recommender()
settings = get_settings()
st.session_state.setdefault("llm_queries", 0)
st.session_state.setdefault("query", "")
session_left = settings.session_query_limit - st.session_state.llm_queries
ai_configured = rec.llm is not None
ai_available = ai_configured and not rec.llm.budget_exhausted and session_left > 0

# ---------- sidebar: how it works ----------
with st.sidebar:
    st.header("How it works")
    st.markdown(
        f"""
1. **Query understanding** (Gemini) pulls out skills, level and limits.
2. **Hybrid retrieval**: dense embeddings (MiniLM) + BM25, merged by reciprocal rank fusion.
3. **Cross-encoder reranking** of the top {rec.rerank_k} (int8 ONNX, CPU).
4. **Grounded explanations** (Gemini), checked against the catalog. Citations
   outside the results are dropped.
"""
    )
    st.subheader("Evaluation")
    st.markdown(
        "On 60 labelled queries: **Recall@10 0.81**, **nDCG@10 0.79**. "
        "On long job descriptions, nDCG@10 rose **+32%** over v1."
    )
    st.subheader("AI status")
    if not ai_configured:
        st.warning("Gemini is not configured: ranking only.")
    elif rec.llm.budget_exhausted:
        st.warning("Today's shared AI budget is used up. Ranking still works fully.")
    elif session_left <= 0:
        st.info("This session's AI limit is reached. Ranking still works fully.")
    else:
        st.success(f"Gemini on · {session_left} AI-assisted searches left this session")
    st.caption(
        f"{len(rec.catalog)} assessments · [REST API]({API_URL}) · [Source code]({REPO_URL})"
    )

# ---------- input ----------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>🔍 SHL Assessment Recommender</h1>'
    "<p>Describe a role or paste a job description to get matching SHL assessments.</p></div>",
    unsafe_allow_html=True,
)
m1, m2, m3 = st.columns(3)
m1.metric("Assessments indexed", len(rec.catalog), border=True)
m2.metric("nDCG@10 (60 queries)", "0.79", "+32% on job descriptions", border=True)
m3.metric("Typical ranking time", "~0.5 s", border=True)

cols = st.columns(len(EXAMPLES))
for col, (label, text) in zip(cols, EXAMPLES.items(), strict=True):
    col.button(label, on_click=use_example, args=(text,), width="stretch")

query = st.text_area(
    "Job description or keywords",
    key="query",
    height=110,
    placeholder="e.g. Python backend engineer who mentors juniors, test under 45 minutes",
)
c1, c2, c3 = st.columns([2, 2, 1.4])
max_duration = c1.select_slider(
    "Max test duration",
    options=["Any", 10, 15, 20, 30, 40, 45, 60, 90],
    value="Any",
    help="A duration written in your text (e.g. 'under 30 minutes') is also understood.",
)
top_k = c2.slider("Results", 1, 10, 5)
c3.write("")  # align the checkbox with the sliders
remote_only = c3.checkbox("Remote only")

if not st.button("Recommend", type="primary", disabled=not query.strip()):
    st.stop()

# ---------- results ----------
use_llm = ai_available
if use_llm:
    st.session_state.llm_queries += 1
filters = Filters(
    max_duration=None if max_duration == "Any" else int(max_duration),
    remote_only=remote_only,
)
with st.spinner("Reading your request and ranking assessments..."):
    result = rec.recommend(query.strip(), top_k, filters, use_llm=use_llm)

f = result.filters
if not f.is_empty():
    parts = ([f"≤ {f.max_duration} min"] if f.max_duration else []) + (
        ["remote testing only"] if f.remote_only else []
    )
    st.info("Filters applied: " + " · ".join(parts))
if result.understanding:
    u = result.understanding
    with st.expander("How Gemini read your request"):
        st.write(f"**Search terms:** {u.search_keywords}")
        if u.technical_skills:
            st.write(f"**Technical skills:** {', '.join(u.technical_skills)}")
        if u.soft_skills:
            st.write(f"**Soft skills:** {', '.join(u.soft_skills)}")
        if u.job_level:
            st.write(f"**Level:** {u.job_level}")
elif result.understanding_timed_out:
    st.caption("⚡ Gemini was slow to respond, so these results are ranked on your words alone.")

t = result.timings_ms
timing = [f"ranked in {t.get('total', 0) - t.get('understand', 0):.0f} ms"]
if "understand" in t:
    timing.insert(0, f"query understanding {t['understand']:.0f} ms")
st.caption("⏱ " + " · ".join(timing))

if not result.recommendations:
    st.warning("No assessments match these filters. Try a longer duration or no remote filter.")
    st.stop()

cards_tab, table_tab = st.tabs(["Cards", "Table"])
slots = {}
with cards_tab:
    for rank, r in enumerate(result.recommendations, 1):
        with st.container(border=True):
            st.markdown(card_html(rank, r), unsafe_allow_html=True)
            slots[r.assessment.id] = st.empty()  # filled in as the explanation streams
with table_tab:
    st.dataframe(
        [
            {
                "Assessment": r.assessment.name,
                "Minutes": r.assessment.duration_minutes,
                "Remote": r.assessment.remote_testing,
                "Adaptive": r.assessment.adaptive_irt,
                "Test types": ", ".join(r.assessment.test_type_names),
                "Page": archived(r.assessment),
            }
            for r in result.recommendations
        ],
        column_config={"Page": st.column_config.LinkColumn("Page", display_text="archived page")},
        hide_index=True,
        width="stretch",
    )
st.download_button(
    "⬇ Download shortlist (CSV)",
    shortlist_csv(result.recommendations),
    file_name="shl_shortlist.csv",
    mime="text/csv",
)

# Results are on screen already; explanations stream into each card as Gemini writes them.
if use_llm:
    summary_slot = st.empty()
    for slot in slots.values():
        slot.caption("✍️ Writing explanation...")
    explained: set[str] = set()
    for event in rec.explain(result, GroundingReport()):
        if isinstance(event, Explanation):
            slots[event.assessment_id].success(f"**Why it fits:** {event.reason}")
            explained.add(event.assessment_id)
        else:
            summary_slot.info(f"**Suggested battery:** {event.text}")
    for aid, slot in slots.items():  # LLM failed or skipped one: clear the placeholder
        if aid not in explained:
            slot.empty()
    if not explained:
        st.caption("Gemini didn't return explanations this time; the ranking above is unaffected.")
elif not ai_configured:
    st.caption("AI explanations are off in this deployment (no Gemini key); ranking is unaffected.")
