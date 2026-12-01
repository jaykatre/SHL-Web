"""Streamlit UI (Phase 0: functional fixes only; full redesign in the UI phase).

Run: streamlit run ui/streamlit_app.py
"""

import streamlit as st

from shl_rec.config import get_settings
from shl_rec.generate import Explanation, GroundingReport
from shl_rec.llm import make_client
from shl_rec.recommender import Recommender

st.set_page_config(page_title="SHL Assessment Recommender", page_icon="🔍")


@st.cache_resource(show_spinner="Loading models (first start can take ~2 minutes)...")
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
    )
    rec.llm = make_client(s)  # None without GEMINI_API_KEY: retrieval-only mode
    rec.use_query_understanding = s.query_understanding
    return rec


st.title("🔍 SHL Assessment Recommendation Engine")
st.caption("Describe a role or paste a job description to get matching SHL assessments.")

rec = load_recommender()
settings = get_settings()
st.session_state.setdefault("llm_queries", 0)
llm_allowed = rec.llm is not None and not rec.llm.budget_exhausted
session_left = settings.session_query_limit - st.session_state.llm_queries
if rec.llm is not None and rec.llm.budget_exhausted:
    st.warning("Today's AI explanation budget is used up. Ranking still works fully; "
               "explanations return at 00:00 UTC.")
elif rec.llm is not None and session_left <= 0:
    st.info("You've reached this session's limit for AI explanations; "
            "ranked results still work.")

query = st.text_area(
    "Job description or keywords",
    placeholder="Java developer who works with business teams, under 40 minutes",
)
top_k = st.slider("Number of recommendations", 1, 10, 5)

if st.button("Recommend", type="primary", disabled=not query.strip()):
    use_llm = llm_allowed and session_left > 0
    if use_llm:
        st.session_state.llm_queries += 1
    result = rec.recommend(query.strip(), top_k, use_llm=use_llm)
    f = result.filters
    if not f.is_empty():
        st.info(
            "Filters read from your query: "
            + (f"max {f.max_duration} min " if f.max_duration else "")
            + ("· remote testing only" if f.remote_only else "")
        )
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
    t = result.timings_ms
    st.caption(
        f"Retrieved in {t.get('total', 0):.0f} ms "
        f"(rerank {t.get('rerank', 0):.0f} ms over the top {rec.rerank_k} hybrid candidates)"
        if rec.reranker else f"Retrieved in {t.get('total', 0):.0f} ms (no reranker)"
    )
    slots = {}
    for r in result.recommendations:
        a = r.assessment
        with st.container(border=True):
            st.markdown(f"**[{a.name}]({a.url})**")
            if rec.reranker:
                moved = r.signals.get("stage1_rank")
                st.progress(
                    min(max(r.score, 0.0), 1.0),
                    text=f"Relevance {r.score:.2f}"
                    + (f" · stage-1 rank #{moved}" if moved else ""),
                )
            st.write(a.description)
            mins = a.duration_minutes
            duration = f"{mins} min" if mins is not None else "not listed"
            st.caption(
                f"⏱ {duration} · Remote: {'Yes' if a.remote_testing else 'No'} · "
                f"Adaptive: {'Yes' if a.adaptive_irt else 'No'} · {', '.join(a.test_type_names)}"
            )
            if r.live_page:
                st.caption(f"🔗 Current SHL page: [{r.live_page.title}]({r.live_page.url})")
            slots[a.id] = st.empty()  # filled in as the explanation streams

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
