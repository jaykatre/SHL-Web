"""Streamlit UI (Phase 0: functional fixes only; full redesign in the UI phase).

Run: streamlit run ui/streamlit_app.py
"""

import streamlit as st

from shl_rec.config import get_settings
from shl_rec.recommender import Recommender

st.set_page_config(page_title="SHL Assessment Recommender", page_icon="🔍")


@st.cache_resource(show_spinner="Loading models (first run only)...")
def load_recommender() -> Recommender:
    # Cached across reruns and sessions. v1 reloaded the model on every interaction.
    s = get_settings()
    return Recommender.from_paths(
        s.catalog_path,
        s.index_dir,
        s.embedding_model,
        s.live_data_path,
        mode=s.retrieval_mode,
        reranker_model=s.reranker_model or None,
        rerank_k=s.rerank_k,
        reranker_backend=s.reranker_backend,
        reranker_onnx_file=s.reranker_onnx_file,
    )


st.title("🔍 SHL Assessment Recommendation Engine")
st.caption("Describe a role or paste a job description to get matching SHL assessments.")

rec = load_recommender()
query = st.text_area(
    "Job description or keywords",
    placeholder="Java developer who works with business teams, under 40 minutes",
)
top_k = st.slider("Number of recommendations", 1, 10, 5)

if st.button("Recommend", type="primary", disabled=not query.strip()):
    result = rec.recommend(query.strip(), top_k)
    f = result.filters
    if not f.is_empty():
        st.info(
            "Filters read from your query: "
            + (f"max {f.max_duration} min " if f.max_duration else "")
            + ("· remote testing only" if f.remote_only else "")
        )
    t = result.timings_ms
    st.caption(
        f"Retrieved in {t.get('total', 0):.0f} ms "
        f"(rerank {t.get('rerank', 0):.0f} ms over the top {rec.rerank_k} hybrid candidates)"
        if rec.reranker else f"Retrieved in {t.get('total', 0):.0f} ms (no reranker)"
    )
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
