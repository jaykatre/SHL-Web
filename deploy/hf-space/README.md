---
title: SHL Assessment Recommender API
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.17.3
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Recommends SHL assessments for a role or job description
---

# SHL Assessment Recommender API

Public API for the [SHL Assessment Recommender](https://github.com/jaykatre/SHL-Web):
hybrid retrieval with cross-encoder reranking, plus optional Gemini explanations.

- `GET /docs`: interactive documentation (opens by default)
- `POST /recommend`, e.g. `{"query": "Java developer who works with business teams", "top_k": 5}`.
  Add `"explain": true` for an LLM explanation per result.
- `POST /recommend/stream`: Server-Sent Events, results first, then explanations
- `GET /health`
- `/ui`: a minimal web UI

Limit: 30 requests per minute per client. The main web UI is at
https://shl-web-ixdpdgabbsrz6abm3ua3hq.streamlit.app/
