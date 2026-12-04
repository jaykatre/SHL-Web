#!/bin/sh
# Container entrypoint. APP=ui (default): Streamlit UI. APP=api: FastAPI (/docs, /recommend).
# Both listen on $PORT (7860, the Hugging Face Spaces convention).
set -eu
PORT="${PORT:-7860}"
if [ "${APP:-ui}" = "api" ]; then
    exec uvicorn shl_rec.api:app --host 0.0.0.0 --port "$PORT" --proxy-headers \
        --forwarded-allow-ips='*'
fi
exec streamlit run ui/streamlit_app.py --server.port="$PORT" --server.address=0.0.0.0 \
    --server.headless=true --browser.gatherUsageStats=false
