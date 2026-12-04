"""Build the retrieval index from the catalog CSV.

Usage: python scripts/build_index.py [--model BAAI/bge-small-en-v1.5]
Indexing runs offline, separate from serving: the API only loads a prebuilt
index, which keeps startup fast and the build reproducible. Each embedding model
gets its own directory under artifacts/index/.
"""

import argparse
import logging
import time

from shl_rec.config import get_settings
from shl_rec.data import load_catalog
from shl_rec.index import DenseIndex, index_path
from shl_rec.recommender import make_embedder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="embedding model (default: EMBEDDING_MODEL setting)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # silence HF download chatter

    s = get_settings()
    model = args.model or s.embedding_model
    t0 = time.perf_counter()
    catalog = load_catalog(s.catalog_path)
    index = DenseIndex.build(make_embedder(model, s.model_runtime), catalog)
    out = index_path(s.index_dir, model)
    index.save(out)
    logging.info(
        "Indexed %d assessments into %s in %.1fs (%s)",
        len(catalog), out, time.perf_counter() - t0, index.meta,
    )


if __name__ == "__main__":
    main()
