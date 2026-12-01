"""Build the retrieval index from the catalog CSV.

Usage: python scripts/build_index.py
Indexing runs offline, separate from serving: the API only loads a prebuilt
index, which keeps startup fast and the build reproducible.
"""

import logging
import time

from shl_rec.config import get_settings
from shl_rec.data import load_catalog
from shl_rec.index import DenseIndex, SentenceTransformerEmbedder


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # silence HF download chatter
    s = get_settings()
    t0 = time.perf_counter()
    catalog = load_catalog(s.catalog_path)
    embedder = SentenceTransformerEmbedder(s.embedding_model)
    index = DenseIndex.build(embedder, catalog)
    index.save(s.index_dir)
    logging.info(
        "Indexed %d assessments into %s in %.1fs (%s)",
        len(catalog), s.index_dir, time.perf_counter() - t0, index.meta,
    )


if __name__ == "__main__":
    main()
