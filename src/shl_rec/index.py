"""Dense (embedding) index over the catalog.

Embeddings are L2-normalised and stored in a FAISS `IndexFlatIP`. For unit vectors,
inner product equals cosine similarity, so scores fall in [-1, 1] and are easy to
read. A flat (exact) index fits this scale: 377 vectors x 384 dims is about 0.5 MB,
and a brute-force search takes microseconds. Approximate indexes like IVF or HNSW
only pay off at ~10^5 vectors or more.

Assessment IDs are stored next to the vectors, and a catalog fingerprint is saved
in meta.json. If the CSV changes without the index being rebuilt, loading fails
loudly instead of silently returning the wrong rows. v1 relied on CSV row order.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from .data import Assessment, catalog_fingerprint


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Embed documents: float32 array (n, dim) with L2-normalised rows."""
        ...

    def encode_query(self, text: str) -> np.ndarray:
        """Embed one search query: float32 vector (dim,)."""
        ...


# Asymmetric models are trained with an instruction prefix on the *query* side
# only. Leaving it off quietly costs retrieval quality.
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


def index_path(index_dir: Path, model_name: str) -> Path:
    """One index directory per embedding model, so models can be compared side by side."""
    return index_dir / model_name.replace("/", "__")


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.name = model_name
        self.query_prefix = QUERY_PREFIXES.get(model_name, "")
        self._model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, batch_size=64
        )
        return np.asarray(vecs, dtype="float32")

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([self.query_prefix + text])[0]


class StaleIndexError(RuntimeError):
    pass


class DenseIndex:
    def __init__(self, index: faiss.Index, ids: list[str], meta: dict):
        self._index = index
        self.ids = ids
        self.meta = meta

    @classmethod
    def build(cls, embedder: Embedder, catalog: list[Assessment]) -> DenseIndex:
        vecs = embedder.encode([a.to_document() for a in catalog])
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        meta = {
            "embedding_model": embedder.name,
            "dim": int(vecs.shape[1]),
            "count": len(catalog),
            "catalog_fingerprint": catalog_fingerprint(catalog),
        }
        return cls(index, [a.id for a in catalog], meta)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / "dense.faiss"))
        (directory / "ids.json").write_text(json.dumps(self.ids))
        (directory / "meta.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, directory: Path, catalog: list[Assessment], embedder: Embedder) -> DenseIndex:
        meta = json.loads((directory / "meta.json").read_text())
        stale = (
            meta.get("catalog_fingerprint") != catalog_fingerprint(catalog)
            or meta.get("embedding_model") != embedder.name
        )
        if stale:
            raise StaleIndexError(
                f"Index at {directory} was built for a different catalog or embedding model. "
                "Rebuild it with: python scripts/build_index.py"
            )
        index = faiss.read_index(str(directory / "dense.faiss"))
        ids = json.loads((directory / "ids.json").read_text())
        return cls(index, ids, meta)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        k = min(k, len(self.ids))
        scores, idxs = self._index.search(query_vec.reshape(1, -1).astype("float32"), k)
        return [(self.ids[i], float(s)) for i, s in zip(idxs[0], scores[0], strict=True) if i >= 0]
