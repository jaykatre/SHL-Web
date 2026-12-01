import hashlib
import re

import numpy as np
import pytest

from shl_rec.config import PROJECT_ROOT
from shl_rec.data import load_catalog
from shl_rec.index import DenseIndex
from shl_rec.recommender import Recommender

CATALOG_PATH = PROJECT_ROOT / "data" / "catalog_snapshot.csv"


class HashingEmbedder:
    """Deterministic bag-of-words embedder: no model download, so tests run in milliseconds.

    Texts that share words get similar vectors, which is enough to test the
    pipeline's plumbing without testing the ML model itself.
    """

    name = "test-hashing-embedder"
    dim = 256

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

    def encode_query(self, text):
        return self.encode([text])[0]


@pytest.fixture(scope="session")
def catalog():
    return load_catalog(CATALOG_PATH)


@pytest.fixture(scope="session")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="session")
def recommender(catalog, embedder):
    return Recommender(catalog, DenseIndex.build(embedder, catalog), embedder)
