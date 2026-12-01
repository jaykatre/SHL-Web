from dataclasses import replace

import pytest

from shl_rec.index import DenseIndex, StaleIndexError


def test_save_load_roundtrip(tmp_path, catalog, embedder):
    built = DenseIndex.build(embedder, catalog)
    built.save(tmp_path)
    loaded = DenseIndex.load(tmp_path, catalog, embedder)
    q = embedder.encode(["java programming knowledge test"])[0]
    assert built.search(q, 5) == loaded.search(q, 5)


def test_stale_index_is_rejected(tmp_path, catalog, embedder):
    DenseIndex.build(embedder, catalog).save(tmp_path)
    changed = [replace(catalog[0], description="edited"), *catalog[1:]]
    with pytest.raises(StaleIndexError):
        DenseIndex.load(tmp_path, changed, embedder)


def test_search_returns_ids_and_sorted_scores(catalog, embedder):
    idx = DenseIndex.build(embedder, catalog)
    hits = idx.search(embedder.encode([".NET Framework"])[0], 10)
    assert len(hits) == 10
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0][0] in {a.id for a in catalog}
