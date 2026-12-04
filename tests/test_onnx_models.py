"""ONNX runtime classes, with a fake tokenizer and session: no model download.

Ranking parity with the PyTorch path is checked on the real models by
`scripts/evaluate.py --runtime onnxruntime` (see eval/README.md).
"""

from types import SimpleNamespace

import numpy as np

from shl_rec.onnx_models import OnnxCrossEncoder, OnnxEmbedder


class FakeTokenizer:
    """One token per character, padded to the longest text in the batch."""

    def encode_batch(self, items):
        texts = [" ".join(i) if isinstance(i, tuple) else i for i in items]
        width = max(len(t) for t in texts)
        return [
            SimpleNamespace(
                ids=[ord(c) for c in t] + [0] * (width - len(t)),
                attention_mask=[1] * len(t) + [0] * (width - len(t)),
                type_ids=[0] * width,
            )
            for t in texts
        ]


class FakeSession:
    def __init__(self, fn, inputs=("input_ids", "attention_mask")):
        self.fn, self.inputs, self.feeds = fn, inputs, []

    def get_inputs(self):
        return [SimpleNamespace(name=n) for n in self.inputs]

    def run(self, _, feed):
        self.feeds.append(feed)
        return [self.fn(feed)]


def test_embedder_mean_pools_over_real_tokens_only_and_normalises():
    e = object.__new__(OnnxEmbedder)
    e.batch_size, e.query_prefix, e._tok = 8, "", FakeTokenizer()

    def hidden(feed):  # token vector = [1, char code]; padding tokens get a huge value
        ids = feed["input_ids"].astype(np.float32)
        out = np.stack([np.ones_like(ids), ids], axis=-1)
        out[feed["attention_mask"] == 0] = 1e6
        return out

    e._session = FakeSession(hidden)
    vecs = e.encode(["a", "abc"])  # "a" is padded to 3 tokens in this batch
    expected = np.array([[1.0, ord("a")], [1.0, (ord("a") + ord("b") + ord("c")) / 3]])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(vecs, expected, rtol=1e-6)  # padding did not leak in
    assert "token_type_ids" not in e._session.feeds[0]  # only inputs the model declares


def test_cross_encoder_restores_input_order_after_length_bucketing():
    ce = object.__new__(OnnxCrossEncoder)
    ce.batch_size, ce._tok = 2, FakeTokenizer()
    # logit = number of real tokens, so each document's score is predictable
    ce._session = FakeSession(lambda f: f["attention_mask"].sum(axis=1, keepdims=True))
    docs = ["xxxxxxxx", "x", "xxxx", "xx", "xxxxxx"]
    scores = ce.score("q", docs)
    assert scores.tolist() == [len("q x") - 1 + len(d) for d in docs]  # "q" + " " + doc
    assert len(ce._session.feeds) == 3  # 5 docs in batches of 2
    assert ce.score("q", []).shape == (0,)
