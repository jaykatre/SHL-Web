"""PyTorch-free inference: the same two models, run with ONNX Runtime and `tokenizers`.

Why: PyTorch and sentence-transformers are ~2 GB installed and ~700 MB+ resident,
which does not fit a 512 MB free host. Both models publish official ONNX exports,
and inference needs only a tokenizer plus a forward pass, so ~100 lines replace the
heavy stack. `scripts/evaluate.py --runtime ...` checks that rankings match the
PyTorch path (eval/README.md).

Each class mirrors its sentence-transformers counterpart:
- OnnxEmbedder: mean pooling over non-padding tokens, then L2 normalisation, with the
  model's max_seq_length truncation (all-MiniLM-L6-v2: 256 tokens).
- OnnxCrossEncoder: one logit per (query, document) pair, truncated to max_length,
  with the same length-bucketed batching as rerank.CrossEncoderReranker.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .index import QUERY_PREFIXES


def _download(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    try:  # cached copy first: works offline, and skips a network round trip
        return hf_hub_download(repo, filename, local_files_only=True)
    except Exception:
        return hf_hub_download(repo, filename)


def _read_json(repo: str, filename: str) -> dict:
    return json.loads(Path(_download(repo, filename)).read_text(encoding="utf-8"))


def _session(path: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # ONNX Runtime sizes its thread pool from the host's visible cores, but a container
    # may get a fraction of one core (Render free: 0.1 CPU). Then the extra threads only
    # fight over that slice, so ONNX_THREADS=1 is much faster there. 0 = automatic.
    threads = int(os.environ.get("ONNX_THREADS", "0"))
    if threads > 0:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def _tokenizer(repo: str, max_length: int):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(_download(repo, "tokenizer.json"))
    tok.enable_truncation(max_length=max_length)
    tok.enable_padding()  # pad each batch to its longest sequence
    return tok


def _feed(session, encodings) -> dict[str, np.ndarray]:
    arrays = {
        "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
        "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
    }
    wanted = {i.name for i in session.get_inputs()}
    return {k: v for k, v in arrays.items() if k in wanted}


class OnnxEmbedder:
    """Drop-in for index.SentenceTransformerEmbedder (mean-pooling models)."""

    def __init__(self, model_name: str, onnx_file: str = "onnx/model.onnx", batch_size: int = 32):
        self.name = model_name
        self.query_prefix = QUERY_PREFIXES.get(model_name, "")
        self.batch_size = batch_size
        cfg = _read_json(model_name, "sentence_bert_config.json")
        pooling = _read_json(model_name, "1_Pooling/config.json")
        if not pooling.get("pooling_mode_mean_tokens"):
            raise ValueError(f"{model_name}: only mean pooling is implemented for ONNX")
        self._tok = _tokenizer(model_name, cfg.get("max_seq_length", 256))
        self._session = _session(_download(model_name, onnx_file))

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        texts = list(texts)
        for i in range(0, len(texts), self.batch_size):
            enc = self._tok.encode_batch(texts[i : i + self.batch_size])
            feed = _feed(self._session, enc)
            hidden = self._session.run(None, feed)[0]  # (batch, seq, dim)
            mask = feed["attention_mask"][..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            out.append(pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None))
        if not out:
            return np.zeros((0, 0), dtype="float32")
        return np.concatenate(out).astype("float32")

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([self.query_prefix + text])[0]


class OnnxCrossEncoder:
    """Drop-in for rerank.CrossEncoderReranker: raw logits, one per document."""

    def __init__(
        self,
        model_name: str,
        onnx_file: str = "onnx/model_quint8_avx2.onnx",
        max_length: int = 512,
        batch_size: int = 8,
    ):
        self.name = f"{model_name} [{onnx_file}, onnxruntime]"
        self.batch_size = batch_size
        self._tok = _tokenizer(model_name, max_length)
        self._session = _session(_download(model_name, onnx_file))

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        if not documents:
            return np.zeros(0, dtype="float32")
        # Length bucketing (see rerank.CrossEncoderReranker.score): sort by length so
        # each small batch pads only a little; results go back in input order.
        order = sorted(range(len(documents)), key=lambda i: len(documents[i]))
        sorted_scores = []
        for i in range(0, len(order), self.batch_size):
            batch = [(query, documents[j]) for j in order[i : i + self.batch_size]]
            logits = self._session.run(None, _feed(self._session, self._tok.encode_batch(batch)))[0]
            sorted_scores.append(np.asarray(logits, dtype="float32").reshape(len(batch), -1)[:, 0])
        flat = np.concatenate(sorted_scores)
        scores = np.empty_like(flat)
        scores[order] = flat
        return scores
