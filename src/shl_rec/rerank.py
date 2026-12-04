"""Stage 2: cross-encoder reranking.

Bi-encoder vs cross-encoder:
- Stage 1's embedding model is a *bi-encoder*. It embeds the query and each
  document separately, and relevance is a dot product. Document vectors are
  precomputed, so search is one matrix multiply: fast, but the query and the
  document never "see" each other, so fine-grained matching is lost.
- A *cross-encoder* reads "[query] [SEP] [document]" as one sequence, so every
  query token attends to every document token. Much more accurate, but it needs
  a full transformer forward pass per (query, document) pair, with nothing to
  precompute.

Why rerank only the top k? Cost grows linearly with the number of candidates.
Scoring 30 pairs takes tens of milliseconds on CPU; scoring every document in a
large catalog for each query isn't feasible. Stage 1 narrows cheaply, stage 2
ranks precisely. The k cutoff is checked by also reranking the whole 377-item
catalog (see eval/README.md).

Scores: the models output a logit. We apply a sigmoid to get 0-1 for display.
It is a *relative* relevance signal, not a calibrated probability: 0.8 doesn't
mean "80% likely to be right".
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Reranker(Protocol):
    name: str

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        """Raw relevance logits, one per document (higher = more relevant)."""
        ...


class CrossEncoderReranker:
    """Cross-encoder on CPU, using PyTorch or ONNX Runtime.

    backend="onnx" with onnx_file="onnx/model_quint8_avx2.onnx" runs the int8-quantised
    export: weights stored as 8-bit integers instead of 32-bit floats, so it does ~4x less
    memory traffic and uses fast integer SIMD. AVX2 works on practically every x86 server,
    including free cloud CPUs. The quality cost is measured in eval/README.md, not assumed.
    """

    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        batch_size: int = 8,  # small batches + length sorting = little padding
        backend: str = "torch",
        onnx_file: str | None = None,
    ):
        import torch
        from sentence_transformers import CrossEncoder  # heavy import, keep lazy

        self.name = model_name + (f" [{onnx_file or backend}]" if backend != "torch" else "")
        self.batch_size = batch_size
        kwargs = {"backend": backend}
        if backend == "onnx" and onnx_file:
            kwargs["model_kwargs"] = {"file_name": onnx_file}
        # Identity activation: return raw logits; the sigmoid is applied in one
        # explicit place (to_display_score) instead of relying on a library default.
        self._model = CrossEncoder(
            model_name,
            device="cpu",
            max_length=max_length,
            activation_fn=torch.nn.Identity(),
            **kwargs,
        )

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        """Score all pairs, using length bucketing to avoid padding waste.

        A batch is padded to its *longest* pair. Pair lengths here run from ~40 to
        ~345 tokens (median 75), so one big batch spends most of its compute on
        padding. Sorting by length and using small batches groups similar lengths,
        so each batch pads only a little. The output is identical (padding is
        masked out), only faster. Results are put back in input order.
        """
        if not documents:
            return np.zeros(0, dtype="float32")
        order = sorted(range(len(documents)), key=lambda i: len(documents[i]))
        pairs = [(query, documents[i]) for i in order]
        sorted_scores = np.asarray(
            self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False),
            dtype="float32",
        ).reshape(-1)
        scores = np.empty_like(sorted_scores)
        scores[order] = sorted_scores
        return scores


def load_reranker(model_name: str, backend: str = "torch", onnx_file: str | None = None):
    """Load the configured backend; fall back to PyTorch so reranking never breaks the API."""
    import logging

    if backend == "onnx":
        try:
            # Loading ONNX by repo name lists the repo's files on the Hub, which fails
            # offline (or in a Hub outage) even when every file is cached. Load from the
            # local snapshot folder when there is one, so a baked Docker image needs no network.
            source = model_name
            try:
                from huggingface_hub import snapshot_download

                source = snapshot_download(model_name, local_files_only=True)
            except Exception:
                pass  # not cached yet: let sentence-transformers download it
            rr = CrossEncoderReranker(source, backend="onnx", onnx_file=onnx_file)
            rr.name = f"{model_name} [{onnx_file or 'onnx'}]"
            return rr
        except Exception as e:  # missing onnxruntime/optimum, no network for the file list, ...
            logging.getLogger(__name__).warning(
                "ONNX reranker unavailable (%s: %s); falling back to PyTorch",
                type(e).__name__, e,
            )
    return CrossEncoderReranker(model_name, backend="torch")


def to_display_score(logit: float) -> float:
    """Sigmoid -> [0, 1] for the UI. Monotonic, so ranking is unchanged."""
    return 1.0 / (1.0 + math.exp(-logit))
