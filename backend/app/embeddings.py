"""Local embeddings with FastEmbed (ONNX runtime, runs on CPU, no API key).

bge models are trained with different prefixes for queries vs. passages, so
FastEmbed exposes `query_embed` and `passage_embed` separately.
"""

from __future__ import annotations

import threading

from fastembed import TextEmbedding


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()

    @property
    def model(self) -> TextEmbedding:
        with self._lock:
            if self._model is None:
                self._model = TextEmbedding(self.model_name)
            return self._model

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [v.tolist() for v in self.model.passage_embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()
