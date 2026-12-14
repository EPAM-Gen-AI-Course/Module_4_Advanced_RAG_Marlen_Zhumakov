import os

import httpx

from .lmstudio import LMStudioClient


class EmbeddingClient:
    def __init__(self, http: httpx.Client):
        self.client = LMStudioClient(http)
        self.model = os.getenv("LM_STUDIO_EMBEDDING_MODEL", "aldar-embed")

    def embed(self, texts: list[str]) -> list[list[float]]:
        result = self.client.post("embeddings", self.model, {"input": texts})
        try:
            data = sorted(result["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in data]
        except (KeyError, TypeError) as error:
            raise RuntimeError("LM Studio вернул некорректные эмбеддинги.") from error
        if [item["index"] for item in data] != list(range(len(texts))):
            raise RuntimeError("LM Studio вернул неполный ответ с эмбеддингами.")
        if not vectors or not vectors[0] or any(
            not isinstance(vector, list) or len(vector) != len(vectors[0]) for vector in vectors
        ):
            raise RuntimeError("Эмбеддинги пусты или имеют разную размерность.")
        return vectors
