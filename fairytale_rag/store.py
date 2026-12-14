import os
from urllib.parse import quote
from uuid import NAMESPACE_URL, uuid5

import httpx

SEARCH_LIMIT = 5


class SceneStore:
    def __init__(self, http: httpx.Client):
        self.http = http
        base_url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
        self.collection = os.getenv("QDRANT_COLLECTION", "aldar_kose_paragraphs")
        self.url = f"{base_url}/collections/{quote(self.collection, safe='')}"

    def request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self.http.request(method, self.url + path, **kwargs)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status == 409 and method == "PUT" and not path:
                return {}  # A concurrent import already created the collection.
            if status == 404 and path == "/points/query":
                raise RuntimeError("Коллекция не найдена. Выполни python -m fairytale_rag.ingest.") from error
            raise RuntimeError(f"Qdrant вернул HTTP {status} ({method} {path or '/'}).") from error
        except httpx.RequestError as error:
            raise RuntimeError("Не удалось подключиться к Qdrant. Проверь, запущен ли контейнер.") from error
        return response.json()

    def upsert(self, scenes: list[dict], vectors: list[list[float]]) -> None:
        points = [
            {
                "id": str(uuid5(NAMESPACE_URL, f"aldar-kose/{scene['id']}")),
                "vector": vector,
                "payload": scene,
            }
            for scene, vector in zip(scenes, vectors, strict=True)
        ]
        if not self.request("GET", "/exists")["result"]["exists"]:
            self.request("PUT", "", json={"vectors": {"size": len(vectors[0]), "distance": "Cosine"}})
        self.request("PUT", "/points", params={"wait": "true"}, json={"points": points})

    def search(self, vector: list[float], limit: int = SEARCH_LIMIT) -> list[dict]:
        result = self.request(
            "POST", "/points/query",
            json={"query": vector, "limit": limit, "with_payload": True},
        )["result"]
        return [point["payload"] | {"score": point["score"]} for point in result["points"]]
