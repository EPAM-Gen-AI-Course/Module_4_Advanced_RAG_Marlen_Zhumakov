import json
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

from .embeddings import EmbeddingClient
from .store import SceneStore

DATASET = Path(__file__).resolve().parents[1] / "Data" / "scenes.jsonl"


def index_story() -> str:
    scenes = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not scenes or len({scene["id"] for scene in scenes}) != len(scenes):
        raise ValueError("Датасет должен содержать сцены с уникальными ID.")
    texts = [f"{scene['title']}\n\n{scene['text']}" for scene in scenes]
    with httpx.Client(timeout=120, trust_env=False) as http:
        vectors = EmbeddingClient(http).embed(texts)
        store = SceneStore(http)
        store.upsert(scenes, vectors)
    return f"В коллекцию {store.collection} загружено сцен — {len(scenes)}. Размерность — {len(vectors[0])}."


def main() -> None:
    load_dotenv()
    try:
        print(index_story())
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"Ошибка индексации. {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
