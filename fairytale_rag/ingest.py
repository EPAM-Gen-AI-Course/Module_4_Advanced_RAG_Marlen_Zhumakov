import json
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

from .embeddings import EmbeddingClient
from .store import SceneStore

DATASET = Path(__file__).resolve().parents[1] / "Data" / "scenes.jsonl"


def load_paragraphs() -> list[dict]:
    """Every paragraph of the story as its own chunk, keeping its scene and Word paragraph number."""
    scenes = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not scenes or len({scene["id"] for scene in scenes}) != len(scenes):
        raise ValueError("Датасет должен содержать сцены с уникальными ID.")
    paragraphs = []
    for scene in scenes:
        for offset, text in enumerate(scene["text"].split("\n")):
            number = scene["paragraph_start"] + offset
            paragraphs.append({
                "id": f"{scene['id']}:{number}", "scene_id": scene["id"], "title": scene["title"],
                "source": scene["source"], "paragraph_start": number, "paragraph_end": number, "text": text,
            })
    return paragraphs


def index_story() -> str:
    paragraphs = load_paragraphs()
    # The previous paragraph gives short dialogue lines ("Yes, yes, of course!") their speaker and topic.
    texts = [
        f"{p['title']}\n\n{prev['text'] + chr(10) if prev and prev['scene_id'] == p['scene_id'] else ''}{p['text']}"
        for prev, p in zip([None, *paragraphs], paragraphs)
    ]
    with httpx.Client(timeout=120, trust_env=False) as http:
        vectors = EmbeddingClient(http).embed(texts)
        store = SceneStore(http)
        store.upsert(paragraphs, vectors)
    return f"В коллекцию {store.collection} загружено абзацев — {len(paragraphs)}. Размерность — {len(vectors[0])}."


def main() -> None:
    load_dotenv()
    try:
        print(index_story())
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"Ошибка индексации. {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
