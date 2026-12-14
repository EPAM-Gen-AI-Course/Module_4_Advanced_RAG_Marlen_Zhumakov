import argparse
import sys

import httpx
from dotenv import load_dotenv

from .embeddings import EmbeddingClient
from .ingest import load_paragraphs
from .store import SEARCH_LIMIT, SceneStore

WINDOW = 1  # paragraphs added on each side of a hit, inside the same scene


def expand(hits: list[dict], window: int = WINDOW) -> list[dict]:
    """Small-to-big: grow each hit paragraph into a window and merge overlapping windows of a scene."""
    paragraphs = {p["paragraph_start"]: p for p in load_paragraphs()}
    spans: list[dict] = []
    for hit in hits:
        scene = hit["scene_id"]
        start, end = hit["paragraph_start"], hit["paragraph_end"]
        while start - 1 in paragraphs and paragraphs[start - 1]["scene_id"] == scene and hit["paragraph_start"] - start < window:
            start -= 1
        while end + 1 in paragraphs and paragraphs[end + 1]["scene_id"] == scene and end - hit["paragraph_end"] < window:
            end += 1
        same = next((s for s in spans if s["scene_id"] == scene and s["start"] <= end + 1 and start <= s["end"] + 1), None)
        if same:
            same["start"], same["end"] = min(same["start"], start), max(same["end"], end)
        else:
            spans.append({"scene_id": scene, "start": start, "end": end, "score": hit["score"], "title": hit["title"],
                          "source": hit["source"]})
    return [
        {
            "id": f"{s['scene_id']}:{s['start']}-{s['end']}", "scene_id": s["scene_id"], "title": s["title"],
            "source": s["source"], "paragraph_start": s["start"], "paragraph_end": s["end"], "score": s["score"],
            "text": "\n".join(paragraphs[n]["text"] for n in range(s["start"], s["end"] + 1)),
        }
        for s in spans
    ]


def find_scenes(question: str, limit: int = SEARCH_LIMIT) -> list[dict]:
    question = question.strip()
    if not question:
        raise ValueError("Введи вопрос по сказке.")
    with httpx.Client(timeout=120, trust_env=False) as http:
        vector = EmbeddingClient(http).embed([question])[0]
        return expand(SceneStore(http).search(vector, limit))


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторный поиск по сказке Aldar Kose’s Magic Coat.")
    parser.add_argument("question", help="Вопрос на русском или английском.")
    args = parser.parse_args()
    load_dotenv()
    try:
        for scene in find_scenes(args.question):
            print(f"[{scene['id']}] {scene['title']} ({scene['score']:.3f})")
            print(f"{scene['source']}, абзацы {scene['paragraph_start']}–{scene['paragraph_end']}")
            print(scene["text"], end="\n\n")
    except (KeyError, RuntimeError, ValueError) as error:
        print(f"Ошибка поиска. {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
