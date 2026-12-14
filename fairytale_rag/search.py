import argparse
import sys

import httpx
from dotenv import load_dotenv

from .embeddings import EmbeddingClient
from .store import SEARCH_LIMIT, SceneStore


def find_scenes(question: str, limit: int = SEARCH_LIMIT) -> list[dict]:
    question = question.strip()
    if not question:
        raise ValueError("Введи вопрос по сказке.")
    with httpx.Client(timeout=120, trust_env=False) as http:
        vector = EmbeddingClient(http).embed([question])[0]
        return SceneStore(http).search(vector, limit)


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
