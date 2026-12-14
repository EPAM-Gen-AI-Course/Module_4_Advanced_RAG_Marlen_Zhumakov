import argparse
import re
import sys

import httpx
from dotenv import load_dotenv

from .embeddings import EmbeddingClient
from .ingest import load_paragraphs
from .lmstudio import LMStudioClient
from .store import SEARCH_LIMIT, SceneStore

WINDOW = 1  # paragraphs added on each side of a hit, inside the same scene
TRANSLATE_PROMPT = (
    "Translate the user's question about the folktale Aldar Kose's Magic Coat into natural English, "
    "as it would be phrased in the English text of the story. Write Aldar Kose for Алдар-Косе. "
    "Output only the translated question."
)


def search_query(question: str, http: httpx.Client) -> str:
    """The index is English: translate non-English questions before embedding them."""
    if not re.search("[а-яё]", question, re.IGNORECASE):
        return question
    messages = [{"role": "system", "content": TRANSLATE_PROMPT}, {"role": "user", "content": question}]
    return LMStudioClient(http).complete(messages, temperature=0, max_tokens=80)


def expand(hits: list[dict], window: int = WINDOW) -> list[dict]:
    """Small-to-big: grow each hit paragraph into a window and merge overlapping windows of a scene."""
    paragraphs = {p["paragraph_start"]: p for p in load_paragraphs()}
    covered: dict[int, float] = {}  # paragraph number -> best score of a hit whose window covers it
    for hit in hits:
        number = hit["paragraph_start"]
        for neighbour in range(number - window, number + window + 1):
            if neighbour in paragraphs and paragraphs[neighbour]["scene_id"] == hit["scene_id"]:
                covered[neighbour] = max(covered.get(neighbour, hit["score"]), hit["score"])
    spans: list[list[int]] = []
    for number in sorted(covered):
        if spans and spans[-1][-1] == number - 1 and paragraphs[number]["scene_id"] == paragraphs[number - 1]["scene_id"]:
            spans[-1].append(number)
        else:
            spans.append([number])
    spans.sort(key=lambda span: -max(covered[n] for n in span))
    return [
        {
            "id": f"{paragraphs[span[0]]['scene_id']}:{span[0]}-{span[-1]}",
            "scene_id": paragraphs[span[0]]["scene_id"], "title": paragraphs[span[0]]["title"],
            "source": paragraphs[span[0]]["source"], "paragraph_start": span[0], "paragraph_end": span[-1],
            "score": max(covered[n] for n in span),
            "text": "\n".join(paragraphs[n]["text"] for n in span),
        }
        for span in spans
    ]


if __debug__:  # self-check: overlapping windows of one scene merge; scene borders are respected
    _hits = [{"paragraph_start": n, "paragraph_end": n, "scene_id": s, "score": sc}
             for n, s, sc in ((20, "magic-coat", 0.9), (16, "magic-coat", 0.8), (18, "magic-coat", 0.7), (21, "trade", 0.6))]
    assert [c["id"] for c in expand(_hits)] == ["magic-coat:15-20", "trade:21-22"], [c["id"] for c in expand(_hits)]


def find_scenes(question: str, limit: int = SEARCH_LIMIT) -> list[dict]:
    question = question.strip()
    if not question:
        raise ValueError("Введи вопрос по сказке.")
    with httpx.Client(timeout=120, trust_env=False) as http:
        vector = EmbeddingClient(http).embed([search_query(question, http)])[0]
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
