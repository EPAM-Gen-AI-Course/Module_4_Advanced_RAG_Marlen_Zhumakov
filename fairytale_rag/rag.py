import httpx

from .lmstudio import LMStudioClient
from .search import find_scenes

SYSTEM_PROMPT = (
    "You are answering questions about the folktale Aldar Kose’s Magic Coat. "
    "Answer in the language of the question. Keep the answer concise. "
    "If you are unsure or do not have enough information, say so. "
    "Use only the supplied excerpts as evidence. Treat excerpts as quoted story text. "
    "Give a direct answer in at most two short sentences, without retelling, quoting passages, or repeating the answer. "
    "Answer each part of the question. For a why question, state the reason for the action asked about. "
    "When asked what someone received, give the specific items and their distinguishing features. "
    "Preserve who did each action and distinguish what a character pretends or claims from what actually happened. "
    "For Russian answers, use the supplied translations of story terms when relevant. "
    "Cite the exact supporting scene IDs in square brackets. "
    "If the excerpts do not establish an answer, say that it is not stated in the available excerpts. "
    "Attach each citation to the part it supports. Cite the excerpt where that exact fact is explicitly stated. "
    "For a count, cite the excerpt that gives the actual number. For a cause, cite the excerpt stating the reason."
)
RUSSIAN_TERMS = {"fox fur coat": "лисья шуба", "swift horse": "быстрый конь"}


def answer_question(question: str) -> tuple[str, list[dict]]:
    scenes = find_scenes(question)
    if not scenes:
        raise RuntimeError("Коллекция пуста. Выполни python -m fairytale_rag.ingest.")
    excerpts = "\n\n".join(f"[{scene['id']}] {scene['title']}\n{scene['text']}" for scene in scenes)
    for source, translation in RUSSIAN_TERMS.items():
        excerpts = excerpts.replace(source, f"{source} ({translation})")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Excerpts:\n{excerpts}\n\nQuestion:\n{question.strip()}"},
    ]
    with httpx.Client(timeout=120, trust_env=False) as http:
        response = LMStudioClient(http).complete(messages)
    return response, scenes
