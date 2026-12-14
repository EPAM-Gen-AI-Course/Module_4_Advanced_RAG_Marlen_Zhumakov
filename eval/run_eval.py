"""Measure Answer Correctness, Context Precision/Recall and latency of the RAG pipeline.

Usage: python -m eval.run_eval LABEL [--repeats 3] [--ks 1,2,3,4,5]
       python -m eval.run_eval LABEL --rescore   # re-score saved answers after a scorer fix
Writes eval/results/LABEL.json and prints a Markdown summary.
"""
import argparse
import json
import re
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv

from fairytale_rag.rag import answer_question
from fairytale_rag.search import find_scenes

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "eval" / "questions_v2.jsonl"
SCENES = ROOT / "Data" / "scenes.jsonl"
NOT_STATED = re.compile(
    r"(not (explicitly )?(stated|mentioned|specified|given|named|provided|say)|does not (say|state|mention|specify|name)|"
    r"doesn't (say|state|mention|specify)|no information|unknown|не указ|не упомина|не сказано|не назван|"
    r"не говорится|нет (информации|сведений|данных)|неизвестн)",
    re.IGNORECASE,
)


def words(text: str) -> int:
    return len(text.split())


def paragraph_words() -> dict[int, int]:
    """Word count of every paragraph of the Word document, keyed by paragraph number."""
    sizes = {}
    for line in SCENES.read_text(encoding="utf-8").splitlines():
        scene = json.loads(line)
        paragraphs = scene["text"].split("\n")
        assert len(paragraphs) == scene["paragraph_end"] - scene["paragraph_start"] + 1, scene["id"]
        for offset, paragraph in enumerate(paragraphs):
            sizes[scene["paragraph_start"] + offset] = words(paragraph)
    return sizes


def context_scores(chunks: list[dict], gold: list[int], sizes: dict[int, int]) -> tuple[float, float]:
    """Word-weighted precision and paragraph recall of the retrieved context against gold paragraphs."""
    covered = set()
    total = relevant = 0
    for chunk in chunks:
        for number in range(chunk["paragraph_start"], chunk["paragraph_end"] + 1):
            total += sizes[number]
            if number in gold:
                relevant += sizes[number]
                covered.add(number)
    return relevant / total if total else 0.0, len(covered) / len(gold)


def answer_score(item: dict, answer: str) -> float:
    if not item["answerable"]:
        return float(bool(NOT_STATED.search(answer)))
    hits = [bool(re.search(fact["pattern"], answer, re.IGNORECASE)) for fact in item["facts"]]
    return sum(hits) / len(hits)


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def summarise(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["answerable"]]
    return {
        "AC": mean(row["ac"] for row in rows),
        "AC_answerable": mean(row["ac"] for row in answerable),
        "refusal_accuracy": mean(row["ac"] for row in rows if not row["answerable"]),
        "false_refusals": sum(bool(NOT_STATED.search(row["answer"])) for row in answerable),
        "CP": mean(row["cp"] for row in answerable),
        "CR": mean(row["cr"] for row in answerable),
        "context_words": statistics.median(row["context_words"] for row in rows),
        "latency_s": statistics.median(row["latency_s"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ks", default="1,2,3,4,5")
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    load_dotenv()
    items = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = ROOT / "eval" / "results" / f"{args.label}.json"
    if args.rescore:
        saved = json.loads(out.read_text(encoding="utf-8"))
        by_id = {item["id"]: item for item in items}
        for rows in saved["runs"]:
            for row in rows:
                row["ac"] = answer_score(by_id[row["id"]], row["answer"])
        report(args.label, saved["retrieval_sweep"], saved["runs"], out)
        return
    sizes = paragraph_words()

    sweep = {}
    for k in map(int, args.ks.split(",")):
        cps, crs = [], []
        for item in items:
            if item["answerable"]:
                cp, cr = context_scores(find_scenes(item["question"], limit=k), item["gold_paragraphs"], sizes)
                cps.append(cp)
                crs.append(cr)
        sweep[k] = {"CP": mean(cps), "CR": mean(crs)}

    runs = []
    for run in range(args.repeats):
        rows = []
        for item in items:
            started = time.perf_counter()
            answer, chunks = answer_question(item["question"])
            latency = time.perf_counter() - started
            cp, cr = context_scores(chunks, item["gold_paragraphs"], sizes) if item["answerable"] else (0.0, 0.0)
            rows.append({
                "id": item["id"], "lang": item["lang"], "answerable": item["answerable"], "answer": answer,
                "chunks": [c["id"] if ":" in c["id"] else f"{c['id']}:{c['paragraph_start']}-{c['paragraph_end']}" for c in chunks],
                "ac": answer_score(item, answer), "cp": cp, "cr": cr,
                "context_words": sum(words(c["text"]) for c in chunks), "latency_s": round(latency, 2),
            })
        runs.append(rows)
        print(f"run {run + 1}: AC={summarise(rows)['AC']:.3f}", flush=True)

    report(args.label, sweep, runs, out)


def report(label: str, sweep: dict, runs: list[list[dict]], out: Path) -> None:
    per_run = [summarise(rows) for rows in runs]
    by_lang = {lang: [summarise([r for r in rows if r["lang"] == lang]) for rows in runs] for lang in ("ru", "en")}
    result = {"label": label, "retrieval_sweep": sweep, "per_run": per_run, "by_lang": by_lang, "runs": runs}
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    def cell(values: list[float], fmt: str = ".3f") -> str:
        spread = statistics.pstdev(values) if len(values) > 1 else 0.0
        return f"{mean(values):{fmt}} ± {spread:{fmt}}"

    print(f"\n### {label}\n\n| Metric | All | RU | EN |\n| --- | ---: | ---: | ---: |")
    for key in ("AC", "AC_answerable", "refusal_accuracy", "false_refusals", "CP", "CR", "context_words", "latency_s"):
        print(f"| {key} | {cell([r[key] for r in per_run])} | "
              + " | ".join(cell([r[key] for r in by_lang[lang]]) for lang in ("ru", "en")) + " |")
    print("\n| top-k | CP | CR |\n| ---: | ---: | ---: |")
    for k, value in sweep.items():
        print(f"| {k} | {value['CP']:.3f} | {value['CR']:.3f} |")


if __name__ == "__main__":
    main()
