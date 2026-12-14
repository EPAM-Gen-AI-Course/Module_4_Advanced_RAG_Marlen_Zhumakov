# Advanced RAG: improving the Aldar Kose question-answering assistant

## 1. Kick-off

### 1.1 The system

The Aldar Kose RAG assistant answers reader questions, in Russian or English, about the English text of the Kazakh folktale *Aldar Kose's Magic Coat*. It runs fully locally on a laptop with an RTX 3070 (8 GB).

| Stage | Baseline implementation |
| --- | --- |
| Corpus | One folktale, 32 paragraphs grouped into **5 scenes** (114–225 words each), `Data/scenes.jsonl` |
| Indexing | `title + text` of each scene embedded with `Qwen3-Embedding-0.6B` (LM Studio) and stored in Qdrant |
| Retrieval | Raw user question embedded, cosine top-**4** scenes |
| Generation | `Qwen3-4B-Instruct-2507` (Q4_K_M, 4096 ctx, T=0.2) answers from the 4 scenes and cites scene IDs |

### 1.2 Who uses it and what matters

The user is a reader, often a Russian-speaking pupil or teacher, who asks short factual questions about the story ("how many holes", "what did he get", "why did he…"). What the user needs, in order of importance:

1. **A correct and complete answer.** A wrong count or a missing item (coat *and* horse) makes the tool worse than reading the text.
2. **An honest "not stated in the story".** The name of the rich man, the amount of money and Aldar's home town are not in this version of the story. Inventing them is the worst failure for a reading aid.
3. **A short context and a fast answer.** The model is a 4B model on a laptop GPU. Every irrelevant token in the prompt costs latency and gives the small model a chance to mix up facts from the wrong scene.
4. **Grounded citations,** so the reader can check the passage.

### 1.3 Candidate metrics

| Metric | What it measures | Subsystem | Value for this system |
| --- | --- | --- | --- |
| **Answer Correctness (AC)** | Share of expected key facts present in the answer; for unanswerable questions, whether the answer says the fact is not stated | End-to-end | **Highest.** This is what the reader gets |
| Refusal accuracy | Correct "not stated" on unanswerable questions | Generation | High, guardrail |
| **Context Precision (CP)** | Share of words passed to the LLM that belong to the gold (supporting) paragraphs | Retrieval | **High.** Directly measures noise fed to a small model, and drives prompt size and latency |
| Context Recall (CR) | Share of gold paragraphs fully present in the context | Retrieval | Guardrail: must not drop |
| Hit@k / MRR on scenes | Rank of the gold scene | Retrieval | Low: with 5 scenes and top-4, it is ~1.0 by construction |
| Citation accuracy | Cited IDs match the supporting chunk | Generation | Medium |
| Latency, prompt tokens | Cost of an answer | System | Medium, guardrail |

### 1.4 Diagnosis of the baseline design

* The retriever returns **4 of the 5 scenes, about 80% of the whole book,** for every question. Scene-level recall@4 is therefore close to 1.0 *by construction*. Retrieval metrics such as Hit@k or MRR on scenes cannot be meaningfully improved, and optimising them would be gaming the task.
* The actual problem is the reverse: the context is mostly noise. A typical question is answered by 1–2 paragraphs (about 20–60 words), but the model receives about 550–650 words. In the previous module's evaluation, four of eight answers were only partial. The model mixed up who did what, for example "the horse of another man". It also missed items, and in one case cited the wrong scene.
* Questions are often in Russian, while the corpus is in English. Cross-lingual matching with a 0.6B embedding model is weak. In the original evaluation the `meeting` scene ranked 4th for the question about Aldar's trick.

### 1.5 Selected metrics and targets

* **Primary metric: Answer Correctness (AC),** the mean per-question score over the whole set:
  * answerable question: matched key facts / expected key facts;
  * unanswerable question: 1 if the answer says that the information is not stated, otherwise 0.
* **Secondary metric: Context Precision (CP),** a word-weighted share of the context that belongs to gold paragraphs. It is averaged over answerable questions. Unlike scene-level Hit@k, it is independent of chunk size, so different chunking strategies can be compared fairly.
* **Guardrails:** Context Recall (CR), refusal accuracy on unanswerable questions, median latency and prompt size.

**Goal:** raise AC by **at least 30% relative** to the baseline, with the gain larger than the run-to-run fluctuation, without lowering CR or refusal accuracy. Raising CP is the means: give the small model the right paragraph instead of most of the book.

### 1.6 Evaluation set

The original 8 questions are too few: one question moves AC by 12.5 percentage points. The new set, [`eval/questions_v2.jsonl`](eval/questions_v2.jsonl), has **25 questions × 2 languages = 50 items**:

* 22 answerable questions covering all five scenes: counts, causes, items exchanged, who pretended what, sayings, and multi-scene questions;
* 3 unanswerable questions: the rich man's name, the amount of money, Aldar's home town;
* each question in Russian and English with identical gold data, to measure the cross-lingual condition.

Each item stores the **gold paragraph numbers** in the Word document, used for CP and CR, and **key facts** as regular expressions over Russian stems and English words, used for AC. Scoring is deterministic: unlike an LLM judge, it adds no judge noise, and every score can be traced to a regex match.

### 1.7 Operational conditions

The evaluation harness [`eval/run_eval.py`](eval/run_eval.py) measures:

* **question language:** RU and EN subsets reported separately;
* **retrieval depth:** retrieval-only metrics (CP, CR) for top-k = 1…5;
* **generation randomness:** the end-to-end run is repeated **3 times** at the production temperature (0.2), and mean ± standard deviation across runs is reported. A gain counts only if it exceeds the fluctuation;
* **cost:** latency per question and context size in words.

### 1.8 Known limitations of the method

* Regex fact matching can accept an answer that mentions the right word in a wrong statement, or reject a correct paraphrase. A manual audit of failures is included in each iteration.
* The question set was written by the same author as the system. It was fixed **before** the baseline measurement and is not changed between iterations.

## 2. Baseline measurement

Command: `python -m eval.run_eval baseline` → [`eval/results/baseline.json`](eval/results/baseline.json). Configuration: scene chunks, raw question embedded, top-4, 3 runs × 50 questions. Values are mean ± standard deviation across the 3 runs.

| Metric | All | RU | EN |
| --- | ---: | ---: | ---: |
| **AC** (primary) | **0.856 ± 0.017** | 0.811 ± 0.035 | 0.900 ± 0.000 |
| AC, answerable only | 0.836 ± 0.020 | 0.785 ± 0.039 | 0.886 ± 0.000 |
| Refusal accuracy (unanswerable) | 1.000 | 1.000 | 1.000 |
| False "not stated" on answerable (count / 44) | 3 | 1 | 2 |
| **CP** (secondary) | **0.072** | 0.072 | 0.073 |
| CR | 1.000 | 1.000 | 1.000 |
| Context size, words (median) | 623 | 639 | 623 |
| Latency, s (median) | 0.56 | 0.65 | 0.43 |

Retrieval sweep over top-k (scene chunks):

| top-k | CP | CR |
| ---: | ---: | ---: |
| 1 | 0.189 | 0.667 |
| 2 | 0.118 | 0.860 |
| 3 | 0.089 | 0.953 |
| 4 (production) | 0.072 | 1.000 |
| 5 | 0.058 | 1.000 |

**Scorer fix.** One false negative was found while auditing failures: "холоднее, чем в любую предыдущую зиму" was not matched by the `winter` pattern. The pattern was fixed in the question set, and the stored baseline answers were **re-scored** with `--rescore`, not regenerated. AC rose from 0.846 to 0.856. All later iterations use the fixed scorer.

### 2.1 Failure audit

Of 50 items, 11 were not fully correct in at least one run. After the audit, all of them are real errors:

| Item | What went wrong | Cause |
| --- | --- | --- |
| `horse-saying` RU and EN | "Not stated", although the `cold-steppe` scene containing the saying was in the context | The one-line saying is lost among 620 words of context |
| `rich-shivering-en` | "Not stated", although the context contained "he was still shivering" | Same: dilution |
| `rich-identify-ru` | "Because he had a fox fur coat"; the text says the *strong and swift horse* | Fact from the wrong paragraph of the same scene |
| `horse-agreement-ru` | Invented a condition ("if Aldar sells him the coat") | Mixing dialogue lines from the 9-paragraph `trade` scene |
| `first-refusal-en`, `pretend-behaviour-ru`, `shelter-and-horse-ru`, `aldar-role-ru`, `aldar-desire-ru`, `winter-ru` | Partial answers: missing reason, garbled term, unstable across runs | Unstable generation |

Every error happened with **CR = 1.0**: the needed paragraph was always in the prompt. The retriever never "misses". It drowns the answer in four whole scenes.

### 2.2 Milestone conclusion: change of target metric

* **AC has no room for a +30% gain.** 0.856 × 1.3 = 1.11, which is above the maximum. Even a perfect system would gain only +17%. AC is therefore kept as a **guardrail** (it must not decrease, and its remaining errors should go down) and is no longer the target metric.
* The measured weakness is **Context Precision: 0.072**. Only 7% of the words given to the 4B model are relevant, and the audit above shows that this noise is what causes the remaining errors. Smaller top-k does not fix it: at k=1, CP is only 0.19 while CR collapses to 0.67, because a scene is too coarse a unit.
* **Target from now on: Context Precision +30% or more (≥ 0.094), while keeping CR ≥ 0.95, refusal accuracy = 1.0 and AC ≥ baseline.** Retrieval is deterministic, so the run-to-run spread of CP is 0. The +30% threshold is therefore entirely above the fluctuations. AC fluctuation (±0.017, up to ±0.039 on RU) is the reference for judging the guardrail.
* This is a valuable metric for this system, not a convenient one. For a small local model, precise context is the main lever on answer reliability (§2.1), prompt size and latency. It is also the standard RAGAS-style retrieval metric. CR is held as a hard constraint so that CP cannot be "won" by returning less of what matters.

## 3. Iteration 1: paragraph chunks with window expansion ("small-to-big")

### 3.1 Choice and rationale

The audit showed that the needed paragraph is always in the context, but buried in 4 scenes. A scene is too coarse a retrieval unit. Cutting top-k does not help: at k=1, CR drops to 0.67. The enhancement changes the **chunking granularity** and decouples *what is searched* from *what is given to the LLM*:

* **Index paragraphs, not scenes** (32 chunks instead of 5). Each paragraph is embedded together with its scene title and the previous paragraph of the same scene. Short dialogue lines such as "'Yes, yes, of course!'" carry no topic on their own; the previous line gives them their speaker and subject.
* **Search** top-k paragraphs by cosine similarity.
* **Expand** each hit by ±`WINDOW` neighbouring paragraphs of the same scene, and merge overlapping or adjacent windows into one excerpt. This "sentence-window" retrieval restores local context, such as who is speaking, without returning the whole scene.
* Generation model, prompt and temperature are **unchanged**, so any change in AC comes from retrieval alone.

Code: `load_paragraphs` in `fairytale_rag/ingest.py`, `expand` in `fairytale_rag/search.py`, collection `aldar_kose_paragraphs`.

### 3.2 Choosing window and k (retrieval only, 44 answerable items)

| window | k | CP | CR | CR RU | CR EN |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | 0.419 | 0.602 | 0.534 | 0.670 |
| 0 | 8 | 0.155 | 0.786 | 0.693 | 0.879 |
| 1 | 2 | 0.266 | 0.769 | 0.648 | 0.890 |
| 1 | 4 | 0.183 | 0.847 | 0.735 | **0.958** |
| **1** | **5** | **0.165** | **0.920** | 0.871 | 0.970 |
| 1 | 8 | 0.118 | 0.936 | 0.871 | 1.000 |
| 2 | 5 | 0.141 | 0.936 | 0.886 | 0.985 |

A window of ±1 dominates: without it, CR stays below 0.8 because single paragraphs miss their neighbours. For English questions the CR ≥ 0.95 guardrail is reached already at k=4. **For Russian questions no setting reaches it,** even k=8 with window 2. Window 1, k=5 was taken as the best compromise.

### 3.3 Results (3 runs × 50 questions)

[`eval/results/iter1_paragraph_window.json`](eval/results/iter1_paragraph_window.json)

| Metric | Baseline | Iteration 1 | Change |
| --- | ---: | ---: | ---: |
| **CP** (target) | 0.072 | **0.165** | **+129%** |
| CR (guardrail ≥ 0.95) | 1.000 | 0.920 ❌ | −8% |
| CR RU / EN | 1.000 / 1.000 | 0.871 / 0.970 | |
| AC (guardrail ≥ baseline) | 0.856 ± 0.017 | 0.880 ± 0.021 | +2.8% (within noise) |
| AC RU / EN | 0.811 / 0.900 | 0.833 / 0.927 | |
| False "not stated" (of 44) | 3 | 2 | |
| Refusal accuracy | 1.000 | 1.000 | |
| Context size, words | 623 | 250 | −60% |
| Latency, s | 0.56 | 0.51 | −10% |

Audit of the remaining errors:

* `horse-saying-en` was fixed: the saying is now retrieved as a 4-paragraph window, and the model quotes it.
* `rich-shivering-en` still answers "not stated" although paragraph 12 is in the context. This is a generation error, not a retrieval error.
* New errors appear only where **CR < 1**, and all of them are Russian: `horse-saying-ru` and `first-refusal-ru` retrieved the wrong paragraphs. With scene chunks, these questions were "saved" by receiving almost the whole book.

### 3.4 Milestone conclusion

* The target metric has been reached: CP **+129%**, far above the +30% threshold, with zero run-to-run spread for a deterministic retriever. AC did not drop, and context is 2.5× smaller.
* **The iteration is not accepted,** however, because the CR guardrail failed (0.92 < 0.95). The failure is localised: English CR is 0.97, Russian 0.87. A finer unit makes retrieval depend on how precisely the query matches the paragraph, and Russian→English matching with a 0.6B embedding model is the weak link. This was already suspected in §1.4.
* Next attempt: fix the query side. Increasing k cannot help: at k=8, CR RU is still 0.87. A better embedding model would mean replacing the system's model and re-tuning. Instead, the question is **rewritten into an English search query** before retrieval, which turns the RU case into the EN case, where CR is already 0.97.

## 4. Iteration 2: translating the query before retrieval (query rewriting)

### 4.1 Choice and rationale

Iteration 1 localised the remaining retrieval failures to one condition: **Russian question → English paragraph**. Of the possible fixes:

* *larger k / window*: measured in §3.2, it saturates at CR RU 0.87–0.89 and gives back the precision gained;
* *multilingual or larger embedding model*: replaces the system's model, requires re-indexing and re-tuning, and the GPU is already shared with the chat model;
* *query rewriting*: one short call to the already loaded chat model turns a RU query into the EN query that already works (CR EN 0.97). **Chosen.**

`search_query` in `fairytale_rag/search.py` detects Cyrillic. It asks `Qwen3-4B` (temperature 0, ≤ 80 tokens) to translate the question into the English phrasing of the story and embeds the translation. English questions skip the call. The **original** question is still sent to the generator, so the answer stays in the user's language. Example: «Какую поговорку о плохом коне сказал себе Алдар-Косе?» → "What saying about a bad horse did Aldar Kose tell himself?". 1 of 25 translations was imperfect ("Was there warmth in the fox coat of Aldar Kose?" instead of *the rich man's* coat).

### 4.2 Bugs found during the audit and fixed before the final run

* **Window merging:** a hit could bridge two windows that were already stored separately, so overlapping excerpts were sent twice (`magic-coat:14-20` and `magic-coat:15-17`). `expand` now collects covered paragraphs and cuts them into contiguous runs. A built-in assertion checks merging and scene borders. CP effect: 0.169 → 0.170.
* **Scorer:** the `final-saying` facts were order-dependent ("ешь… еда" was rejected). They were rewritten with look-aheads, and all stored runs were re-scored. Baseline and iteration 1 values did not change.

### 4.3 Retrieval sweep with translation (window 1)

| k | CP | CR | CR RU | CR EN |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.239 | 0.920 | 0.905 | 0.936 |
| 4 | 0.192 | 0.938 | 0.917 | 0.958 |
| **5** | **0.170** | **0.977** | **0.985** | 0.970 |
| 6 | 0.148 | 0.985 | 0.985 | 0.985 |
| 8 | 0.122 | 0.992 | 0.985 | 1.000 |

Russian CR at k=5 went from 0.871 to 0.985 and now matches English. k=5 is the smallest k that meets the CR ≥ 0.95 guardrail.

### 4.4 Results (3 runs × 50 questions)

[`eval/results/iter2_query_translation.json`](eval/results/iter2_query_translation.json)

| Metric | Baseline | Iteration 1 | **Iteration 2** | Change vs baseline |
| --- | ---: | ---: | ---: | ---: |
| **CP** (target) | 0.072 | 0.165 | **0.170** | **+136%** ✅ |
| CP RU / EN | 0.072 / 0.073 | 0.165 / 0.165 | 0.174 / 0.166 | |
| CR (guardrail ≥ 0.95) | 1.000 | 0.920 ❌ | **0.977** ✅ | −2.3% |
| CR RU / EN | 1.000 / 1.000 | 0.871 / 0.970 | 0.985 / 0.970 | |
| AC (guardrail ≥ baseline) | 0.856 ± 0.017 | 0.880 ± 0.021 | **0.918 ± 0.003** ✅ | +7.2% |
| AC RU / EN | 0.811 / 0.900 | 0.833 / 0.927 | 0.896 / 0.940 | |
| AC error rate (1 − AC) | 0.144 | 0.120 | 0.082 | −43% |
| False "not stated" (of 44) | 3 | 2 | 1 | |
| Refusal accuracy | 1.000 | 1.000 | 1.000 ✅ | |
| Context size, words (median) | 623 | 250 | 232 | −63% |
| Latency, s (median) | 0.56 | 0.51 | 0.59 | +4% |
| Latency RU / EN, s | 0.65 / 0.43 | 0.59 / 0.47 | 0.79 / 0.40 | |

Remaining errors (7 of 50 items): `money-offer` RU/EN, where the answer says "no" but omits that Aldar asked for the horse instead. `rich-shivering-en` gives a false "not stated" with the paragraph in context. In `aldar-desire-ru` the model garbles "fox fur coat" into a non-word. `pretend-behaviour-ru` does not name the fanning. `shelter-and-horse-ru` (3 gold paragraphs in 2 scenes, CR 0.67) misses the *rich man's* horse. Only the last one is a retrieval miss; the rest are generation errors of the 4B model.

## 5. Conclusions

* **Target metric: Context Precision 0.072 → 0.170, +136%,** against a +30% threshold. Retrieval is deterministic (zero spread over runs), so the gain is not noise.
* The gain does not come from returning less of what matters: **Context Recall stays at 0.977**, above the 0.95 guardrail, and **refusal accuracy on unanswerable questions stays at 1.0**.
* **The end-user metric improved as well:** AC went from 0.856 ± 0.017 to 0.918 ± 0.003. That is +7.2%, larger than 3 σ of the baseline fluctuation, with errors down 43%. The answers also became more stable across runs: the spread fell from ±0.017 to ±0.003. Russian questions gained most (0.811 → 0.896).
* The prompt shrank from 623 to 232 words. Median latency is unchanged (+0.03 s). The translation call adds about 0.2 s to Russian questions, and the shorter prompt saves time on English ones.
* **What worked and why:**
  * The two techniques address two different, measured causes. Small-to-big chunking removes the *noise*. Query translation removes the *cross-lingual mismatch* that finer chunks exposed.
  * Neither one alone meets all criteria. Iteration 1 gained precision but broke recall.
* **Next steps**, if more is needed:
  * a reranker over the top-5 windows, for example an LLM or a `Qwen3-Reranker` cross-encoder, could drop irrelevant windows dynamically. At k=2, CP is already 0.30, but CR there is 0.875;
  * the remaining AC errors are generation errors with the right paragraph in the context. They call for a prompt change (answer all parts of the question, avoid "not stated" when a matching sentence exists) or a larger chat model, not further retrieval work.
