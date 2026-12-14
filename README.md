# Aldar Kose RAG

A local question-answering assistant for the Kazakh folktale *Aldar Kose’s Magic Coat*. It accepts questions in Russian and English, answers from the English text of this version, and shows the passages that support its answers. Readers can use those passages to check how the story portrays Aldar Kose, how he convinced a wealthy man that his coat was magical, and what the two exchanged.

## Dataset

| File | Contents |
| --- | --- |
| [Original Word document](Data/raw/aldar-kose.docx) | The English text of the folktale. |
| [Scenes](Data/scenes.jsonl) | Five episodes, from Aldar's ride across the frozen steppe to his account of the trade. |
| [Evaluation questions](eval/questions.jsonl) | Eight questions with expected answers and the IDs of supporting scenes. |

Each line in `Data/scenes.jsonl` contains one scene with `id`, `title`, `source`, `paragraph_start`, `paragraph_end`, and `text`. Paragraph ranges include both endpoints. The title in the Word document counts as paragraph 1. The scene text preserves the English wording and original paragraph breaks.

## Architecture

1. `fairytale_rag.ingest` splits the scenes into their 32 paragraphs and sends each one, with its scene title and the previous paragraph, to `Qwen3-Embedding-0.6B` through LM Studio. It stores the vectors, text, and metadata in the Qdrant collection `aldar_kose_paragraphs`. Running ingestion again updates records with the same IDs.
2. `fairytale_rag.search` translates a Russian question into English with the chat model and embeds it. Qdrant selects the five most similar paragraphs. Each hit is widened by one neighbouring paragraph of the same scene, and overlapping windows are merged. The command displays excerpt IDs, similarity scores, and paragraph ranges in the Word document.
3. `fairytale_rag.rag` sends the original question and retrieved excerpts to `Qwen3-4B-Instruct-2507`. It adds Russian translations for “fox fur coat” and “swift horse” when those phrases appear in the retrieved passages. The desktop app shows the answer, scene IDs, and Word paragraph ranges. The assistant says when the passages provide too little information to answer.

The project requires Python, LM Studio with both models, and a local Qdrant instance, which you can start with Docker Compose. The dataset covers the plot of this version of the folktale. Aldar Kose’s biography, the origins of the folktale, and other versions fall outside its scope.

## Run the search

From the repository root, create a virtual environment with Python 3.10 or later and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Load the downloaded embedding and chat models and start the LM Studio server on `127.0.0.1:1234`.

```powershell
lms load text-embedding-qwen3-embedding-0.6b --context-length 1024 --identifier aldar-embed
lms load qwen/qwen3-4b-2507 --context-length 4096 --identifier aldar-chat
lms server start --bind 127.0.0.1 --port 1234
```

You can reuse a Qdrant instance already running on `127.0.0.1:6333`. To start an instance for this project, run `docker compose up -d`. Use `.env.example` as a template to configure addresses and models in `.env`. If you change the embedding model, set a new collection name in `QDRANT_COLLECTION` and run ingestion again.

```powershell
.\.venv\Scripts\python.exe -m fairytale_rag.ingest
.\.venv\Scripts\python.exe -m fairytale_rag.search "How many holes did Aldar Kose say were in his coat?"
```

## Open the desktop app

Once the scenes are indexed and the local API is running, load the chat model with the ID `aldar-chat` and open the app. If the loaded model uses a different ID, set `LM_STUDIO_CHAT_MODEL` in `.env`.

```powershell
lms load qwen/qwen3-4b-2507 --context-length 4096 --identifier aldar-chat
.\.venv\Scripts\python.exe -m fairytale_rag.ui
```

Enter a question and click **Ответить** (Answer). Select a scene in the right pane to read the original passage. If the model cites a scene in its answer, the app opens that scene automatically.

## Advanced RAG evaluation

The improvement process, its metrics and all measurements are in [REPORT.md](REPORT.md). Context Precision went from 0.072 to 0.170 (+136%) with Context Recall at 0.977, and Answer Correctness went from 0.856 to 0.918. To reproduce a measurement on 50 Russian and English questions, run:

```powershell
.\.venv\Scripts\python.exe -m eval.run_eval my-run
```

## Evaluation in the RAG module

The results below describe the scene-level system before the Advanced RAG changes.


In the baseline run, Qwen3-4B-Instruct-2507 received eight questions without access to the story text. Each question was sent in a separate request. The results include all responses, the system prompt, and the generation settings. [Baseline results](eval/baseline.json)

When checked against this version of the story, six answers were incorrect and two were partial. The model said the coat had two holes. Aldar gives a count of 70 in the story. The model also described him as a sea wolf. It correctly said that Aldar declined the money, omitted his request for the horse, and attributed a motive to him that the text does not support. It correctly left the wealthy man unnamed and incorrectly questioned whether he appeared in the story.

The RAG run used the same model, questions, and generation settings. Four answers matched all expected facts and four were partial. The model cited every expected scene for five of the seven questions with supporting scenes. An empty `expected_scene_ids` list marks a question whose answer is unstated in the story. [RAG results](eval/rag.json) · [Question-by-question comparison](eval/comparison.md)

With three search results, retrieval covered every expected scene for six of the seven answerable questions. The scene where Aldar meets the wealthy man ranked fourth for the question about his trick. With four results, retrieval covered every expected scene for all seven answerable questions. After re-indexing, the collection contained five records with 1,024-dimensional vectors.

The evaluation includes a question about how many holes the coat had, a question that draws on two scenes, and a question about the unnamed wealthy man. The English question about money checks whether the assistant distinguishes the man's offer from what the two actually traded.

## Demo

The 1–3 minute demo will show the dataset, indexing, an answer with its supporting passage, and a question the story leaves unanswered. The number of holes makes a clear comparison. The baseline answer was “two.” With RAG, the model answered “70” and cited `[ending]`. The video link will be added after recording. [Evaluation results](eval/comparison.md)
