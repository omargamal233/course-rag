# Eng Hub Course RAG

A small, **stateless** service that answers questions, creates quizzes and creates assignments from
university course documents. It is a **component of the Eng Hub platform**, not a separate product:
the platform owns users, roles, enrolment and storage; this service only needs a `subject_id`.

```
Student / Instructor ──► Eng Hub (login, role, enrolment check)
                              │  server-to-server, X-Internal-Key
                              ▼
                     Course RAG service (this repo)
        GET  /subjects
        POST /subjects/{id}/ask         question  -> answer + citations
        POST /subjects/{id}/quiz        quiz (any mix of question types)
        POST /subjects/{id}/assignment  assignment + solutions + rubric
        POST /subjects/{id}/ingest      re-index after documents change
                              │
          one engine, one Qdrant collection per subject
```

## Design decisions

| Decision | Why |
| --- | --- |
| **One engine, one config per subject** (not one agent per subject) | A fix or prompt change is made once. A new subject is a folder, not new code. |
| **One vector collection per subject**, chosen by the server from `subject_id` | A subject can never see another subject's documents; the LLM never picks the subject. |
| **Fixed flows** (retrieve → prompt → validated JSON), no free agent loop | Cheaper, faster, predictable and easy to test. |
| **No role logic here** | Students and instructors get the same full output (answers, explanations, solutions, rubric). The platform decides who may call what. |
| **Everything is cited** | Each answer/question/task lists excerpt numbers; numbers that were not really retrieved are dropped. |
| **Not-found is an answer** | If the excerpts do not cover the question, the response is `found: false`, not a guess. |

## Add a subject (no code)

1. `cp -r subjects/_template subjects/<id>` and edit `subject.yaml` (the folder name must equal `id`).
2. Put `.pdf`, `.pptx`, `.md` or `.txt` files in `subjects/<id>/documents/`.
3. Index it: `python scripts/ingest.py <id>` or `POST /subjects/<id>/ingest`.

It then appears in `GET /subjects`. `subjects/nlp` is the first subject and contains **sample notes for testing only**
(replace them with the real course material).

## API contract

`GET /subjects` → `[{id, name, name_ar, description, language, ready}]`. The platform filters this list by the user's
enrolment/teaching before showing the selector.

**Ask**
```json
POST /subjects/nlp/ask
{"question": "What is the difference between CBOW and Skip-gram?", "language": "auto",
 "sources": null, "history": [{"role": "user", "content": "What is Word2Vec?"}]}
→ {"subject_id": "nlp", "found": true, "answer": "...",
   "sources": [{"n": 2, "source": "week2_word_embeddings.md", "page": 1, "unit": "file", "snippet": "..."}]}
```

**Quiz** – question types: `mcq`, `multiple_select`, `true_false`, `fill_blank`, `short_answer`, `essay`, `matching`, `coding`
```json
POST /subjects/nlp/quiz
{"topic": "embeddings", "num_questions": 8, "types": ["mcq", "true_false", "short_answer"],
 "difficulty": "mixed", "language": "en", "sources": ["week2_word_embeddings.md"], "extra_instructions": ""}
→ {"title": "...", "questions": [{"type": "mcq", "question": "...", "options": ["A) ..."], "answer": "B",
   "explanation": "...", "difficulty": "easy", "points": 1, "sources": [2]}], "sources": [...]}
```

**Assignment** – kinds: `problem_set`, `essay`, `case_study`, `coding`, `lab`, `project`, `reading_summary`
```json
POST /subjects/nlp/assignment
{"topic": "attention", "kind": "problem_set", "num_tasks": 4, "difficulty": "medium"}
→ {"title": "...", "instructions": "...", "tasks": [{"number": 1, "description": "...", "points": 5,
   "solution": "...", "sources": [3]}], "rubric": [...], "total_points": 20, "estimated_time_minutes": 90, "sources": [...]}
```

Errors: `401` bad key · `404` unknown subject · `409` subject not indexed yet · `422` bad request or no matching material ·
`502` the model returned no valid output.

## Integrating with Eng Hub (Next.js)

The platform's API route checks the session and the subject membership, then forwards the call:

```js
// app/api/rag/[subject]/[mode]/route.js
export async function POST(req, { params }) {
  if (!["ask", "quiz", "assignment"].includes(params.mode)) return new Response("Not found", { status: 404 });
  const user = await getSessionUser(req);                       // your existing session logic
  if (!user || !(await canUseSubject(user, params.subject)))   // enrolled student or assigned instructor
    return new Response("Forbidden", { status: 403 });
  const res = await fetch(`${process.env.RAG_URL}/subjects/${params.subject}/${params.mode}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Internal-Key": process.env.RAG_KEY },
    body: JSON.stringify(await req.json()),
  });
  return new Response(res.body, { status: res.status, headers: { "Content-Type": "application/json" } });
}
```

The platform keeps the mapping between its `courses` and the `subject_id`s (the simplest choice is to use the same slug),
stores chat history (and sends the last turns in `history`), and stores generated quizzes/assignments if it wants to keep them.

## Run

In PowerShell, from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` and set `GROQ_API_KEY` and `INTERNAL_API_KEY`. For Qdrant Cloud, set `QDRANT_URL` and
`QDRANT_API_KEY`; leave the API key empty when using local Qdrant. `EMBEDDING_MODEL` is the preferred
setting; the legacy `EMBEDDING_MODEL_NAME` is also accepted.

```powershell
python scripts/ingest.py nlp      # first run downloads the embedding model if needed
python -m uvicorn course_rag.api:create_app --factory --port 8000
```

Interactive docs: http://localhost:8000/docs. `docker compose up --build` starts the service plus a local Qdrant
server and makes available all NVIDIA GPUs supported by the Docker host. GPU use in Docker requires NVIDIA drivers
and NVIDIA GPU support in Docker Desktop/WSL2 (or the NVIDIA Container Toolkit on Linux). For Docker, configure
`GROQ_API_KEY` and `INTERNAL_API_KEY` in `.env`; Compose uses its local Qdrant container regardless of any cloud
Qdrant credentials in that file.

**Vector store modes.** With `QDRANT_URL` empty the store is embedded on disk and only one process may open it:
index through `POST /subjects/{id}/ingest` while the API runs, or stop the API before using the script.
With a Qdrant server (`QDRANT_URL=http://...`) there is no such limit.

## Test and evaluate

```bash
pytest                                  # 25 tests, offline (fake embeddings + stub LLM)
python scripts/eval_retrieval.py nlp    # hit-rate of subjects/nlp/eval/qa_testset.jsonl with the real embedding model
```

## Project layout

```
subjects/<id>/{subject.yaml, documents/, eval/}   # the only thing added per subject
subjects/_template/                               # copy to start a subject
src/course_rag/
  api.py          HTTP routes, key check, error mapping
  registry.py     loads subjects, one cached engine per subject, ingestion entry point
  engine.py       ask / quiz / assignment (retrieve -> prompt -> validated output -> clean citations)
  prompts.py      all prompt text
  schemas.py      request/response models (the contract) and the LLM output models
  ingestion.py    pdf/pptx/md/txt loaders + chunking
  store.py        Qdrant collection per subject, filters, MMR for generation
  embeddings.py / llm.py / config.py / subjects.py / errors.py / evaluation.py
```

## Known limits and next steps

- **Not tested against the real services in the build environment:** Groq (`openai/gpt-oss-120b`) structured output,
  the multilingual e5 embeddings, the Docker setup. The tests cover everything else with fakes. Run the retrieval evaluation and a few
  real calls first. `STRUCTURED_OUTPUT_METHOD` falls back from `json_schema` to `function_calling` automatically.
- Follow-up questions are answered with the previous turns in the prompt, but retrieval uses only the new question
  (no query rewriting yet).
- Re-indexing a subject is a full rebuild (simple and idempotent); incremental ingestion by file hash is a later step.
- Quiz/assignment quality needs a review set from a real instructor; add RAGAS/faithfulness checks per subject in `subjects/<id>/eval/`.
- Slides with mostly images give little text; add OCR or captions if the real decks need it.
- Requests with `topic`/`extra_instructions` are treated as data in the prompt, but add the platform-side prompt-injection checks
  you planned if the inputs come from untrusted users.
