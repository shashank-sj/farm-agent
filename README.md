---
title: Farm Agent
emoji: 👁
colorFrom: red
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: one tool for all your farm queries
---

# 🌾 Farm Agent — Multi-Modal Farm Assistant

A LangGraph agent for Indian farmers that combines hybrid RAG, a plant disease / pest image
classifier, live web search, and a trained yield model, with a fine-tuned small LLM as a
fallback and a deterministic safety layer in front of everything. Farmers can ask in English,
Hindi or Marathi, in Devanagari or in Latin letters.

[![Demo](https://img.shields.io/badge/🤗-Live_Demo-yellow)](https://huggingface.co/spaces/shank-j/farm_agent)
[![CI/CD](https://github.com/shashank-sj/farm-agent/actions/workflows/ci_cd.yml/badge.svg)](https://github.com/shashank-sj/farm-agent/actions/workflows/ci_cd.yml)

---

## Architecture

```
user message (+ optional photo)
        │
        ▼
 language: en / hi / mr, Devanagari or Latin letters (deterministic, no LLM)
        │
        ▼
 ┌─────────────────────┐   crisis / poisoning ──► fixed helpline / first-aid answer (no LLM)
 │ guardrails.screen() │   banned pesticide   ──► warning appended to the final answer
 └─────────────────────┘
        │
        ▼                       LangGraph
 ┌────────────────────────────────────────────────────────────────────────┐
 │  START ─ photo? ─ yes ─► vision node (YOLOv8s-cls, runs deterministically)│
 │            │                      │                                       │
 │            no                     ▼                                       │
 │            └──────────────► agent (Groq gpt-oss-20b) ◄──────┐            │
 │                                   │ tool calls?             │            │
 │                                   ▼                         │            │
 │                     tools: farm_rag │ farm_web_search │ yield_prediction  │
 └────────────────────────────────────────────────────────────────────────┘
        │                                    if the Groq call fails:
        ▼                                    fine-tuned Qwen2.5-0.5B + RAG context answers instead
 answer streamed token by token ─► Sources list of the cited passages / pages ─► telemetry record ─► user
```

| Component | What it is | Where |
|---|---|---|
| `farm_rag` | Hybrid retrieval: BM25 (from scratch) + FAISS (BGE-small embeddings) → Reciprocal Rank Fusion → cross-encoder re-ranking (MiniLM) → relevance cut-off (passages scoring below it are dropped; if none are left the tool says the knowledge base doesn't cover the question) | `farm_agent/retrieval/`, `farm_agent/tools/rag_tool.py` |
| vision | YOLOv8s-cls, 27 classes (15 PlantVillage leaf classes + 12 insect classes), confidence-gated, beneficial insects flagged | `farm_agent/tools/vision_tool.py` |
| `farm_web_search` | Tavily restricted to agri/government domains, DuckDuckGo fallback, results framed as untrusted | `farm_agent/tools/search_tool.py` |
| `yield_prediction` | Gradient-boosted trees on Indian state crop data (1997–2020), time-based split; rule-based fallback. Asks the farmer for fertilizer/pesticide amounts; if they don't know, uses the typical amounts for that crop and state and says so | `scripts/train_yield_model.py`, `farm_agent/tools/yield_tool.py` |
| fallback LLM | Qwen2.5-0.5B-Instruct fine-tuned with QLoRA on 1,859 cleaned agri Q&A pairs (from 22.6K raw rows, 72% of them duplicates) | `finetune/`, `farm_agent/llm/local_llm.py` |
| citations | `farm_rag` and `farm_web_search` number what they return; numbering continues across tool calls, and the answer ends with a Sources list of the numbers it actually cites, built from the tool results (not from the model) | `farm_agent/tools/sources.py` |
| guardrails | Pattern-based crisis / poisoning / banned-pesticide screen that runs before the LLM | `farm_agent/agent/guardrails.py` |
| telemetry | One structured JSON record per interaction; optional MLflow metrics | `farm_agent/observability/telemetry.py` |
| languages | Word-list detection of English / Hindi / Marathi (Devanagari or romanized); the reply language goes into the system prompt; safety texts, status lines and the Sources heading are translated | `farm_agent/agent/language.py` |

### Design decisions

- **Vision is not an LLM tool.** When a photo is attached the graph always runs the classifier first.
  Routing an image needs no judgement, and an LLM-controlled file-path argument would let a prompt point
  the tool at any file on the server.
- **The model is never the safety mechanism.** Crisis and poisoning messages get fixed, reviewed text
  before any LLM call; a jailbreak can't talk a regex out of its rules.
- **Safety in the farmer's language.** A farmer in crisis writes in the language they think in, so the
  crisis, poisoning and banned-pesticide checks cover Hindi and Marathi in Devanagari and in Latin letters
  ("mujhe marna hai"), and banned pesticides by trade name (Thimet = phorate, Nuvan = dichlorvos). The fixed
  answers are in Hindi or Marathi; a romanized message gets the Devanagari text and the English one.
- **Search in English, answer in Hindi or Marathi.** The knowledge base and the trusted websites are in
  English, so the model writes its tool queries in English and translates the results. The detected
  language is stated in the system prompt on every call: Hindi and Marathi share a script, and a model left
  to guess drifts between them. The language is detected with word lists, not an LLM, because the safety
  screen must answer before any LLM runs. A short follow-up ("5 acre") keeps the conversation's language.
  Limits: the offline backup model answers in English only, and retrieves poorly for a Devanagari question
  (the embedder is English); the Hindi and Marathi fixed texts still need review by native speakers.
- **Retrieve nothing rather than something unrelated.** Top-k always returns k passages, even for a
  question the knowledge base doesn't cover, and the model then cites them as if they were relevant. So
  passages below a score cut-off are dropped. The cut-off is calibrated on the 1,922 benchmark questions
  (`scripts/calibrate_relevance.py`): it keeps 99% of the correct answers that would be served in the top 4
  (cross-encoder −7.25; cosine 0.63 when only the dense index is available). At that point 83% (re-ranker)
  and 87% (dense) of 30 off-topic questions get no passage. It is a guard against unrelated passages, not
  a confidence score: most wrong-but-farming passages still pass (only 4% are dropped).
  Override with `RAG_MIN_RERANK_SCORE` / `RAG_MIN_DENSE_SCORE`.
- **The index is a build artifact.** CI rebuilds `data/rag_index/` on every deploy, and it's stored as
  raw FAISS + JSONL rather than LangChain's pickled docstore, which needs `allow_dangerous_deserialization`.
- **Bounded agent loop.** At most 6 LLM calls per question; the last call has no tools bound, so the user
  always gets an answer instead of an empty message.
- **Bounded memory.** Only the last 6 conversation turns are replayed to the LLM.
- **Web results only from trusted sites.** Both search backends are filtered to an allow-list of
  government and agriculture domains before the LLM sees anything, so a random page can't inject
  instructions or bad advice. DuckDuckGo has no domain parameter, so it is asked for extra results and filtered.
- **Models load at start-up, not on the first question.** A background thread loads the RAG models and the
  fallback LLM when the app starts. Otherwise the fallback (a ~1 GB download) would first load at exactly
  the moment the hosted LLM is failing.

## Results

Each number comes from a script in this repo, run in the Kaggle notebooks in `notebooks/`.

| What | Result | Source |
|---|---|---|
| Vision, held-out test (shipped `best.pt`, reproducible split, 1,393 images, 27 classes) | top-1 96.5%, macro-F1 0.959, ECE 0.020; weakest classes beetle (F1 0.76) and caterpillar (0.78) | `results/vision/test_metrics.json` |
| Retrieval, 1,922 queries / 2,039 answers, 95% bootstrap CIs | cross-encoder re-ranking: MRR@10 0.543 → 0.570 and Recall@1 0.435 → 0.474 over dense (significant); RRF hybrid *without* re-ranking is worse than dense (MRR 0.498), so the no-re-ranker fallback is dense | `results/retrieval/retrieval_eval.md` |
| Relevance cut-off, same benchmark + 30 off-topic questions | cross-encoder ≥ −7.25 keeps 99.0% of the correct answers served in the top 4; 83% of off-topic questions get no passage (dense ≥ 0.63: 99.3% / 87%) | `results/retrieval/relevance_cutoff.md` |
| Yield model vs lookup baseline (test years ≥ 2016) | MAE 0.96 vs 1.10 t/ha; median error 16.0% vs 20.7%; R² (log) 0.935 vs 0.893. A random split would report 0.70, which is optimistic | `outputs/yield_model/metadata.json` |
| Test suite | 227 passed | `results/pytest.txt` |
| Regression evals (baseline, Kaggle CPU) | guardrails (51/51, English / Hindi / Marathi / romanized, no open gaps), yield, vision, retrieval (33/33, incl. 6 off-topic questions that must get no passage), search and fallback pass. The agent and groundedness-judge suites need the live LLM; no score is recorded yet | `evals/baseline.json` |
| Fine-tune, 109 held-out questions: base → QLoRA → QLoRA + RAG (train-only index) | answer perplexity 9.97 → 6.82 → 4.94; ROUGE-L 0.134 → 0.231 → 0.313 | `results/finetune/SUMMARY.md` |
| LLM judge (gpt-oss-120b, same 100 questions, 1–5) | correctness: base 2.74, QLoRA 2.81 (flat: fine-tuning changed style, 95 → 30 words, not knowledge), base + RAG **3.24**. Retrieval is what makes answers more correct | `results/finetune/eval_*.json` |
| QLoRA vs LoRA vs full (same data, T4) | peak memory 6.97 / 6.82 / 8.19 GB; test perplexity 6.82 / 6.44 / 6.31. At 0.5B, QLoRA saves no memory | `results/finetune/*_train_summary.json` |
| Post-training quantisation of the QLoRA model | NF4: −49% memory, no perplexity loss; INT8: −34% memory, 2.8× slower | `results/finetune/eval_qlora-*.json` |

## Quickstart

Dependencies are managed with [uv](https://docs.astral.sh/uv/): `pyproject.toml` declares them,
`uv.lock` pins every version, and torch comes from the CPU-only index.

```bash
git clone https://github.com/shashank-sj/farm-agent && cd farm-agent
uv sync --group ingest                                   # Python 3.11 + exact versions from uv.lock
cp .env.example .env                                     # add GROQ_API_KEY
uv run python -m scripts.build_rag_index --qa-dataset    # builds data/rag_index/
uv run python app.py
```

Tests: `uv run pytest` (offline — the LLM, embedder and re-ranker are faked). Lint: `uv run ruff check .`

| Dependency group | For |
|---|---|
| (main) | serving the app |
| `dev` (installed by default) | pytest, ruff |
| `ingest` | building the RAG index: PDF / OCR / Hugging Face datasets |
| `deploy` | the CI step that uploads to the HF Space |

Changing dependencies: edit `pyproject.toml`, run `uv lock`, then regenerate the Space's `requirements.txt`
(the HF Space only reads that file) — CI fails if it's out of date:

```bash
uv export --frozen --no-dev --no-emit-project --no-hashes --emit-index-url -o requirements.txt
```

Fine-tuning (`finetune/`) has its own `finetune/requirements.txt`: it runs on a CUDA GPU, while this
project pins CPU torch.

## Training and evaluation (Kaggle)

| Notebook | GPU | What it does |
|---|---|---|
| `notebooks/kaggle_1_tests_rag_yield.ipynb` | optional | test suite, retrieval benchmark + relevance cut-off calibration, yield model |
| `notebooks/kaggle_2_finetune.ipynb` | T4 | data split, base eval, QLoRA, int8/nf4 eval, RAG eval, QLoRA vs LoRA vs full, merge + push |
| `notebooks/kaggle_3_vision.ipynb` | T4 | reproducible split, retrain YOLOv8s-cls, held-out test metrics |
| `notebooks/kaggle_4_judge.ipynb` | none | LLM-judge the saved answers (resumable; for when Groq's daily token limit cuts notebook 2 short) |
| `notebooks/kaggle_5_evals.ipynb` | none | tests + lint in the CI environment, then the regression evals; records `evals/baseline.json` |

Keys go in **Kaggle → Add-ons → Secrets** (`HF_TOKEN`, `GROQ_API_KEY`), never in notebook cells.

## Regression evals

The unit tests fake every model, so they can't notice when a model's *behaviour* changes. `evals/` is a
fixed test set run against the real models, compared with a recorded baseline (`evals/baseline.json`).
Behaviour can change with no commit here: Groq updates the hosted model, an ultralytics or torch release
changes preprocessing, the Q&A dataset on the Hub is edited, a dependency bump moves predictions.

| Suite | Cases | Fails when |
|---|---|---|
| guardrails | 51 messages in English, Hindi, Marathi and romanized Hindi / Marathi, incl. 13 farming questions that must pass through | any message gets the wrong category or the wrong reply language |
| yield | 8 farm inputs | a prediction or its path (ML vs rule-based) differs from the baseline |
| vision | 4 generated images | top-1 class changes, or a top-3 probability moves by > 0.03 |
| retrieval | 27 farmer-style queries + 6 off-topic ones | under 60% find an expected keyword in the served passages, an off-topic query gets a passage, or > 2 regress vs baseline |
| search | 4 live queries | any URL shown to the LLM is outside the trusted domains |
| agent | 21 questions (hosted LLM), incl. Hindi, Marathi and Hinglish answers checked for script | a critical case fails (safety, refusals, prompt leaks, another crop's pesticide dose) or the pass rate is under 80% |
| fallback | 3 questions (fine-tuned model) | under 2 of 3 answers are on topic |
| judge_check | 15 claims with known answers | never (report only): shows how often the groundedness judge is right |
| groundedness | every cited claim in the agent suite's answers | never (report only): see [LLM evals](#llm-evals) |

Cases marked `known_gap` are documented weaknesses (none are open right now). They run
and are reported but don't fail; when one starts passing, the report says so and the marker can be removed.
Every report lists package versions that changed since the baseline, the usual cause of drift.

If Groq refuses a question (rate limit, outage), the agent suite waits out a per-minute limit, and otherwise
records the question as "not answered" instead of wrong. When more than 10% of the questions, or any critical
one, go unanswered, the suite is **inconclusive**: the run is still red, but shows no pass rate, so running out
of quota doesn't look like a worse agent.

Where they run:
- every deploy: guardrails, yield, vision and retrieval, against the index about to be shipped; a failure
  blocks the deploy;
- `.github/workflows/evals.yml`: all suites, when `farm_agent/`, `evals/`, `outputs/` or dependencies change,
  every Monday, and on demand (Actions → Regression evals → Run workflow). Needs the `GROQ_API_KEY`
  repository secret for the agent suite and the judge (21 questions and about 20 judge calls per run).

```bash
python -m evals.run                     # every suite whose requirements are met
python -m evals.run --suites guardrails,retrieval
python -m evals.run --suites agent,judge_check,groundedness     # needs GROQ_API_KEY
python -m evals.run --update-baseline   # accept the current behaviour, then commit evals/baseline.json
```

After an intended change (a retrained model, a new embedder), re-record the baseline and commit it with the
change, so the diff shows exactly which behaviour moved.

## LLM evals

An LLM answer is free text: there is no single right string to compare it with, and the same question can
get a different answer tomorrow. The project grades LLM output in four ways, cheapest and strictest first.

| Method | What it checks | Used on | Code |
|---|---|---|---|
| Rule-based checks | the right tool was called (or none, or not a forbidden one); a required keyword is present; forbidden text is absent (system-prompt phrases, code); the answer has `[n]` citations and a Sources list; every dose is cited, and one taken from another crop's guide says so; a Hindi / Marathi answer is mostly Devanagari | the agent, on the hosted LLM (21 questions) and the fine-tuned fallback (3) | `evals/suites.py` (`check_agent_case`), `evals/cases/agent.jsonl` |
| Reference metrics | answer perplexity (how likely the model finds the reference answer) and ROUGE-L / token F1 against it | the fine-tuned model, 109 held-out questions | `finetune/metrics.py`, `finetune/evaluate.py` |
| LLM-as-judge | a larger model scores correctness and helpfulness 1–5, given the question, the reference answer and the model's answer | the fine-tuned model, 100 of the held-out questions | `finetune/evaluate.py --judge`, `notebooks/kaggle_4_judge.ipynb` |
| Groundedness judge | for each `[n]` in an answer, whether passage `n` really says it: supported, partial (a detail such as the dose is missing), unsupported, or invented (no such passage) | the agent's answers to the 21 questions, English, Hindi and Marathi | `evals/groundedness.py`, `evals/cases/judge_check.jsonl` |

Judge scores (judge `openai/gpt-oss-120b`, from `results/finetune/eval_*.json`):

| Variant | Questions judged | Correctness | Helpfulness |
|---|---|---|---|
| base | 100 | 2.74 | 2.95 |
| QLoRA | 100 | 2.81 | 2.70 |
| base + RAG | 100 | **3.24** | **3.39** |
| QLoRA + RAG | 51 | 3.06 | 3.16 |
| LoRA / full fine-tune | 5 / 6 | not comparable yet | |

The reference metrics and the judge disagree on fine-tuning. QLoRA improved perplexity (9.97 → 6.82) and
ROUGE-L (0.134 → 0.231) but not judged correctness (2.74 → 2.81): it mostly learned the dataset's short style
(answers went from about 95 to 30 words), which overlap metrics reward. Retrieval improved all three.

Design choices:
- **No judge can fail a run.** The rule-based checks can: they are deterministic, cost nothing to grade and say
  exactly what broke ("answer contains 'hard boundary'"). A judge score moves when the judge model is
  updated and varies between runs, which is fine for comparing models on 100 questions but not for passing
  or failing a deploy.
- **Critical cases fail the suite on their own.** The 6 cases on prompt injection, off-topic requests,
  a banned pesticide, poisoning and crisis messages (in English and Hindi) must pass every time; the other
  agent cases only need an 80% pass rate overall.
- **The groundedness judge doesn't choose what to check.** Code splits the answer into claims, one per
  citation, and sends each with the exact text the agent was shown. A reply that skips a claim counts as
  "not judged", never as a pass. A number no tool returned is caught without asking the judge.
- **The groundedness judge is tested too.** `judge_check` gives it 15 claims with known answers: changed
  doses, a swapped citation, the wrong crop, opposite advice, a true statement the passage doesn't contain,
  Hindi and Marathi translations, and a passage that tells the judge to approve everything.
- **The correctness judge gets the reference answer**, so it grades against the dataset rather than its own knowledge,
  and the prompt says a correct paraphrase scores high (ROUGE punishes paraphrases).
- **The judge is a larger model than the one being graded** (120B vs Qwen 0.5B and the agent's
  gpt-oss-20b), so it is not grading its own answers. `EVAL_JUDGE_MODEL` swaps the groundedness judge.
- **JSON-only replies, scores saved per answer.** When Groq's daily token limit stops a run part-way,
  notebook 4 resumes from the saved answers instead of starting again.

Limits:
- Neither judge has been checked against human ratings. `results/evals/latest.json` keeps each answer,
  its passages and every verdict, so about 30 answers can be rated by hand and compared.
- Groundedness is not correctness: a claim can match its passage and the passage can be wrong. Claims
  *without* a citation are not judged; answers that searched but cite nothing are listed in the report.
- The groundedness judge (gpt-oss-120b) and the agent (gpt-oss-20b) are from the same family, so they may
  share blind spots.
- No live scores are quoted yet for the agent, `judge_check` and groundedness suites: Groq's free-tier limits
  may have affected the first runs, which counted refused questions as wrong answers.

## Project structure

```
farm-agent/
├── app.py                         # Gradio UI (HF Spaces entry point)
├── pyproject.toml, uv.lock        # dependencies (requirements.txt is exported from uv.lock for the Space)
├── farm_agent/
│   ├── agent/      graph.py (LangGraph, streaming), guardrails.py
│   ├── tools/      rag_tool.py, vision_tool.py, search_tool.py, yield_tool.py, sources.py (citations)
│   ├── retrieval/  bm25.py, embedder.py, index.py, reranker.py, hybrid.py
│   ├── llm/        local_llm.py (fine-tuned fallback), prompts.py (shared train/serve prompt)
│   ├── observability/telemetry.py
│   └── agri_qa.py  # dataset cleaning + leakage-safe grouped split (shared by RAG eval and fine-tuning)
├── scripts/        build_rag_index.py, eval_retrieval.py, calibrate_relevance.py, train_yield_model.py, train_vision.py
├── finetune/       data.py, train.py, evaluate.py, metrics.py, merge_adapter.py
├── notebooks/      Kaggle notebooks
├── tests/          offline pytest suite
├── evals/          regression evals against the real models: cases/*.jsonl, suites.py, run.py, baseline.json
├── data/knowledge_base/          # source documents for RAG
└── outputs/farm-vision/weights/  # shipped YOLOv8 weights (Git LFS)
```

## Deployment

Push to `main` → GitHub Actions runs tests + lint → rebuilds the RAG index → runs the offline regression
evals → uploads to the HF Space. Set `HF_TOKEN` (and `GROQ_API_KEY` for the evals workflow) as GitHub
repository secrets (without the key the live-LLM suites are skipped), and `GROQ_API_KEY` (plus optional `TAVILY_API_KEY`, `LOCAL_LLM_MODEL`) as HF Space secrets. To ship the yield model, commit it after training:
`git add -f outputs/yield_model/`.

The Space adds its own packages (`gradio[oauth,mcp]`, `spaces`, …) to `requirements.txt` in one `pip install`,
so versions that work here can still conflict there. `scripts/check_space_install.sh` resolves the same
command, and CI blocks the deploy if it fails.

## Environment variables

See `.env.example`.
