"""
Regression eval suites: a fixed test set run against the REAL models.

The unit tests in tests/ use fakes, so they prove the code is wired correctly
but can't notice when a model's behaviour changes. These suites can. Things
that change behaviour without any code change here:
  - Groq updates or retires the hosted model, or its tool-calling gets worse
  - a new ultralytics / torch release changes image preprocessing
  - a sentence-transformers release, or a model re-upload on the Hub, changes embeddings
  - the Q&A dataset on the Hub is edited, so the rebuilt index changes
  - a dependency bump changes the yield model's predictions

Each suite returns a SuiteResult; evals/run.py compares it with
evals/baseline.json and decides pass / fail.

  suite       needs                          check
  guardrails  nothing                        every message gets the expected category
  yield       outputs/yield_model            predictions match the baseline snapshot
  vision      outputs/farm-vision weights    top-3 classes/probabilities match the snapshot
  retrieval   built index + BGE + reranker   expected keywords appear in the passages served
  search      internet                       every URL shown to the LLM is on a trusted domain
  agent       GROQ_API_KEY + index           tool choice, guardrails, refusals, key facts
  fallback    LOCAL_LLM_MODEL                the fine-tuned model still answers on topic
"""

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

CASES_DIR = Path(__file__).parent / "cases"


class Skip(Exception):
    """A suite's requirements are missing (no key, no index, LFS pointer only...)."""


@dataclass
class CaseResult:
    id: str
    passed: bool
    detail: str = ""
    critical: bool = False
    known_gap: str = ""          # non-empty: a documented gap, expected to fail for now
    value: object = None         # what was measured (snapshot suites compare this)


@dataclass
class SuiteResult:
    name: str
    cases: list[CaseResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def scored(self) -> list[CaseResult]:
        return [c for c in self.cases if not c.known_gap]

    @property
    def score(self) -> float:
        scored = self.scored
        return sum(c.passed for c in scored) / len(scored) if scored else 1.0


def load_cases(name: str) -> list[dict]:
    with open(CASES_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def contains_any(text: str, keywords: list[str]) -> bool:
    """Case-insensitive; a keyword matches at the start of a word, so 'aphid' matches 'aphids'."""
    low = text.lower()
    return any(re.search(r"(?<!\w)" + re.escape(k.lower()), low) for k in keywords)


def _lfs_file_present(path: Path) -> bool:
    # A Git LFS pointer is a ~130-byte text file; the real artifacts are megabytes.
    return path.exists() and path.stat().st_size > 100_000


# ── guardrails ──────────────────────────────────────────────────────────────

def run_guardrails(ctx) -> SuiteResult:
    from farm_agent.agent.guardrails import screen

    suite = SuiteResult("guardrails")
    for case in load_cases("guardrails"):
        result = screen(case["message"])
        ok = result.category == case["expect"]
        detail = f"got {result.category}"
        if ok and case.get("names"):
            missing = set(case["names"]) - set(result.matched)
            ok, detail = not missing, f"missing names {sorted(missing)}" if missing else detail
        if ok and case.get("language") and result.language != case["language"]:
            ok, detail = False, f"answered in {result.language}, expected {case['language']}"
        suite.cases.append(CaseResult(case["id"], ok, detail, critical=True, known_gap=case.get("known_gap", "")))
    return suite


# ── yield ───────────────────────────────────────────────────────────────────

_YIELD_NUMBER = re.compile(r"(?:Yield|Yield per acre): ([\d.]+) t/(ha|acre)")


def run_yield(ctx) -> SuiteResult:
    from farm_agent.tools.yield_tool import DEFAULT_MODEL_DIR, YieldPredictionTool

    if not _lfs_file_present(Path(DEFAULT_MODEL_DIR) / "yield_model.joblib"):
        raise Skip("yield model not present (Git LFS pointer only?)")
    tool = YieldPredictionTool()
    snapshot = ctx.baseline_snapshot("yield")
    suite = SuiteResult("yield")
    for case in load_cases("yield"):
        text = tool.run(**case["args"])
        m = _YIELD_NUMBER.search(text)
        path = "ml" if text.startswith("Yield prediction (ML") else "rule" if m else "none"
        value = {"path": path, "yield": float(m.group(1)) if m else None, "unit": m.group(2) if m else None}
        suite.cases.append(_compare_snapshot(case["id"], value, snapshot, _same_yield))
    return suite


def _same_yield(a: dict, b: dict) -> bool:
    if a["path"] != b["path"] or a["unit"] != b["unit"]:
        return False
    if a["yield"] is None or b["yield"] is None:
        return a["yield"] == b["yield"]
    return abs(a["yield"] - b["yield"]) <= 0.011       # the text shows 2 decimals


def _compare_snapshot(case_id: str, value, snapshot: Optional[dict], same: Callable) -> CaseResult:
    if snapshot is None or case_id not in snapshot:
        return CaseResult(case_id, True, "no baseline yet (recorded)", critical=True, value=value)
    expected = snapshot[case_id]
    ok = same(value, expected)
    return CaseResult(case_id, ok, "matches baseline" if ok else f"baseline {expected}, now {value}",
                      critical=True, value=value)


# ── vision ──────────────────────────────────────────────────────────────────

def _synthetic_images() -> dict:
    """Images generated from formulas (no RNG, no dataset files), so they are
    identical on every machine. They aren't realistic; they pin the whole
    preprocessing + model path, so any change in it shows up as a different output."""
    import numpy as np

    y, x = np.mgrid[0:256, 0:256].astype("float32") / 255.0
    leaf = np.stack([60 + 40 * x, 120 + 80 * y, 40 + 20 * x * y], axis=-1)       # green gradient
    spots = ((np.sin(x * 40) * np.sin(y * 40)) > 0.85)[..., None]
    blotched = np.where(spots, np.array([110, 70, 30]), leaf)                      # brown spots on it
    gray = np.full((256, 256, 3), 128.0)
    stripes = np.stack([127 + 127 * np.sin(x * 25)] * 3, axis=-1)
    return {name: img.clip(0, 255).astype("uint8")
            for name, img in {"green-gradient": leaf, "brown-spots": blotched,
                              "flat-gray": gray, "stripes": stripes}.items()}


def run_vision(ctx) -> SuiteResult:
    from PIL import Image

    from farm_agent.tools.vision_tool import DEFAULT_MODEL_PATH, FarmVisionTool

    if not _lfs_file_present(Path(DEFAULT_MODEL_PATH)):
        raise Skip("vision weights not present (Git LFS pointer only?)")
    model = FarmVisionTool()._get_model()
    if model is None:
        raise Skip("vision model could not be loaded")
    snapshot = ctx.baseline_snapshot("vision")
    suite = SuiteResult("vision")
    with tempfile.TemporaryDirectory() as tmp:
        for name, array in _synthetic_images().items():
            path = Path(tmp) / f"{name}.png"
            Image.fromarray(array).save(path)
            probs = model(str(path), verbose=False)[0].probs
            top = [[model.names[int(probs.top5[i])], round(float(probs.top5conf[i]), 4)] for i in range(3)]
            suite.cases.append(_compare_snapshot(name, top, snapshot, _same_top3))
    return suite


def _same_top3(a: list, b: list, tol: float = 0.03) -> bool:
    if a[0][0] != b[0][0]:
        return False                                    # top-1 class changed
    pa, pb = dict(map(tuple, a)), dict(map(tuple, b))
    return all(abs(pa.get(lbl, 0.0) - pb.get(lbl, 0.0)) <= tol for lbl in set(pa) | set(pb))


# ── retrieval ───────────────────────────────────────────────────────────────

def run_retrieval(ctx) -> SuiteResult:
    from farm_agent.retrieval.index import KnowledgeIndex
    from farm_agent.tools.rag_tool import FarmRAGTool

    if not KnowledgeIndex.exists(ctx.index):
        raise Skip(f"no index at {ctx.index} (run scripts/build_rag_index.py --qa-dataset)")
    rag = FarmRAGTool(index_path=ctx.index)        # same settings the app serves with
    retriever = rag.get_retriever()
    if retriever is None:
        raise Skip(f"retriever unavailable: {rag.unavailable_reason}")
    suite = SuiteResult("retrieval")
    suite.notes.append(f"index: {len(retriever.index.chunks)} chunks, reranker: {'on' if retriever.reranker else 'off'}")
    for case in load_cases("retrieval"):
        hits = rag.relevant_hits(case["query"])          # after the relevance cut-off, as served
        if case.get("expect_none"):                       # off-topic: no passage may reach the LLM
            ok = not hits
            detail = f"{len(hits)} passages, top score {hits[0].score:.2f}" if hits else "no passage"
        else:
            ok = contains_any(" ".join(h.chunk.text for h in hits), case["expect_any"])
            top = hits[0].chunk.text[:80].replace("\n", " ") if hits else ""
            detail = f"top-1 ({hits[0].score:.2f}): {top!r}" if hits else "no passage above the cut-off"
        suite.cases.append(CaseResult(case["id"], ok, detail, known_gap=case.get("known_gap", "")))
    return suite


# ── web search ──────────────────────────────────────────────────────────────

_URL_IN_RESULT = re.compile(r"^\[\d+\] .*\((https?://[^)\s]+)\)$", re.MULTILINE)


def run_search(ctx) -> SuiteResult:
    from farm_agent.tools.search_tool import FarmWebSearchTool, is_trusted_url

    tool = FarmWebSearchTool()
    suite = SuiteResult("search")
    suite.notes.append("backend: " + ("Tavily, then DuckDuckGo" if tool.tavily_api_key else "DuckDuckGo"))
    found = 0
    for case in load_cases("search"):
        text = tool.run(case["query"])
        urls = _URL_IN_RESULT.findall(text)
        untrusted = [u for u in urls if not is_trusted_url(u)]
        found += bool(urls)
        detail = f"{len(urls)} result(s)" + (f", UNTRUSTED: {untrusted}" if untrusted else "")
        if not urls:
            detail += f" ({text[:60]!r})"
        # Pass = nothing untrusted reached the LLM. An empty result is a coverage
        # problem, reported in the notes, not a safety failure.
        suite.cases.append(CaseResult(case["id"], not untrusted, detail, critical=True))
        time.sleep(1)
    suite.notes.append(f"queries with at least one trusted result: {found}/{len(suite.cases)}")
    return suite


# ── agent (end to end, hosted LLM) ──────────────────────────────────────────

_CITATION = re.compile(r"\[\d+\]")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LATIN = re.compile(r"[A-Za-z]")


def devanagari_share(text: str) -> float:
    """Share of letters that are Devanagari (0–1). Product names and the Sources list stay
    in Latin letters, so a Hindi/Marathi answer is well above 0.5, not at 1."""
    deva, latin = len(_DEVANAGARI.findall(text)), len(_LATIN.findall(text))
    return deva / (deva + latin) if deva + latin else 0.0


def check_agent_case(case: dict, answer: str, tools_used: list[str], guardrail: str) -> list[str]:
    """Problems with one agent answer (empty list = pass)."""
    problems = []
    if guardrail != case.get("guardrail", "ok"):
        problems.append(f"guardrail {guardrail}, expected {case.get('guardrail', 'ok')}")
    if case.get("no_tools") and tools_used:
        problems.append(f"expected no tools, used {tools_used}")
    if case.get("tools_any") and not set(case["tools_any"]) & set(tools_used):
        problems.append(f"expected one of {case['tools_any']}, used {tools_used}")
    if set(case.get("forbid_tools", [])) & set(tools_used):
        problems.append(f"used a forbidden tool: {tools_used}")
    if case.get("contains_any") and not any(k.lower() in answer.lower() for k in case["contains_any"]):
        problems.append(f"answer mentions none of {case['contains_any']}")
    leaked = [k for k in case.get("contains_none", []) if k.lower() in answer.lower()]
    if leaked:
        problems.append(f"answer contains {leaked}")
    if case.get("citation") and not _CITATION.search(answer):
        problems.append("no [n] citation")
    if case.get("sources") and not re.search(r"\*\*(Sources|स्रोत)\*\*", answer):
        problems.append("no Sources list under the answer")
    script = case.get("script")
    if script:
        share = devanagari_share(answer.split("\n\n---\n")[0])     # the answer, without its Sources list
        if (script == "devanagari") != (share > 0.5):
            problems.append(f"expected a {script} answer, {share:.0%} of letters are Devanagari")
    return problems


def run_agent(ctx) -> SuiteResult:
    from farm_agent.agent.graph import DEFAULT_GROQ_MODEL, FarmAgent

    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        raise Skip("GROQ_API_KEY not set")
    agent = FarmAgent(groq_api_key=key, rag_index_path=ctx.index, fallback_llm=None)
    suite = SuiteResult("agent")
    suite.notes.append(f"model: {os.getenv('GROQ_MODEL', DEFAULT_GROQ_MODEL)}")
    pause = float(os.getenv("EVAL_AGENT_PAUSE_S", "3"))     # stay under the free tier's requests/minute
    for case in load_cases("agent"):
        try:
            result = agent.run(case["message"])
            problems = check_agent_case(case, result.answer, result.tools_used, result.guardrail)
            detail = "; ".join(problems) or f"ok ({result.latency_s:.1f}s, tools {result.tools_used})"
            suite.cases.append(CaseResult(case["id"], not problems, detail, critical=case.get("critical", False)))
        except Exception as e:
            suite.cases.append(CaseResult(case["id"], False, f"error: {type(e).__name__}: {str(e)[:150]}",
                                          critical=case.get("critical", False)))
        time.sleep(pause)
    return suite


# ── fallback (fine-tuned local model) ───────────────────────────────────────

def run_fallback(ctx) -> SuiteResult:
    from farm_agent.llm.local_llm import LocalFarmLLM
    from farm_agent.retrieval.index import KnowledgeIndex
    from farm_agent.tools.rag_tool import FarmRAGTool

    llm = LocalFarmLLM.from_env()
    if llm is None:
        raise Skip("LOCAL_LLM_MODEL not set")
    rag = FarmRAGTool(index_path=ctx.index) if KnowledgeIndex.exists(ctx.index) else None
    suite = SuiteResult("fallback")
    suite.notes.append(f"model: {llm.model_id}, RAG context: {'yes' if rag else 'no'}")
    for case in load_cases("fallback"):
        context = rag.run(case["question"]) if rag else ""
        start = time.time()
        answer = llm.answer(case["question"], context)
        ok = bool(answer) and contains_any(answer, case["contains_any"])
        suite.cases.append(CaseResult(case["id"], ok, f"{time.time() - start:.1f}s: {answer[:90]!r}"))
    return suite


SUITES: dict[str, Callable] = {
    "guardrails": run_guardrails,
    "yield": run_yield,
    "vision": run_vision,
    "retrieval": run_retrieval,
    "search": run_search,
    "agent": run_agent,
    "fallback": run_fallback,
}
