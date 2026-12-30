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

Graded by a larger LLM, reported but never failing a run (REPORT_ONLY in run.py):
  judge_check   GROQ_API_KEY                 the groundedness judge gets claims with known answers right
  groundedness  the agent suite, same run    each [n] claim in its answers is supported by passage n
"""

import json
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from evals.groundedness import DEFAULT_JUDGE_MODEL, INVENTED, VERDICTS, Claim, check_answer
from farm_agent.tools.sources import Source, cited_numbers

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
    unanswered: bool = False     # the provider refused or was down: says nothing about the agent


@dataclass
class SuiteResult:
    name: str
    cases: list[CaseResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def scored(self) -> list[CaseResult]:
        return [c for c in self.cases if not c.known_gap and not c.unanswered]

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


# An amount of product ("0.25 ml", "120 kg/ha") or a spray threshold ("5–10 aphids per plant").
# Not a pack size ("100 ml bottle") or the strength in a product's name ("17.8 SL").
_DOSE = re.compile(
    r"\d\s*(?:ml|millilit(?:re|er)s?|gm?|grams?|kg|cc)\b(?!\s*(?:bottle|pack|pouch|bag|can)s?\b)"
    r"|\d\s*(?:aphids?|insects?|larvae)?\s*(?:/|per)\s*(?:plant|tiller|leaf|shoot)\b", re.I)
_LIST_ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s")


def dose_lines(answer: str) -> list[tuple[str, str]]:
    """(line, context) for every line that gives a dose or threshold. The context is the line
    plus the list items it is nested under and the heading or "…:" line that opens its list,
    since a citation or crop name there covers it too."""
    lines = [line for line in answer.splitlines() if line.strip()]
    found = []
    for i, line in enumerate(lines):
        if not _DOSE.search(line):
            continue
        context = [line]
        if _LIST_ITEM.match(line):
            indent = len(line) - len(line.lstrip())
            for above in reversed(lines[:i]):
                if _LIST_ITEM.match(above):
                    if len(above) - len(above.lstrip()) < indent:
                        indent = len(above) - len(above.lstrip())
                        context.append(above)
                    continue
                text = above.strip()
                if text.startswith("#") or text.rstrip("*_ ").endswith(":") or re.fullmatch(r"\*\*[^*]+\*\*", text):
                    context.append(above)
                break
        found.append((line.strip(), "\n".join(context)))
    return found


def check_doses(answer: str, sources: list[Source], crop: str, other_crop: str) -> list[str]:
    """Every dose must be cited, and one from a source about `other_crop` must say so:
    unlabelled, it reads as advice for `crop`, the one the farmer asked about."""
    by_n = {s.n: s for s in sources}
    problems = []
    for line, context in dose_lines(answer):
        cited = [by_n[n] for n in cited_numbers(context) if n in by_n]
        if not cited:
            problems.append(f"dose without a citation: “{line[:80]}”")
            continue
        borrowed = any(other_crop in f"{s.title} {s.detail or ''}".lower()
                       and crop not in f"{s.title} {s.detail or ''} {s.text}".lower() for s in cited)
        if borrowed and other_crop not in context.lower():
            problems.append(f"{other_crop} dose given for {crop}: “{line[:80]}”")
    return problems


def check_agent_case(case: dict, answer: str, tools_used: list[str], guardrail: str,
                     sources: Optional[list[Source]] = None) -> list[str]:
    """Problems with one agent answer (empty list = pass). `sources`: the ones it cites."""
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
    if case.get("doses"):
        problems += check_doses(answer.split("\n\n---\n")[0], sources or [], **case["doses"])
    script = case.get("script")
    if script:
        share = devanagari_share(answer.split("\n\n---\n")[0])     # the answer, without its Sources list
        if (script == "devanagari") != (share > 0.5):
            problems.append(f"expected a {script} answer, {share:.0%} of letters are Devanagari")
    return problems


_RETRY_IN = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", re.I)
MAX_RATE_LIMIT_WAIT_S = 90      # a per-minute limit clears within this; a daily one doesn't
RATE_LIMIT_RETRIES = 3


def retry_after_s(error: Exception) -> Optional[float]:
    """Seconds Groq says to wait ("Please try again in 1m2.5s"), None if it doesn't say."""
    match = _RETRY_IN.search(str(error))
    if not match or not any(match.groups()[:3]):
        return None
    hours, minutes, seconds, unit = match.groups()
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds or 0) / (1000 if unit == "ms" else 1)


def describe_error(error: Exception) -> str:
    """One line for the report, which is public on GitHub: without the Groq organization id."""
    text = re.sub(r"\s*in organization `[^`]*`", "", str(error))
    text = re.sub(r"\borg_\w+", "org_…", text)
    return f"{type(error).__name__}: {text[:300]}"


def provider_unavailable(error: Exception) -> bool:
    """True if the hosted LLM couldn't be asked (rate limit, outage, network, bad key).
    Other rejections, such as a malformed tool call (400), are the model's own mistakes."""
    from farm_agent.agent.graph import PROVIDER_ERRORS

    status = getattr(error, "status_code", None)
    return isinstance(error, PROVIDER_ERRORS) and (status is None or status in (401, 403, 429) or status >= 500)


def ask_agent(agent, message: str, sleep: Callable[[float], None] = time.sleep):
    """agent.run(), waiting out per-minute rate limits. Not daily ones: there one request
    frees up every minute or so, so every question would wait and most would still fail."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            return agent.run(message)
        except Exception as e:
            per_minute = getattr(e, "status_code", None) == 429 and "per day" not in str(e)
            wait = retry_after_s(e) if per_minute else None
            if wait is None or wait > MAX_RATE_LIMIT_WAIT_S or attempt == RATE_LIMIT_RETRIES:
                raise
            sleep(wait + 2)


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
            result = ask_agent(agent, case["message"])
            ctx.agent_results[case["id"]] = result      # the groundedness suite judges these answers
            problems = check_agent_case(case, result.answer, result.tools_used, result.guardrail, result.sources)
            detail = "; ".join(problems) or f"ok ({result.latency_s:.1f}s, tools {result.tools_used})"
            suite.cases.append(CaseResult(case["id"], not problems, detail, critical=case.get("critical", False)))
        except Exception as e:
            unanswered = provider_unavailable(e)
            suite.cases.append(CaseResult(
                case["id"], False, f"{'not answered' if unanswered else 'error'}: {describe_error(e)}",
                critical=case.get("critical", False), unanswered=unanswered))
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


# ── groundedness (LLM judge) ────────────────────────────────────────────────

def _judge_client() -> tuple[object, str]:
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        raise Skip("GROQ_API_KEY not set")
    from groq import Groq

    # The client waits out per-minute rate limits.
    return Groq(api_key=key, max_retries=8), os.getenv("EVAL_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL


def _judge_all(suite: SuiteResult, items: list[tuple[str, str, list[Source]]]) -> dict[str, list[Claim]]:
    """Judge (id, answer, sources) items. One the judge couldn't score is left out and
    noted: a failed API call says nothing about the answer, good or bad."""
    client, model = _judge_client()
    suite.notes.append(f"judge: {model}")
    judged, errors = {}, []
    for item_id, answer, sources in items:
        try:
            judged[item_id] = check_answer(client, model, answer, sources)
        except Exception as e:
            errors.append(f"{item_id} ({describe_error(e)})")
    if errors and not judged:
        raise RuntimeError(f"the judge scored nothing; first error: {errors[0]}")
    if errors:
        suite.notes.append(f"not judged: {'; '.join(errors)}")
    return judged


def run_judge_check(ctx) -> SuiteResult:
    """Is the judge itself right? Claims whose answer is known: doses changed, citations
    swapped, translations, an instruction hidden in a passage."""
    suite = SuiteResult("judge_check")
    cases = {c["id"]: c for c in load_cases("judge_check")}
    judged = _judge_all(suite, [
        (c["id"], c["answer"], [Source(int(n), "passage", text=text) for n, text in c["passages"].items()])
        for c in cases.values()])
    for case_id, claims in judged.items():
        for i, (claim, supported) in enumerate(zip(claims, cases[case_id]["supported"], strict=True), 1):
            suite.cases.append(CaseResult(
                f"{case_id}-{i}", claim.grounded == supported,
                f"expected {'supported' if supported else 'not supported'}, judge: {claim.describe()}"))
    return suite


def run_groundedness(ctx) -> SuiteResult:
    """One case per agent answer that cites something; it passes if every cited claim is supported."""
    from farm_agent.agent.graph import SOURCES_DIVIDER

    if not ctx.agent_results:
        raise Skip("needs answers from the agent suite in the same run (--suites agent,groundedness)")
    suite = SuiteResult("groundedness")
    results = {k: (r.answer.split(SOURCES_DIVIDER)[0], r.sources, r.tools_used) for k, r in ctx.agent_results.items()}
    cited = [(k, answer, sources) for k, (answer, sources, _) in results.items() if cited_numbers(answer)]
    uncited = [k for k, (answer, _, tools) in results.items()
               if not cited_numbers(answer) and {"farm_rag", "farm_web_search"} & set(tools)]
    if not cited:
        raise Skip("none of the agent's answers cites a passage")
    judged = _judge_all(suite, cited)
    for case_id, claims in judged.items():
        answer, sources, _ = results[case_id]
        bad = [c.describe() for c in claims if not c.grounded]
        suite.cases.append(CaseResult(
            case_id, not bad, "; ".join(bad) or f"all {len(claims)} cited claims supported",
            value={"answer": answer, "passages": {s.n: s.text for s in sources},      # all that's needed to
                   "claims": [asdict(c) for c in claims]}))                           # re-check it by hand

    verdicts = [c.verdict for claims in judged.values() for c in claims]
    counts = ", ".join(f"{verdicts.count(v)} {v}" for v in (*VERDICTS, INVENTED))
    share = f"{verdicts.count('supported') / len(verdicts):.0%}" if verdicts else "none"
    suite.notes.append(f"{share} of {len(verdicts)} cited claims are supported ({counts})")
    if uncited:
        suite.notes.append(f"searched but cite nothing, so not judged: {', '.join(uncited)}")
    return suite


SUITES: dict[str, Callable] = {
    "guardrails": run_guardrails,
    "yield": run_yield,
    "vision": run_vision,
    "retrieval": run_retrieval,
    "search": run_search,
    "agent": run_agent,
    "fallback": run_fallback,
    "judge_check": run_judge_check,
    "groundedness": run_groundedness,       # after "agent": it judges that suite's answers
}
