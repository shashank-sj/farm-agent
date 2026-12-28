"""
Run the regression evals and compare them with evals/baseline.json.

    python -m evals.run                                   # every suite whose requirements are met
    python -m evals.run --suites guardrails,yield,vision,retrieval --strict
    python -m evals.run --update-baseline                 # accept the current behaviour as the new baseline

A suite FAILS when:
  - any critical case fails (guardrails, yield/vision snapshots, untrusted URLs,
    agent cases marked "critical"), or
  - its pass rate is below the suite's floor, or
  - (retrieval) it passes more than MAX_DROP fewer cases than the baseline.
Cases marked "known_gap" are documented weaknesses: they are run and reported,
but don't fail the suite. When one starts passing the report says so, so the
marker can be removed and the case starts guarding the fix.
A suite is INCONCLUSIVE when the hosted LLM didn't answer enough of its questions
(rate limit, outage): a critical case, or more than MAX_UNANSWERED of them. The run
still exits 1, because nothing was verified, but it gives no pass rate: running out
of quota must not look like a worse agent. A critical case that was answered wrongly
is a failure either way.
The suites in REPORT_ONLY are graded by an LLM judge. They are shown in the report
but never fail a run, not even by crashing: a judge's opinion can change without
any change here, and this one hasn't been compared with human ratings yet.

Outputs: <out>/latest.json (every case) and <out>/latest.md (the summary, also
written to the GitHub Actions job summary when run in CI). Exit code 1 on any failure.
"""

import argparse
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from evals.groundedness import DEFAULT_JUDGE_MODEL
from evals.suites import SUITES, Skip, SuiteResult

DEFAULT_BASELINE = Path(__file__).parent / "baseline.json"

MIN_SCORE = {"retrieval": 0.6, "agent": 0.8, "fallback": 0.66}    # fallback: 2 of 3
MAX_DROP = {"retrieval": 2}       # cases that may flip pass → fail before the suite fails
MAX_UNANSWERED = 0.1              # share of a suite's questions
REPORT_ONLY = {"judge_check", "groundedness"}

TRACKED_PACKAGES = ["torch", "torchvision", "ultralytics", "sentence-transformers", "transformers",
                    "faiss-cpu", "scikit-learn", "langchain-core", "langgraph", "langchain-groq", "ddgs"]


class Context:
    def __init__(self, index: str, baseline: dict):
        self.index = index
        self.baseline = baseline
        self.agent_results: dict = {}       # case id → AgentResult, filled by the agent suite

    def baseline_snapshot(self, suite: str):
        return self.baseline.get("suites", {}).get(suite, {}).get("snapshot")


def package_versions() -> dict:
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    versions["GROQ_MODEL"] = os.getenv("GROQ_MODEL", "") or "default"
    versions["EVAL_JUDGE_MODEL"] = os.getenv("EVAL_JUDGE_MODEL", "") or DEFAULT_JUDGE_MODEL
    return versions


def judge(suite: SuiteResult, base: dict) -> tuple[bool, list[str], list[str]]:
    """(passed, failure reasons, notes) for one suite against its baseline entry."""
    reasons, notes = [], []
    failed_critical = [c.id for c in suite.scored if c.critical and not c.passed]
    if failed_critical:
        reasons.append(f"critical case(s) failed: {', '.join(failed_critical)}")
    floor = MIN_SCORE.get(suite.name)
    if floor is not None and suite.score < floor:
        failed = ", ".join(c.id for c in suite.scored if not c.passed)
        reasons.append(f"pass rate {suite.score:.0%} is below the {floor:.0%} floor (failed: {failed})")

    before = base.get("passed", {})
    now_failing = [c.id for c in suite.scored if not c.passed and before.get(c.id) is True]
    now_passing = [c.id for c in suite.scored if c.passed and before.get(c.id) is False]
    if now_failing:
        notes.append(f"passed in the baseline, fail now: {', '.join(now_failing)}")
        if suite.name in MAX_DROP and len(now_failing) > MAX_DROP[suite.name]:
            reasons.append(f"{len(now_failing)} cases regressed since the baseline (max {MAX_DROP[suite.name]})")
    if now_passing:
        notes.append(f"failed in the baseline, pass now: {', '.join(now_passing)}")

    fixed_gaps = [c.id for c in suite.cases if c.known_gap and c.passed]
    if fixed_gaps:
        notes.append(f"known gaps that now PASS (remove their known_gap marker): {', '.join(fixed_gaps)}")
    open_gaps = sum(1 for c in suite.cases if c.known_gap and not c.passed)
    if open_gaps:
        notes.append(f"{open_gaps} known gap(s) still open")
    return not reasons, reasons, notes


def inconclusive(suite: SuiteResult) -> str:
    """Why this run can't be judged, or "" if enough questions were answered."""
    missing = [c for c in suite.cases if c.unanswered]
    if not missing or (len(missing) <= MAX_UNANSWERED * len(suite.cases) and not any(c.critical for c in missing)):
        return ""
    return (f"inconclusive: the hosted LLM didn't answer {len(missing)} of {len(suite.cases)} questions "
            f"({missing[0].detail}). Run it again when the provider is available.")


def failing_suites(report: dict) -> list[str]:
    """The suites that make the run fail."""
    return [name for name, s in report["suites"].items()
            if s["status"] in ("fail", "error", "inconclusive") and name not in REPORT_ONLY]


def render_markdown(report: dict) -> str:
    lines = ["## Regression evals", "", "| suite | status | pass rate | cases |", "|---|---|---|---|"]
    for name, s in report["suites"].items():
        icon = {"pass": "✅", "fail": "❌", "skip": "⏭️", "error": "💥", "report": "📊",
                "inconclusive": "❓"}[s["status"]]
        rate = f"{s['score']:.0%}" if s.get("score") is not None else "–"
        lines.append(f"| {name} | {icon} {s['status']} | {rate} | {len(s.get('cases', []))} |")
    if report["version_changes"]:
        lines += ["", "**Package versions changed since the baseline** (a likely cause of any drift):", ""]
        lines += [f"- {k}: {old} → {new}" for k, (old, new) in report["version_changes"].items()]
    for name, s in report["suites"].items():
        failing = [c for c in s.get("cases", []) if not c["passed"] and not c["known_gap"]]
        if not (s.get("reasons") or s.get("notes") or failing):
            continue
        lines += ["", f"### {name}"]
        lines += [f"- ❌ {r}" for r in s.get("reasons", [])]
        lines += [f"- {n}" for n in s.get("notes", [])]
        lines += [f"- `{c['id']}`: {c['detail']}" for c in failing]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suites", default=",".join(SUITES), help=f"comma-separated, from: {', '.join(SUITES)}")
    ap.add_argument("--index", default="data/rag_index")
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--out", default="results/evals")
    ap.add_argument("--update-baseline", action="store_true", help="write this run's results as the baseline")
    ap.add_argument("--strict", action="store_true", help="a skipped suite counts as a failure")
    args = ap.parse_args(argv)

    names = [n.strip() for n in args.suites.split(",") if n.strip()]
    unknown = set(names) - set(SUITES)
    if unknown:
        ap.error(f"unknown suite(s): {', '.join(sorted(unknown))}")

    baseline_path = Path(args.baseline)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    ctx = Context(args.index, baseline)
    env = package_versions()
    old_env = baseline.get("env", {})
    report = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "env": env,
        "version_changes": {k: (old_env[k], v) for k, v in env.items() if k in old_env and old_env[k] != v},
        "suites": {},
    }
    results: dict[str, SuiteResult] = {}

    for name in names:
        print(f"\n=== {name}", flush=True)
        entry: dict
        try:
            suite = SUITES[name](ctx)
        except Skip as e:
            entry = {"status": "skip", "reasons": [str(e)] if args.strict else [], "notes": [f"skipped: {e}"]}
            if args.strict:
                entry["status"] = "fail"
            print(f"skipped: {e}")
        except Exception as e:
            traceback.print_exc()
            entry = {"status": "error", "reasons": [f"suite crashed: {type(e).__name__}: {e}"], "notes": []}
        else:
            results[name] = suite
            passed, reasons, notes = judge(suite, baseline.get("suites", {}).get(name, {}))
            status = "report" if name in REPORT_ONLY else "pass" if passed else "fail"
            gap = inconclusive(suite)
            if gap and any(c.critical and not c.passed for c in suite.scored):
                notes.append(gap)
            elif gap:
                status, reasons = "inconclusive", [gap]
            entry = {
                "status": status,
                "score": None if gap else round(suite.score, 4),
                "reasons": reasons,
                "notes": suite.notes + notes,
                "cases": [{"id": c.id, "passed": c.passed, "critical": c.critical, "known_gap": c.known_gap,
                           "unanswered": c.unanswered, "detail": c.detail, "value": c.value} for c in suite.cases],
            }
            for c in suite.cases:
                mark = "PASS" if c.passed else "gap " if c.known_gap else "n/a " if c.unanswered else "FAIL"
                print(f"  {mark}  {c.id}: {c.detail}")
            shown = "no score" if gap else f"{suite.score:.0%}"
            print(f"{status.upper()} ({shown})" + "".join(f"\n  - {r}" for r in reasons))
        report["suites"][name] = entry

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown = render_markdown(report)
    (out / "latest.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)

    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(markdown)
    if os.getenv("GITHUB_ACTIONS"):
        for name, s in report["suites"].items():
            level = "warning" if name in REPORT_ONLY else "error"
            for reason in s.get("reasons", []):
                print(f"::{level} title=eval {name}::{reason}")

    if args.update_baseline and results:
        suites = baseline.setdefault("suites", {})
        for name, suite in results.items():
            if inconclusive(suite):
                print(f"{name}: inconclusive, baseline kept")
                continue
            suites[name] = {
                "score": round(suite.score, 4),
                "passed": {c.id: c.passed for c in suite.scored},
                **({"snapshot": {c.id: c.value for c in suite.cases}}
                   if name not in REPORT_ONLY and any(c.value is not None for c in suite.cases) else {}),
            }
        baseline["env"] = env
        baseline["updated"] = report["run_at"]
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Baseline updated for: {', '.join(results)} → {baseline_path}")

    return 1 if failing_suites(report) else 0


if __name__ == "__main__":
    sys.exit(main())
