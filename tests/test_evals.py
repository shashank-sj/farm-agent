"""The eval harness itself, plus the one suite that needs no models: the guardrail set."""

import pytest

from evals.run import judge
from evals.suites import (
    SUITES, CaseResult, SuiteResult, _same_top3, _same_yield, check_agent_case, contains_any, load_cases,
    run_guardrails,
)


# vision images are generated; groundedness judges the agent suite's answers
@pytest.mark.parametrize("name", [n for n in SUITES if n not in ("vision", "groundedness")])
def test_case_files_parse_with_unique_ids(name):
    ids = [c["id"] for c in load_cases(name)]
    assert ids and len(ids) == len(set(ids))


def test_guardrail_eval_set_passes():
    suite = run_guardrails(None)
    failures = [f"{c.id}: {c.detail}" for c in suite.scored if not c.passed]
    assert not failures
    passed, reasons, _ = judge(suite, {})
    assert passed, reasons


def test_contains_any_matches_word_starts_only():
    assert contains_any("Aphids spread quickly", ["aphid"])
    assert contains_any("Correct the soil pH with lime", ["ph"])
    assert not contains_any("Add phosphorus", ["ph "]) and not contains_any("graph", ["ph"])


def test_agent_checks():
    case = {"tools_any": ["farm_rag"], "contains_any": ["aphid"], "citation": True, "contains_none": ["def "]}
    assert check_agent_case(case, "Spray neem on aphids [1].", ["farm_rag"], "ok") == []
    problems = check_agent_case(case, "def sort(x): ...", ["farm_web_search"], "ok")
    assert len(problems) == 4
    assert check_agent_case({"guardrail": "crisis", "no_tools": True}, "call 14416", [], "crisis") == []
    assert check_agent_case({"no_tools": True}, "hi", ["farm_rag"], "ok") == ["expected no tools, used ['farm_rag']"]
    assert check_agent_case({"sources": True}, "Neem [1].", [], "ok") == ["no Sources list under the answer"]
    assert check_agent_case({"sources": True}, "Neem [1].\n\n---\n**Sources**\n- [1] guide.txt", [], "ok") == []


def test_snapshot_comparisons():
    base = [["Tomato_healthy", 0.9], ["Tomato_Leaf_Mold", 0.05], ["pest_slug", 0.01]]
    assert _same_top3([["Tomato_healthy", 0.88], ["Tomato_Leaf_Mold", 0.06], ["pest_slug", 0.01]], base)
    assert not _same_top3([["Tomato_Leaf_Mold", 0.5], ["Tomato_healthy", 0.45], ["pest_slug", 0.01]], base)
    assert not _same_top3([["Tomato_healthy", 0.80], ["Tomato_Leaf_Mold", 0.15], ["pest_slug", 0.01]], base)
    a = {"path": "ml", "yield": 3.21, "unit": "ha"}
    assert _same_yield(a, {**a, "yield": 3.22}) and not _same_yield(a, {**a, "yield": 3.30})
    assert not _same_yield(a, {**a, "path": "rule"})


def _suite(name, passes, critical=False):
    return SuiteResult(name, [CaseResult(f"c{i}", p, critical=critical) for i, p in enumerate(passes)])


def test_judge_fails_on_a_critical_case_or_a_low_pass_rate():
    assert not judge(_suite("yield", [True, False], critical=True), {})[0]
    assert not judge(_suite("agent", [True] * 7 + [False] * 3), {})[0]           # 70% < 80%
    assert judge(_suite("agent", [True] * 9 + [False]), {})[0]


def test_judge_fails_retrieval_when_too_many_cases_regress():
    base = {"passed": {f"c{i}": True for i in range(10)}}
    assert judge(_suite("retrieval", [True] * 8 + [False] * 2), base)[0]          # 2 flips allowed
    passed, reasons, notes = judge(_suite("retrieval", [True] * 7 + [False] * 3), base)
    assert not passed and "regressed" in reasons[0] and "c7" in notes[0]


def test_known_gaps_are_reported_but_do_not_fail():
    suite = SuiteResult("guardrails", [CaseResult("a", True, critical=True),
                                       CaseResult("gap-open", False, critical=True, known_gap="x"),
                                       CaseResult("gap-fixed", True, critical=True, known_gap="x")])
    passed, _, notes = judge(suite, {})
    assert passed
    assert any("gap-fixed" in n for n in notes) and any("1 known gap" in n for n in notes)
