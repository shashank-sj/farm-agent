"""The groundedness judge, offline: claim splitting, reply checking and the two suites that use it."""

import json
from types import SimpleNamespace

import pytest

from evals import run as evals_run
from evals import suites
from evals.groundedness import INVENTED, check_answer, cited_claims
from evals.suites import CaseResult, Skip, SuiteResult, load_cases, run_groundedness, run_judge_check
from farm_agent.agent.graph import SOURCES_DIVIDER, AgentResult
from farm_agent.retrieval.index import Chunk
from farm_agent.tools.rag_tool import source_for_chunk
from farm_agent.tools.search_tool import FarmWebSearchTool
from farm_agent.tools.sources import Source


class FakeJudge:
    """Stands in for the Groq client: returns scripted replies (dicts, or exceptions to raise)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.prompts.append(kwargs["messages"][0]["content"])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(reply)))])


def verdicts(*values):
    return {"claims": [{"id": i, "verdict": v, "reason": "because"} for i, v in enumerate(values, 1)]}


def split(answer):
    return [(c.text, c.cited) for c in cited_claims(answer)]


def test_each_citation_becomes_one_claim():
    answer = ("### 🌱 Aphids\n**Crop:** Mustard\nAphids suck sap. Spray neem oil [1]. Repeat after 10 days [2, 3].\n\n"
              "**Options**\n1. **Neem oil** – 5 ml per litre [1][2]\n- ⚠️ Avoid spraying at noon [4]\nVisit your KVK.")
    assert split(answer) == [
        ("Spray neem oil", [1]), ("Repeat after 10 days", [2, 3]),
        ("Neem oil** – 5 ml per litre", [1, 2]), ("⚠️ Avoid spraying at noon", [4])]


def test_doses_and_abbreviations_do_not_split_a_claim():
    assert split("Use Imidacloprid 17.8 SL, approx. 0.3 ml per litre [1].") == [
        ("Use Imidacloprid 17.8 SL, approx. 0.3 ml per litre", [1])]


def test_citation_position_variants():
    assert split("Spray neem oil. [1]") == [("Spray neem oil", [1])]
    assert split("Spray neem oil.\n[1]") == [("Spray neem oil", [1])]
    assert split("Spray neem oil [1], [2] and [3].") == [("Spray neem oil", [1, 2, 3])]
    assert split("According to [1], spray neem oil. Then wait.") == [("spray neem oil", [1])]
    assert split("[1] के अनुसार नीम का तेल छिड़कें।") == [("के अनुसार नीम का तेल छिड़कें", [1])]
    assert split("नीम का तेल छिड़कें [1]। 10 दिन बाद दोहराएं [2]।") == [
        ("नीम का तेल छिड़कें", [1]), ("10 दिन बाद दोहराएं", [2])]
    assert split("No citations here.") == []


def test_the_judge_sees_the_cited_passages_only():
    judge = FakeJudge(verdicts("supported", "Partial"))
    sources = [Source(1, "a", text="Neem at 5 ml."), Source(2, "b", text="NOT CITED"), Source(3, "c", text="Urea.")]
    claims = check_answer(judge, "m", "Use neem [1]. Use urea [3].", sources)
    assert [c.verdict for c in claims] == ["supported", "partial"]
    assert [c.grounded for c in claims] == [True, False]
    assert "Neem at 5 ml." in judge.prompts[0] and "NOT CITED" not in judge.prompts[0]


def test_a_citation_no_tool_returned_is_invented_without_asking_the_judge():
    judge = FakeJudge()
    [claim] = check_answer(judge, "m", "Use neem [1][7].", [Source(1, "a", text="Neem.")])
    assert claim.verdict == INVENTED and "[7]" in claim.reason and not claim.grounded
    assert judge.prompts == []


@pytest.mark.parametrize("reply", [
    verdicts("supported"),                      # the second claim is missing
    verdicts("supported", "fine"),              # not one of the verdicts
    {"claims": "all good"}, {"verdict": "supported"}, [],
])
def test_an_incomplete_judge_reply_is_an_error_not_a_pass(reply):
    with pytest.raises(ValueError):
        check_answer(FakeJudge(reply), "m", "Use neem [1]. Use urea [1].", [Source(1, "a", text="x")])


def test_sources_carry_the_text_the_model_was_shown():
    chunk = Chunk(id=0, text=" Sow in November. ", source="wheat.txt", metadata={})
    assert source_for_chunk(1, chunk).text == "Sow in November."
    qa = Chunk(id=0, text="Q: When to sow?\nA: In November.", source="x", metadata={"kind": "qa"})
    assert source_for_chunk(1, qa).text == "Q: When to sow?\nA: In November."
    tool = FarmWebSearchTool(snippet_chars=10)
    shown, [source] = tool._format([{"title": "Onion", "url": "https://enam.gov.in", "content": "0123456789CUT"}])
    assert source.text == "Onion\n0123456789" and "0123456789" in shown and "CUT" not in shown


def test_judge_check_cases_have_one_label_per_claim():
    labels = []
    for case in load_cases("judge_check"):
        claims = cited_claims(case["answer"])
        assert len(claims) == len(case["supported"]), case["id"]
        assert {n for c in claims for n in c.cited} <= {int(n) for n in case["passages"]}, case["id"]
        labels += case["supported"]
    assert labels.count(True) >= 5 and labels.count(False) >= 5     # a judge that always says one thing scores badly


def use_judge(monkeypatch, *replies):
    judge = FakeJudge(*replies)
    monkeypatch.setattr(suites, "_judge_client", lambda: (judge, "fake-judge"))
    return judge


def test_judge_check_scores_agreement_with_the_labels(monkeypatch):
    cases = load_cases("judge_check")
    use_judge(monkeypatch, *[verdicts(*["supported"] * len(c["supported"])) for c in cases])
    suite = run_judge_check(None)
    labels = [s for c in cases for s in c["supported"]]
    assert len(suite.cases) == len(labels) and suite.score == sum(labels) / len(labels)


def agent_context(**answers):
    ctx = evals_run.Context("no-index", {})
    sources = [Source(1, "guide", text="Neem oil at 5 ml per litre.")]
    ctx.agent_results = {k: AgentResult(answer=a, tools_used=["farm_rag"], sources=sources) for k, a in answers.items()}
    return ctx


def test_groundedness_judges_the_agents_cited_answers(monkeypatch):
    judge = use_judge(monkeypatch, verdicts("supported"), verdicts("supported", "unsupported"), TimeoutError("slow"))
    suite = run_groundedness(agent_context(
        good=f"Use neem oil [1].{SOURCES_DIVIDER}**Sources**\n- [1] guide",
        bad="Use neem oil [1]. Use 50 ml [1].", down="Use neem oil [1].", plain="Use neem oil."))
    assert {c.id: c.passed for c in suite.cases} == {"good": True, "bad": False}
    assert "50 ml" in suite.cases[1].detail and suite.cases[1].value["passages"][1].startswith("Neem oil")
    notes = "\n".join(suite.notes)
    assert "67% of 3 cited claims are supported (2 supported, 0 partial, 1 unsupported, 0 invented)" in notes
    assert "not judged: down (TimeoutError" in notes and "cite nothing, so not judged: plain" in notes
    assert "**Sources**" not in judge.prompts[0]


def test_groundedness_is_skipped_without_agent_answers_and_errors_if_nothing_was_judged(monkeypatch):
    use_judge(monkeypatch, TimeoutError("slow"))
    with pytest.raises(Skip):
        run_groundedness(evals_run.Context("no-index", {}))
    with pytest.raises(Skip):
        run_groundedness(agent_context(plain="Use neem oil."))
    with pytest.raises(RuntimeError, match="scored nothing"):
        run_groundedness(agent_context(down="Use neem oil [1]."))


def _crash(ctx):
    raise RuntimeError("judge down")


@pytest.mark.parametrize("name, expected", [("groundedness", 0), ("yield", 1)])
@pytest.mark.parametrize("suite_fn", [
    lambda ctx: SuiteResult("x", [CaseResult("a", False, critical=True)]), _crash], ids=["failing", "crashing"])
def test_report_only_suites_never_fail_the_run(monkeypatch, tmp_path, name, expected, suite_fn):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setitem(suites.SUITES, name, suite_fn)
    code = evals_run.main(["--suites", name, "--out", str(tmp_path), "--baseline", str(tmp_path / "none.json")])
    assert code == expected
