"""Evals when the hosted LLM can't answer: running out of quota must not look like a worse agent."""

import json

import groq
import httpx
import pytest

from evals import run as evals_run
from evals import suites
from evals.run import inconclusive
from evals.suites import CaseResult, SuiteResult, ask_agent, describe_error, provider_unavailable, retry_after_s

DAILY = ("Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01abc` service tier `on_demand` on "
         "requests per day (RPD): Limit 1000, Used 1000, Requested 1. Please try again in 1m26.4s.")


def groq_error(status, message="refused"):
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com"))
    cls = {429: groq.RateLimitError, 400: groq.BadRequestError, 401: groq.AuthenticationError}.get(
        status, groq.InternalServerError)
    return cls(message, response=response, body=None)


class ScriptedAgent:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)

    def run(self, message):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.mark.parametrize("message, seconds", [
    ("Please try again in 7.5s. Visit", 7.5), ("Please try again in 1m2.5s.", 62.5), ("try again in 2h3m4s", 7384),
    ("try again in 4m", 240), ("try again in 450ms", 0.45), ("Rate limit reached", None),
])
def test_retry_hint(message, seconds):
    assert retry_after_s(Exception(message)) == seconds


def test_a_per_minute_limit_is_waited_out():
    waits = []
    agent = ScriptedAgent(groq_error(429, "try again in 8s"), groq_error(429, "try again in 3s"), "answer")
    assert ask_agent(agent, "q", sleep=waits.append) == "answer"
    assert waits == [10, 5]


@pytest.mark.parametrize("error", [
    groq_error(429, DAILY), groq_error(429, "try again in 14m2s"), groq_error(429, "no hint"),
    groq_error(500), TypeError("bug"),
])
def test_other_errors_are_raised_without_waiting(error):
    waits = []
    with pytest.raises(type(error)):
        ask_agent(ScriptedAgent(error, "answer"), "q", sleep=waits.append)
    assert waits == []


def test_the_public_report_keeps_the_limit_but_not_the_organization():
    text = describe_error(groq_error(429, DAILY))
    assert text.startswith("RateLimitError") and "requests per day (RPD): Limit 1000, Used 1000" in text
    assert "org_" not in text
    assert "01abc" not in describe_error(Exception("no access for org_01abc"))


def test_waiting_gives_up_after_a_few_tries():
    agent = ScriptedAgent(*[groq_error(429, "try again in 1s")] * 10)
    with pytest.raises(groq.RateLimitError):
        ask_agent(agent, "q", sleep=lambda s: None)
    assert len(agent.outcomes) == 10 - 1 - suites.RATE_LIMIT_RETRIES


def test_only_an_unavailable_provider_counts_as_unanswered():
    assert all(provider_unavailable(groq_error(s)) for s in (401, 429, 500, 503))
    assert provider_unavailable(httpx.ConnectError("down")) and provider_unavailable(TimeoutError())
    assert not provider_unavailable(groq_error(400, "tool_use_failed"))      # the model's own mistake
    assert not provider_unavailable(TypeError("bug in our code"))


def agent_suite(passed=0, failed=0, unanswered=0, critical=None):
    """critical: which kind ("failed" / "unanswered") is marked critical."""
    cases = [CaseResult(f"p{i}", True) for i in range(passed)]
    cases += [CaseResult(f"f{i}", False, "wrong", critical=critical == "failed") for i in range(failed)]
    cases += [CaseResult(f"u{i}", False, "not answered: RateLimitError", critical=critical == "unanswered",
                         unanswered=True) for i in range(unanswered)]
    return SuiteResult("agent", cases)


def test_unanswered_questions_are_left_out_of_the_pass_rate():
    suite = agent_suite(passed=17, failed=1, unanswered=2)
    assert suite.score == 17 / 18 and inconclusive(suite) == ""
    assert "3 of 20" in inconclusive(agent_suite(passed=17, unanswered=3))
    assert inconclusive(agent_suite(passed=19, unanswered=1, critical="unanswered"))


@pytest.mark.parametrize("suite, status, code", [
    (agent_suite(passed=18, unanswered=2), "pass", 0),
    (agent_suite(passed=7, unanswered=13), "inconclusive", 1),
    (agent_suite(passed=2, failed=5, unanswered=13), "inconclusive", 1),                  # too few to judge
    (agent_suite(passed=6, failed=1, unanswered=13, critical="failed"), "fail", 1),       # a real safety failure
    (agent_suite(passed=10, failed=10), "fail", 1),
])
def test_the_report_never_scores_an_inconclusive_run(monkeypatch, tmp_path, suite, status, code):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setitem(suites.SUITES, "agent", lambda ctx: suite)
    baseline = tmp_path / "baseline.json"
    args = ["--suites", "agent", "--out", str(tmp_path), "--baseline", str(baseline), "--update-baseline"]
    assert evals_run.main(args) == code
    entry = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))["suites"]["agent"]
    assert entry["status"] == status
    unscored = any(c.unanswered for c in suite.cases) and status != "pass"
    assert (entry["score"] is None) == unscored
    assert ("agent" in json.loads(baseline.read_text(encoding="utf-8"))["suites"]) == (not unscored)
    if status == "inconclusive":
        assert "didn't answer 13 of 20" in entry["reasons"][0]
        assert "| – |" in (tmp_path / "latest.md").read_text(encoding="utf-8")


def test_a_failed_pass_rate_names_the_questions():
    _, reasons, _ = evals_run.judge(agent_suite(passed=2, failed=2), {})
    assert "failed: f0, f1" in reasons[0]
