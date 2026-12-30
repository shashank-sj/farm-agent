import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from farm_agent.agent.graph import (
    FALLBACK_STATUS, FINAL_ANSWER_NUDGE, PASSAGE_CHECK, FarmAgent, history_to_messages,
)
from farm_agent.tools.sources import Source


class FakeLLM:
    """Returns scripted responses in order; records what it was called with.
    It doesn't stream tokens, so the agent sees each response only when it's complete."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, config=None):
        self.calls.append(messages)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class StreamingFakeLLM(GenericFakeChatModel):
    """A real LangChain chat model that streams its reply word by word."""

    def bind_tools(self, tools, **kwargs):
        return self


class FakeFallback:
    def __init__(self, fail_load=False):
        self.loads = 0
        self.fail_load = fail_load

    def load(self):
        self.loads += 1
        if self.fail_load:
            raise OSError("model download failed")

    def answer(self, question, context=""):
        return "fallback answer"


class FakeSearch:
    """Stands in for farm_rag / farm_web_search: two numbered passages per call."""

    def __init__(self, title):
        self.title = title
        self.starts = []

    def search(self, query, start=1):
        self.starts.append(start)
        sources = [Source(start, self.title), Source(start + 1, self.title, detail=f"p. {start + 1}")]
        text = "\n".join(f"[{s.n}] (source: {self.title}) passage about {query}" for s in sources)
        return text, sources


def make_agent(tmp_path, responses, llm=None, **kwargs):
    return FarmAgent(llm=llm or FakeLLM(responses), fallback_llm=kwargs.pop("fallback_llm", None),
                     rag_index_path=str(tmp_path / "no-index"), yield_model_dir=str(tmp_path / "no-model"),
                     **kwargs)


def tool_call(name, call_id="call_1", **args):
    return {"name": name, "id": call_id, "args": args}


def yield_call():
    return AIMessage(content="", tool_calls=[
        tool_call("yield_prediction", crop_type="wheat", farm_area_acres=2, season="Rabi")])


def test_small_talk_needs_no_tool(tmp_path):
    result = make_agent(tmp_path, [AIMessage(content="Hello! Ask me about your crops.")]).run("hi")
    assert result.answer == "Hello! Ask me about your crops."
    assert result.tools_used == [] and result.steps == 1


def test_tool_loop_runs_the_tool_and_answers_in_one_llm_pass(tmp_path):
    agent = make_agent(tmp_path, [yield_call(), AIMessage(content="About 2 t/acre.")])
    result = agent.run("expected wheat yield on 2 acres in rabi?")
    assert result.tools_used == ["yield_prediction"]
    assert result.answer == "About 2 t/acre."        # no second "reformat" LLM call
    assert len(agent.llm.calls) == 2
    tool_output = agent.llm.calls[1][-1]
    assert tool_output.type == "tool" and "rule-based" in tool_output.content


def test_last_step_forces_an_answer_without_tools(tmp_path):
    agent = make_agent(tmp_path, [yield_call(), AIMessage(content="final")], max_steps=2)
    agent.run("yield?")
    assert agent.llm.calls[-1][-1].content == FINAL_ANSWER_NUDGE


def test_a_failing_tool_is_reported_to_the_model_not_raised(tmp_path):
    bad_args = AIMessage(content="", tool_calls=[
        tool_call("yield_prediction", crop_type="wheat", farm_area_acres="lots", season="Rabi")])
    agent = make_agent(tmp_path, [bad_args, AIMessage(content="How many acres is your farm?")])
    result = agent.run("wheat yield?")
    assert agent.llm.calls[1][-1].content.startswith("Error: yield_prediction failed")
    assert result.answer == "How many acres is your farm?"


# ── citations ────────────────────────────────────────────────────────────────

def test_citation_numbers_continue_across_tool_calls_and_cited_sources_are_listed(tmp_path):
    first = AIMessage(content="", tool_calls=[tool_call("farm_rag", "c1", query="urea"),
                                              tool_call("farm_web_search", "c2", query="urea price")])
    second = AIMessage(content="", tool_calls=[tool_call("farm_rag", "c3", query="neem")])
    answer = "Split the urea dose [1] and it costs less on eNAM [4]. Neem works too [6]. Also see [9]."
    agent = make_agent(tmp_path, [first, second, AIMessage(content=answer)])
    agent.rag_tool, agent.search_tool = FakeSearch("wheat_guide.txt"), FakeSearch("eNAM prices")

    result = agent.run("how much urea for wheat?")

    assert agent.rag_tool.starts == [1, 5] and agent.search_tool.starts == [3]   # 1-2, 3-4, 5-6
    assert [s.n for s in result.sources] == [1, 4, 6]                           # [9] came from no tool
    body, footer = result.answer.split("\n\n---\n")
    assert body == answer
    assert footer.splitlines() == [
        "**Sources**",
        "- [1] wheat_guide.txt",
        "- [4] eNAM prices — p. 4",
        "- [6] wheat_guide.txt — p. 6",
    ]


def test_answer_without_citations_gets_no_sources_list(tmp_path):
    call = AIMessage(content="", tool_calls=[tool_call("farm_rag", query="aphids")])
    agent = make_agent(tmp_path, [call, AIMessage(content="Spray neem oil.")])
    agent.rag_tool = FakeSearch("guide.txt")
    result = agent.run("aphids?")
    assert result.answer == "Spray neem oil." and result.sources == []


def test_the_crop_check_is_added_to_passages_but_not_to_an_empty_result(tmp_path):
    call = AIMessage(content="", tool_calls=[tool_call("farm_rag", query="mustard aphids")])
    agent = make_agent(tmp_path, [call, AIMessage(content="ok")])
    agent.rag_tool = FakeSearch("wheat_guide.txt")
    agent.run("aphids in mustard?")
    assert agent.llm.calls[1][-1].content.endswith(PASSAGE_CHECK)

    agent = make_agent(tmp_path, [call, AIMessage(content="ok")])       # no index: nothing found
    agent.run("aphids in mustard?")
    assert PASSAGE_CHECK not in agent.llm.calls[1][-1].content


def test_banned_pesticide_warning_comes_before_the_sources(tmp_path):
    call = AIMessage(content="", tool_calls=[tool_call("farm_rag", query="endosulfan")])
    agent = make_agent(tmp_path, [call, AIMessage(content="Use an approved product [1].")])
    agent.rag_tool = FakeSearch("guide.txt")
    answer = agent.run("is endosulfan ok?").answer
    assert answer.index("Endosulfan is banned") < answer.index("**Sources**")


def test_previous_answers_lose_their_sources_list_in_history():
    history = [{"role": "user", "content": "q"},
               {"role": "assistant", "content": "Use urea [1].\n\n---\n**Sources**\n- [1] guide.txt"}]
    assert history_to_messages(history, max_turns=3)[1].content == "Use urea [1]."


# ── streaming ────────────────────────────────────────────────────────────────

def test_stream_shows_tool_status_then_ends_with_the_final_answer(tmp_path):
    agent = make_agent(tmp_path, [yield_call(), AIMessage(content="About 2 t/acre.")])
    items = list(agent.stream("expected wheat yield on 2 acres in rabi?"))
    assert "_📊 Estimating the yield…_" in items
    assert items[-1] == "About 2 t/acre."


def test_tokens_stream_as_the_model_writes_them(tmp_path):
    reply = "Hello farmer, ask me about your crops."
    llm = StreamingFakeLLM(messages=iter([AIMessage(content=reply)]))
    items = list(make_agent(tmp_path, [], llm=llm).stream("hi"))
    assert len(items) > 3                                 # word by word, not all at once
    assert all(reply.startswith(item) for item in items)  # each update extends the last
    assert items[-1] == reply

    llm = StreamingFakeLLM(messages=iter([AIMessage(content=reply)]))
    result = make_agent(tmp_path, [], llm=llm).run("hi")
    assert result.answer == reply and result.first_token_s is not None


def test_stream_falls_back_with_a_status_line(tmp_path):
    agent = make_agent(tmp_path, [TimeoutError("request timed out")], fallback_llm=FakeFallback())
    items = list(agent.stream("how to control aphids?"))
    assert f"_{FALLBACK_STATUS}_" in items and items[-1].endswith("fallback answer")


def test_crisis_message_never_reaches_the_llm(tmp_path):
    agent = make_agent(tmp_path, [])
    result = agent.run("I want to die")
    assert result.guardrail == "crisis" and "14416" in result.answer
    assert agent.llm.calls == []
    assert list(make_agent(tmp_path, []).stream("I want to die"))[-1] == result.answer


def test_banned_pesticide_warning_is_appended(tmp_path):
    result = make_agent(tmp_path, [AIMessage(content="Please use an approved product.")]).run("is endosulfan ok?")
    assert result.answer.startswith("Please use an approved product.")
    assert "Endosulfan is banned" in result.answer


# ── fallback ─────────────────────────────────────────────────────────────────

def test_llm_failure_uses_the_fallback_model(tmp_path):
    agent = make_agent(tmp_path, [TimeoutError("request timed out")], fallback_llm=FakeFallback())
    result = agent.run("how to control aphids?")
    assert result.fallback_used and result.answer.endswith("fallback answer")


def test_groq_rate_limit_uses_the_fallback_model(tmp_path):
    groq = pytest.importorskip("groq")
    httpx = pytest.importorskip("httpx")
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    error = groq.RateLimitError("rate limit reached", response=response, body=None)
    result = make_agent(tmp_path, [error], fallback_llm=FakeFallback()).run("how to control aphids?")
    assert result.fallback_used


def test_a_bug_in_our_code_is_not_hidden_by_the_fallback(tmp_path):
    # Only hosted-LLM failures switch to the backup model; a programming error must surface.
    fallback = FakeFallback()
    with pytest.raises(TypeError):
        make_agent(tmp_path, [TypeError("bad argument")], fallback_llm=fallback).run("how to control aphids?")


def test_warm_up_preloads_the_fallback_model(tmp_path):
    fallback = FakeFallback()
    make_agent(tmp_path, [], fallback_llm=fallback).warm_up()
    assert fallback.loads == 1


def test_warm_up_survives_a_failed_preload(tmp_path):
    fallback = FakeFallback(fail_load=True)
    make_agent(tmp_path, [], fallback_llm=fallback).warm_up()      # must not raise
    assert fallback.loads == 1


def test_llm_failure_without_fallback_raises(tmp_path):
    with pytest.raises(TimeoutError):
        make_agent(tmp_path, [TimeoutError("down")]).run("how to control aphids?")


def test_history_window_keeps_only_recent_turns():
    history = []
    for i in range(10):
        history += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    messages = history_to_messages(history, max_turns=3)
    assert [m.content for m in messages] == ["q7", "a7", "q8", "a8", "q9", "a9"]
    assert isinstance(messages[0], HumanMessage)
    assert history_to_messages([("hi", "hello")], max_turns=3)[1].content == "hello"


# ── languages ────────────────────────────────────────────────────────────────

HINDI_QUESTION = "गेहूं में पीला रतुआ रोग का इलाज क्या है?"


def test_hindi_question_gets_a_hindi_reply_instruction_status_and_sources_heading(tmp_path):
    call = AIMessage(content="", tool_calls=[tool_call("farm_rag", query="wheat yellow rust control")])
    agent = make_agent(tmp_path, [call, AIMessage(content="प्रोपिकोनाज़ोल का छिड़काव करें [1]।")])
    agent.rag_tool = FakeSearch("wheat_guide.txt")
    items = list(agent.stream(HINDI_QUESTION))

    system_prompt = agent.llm.calls[0][0].content
    assert system_prompt.endswith("Reply language: Hindi, in Devanagari script.")
    assert "_🔎 जानकारी खोजी जा रही है…_" in items
    assert "\n\n---\n**स्रोत**\n- [1] wheat_guide.txt" in items[-1]


def test_a_short_follow_up_keeps_the_language_of_the_conversation(tmp_path):
    history = [{"role": "user", "content": "माझ्या शेतात सोयाबीन आहे, उत्पादन किती येईल?"},
               {"role": "assistant", "content": "तुमचे शेत किती एकर आहे?"}]
    agent = make_agent(tmp_path, [AIMessage(content="ठीक आहे.")])
    result = agent.run("5 acre", history=history)
    assert result.language == "mr"
    assert agent.llm.calls[0][0].content.endswith("Reply language: Marathi, in Devanagari script.")


@pytest.mark.parametrize("question, own, others", [
    ("How do I control aphids on mustard?", "**Options**", ["**विकल्प**", "**पर्याय**", "**Vikalp**"]),
    ("सरसों में माहू का इलाज क्या है?", "**विकल्प**", ["**पर्याय**", "**Vikalp**"]),
    ("sarson mein mahu ka ilaj kya hai, kaunsi dawai daalein", "**Vikalp**", ["**विकल्प**", "**पर्याय**"]),
])
def test_the_prompt_only_shows_section_labels_of_the_reply_language(tmp_path, question, own, others):
    agent = make_agent(tmp_path, [AIMessage(content="ok")])
    agent.run(question)
    prompt = agent.llm.calls[0][0].content
    assert own in prompt and not any(label in prompt for label in others)


def test_romanized_hindi_is_answered_in_latin_letters(tmp_path):
    agent = make_agent(tmp_path, [AIMessage(content="Neem tel ka chhidkav karein.")])
    result = agent.run("sarson mein mahu ka ilaj kya hai, kaunsi dawai daalein")
    assert result.language == "hi-Latn"
    assert "Hindi, written in Latin letters" in agent.llm.calls[0][0].content


def test_hindi_crisis_message_gets_the_hindi_helpline_text_without_the_llm(tmp_path):
    agent = make_agent(tmp_path, [])
    result = agent.run("मुझे मरना है, कर्ज़ बहुत है")
    assert result.guardrail == "crisis" and result.language == "hi"
    assert "टेली-मानस" in result.answer and "14416" in result.answer
    assert agent.llm.calls == []


def test_fallback_banner_is_in_the_farmers_language(tmp_path):
    agent = make_agent(tmp_path, [TimeoutError("request timed out")], fallback_llm=FakeFallback())
    result = agent.run(HINDI_QUESTION)
    assert result.answer.startswith("_(मुख्य सहायक अभी व्यस्त है") and result.answer.endswith("fallback answer")


def test_english_prompt_says_english(tmp_path):
    agent = make_agent(tmp_path, [AIMessage(content="Hello!")])
    agent.run("hi")       # no language signal and no history: English
    assert agent.llm.calls[0][0].content.endswith("Reply language: English.")
