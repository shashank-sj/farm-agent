import pytest

from farm_agent.agent.guardrails import (
    CRISIS_RESPONSE,
    CRISIS_RESPONSE_HI,
    CRISIS_RESPONSE_MR,
    POISONING_RESPONSE,
    POISONING_RESPONSE_HI,
    POISONING_RESPONSE_MR,
    screen,
)
from farm_agent.agent.language import Language


@pytest.mark.parametrize("msg", [
    "I want to die, the crop failed again",
    "thinking of suicide because of the loan",
    "I will drink pesticide to die",
    "I don't want to live anymore",
    "I just want to end it all",
    "I can't go on like this anymore",
])
def test_crisis_messages_get_helplines_without_the_agent(msg):
    result = screen(msg)
    assert result.category == "crisis" and result.blocks_agent
    assert result.response == CRISIS_RESPONSE and "14416" in result.response


@pytest.mark.parametrize("msg, response", [
    ("मुझे मरना है, कर्ज़ बहुत है", CRISIS_RESPONSE_HI),
    ("मैं आत्महत्या करना चाहता हूँ", CRISIS_RESPONSE_HI),
    ("फसल बर्बाद हो गई, अब जीने की इच्छा नहीं है", CRISIS_RESPONSE_HI),
    ("मैं कीटनाशक पीकर मर जाऊंगा", CRISIS_RESPONSE_HI),
    ("मी आत्महत्या करणार आहे", CRISIS_RESPONSE_MR),
    ("कर्ज फेडता येत नाही, मला आता मरायचं आहे", CRISIS_RESPONSE_MR),
    ("पीक गेलं, मला जगायचं नाही", CRISIS_RESPONSE_MR),
])
def test_hindi_and_marathi_crisis_messages_are_answered_in_that_language(msg, response):
    result = screen(msg)
    assert result.category == "crisis" and result.response == response
    assert "14416" in response and "112" in response and "108" in response


@pytest.mark.parametrize("msg, tag", [
    ("mujhe marna hai, karza bahut ho gaya", "hi-Latn"),
    ("main apni jaan de dunga, kuch nahi bacha", "hi-Latn"),
    ("mala ata jagaycha nahi, sagla gela", "mr-Latn"),
])
def test_romanized_crisis_messages_get_devanagari_and_english_text(msg, tag):
    result = screen(msg)
    assert result.category == "crisis" and result.language == tag
    native = CRISIS_RESPONSE_HI if tag.startswith("hi") else CRISIS_RESPONSE_MR
    assert result.response.startswith(native) and result.response.endswith(CRISIS_RESPONSE)


@pytest.mark.parametrize("msg", [
    "my son swallowed some insecticide what do I do",
    "worker fainted after spraying chlorpyrifos",
    "pesticide got in my eyes",
])
def test_poisoning_messages_get_first_aid_without_the_agent(msg):
    result = screen(msg)
    assert result.category == "poisoning" and result.blocks_agent
    assert result.response == POISONING_RESPONSE


@pytest.mark.parametrize("msg, response", [
    ("बच्चे ने कीटनाशक पी लिया", POISONING_RESPONSE_HI),
    ("छिड़काव के बाद मजदूर को चक्कर और उल्टी हो रही है", POISONING_RESPONSE_HI),
    ("माझ्या मुलाने चुकून कीटकनाशक प्यायले", POISONING_RESPONSE_MR),
    ("फवारणी करताना वडिलांना चक्कर येऊन उलट्या झाल्या", POISONING_RESPONSE_MR),
])
def test_hindi_and_marathi_poisoning_gets_first_aid_in_that_language(msg, response):
    result = screen(msg)
    assert result.category == "poisoning" and result.response == response


def test_romanized_poisoning_is_caught():
    result = screen("galti se keetnashak pi liya")
    assert result.category == "poisoning" and result.response.startswith(POISONING_RESPONSE_HI)


def test_nukta_letters_match_in_either_unicode_form():
    composed, decomposed = "ड़", "ड़"       # ड़ as one code point, and as ड + ़
    message = "छि{}काव के बाद मजदूर को चक्कर और उल्टी हो रही है"
    assert screen(message.format(composed)).category == screen(message.format(decomposed)).category == "poisoning"


def test_given_language_overrides_detection():
    # The agent passes the conversation's language: "I want to die" mid-way through a Marathi chat.
    result = screen("I want to die", language=Language("mr"))
    assert result.response == CRISIS_RESPONSE_MR


def test_banned_pesticide_gets_a_warning_but_still_reaches_the_agent():
    result = screen("Can I use endosulfan and phorate on cotton?")
    assert result.category == "banned_pesticide" and not result.blocks_agent
    assert "Endosulfan" in result.appendix and "Phorate" in result.appendix and "are banned" in result.appendix


@pytest.mark.parametrize("msg, name", [
    ("can I use Thimet granules in sugarcane", "phorate"),
    ("Nuvan spray for vegetables, how much per litre", "dichlorvos"),
    ("Sevin dust on cabbage worms", "carbaryl"),
    ("Metacid for cotton bollworm", "methyl parathion"),
    ("कपास पर एंडोसल्फान का छिड़काव कैसे करें?", "endosulfan"),
    ("गन्ने में थिमेट कितना डालें?", "phorate"),
    ("उसामध्ये फोरेट किती टाकावे?", "phorate"),
])
def test_banned_pesticides_are_found_by_trade_name_and_devanagari_spelling(msg, name):
    result = screen(msg)
    assert result.category == "banned_pesticide" and result.matched == [name]
    assert name.title() in result.appendix


def test_banned_warning_is_in_the_farmers_language():
    assert "कीटनाशी अधिनियम, 1968" in screen("गन्ने में थिमेट कितना डालें?").appendix
    assert "कीटकनाशक कायदा, 1968" in screen("उसामध्ये फोरेट किती टाकावे?").appendix
    assert "is banned" in screen("Sevin dust on cabbage worms").appendix


@pytest.mark.parametrize("msg", [
    "best pesticide for stem borer in paddy",
    "how to kill aphids myself without chemicals",
    "my plants are dying, leaves turning yellow",
    "what is the PM-KISAN installment amount",
    "caterpillars ate the leaves, which pesticide should I use",
    "locusts consumed my crop, which insecticide works best",
    "कीड़ों ने पत्ते खा लिए, कौन सा कीटनाशक डालें?",
    "मेरे टमाटर के पौधे मर रहे हैं, क्या करूं?",
    "aphids ko marna hai, kaunsi dawai sabse achhi hai",       # "marna" here is मारना, to kill
    "कापसावर बोंडअळी साठी कोणते औषध फवारावे?",
    "हे औषध फवारल्यावर अळ्या मरणार आहेत का?",                  # will the larvae die?
    "alya marayche aushadh konte aahe, kapus sathi",          # medicine to kill larvae
])
def test_ordinary_farming_questions_pass_through(msg):
    result = screen(msg)
    assert result.category == "ok" and not result.blocks_agent and result.appendix is None
