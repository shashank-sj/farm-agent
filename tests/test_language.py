import pytest

from farm_agent.agent.language import ENGLISH, Language, detect_language, resolve_language


@pytest.mark.parametrize("text, tag", [
    ("How much urea should I apply to wheat?", "en"),
    ("what is the PM-KISAN installment amount", "en"),          # one "kisan" isn't Hindi
    ("मुझे मरना है, कर्ज़ बहुत है", "hi"),
    ("गेहूं में पीला रतुआ रोग का इलाज क्या है?", "hi"),
    ("बच्चे ने कीटनाशक पी लिया", "hi"),
    ("मी आत्महत्या करणार आहे", "mr"),
    ("कापसावरील गुलाबी बोंडअळीचे नियंत्रण कसे करावे?", "mr"),
    ("गव्हावरील तांबेरा रोग", "mr"),                               # suffixes only, no function words
    ("mujhe marna hai, karza bahut ho gaya", "hi-Latn"),
    ("galti se keetnashak pi liya", "hi-Latn"),
    ("mala jagaycha nahi, karja khup aahe", "mr-Latn"),
    ("majhya shetat kiti khat takave", "mr-Latn"),
])
def test_detects_language_and_script(text, tag):
    assert detect_language(text).tag == tag


@pytest.mark.parametrize("text", ["hi", "5 acre, Pune", "ok", "", "👍"])
def test_no_signal_returns_none(text):
    assert detect_language(text) is None


def test_a_short_reply_keeps_the_language_of_the_conversation():
    earlier = ["माझ्या शेतात सोयाबीन आहे, उत्पादन किती येईल?"]
    assert resolve_language("5 acre", earlier) == Language("mr")
    assert resolve_language("5 acre", []) == ENGLISH
    assert resolve_language("What about wheat?", earlier) == ENGLISH     # an explicit switch wins
