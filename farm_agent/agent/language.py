"""
Which language a farmer wrote in: English, Hindi or Marathi, in Devanagari or
in Latin letters ("mujhe marna hai", "mala jagaycha nahi").

Deterministic on purpose. The safety screen (guardrails.py) answers crisis and
poisoning messages with fixed text before any LLM runs, so it has to know the
language without one. The agent also uses it to tell the LLM which language to
reply in — Hindi and Marathi share a script, and a model left to guess mixes
them up.

Method: Devanagari text is Hindi or Marathi; common function words that differ
between the two (है / आहे, नहीं / नाही, क्या / काय, मेरा / माझा …) decide which.
Latin text is romanized Hindi or Marathi only if it has at least two such words
— a single "kisan" in "PM-KISAN" mustn't switch an English question to Hindi.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional

_DEVANAGARI_WORD = re.compile(r"[ऀ-ॣ०-ॿ]+")    # without the danda punctuation । ॥
_LATIN_WORD = re.compile(r"[a-z]+")

_HI_DEVANAGARI = frozenset("""
है हैं था थी थे नहीं मैं मुझे मेरा मेरी मेरे हम हमारा हमारी क्या कैसे कब कहाँ कहां क्यों कौन कौनसा
कितना कितनी कितने और में के की का को से ने पर लिए लिया ली गया गई गए हूँ हूं रहा रही रहे
चाहता चाहती चाहिए करें करूँ करूं करना बहुत यह वह इस उस आप अपने अपनी
""".split())

_MR_DEVANAGARI = frozenset("""
आहे आहेत होता होती होते नाही मी मला माझा माझी माझे माझ्या आम्ही आमचा आमची आमचे काय कसे कसा कशी
केव्हा कुठे का कोण कोणते कोणती कोणता किती आणि मध्ये साठी वर ला ने च्या चा ची चे झाला झाली झाले
झाल्या झाल्यावर करावे करावी करू करणार करतो करते करताना केल्यावर येऊन गेलं गेला गेली गेले पाहिजे
तुम्ही तुमचा तुमची तुमचे हे ते शेतात पिकाला पिकावर किंवा नको सांगा टाकावे फवारावे मिळेल होईल
""".split())
# "ने" and "का" are in both lists: alone they decide nothing, with the rest of the sentence they agree.

_HI_LATIN = frozenset("""
hai hain tha thi nahin mujhe mera meri mere hum hamara kya kaise kab kahan kyun kaun kitna kitni
aur mein ke ki ka ko se ne liye liya gaya gayi hoon raha rahi chahta chahti chahiye karna karu
bahut yeh woh aap apna apni kheti fasal khad dawai beej kisan nahi nhi main mai kuch kaunsa kaunsi
sabse achha accha achhi galti karza
""".split())

_MR_LATIN = frozenset("""
aahe ahe aahet ahet hota hoti mi mala majha maza majhi mazi majhe majhya mazya amhi kay kasa kase
kuthe kon konte konti kiti ani madhe sathi zala zali zale jhala karave karu karnar karto karte
pahije tumhi tumcha shetat pikala pikavar shetkari nahi nahiye ata aata sagla sagle gela geli gele
kahi aushadh kapus
""".split())
# "nahi" is in both lists: it is Hindi नहीं and Marathi नाही.

# Marathi attaches postpositions to the word (गव्हावरील "on wheat", पिकासाठी "for the crop"),
# Hindi writes them separately (गेहूं पर, फसल के लिए) — so these endings point to Marathi.
_MR_SUFFIXES = ("च्या", "ाचे", "ाची", "ाचा", "ीचे", "ीची", "ासाठी", "ीसाठी", "मध्ये", "ातील", "ीतील",
                "ावर", "ीवर", "ावरील", "ीवरील")

_HI_DEVANAGARI = frozenset(unicodedata.normalize("NFC", w) for w in _HI_DEVANAGARI)
_MR_DEVANAGARI = frozenset(unicodedata.normalize("NFC", w) for w in _MR_DEVANAGARI)

# A few English words: enough to tell "5 acres in Pune" (no signal) from an English sentence.
_EN_WORDS = frozenset("""
the a an is are was my our your what how when where which who why can should do does did for in of
on to and with much many i we it this that there please help need want use
""".split())

NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}


@dataclass(frozen=True)
class Language:
    code: str                  # "en" | "hi" | "mr"
    latin: bool = False        # Hindi/Marathi written in Latin letters

    @property
    def name(self) -> str:
        return NAMES[self.code]

    @property
    def tag(self) -> str:
        """BCP 47-style tag for logs: en, hi, mr, hi-Latn, mr-Latn."""
        return f"{self.code}-Latn" if self.latin else self.code


ENGLISH = Language("en")


def detect_language(text: str) -> Optional[Language]:
    """The language of `text`, or None if it carries no signal ("hi", "5 acres", a photo caption)."""
    text = unicodedata.normalize("NFC", text or "")
    deva = _DEVANAGARI_WORD.findall(text)
    if deva:
        hi = sum(w in _HI_DEVANAGARI for w in deva)
        mr = sum(w in _MR_DEVANAGARI or (len(w) > 4 and w.endswith(_MR_SUFFIXES)) for w in deva)
        return Language("mr") if mr > hi else Language("hi")   # Hindi on a tie: more speakers

    words = _LATIN_WORD.findall(text.lower())
    hi = sum(w in _HI_LATIN for w in words)
    mr = sum(w in _MR_LATIN for w in words)
    if max(hi, mr) >= 2:
        return Language("mr", latin=True) if mr > hi else Language("hi", latin=True)
    if any(w in _EN_WORDS for w in words):
        return ENGLISH
    return None


def resolve_language(message: str, previous_user_messages: list[str] = ()) -> Language:
    """Language of this message; if it has no signal, that of the most recent earlier
    message that has one (a farmer who wrote in Marathi and now sends "5 acre" still
    reads Marathi); English if nothing says otherwise."""
    for text in [message, *reversed(list(previous_user_messages))]:
        found = detect_language(text)
        if found:
            return found
    return ENGLISH
