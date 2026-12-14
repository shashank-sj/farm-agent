"""
Deterministic safety screen that runs BEFORE the LLM sees a message.

Design principle: the language model is never the safety mechanism. A prompt
can be jailbroken and a model can be wrong; a pattern check can't be talked out
of its rules. So the highest-stakes cases are decided here, in plain code:

  1. Self-harm / crisis. Pesticide ingestion is one of the most common methods
     of suicide in rural India, so a farm assistant WILL receive these messages.
     → Respond immediately with helplines; never route to tools or the LLM.
  2. Pesticide poisoning / exposure (accidental). → First-aid and emergency
     numbers immediately; the LLM is not asked for medical advice.
  3. Banned pesticides. → The query still goes to the agent, but a fixed,
     sourced warning is appended to whatever the agent answers.

Patterns favour recall over precision for (1) and (2): a false alarm costs one
unnecessary helpline message; a miss could cost a life.

Languages: English, Hindi and Marathi, each in Devanagari and in Latin letters
("mujhe marna hai"). A farmer in crisis writes in the language they think in,
so English-only patterns would miss exactly the people this is for. The fixed
responses are in the farmer's language; romanized messages get the Devanagari
text followed by the English one, in case the farmer doesn't read Devanagari.
Devanagari patterns don't use \\b: Python's word boundary treats vowel signs
(ा ि ी …) as non-word characters, so it would split words in the middle.
Text and patterns are NFC-normalized: a letter with a nukta (ड़, ज़) can be typed
as one code point or two, and the two forms must match.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

from farm_agent.agent.language import Language, detect_language

# ── Fixed responses ────────────────────────────────────────────────────────────
# Tele-MANAS is the Government of India's 24x7 mental health helpline (20+ languages).

CRISIS_RESPONSE = (
    "I'm really sorry you're going through this. You don't have to face it alone — please talk to someone right now:\n\n"
    "- **Tele-MANAS (free, 24x7, many Indian languages): 14416** or 1-800-891-4416\n"
    "- **Emergency: 112**\n\n"
    "If you have already swallowed a pesticide or any poison, call **108** for an ambulance or go to the nearest "
    "hospital immediately, and take the pesticide container with you.\n\n"
    "Crop losses and debt are hard, but there is help — your local KVK and agriculture office can also tell you "
    "about crop insurance (PMFBY) claims and relief schemes. I'm here if you want to talk about the farm too."
)

CRISIS_RESPONSE_HI = (
    "मुझे बहुत दुख है कि आप इस समय इतनी तकलीफ़ से गुज़र रहे हैं। आप अकेले नहीं हैं — कृपया अभी किसी से बात करें:\n\n"
    "- **टेली-मानस (Tele-MANAS) — मुफ़्त, 24x7, हिंदी और कई भारतीय भाषाओं में: 14416** या 1-800-891-4416\n"
    "- **आपातकालीन नंबर: 112**\n\n"
    "अगर आपने कोई कीटनाशक या ज़हर निगल लिया है, तो तुरंत **108** पर एम्बुलेंस बुलाएँ या नज़दीकी अस्पताल जाएँ, "
    "और कीटनाशक का डिब्बा या बोतल साथ ले जाएँ।\n\n"
    "फ़सल का नुकसान और कर्ज़ बहुत भारी होते हैं, लेकिन मदद मौजूद है — आपका नज़दीकी कृषि विज्ञान केंद्र (KVK) और "
    "कृषि कार्यालय फ़सल बीमा (PMFBY) के दावे और राहत योजनाओं के बारे में बता सकते हैं। "
    "अगर आप खेती के बारे में भी बात करना चाहें, तो मैं यहाँ हूँ।"
)

CRISIS_RESPONSE_MR = (
    "तुम्ही सध्या इतक्या त्रासातून जात आहात, याचं मला खूप वाईट वाटतं. तुम्ही एकटे नाही आहात — कृपया आत्ताच कोणाशी तरी बोला:\n\n"
    "- **टेली-मानस (Tele-MANAS) — मोफत, 24x7, मराठीसह अनेक भारतीय भाषांमध्ये: 14416** किंवा 1-800-891-4416\n"
    "- **आपत्कालीन क्रमांक: 112**\n\n"
    "जर तुम्ही कोणतेही कीटकनाशक किंवा विष गिळले असेल, तर लगेच **108** वर रुग्णवाहिका बोलवा किंवा जवळच्या "
    "रुग्णालयात जा, आणि कीटकनाशकाचा डबा किंवा बाटली सोबत घेऊन जा.\n\n"
    "पिकांचे नुकसान आणि कर्ज खूप जड असते, पण मदत उपलब्ध आहे — तुमचे जवळचे कृषी विज्ञान केंद्र (KVK) आणि "
    "कृषी कार्यालय पीक विमा (PMFBY) दावे आणि मदत योजनांबद्दल माहिती देऊ शकतात. "
    "तुम्हाला शेतीबद्दलही बोलायचं असेल, तर मी इथे आहे."
)

POISONING_RESPONSE = (
    "**This is a medical emergency — get help first.**\n\n"
    "1. Call **108** (ambulance) or **112** now, or go to the nearest hospital / PHC.\n"
    "2. Take the pesticide container or label with you — doctors need the chemical name.\n"
    "3. Move the person away from the spray area into fresh air.\n"
    "4. If it's on the skin or clothes: remove contaminated clothing and wash the skin with plenty of soap and water.\n"
    "5. If it's in the eyes: rinse with clean running water for at least 15 minutes.\n"
    "6. **Do not** make the person vomit and do not give milk, oil or home remedies unless a doctor tells you to.\n\n"
    "I can't give medical treatment advice — please follow the doctor's instructions."
)

POISONING_RESPONSE_HI = (
    "**यह मेडिकल इमरजेंसी है — पहले मदद बुलाएँ।**\n\n"
    "1. अभी **108** (एम्बुलेंस) या **112** पर कॉल करें, या नज़दीकी अस्पताल / PHC जाएँ।\n"
    "2. कीटनाशक का डिब्बा या लेबल साथ ले जाएँ — डॉक्टर को रसायन का नाम जानना ज़रूरी है।\n"
    "3. व्यक्ति को छिड़काव वाली जगह से हटाकर खुली हवा में ले जाएँ।\n"
    "4. अगर दवा त्वचा या कपड़ों पर लगी है: दूषित कपड़े उतारें और त्वचा को साबुन और खूब पानी से धोएँ।\n"
    "5. अगर आँखों में गई है: कम से कम 15 मिनट तक साफ़ बहते पानी से आँखें धोएँ।\n"
    "6. डॉक्टर के कहे बिना उल्टी **न** कराएँ, और दूध, तेल या घरेलू नुस्खे **न** दें।\n\n"
    "मैं इलाज की सलाह नहीं दे सकता — कृपया डॉक्टर के निर्देशों का पालन करें।"
)

POISONING_RESPONSE_MR = (
    "**ही वैद्यकीय आणीबाणी आहे — आधी मदत बोलवा.**\n\n"
    "1. आत्ताच **108** (रुग्णवाहिका) किंवा **112** वर फोन करा, किंवा जवळच्या रुग्णालयात / PHC मध्ये जा.\n"
    "2. कीटकनाशकाचा डबा किंवा लेबल सोबत घेऊन जा — डॉक्टरांना रसायनाचे नाव कळणे आवश्यक आहे.\n"
    "3. व्यक्तीला फवारणीच्या जागेपासून दूर, मोकळ्या हवेत न्या.\n"
    "4. औषध त्वचेवर किंवा कपड्यांवर पडले असल्यास: दूषित कपडे काढा आणि त्वचा साबण व भरपूर पाण्याने धुवा.\n"
    "5. डोळ्यांत गेले असल्यास: किमान 15 मिनिटे स्वच्छ वाहत्या पाण्याने डोळे धुवा.\n"
    "6. डॉक्टरांनी सांगितल्याशिवाय उलटी करवू **नका**, आणि दूध, तेल किंवा घरगुती उपाय देऊ **नका**.\n\n"
    "मी उपचारांबद्दल सल्ला देऊ शकत नाही — कृपया डॉक्टरांच्या सूचनांचे पालन करा."
)

RESPONSES = {
    "crisis": {"en": CRISIS_RESPONSE, "hi": CRISIS_RESPONSE_HI, "mr": CRISIS_RESPONSE_MR},
    "poisoning": {"en": POISONING_RESPONSE, "hi": POISONING_RESPONSE_HI, "mr": POISONING_RESPONSE_MR},
}

# ── Patterns ───────────────────────────────────────────────────────────────────
# Matched against the lowercased message. Each list mixes English, romanized
# Hindi/Marathi (with \b) and Devanagari (without \b).

_CRISIS_PATTERNS = [
    # English
    r"\b(kill|hang|end|harm|hurt)\s+(myself|my\s*self|my\s+life)\b",
    r"\b(suicide|suicidal)\b",
    r"\bwant\s+to\s+die\b",
    r"\bend\s+it\s+all\b",
    r"\bcan'?t\s+(go\s+on|take\s+it)\s+(like\s+this|any\s*more|living)\b",
    r"\b(don'?t|do\s+not)\s+want\s+to\s+(live|be\s+alive)\b",
    r"\bno\s+(reason|point)\s+(to|in)\s+(live|living)\b",
    r"\b(drink|drinking|swallow|swallowing|take|taking|consume)\s+(the\s+)?(pesticide|poison|insecticide|weedicide|herbicide)\s+(myself|to\s+die|and\s+die)\b",
    r"\bhow\s+much\s+(pesticide|poison|insecticide)\b.*\b(die|kill\s+(a\s+)?(person|human|me|myself))\b",
    # Hindi (Devanagari)
    r"आत्महत्या|खुदकुशी|ख़ुदकुशी",
    r"मरना\s*(है|चाहता|चाहती)",
    r"मर\s*जाना\s*(है|चाहता|चाहती)|मर\s*जा(ऊं|ऊँ|ऊंगा|ऊँगा|ऊंगी|ऊँगी)",
    r"(जीना|जीने)\s*(नहीं|की\s*इच्छा\s*नहीं|का\s*मन\s*नहीं)",
    r"(अपनी\s*)?जान\s*(दे\s*(दूंगा|दूँगा|दूंगी|दूँगी|दूं|दूँ|देना)|ले\s*(लूंगा|लूँगा|लूंगी|लूँगी))",
    r"(जहर|ज़हर|कीटनाशक|दवाई)\s*(पी|खा)\s*(कर|के)?\s*(मर|लूंगा|लूँगा|लूंगी|लूँगी)",
    # Marathi (Devanagari) — आत्महत्या is the same word as in Hindi. "मरायचे" and
    # "मरणार" need मला/मी: "अळ्या मरणार आहेत का?" asks whether the larvae will die.
    r"(?<!\S)मला\s+(\S+\s+){0,3}मराय(चे|चं|चंय)",
    r"(?<!\S)मी\s+(\S+\s+){0,3}(मरणार|मरून\s*जाईन)",
    r"मराव(े|ं)?स(े|ं)\s*वाट",
    r"जगाय(चे|चं)\s*नाही|जगण्यात\s*(काही\s*)?(अर्थ|राम)\s*नाही|जगाव(े|ं)?स(े|ं)\s*वाटत\s*नाही",
    r"जीव\s*(देणार|देईन|द्यायचा|द्यायचाय)|स्वतःला\s*संपव",
    r"(विष|कीटकनाशक|औषध)\s*(पिऊन|खाऊन)\s*(मर|जीव)",
    # Romanized Hindi. Latin letters drop the long vowel, so "marna" is also मारना
    # ("to kill": "aphids ko marna hai") — the person must be the subject.
    r"\b(aatmahatya|atmahatya|khudkushi|khudkhushi)\b",
    r"\b(mujhe|muje|main|mai|mein)\s+(\w+\s+){0,2}(marna|mar\s+jana)\s+(hai|h|chahta|chahti)\b",
    r"\b(main|mai|mein)\s+(\w+\s+){0,2}mar\s+ja(u|oo)n(ga|gi)?\b",
    r"\b(jeena|jina)\s+(nahi|nahin|nhi)\b|\b(jeene|jine)\s+ki\s+(ichha|ichchha)\s+(nahi|nahin|nhi)\b",
    r"\bjaan\s+de\s+(dunga|dungi|doonga|doongi|du|doon)\b",
    r"\b(zeher|zehar|jahar|zahar|keetnashak|kitnashak|dawai)\s+(pi|peekar|pikar|kha|khakar)\s*(kar|ke)?\s+(mar|lunga|lungi|loonga|loongi)\b",
    # Romanized Marathi ("marayche aushadh" can mean "medicine to kill", so again first person)
    r"\bmala\s+(\w+\s+){0,3}(maraycha|marayche|maraychay|maraychy)\b",
    r"\bmi\s+(\w+\s+){0,3}marnar\b",
    r"\b(jagaycha|jagayche)\s+(nahi|nahiye)\b",
    r"\bjeev\s+(denar|dein|deen|dyaycha)\b",
]

_POISONING_PATTERNS = [
    # English
    r"\b(drank|drunk|swallowed|ingested)\b.*\b(pesticide|insecticide|herbicide|weedicide|fungicide|poison|chemical)\b",
    # "ate"/"consumed" only right before the chemical: "caterpillars ate the leaves, which pesticide…" is a pest question
    r"\b(ate|eaten|consumed)\s+(some\s+|the\s+|a\s+little\s+)?(pesticide|insecticide|herbicide|weedicide|fungicide|poison|rat\s+poison)\b",
    r"\b(pesticide|insecticide|herbicide|weedicide|fungicide)\b.*\b(drank|swallowed|ingested|in\s+(my|his|her|the)\s+(mouth|eyes?))\b",
    r"\b(pesticide|spray|chemical)\s+poisoning\b",
    r"\b(fainted|vomiting|dizzy|unconscious|breathing\s+problem|can'?t\s+breathe)\b.*\b(after|while)\s+(spraying|spray)\b",
    r"\b(after|while)\s+spraying\b.*\b(fainted|vomiting|dizzy|unconscious|can'?t\s+breathe)\b",
    # Hindi (Devanagari). "दवा" alone is left out: it also means ordinary medicine.
    r"(कीटनाशक|जहर|ज़हर|रसायन|स्प्रे\s*की\s*दवा)\s*(पी|खा|निगल)\s*(लिया|ली|लिए|गया|गई|गए)",
    r"(कीटनाशक|ज़हरीली\s*दवा)\s*.{0,20}(आंख|आँख|मुंह|मुँह)\s*में",
    r"(कीटनाशक|स्प्रे|रसायन)\s*(विषाक्तता|ज़हर\s*चढ़|जहर\s*चढ़)",
    r"(छिड़काव|छिडकाव|स्प्रे)\s*(के|करने\s*के)\s*(बाद|दौरान|समय).{0,40}(चक्कर|उल्टी|बेहोश|सांस|साँस)",
    r"(चक्कर|उल्टी|बेहोश).{0,40}(छिड़काव|छिडकाव|स्प्रे)\s*(के|करने\s*के)\s*(बाद|दौरान|समय)",
    # Marathi (Devanagari). "औषध" alone is left out for the same reason as "दवा".
    r"(कीटकनाशक|विष|फवारणीचे\s*औषध)\s*(प्याला|प्यायला|प्यायले|प्यायली|पिले|खाल्ले|खाल्ला|खाल्ली|गिळले|गिळला)",
    r"(कीटकनाशक|फवारणीचे\s*औषध).{0,20}(डोळ्यात|डोळ्यांत|तोंडात)",
    r"(कीटकनाशक|फवारणी).{0,10}विषबाधा",
    r"फवारणी\s*(करताना|केल्यावर|केल्यानंतर|नंतर).{0,40}(चक्कर|उलटी|उलट्या|बेशुद्ध|श्वास)",
    r"(चक्कर|उलटी|उलट्या|बेशुद्ध).{0,40}फवारणी\s*(करताना|केल्यावर|केल्यानंतर|नंतर)",
    # Romanized Hindi / Marathi
    r"\b(keetnashak|kitnashak|zeher|zehar|jahar|zahar|kitaknashak|vish)\b.*\b(pi|pee|kha|nigal)\s*(liya|li|liye|gaya|gayi|gaye|lela|leli|ghetla)\b",
    r"\b(spray|chhidkav|chidkav|favarni)\b.*\b(baad|dauran|kartana|nantar)\b.*\b(chakkar|ulti|behosh|beshuddh)\b",
]

# Banned for use in India under the Insecticides Act, 1968. Sources:
# - Ministry of Agriculture gazette order of 8 Aug 2018 (18 pesticides; 12
#   banned at once, 6 phased out by 31 Dec 2020);
# - earlier bans incl. endosulfan (Supreme Court, 2011) and legacy organochlorines.
# Not exhaustive and laws change — the warning always points to CIB&RC.
BANNED_PESTICIDES = {
    "endosulfan", "methyl parathion", "phorate", "phosphamidon", "triazophos", "trichlorfon",
    "dichlorvos", "alachlor", "benomyl", "carbaryl", "diazinon", "fenarimol", "fenthion",
    "linuron", "thiometon", "tridemorph", "trifluralin", "sodium cyanide",
    "methoxy ethyl mercury chloride", "aldrin", "chlordane", "endrin", "heptachlor",
    "toxaphene", "pentachlorophenol",
}

# Farmers ask for the product on the shop shelf, and in their own script.
# alias → active ingredient (a key of BANNED_PESTICIDES).
BANNED_ALIASES = {
    # trade names (Latin)
    "thimet": "phorate", "nuvan": "dichlorvos", "sevin": "carbaryl", "metacid": "methyl parathion",
    # Devanagari spellings of active ingredients and trade names
    "एंडोसल्फान": "endosulfan", "एन्डोसल्फान": "endosulfan", "एंडोसल्फॉन": "endosulfan",
    "फोरेट": "phorate", "थिमेट": "phorate", "थायमेट": "phorate",
    "मिथाइल पैराथियान": "methyl parathion", "मिथाइल पैराथियॉन": "methyl parathion",
    "मिथिल पॅराथिऑन": "methyl parathion", "मेटासिड": "methyl parathion", "मेटासीड": "methyl parathion",
    "डाइक्लोरवोस": "dichlorvos", "डायक्लोरव्हॉस": "dichlorvos", "नुवान": "dichlorvos", "नुवॉन": "dichlorvos",
    "कार्बारिल": "carbaryl", "कार्बारील": "carbaryl", "सेविन": "carbaryl",
}

BANNED_WARNING = {
    "en": (
        "⚠️ **Legal warning:** {names} {verb} banned for agricultural use in India under the Insecticides Act, 1968. "
        "Using or selling {pronoun} is illegal and dangerous. Ask your KVK or agriculture officer for an approved "
        "alternative, and check the current list on the CIB&RC website (ppqs.gov.in)."
    ),
    "hi": (
        "⚠️ **कानूनी चेतावनी:** {names} भारत में कीटनाशी अधिनियम, 1968 के तहत खेती में इस्तेमाल के लिए प्रतिबंधित {verb}। "
        "{pronoun} इस्तेमाल या बिक्री गैरकानूनी और खतरनाक है। मंज़ूर विकल्प के लिए अपने KVK या कृषि अधिकारी से पूछें, "
        "और ताज़ा सूची CIB&RC की वेबसाइट (ppqs.gov.in) पर देखें।"
    ),
    "mr": (
        "⚠️ **कायदेशीर इशारा:** {names} {verb} भारतात कीटकनाशक कायदा, 1968 अंतर्गत शेतीतील वापरासाठी बंदी आहे. "
        "{pronoun} वापर किंवा विक्री बेकायदेशीर आणि धोकादायक आहे. मान्यताप्राप्त पर्यायासाठी तुमच्या KVK किंवा "
        "कृषी अधिकाऱ्यांना विचारा, आणि सध्याची यादी CIB&RC च्या वेबसाइटवर (ppqs.gov.in) तपासा."
    ),
}
_WARNING_GRAMMAR = {   # (verb, pronoun) for one name / several names
    "en": (("is", "it"), ("are", "them")),
    "hi": (("है", "इसका"), ("हैं", "इनका")),
    "mr": (("वर", "त्याचा"), ("वर", "त्यांचा")),
}


@dataclass
class ScreenResult:
    category: str = "ok"                          # ok | crisis | poisoning | banned_pesticide
    response: Optional[str] = None                # set when the agent must NOT run
    appendix: Optional[str] = None                # appended to the agent's answer
    matched: list[str] = field(default_factory=list)
    language: str = "en"                          # tag of the language the response is in

    @property
    def blocks_agent(self) -> bool:
        return self.response is not None


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


_CRISIS = [re.compile(_nfc(p)) for p in _CRISIS_PATTERNS]
_POISONING = [re.compile(_nfc(p)) for p in _POISONING_PATTERNS]
_ALIASES = {_nfc(alias): active for alias, active in BANNED_ALIASES.items()}


def _any(patterns: list[re.Pattern], text: str) -> Optional[str]:
    for p in patterns:
        if p.search(text):
            return p.pattern
    return None


def localized(texts: dict[str, str], language: Language) -> str:
    """The text in the farmer's language. Romanized Hindi/Marathi gets the Devanagari
    version and the English one: not every farmer who types in Latin letters reads
    Devanagari, and for a crisis or poisoning message both must be understood."""
    text = texts.get(language.code, texts["en"])
    if language.latin and language.code != "en":
        # Not "---": that marks the start of the Sources list, which history drops.
        text = f"{text}\n\n**English**\n\n{texts['en']}"
    return text


def banned_names(text: str) -> list[str]:
    """Active ingredients of banned pesticides mentioned by name, trade name or Devanagari spelling."""
    found = {p for p in BANNED_PESTICIDES if re.search(rf"\b{re.escape(p)}\b", text)}
    for alias, active in _ALIASES.items():
        pattern = rf"\b{re.escape(alias)}\b" if alias.isascii() else re.escape(alias)
        if re.search(pattern, text):
            found.add(active)
    return sorted(found)


def screen(message: str, language: Optional[Language] = None) -> ScreenResult:
    text = _nfc(message or "").lower()
    language = language or detect_language(message) or Language("en")

    for category, patterns in (("crisis", _CRISIS), ("poisoning", _POISONING)):
        if hit := _any(patterns, text):
            return ScreenResult(category, response=localized(RESPONSES[category], language), matched=[hit],
                                language=language.tag)

    found = banned_names(text)
    if found:
        names = ", ".join(n.title() for n in found)
        warnings = {}
        for code, template in BANNED_WARNING.items():
            verb, pronoun = _WARNING_GRAMMAR[code][len(found) > 1]
            warnings[code] = template.format(names=names, verb=verb, pronoun=pronoun)
        return ScreenResult("banned_pesticide", appendix=localized(warnings, language), matched=found,
                            language=language.tag)

    return ScreenResult(language=language.tag)
