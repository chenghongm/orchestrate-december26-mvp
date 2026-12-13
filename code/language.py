"""Identify the language of ad copy and compare it with an audience's language setting."""
import re
import unicodedata

# Scripts that identify a small set of languages. Devanagari is shared by Hindi and Marathi, so a
# copy in that script matches either setting without claiming which language it is.
SCRIPTS = {
    "TELUGU": ("te",), "DEVANAGARI": ("hi", "mr", "ne"), "TAMIL": ("ta",), "KANNADA": ("kn",),
    "MALAYALAM": ("ml",), "BENGALI": ("bn", "as"), "GUJARATI": ("gu",), "GURMUKHI": ("pa",),
    "HANGUL": ("ko",), "HIRAGANA": ("ja",), "KATAKANA": ("ja",), "THAI": ("th",), "ARABIC": ("ar", "ur", "fa"),
    "HEBREW": ("he",), "CYRILLIC": ("ru", "uk", "bg", "sr"), "GREEK": ("el",),
}
NAMES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese", "nl": "Dutch",
         "sv": "Swedish", "it": "Italian", "vi": "Vietnamese", "te": "Telugu", "hi": "Hindi", "mr": "Marathi",
         "ta": "Tamil", "ko": "Korean", "ja": "Japanese", "zh": "Chinese", "cy": "Welsh"}
# Frequent function words. A Latin-script copy is assigned only with a clear margin.
STOPWORDS = {
    "en": "the and your you with for to of in on now get our is are this at from new first a an it them who could "
          "use one no more like then also make keeps every",
    "es": "el la los las de del que y tu tus con para en por es un una su prueba como",
    "fr": "le la les des et votre vos avec pour en du une est sur vous",
    "de": "der die das und mit für ihr ihre jetzt ist ein eine auf zu den",
    "pt": "o os as de e com para seu sua você em um uma do da",
    "nl": "de het een en met voor jouw je van op is",
    "sv": "och att med för din ditt på en ett är",
    "it": "il lo la gli le di e con per tuo tua un una è",
}
VIETNAMESE = re.compile(r"[ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹđơư]", re.I)


def script_languages(text):
    counts = {}
    for char in text:
        if not char.isalpha():
            continue
        name = unicodedata.name(char, "")
        for script in SCRIPTS:
            if name.startswith(script):
                counts[script] = counts.get(script, 0) + 1
                break
        else:
            if name.startswith("CJK UNIFIED"):
                counts["CJK"] = counts.get("CJK", 0) + 1
    letters = sum(char.isalpha() for char in text)
    if not counts or not letters:
        return None
    script, total = max(counts.items(), key=lambda item: item[1])
    if total < 0.3 * letters:
        return None
    if script == "CJK":
        return ("ja",) if "HIRAGANA" in counts or "KATAKANA" in counts else ("zh",)
    return SCRIPTS[script]


def copy_language(text):
    """Return (candidate language codes, label) for ad copy, or (None, 'unidentified')."""
    text = text or ""
    if languages := script_languages(text):
        label = " or ".join(NAMES.get(code, code) for code in languages[:2])
        return languages, label
    if VIETNAMESE.search(text):
        return ("vi",), "Vietnamese"
    words = re.findall(r"[^\W\d_]+", text.casefold())
    scores = {code: sum(word in set(vocabulary.split()) for word in words) for code, vocabulary in STOPWORDS.items()}
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    if ranked[0][1] >= 2 and ranked[0][1] >= 2 * ranked[1][1]:
        return (ranked[0][0],), NAMES[ranked[0][0]]
    return None, "unidentified"


def setting_language(setting):
    """The primary language subtag of an audience setting such as 'te-IN'."""
    return (setting or "").split("-")[0].casefold() or None


def matches(languages, setting):
    """True or False when both are known; None when either cannot be established."""
    primary = setting_language(setting)
    if not languages or not primary:
        return None
    return primary in languages
