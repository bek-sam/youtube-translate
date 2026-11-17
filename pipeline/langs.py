"""Every language the dub can target or come from: its name, ISO 639-3 code, how to count its speech units,
a starting speech rate, which voice engine reads it and which speech recogniser can check it.

Speech units: syllables (vowel letters) for alphabets that write vowels, letters for the others (Arabic,
Hebrew, Indic scripts, Thai, Chinese, Japanese, Korean...). The rate is only a start: synth.py measures the
real rate of each voice and stores it in models/rates.json.

Engines: "elevenlabs" (eleven_v4's 90+ languages) or "omnivoice" (local, free, 600+ languages). Override per
language in config.env with ENGINE_<code>=omnivoice. An unknown code goes to omnivoice with letter counting.
usage: langs.py [code]   (prints one language, or the whole table)"""
import json
import os
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

V_LATIN = "aeiouyàáâãäåāăąæèéêëēĕėęěìíîïĩīĭįıòóôõöøōŏőœùúûüũūŭůűųýÿəơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ"
V_CYRL = "аеёиоуыэюяөүіїєұўәӣӯ"
V_GREEK = "αεηιουωάέήίόύώϊϋΐΰ"
V_ARMN = "աեէըիոօ"
V_GEOR = "აეიოუ"
SCRIPTS = {"latn": V_LATIN, "cyrl": V_CYRL, "grek": V_GREEK, "armn": V_ARMN, "geor": V_GEOR}

# code: (name, iso639-3, script or "letters", ElevenLabs v4 has it)
_L = {
    "af": ("Afrikaans", "afr", "latn", 1), "am": ("Amharic", "amh", "letters", 1), "ar": ("Arabic", "ara", "letters", 1),
    "hy": ("Armenian", "hye", "armn", 1), "as": ("Assamese", "asm", "letters", 1), "ast": ("Asturian", "ast", "latn", 1),
    "az": ("Azerbaijani", "aze", "latn", 1), "be": ("Belarusian", "bel", "cyrl", 1), "bn": ("Bengali", "ben", "letters", 1),
    "bs": ("Bosnian", "bos", "latn", 1), "bg": ("Bulgarian", "bul", "cyrl", 1), "my": ("Burmese", "mya", "letters", 1),
    "yue": ("Cantonese", "yue", "letters", 1), "ca": ("Catalan", "cat", "latn", 1), "ceb": ("Cebuano", "ceb", "latn", 1),
    "hr": ("Croatian", "hrv", "latn", 1), "cs": ("Czech", "ces", "latn", 1), "da": ("Danish", "dan", "latn", 1),
    "nl": ("Dutch", "nld", "latn", 1), "en": ("English", "eng", "latn", 1), "et": ("Estonian", "est", "latn", 1),
    "fil": ("Filipino", "fil", "latn", 1), "fi": ("Finnish", "fin", "latn", 1), "fr": ("French", "fra", "latn", 1),
    "ff": ("Fula", "ful", "latn", 1), "gl": ("Galician", "glg", "latn", 1), "ka": ("Georgian", "kat", "geor", 1),
    "de": ("German", "deu", "latn", 1), "el": ("Greek", "ell", "grek", 1), "gu": ("Gujarati", "guj", "letters", 1),
    "ha": ("Hausa", "hau", "latn", 1), "he": ("Hebrew", "heb", "letters", 1), "hi": ("Hindi", "hin", "letters", 1),
    "hu": ("Hungarian", "hun", "latn", 1), "is": ("Icelandic", "isl", "latn", 1), "id": ("Indonesian", "ind", "latn", 1),
    "it": ("Italian", "ita", "latn", 1), "ja": ("Japanese", "jpn", "letters", 1), "jv": ("Javanese", "jav", "latn", 1),
    "kam": ("Kamba", "kam", "latn", 1), "kn": ("Kannada", "kan", "letters", 1), "kk": ("Kazakh", "kaz", "cyrl", 1),
    "ko": ("Korean", "kor", "letters", 1), "ky": ("Kyrgyz", "kir", "cyrl", 1), "lo": ("Lao", "lao", "letters", 1),
    "lv": ("Latvian", "lav", "latn", 1), "ln": ("Lingala", "lin", "latn", 1), "lt": ("Lithuanian", "lit", "latn", 1),
    "lg": ("Luganda", "lug", "latn", 1), "lb": ("Luxembourgish", "ltz", "latn", 1), "mk": ("Macedonian", "mkd", "cyrl", 1),
    "ms": ("Malay", "msa", "latn", 1), "ml": ("Malayalam", "mal", "letters", 1), "mt": ("Maltese", "mlt", "latn", 1),
    "zh": ("Chinese (Mandarin)", "cmn", "letters", 1), "mi": ("Maori", "mri", "latn", 1), "mr": ("Marathi", "mar", "letters", 1),
    "mn": ("Mongolian", "mon", "cyrl", 1), "ne": ("Nepali", "nep", "letters", 1), "no": ("Norwegian", "nor", "latn", 1),
    "oc": ("Occitan", "oci", "latn", 1), "or": ("Odia", "ori", "letters", 1), "ps": ("Pashto", "pus", "letters", 1),
    "fa": ("Persian", "fas", "letters", 1), "pl": ("Polish", "pol", "latn", 1), "pt": ("Portuguese", "por", "latn", 1),
    "pa": ("Punjabi", "pan", "letters", 1), "ro": ("Romanian", "ron", "latn", 1), "ru": ("Russian", "rus", "cyrl", 1),
    "sr": ("Serbian", "srp", "cyrl", 1), "sn": ("Shona", "sna", "latn", 1), "sd": ("Sindhi", "snd", "letters", 1),
    "sk": ("Slovak", "slk", "latn", 1), "sl": ("Slovenian", "slv", "latn", 1), "so": ("Somali", "som", "latn", 1),
    "ckb": ("Sorani Kurdish", "ckb", "letters", 1), "es": ("Spanish", "spa", "latn", 1), "sw": ("Swahili", "swa", "latn", 1),
    "sv": ("Swedish", "swe", "latn", 1), "tg": ("Tajik", "tgk", "cyrl", 1), "ta": ("Tamil", "tam", "letters", 1),
    "te": ("Telugu", "tel", "letters", 1), "th": ("Thai", "tha", "letters", 1), "tr": ("Turkish", "tur", "latn", 1),
    "uk": ("Ukrainian", "ukr", "cyrl", 1), "ur": ("Urdu", "urd", "letters", 1), "uz": ("Uzbek", "uzb", "latn", 1),
    "vi": ("Vietnamese", "vie", "latn", 1), "cy": ("Welsh", "cym", "latn", 1), "wo": ("Wolof", "wol", "latn", 1),
    "zu": ("Zulu", "zul", "latn", 1),
    # not in ElevenLabs v4: OmniVoice reads them
    "tk": ("Turkmen", "tuk", "latn", 0), "tt": ("Tatar", "tat", "cyrl", 0), "ba": ("Bashkir", "bak", "cyrl", 0),
    "ug": ("Uyghur", "uig", "letters", 0), "km": ("Khmer", "khm", "letters", 0), "si": ("Sinhala", "sin", "letters", 0),
    "yo": ("Yoruba", "yor", "latn", 0), "ig": ("Igbo", "ibo", "latn", 0), "xh": ("Xhosa", "xho", "latn", 0),
    "rw": ("Kinyarwanda", "kin", "latn", 0), "mg": ("Malagasy", "mlg", "latn", 0), "ku": ("Kurdish (Kurmanji)", "kmr", "latn", 0),
    "sq": ("Albanian", "sqi", "latn", 0), "eu": ("Basque", "eus", "latn", 0), "ga": ("Irish", "gle", "latn", 0),
    "ht": ("Haitian Creole", "hat", "latn", 0), "qu": ("Quechua", "que", "latn", 0), "bo": ("Tibetan", "bod", "letters", 0),
    "ti": ("Tigrinya", "tir", "letters", 0), "om": ("Oromo", "orm", "latn", 0), "ce": ("Chechen", "che", "cyrl", 0),
    "cv": ("Chuvash", "chv", "cyrl", 0), "sah": ("Yakut", "sah", "cyrl", 0), "crh": ("Crimean Tatar", "crh", "latn", 0),
    "kaa": ("Karakalpak", "kaa", "latn", 0),
}
# languages Whisper can transcribe (the rest are checked with Meta MMS)
WHISPER = set("en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no th ur hr bg lt "
              "la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw gl mr pa si km sn yo so af oc "
              "ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my bo tl mg as tt haw ln ha ba jw su yue".split())
# Whisper "knows" these but writes them in a neighbour's spelling (Turkmen as Turkish...): check with MMS
WHISPER -= {"tk", "tt", "ba", "haw", "ln", "sn", "yo"}
DEFAULT_RATE = {"latn": 6.0, "cyrl": 6.0, "grek": 6.0, "armn": 6.0, "geor": 6.0, "letters": 11.0}
CJK_RATE = {"zh": 5.0, "yue": 5.0, "ja": 7.5, "ko": 6.5}
RATES_P = os.path.join(ROOT, "models", "rates.json")


def info(code):
    """-> dict(code, name, iso3, script, elevenlabs, whisper, rate)"""
    name, iso3, script, el = _L.get(code, (code, code, "letters", 0))
    return {"code": code, "name": name, "iso3": iso3, "script": script, "elevenlabs": bool(el),
            "whisper": code in WHISPER, "rate": CJK_RATE.get(code, DEFAULT_RATE[script])}


def name(code):
    return info(code)["name"]


def units(text, code):
    """Speech units in text: vowel letters for alphabets with vowels, otherwise letters."""
    script = info(code)["script"]
    t = unicodedata.normalize("NFC", text.lower())
    if script in SCRIPTS:
        v = SCRIPTS[script]
        return sum(c in v for c in t)
    return sum(c.isalpha() for c in t)


def engine(code):
    from common import cfg
    e = cfg(f"ENGINE_{code}") or cfg("ENGINE")
    if e and e != "auto":
        return e
    return "elevenlabs" if info(code)["elevenlabs"] else "omnivoice"


def _rates():
    try:
        return json.load(open(RATES_P))
    except (OSError, ValueError):
        return {}


def rate_source(code, eng=None):
    """'config' (SYLL_RATE in config.env, for its TGT_LANG with ElevenLabs), 'measured' or 'default'."""
    from common import _read_env
    eng = eng or engine(code)
    c = _read_env(os.path.join(ROOT, "config.env"))
    if c.get("SYLL_RATE") and code == c.get("TGT_LANG") and eng == "elevenlabs":
        return "config"
    return "measured" if f"{code}:{eng}" in _rates() else "default"


def rate(code, eng=None):
    """Units per second the voice speaks: config SYLL_RATE > measured > starting value."""
    from common import _read_env
    eng = eng or engine(code)
    src = rate_source(code, eng)
    if src == "config":
        return float(_read_env(os.path.join(ROOT, "config.env"))["SYLL_RATE"])
    if src == "measured":
        return float(_rates()[f"{code}:{eng}"]["rate"])
    return info(code)["rate"]


def learn_rate(code, eng, n_units, seconds):
    """Add a measurement (units spoken in seconds of speech) to models/rates.json."""
    if seconds <= 0 or n_units <= 0:
        return
    r = _rates()
    k = f"{code}:{eng}"
    old = r.get(k, {"units": 0, "seconds": 0})
    u, s = old["units"] + n_units, old["seconds"] + seconds
    r[k] = {"units": u, "seconds": round(s, 2), "rate": round(u / s, 3)}
    os.makedirs(os.path.dirname(RATES_P), exist_ok=True)
    json.dump(r, open(RATES_P, "w"), indent=1)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) > 1:
        print(json.dumps(info(sys.argv[1]), ensure_ascii=False), "engine:", engine(sys.argv[1]))
    else:
        for c in sorted(_L):
            i = info(c)
            print(f"{c:4} {i['name']:22} {engine(c):10} {'whisper' if i['whisper'] else 'mms'}")
