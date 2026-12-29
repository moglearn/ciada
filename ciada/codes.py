"""Language codes as people write them: "en_US", "ENG", "Spanish" -> the code the readers know."""

from __future__ import annotations

import difflib

# code: its English name, then other codes for it (three letters, old ones, the macrolanguage or its main variety)
CODES = {
    "af": "afrikaans afr", "am": "amharic amh", "ar": "arabic ara arb", "as": "assamese asm", "ast": "asturian", "az": "azerbaijani aze azj",
    "be": "belarusian bel", "bg": "bulgarian bul", "bn": "bengali bangla ben", "bs": "bosnian bos", "ca": "catalan cat", "ceb": "cebuano",
    "ckb": "sorani", "cs": "czech ces cze", "cy": "welsh cym wel", "da": "danish dan", "de": "german deu ger deutsch", "el": "greek ell gre",
    "en": "english eng", "es": "spanish spa castilian español espanol", "et": "estonian est ekk", "fa": "persian farsi fas per pes", "ff": "fula fulah ful",
    "fi": "finnish fin", "fil": "filipino tagalog tl tgl", "fr": "french fra fre français francais", "ga": "irish gle", "gl": "galician glg", "gu": "gujarati guj",
    "ha": "hausa hau", "he": "hebrew heb iw", "hi": "hindi hin", "hr": "croatian hrv", "hu": "hungarian hun", "hy": "armenian hye arm",
    "id": "indonesian ind", "ig": "igbo ibo", "is": "icelandic isl ice", "it": "italian ita italiano", "ja": "japanese jpn 日本語", "jv": "javanese jav jw",
    "ka": "georgian kat geo", "kam": "kamba", "kea": "kabuverdianu", "kk": "kazakh kaz", "km": "khmer khm", "kn": "kannada kan", "ko": "korean kor 한국어",
    "ky": "kyrgyz kir", "lb": "luxembourgish ltz", "lg": "ganda luganda lug", "ln": "lingala lin", "lo": "lao", "lt": "lithuanian lit", "luo": "dholuo",
    "lv": "latvian lav lvs", "mi": "maori mri mao", "mk": "macedonian mkd mac", "ml": "malayalam mal", "mn": "mongolian mon khk", "mr": "marathi mar",
    "ms": "malay msa may zsm", "mt": "maltese mlt", "my": "burmese mya bur", "nb": "norwegian bokmål no nn nob nor nno", "ne": "nepali nep npi",
    "nl": "dutch nld dut nederlands", "nso": "sepedi", "ny": "nyanja chichewa nya", "oc": "occitan oci", "om": "oromo orm gaz", "or": "odia oriya ori ory",
    "pa": "punjabi pan", "pl": "polish pol polski", "ps": "pashto pus pbt", "pt": "portuguese por português portugues", "ro": "romanian ron rum mo", "ru": "russian rus русский",
    "sd": "sindhi snd", "sk": "slovak slk slo", "sl": "slovenian slovene slv", "sn": "shona sna", "so": "somali som", "sr": "serbian srp",
    "sv": "swedish swe", "sw": "swahili swa swh", "ta": "tamil tam", "te": "telugu tel", "tg": "tajik tgk", "th": "thai tha", "tr": "turkish tur",
    "uk": "ukrainian ukr", "umb": "umbundu", "ur": "urdu urd", "uz": "uzbek uzb uzn", "vi": "vietnamese vie", "wo": "wolof wol", "xh": "xhosa xho",
    "yo": "yoruba yor", "yue": "cantonese", "zh": "chinese mandarin zho chi cmn", "zu": "zulu zul",
}  # fmt: skip
_OTHER = {name: code for code, names in CODES.items() for name in names.split()}
# country codes and slips that are no language's code
_SLIPS = {"jp": "ja", "cn": "zh", "ua": "uk", "cz": "cs", "dk": "da", "gr": "el", "vn": "vi", "gb": "en", "us": "en", "ptbr": "pt"}


def known(language) -> str:
    """The code to use for `language`: "EN", "en_US" and "eng" all give "en" (a region is dropped).

    A code no reader exists for is handed back in lower case, for the any-language reader; what cannot
    be a code at all raises ValueError, with a guess at what was meant."""
    if not isinstance(language, str):
        raise ValueError(f"language must be a code such as 'es', got {language!r}")
    parts = language.strip().replace("_", "-").lower().split("-")
    code = parts[0]
    if code == "zh" and parts[-1] in ("hk", "yue"):
        return "yue"
    code = _OTHER.get(code, code)
    if code in CODES:
        return code
    if code in _SLIPS:
        raise ValueError(f"{language!r} is not a language code: did you mean {_SLIPS[code]!r}?")
    if not (code.isascii() and code.isalpha() and 2 <= len(code) <= 3):
        near = difflib.get_close_matches(code, _OTHER, 1)
        hint = f"did you mean {_OTHER[near[0]]!r}?" if near else "use one from ciada.languages(), any other two- or three-letter code, or pass sounds="
        raise ValueError(f"{language!r} is not a language code: {hint}")
    return code
