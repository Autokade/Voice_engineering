"""
preprocess.py — Financial Text Preprocessor for TTS
Converts raw financial data into natural, speech-friendly text.
"""

import re
from num2words import num2words


# ─── Symbol / Abbreviation Maps ───────────────────────────────────────────────

CURRENCY_MAP = {
    "₹": " rupees ",
    "$": " dollars ",
    "€": " euros ",
    "£": " pounds ",
}

ABBREVIATION_MAP = {
    r"\bNSE\b": "National Stock Exchange",
    r"\bBSE\b": "Bombay Stock Exchange",
    r"\bSEBI\b": "Securities and Exchange Board of India",
    r"\bFII\b": "Foreign Institutional Investors",
    r"\bDII\b": "Domestic Institutional Investors",
    r"\bIPO\b": "Initial Public Offering",
    r"\bEPS\b": "Earnings Per Share",
    r"\bP/E\b": "Price to Earnings",
    r"\bMCap\b": "Market Capitalisation",
    r"\bQoQ\b": "Quarter on Quarter",
    r"\bYoY\b": "Year on Year",
    r"\bQ1\b": "Quarter One",
    r"\bQ2\b": "Quarter Two",
    r"\bQ3\b": "Quarter Three",
    r"\bQ4\b": "Quarter Four",
    r"\bCr\b": "crore",
    r"\bLakh\b": "lakh",
    r"\bbn\b": "billion",
    r"\bMn\b": "million",
    r"\bIT\b": "I T",          # spoken as letters
    r"\bFMCG\b": "F M C G",
}

UNIT_MAP = {
    "%": " percent",
    "pts": " points",
    "bps": " basis points",
    "x": " times",
}


# ─── Number Helpers ────────────────────────────────────────────────────────────

def _float_to_speech(match: re.Match) -> str:
    """Convert a decimal number like 2845.50 → 'two thousand eight hundred forty five point fifty'."""
    raw = match.group(0).replace(",", "")   # strip thousands-separators
    if "." in raw:
        integer_part, decimal_part = raw.split(".", 1)
        spoken_int = num2words(int(integer_part), lang="en_IN")
        spoken_dec = " ".join(num2words(int(d), lang="en_IN") for d in decimal_part)
        return f"{spoken_int} point {spoken_dec}"
    else:
        return num2words(int(raw), lang="en_IN")


def _convert_numbers(text: str) -> str:
    """Replace all standalone numbers (int or float) with spoken equivalents."""
    # Match numbers like 2,845.50 or 2845 or 0.9
    pattern = r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b"
    return re.sub(pattern, _float_to_speech, text)


# ─── Pacing / Punctuation ─────────────────────────────────────────────────────

def _add_pauses(text: str) -> str:
    """Insert SSML-friendly commas to create natural breathing pauses."""
    # After conjunctions that introduce data
    text = re.sub(r"(?<=\w)\. (?=[A-Z])", ". ", text)          # sentence gaps
    text = re.sub(r"(up|down|gained|lost|fell|rose)\s+", r"\1 ", text)
    return text


def _fix_capitalization_artifacts(text: str) -> str:
    """Lowercase mid-sentence caps that confuse TTS engines."""
    def _lower_mid(m):
        return " " + m.group(1).lower()
    return re.sub(r" ([A-Z]{2,})(?= )", _lower_mid, text)


# ─── Main Pipeline ─────────────────────────────────────────────────────────────

def preprocess(text: str, ssml: bool = False) -> str:
    """
    Full preprocessing pipeline.

    Args:
        text:  Raw financial script string.
        ssml:  If True, wrap output in <speak> tags for SSML-capable TTS.

    Returns:
        Speech-ready string (or SSML string).
    """
    # 1. Currency symbols
    for symbol, word in CURRENCY_MAP.items():
        text = text.replace(symbol, word)

    # 2. Units (before number conversion to preserve context)
    for unit, spoken in UNIT_MAP.items():
        text = text.replace(unit, spoken)

    # 3. Abbreviations
    for pattern, replacement in ABBREVIATION_MAP.items():
        text = re.sub(pattern, replacement, text)

    # 4. Numbers → words
    text = _convert_numbers(text)

    # 5. Pacing improvements
    text = _add_pauses(text)

    # 6. Clean double-spaces
    text = re.sub(r" {2,}", " ", text).strip()

    if ssml:
        text = (
            '<speak>'
            f'<prosody rate="0.95" pitch="-2st">{text}</prosody>'
            '</speak>'
        )

    return text


# ─── CLI Test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    samples = [
        "Reliance up 2.34% at ₹2845.50",
        "Nifty50 fell 1.2% to 22,134.75 pts. FII selling ₹3,200 Cr.",
        "TCS Q3 EPS ₹28.50, YoY growth 14.5%.",
        "BSE Sensex gained 350 pts, trading at 73,450.",
    ]
    for s in samples:
        print(f"RAW  : {s}")
        print(f"CLEAN: {preprocess(s)}")
        print()
