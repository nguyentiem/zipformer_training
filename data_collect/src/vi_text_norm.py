"""Vietnamese subtitle cleaner and ASR text normalizer.

Handles:
- Cleaning YouTube subtitle artifacts: [âm nhạc], [cười], (vỗ tay), ♪...♪, HTML tags,
  leading speaker-change hyphens (`- `), speaker labels (`MC:`).
- Vietnamese verbalization of:
  - Dates (dd/mm/yyyy, dd-mm-yyyy, mm/yyyy, dd/mm)
  - Times (HH:MM, HHhMM, HHh)
  - Percentages (%)
  - Currencies (đ, vnđ, vnd, usd, $, k, tr, tỷ)
  - Measurement units (km/h, m/s, km, m, cm, mm, kg, g, mg, l, ml, gb, mb, tb, hz, khz, °c, ...)
  - Decimal numbers, negative numbers, thousand-separated numbers, and integers
    (e.g., 2026 -> "hai nghìn không trăm hai mươi sáu")
- Lowercasing, NFC Unicode normalization (preserving Vietnamese diacritics),
  removing all punctuation, and collapsing whitespace to single spaces.
"""

from __future__ import annotations

import html
import re
import unicodedata


_DIGITS = [
    "không",
    "một",
    "hai",
    "ba",
    "bốn",
    "năm",
    "sáu",
    "bảy",
    "tám",
    "chín",
]

_SCALE_UNITS = [
    "",
    "nghìn",
    "triệu",
    "tỷ",
    "nghìn tỷ",
    "triệu tỷ",
]

# Longest keys first so compound units (km/h, khz, vnđ) match before shorter ones (m, g, đ)
_UNIT_MAP: dict[str, str] = {
    "km/h": "ki lô mét trên giờ",
    "km/giờ": "ki lô mét trên giờ",
    "m/s": "mét trên giây",
    "m/giây": "mét trên giây",
    "m2": "mét vuông",
    "m²": "mét vuông",
    "km2": "ki lô mét vuông",
    "km²": "ki lô mét vuông",
    "cm2": "xen ti mét vuông",
    "cm²": "xen ti mét vuông",
    "m3": "mét khối",
    "m³": "mét khối",
    "°c": "độ xê",
    "°f": "độ ép",
    "khz": "ki lô héc",
    "mhz": "mê ga héc",
    "ghz": "gi ga héc",
    "hz": "héc",
    "kbps": "ki lô bít trên giây",
    "mbps": "mê ga bít trên giây",
    "gbps": "gi ga bít trên giây",
    "tb": "tê ra bai",
    "gb": "gi ga bai",
    "mb": "mê ga bai",
    "kb": "ki lô bai",
    "km": "ki lô mét",
    "cm": "xen ti mét",
    "mm": "mi li mét",
    "dm": "đề xi mét",
    "nm": "na nô mét",
    "kg": "ki lô gam",
    "mg": "mi li gam",
    "ml": "mi li lít",
    "kwh": "ki lô oát giờ",
    "kw": "ki lô oát",
    "mw": "mê ga oát",
    "vnđ": "đồng",
    "vnd": "đồng",
    "usd": "đô la mỹ",
    "eur": "ơ rô",
    "mah": "mi li am pe giờ",
    "fps": "khung hình trên giây",
    "rpm": "vòng trên phút",
    "ha": "héc ta",
    "lít": "lít",
    "m": "mét",
    "g": "gam",
    "l": "lít",
    "w": "oát",
    "v": "vôn",
    "a": "am pe",
    "đ": "đồng",
    "k": "nghìn",
    "tr": "triệu",
}

_UNIT_KEYS_PATTERN = "|".join(
    re.escape(k) for k in sorted(_UNIT_MAP.keys(), key=len, reverse=True)
)


def _read_three_digits(n: int, read_hundred_zero: bool = False) -> str:
    """Read an integer in [0, 999] in standard Vietnamese."""
    hundreds = n // 100
    tens = (n % 100) // 10
    ones = n % 10

    parts: list[str] = []

    if hundreds > 0 or read_hundred_zero:
        parts.append(f"{_DIGITS[hundreds]} trăm")

    if tens > 1:
        parts.append(f"{_DIGITS[tens]} mươi")
        if ones == 1:
            parts.append("mốt")
        elif ones == 4:
            parts.append("tư")
        elif ones == 5:
            parts.append("lăm")
        elif ones > 0:
            parts.append(_DIGITS[ones])
    elif tens == 1:
        parts.append("mười")
        if ones == 5:
            parts.append("lăm")
        elif ones > 0:
            parts.append(_DIGITS[ones])
    else:  # tens == 0
        if ones > 0:
            if hundreds > 0 or read_hundred_zero:
                parts.append("linh")
            parts.append(_DIGITS[ones])

    return " ".join(parts)


def int_to_vi_words(n: int) -> str:
    """Convert an integer to Vietnamese spoken words.

    Examples:
        0 -> "không"
        2026 -> "hai nghìn không trăm hai mươi sáu"
        105 -> "một trăm linh năm"
        1000000 -> "một triệu"
    """
    if n < 0:
        return f"âm {int_to_vi_words(-n)}"
    if n == 0:
        return "không"

    # Split into 3-digit groups from least significant to most significant
    groups: list[int] = []
    temp = n
    while temp > 0:
        groups.append(temp % 1000)
        temp //= 1000

    if len(groups) > len(_SCALE_UNITS):
        # Fallback for extraordinarily large numbers: read digit by digit
        return " ".join(_DIGITS[int(ch)] for ch in str(n))

    parts: list[str] = []
    for idx in range(len(groups) - 1, -1, -1):
        val = groups[idx]
        if val == 0:
            continue
        is_most_significant = len(parts) == 0
        group_text = _read_three_digits(val, read_hundred_zero=not is_most_significant)
        scale = _SCALE_UNITS[idx]
        if scale:
            parts.append(f"{group_text} {scale}")
        else:
            parts.append(group_text)

    return " ".join(parts)


def number_str_to_vi_words(num_str: str) -> str:
    """Convert a numeric string (integer, thousand-grouped, or decimal) to Vietnamese words."""
    s = num_str.strip()
    if not s:
        return ""

    negative = False
    if s.startswith("-"):
        negative = True
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]

    # Handle thousand separators like 100.000 or 1,000,000
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        s = s.replace(".", "")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", s):
        s = s.replace(",", "")

    # Decimal number with ',' or '.'
    if "," in s or "." in s:
        sep = "," if "," in s else "."
        pieces = s.split(sep)
        if len(pieces) == 2 and pieces[0].isdigit() and pieces[1].isdigit():
            int_part = int_to_vi_words(int(pieces[0]))
            frac_raw = pieces[1]
            # Read fractional digits individually if leading zero or >2 digits, else as number
            if frac_raw.startswith("0") or len(frac_raw) > 2:
                frac_part = " ".join(_DIGITS[int(ch)] for ch in frac_raw)
            else:
                frac_part = int_to_vi_words(int(frac_raw))
            res = f"{int_part} phẩy {frac_part}"
            return f"âm {res}" if negative else res

    # Pure integer (handle leading zeros like phone/code 098... vs normal int)
    if s.isdigit():
        if len(s) > 1 and s.startswith("0"):
            res = " ".join(_DIGITS[int(ch)] for ch in s)
        else:
            res = int_to_vi_words(int(s))
        return f"âm {res}" if negative else res

    return num_str


# Precompiled regexes for subtitle cleaning
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SQUARE_CURLY_TAG_RE = re.compile(r"\[[^\]]*\]|\{[^\}]*\}")
_PAREN_SOUND_TAG_RE = re.compile(
    r"\(\s*(?:âm nhạc|nhạc|nhạc nền|cười|tiếng cười|vỗ tay|tiếng vỗ tay|tiếng|hát|thở dài|ho|hét|la hét|khóc|ồn|nhiễu|không nghe rõ|music|laughter|laughing|applause|cheering|sigh|cough|inaudible|sfx|bgm)[^\)]*\)",
    flags=re.IGNORECASE,
)
_MUSIC_SYMBOL_RE = re.compile(r"[♪♫♬♩🎵🎶]+")
_SPEAKER_DASH_RE = re.compile(r"(?:^|\n)\s*[-–—]+\s*")
_SPEAKER_PREFIX_RE = re.compile(
    r"(?:^|\n)\s*[A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9\s]{0,20}:\s+"
)


def clean_subtitle_text(text: str) -> str:
    """Remove non-speech YouTube subtitle artifacts before normalization.

    Strips:
    - HTML entities and tags (<c>, <i>, <00:00:01.000>, ...)
    - Sound/event annotations in brackets: [âm nhạc], [cười], (vỗ tay), {music}
    - Musical notes ♪ ♫
    - Speaker-change dashes (`- `) at start of lines
    - Speaker prefixes like `MC: ` or `Người dẫn: `
    """
    if not text:
        return ""

    s = html.unescape(text)
    s = unicodedata.normalize("NFC", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = _MUSIC_SYMBOL_RE.sub(" ", s)
    s = _SQUARE_CURLY_TAG_RE.sub(" ", s)
    s = _PAREN_SOUND_TAG_RE.sub(" ", s)
    s = _SPEAKER_DASH_RE.sub(" ", s)
    s = _SPEAKER_PREFIX_RE.sub(" ", s)
    s = s.replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _expand_dates(text: str) -> str:
    """Expand dd/mm/yyyy, dd-mm-yyyy, mm/yyyy, dd/mm dates."""
    # dd/mm/yyyy or dd-mm-yyyy
    def _repl_dmy(m: re.Match) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            prefix = m.group(0)
            # Avoid duplicating "ngày" if already preceded by "ngày"
            return f"{int_to_vi_words(d)} tháng {int_to_vi_words(mo)} năm {int_to_vi_words(y)}"
        return m.group(0)

    text = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", _repl_dmy, text)

    # mm/yyyy (e.g., 12/2026)
    def _repl_my(m: re.Match) -> str:
        mo, y = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12 and 1900 <= y <= 2100:
            return f"{int_to_vi_words(mo)} năm {int_to_vi_words(y)}"
        return m.group(0)

    text = re.sub(r"\b(\d{1,2})[/-](\d{4})\b", _repl_my, text)

    # dd/mm (only when day 1..31 and month 1..12)
    def _repl_dm(m: re.Match) -> str:
        d, mo = int(m.group(1)), int(m.group(2))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            return f"{int_to_vi_words(d)} tháng {int_to_vi_words(mo)}"
        return m.group(0)

    text = re.sub(r"\b(\d{1,2})/(\d{1,2})\b", _repl_dm, text)
    return text


def _expand_times(text: str) -> str:
    """Expand HH:MM, HHhMM, HHh time expressions."""
    def _repl_hm(m: re.Match) -> str:
        h, mi = int(m.group(1)), int(m.group(2))
        if 0 <= h <= 24 and 0 <= mi <= 59:
            if mi == 0:
                return f"{int_to_vi_words(h)} giờ"
            return f"{int_to_vi_words(h)} giờ {int_to_vi_words(mi)} phút"
        return m.group(0)

    text = re.sub(r"\b(\d{1,2})[:h](\d{2})\b", _repl_hm, text)

    def _repl_h(m: re.Match) -> str:
        h = int(m.group(1))
        if 0 <= h <= 24:
            return f"{int_to_vi_words(h)} giờ"
        return m.group(0)

    text = re.sub(r"\b(\d{1,2})h\b", _repl_h, text)
    return text


def _expand_percent_and_currency(text: str) -> str:
    """Expand percentages and leading currency symbols ($100 -> một trăm đô la)."""
    # Percentages: 15%, 12.5%, 12,5%
    text = re.sub(
        r"(?<!\w)(\d+(?:[.,]\d+)?)\s*%",
        lambda m: f"{number_str_to_vi_words(m.group(1))} phần trăm",
        text,
    )
    # Leading $ sign: $100, $1.5
    text = re.sub(
        r"\$\s*(\d+(?:[.,]\d+)*)",
        lambda m: f"{number_str_to_vi_words(m.group(1))} đô la",
        text,
    )
    return text


_NUM_UNIT_RE = re.compile(
    rf"(?<!\w)(\d+(?:[.,]\d+)*)\s*({_UNIT_KEYS_PATTERN})(?![a-zà-ỹ0-9])",
    flags=re.IGNORECASE,
)


def _expand_units(text: str) -> str:
    """Expand numbers followed by measurement or currency units."""
    def _repl(m: re.Match) -> str:
        num_words = number_str_to_vi_words(m.group(1))
        unit_key = m.group(2).lower()
        unit_words = _UNIT_MAP.get(unit_key, unit_key)
        return f"{num_words} {unit_words}"

    return _NUM_UNIT_RE.sub(_repl, text)


def _expand_remaining_numbers(text: str) -> str:
    """Expand all remaining standalone numbers (thousand-grouped, decimal, integer)."""
    # Number ranges like 18-20 -> mười tám đến hai mươi
    text = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)\b",
        lambda m: f"{number_str_to_vi_words(m.group(1))} đến {number_str_to_vi_words(m.group(2))}",
        text,
    )
    # Remaining numbers
    text = re.sub(
        r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)",
        lambda m: number_str_to_vi_words(m.group(0)),
        text,
    )
    return text


# Keep only Vietnamese letters (including all diacritics), ASCII letters, and spaces
_NON_SPEECH_CHARS_RE = re.compile(
    r"[^a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ\s]"
)


def normalize_vi_text(text: str, clean_subtitles: bool = True) -> str:
    """Full Vietnamese ASR text normalization.

    Steps:
    1. Optional YouTube subtitle cleaning ([âm nhạc], HTML tags, `- ` dashes).
    2. Unicode NFC & lowercase.
    3. Verbalize dates, times, percentages, currency, measurement units, and numbers.
    4. Strip all punctuation and special symbols while preserving Vietnamese diacritics.
    5. Collapse whitespace to single spaces.
    """
    if not text:
        return ""

    s = clean_subtitle_text(text) if clean_subtitles else unicodedata.normalize("NFC", text)
    s = s.lower()

    s = _expand_dates(s)
    s = _expand_times(s)
    s = _expand_percent_and_currency(s)
    s = _expand_units(s)
    s = _expand_remaining_numbers(s)

    # Remove punctuation and non-letter characters, replacing with space to avoid merging words
    s = _NON_SPEECH_CHARS_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
