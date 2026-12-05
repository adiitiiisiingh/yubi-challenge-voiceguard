"""Text canonicalisation + number validators.

Adversarial inputs this layer is built for (all covered in tests/edge):
  * full-width / Devanagari / Arabic-Indic digits           -> NFKC + unicode digit mapping
  * zero-width characters hidden inside words or numbers    -> stripped
  * spoken digits ("four two four two ...")                 -> digit words become digits
  * separators inside numbers ("4242-4242 4242 4242")       -> joined by digit_runs()
"""
from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)

_DIGIT_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_WORD_RE = re.compile(r"[a-z]+")
_RUN_RE = re.compile(r"\d(?:[\s\-.]*\d)+")


def _ascii_digits(text: str) -> str:
    """Map every unicode decimal digit (Devanagari, Arabic-Indic, ...) to ASCII 0-9."""
    if text.isascii():
        return text
    return "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in text)


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).casefold()
    t = _ascii_digits(t)
    return " ".join(t.split())


def canon(norm_text: str) -> str:
    """normalize()d text with spoken digit words replaced by digits."""
    return _WORD_RE.sub(lambda m: _DIGIT_WORDS.get(m.group(0), m.group(0)), norm_text)


def digit_runs(canon_text: str) -> list[tuple[str, int, int]]:
    """Maximal digit sequences as (digits, start, end); separators are removed, so
    '4242 4242-4242 4242' -> ('4242424242424242', ...)."""
    return [(re.sub(r"\D", "", m.group(0)), m.start(), m.end()) for m in _RUN_RE.finditer(canon_text)]


# ---------------------------------------------------------------- validators
def luhn_ok(number: str) -> bool:
    if not number.isdigit():
        return False
    total, alt = 0, False
    for ch in reversed(number):
        d = ord(ch) - 48
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


_VD = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VP = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VINV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_ok(number: str) -> bool:
    if not number.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VD[c][_VP[i % 8][ord(ch) - 48]]
    return c == 0


def verhoeff_check_digit(payload: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(payload)):
        c = _VD[c][_VP[(i + 1) % 8][ord(ch) - 48]]
    return str(_VINV[c])


def luhn_check_digit(payload: str) -> str:
    for d in "0123456789":
        if luhn_ok(payload + d):
            return d
    raise AssertionError("unreachable")
