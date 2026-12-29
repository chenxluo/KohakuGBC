"""GBC's text rules: singular forms, phrase positions, which names are detected, same object.

Ports of ml-gbc's ``gbc.texts`` and ``io_unit.find_ref_poss``, and the PoC's same-object rule.
"""

import re
from functools import lru_cache

import numpy as np
from hbutils.string.plural import singular_form

QUANTIFIERS = {
    "a",
    "an",
    "some",
    "many",
    "several",
    "few",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
}
POSITIONS = {"right", "left", "top", "bottom", "front", "back", "side"}

GENERIC_HEADS = frozenset({
    "part", "piece", "area", "side", "section", "detail", "pattern", "material",
    "fabric", "trim", "edge", "line", "surface", "color", "shape", "style",
    "item", "thing", "object",
})

PEOPLE = frozenset({"girl", "girls", "boy", "boys", "woman", "women", "man", "men", "male", "males",
                    "female", "females", "person", "persons", "people", "character", "characters",
                    "figure", "figures"})  # the words a person is named by; pilot.attrs keeps the same list


def is_person(text: str) -> bool:
    """A name is a person's when one of its words is a person word (``girl``, ``female character``)."""
    return bool(PEOPLE.intersection(re.split(r"[ _]+", text)))


@lru_cache(maxsize=65536)
def singular(text: str) -> str:
    """ml-gbc's ``plural_to_singular``: a leading quantifier dropped, singular, lower case."""
    if " " in text:
        parts = text.split()
        if parts[0].lower() in QUANTIFIERS:
            text = " ".join(parts[1:])
    return singular_form(text).lower()


def ref_count(texts: list[str], phrase: str) -> int:
    """How often the phrase occurs as whole words in the texts (ml-gbc's ``find_ref_poss``). A
    phrase written in a script that has no word boundaries (CJK, kana, hangul) never matched
    ``\\b``, so a Chinese or Japanese caption lost every element it named (MGBC 0041); it is
    counted as a substring."""
    if re.search(r"[\u2e80-\u9fff\uac00-\ud7af]", phrase):
        return sum(t.lower().count(phrase.lower()) for t in texts)
    pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
    return sum(len(pattern.findall(t)) for t in texts)


def detectable(text: str, *, allow_top: bool = False) -> bool:
    """ml-gbc's ``suitable_for_detection`` without a classifier. With ``allow_top``, the garment
    word ``top`` is allowed through instead of being dropped with positional words."""
    if allow_top and text.strip().lower() == "top":
        return True
    return text not in POSITIONS and not text.isdigit() and "_" not in text


def same_head(a: str, b: str) -> bool:
    """Whether two object names share a specific trailing head phrase after singularization
    (e.g. ``leggings`` and ``dark grey leggings``), excluding generic heads like ``part`` or
    ``fabric``."""
    sa, sb = singular(a), singular(b)
    if sa == sb:
        return True
    ta, tb = sa.split(), sb.split()
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    return (
        bool(short)
        and long_[-len(short) :] == short
        and " ".join(short) not in GENERIC_HEADS
    )


def same_object(a: str, b: str, va: np.ndarray, vb: np.ndarray, threshold: float) -> bool:
    """The PoC's rule: equal singular forms, or embeddings at least ``threshold`` alike."""
    if singular(a) == singular(b):
        return True
    return float(va @ vb) >= threshold
