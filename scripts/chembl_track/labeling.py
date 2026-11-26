"""Keyword helpers that PROPOSE opener/blocker labels for ChEMBL assay descriptions.

These are hints to speed up manual review, not ground truth. Known pitfall fixed here:
the word 'antagonist' contains the substring 'agonist', so naive matching flags it as an opener.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import re

OPENER = re.compile(
    r"\bagonist|activat|\bopen(?:ing|er|ers)?\b|potentiat|enhanc|augment|positive modulator|"
    r"increase|left.?shift|more negative", re.I)
BLOCKER = re.compile(r"inhibit|block|\bantagon|suppress|reduc|decreas|more positive", re.I)
NEUTRAL = re.compile(r"\bmodulat", re.I)
MUTANT = re.compile(r"mutant|mutation|W236|W265|\b[A-Z]\d{2,3}[A-Z]\b", re.I)
SHIFT = re.compile(r"V1/2|half.?activation|voltage shift|left.?shift|shift", re.I)
NON_POTENCY_TYPES = {"kon", "k_off", "koff"}


def suggest_label(description) -> str:
    text = str(description)
    is_opener, is_blocker = bool(OPENER.search(text)), bool(BLOCKER.search(text))
    if is_opener and not is_blocker:
        return "opener?"
    if is_blocker and not is_opener:
        return "blocker?"
    return "unclear"


def review_reasons(description, standard_types="") -> list[str]:
    """Reasons a human should look at this assay before trusting the proposed label."""
    text, reasons = str(description), []
    label = suggest_label(text)
    if label == "unclear":
        reasons.append("direction not clear from wording")
    if OPENER.search(text) and BLOCKER.search(text):
        reasons.append("both opener and blocker words")
    if NEUTRAL.search(text) and not (OPENER.search(text) or BLOCKER.search(text)):
        reasons.append("neutral 'modulation' wording")
    if len(text) > 400:
        reasons.append("long protocol text instead of a readout description")
    types = {t.strip().lower() for t in str(standard_types).split(";")}
    if types & NON_POTENCY_TYPES:
        reasons.append("contains kinetic (kon/k_off) records, not potency")
    return reasons