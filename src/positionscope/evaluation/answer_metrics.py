"""Answer evaluation metrics: Exact Match (EM) and Token-Level F1.

Normalization rules:
1. Lowercase text.
2. Strip punctuation characters (preserving alphanumeric characters, '%', and internal decimals/hyphens normalized to spaces).
3. Collapse repeated whitespace and trim leading/trailing spaces.

Tokenization for F1 splits normalized text on whitespace.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable, List, Sequence

# Keep alphanumeric, spaces, and '%' (important for answers like '75%')
_PUNCT_TO_SPACE = str.maketrans({ch: " " for ch in string.punctuation if ch != "%"})
_MULTI_SPACE_RE = re.compile(r"\s+")
_BOOL_TO_YES_NO = {"true": "yes", "false": "no"}


def _canonicalize_for_reference(norm_pred: str, norm_ref: str) -> str:
    """Map boolean 'true'/'false' predictions to 'yes'/'no' when gold answer is yes/no."""
    if norm_ref in ("yes", "no") and norm_pred in _BOOL_TO_YES_NO:
        return _BOOL_TO_YES_NO[norm_pred]
    return norm_pred


def normalize_answer(text: str) -> str:
    """Normalize an answer string for Exact Match and Token F1 comparison."""
    if not text:
        return ""
    lowered = text.lower().strip()
    no_punct = lowered.translate(_PUNCT_TO_SPACE)
    # Normalize "75 %" -> "75%"
    no_punct = re.sub(r"(\d)\s+%", r"\1%", no_punct)
    return _MULTI_SPACE_RE.sub(" ", no_punct).strip()


def tokenize_normalized(text: str) -> List[str]:
    norm = normalize_answer(text)
    return norm.split() if norm else []


def _single_f1(prediction: str, reference: str) -> float:
    norm_ref = normalize_answer(reference)
    norm_pred = _canonicalize_for_reference(normalize_answer(prediction), norm_ref)
    pred_tokens = norm_pred.split() if norm_pred else []
    ref_tokens = norm_ref.split() if norm_ref else []
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return round((2.0 * precision * recall) / (precision + recall), 6)


def exact_match(
    prediction: str,
    gold_answer: str,
    aliases: Sequence[str] = (),
) -> float:
    """Return 1.0 if normalized prediction matches gold_answer or any alias, else 0.0."""
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0
    candidates: Iterable[str] = (gold_answer, *aliases)
    for ref in candidates:
        norm_ref = normalize_answer(ref)
        if _canonicalize_for_reference(norm_pred, norm_ref) == norm_ref:
            return 1.0
    return 0.0


def token_f1(
    prediction: str,
    gold_answer: str,
    aliases: Sequence[str] = (),
) -> float:
    """Return maximum token-overlap F1 across gold_answer and all configured aliases."""
    candidates = [gold_answer, *aliases]
    if not candidates:
        return 0.0
    return max(_single_f1(prediction, ref) for ref in candidates)

_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")


def normalize_answer_hotpotqa(text: str) -> str:
    """Standard SQuAD/HotpotQA normalization: lowercase, strip punctuation, remove articles."""
    base = normalize_answer(text)
    if not base:
        return ""
    no_articles = _ARTICLE_RE.sub(" ", base)
    return _MULTI_SPACE_RE.sub(" ", no_articles).strip()


def exact_match_hotpotqa(
    prediction: str,
    gold_answer: str,
    aliases: Sequence[str] = (),
) -> float:
    """Secondary standard HotpotQA Exact Match (with English article removal)."""
    norm_pred = normalize_answer_hotpotqa(prediction)
    if not norm_pred:
        return 0.0
    for ref in (gold_answer, *aliases):
        norm_ref = normalize_answer_hotpotqa(ref)
        if _canonicalize_for_reference(norm_pred, norm_ref) == norm_ref:
            return 1.0
    return 0.0


def token_f1_hotpotqa(
    prediction: str,
    gold_answer: str,
    aliases: Sequence[str] = (),
) -> float:
    """Secondary standard HotpotQA Token F1 (with English article removal)."""
    def _f1(pred: str, ref: str) -> float:
        nr = normalize_answer_hotpotqa(ref)
        np_ = _canonicalize_for_reference(normalize_answer_hotpotqa(pred), nr)
        pt = np_.split() if np_ else []
        rt = nr.split() if nr else []
        if not pt and not rt:
            return 1.0
        if not pt or not rt:
            return 0.0
        overlap = sum((Counter(pt) & Counter(rt)).values())
        if overlap == 0:
            return 0.0
        prec = overlap / len(pt)
        rec = overlap / len(rt)
        return round((2.0 * prec * rec) / (prec + rec), 6)

    return max(_f1(prediction, ref) for ref in (gold_answer, *aliases))
