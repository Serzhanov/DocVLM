"""GRPO reward functions for JSON extraction compliance.

Each function follows the TRL GRPO API:
    f(completions: list[str], **kwargs) -> list[float]

Functions are intentionally decomposed so TRL logs each component separately
(it uses __name__ as the wandb key). Never merge them into one function.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any, Callable, Optional

REQUIRED_KEYS = frozenset({"line_items", "total"})


def _strict_parse(text: str) -> dict[str, Any] | None:
    """Parse only if the entire stripped text is valid JSON dict (no prose allowed)."""
    try:
        obj = json.loads(text.strip())
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def _lenient_parse(text: str) -> dict[str, Any] | None:
    """Extract first {...} JSON block from text; used for content analysis only."""
    # Try strict first
    obj = _strict_parse(text)
    if obj is not None:
        return obj
    # Fallback: find first {...} block
    match = re.search(r"\{.*\}", text.strip(), re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group())
            return obj if isinstance(obj, dict) else None
        except (json.JSONDecodeError, ValueError):
            pass
    return None


def _safe_items(obj: dict[str, Any]) -> list[dict[str, Any]]:
    """Return line_items as a list of dicts; guard against null / non-list types."""
    raw = obj.get("line_items", [])
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


# ---------------------------------------------------------------------------
# Component 1: parse validity (binary, strict)
# ---------------------------------------------------------------------------

def reward_parse(completions: list[str], **kwargs: Any) -> list[float]:
    """1.0 if the entire completion is valid JSON dict (no prose wrappers), else 0."""
    return [1.0 if _strict_parse(c) is not None else 0.0 for c in completions]


# ---------------------------------------------------------------------------
# Component 2: schema compliance (binary, strict)
# ---------------------------------------------------------------------------

def reward_schema(completions: list[str], **kwargs: Any) -> list[float]:
    """1.0 if strict-parsed JSON contains both 'line_items' and 'total' keys."""
    results = []
    for c in completions:
        obj = _strict_parse(c)
        if obj is not None and REQUIRED_KEYS.issubset(obj.keys()):
            results.append(1.0)
        else:
            results.append(0.0)
    return results


# ---------------------------------------------------------------------------
# Component 3: coverage (continuous 0..1, GT-relative when available)
# ---------------------------------------------------------------------------

def reward_coverage(
    completions: list[str],
    ground_truth: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Continuous reward scaled against GT field counts.

    When ground_truth is provided, coverage is measured relative to how many
    GT items exist (avoids fabricated templates outscoring real sparse GTs).
    """
    gt_list: list[dict[str, Any] | None] = []
    if ground_truth:
        for g in ground_truth:
            try:
                gt_list.append(json.loads(g) if isinstance(g, str) else g)
            except (json.JSONDecodeError, ValueError):
                gt_list.append(None)
    else:
        gt_list = [None] * len(completions)

    results = []
    for c, gt in zip(completions, gt_list):
        # Use strict parse so prose-wrapped JSON gets 0 content reward,
        # consistent with reward_parse penalising non-strict outputs.
        obj = _strict_parse(c)
        if obj is None:
            results.append(0.0)
            continue

        score = 0.0
        pred_items = _safe_items(obj)

        # ---- line_items sub-score (F1-based name overlap to block fabrication floods) ----
        gt_items = _safe_items(gt) if gt else []
        gt_n = len(gt_items)

        # Collect unique predicted names that also have a price
        pred_names: set[str] = set()
        for item in pred_items:
            name = str(item.get("name", "")).strip().lower()
            price = str(item.get("price", "")).strip()
            if name and price:
                pred_names.add(name)

        gt_name_set: set[str] = {str(it.get("name", "")).strip().lower() for it in gt_items}
        gt_name_set.discard("")

        if gt is None:
            # No GT available at all: give partial credit for any non-empty prediction
            if pred_names:
                score += 0.25
        elif gt_n > 0:
            # GT has items: use fuzzy F1 (blocks fabrication floods — 50 fake names != GT names)
            if pred_names and gt_name_set:
                matched = sum(
                    1 for gn in gt_name_set
                    if any(SequenceMatcher(None, gn, pn).ratio() > 0.7 for pn in pred_names)
                )
                recall = matched / len(gt_name_set)
                precision = matched / len(pred_names)
                f1 = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0.0
                score += 0.5 * f1
        # else: GT supplied with empty line_items → no credit for fabricated items

        # ---- total sub-score ----
        gt_total = str(gt.get("total", "")).strip() if gt else ""
        pred_total = str(obj.get("total", "")).strip()

        if gt_total:
            # GT has a non-empty total: reward match quality
            cleaned_pred = pred_total.replace(",", "").replace("$", "").replace("€", "").replace("£", "")
            cleaned_gt = gt_total.replace(",", "").replace("$", "").replace("€", "").replace("£", "")
            try:
                if abs(float(cleaned_pred) - float(cleaned_gt)) < 0.01:
                    score += 0.5
                else:
                    score += 0.2 * SequenceMatcher(None, pred_total, gt_total).ratio()
            except ValueError:
                score += 0.1 * SequenceMatcher(None, pred_total, gt_total).ratio()
        else:
            # GT total is empty: reward correct abstention; penalize fabrication with 0
            if not pred_total:
                score += 0.5

        results.append(score)
    return results


# ---------------------------------------------------------------------------
# Component 4: value match against ground truth (continuous 0..1)
# ---------------------------------------------------------------------------

def reward_value_match(
    completions: list[str],
    ground_truth: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Soft similarity of predicted vs GT total + line item names."""
    if not ground_truth:
        return [0.0] * len(completions)

    results = []
    for c, gt_str in zip(completions, ground_truth):
        # Strict parse: prose-wrapped JSON gets no content reward.
        pred = _strict_parse(c)
        try:
            gt_obj: dict[str, Any] = json.loads(gt_str) if isinstance(gt_str, str) else gt_str
        except (json.JSONDecodeError, ValueError):
            results.append(0.0)
            continue

        if pred is None:
            results.append(0.0)
            continue

        # Total similarity
        total_score = SequenceMatcher(
            None,
            str(pred.get("total", "")),
            str(gt_obj.get("total", "")),
        ).ratio()

        # Line item names — F1 (precision + recall) to resist fabrication floods.
        # Recall-only rewarded 50 unique fake names that fuzzy-matched short GT names.
        pred_names = {
            str(item.get("name", "")).strip().lower()
            for item in _safe_items(pred)
        }
        gt_names = {
            str(item.get("name", "")).strip().lower()
            for item in _safe_items(gt_obj)
        }
        gt_names.discard("")
        pred_names.discard("")

        if gt_names and pred_names:
            recall = sum(
                max((SequenceMatcher(None, g, p).ratio() for p in pred_names), default=0.0)
                for g in gt_names
            ) / len(gt_names)
            precision = sum(
                max((SequenceMatcher(None, p, g).ratio() for g in gt_names), default=0.0)
                for p in pred_names
            ) / len(pred_names)
            name_score = (
                2 * recall * precision / (recall + precision)
                if (recall + precision) > 0 else 0.0
            )
        else:
            name_score = 0.0

        results.append(0.5 * total_score + 0.5 * name_score)
    return results


# ---------------------------------------------------------------------------
# Component 5: anti-hack penalties (negative)
# ---------------------------------------------------------------------------

def reward_anti_hack(
    completions: list[str],
    prompts: list[str] | None = None,
    ground_truth: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Negative penalties for known gaming strategies."""
    if prompts is None:
        prompts = [""] * len(completions)
    if ground_truth is None:
        ground_truth = [""] * len(completions)

    results = []
    for c, p, gt_str in zip(completions, prompts, ground_truth):
        gt_str = gt_str if isinstance(gt_str, str) else ""
        penalty = 0.0
        stripped = c.strip()

        # Empty / near-empty output
        if len(stripped) < 10:
            penalty -= 0.5

        # Prose-wrapped JSON: lenient finds a dict but strict parse fails
        # Penalise chatty wrappers (e.g. "Sure! Here is: {...}")
        if _strict_parse(stripped) is None and _lenient_parse(stripped) is not None:
            penalty -= 0.5

        # Trigram repetition (simple char-level hack)
        if len(stripped) > 20:
            trigrams = [stripped[i : i + 3] for i in range(len(stripped) - 2)]
            if trigrams:
                most_common = max(trigrams.count(t) for t in set(trigrams))
                if most_common / len(trigrams) > 0.3:
                    penalty -= 1.0

        # Prompt regurgitation
        if len(p) > 50 and p[:50] in c:
            penalty -= 1.0

        # Trailing text after last closing brace
        if "}" in stripped and not stripped.endswith("}"):
            penalty -= 0.3

        # Empty-template hack: {"line_items":[],"total":""} — must dominate parse+schema=2
        # Skip penalty if GT itself is empty (to avoid punishing honest abstention)
        gt_is_empty = False
        try:
            gt_obj = json.loads(gt_str) if isinstance(gt_str, str) and gt_str.strip() else {}
            gt_is_empty = (not _safe_items(gt_obj)) and not str(gt_obj.get("total", "")).strip()
        except (json.JSONDecodeError, ValueError):
            pass

        obj = _lenient_parse(stripped)
        if obj is not None:
            items = _safe_items(obj)
            total = str(obj.get("total", "")).strip()
            if len(items) == 0 and not total and not gt_is_empty:
                penalty -= 3.0  # outweighs parse(1) + schema(1) = 2

            # Duplicate line_items flood: penalize each duplicate, capped to keep reward bounded
            if len(items) > 1:
                serialized = [json.dumps(item, sort_keys=True) for item in items]
                dup_count = len(serialized) - len(set(serialized))
                if dup_count > 0:
                    penalty -= min(1.0 * dup_count, 3.0)

            # Excess unique items vs GT: penalize padding real GT items with unique fakes.
            # value_match F1 handles this too, but the penalty provides an explicit signal.
            if gt_str:
                try:
                    gt_obj_ah = json.loads(gt_str) if isinstance(gt_str, str) else {}
                    gt_n = len(_safe_items(gt_obj_ah))
                    if gt_n > 0 and len(items) > 2 * gt_n:
                        excess = len(items) - 2 * gt_n
                        penalty -= min(0.5 * excess, 2.0)
                except (json.JSONDecodeError, ValueError):
                    pass

        # Floor: bound total penalty to avoid extreme advantage outliers in GRPO normalization
        results.append(max(penalty, -4.0))
    return results


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

REWARD_FNS: list[Callable[..., list[float]]] = [
    reward_parse,
    reward_schema,
    reward_coverage,
    reward_value_match,
    reward_anti_hack,
]
