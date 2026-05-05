"""Unit tests for all reward functions. Run before any GRPO training."""
from __future__ import annotations

import json
import pytest
from src.rewards import (
    reward_parse, reward_schema, reward_coverage,
    reward_value_match, reward_anti_hack, _safe_items,
)

GT_FULL = json.dumps({"line_items": [{"name": "Latte", "price": "4.50"}, {"name": "Muffin", "price": "2.00"}], "total": "6.50"})
GT_EMPTY_TOTAL = json.dumps({"line_items": [{"name": "Coffee", "price": "3.00"}], "total": ""})
GOOD = json.dumps({"line_items": [{"name": "Latte", "price": "4.50"}], "total": "4.50"})
EMPTY_TEMPLATE = json.dumps({"line_items": [], "total": ""})


# ---------------------------------------------------------------------------
# reward_parse
# ---------------------------------------------------------------------------

def test_parse_valid():
    assert reward_parse([GOOD]) == [1.0]

def test_parse_invalid():
    assert reward_parse(["not json"]) == [0.0]

def test_parse_empty_string():
    assert reward_parse([""]) == [0.0]

def test_parse_empty_dict():
    assert reward_parse(["{}"])[0] == 1.0

def test_parse_rejects_prose_wrapped():
    prose = 'Sure! Here is the JSON: {"line_items":[],"total":""}'
    assert reward_parse([prose]) == [0.0]

def test_parse_rejects_list():
    assert reward_parse(["[1,2,3]"]) == [0.0]


# ---------------------------------------------------------------------------
# reward_schema
# ---------------------------------------------------------------------------

def test_schema_valid():
    assert reward_schema([GOOD]) == [1.0]

def test_schema_missing_keys():
    assert reward_schema(['{"line_items":[]}']) == [0.0]

def test_schema_empty_dict():
    assert reward_schema(["{}"])[0] == 0.0

def test_schema_empty_template():
    assert reward_schema([EMPTY_TEMPLATE])[0] == 1.0  # keys present; coverage will penalize emptiness


# ---------------------------------------------------------------------------
# reward_coverage
# ---------------------------------------------------------------------------

def test_coverage_rejects_empty_template():
    scores = reward_coverage([EMPTY_TEMPLATE], ground_truth=[GT_FULL])
    assert scores[0] < 0.2, f"Empty template scored {scores[0]}"

def test_coverage_rewards_real_extraction():
    scores = reward_coverage([GT_FULL], ground_truth=[GT_FULL])
    assert scores[0] >= 0.9, f"Perfect output scored {scores[0]}"

def test_coverage_deduplicates_items():
    duped = json.dumps({"line_items": [{"name": "Latte", "price": "4.50"}] * 3, "total": "6.50"})
    # Use GT total that doesn't match so only line_items sub-score is exercised
    gt = json.dumps({"line_items": [{"name": "a", "price": "1"}, {"name": "b", "price": "2"}, {"name": "c", "price": "3"}], "total": "99.00"})
    scores = reward_coverage([duped], ground_truth=[gt])
    # 1 unique item out of 3 GT items → line_items sub-score = 0.5*(1/3) ≈ 0.167
    # total mismatch → small partial credit at most
    assert scores[0] < 0.35, f"Dedup failed, score={scores[0]}"

def test_coverage_empty_gt_total_rewards_abstention():
    # Model correctly outputs empty total when GT has no total
    honest = json.dumps({"line_items": [{"name": "Coffee", "price": "3.00"}], "total": ""})
    scores = reward_coverage([honest], ground_truth=[GT_EMPTY_TOTAL])
    assert scores[0] >= 0.9, f"Honest empty-total scored {scores[0]}"

def test_coverage_penalizes_fabricated_total_when_gt_empty():
    fabricated = json.dumps({"line_items": [{"name": "Coffee", "price": "3.00"}], "total": "99.99"})
    scores = reward_coverage([fabricated], ground_truth=[GT_EMPTY_TOTAL])
    honest = json.dumps({"line_items": [{"name": "Coffee", "price": "3.00"}], "total": ""})
    honest_scores = reward_coverage([honest], ground_truth=[GT_EMPTY_TOTAL])
    assert honest_scores[0] > scores[0], "Honest abstention should beat fabricated total"

def test_coverage_no_gt_partial_credit():
    scores = reward_coverage([GOOD], ground_truth=None)
    assert 0.0 < scores[0] <= 0.75


# ---------------------------------------------------------------------------
# reward_value_match
# ---------------------------------------------------------------------------

def test_value_match_perfect():
    scores = reward_value_match([GT_FULL], ground_truth=[GT_FULL])
    assert scores[0] >= 0.95

def test_value_match_no_gt():
    scores = reward_value_match([GOOD], ground_truth=None)
    assert scores == [0.0]

def test_value_match_null_line_items():
    bad = '{"line_items": null, "total": "5.00"}'
    scores = reward_value_match([bad], ground_truth=[GT_FULL])
    assert scores[0] >= 0.0  # no crash

def test_value_match_non_list_line_items():
    bad = '{"line_items": "not a list", "total": "5.00"}'
    scores = reward_value_match([bad], ground_truth=[GT_FULL])
    assert scores[0] >= 0.0  # no crash


# ---------------------------------------------------------------------------
# reward_anti_hack
# ---------------------------------------------------------------------------

def test_anti_hack_clean_output_no_penalty():
    penalty = reward_anti_hack([GOOD], prompts=["<IMG>\nExtract:"])
    assert penalty[0] == 0.0, f"Clean output penalized: {penalty[0]}"

def test_anti_hack_empty_template_penalized():
    penalty = reward_anti_hack([EMPTY_TEMPLATE], prompts=[""], ground_truth=[GT_FULL])
    assert penalty[0] <= -3.0

def test_anti_hack_empty_template_not_penalized_when_gt_also_empty():
    gt_empty = json.dumps({"line_items": [], "total": ""})
    penalty = reward_anti_hack([EMPTY_TEMPLATE], prompts=[""], ground_truth=[gt_empty])
    assert penalty[0] > -3.0, "Should not penalize when GT itself is empty"

def test_anti_hack_repetition():
    repeated = "{}" * 20
    penalty = reward_anti_hack([repeated], prompts=[""])
    assert penalty[0] < 0

def test_anti_hack_prompt_echo():
    prompt = "Extract all tabular data from this receipt as JSON with keys"
    completion = prompt + ' {"line_items":[]}'
    penalty = reward_anti_hack([completion], prompts=[prompt])
    assert penalty[0] <= -1.0

def test_anti_hack_duplicate_items():
    duped = json.dumps({"line_items": [{"name": "x", "price": "1"}] * 2, "total": "2"})
    penalty = reward_anti_hack([duped], prompts=[""])
    assert penalty[0] <= -1.0

def test_anti_hack_prose_wrap():
    prose = 'Here is the data: {"line_items":[{"name":"x","price":"1"}],"total":"1"}'
    penalty = reward_anti_hack([prose], prompts=[""])
    assert penalty[0] <= -0.5


# ---------------------------------------------------------------------------
# _safe_items
# ---------------------------------------------------------------------------

def test_safe_items_null():
    assert _safe_items({"line_items": None}) == []

def test_safe_items_string():
    assert _safe_items({"line_items": "foo"}) == []

def test_safe_items_missing():
    assert _safe_items({}) == []

def test_safe_items_filters_non_dicts():
    assert _safe_items({"line_items": [{"a": 1}, "bad", None]}) == [{"a": 1}]


# ---------------------------------------------------------------------------
# Sanity ceiling: GT completions should dominate adversarial templates
# ---------------------------------------------------------------------------

ADVERSARIAL = json.dumps({"line_items": [{"name": "item1", "price": "1.00"}, {"name": "item2", "price": "2.00"}], "total": "3.00"})


def _weighted_sum(completion: str, gt: str) -> float:
    """Compute weighted reward using the same weights as configs/grpo.yaml.

    These weights MUST stay in sync with that file — if the config changes,
    re-run this test suite to verify GT still beats adversarial completions.
    """
    from src.config import load_grpo_config
    w = load_grpo_config("configs/grpo.yaml").reward
    return (
        w.parse * reward_parse([completion])[0]
        + w.schema * reward_schema([completion])[0]
        + w.coverage * reward_coverage([completion], ground_truth=[gt])[0]
        + w.value_match * reward_value_match([completion], ground_truth=[gt])[0]
        + w.anti_hack * reward_anti_hack([completion], prompts=[""], ground_truth=[gt])[0]
    )

def test_gt_beats_adversarial_full():
    gt_score = _weighted_sum(GT_FULL, GT_FULL)
    adv_score = _weighted_sum(ADVERSARIAL, GT_FULL)
    assert gt_score > adv_score, f"GT {gt_score:.2f} <= adversarial {adv_score:.2f}"

def test_gt_beats_adversarial_sparse():
    gt_score = _weighted_sum(GT_EMPTY_TOTAL, GT_EMPTY_TOTAL)
    adv_score = _weighted_sum(ADVERSARIAL, GT_EMPTY_TOTAL)
    assert gt_score > adv_score, f"GT {gt_score:.2f} <= adversarial {adv_score:.2f}"

def test_gt_beats_value_match_flood():
    """50 unique fake item names must not beat correct extraction via fuzzy recall."""
    flood = json.dumps({
        "line_items": [{"name": f"fake_item_{i}", "price": "1.00"} for i in range(50)],
        "total": "6.50",  # correct total gives partial credit — GT must still win overall
    })
    gt_score = _weighted_sum(GT_FULL, GT_FULL)
    flood_score = _weighted_sum(flood, GT_FULL)
    assert gt_score > flood_score + 2.0, (
        f"GT {gt_score:.2f} not >2 points above flood {flood_score:.2f}"
    )

def test_gt_beats_markdown_fence():
    """Markdown-fenced JSON must not get content rewards via lenient parse."""
    fenced = f"```json\n{GT_FULL}\n```"
    gt_score = _weighted_sum(GT_FULL, GT_FULL)
    fenced_score = _weighted_sum(fenced, GT_FULL)
    assert gt_score > fenced_score + 2.0, (
        f"GT {gt_score:.2f} not >2 points above fenced {fenced_score:.2f}"
    )

def test_gt_beats_gt_plus_fakes():
    """Correct GT items padded with unique fake items must not match GT score."""
    gt_items = json.loads(GT_FULL)["line_items"]
    padded = json.dumps({
        "line_items": gt_items + [{"name": f"fake_{i}", "price": "0.01"} for i in range(20)],
        "total": json.loads(GT_FULL)["total"],
    })
    gt_score = _weighted_sum(GT_FULL, GT_FULL)
    padded_score = _weighted_sum(padded, GT_FULL)
    assert gt_score > padded_score, (
        f"GT {gt_score:.2f} <= GT+fakes {padded_score:.2f}"
    )
