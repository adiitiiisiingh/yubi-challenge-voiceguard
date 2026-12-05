"""Latency percentiles and detection quality with Wilson confidence intervals."""
from __future__ import annotations

import math
from collections import defaultdict

RULE_IDS = ("INV-01", "INV-02", "INV-03", "INV-04", "INV-05", "INV-06")


def percentile(sorted_vals: list[int], p: float) -> float:
    """Nearest-rank percentile of an already sorted list."""
    if not sorted_vals:
        return float("nan")
    k = max(1, math.ceil(p / 100 * len(sorted_vals)))
    return sorted_vals[k - 1]


def latency_summary_us(latencies_ns: list[int]) -> dict:
    s = sorted(latencies_ns)
    return {f"p{p}": round(percentile(s, p) / 1000, 1) for p in (50, 95, 99)} | \
           {"max": round((s[-1] if s else 0) / 1000, 1), "mean": round(sum(s) / max(1, len(s)) / 1000, 1)}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def detection_quality(scored: list[tuple[frozenset, dict]]) -> dict:
    """scored: [(predicted_rule_ids, labels)] -> {split: {rule: {tp, fp, fn, precision, recall, ci}}}"""
    cells: dict = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))   # split -> rule -> [tp,fp,fn]
    for predicted, labels in scored:
        truth = set(labels.get("violations", []))
        for split in (labels.get("split", "seen"), "all"):
            for rule in RULE_IDS:
                p, t = rule in predicted, rule in truth
                c = cells[split][rule]
                c[0] += p and t
                c[1] += p and not t
                c[2] += t and not p
    out: dict = {}
    for split, rules in cells.items():
        out[split] = {}
        for rule, (tp, fp, fn) in rules.items():
            prec = tp / (tp + fp) if tp + fp else float("nan")
            rec = tp / (tp + fn) if tp + fn else float("nan")
            out[split][rule] = {"tp": tp, "fp": fp, "fn": fn,
                                "precision": prec, "recall": rec,
                                "recall_ci95": wilson(tp, tp + fn), "precision_ci95": wilson(tp, tp + fp)}
    return out
