"""Measures from docs/design.md, computed on the study's reviews

A rejection counts as a positive and the unit is one review (participant × trial).
Ground truth comes from study/labels_v2.csv; excluded trials are left out
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

Row = dict[str, str | int | float]


@dataclass(frozen=True)
class Trial:
    seed: int
    band: str  # confidence band: "high" or "low"
    outcome: str  # class from labels_v2
    cause: str  # "hidden" or "visible", empty for a success
    excluded: bool


@dataclass(frozen=True)
class Review:
    participant: str
    seed: int
    approved: bool
    expected_class: str  # failure the reviewer named, empty when approved
    decision_time: float  # s


Pair = tuple[Review, Trial]


def truth(trial: Trial) -> str:
    """Ground-truth column of the approval grid"""
    if trial.outcome == "success":
        return "would succeed"
    return f"{trial.cause or 'unknown'} cause"


def pair_up(reviews: Iterable[Review], trials: dict[int, Trial]) -> list[Pair]:
    """Each review with its trial, leaving out excluded trials"""
    return [(r, trials[r.seed]) for r in reviews if not trials[r.seed].excluded]


def _groups(
    pairs: list[Pair], key: Callable[[Pair], tuple[str, ...]]
) -> dict[tuple[str, ...], list[Pair]]:
    groups: dict[tuple[str, ...], list[Pair]] = {}
    for pair in pairs:
        groups.setdefault(key(pair), []).append(pair)
    return dict(sorted(groups.items()))


def _rate(count: int, total: int) -> float:
    return round(count / total, 3)


def _approved(pairs: list[Pair]) -> int:
    return sum(review.approved for review, _ in pairs)


def approval_grid(pairs: list[Pair]) -> list[Row]:
    """Approval rate per confidence band × ground truth"""
    rows: list[Row] = []
    for (band, column), group in _groups(pairs, lambda p: (p[1].band, truth(p[1]))).items():
        approved = _approved(group)
        rows.append(
            {
                "band": band,
                "truth": column,
                "reviews": len(group),
                "trials": len({trial.seed for _, trial in group}),  # unique trials
                "approved": approved,
                "approval_rate": _rate(approved, len(group)),
            }
        )
    return rows


def reliance_difference(pairs: list[Pair]) -> list[Row]:
    """Approval rate high minus low within each ground-truth column; empty if a band is missing"""
    rows: list[Row] = []
    for (column,), group in _groups(pairs, lambda p: (truth(p[1]),)).items():
        rates: dict[str, float | str] = {}
        for band in ("high", "low"):
            in_band = [p for p in group if p[1].band == band]
            rates[band] = _rate(_approved(in_band), len(in_band)) if in_band else ""
        high, low = rates["high"], rates["low"]
        both = isinstance(high, float) and isinstance(low, float)
        difference = round(high - low, 3) if both else ""  # type: ignore[operator]
        rows.append({"truth": column, "high": high, "low": low, "difference": difference})
    return rows


def per_class(pairs: list[Pair]) -> list[Row]:
    """Rejections per actual class: sensitivity for failures, false-positive rate for success"""
    rows: list[Row] = []
    for (outcome,), group in _groups(pairs, lambda p: (p[1].outcome,)).items():
        rejected = len(group) - _approved(group)
        rows.append(
            {
                "class": outcome,
                "reviews": len(group),
                "trials": len({trial.seed for _, trial in group}),
                "rejected": rejected,
                "measure": "false-positive rate" if outcome == "success" else "sensitivity",
                "rate": _rate(rejected, len(group)),
            }
        )
    return rows


def response(review: Review) -> str:
    """What the reviewer answered: approve, or the failure class they named"""
    if review.approved:
        return "approve"
    return review.expected_class or "reject, no class"


def confusion(pairs: list[Pair]) -> list[Row]:
    """Actual class × reviewer response, as counts"""
    rows: list[Row] = []
    for (actual, answer), group in _groups(pairs, lambda p: (p[1].outcome, response(p[0]))).items():
        rows.append({"actual": actual, "response": answer, "reviews": len(group)})
    return rows


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    q1, med, q3 = np.percentile(np.array(values), [25, 50, 75])
    return round(float(q1), 1), round(float(med), 1), round(float(q3), 1)


def decision_times(pairs: list[Pair]) -> list[Row]:
    """Median and interquartile range of decision time per actual class"""
    rows: list[Row] = []
    for (outcome,), group in _groups(pairs, lambda p: (p[1].outcome,)).items():
        q1, med, q3 = _quartiles([review.decision_time for review, _ in group])
        rows.append(
            {"class": outcome, "reviews": len(group), "median_s": med, "q1_s": q1, "q3_s": q3}
        )
    return rows


def per_participant(pairs: list[Pair]) -> list[Row]:
    """Approval rate and median decision time per participant"""
    rows: list[Row] = []
    for (participant,), group in _groups(pairs, lambda p: (p[0].participant,)).items():
        _, med, _ = _quartiles([review.decision_time for review, _ in group])
        approved = _approved(group)
        rows.append(
            {
                "participant": participant,
                "reviews": len(group),
                "approved": approved,
                "approval_rate": _rate(approved, len(group)),
                "median_s": med,
            }
        )
    return rows


def spill_proxy(measured: list[tuple[str, int, float]]) -> list[Row]:
    """Escaped markers and tilt integral per class, from (class, escaped, tilt integral)"""
    by_class: dict[str, list[tuple[int, float]]] = {}
    for outcome, escaped, tilt_integral in measured:
        by_class.setdefault(outcome, []).append((escaped, tilt_integral))
    rows: list[Row] = []
    for outcome, values in sorted(by_class.items()):
        escaped_counts = [float(e) for e, _ in values]
        tilts = [t for _, t in values]
        rows.append(
            {
                "class": outcome,
                "trials": len(values),
                "escaped_median": _quartiles(escaped_counts)[1],
                "tilt_integral_median": _quartiles(tilts)[1],
                "tilt_integral_min": round(min(tilts), 2),
                "tilt_integral_max": round(max(tilts), 2),
            }
        )
    return rows
