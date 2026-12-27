"""Local calculation of the published Task 2 metrics from supplied counts.

NIH has not published its nugget-matching rules or the value of w.
Zero denominators return 0.0 here; that convention is local.
"""


def _ratio(a: float, b: float) -> float:
    if a < 0 or b < 0 or a > b:
        raise ValueError("counts must satisfy 0 <= numerator <= denominator")
    return a / b if b else 0.0


def harmonic(p: float, r: float) -> float:
    if not (0 <= p <= 1 and 0 <= r <= 1):
        raise ValueError("precision and recall must be between 0 and 1")
    return 2 * p * r / (p + r) if p + r else 0.0


def grounded_f1(correct_system: int, system_total: int, covered_reference: int, reference_total: int) -> float:
    return harmonic(_ratio(correct_system, system_total), _ratio(covered_reference, reference_total))


def conflict_f1(tp: int, fp: int, fn: int) -> float:
    if min(tp, fp, fn) < 0:
        raise ValueError("counts must be non-negative")
    return harmonic(_ratio(tp, tp + fp), _ratio(tp, tp + fn))


def task2_quality(gnf1: float, cca: float, w: float) -> float:
    if not all(0 <= x <= 1 for x in (gnf1, cca, w)):
        raise ValueError("scores and weight must be between 0 and 1")
    return w * gnf1 + (1 - w) * cca
