"""Drift report for GET /api/drift.

Compares the most recent orders with the training data, feature by feature, using the same
Population Stability Index (PSI) as monitor-worker (ml/drift.py). It is written in plain Python
so the API image does not need NumPy, and tests/test_api.py checks that both give the same score.

The training-data side comes from reference_stats.json, which ml/train.py writes next to the model:
  numeric feature:     {"type": "numeric", "edges": [...], "expected": [share per bin]}
  categorical feature: {"type": "categorical", "expected": {"value": share, ..., "__other__": share}}
"""
import bisect
import json
import math
import os

EPS = 1e-6          # same floor as ml/drift.py, so an empty bin does not divide by zero


class ReferenceCache:
    """Loads reference_stats.json once, and again whenever the file changes (e.g. after a retrain)."""

    def __init__(self, path: str):
        self.path = path
        self._mtime = None
        self._data = None

    def get(self) -> dict | None:
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return None
        if mtime != self._mtime:
            with open(self.path) as fh:
                self._data = json.load(fh)
            self._mtime = mtime
        return self._data


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def numeric_shares(edges: list[float], values) -> list[float] | None:
    """Share of values in each bin. Like numpy.histogram: bins are [a, b), the last one is [a, b].
    Values outside the training range are counted in the first or last bin, as in ml/drift.py."""
    nums = []
    for v in values:
        if _is_missing(v):
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isnan(x):
            nums.append(min(max(x, edges[0]), edges[-1]))
    if not nums:
        return None
    counts = [0] * (len(edges) - 1)
    for x in nums:
        counts[min(bisect.bisect_right(edges, x) - 1, len(counts) - 1)] += 1
    return [c / len(nums) for c in counts]


def categorical_shares(keys: list[str], values) -> list[float] | None:
    """Share of values per training category; anything unseen counts as "__other__"."""
    vals = ["unknown" if _is_missing(v) else str(v) for v in values]
    if not vals:
        return None
    counts = dict.fromkeys(keys, 0)
    for v in vals:
        counts[v if v in counts else "__other__"] += 1
    return [counts[k] / len(vals) for k in keys]


def psi(expected: list[float], actual: list[float]) -> float:
    total = 0.0
    for e, a in zip(expected, actual):
        e, a = max(e, EPS), max(a, EPS)
        total += (a - e) * math.log(a / e)
    return total


def _fmt(x: float) -> str:
    if abs(x) >= 100:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.0f}"
    return f"{x:.2f}".rstrip("0").rstrip(".")


def numeric_labels(feature: str, edges: list[float]) -> list[str]:
    unit = "$" if feature == "TransactionAmt" else ""
    labels = [f"{unit}{_fmt(a)}–{unit}{_fmt(b)}" for a, b in zip(edges[:-2], edges[1:-1])]
    labels.append(f"{unit}{_fmt(edges[-2])}+")      # the top bin also holds anything above the training max
    return labels


def feature_report(feature: str, ref: dict, values, threshold: float) -> dict | None:
    if ref.get("type") == "numeric":
        edges = [float(e) for e in ref["edges"]]
        expected = [float(s) for s in ref["expected"]]
        actual = numeric_shares(edges, values)
        labels = numeric_labels(feature, edges)
    else:
        keys = list(ref["expected"].keys())
        if "__other__" not in keys:
            keys.append("__other__")
        expected = [float(ref["expected"].get(k, 0.0)) for k in keys]
        actual = categorical_shares(keys, values)
        labels = ["other" if k == "__other__" else k for k in keys]
    if actual is None:
        return None                                   # no recent order has this feature

    score = round(psi(expected, actual), 3)
    # Hide bins that are empty on both sides (e.g. an "other" bucket nobody uses) so the chart stays readable.
    keep = [i for i in range(len(labels)) if expected[i] > 0 or actual[i] > 0]
    return {
        "feature": feature, "psi": score, "drift": score > threshold,
        "reference": {"labels": [labels[i] for i in keep], "shares": [round(expected[i], 4) for i in keep]},
        "current": {"labels": [labels[i] for i in keep], "shares": [round(actual[i], 4) for i in keep]},
    }


def build_report(reference: dict | None, orders: list[dict], threshold: float, min_orders: int) -> dict:
    """orders: newest first, each with a "features" dict (the order as it was scored)."""
    base = {"threshold": threshold, "window_orders": len(orders), "min_orders": min_orders, "features": []}
    if reference is None:
        return {**base, "status": "no_reference",
                "note": "reference_stats.json not found. Train the model or copy ml/models/ into ml/artifacts/."}
    if len(orders) < min_orders:
        return {**base, "status": "waiting",
                "note": f"Need at least {min_orders} recent orders to measure drift; have {len(orders)}."}

    feats = []
    for feature, ref in reference.items():
        row = feature_report(feature, ref, [(o.get("features") or {}).get(feature) for o in orders], threshold)
        if row:
            feats.append(row)
    feats.sort(key=lambda f: f["psi"], reverse=True)
    return {**base, "status": "ok", "drifted": [f["feature"] for f in feats if f["drift"]], "features": feats}
