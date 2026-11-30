"""monitor-worker tests. Run from the repo root:  pytest -q
The checks are pure functions, and the API / ai-service are faked, so nothing else needs to run."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import drift  # noqa: E402


def load_worker():
    if "athena_monitor_worker" in sys.modules:
        return sys.modules["athena_monitor_worker"]
    spec = importlib.util.spec_from_file_location("athena_monitor_worker", ROOT / "services" / "monitor" / "worker.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["athena_monitor_worker"] = module
    spec.loader.exec_module(module)
    return module


w = load_worker()

REFERENCE = {"TransactionAmt": drift.numeric_reference(list(range(1, 1001)))}


def order(i, decision="approve", label=None, amt=None):
    return {"id": i, "decision": decision, "label": label,
            "features": {"TransactionAmt": amt if amt is not None else (i * 7) % 1000 + 1}}


def orders_with_flag_rate(n, rate):
    flagged = int(n * rate)
    return [order(i, "review" if i < flagged else "approve") for i in range(n)]


# ---------------------------------------------------------------- data drift

def test_no_drift_on_similar_orders():
    recent = [order(i) for i in range(300)]
    scores = w.drift_scores(REFERENCE, recent)
    assert scores["TransactionAmt"] < 0.2
    assert w.check_drift(scores, {}) is None


def test_drift_found_when_amounts_jump():
    recent = [order(i, amt=5000) for i in range(300)]
    scores = w.drift_scores(REFERENCE, recent)
    f = w.check_drift(scores, {"orders": 300})
    assert f.type == "drift" and f.severity == "critical" and f.key == "TransactionAmt"
    assert f.metrics["psi"]["TransactionAmt"] > 0.5 and f.metrics["summary"] == {"orders": 300}


def test_drift_tolerates_missing_features():
    scores = w.drift_scores(REFERENCE, [{"id": 1, "decision": "approve"}] * 60)   # no "features" key at all
    assert "TransactionAmt" in scores


# ---------------------------------------------------------------- prediction drift

def test_flag_rate_doubling_alerts():
    f = w.check_flag_rate(orders_with_flag_rate(300, 0.35), orders_with_flag_rate(500, 0.10))
    assert f.type == "flag_rate" and f.severity == "critical"      # more than 3x
    assert f.details["flag_rate"] == 0.35 and f.details["baseline_flag_rate"] == 0.1


def test_flag_rate_warning_between_2x_and_3x():
    f = w.check_flag_rate(orders_with_flag_rate(300, 0.25), orders_with_flag_rate(500, 0.10))
    assert f.severity == "warning"


def test_flag_rate_quiet_cases():
    assert w.check_flag_rate(orders_with_flag_rate(300, 0.15), orders_with_flag_rate(500, 0.10)) is None   # not 2x
    assert w.check_flag_rate(orders_with_flag_rate(300, 0.04), orders_with_flag_rate(500, 0.01)) is None   # rise under 5 points
    assert w.check_flag_rate(orders_with_flag_rate(300, 0.40), orders_with_flag_rate(20, 0.05)) is None    # too little history


# ---------------------------------------------------------------- model quality

def labeled(n, recall, precision_blocks_correct):
    """n labeled orders: some real fraud (caught as block or missed) and some blocks that were legit."""
    out, i = [], 0
    frauds = n // 2
    for k in range(frauds):
        caught = k < int(frauds * recall)
        out.append(order(i, "block" if caught else "approve", "fraud")); i += 1
    for k in range(n - frauds):
        wrong_block = k < int((n - frauds) * (1 - precision_blocks_correct))
        out.append(order(i, "block" if wrong_block else "approve", "legit")); i += 1
    return out


def test_quality_drop_alerts():
    recent = labeled(60, recall=0.3, precision_blocks_correct=0.9)      # recall collapsed
    earlier = labeled(60, recall=0.8, precision_blocks_correct=0.9)
    f = w.check_quality(recent + earlier)                                # list is newest first
    assert f.type == "quality" and "recall" in f.details["drop_in_points"]
    assert f.metrics["baseline_recall"] > f.metrics["recall"]


def test_quality_steady_or_too_few_labels():
    same = labeled(60, 0.7, 0.9) + labeled(60, 0.7, 0.9)
    assert w.check_quality(same) is None
    assert w.check_quality(labeled(10, 0.2, 0.5) + labeled(10, 0.9, 0.9)) is None     # fewer than MIN_LABELED per half
    assert w.check_quality([order(i) for i in range(100)]) is None                     # nothing labeled


# ---------------------------------------------------------------- system health

def test_service_down_needs_two_failures_in_a_row():
    state = w.State()
    assert w.check_services(state, {"athena-api": True, "model-server": False}) is None
    f = w.check_services(state, {"athena-api": True, "model-server": False})
    assert f.type == "system" and f.details["services_down"] == ["model-server"]
    assert w.check_services(state, {"athena-api": True, "model-server": True}) is None   # recovered


# ---------------------------------------------------------------- de-duplication

def test_cooldown_and_escalation():
    state = w.State()
    f = w.Finding("drift", "data drift", "warning", "C1")
    assert w.should_send(f, state, 1000)
    state.last_alert["drift"] = {"key": "C1", "severity": "warning", "at": 1000}
    assert not w.should_send(f, state, 1000 + 60)                                   # same problem, too soon
    assert w.should_send(f, state, 1000 + w.COOLDOWN + 1)                            # cooldown over
    assert w.should_send(w.Finding("drift", "data drift", "warning", "C1,D1"), state, 1060)   # new features
    assert w.should_send(w.Finding("drift", "data drift", "critical", "C1"), state, 1060)     # escalated


# ---------------------------------------------------------------- one whole cycle with fake services

class Resp:
    def __init__(self, data=None, status=200):
        self._data, self.status_code = data, status

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def run_cycle(monkeypatch, orders, ai_up=True, down=()):
    posted = []

    def fake_get(url, **kw):
        if url.endswith("/healthz"):
            return Resp({}, 503 if any(d in url for d in down) else 200)
        if url.endswith("/api/transactions"):
            return Resp(orders)
        if url.endswith("/api/metrics/summary"):
            return Resp({"orders": len(orders)})
        raise AssertionError(url)

    def fake_post(url, json=None, **kw):
        if url.endswith("/explain-alert"):
            if not ai_up:
                raise ConnectionError("ai-service down")
            return Resp({"summary": f"explained {json['alert_type']}", "likely_cause": "x", "action": "y", "source": "claude"})
        if url.endswith("/api/alerts"):
            posted.append(json)
            return Resp({"id": len(posted)}, 201)
        raise AssertionError(url)

    monkeypatch.setattr(w.requests, "get", fake_get)
    monkeypatch.setattr(w.requests, "post", fake_post)
    state = w.State()
    w.check_once(REFERENCE, state)
    return posted, state


def attack_orders():
    recent = [order(i, "review", amt=5000) for i in range(300)]                   # all flagged, huge amounts
    earlier = [order(1000 + i, "review" if i < 50 else "approve") for i in range(500)]   # 10% flagged
    return recent + earlier


def test_cycle_raises_drift_and_flag_rate_alerts(monkeypatch):
    posted, _ = run_cycle(monkeypatch, attack_orders())
    assert sorted(p["type"] for p in posted) == ["drift", "flag_rate"]
    drift_alert = next(p for p in posted if p["type"] == "drift")
    assert drift_alert["severity"] == "critical"
    assert drift_alert["explanation"]["summary"] == "explained data drift"
    assert "psi" in drift_alert["metrics"]                                       # shape the dashboard already reads


def test_cycle_still_alerts_when_ai_service_is_down(monkeypatch):
    posted, _ = run_cycle(monkeypatch, attack_orders(), ai_up=False)
    assert posted and all(p["explanation"]["source"] == "rules" for p in posted)


def test_cycle_quiet_when_all_is_normal(monkeypatch):
    normal = [order(i) for i in range(800)]
    posted, _ = run_cycle(monkeypatch, normal)
    assert posted == []


def test_cycle_waits_for_enough_orders(monkeypatch):
    posted, _ = run_cycle(monkeypatch, [order(i, amt=5000) for i in range(10)])
    assert posted == []


def test_cycle_reports_service_down_after_two_cycles(monkeypatch):
    posted, state = run_cycle(monkeypatch, [], down=("8001",))
    assert posted == []                                                          # first failure: wait
    posted2 = []
    monkeypatch.setattr(w.requests, "post", lambda url, json=None, **kw: (posted2.append(json) or Resp({"summary": "s", "likely_cause": "c", "action": "a"}, 201)))
    w.check_once(REFERENCE, state)
    assert [p["type"] for p in posted2 if "type" in p] == ["system"]
