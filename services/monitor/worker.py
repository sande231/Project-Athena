"""monitor-worker: every CHECK_INTERVAL seconds, check that Athena is healthy, and raise an alert if not.

Four checks (see section 12 of the design document):

  system            athena-api, model-server or ai-service fails its /healthz check twice in a row
  data drift        PSI above PSI_ALERT (0.2) on any key feature, recent orders vs training data
  prediction drift  share of Review/Block orders is at least 2x the earlier share
  model quality     precision or recall on labeled orders drops by more than 10 points

Each finding is sent to ai-service for a plain-English explanation and posted to athena-api as an alert.
If ai-service is down the alert is still posted, with a built-in rule-based explanation.

The worker also serves Prometheus metrics (and a /healthz probe) on METRICS_PORT, which the
Grafana dashboard and alert rules in helm/athena/ use.
"""
import json
import os
import time
from dataclasses import dataclass, field

import requests
from prometheus_client import Counter, Gauge, start_http_server

import drift

API_URL = os.getenv("API_URL", "http://localhost:8000")
AI_URL = os.getenv("AI_URL", "http://localhost:8002")
MODEL_URL = os.getenv("MODEL_URL", "http://localhost:8001")
REFERENCE_PATH = os.getenv("REFERENCE_PATH", "ml/artifacts/reference_stats.json")
INTERVAL = int(os.getenv("CHECK_INTERVAL", 60))
WINDOW = int(os.getenv("WINDOW", 300))                    # number of recent orders to check
PSI_ALERT = float(os.getenv("PSI_ALERT", 0.2))
MIN_ORDERS = int(os.getenv("MIN_ORDERS", 50))             # fewer recent orders than this: wait
FETCH_LIMIT = 1000                                        # most the API returns in one call
BASELINE_MIN = int(os.getenv("BASELINE_MIN", 100))        # earlier orders needed to judge the flag rate
FLAG_RATE_FACTOR = float(os.getenv("FLAG_RATE_FACTOR", 2.0))
FLAG_RATE_MIN_RISE = float(os.getenv("FLAG_RATE_MIN_RISE", 0.05))   # ignore tiny absolute changes
QUALITY_DROP = float(os.getenv("QUALITY_DROP", 0.10))     # 10 points
MIN_LABELED = int(os.getenv("MIN_LABELED", 20))           # labeled orders needed in EACH half
COOLDOWN = int(os.getenv("ALERT_COOLDOWN", 15 * 60))      # do not repeat the same alert this soon
DOWN_AFTER = int(os.getenv("DOWN_AFTER", 2))              # failed health checks in a row
METRICS_PORT = int(os.getenv("METRICS_PORT", 9102))

SERVICES = {"athena-api": f"{API_URL}/healthz", "model-server": f"{MODEL_URL}/healthz", "ai-service": f"{AI_URL}/healthz"}

# ---------------------------------------------------------------- Prometheus metrics

PSI = Gauge("athena_monitor_psi", "Population Stability Index per feature (recent orders vs training)", ["feature"])
PSI_MAX = Gauge("athena_monitor_psi_max", "Highest PSI across features")
FLAG_RATE = Gauge("athena_monitor_flag_rate", "Share of recent orders flagged Review or Block")
FLAG_RATE_BASE = Gauge("athena_monitor_flag_rate_baseline", "Share of earlier orders flagged Review or Block")
QUALITY = Gauge("athena_monitor_quality", "Precision / recall on labeled orders", ["metric", "window"])
ORDERS_SEEN = Gauge("athena_monitor_orders_in_window", "Recent orders used in the last check")
SERVICE_UP = Gauge("athena_monitor_service_up", "1 if the service passed its last health check", ["service"])
CHECKS = Counter("athena_monitor_checks_total", "Monitor cycles", ["result"])   # ok / waiting / error
ALERTS = Counter("athena_monitor_alerts_total", "Alerts raised", ["type", "severity"])
LAST_CHECK = Gauge("athena_monitor_last_check_timestamp_seconds", "Unix time of the last finished cycle")


# ---------------------------------------------------------------- findings

@dataclass
class Finding:
    type: str                 # stored on the alert: drift / flag_rate / quality / system
    label: str                # human name sent to ai-service as alert_type
    severity: str             # warning / critical
    key: str                  # same key = same problem (used to avoid repeat alerts)
    metrics: dict = field(default_factory=dict)
    drift: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)


def is_flagged(order: dict) -> bool:
    return order.get("decision") in ("review", "block")


def flag_rate(orders: list[dict]) -> float | None:
    scored = [o for o in orders if o.get("decision")]
    return sum(is_flagged(o) for o in scored) / len(scored) if scored else None


def precision_recall(orders: list[dict]) -> tuple[float | None, float | None]:
    """Same definition as GET /api/metrics/summary: a 'block' is the positive prediction."""
    tp = sum(1 for o in orders if o["decision"] == "block" and o["label"] == "fraud")
    fp = sum(1 for o in orders if o["decision"] == "block" and o["label"] == "legit")
    fn = sum(1 for o in orders if o["decision"] != "block" and o["label"] == "fraud")
    return (tp / (tp + fp) if tp + fp else None, tp / (tp + fn) if tp + fn else None)


# ---------------------------------------------------------------- the checks (pure functions, no network)

def drift_scores(reference: dict, orders: list[dict]) -> dict:
    return {feat: round(drift.psi(ref, [(o.get("features") or {}).get(feat) for o in orders]), 3)
            for feat, ref in reference.items()}


def check_drift(scores: dict, summary: dict) -> Finding | None:
    drifted = {k: v for k, v in scores.items() if v > PSI_ALERT}
    if not drifted:
        return None
    severity = "critical" if max(drifted.values()) > 0.5 else "warning"
    return Finding("drift", "data drift", severity, ",".join(sorted(drifted)),
                   metrics={"psi": scores, "summary": summary}, drift=scores)


def check_flag_rate(recent: list[dict], earlier: list[dict]) -> Finding | None:
    if len(earlier) < BASELINE_MIN:
        return None
    now, before = flag_rate(recent), flag_rate(earlier)
    if now is None or before is None:
        return None
    if now >= FLAG_RATE_FACTOR * before and now - before >= FLAG_RATE_MIN_RISE:
        severity = "critical" if now >= 3 * before else "warning"
        return Finding("flag_rate", "flag rate", severity, "flag_rate",
                       metrics={"flag_rate": round(now, 4), "baseline_flag_rate": round(before, 4)},
                       details={"flag_rate": round(now, 4), "baseline_flag_rate": round(before, 4),
                                "recent_orders": len(recent), "earlier_orders": len(earlier)})
    return None


def split_labeled(orders: list[dict]) -> tuple[list[dict], list[dict]]:
    """Labeled orders (newest first) split into a recent half and an earlier half."""
    labeled = [o for o in orders if o.get("label") in ("fraud", "legit") and o.get("decision")]
    half = len(labeled) // 2
    return labeled[:half], labeled[half:]


def check_quality(orders: list[dict]) -> Finding | None:
    recent, earlier = split_labeled(orders)
    if len(recent) < MIN_LABELED or len(earlier) < MIN_LABELED:
        return None
    (p_now, r_now), (p_before, r_before) = precision_recall(recent), precision_recall(earlier)
    drops = {}
    if p_now is not None and p_before is not None and p_before - p_now > QUALITY_DROP:
        drops["precision"] = round(p_before - p_now, 3)
    if r_now is not None and r_before is not None and r_before - r_now > QUALITY_DROP:
        drops["recall"] = round(r_before - r_now, 3)
    if not drops:
        return None
    severity = "critical" if max(drops.values()) > 0.2 else "warning"
    snap = {"precision": p_now, "recall": r_now, "baseline_precision": p_before, "baseline_recall": r_before}
    return Finding("quality", "model quality", severity, ",".join(sorted(drops)),
                   metrics={k: None if v is None else round(v, 4) for k, v in snap.items()},
                   details={"drop_in_points": drops, "recent_labeled": len(recent), "earlier_labeled": len(earlier)})


def check_services(state: "State", results: dict[str, bool]) -> Finding | None:
    """results: service name -> passed its health check. Alerts after DOWN_AFTER failures in a row."""
    for name, ok in results.items():
        state.down[name] = 0 if ok else state.down.get(name, 0) + 1
        SERVICE_UP.labels(name).set(1 if ok else 0)
    down = sorted(n for n, c in state.down.items() if c >= DOWN_AFTER)
    if not down:
        return None
    return Finding("system", "service down", "critical", ",".join(down),
                   metrics={"services_down": down}, details={"services_down": down})


# ---------------------------------------------------------------- talking to the other services

@dataclass
class State:
    last_alert: dict = field(default_factory=dict)   # finding.type -> {"key", "severity", "at"}
    down: dict = field(default_factory=dict)         # service -> consecutive failed checks


def probe_services() -> dict[str, bool]:
    results = {}
    for name, url in SERVICES.items():
        try:
            results[name] = requests.get(url, timeout=3).status_code == 200
        except Exception:
            results[name] = False
    return results


def explain(f: Finding) -> dict:
    try:
        r = requests.post(f"{AI_URL}/explain-alert", timeout=30, json={
            "alert_type": f.label, "metrics": f.metrics, "drift": f.drift, "details": f.details})
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        print("ai-service unavailable, using built-in explanation:", exc)
        return {"summary": f"{f.label.capitalize()} alert ({f.severity}).",
                "likely_cause": "Incoming orders look different from the training data, or a service is unhealthy.",
                "action": "Check the Engineer dashboard and review flagged orders.", "source": "rules"}


def should_send(f: Finding, state: State, now: float) -> bool:
    prev = state.last_alert.get(f.type)
    if not prev or prev["key"] != f.key:
        return True
    if f.severity == "critical" and prev["severity"] != "critical":
        return True                                  # escalation is always sent
    return now - prev["at"] >= COOLDOWN


def send_alert(f: Finding, state: State) -> None:
    now = time.time()
    if not should_send(f, state, now):
        return
    explanation = explain(f)
    r = requests.post(f"{API_URL}/api/alerts", timeout=10, json={
        "type": f.type, "severity": f.severity, "metrics": f.metrics, "explanation": explanation})
    r.raise_for_status()
    state.last_alert[f.type] = {"key": f.key, "severity": f.severity, "at": now}
    ALERTS.labels(f.type, f.severity).inc()
    print("ALERT:", f.type, f.severity, json.dumps(explanation))


def update_gauges(scores: dict, recent: list[dict], earlier: list[dict]) -> None:
    for feat, v in scores.items():
        PSI.labels(feat).set(v)
    if scores:
        PSI_MAX.set(max(scores.values()))
    ORDERS_SEEN.set(len(recent))
    now, before = flag_rate(recent), flag_rate(earlier)
    if now is not None:
        FLAG_RATE.set(now)
    if before is not None:
        FLAG_RATE_BASE.set(before)
    r_lab, e_lab = split_labeled(recent + earlier)
    for window, group in (("recent", r_lab), ("earlier", e_lab)):
        for metric, value in zip(("precision", "recall"), precision_recall(group)):
            if value is not None:
                QUALITY.labels(metric, window).set(value)


def check_once(reference: dict | None, state: State) -> None:
    findings: list[Finding] = []

    # 1. system health: runs even when the API is down
    findings.append(check_services(state, probe_services()))

    # 2. everything else needs recent orders from the API
    try:
        orders = requests.get(f"{API_URL}/api/transactions", params={"limit": FETCH_LIMIT}, timeout=10).json()
    except Exception as exc:
        orders = None
        print("could not read orders:", exc)

    if orders is not None:
        recent, earlier = orders[:WINDOW], orders[WINDOW:]
        if len(recent) < MIN_ORDERS:
            print(f"only {len(recent)} orders, waiting")
            CHECKS.labels("waiting").inc()
        else:
            try:
                summary = requests.get(f"{API_URL}/api/metrics/summary", timeout=10).json()
            except Exception:
                summary = {}
            scores = drift_scores(reference, recent) if reference else {}
            if scores:
                print("psi:", scores)
            update_gauges(scores, recent, earlier)
            findings += [check_drift(scores, summary), check_flag_rate(recent, earlier), check_quality(orders)]
            CHECKS.labels("ok").inc()

    for f in filter(None, findings):
        try:
            send_alert(f, state)
        except Exception as exc:
            print(f"could not send {f.type} alert:", exc)
    LAST_CHECK.set(time.time())


def load_reference() -> dict | None:
    if not os.path.exists(REFERENCE_PATH):
        return None
    with open(REFERENCE_PATH) as fh:
        return json.load(fh)


def main():
    start_http_server(METRICS_PORT)      # /metrics for Prometheus; any other path (e.g. /healthz) also answers 200
    state, reference = State(), None
    while True:
        if reference is None:
            reference = load_reference()
            if reference is None:
                print(f"waiting for {REFERENCE_PATH} (run ml/train.py first); drift check is off until then")
        try:
            check_once(reference, state)
        except Exception as exc:
            CHECKS.labels("error").inc()
            print("check failed:", exc)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
