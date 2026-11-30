"""ai-service: every Claude (Anthropic API) call goes through here.

POST /explain-order  {"score", "decision", "top_features"}                      -> {"reason", "source"}
POST /explain-alert  {"alert_type", "metrics", "drift", "details"(optional)}    -> {"summary", "likely_cause", "action", "source"}

Request and response shapes are unchanged from the first version (the API and monitor depend on them).

What this service guarantees:
  * Fraud decisions never depend on Claude. With no API key, an API error, a timeout or a bad
    reply, the caller gets a rule-based answer (source = "rules") instead of an error.
  * Cost control: only the fields Claude needs are sent, replies are cached, and every call has a
    token limit and a timeout.
  * A circuit breaker skips Claude for a short time after repeated failures, so orders are not
    slowed down while the Anthropic API is down.
  * Prompts live in versioned files in prompts/ (order_v1.txt, alert_v1.txt).
"""
import json
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from string import Template

from flask import Flask, jsonify, request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

app = Flask(__name__)

CALLS = Counter("athena_ai_calls_total", "Claude calls", ["kind", "result"])  # ok / fallback / error / circuit_open
CACHE = Counter("athena_ai_cache_total", "Explanation cache lookups", ["kind", "result"])  # hit / miss
CALL_SECONDS = Histogram("athena_ai_call_seconds", "Time spent in Claude calls", ["kind"],
                         buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 32))
TOKENS = Counter("athena_ai_tokens_total", "Claude tokens used", ["kind", "direction"])
CIRCUIT_OPEN = Gauge("athena_ai_circuit_open", "1 while Claude calls are paused after repeated failures")

FAST_MODEL = os.getenv("CLAUDE_FAST_MODEL", "claude-haiku-5-5")
SMART_MODEL = os.getenv("CLAUDE_SMART_MODEL", "claude-sonnet-5-5")
ORDER_TIMEOUT = float(os.getenv("CLAUDE_ORDER_TIMEOUT", 4))    # seconds; api waits 10 s for this service
ALERT_TIMEOUT = float(os.getenv("CLAUDE_ALERT_TIMEOUT", 20))   # monitor waits 30 s
ORDER_MAX_TOKENS = int(os.getenv("CLAUDE_ORDER_MAX_TOKENS", 80))
ALERT_MAX_TOKENS = int(os.getenv("CLAUDE_ALERT_MAX_TOKENS", 300))
CACHE_TTL = float(os.getenv("AI_CACHE_TTL", 600))              # seconds
CACHE_SIZE = int(os.getenv("AI_CACHE_SIZE", 512))
BREAKER_FAILURES = int(os.getenv("AI_BREAKER_FAILURES", 3))    # consecutive failures that open the circuit
BREAKER_PAUSE = float(os.getenv("AI_BREAKER_PAUSE", 30))       # seconds to skip Claude once it opens
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v1")
PROMPT_DIR = Path(__file__).parent / "prompts"

client = None
if os.getenv("ANTHROPIC_API_KEY"):
    import anthropic
    client = anthropic.Anthropic(max_retries=1)


def load_prompt(name: str) -> Template:
    return Template((PROMPT_DIR / f"{name}_{PROMPT_VERSION}.txt").read_text())


ORDER_PROMPT = load_prompt("order")
ALERT_PROMPT = load_prompt("alert")


# ---------------------------------------------------------------- cache and circuit breaker

class TTLCache:
    """Small thread-safe LRU cache with an expiry time. Each gunicorn worker has its own copy."""

    def __init__(self, size: int, ttl: float):
        self.size, self.ttl = size, ttl
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires, value = item
            if expires < time.monotonic():
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def put(self, key, value):
        with self._lock:
            self._data[key] = (time.monotonic() + self.ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self.size:
                self._data.popitem(last=False)

    def clear(self):
        with self._lock:
            self._data.clear()


cache = TTLCache(CACHE_SIZE, CACHE_TTL)


class Breaker:
    def __init__(self):
        self.failures = 0
        self.open_until = 0.0
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            ok = time.monotonic() >= self.open_until
        CIRCUIT_OPEN.set(0 if ok else 1)
        return ok

    def success(self):
        with self._lock:
            self.failures = 0
            self.open_until = 0.0
        CIRCUIT_OPEN.set(0)

    def failure(self):
        with self._lock:
            self.failures += 1
            if self.failures >= BREAKER_FAILURES:
                self.open_until = time.monotonic() + BREAKER_PAUSE
                self.failures = 0
        CIRCUIT_OPEN.set(0 if self.allow_unlocked() else 1)

    def allow_unlocked(self) -> bool:
        return time.monotonic() >= self.open_until


breaker = Breaker()


# ---------------------------------------------------------------- data minimisation

LONG_NUMBER = re.compile(r"\d{12,}")   # looks like a card or account number
MAX_TEXT = 40


def clean_value(v):
    """Keep numbers, booleans and short text only. Never forward anything that looks like a card number."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(v, 4) if isinstance(v, float) else v
    text = str(v)
    if LONG_NUMBER.search(text):
        return "[removed]"
    return text[:MAX_TEXT]


def clean_features(top) -> list[dict]:
    """Only the top 5 features, and only feature / value / impact."""
    out = []
    for f in (top or [])[:5]:
        if isinstance(f, dict) and f.get("feature"):
            out.append({"feature": clean_value(f["feature"]), "value": clean_value(f.get("value")),
                        "impact": clean_value(f.get("impact"))})
    return out


def clean_tree(obj, depth: int = 0):
    """Recursively clean metrics/drift/details dictionaries before they go into a prompt."""
    if depth > 3:
        return None
    if isinstance(obj, dict):
        return {str(k)[:MAX_TEXT]: clean_tree(v, depth + 1) for k, v in list(obj.items())[:40]}
    if isinstance(obj, (list, tuple)):
        return [clean_tree(v, depth + 1) for v in list(obj)[:20]]
    return clean_value(obj)


# ---------------------------------------------------------------- rule-based fallbacks

# Plain-English names for model features. Matched by prefix, first match wins.
FEATURE_WORDS = [
    ("TransactionAmt", "an unusual order amount"),
    ("card", "unusual details on the payment card"),
    ("addr", "an unusual billing address"),
    ("dist", "a long distance between billing and shipping"),
    ("emaildomain", "an unusual email address"),
    ("P_email", "an unusual email address"),
    ("R_email", "an unusual email address"),
    ("Device", "an unfamiliar device"),
    ("id_", "unusual device or browser details"),
    ("ProductCD", "the type of product ordered"),
    ("C", "unusual activity on this card"),
    ("D", "an unusual gap since earlier activity on this card"),
    ("M", "mismatched card or billing details"),
    ("V", "unusual patterns in the order data"),
]


def feature_phrase(name: str) -> str | None:
    name = str(name)
    for prefix, words in FEATURE_WORDS:
        if name.startswith(prefix):
            return words
    return None


def rule_based_reason(top: list[dict]) -> str:
    phrases = []
    for f in top:
        if f.get("impact") is not None and isinstance(f["impact"], (int, float)) and f["impact"] <= 0:
            continue  # only features that pushed the score up
        p = feature_phrase(f.get("feature", ""))
        if p and p not in phrases:
            phrases.append(p)
    if not phrases:
        return "Flagged by the fraud model."
    return "Flagged mainly because of " + " and ".join(phrases[:2]) + "."


def pct(x) -> str | None:
    return f"{x * 100:.1f}%" if isinstance(x, (int, float)) else None


def rule_based_alert(body: dict) -> dict:
    kind = str(body.get("alert_type") or "alert").lower()
    drift = body.get("drift") or {}
    details = body.get("details") or {}
    drifted = sorted((k for k, v in drift.items() if isinstance(v, (int, float)) and v > 0.2),
                     key=lambda k: -drift[k])

    if "flag" in kind:
        now, before = pct(details.get("flag_rate")), pct(details.get("baseline_flag_rate"))
        summary = (f"The share of orders flagged for review or blocked rose from {before} to {now}."
                   if now and before else "The share of flagged orders has risen sharply.")
        return {"summary": summary,
                "likely_cause": "A new fraud pattern, or a change in the kind of orders coming in.",
                "action": "Check the Review queue and mark orders as fraud or legit so Athena can measure accuracy."}
    if "quality" in kind or "accuracy" in kind:
        return {"summary": "The model is catching fewer frauds or making more wrong blocks than before.",
                "likely_cause": "Fraud tactics have changed since the model was trained.",
                "action": "Review recently labeled orders and consider retraining the model."}
    if "service" in kind or "system" in kind:
        down = details.get("services_down") or []
        names = ", ".join(str(s) for s in down) or "a service"
        return {"summary": f"Athena cannot reach {names}.",
                "likely_cause": "The service is restarting, overloaded or crashed.",
                "action": "Check that the pods are Running and read their logs."}
    if drifted:
        return {"summary": f"Incoming orders have changed: {', '.join(drifted[:5])} look different from the training data.",
                "likely_cause": "Incoming orders look different from the training data.",
                "action": "Review flagged orders and consider retraining."}
    return {"summary": f"{body.get('alert_type', 'Alert')}: changes detected in model metrics.",
            "likely_cause": "Incoming orders look different from the training data.",
            "action": "Review flagged orders and consider retraining."}


# ---------------------------------------------------------------- Claude calls

def ask(model: str, prompt: str, max_tokens: int, kind: str, timeout: float) -> str:
    start = time.perf_counter()
    try:
        msg = client.messages.create(model=model, max_tokens=max_tokens, timeout=timeout,
                                     messages=[{"role": "user", "content": prompt}])
    finally:
        CALL_SECONDS.labels(kind).observe(time.perf_counter() - start)
    usage = getattr(msg, "usage", None)
    if usage is not None:
        TOKENS.labels(kind, "input").inc(getattr(usage, "input_tokens", 0) or 0)
        TOKENS.labels(kind, "output").inc(getattr(usage, "output_tokens", 0) or 0)
    return msg.content[0].text.strip()


def parse_alert_json(text: str) -> dict:
    """Pull the JSON object out of the reply and check it has the three expected text fields."""
    data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    out = {}
    for key in ("summary", "likely_cause", "action"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing {key}")
        out[key] = value.strip()
    return out


def cache_key(*parts) -> str:
    return json.dumps(parts, sort_keys=True, default=str)


@app.post("/explain-order")
def explain_order():
    body = request.get_json(force=True)
    top = clean_features(body.get("top_features", []))
    fallback = rule_based_reason(top)
    if client is None:
        CALLS.labels("order", "fallback").inc()
        return jsonify({"reason": fallback, "source": "rules"})

    # Orders with the same decision and the same suspicious features get the same sentence.
    key = cache_key("order", PROMPT_VERSION, body.get("decision"),
                    [(f["feature"], isinstance(f["impact"], (int, float)) and f["impact"] > 0) for f in top])
    hit = cache.get(key)
    if hit is not None:
        CACHE.labels("order", "hit").inc()
        return jsonify({"reason": hit, "source": "claude", "cached": True})
    CACHE.labels("order", "miss").inc()

    if not breaker.allow():
        CALLS.labels("order", "circuit_open").inc()
        return jsonify({"reason": fallback, "source": "rules"})
    try:
        feats = "\n".join(f"- {f['feature']} = {f['value']} (impact {f['impact']})" for f in top)
        reason = ask(FAST_MODEL, ORDER_PROMPT.safe_substitute(score=body.get("score"), decision=body.get("decision"),
                                                               features=feats),
                     ORDER_MAX_TOKENS, "order", ORDER_TIMEOUT)
        if not reason:
            raise ValueError("empty reply")
        breaker.success()
        cache.put(key, reason)
        CALLS.labels("order", "ok").inc()
        return jsonify({"reason": reason, "source": "claude"})
    except Exception as exc:
        breaker.failure()
        CALLS.labels("order", "error").inc()
        return jsonify({"reason": fallback, "source": "rules", "error": str(exc)})


@app.post("/explain-alert")
def explain_alert():
    body = request.get_json(force=True)
    safe = {"alert_type": clean_value(body.get("alert_type")), "metrics": clean_tree(body.get("metrics", {})),
            "drift": clean_tree(body.get("drift", {})), "details": clean_tree(body.get("details", {}))}
    fallback = rule_based_alert({**body, **safe})
    if client is None:
        CALLS.labels("alert", "fallback").inc()
        return jsonify({**fallback, "source": "rules"})

    key = cache_key("alert", PROMPT_VERSION, safe)
    hit = cache.get(key)
    if hit is not None:
        CACHE.labels("alert", "hit").inc()
        return jsonify({**hit, "source": "claude", "cached": True})
    CACHE.labels("alert", "miss").inc()

    if not breaker.allow():
        CALLS.labels("alert", "circuit_open").inc()
        return jsonify({**fallback, "source": "rules"})
    try:
        text = ask(SMART_MODEL, ALERT_PROMPT.safe_substitute(
            alert_type=safe["alert_type"], metrics=json.dumps(safe["metrics"]),
            drift=json.dumps(safe["drift"]), details=json.dumps(safe["details"])),
            ALERT_MAX_TOKENS, "alert", ALERT_TIMEOUT)
        result = parse_alert_json(text)
        breaker.success()
        cache.put(key, result)
        CALLS.labels("alert", "ok").inc()
        return jsonify({**result, "source": "claude"})
    except Exception as exc:
        breaker.failure()
        CALLS.labels("alert", "error").inc()
        return jsonify({**fallback, "source": "rules", "error": str(exc)})


@app.get("/healthz")
def healthz():
    return {"status": "ok", "claude": client is not None, "prompt_version": PROMPT_VERSION}


@app.get("/metrics")
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8002)))