"""ai-service tests. Run from the repo root:  pytest -q
Claude is faked (no API key or network needed)."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_ai_service():
    # tests/test_api.py already has a module called "app" (the API), so load this one under its own name
    if "athena_ai_service" in sys.modules:
        return sys.modules["athena_ai_service"]
    spec = importlib.util.spec_from_file_location("athena_ai_service", ROOT / "services" / "ai_service" / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["athena_ai_service"] = module
    spec.loader.exec_module(module)
    return module


ai = load_ai_service()

TOP = [{"feature": "TransactionAmt", "value": 849.99, "impact": 1.2},
       {"feature": "C1", "value": 14, "impact": 0.8},
       {"feature": "P_emaildomain", "value": "fastmail-x.biz", "impact": 0.4},
       {"feature": "card1", "value": 1234, "impact": -0.3}]
ORDER = {"score": 0.86, "decision": "block", "top_features": TOP}


class FakeClaude:
    """Stands in for anthropic.Anthropic()."""

    def __init__(self, reply="Unusual order amount and activity on this card.", fail=False):
        self.reply, self.fail, self.prompts = reply, fail, []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kw):
        self.prompts.append(kw["messages"][0]["content"])
        self.last_kwargs = kw
        if self.fail:
            raise RuntimeError("anthropic is down")
        return SimpleNamespace(content=[SimpleNamespace(text=self.reply)],
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))


@pytest.fixture()
def http():
    ai.cache.clear()
    ai.breaker.failures, ai.breaker.open_until = 0, 0.0
    ai.client = None
    yield ai.app.test_client()
    ai.client = None


def test_health(http):
    r = http.get("/healthz").get_json()
    assert r["status"] == "ok" and r["claude"] is False and r["prompt_version"] == "v1"


def test_prompts_load_from_versioned_files():
    assert "$features" in ai.ORDER_PROMPT.template
    assert "$alert_type" in ai.ALERT_PROMPT.template


def test_order_without_key_uses_plain_english_rules(http):
    r = http.post("/explain-order", json=ORDER).get_json()
    assert r["source"] == "rules"
    assert "order amount" in r["reason"] and "activity on this card" in r["reason"]
    assert "C1" not in r["reason"] and "TransactionAmt" not in r["reason"]


def test_order_rules_ignore_features_that_lower_the_score(http):
    r = http.post("/explain-order", json={"score": 0.5, "decision": "review",
                                          "top_features": [{"feature": "card1", "value": 1, "impact": -2}]}).get_json()
    assert r["reason"] == "Flagged by the fraud model."


def test_order_without_features(http):
    assert http.post("/explain-order", json={"score": 0.5, "decision": "review"}).get_json()["reason"] == "Flagged by the fraud model."


def test_order_with_claude_and_cache(http):
    ai.client = FakeClaude()
    first = http.post("/explain-order", json=ORDER).get_json()
    second = http.post("/explain-order", json=ORDER).get_json()
    assert first["source"] == "claude" and first["reason"].startswith("Unusual order amount")
    assert second.get("cached") is True
    assert len(ai.client.prompts) == 1                       # second answer came from the cache
    assert ai.client.last_kwargs["model"] == ai.FAST_MODEL
    assert ai.client.last_kwargs["max_tokens"] == ai.ORDER_MAX_TOKENS
    assert ai.client.last_kwargs["timeout"] == ai.ORDER_TIMEOUT


def test_only_needed_fields_reach_claude(http):
    ai.client = FakeClaude()
    many = [{"feature": f"V{i}", "value": i, "impact": 1.0, "secret": "x"} for i in range(9)]
    many[0]["value"] = "4111111111111111"                      # looks like a card number
    http.post("/explain-order", json={"score": 0.9, "decision": "block", "top_features": many})
    prompt = ai.client.prompts[0]
    assert "4111111111111111" not in prompt and "[removed]" in prompt
    assert "secret" not in prompt
    assert prompt.count("\n- ") == 5                            # only the top 5 features


def test_order_claude_error_falls_back(http):
    ai.client = FakeClaude(fail=True)
    r = http.post("/explain-order", json=ORDER).get_json()
    assert r["source"] == "rules" and "anthropic is down" in r["error"]


def test_circuit_breaker_pauses_claude_after_repeated_failures(http):
    ai.client = FakeClaude(fail=True)
    for i in range(ai.BREAKER_FAILURES):
        http.post("/explain-order", json={**ORDER, "decision": f"d{i}"})   # different keys: no cache hits
    calls = len(ai.client.prompts)
    r = http.post("/explain-order", json={**ORDER, "decision": "later"}).get_json()
    assert r["source"] == "rules" and len(ai.client.prompts) == calls     # Claude was not called again


def test_alert_without_key(http):
    r = http.post("/explain-alert", json={"alert_type": "data drift", "metrics": {},
                                          "drift": {"TransactionAmt": 0.6, "C1": 0.05}}).get_json()
    assert r["source"] == "rules" and "TransactionAmt" in r["summary"] and "C1" not in r["summary"]
    assert set(r) >= {"summary", "likely_cause", "action"}


def test_alert_rule_text_per_type(http):
    flag = http.post("/explain-alert", json={"alert_type": "flag rate",
                                             "details": {"flag_rate": 0.31, "baseline_flag_rate": 0.12}}).get_json()
    assert "12.0%" in flag["summary"] and "31.0%" in flag["summary"]
    quality = http.post("/explain-alert", json={"alert_type": "model quality"}).get_json()
    assert "retrain" in quality["action"].lower()
    down = http.post("/explain-alert", json={"alert_type": "service down",
                                             "details": {"services_down": ["model-server"]}}).get_json()
    assert "model-server" in down["summary"]


def test_alert_with_claude_parses_fenced_json(http):
    reply = '```json\n{"summary": "Amounts rose.", "likely_cause": "New attack.", "action": "Review orders."}\n```'
    ai.client = FakeClaude(reply=reply)
    r = http.post("/explain-alert", json={"alert_type": "data drift", "metrics": {"flag_rate": 0.2},
                                          "drift": {"TransactionAmt": 0.6}}).get_json()
    assert r == {"summary": "Amounts rose.", "likely_cause": "New attack.", "action": "Review orders.", "source": "claude"}
    assert ai.client.last_kwargs["model"] == ai.SMART_MODEL
    prompt = ai.client.prompts[0]
    assert json.dumps({"TransactionAmt": 0.6}) in prompt


def test_alert_bad_json_or_missing_field_falls_back(http):
    for reply in ("I cannot do that", '{"summary": "only one field"}'):
        ai.client = FakeClaude(reply=reply)
        ai.cache.clear()
        r = http.post("/explain-alert", json={"alert_type": "data drift", "drift": {"C1": 0.9}}).get_json()
        assert r["source"] == "rules" and r["summary"] and "error" in r


def test_metrics_endpoint(http):
    r = http.get("/metrics")
    assert r.status_code == 200 and b"athena_ai_calls_total" in r.data
