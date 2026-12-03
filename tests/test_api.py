"""API tests. Run from the repo root:  pytest -q
Uses SQLite and fakes the model-server and ai-service, so no other service is needed."""
import importlib
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "api"))
sys.path.insert(0, str(ROOT / "ml"))


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(tempfile.mkdtemp(), "test.db")
app_module = importlib.import_module("app")


@pytest.fixture
def client(monkeypatch):
    # fresh empty tables for every test
    app_module.Base.metadata.drop_all(app_module.engine)
    app_module.Base.metadata.create_all(app_module.engine)

    def fake_post(url, json=None, timeout=None):
        if url.endswith("/predict"):
            amount = json["transaction"].get("TransactionAmt", 0)
            return FakeResponse({"score": 0.9 if amount > 500 else 0.05, "model_version": "test",
                                 "top_features": [{"feature": "TransactionAmt", "value": amount, "impact": 1.0}]})
        return FakeResponse({"reason": "Unusually large amount."})

    monkeypatch.setattr(app_module.requests, "post", fake_post)
    return app_module.app.test_client()


def test_health(client):
    assert client.get("/healthz").json["status"] == "ok"


def test_low_amount_is_approved(client):
    r = client.post("/api/transactions", json={"transaction": {"TransactionAmt": 20}}).json
    assert r["decision"] == "approve" and r["reason"] is None


def test_high_amount_is_blocked_with_reason(client):
    r = client.post("/api/transactions", json={"transaction": {"TransactionAmt": 900}}).json
    assert r["decision"] == "block"
    assert r["reason"] == "Unusually large amount."


def test_label_and_summary(client):
    tx_id = client.post("/api/transactions", json={"transaction": {"TransactionAmt": 900}}).json["id"]
    assert client.patch(f"/api/transactions/{tx_id}/label", json={"is_fraud": True}).status_code == 200
    s = client.get("/api/metrics/summary").json
    assert s["orders"] == 1 and s["blocked"] == 1 and s["precision"] == 1.0


def test_alerts_roundtrip(client):
    client.post("/api/alerts", json={"type": "drift", "metrics": {"psi": {"x": 0.4}},
                                     "explanation": {"summary": "Drift found."}})
    assert client.get("/api/alerts").json[0]["explanation"]["summary"] == "Drift found."


def test_psi_detects_shift():
    import drift
    ref = drift.numeric_reference(list(range(1000)))
    assert drift.psi(ref, list(range(1000))) < 0.05
    assert drift.psi(ref, [900] * 500) > 0.2


class FakeK8s:
    """Stands in for the Kubernetes API in the retrain tests."""

    def __init__(self, monkeypatch, available=True):
        self.jobs, self.restarts, self.fail_create, self.fail_restart = {}, [], False, False
        k = app_module.k8s
        monkeypatch.setattr(k, "available", lambda: available)
        monkeypatch.setattr(k, "create_job", self.create_job)
        monkeypatch.setattr(k, "job_status", self.job_status)
        monkeypatch.setattr(k, "rollout_restart", self.rollout_restart)

    def create_job(self, name):
        if self.fail_create:
            raise app_module.k8s.K8sError("forbidden")
        self.jobs[name] = "running"

    def job_status(self, name):
        if name not in self.jobs:
            raise app_module.k8s.NotFound(name)
        return self.jobs[name]

    def rollout_restart(self, deployment):
        if self.fail_restart:
            raise app_module.k8s.K8sError("forbidden")
        self.restarts.append(deployment)


def test_retrain_outside_kubernetes_keeps_old_answer(client, monkeypatch):
    FakeK8s(monkeypatch, available=False)
    r = client.post("/api/retrain")
    assert r.status_code == 202 and r.json["status"] == "accepted" and "ml/train.py" in r.json["note"]
    assert client.get("/api/retrain").json is None


def test_retrain_starts_job_and_blocks_a_second_run(client, monkeypatch):
    fake = FakeK8s(monkeypatch)
    r = client.post("/api/retrain")
    assert r.status_code == 202 and r.json["status"] == "started"
    job = r.json["job"]
    assert fake.jobs == {job: "running"}

    again = client.post("/api/retrain")
    assert again.status_code == 409 and job in again.json["error"]
    assert len(fake.jobs) == 1
    assert client.get(f"/api/retrain/{job}").json["status"] == "running"


def test_retrain_success_restarts_services_once(client, monkeypatch):
    fake = FakeK8s(monkeypatch)
    job = client.post("/api/retrain").json["job"]
    fake.jobs[job] = "succeeded"

    r = client.get("/api/retrain").json
    assert r["job"] == job and r["status"] == "succeeded" and r["restarted"] is True
    assert r["finished_at"] is not None
    assert fake.restarts == ["model-server", "monitor"]

    client.get(f"/api/retrain/{job}")                       # polling again must not restart again
    assert fake.restarts == ["model-server", "monitor"]


def test_retrain_restart_failure_is_retried_on_next_poll(client, monkeypatch):
    fake = FakeK8s(monkeypatch)
    job = client.post("/api/retrain").json["job"]
    fake.jobs[job], fake.fail_restart = "succeeded", True
    r = client.get(f"/api/retrain/{job}").json
    assert r["status"] == "succeeded" and r["restarted"] is False and "restarting services failed" in r["error"]

    fake.fail_restart = False
    r = client.get(f"/api/retrain/{job}").json
    assert r["restarted"] is True and r["error"] is None


def test_retrain_failed_job_allows_a_new_run(client, monkeypatch):
    fake = FakeK8s(monkeypatch)
    job = client.post("/api/retrain").json["job"]
    fake.jobs[job] = "failed"
    r = client.get(f"/api/retrain/{job}").json
    assert r["status"] == "failed" and "kubectl logs" in r["error"]
    assert fake.restarts == []

    fake.jobs.clear()
    monkeypatch.setattr(app_module, "datetime", type("D", (), {
        "now": staticmethod(lambda tz=None: __import__("datetime").datetime(2030, 1, 1, tzinfo=tz))}))
    assert client.post("/api/retrain").status_code == 202


def test_retrain_job_create_error(client, monkeypatch):
    fake = FakeK8s(monkeypatch)
    fake.fail_create = True
    r = client.post("/api/retrain")
    assert r.status_code == 503 and "forbidden" in r.json["error"]
    assert client.get("/api/retrain").json is None


def test_retrain_unknown_job(client, monkeypatch):
    FakeK8s(monkeypatch)
    assert client.get("/api/retrain/nope").status_code == 404


def test_job_spec_mounts():
    spec = app_module.k8s.job_spec("athena-retrain-x")
    pod = spec["spec"]["template"]["spec"]
    mounts = {m["name"]: m for m in pod["containers"][0]["volumeMounts"]}
    assert mounts["data"]["readOnly"] is True and not mounts["artifacts"].get("readOnly")
    assert spec["spec"]["backoffLimit"] == 0 and pod["restartPolicy"] == "Never"
    assert pod["automountServiceAccountToken"] is False


def test_k8s_client_requests(monkeypatch, tmp_path):
    k = app_module.k8s
    for f, v in {"token": "tok", "namespace": "default", "ca.crt": "x"}.items():
        (tmp_path / f).write_text(v)
    monkeypatch.setattr(k, "SA_DIR", tmp_path)
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    calls = []

    class Resp:
        def __init__(self, code, data):
            self.status_code, self._data, self.text = code, data, ""

        def json(self):
            return self._data

    def fake_request(method, url, json=None, headers=None, verify=None, timeout=None):
        calls.append((method, url, headers["Content-Type"], json))
        if url.endswith("/jobs/gone"):
            return Resp(404, {})
        if url.endswith("/jobs/done"):
            return Resp(200, {"status": {"succeeded": 1}})
        return Resp(200, {})

    monkeypatch.setattr(k.requests, "request", fake_request)
    assert k.available()
    assert k.job_status("done") == "succeeded"
    with pytest.raises(k.NotFound):
        k.job_status("gone")
    k.rollout_restart("model-server")
    method, url, ctype, body = calls[-1]
    assert method == "PATCH" and url == "https://10.0.0.1:443/apis/apps/v1/namespaces/default/deployments/model-server"
    assert ctype == "application/strategic-merge-patch+json"
    assert "kubectl.kubernetes.io/restartedAt" in body["spec"]["template"]["metadata"]["annotations"]


# ---------------------------------------------------------------- GET /api/drift

def drift_reference(tmp_path, monkeypatch, min_orders=5):
    """Writes a reference_stats.json built by ml/drift.py, the same way ml/train.py does."""
    import json
    import random
    import drift
    rng = random.Random(0)
    amounts = [rng.uniform(1, 300) for _ in range(2000)]
    devices = ["desktop"] * 300 + ["mobile"] * 200 + [None] * 1500
    ref = {"TransactionAmt": drift.numeric_reference(amounts), "DeviceType": drift.categorical_reference(devices)}
    path = tmp_path / "reference_stats.json"
    path.write_text(json.dumps(ref))
    monkeypatch.setattr(app_module, "REFERENCE", app_module.drift_report.ReferenceCache(str(path)))
    monkeypatch.setattr(app_module, "MIN_ORDERS", min_orders)
    return ref


def send_orders(client, rows):
    for row in rows:
        client.post("/api/transactions", json={"transaction": row})


def test_drift_without_reference(client, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "REFERENCE", app_module.drift_report.ReferenceCache(str(tmp_path / "missing.json")))
    r = client.get("/api/drift").json
    assert r["status"] == "no_reference" and r["features"] == [] and r["threshold"] == 0.2


def test_drift_waits_for_enough_orders(client, monkeypatch, tmp_path):
    drift_reference(tmp_path, monkeypatch, min_orders=10)
    send_orders(client, [{"TransactionAmt": 50}] * 3)
    r = client.get("/api/drift").json
    assert r["status"] == "waiting" and r["window_orders"] == 3 and r["features"] == []


def test_drift_stable_vs_shifted(client, monkeypatch, tmp_path):
    import random
    drift_reference(tmp_path, monkeypatch)
    rng = random.Random(1)
    send_orders(client, [{"TransactionAmt": rng.uniform(1, 300),
                          "DeviceType": rng.choice(["desktop"] * 3 + ["mobile"] * 2 + [None] * 15)}
                         for _ in range(200)])
    r = client.get("/api/drift").json
    assert r["status"] == "ok" and r["drifted"] == []
    assert all(not f["drift"] for f in r["features"])

    # A burst of big mobile orders (newest first in the window) should drift both features.
    monkeypatch.setattr(app_module, "DRIFT_WINDOW", 60)
    send_orders(client, [{"TransactionAmt": 299, "DeviceType": "mobile"}] * 60)
    r = client.get("/api/drift").json
    assert set(r["drifted"]) == {"TransactionAmt", "DeviceType"} and r["window_orders"] == 60
    amt = next(f for f in r["features"] if f["feature"] == "TransactionAmt")
    assert amt["reference"]["labels"] == amt["current"]["labels"]
    assert amt["current"]["labels"][-1].endswith("+") and amt["current"]["labels"][0].startswith("$")
    assert abs(sum(amt["current"]["shares"]) - 1) < 0.01


def test_drift_matches_monitor_psi():
    """The API's plain-Python PSI must give the same score as ml/drift.py, which monitor-worker uses."""
    import random
    import drift
    import drift_report
    rng = random.Random(2)
    num_ref = drift.numeric_reference([rng.gauss(100, 30) for _ in range(3000)])
    cat_ref = drift.categorical_reference([rng.choice("abcde") for _ in range(3000)])
    for values in ([rng.gauss(100, 30) for _ in range(300)], [rng.gauss(160, 10) for _ in range(300)],
                   [-50, 0, 99.5, 10_000, None, float("nan")]):
        mine = drift_report.feature_report("x", num_ref, values, 0.2)["psi"]
        assert abs(mine - round(drift.psi(num_ref, values), 3)) <= 0.001
    for values in (list("abcde") * 40, list("aaaaz") * 40 + [None]):
        mine = drift_report.feature_report("y", cat_ref, values, 0.2)["psi"]
        assert abs(mine - round(drift.psi(cat_ref, values), 3)) <= 0.001
