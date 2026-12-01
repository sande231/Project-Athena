"""Minimal Kubernetes client for the retrain feature.

Talks to the Kubernetes REST API with the pod's own service account token, so the api
image needs no extra libraries. The api's Role (set up in the Helm chart) only allows:
create/get Jobs, and patch the model-server and monitor Deployments.

Outside Kubernetes (docker compose, local runs, tests) `available()` returns False and the
api falls back to its old "accepted" answer.
"""
import os
from datetime import datetime, timezone
from pathlib import Path

import requests

SA_DIR = Path(os.getenv("K8S_SA_DIR", "/var/run/secrets/kubernetes.io/serviceaccount"))

# Job settings, set by the Helm chart (values.yaml -> services.api.env)
TRAINER_IMAGE = os.getenv("TRAINER_IMAGE", "athena-trainer:local")
TRAINER_PULL_POLICY = os.getenv("TRAINER_PULL_POLICY", "IfNotPresent")
TRAIN_SAMPLE = os.getenv("TRAIN_SAMPLE", "100000")
ARTIFACTS_HOST_PATH = os.getenv("ARTIFACTS_HOST_PATH", "/athena-artifacts")
DATA_HOST_PATH = os.getenv("DATA_HOST_PATH", "/athena-data")
JOB_TTL_SECONDS = int(os.getenv("RETRAIN_JOB_TTL", "3600"))
RESTART_DEPLOYMENTS = [d for d in os.getenv("RETRAIN_RESTART", "model-server,monitor").split(",") if d]


class K8sError(Exception):
    pass


class NotFound(K8sError):
    pass


def available() -> bool:
    return bool(os.getenv("KUBERNETES_SERVICE_HOST")) and (SA_DIR / "token").exists()


def _base() -> str:
    return f"https://{os.environ['KUBERNETES_SERVICE_HOST']}:{os.getenv('KUBERNETES_SERVICE_PORT', '443')}"


def _namespace() -> str:
    return (SA_DIR / "namespace").read_text().strip()


def _call(method: str, path: str, json=None, content_type="application/json") -> dict:
    headers = {"Authorization": f"Bearer {(SA_DIR / 'token').read_text().strip()}",
               "Content-Type": content_type}
    try:
        r = requests.request(method, _base() + path, json=json, headers=headers,
                             verify=str(SA_DIR / "ca.crt"), timeout=10)
    except requests.RequestException as e:
        raise K8sError(f"Kubernetes API unreachable: {e}") from e
    if r.status_code == 404:
        raise NotFound(f"{path} not found")
    if r.status_code >= 400:
        raise K8sError(f"Kubernetes API answered {r.status_code}: {r.text[:200]}")
    return r.json()


def job_spec(name: str) -> dict:
    """The retraining Job: runs the trainer image once, writing new artifacts."""
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "labels": {"app": "trainer", "part-of": "athena"}},
        "spec": {
            "backoffLimit": 0,                       # a failed run is reported, not retried
            "ttlSecondsAfterFinished": JOB_TTL_SECONDS,
            "template": {
                "metadata": {"labels": {"app": "trainer", "part-of": "athena"}},
                "spec": {
                    "restartPolicy": "Never",
                    "automountServiceAccountToken": False,
                    "containers": [{
                        "name": "trainer",
                        "image": TRAINER_IMAGE,
                        "imagePullPolicy": TRAINER_PULL_POLICY,
                        "env": [{"name": "TRAIN_SAMPLE", "value": str(TRAIN_SAMPLE)}],
                        "volumeMounts": [{"name": "artifacts", "mountPath": "/artifacts"},
                                         {"name": "data", "mountPath": "/data", "readOnly": True}],
                    }],
                    "volumes": [
                        {"name": "artifacts", "hostPath": {"path": ARTIFACTS_HOST_PATH, "type": "Directory"}},
                        {"name": "data", "hostPath": {"path": DATA_HOST_PATH, "type": "Directory"}},
                    ],
                },
            },
        },
    }


def create_job(name: str) -> None:
    _call("POST", f"/apis/batch/v1/namespaces/{_namespace()}/jobs", json=job_spec(name))


def job_status(name: str) -> str:
    """'running', 'succeeded' or 'failed'."""
    status = _call("GET", f"/apis/batch/v1/namespaces/{_namespace()}/jobs/{name}").get("status", {})
    if status.get("succeeded"):
        return "succeeded"
    if status.get("failed"):
        return "failed"
    return "running"


def rollout_restart(deployment: str) -> None:
    """Same as `kubectl rollout restart`: new pods load the new model, old ones finish their requests."""
    stamp = datetime.now(timezone.utc).isoformat()
    patch = {"spec": {"template": {"metadata": {"annotations": {"kubectl.kubernetes.io/restartedAt": stamp}}}}}
    _call("PATCH", f"/apis/apps/v1/namespaces/{_namespace()}/deployments/{deployment}",
          json=patch, content_type="application/strategic-merge-patch+json")
