# Project Athena

[![CI](https://github.com/sande231/Project-Athena/actions/workflows/ci.yml/badge.svg)](https://github.com/sande231/Project-Athena/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Kubernetes](https://img.shields.io/badge/deploy-Kubernetes%20%7C%20Helm-326ce5)

**Athena keeps fraud-detection models accurate, healthy and explainable after they go live.**

Online stores lose billions to payment fraud every year, and the models that fight it quietly get worse as fraudsters change tactics. Athena scores every order, watches for those changes (data drift), and uses Claude (Anthropic API) to explain decisions and alerts in plain English, so a store owner without an ML team can still trust and act on the results.

Fall 2026 final project, Morgan State University. Full design document: [`docs/Project_Athena_Documentation.pdf`](docs/Project_Athena_Documentation.pdf).

---

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Kubernetes deployment](#kubernetes-deployment)
- [Fraud model results](#fraud-model-results)
- [Observability and resilience](#observability-and-resilience)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [CI/CD](#cicd)
- [Testing](#testing)
- [Team](#team)
- [Project status](#project-status)
- [Dataset](#dataset)

---

## Features

| Feature | What it does |
| --- | --- |
| **Real-time fraud scoring** | Every order gets a fraud score from 0 to 1 and a decision: **Approve** (< 0.3), **Review** (0.3–0.7) or **Block** (> 0.7). |
| **Plain-English reasons** | Flagged orders get a one-sentence explanation written by Claude from the model's top contributing features. |
| **Drift detection** | A monitor compares live orders with the training data (Population Stability Index) and raises an alert when patterns shift. |
| **AI alert explanations** | Each alert includes a summary, likely cause and suggested action. |
| **Works without AI** | With no API key, Athena falls back to rule-based explanations. Fraud decisions never depend on Claude. |
| **Two dashboards** | An Owner View for non-technical store owners and an Engineer dashboard for model health. |
| **Analyst feedback** | Reviewers mark flagged orders as fraud or legit, giving labeled data for precision, recall and retraining. |
| **Autoscaling and self-healing** | The model server scales from 2 to 6 pods under load, and a failed pod is replaced without losing orders. |

---

## Architecture

```mermaid
flowchart LR
    subgraph Users
        Owner[Store owner]
        Analyst[Fraud analyst]
        Engineer[ML engineer]
    end

    Store[Demo store / store plugin] -->|orders| API

    Owner --> Web
    Analyst --> Web
    Engineer --> Web

    subgraph Cluster["Kubernetes cluster (Helm)"]
        Web["athena-web<br/>Owner View · Engineer dashboard"] -->|/api proxy| API
        API["athena-api<br/>Flask REST API"] -->|score| Model["model-server<br/>LightGBM · HPA 2–6"]
        API -->|explain| AI["ai-service<br/>Claude + fallback"]
        API --> DB[(PostgreSQL)]
        Monitor["monitor-worker<br/>PSI drift checks"] -->|recent orders| API
        Monitor -->|explain alert| AI
        Monitor -->|create alert| API
        Prom[Prometheus] -.->|scrape /metrics| API
        Prom -.-> Model
        Prom -.-> AI
        Grafana[Grafana] --> Prom
    end

    AI -->|optional| Claude[(Anthropic API)]
```

### Life of one order

```mermaid
sequenceDiagram
    participant S as Store
    participant A as athena-api
    participant M as model-server
    participant C as ai-service
    participant D as PostgreSQL

    S->>A: POST /api/transactions
    A->>M: POST /predict
    M-->>A: score + top features
    alt score ≥ 0.3 (Review or Block)
        A->>C: POST /explain-order
        C-->>A: one-line reason
    end
    A->>D: save order, score, decision, reason
    A-->>S: decision + reason (typically well under a second)
```

### In the background

- **monitor-worker** checks the latest orders every 30–60 seconds. If a key feature drifts (PSI > 0.2), it asks ai-service to explain the change and posts an alert.
- **Prometheus** scrapes `/metrics` from api, model-server and ai-service; **Grafana** visualizes them.
- **GitHub Actions** tests every pull request and publishes images to GitHub Container Registry on merge.

---

## Tech stack

| Layer | Technologies |
| --- | --- |
| Machine learning | pandas, NumPy, scikit-learn, LightGBM, Optuna, joblib |
| Backend | Python 3.11, Flask, Gunicorn, SQLAlchemy, PostgreSQL |
| AI | Anthropic API (Claude), official Python SDK |
| Frontend | HTML, CSS, JavaScript, Plotly.js |
| Containers | Docker, Docker Compose |
| Orchestration | Kubernetes (kind), Helm, Horizontal Pod Autoscaler, metrics-server |
| Observability | Prometheus, Grafana (kube-prometheus-stack), prometheus_client |
| CI/CD | GitHub Actions, GitHub Container Registry |
| Testing | pytest, custom load tester |

---

## Repository layout

```text
Project-Athena/
├── ml/                     # Training pipeline
│   ├── train.py            # LightGBM + logistic baseline, optional Optuna tuning
│   ├── features.py         # Feature engineering shared by training and serving
│   ├── drift.py            # Population Stability Index (PSI)
│   ├── models/             # Pre-trained model, committed so you can skip training
│   └── data/               # Dataset goes here (not committed)
├── notebooks/              # Data exploration and decision-cutoff analysis
├── services/
│   ├── api/                # REST API + database models
│   ├── model_server/       # Loads the model, returns scores + top features
│   ├── ai_service/         # All Claude calls, with rule-based fallback
│   ├── monitor/            # Drift and flag-rate checks, creates alerts
│   └── web/                # Owner View, Engineer dashboard, demo store
├── helm/athena/            # Helm chart (deployments, HPA, Postgres, ServiceMonitor)
├── k8s/                    # kind cluster config template
├── scripts/
│   ├── k8s-up.sh           # One-command cluster setup
│   ├── load_test.py        # Autoscaling and pod-kill load tests
│   └── stream_transactions.py  # Replay orders / simulate a fraud attack
├── tests/                  # pytest suite (runs in CI)
├── docs/                   # Design document and demo runbook
├── docker-compose.yml      # Full local stack
└── .github/workflows/      # CI pipeline
```

---

## Getting started

### Prerequisites

- Python 3.11
- Docker Desktop
- A Kaggle account (for the dataset)
- Optional: an Anthropic API key

### 1. Clone and set up Python

```bash
git clone https://github.com/sande231/Project-Athena.git
cd Project-Athena
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r ml/requirements.txt
```

### 2. Get the model

The services load the model from `ml/artifacts/`. There are two ways to fill that folder.

**Option A: use the pre-trained model (no dataset, no training).** The repo includes a trained copy in [`ml/models/`](ml/models/):

```bash
mkdir -p ml/artifacts && cp ml/models/model.joblib ml/models/reference_stats.json ml/models/metrics.json ml/artifacts/
```

This is enough to run the app, the dashboards and drift monitoring. The one thing you can't do yet is replay the dataset with `scripts/stream_transactions.py` (step 5), because that needs `live_stream.csv`, which comes from the dataset.

**Option B: download the dataset and train it yourself.** You need this to replay orders, to retrain, or to run the notebooks.

1. Download the dataset into `ml/data/`. Step-by-step instructions, including setting up your Kaggle API token, are in [`ml/data/README.md`](ml/data/README.md).
2. Train:

   ```bash
   python ml/train.py --data ml/data --sample 0        # full dataset (a few minutes, several GB of RAM)
   python ml/train.py --data ml/data --sample 100000   # quick 100k-row run for testing
   # Optional hyperparameter tuning:
   python ml/train.py --data ml/data --sample 0 --tune --trials 20
   ```

This writes `ml/artifacts/`, which holds the model, drift reference statistics, validation metrics and a held-out "live" stream (`live_stream.csv`) for demos. Training is seeded (`random_state=42`), so `--sample 0` reproduces the committed model's results. After retraining, copy the new `model.joblib`, `reference_stats.json` and `metrics.json` into `ml/models/` and commit them, so the team gets the update.

If `ml/artifacts/` is empty, model-server runs a simple placeholder heuristic so the rest of the system still works.

**Notebooks:** `notebooks/data_exploration.ipynb` and `notebooks/cutoff_band_exploration.ipynb` walk through the dataset and the choice of decision cutoffs. To run them you need Option B's dataset, plus Jupyter (`pip install jupyter`).

### 3. (Optional) Add your Claude key

```bash
cp .env.example .env    # then set ANTHROPIC_API_KEY
```

Without a key, explanations use rule-based text.

### 4. Run the full stack

```bash
docker compose up --build
```

Open **http://localhost:8080**.


```bash
docker compose ps    # every service except monitor should show (healthy)
```

### 5. Send traffic and simulate an attack

```bash
pip install pandas requests
python scripts/stream_transactions.py --rate 5 --limit 500            # normal orders
python scripts/stream_transactions.py --rate 5 --limit 300 --attack   # new fraud pattern
```

Within a few minutes the monitor detects the drift and an explained alert appears on the Engineer dashboard.

---

## Kubernetes deployment

Requirements: Docker Desktop (8 GB+ memory), [kind](https://kind.sigs.k8s.io/), kubectl and **Helm 4** (the team standard; CI lints with Helm 3.16.4 as well).

```bash
# 1. Point the cluster at your local model files (this copy is gitignored)
cp k8s/kind-config.yaml k8s/kind-config.local.yaml
#    edit hostPath in kind-config.local.yaml to the absolute path of ml/artifacts (quote it if it has spaces)

# 2. Create the cluster and install everything
kind create cluster --name athena --config k8s/kind-config.local.yaml
export ANTHROPIC_API_KEY=sk-ant-...    # optional
./scripts/k8s-up.sh

# 3. Open the app (keep this terminal running)
kubectl port-forward svc/web 8081:8080
```

Then open **http://localhost:8081**. The Kubernetes demo uses local port 8081 so it never clashes with Docker Compose or anything else already on 8080.

`k8s-up.sh` builds and loads all images, installs kube-prometheus-stack **93.4.1** and metrics-server **v0.9.1** (pinned), creates the `athena-secrets` Secret, and installs the Athena chart.

**Chart highlights**

- api waits for PostgreSQL (`pg_isready` init container), so it starts with 0 restarts.
- model-server: HPA from 2 to 6 replicas at 70% CPU, 60-second scale-down window for demos, and a 5-second `preStop` delay for graceful shutdown.
- Liveness and readiness probes on every HTTP service (`/healthz`).
- A least-privilege ServiceAccount, and a ServiceMonitor so Prometheus scrapes Athena automatically.

To remove the cluster: `kind delete cluster --name athena`.

---

## Fraud model results

LightGBM trained on the full IEEE-CIS training set. The data is split by time: the first 70% for training, the next 10% for validation, and the last 20% held out as a "live" stream that the model never sees during training or tuning. Numbers come from [`ml/models/metrics.json`](ml/models/metrics.json) and [`notebooks/cutoff_band_exploration.ipynb`](notebooks/cutoff_band_exploration.ipynb).

| Metric | Validation | Live (later data) | Logistic baseline (validation) |
| --- | --- | --- | --- |
| ROC-AUC | **0.926** (target ≥ 0.90) | 0.897 | 0.791 |
| PR-AUC | 0.569 | 0.465 | – |
| Fraud caught (Review + Block) | 83.9% | 79.0% | – |
| Orders flagged (Review + Block) | 17.3% | 18.4% | – |
| Blocks that were real fraud (precision) | 50.5% | 38.8% | 15.0% |
| Good orders wrongly blocked | 2.1% | – | 8.3% |

Decision cutoffs are Approve below 0.3, Review from 0.3 to 0.7, and Block above 0.7.

- **Drift:** performance drops on the later "live" data. That's expected, because fraud patterns change over time, and it's the reason Athena monitors drift and supports retraining.
- **Cutoffs:** raising the Block cutoff (for example to about 0.83) makes blocks more accurate without missing extra fraud, at the cost of a larger review queue. The cutoffs are configurable through `THRESHOLD_REVIEW` and `THRESHOLD_BLOCK`; see the cutoff notebook for the full analysis.

---

## Observability and resilience

Measured on the local kind cluster on 2026-11-19 (10-CPU Mac, about 9.7 GB for Docker):

| Test | Result |
| --- | --- |
| **Autoscaling** (32 concurrent requests, 180 s) | 2 → 6 model-server pods in about 60 s; back to 2 about 100 s after load stopped |
| **Throughput** | 692,870 requests, **0 failed**; p95 latency fell from ~35 ms (2 pods) to ~14 ms (6 pods) |
| **Pod kill, before graceful shutdown** | 3 pod deletions: 799 orders ok, 1 failed |
| **Pod kill, after graceful shutdown** | 5 pod deletions: 1,300 orders ok, **0 failed** |
| **Startup** | api restarts reduced from 3 to 0 by waiting for PostgreSQL |

Reproduce these with [`scripts/load_test.py`](scripts/load_test.py); the full presentation sequence is in [`docs/demo-runbook.md`](docs/demo-runbook.md).

---

## API reference

All endpoints are served by `athena-api` (port 8000) and proxied by `athena-web` under `/api`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/transactions` | Score one order; returns score, decision, reason and latency |
| `GET` | `/api/transactions?decision=review&limit=50` | List recent orders, optionally by decision |
| `PATCH` | `/api/transactions/{id}/label` | Mark an order as fraud or legit (`{"is_fraud": true}`) |
| `GET` | `/api/metrics/summary` | Order counts, flag rate, average latency, precision and recall |
| `GET` | `/api/alerts` | Recent alerts with Claude explanations |
| `POST` | `/api/alerts` | Create an alert (used by monitor-worker) |
| `POST` | `/api/retrain` | Start a retraining Job on Kubernetes (202; 409 if one is already running). Outside Kubernetes it only returns `accepted` |
| `GET` | `/api/retrain` | The latest retraining run: `running`, `succeeded` or `failed`, and whether model-server and monitor were restarted |
| `GET` | `/api/retrain/{job}` | The same, for one run |
| `GET` | `/api/drift` | Drift score (PSI) per feature for the latest 300 orders vs the training data, with both distributions for charts. `status` is `ok`, `waiting` (fewer than 50 orders) or `no_reference` |
| `GET` | `/healthz` | Health check |
| `GET` | `/metrics` | Prometheus metrics |

**Example**

```bash
curl -X POST http://localhost:8000/api/transactions \
  -H "Content-Type: application/json" \
  -d '{"order_id": "A-1042", "transaction": {"TransactionAmt": 849.99, "P_emaildomain": "gmail.com", "DeviceType": "mobile"}}'
```

```json
{"id": 1, "score": 0.86, "decision": "block", "reason": "Unusually large amount for this card and a new device.", "latency_ms": 42.1}
```

*(Example output; actual values depend on the trained model.)*

---

## Configuration

| Variable | Service | Default | Purpose |
| --- | --- | --- | --- |
| `ANTHROPIC_API_KEY` | ai-service | *(empty)* | Enables Claude; empty means rule-based fallback |
| `CLAUDE_FAST_MODEL` / `CLAUDE_SMART_MODEL` | ai-service | `claude-haiku-5-5` / `claude-sonnet-5-5` | Models for order reasons / alert explanations |
| `DATABASE_URL` | api | `sqlite:///athena-dev.db` | Database connection |
| `MODEL_URL`, `AI_URL` | api, monitor | `http://localhost:8001`, `:8002` | Service addresses |
| `THRESHOLD_REVIEW`, `THRESHOLD_BLOCK` | api | `0.3`, `0.7` | Decision thresholds |
| `MODEL_PATH` | model-server | `ml/artifacts/model.joblib` | Trained model file |
| `REFERENCE_PATH` | monitor, api | `ml/artifacts/reference_stats.json` | Training distributions for drift checks and `GET /api/drift` |
| `CHECK_INTERVAL`, `WINDOW`, `PSI_ALERT` | monitor | `60`, `300`, `0.2` | Check frequency, orders per check, drift threshold |
| `WEB_PORT` | docker compose | `8080` | Host port for the web app |
| `TRAINER_IMAGE`, `TRAIN_SAMPLE` | api | `athena-trainer:local`, `100000` | Image and row count for retraining Jobs |
| `ARTIFACTS_HOST_PATH`, `DATA_HOST_PATH` | api | `/athena-artifacts`, `/athena-data` | Node folders the retraining Job mounts (artifacts writable, data read-only) |
| `DRIFT_WINDOW`, `PSI_ALERT`, `MIN_ORDERS` | api | `300`, `0.2`, `50` | Orders checked, drift threshold and minimum orders for `GET /api/drift` (same as the monitor) |
| `RETRAIN_RESTART` | api | `model-server,monitor` | Deployments restarted after a successful run |

---

## CI/CD

Every pull request and every push to `main` runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

1. **Test:** install dependencies (with pip caching), run `pytest`, and `helm lint` the chart with Helm 3.16.4.
2. **Images:** build all five service images in parallel.
3. **Publish:** on `main`, push images to `ghcr.io/sande231/athena-<service>`.

---

## Testing

```bash
source .venv/bin/activate
pip install -r services/api/requirements.txt -r ml/requirements.txt pytest
pytest -q
```

The suite covers health checks, approve/block decisions, analyst labels and metrics, alert storage, and PSI drift detection. External services are faked, so tests run without Docker or an API key.

---

## Team

| Name | Role | Area |
| --- | --- | --- |
| Isaac Rankin | ML engineer | `ml/` |
| Eian Capers | Backend developer | `services/api/` |
| Michael Orishagbemi | Frontend developer | `services/web/` |
| Sandeep Shah | DevOps engineer | Docker, Kubernetes, Helm, CI/CD |
| Aubrenesia Tomlinson | AI + monitoring engineer | `services/ai_service/`, `services/monitor/` |

Branch and pull request workflow: [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Project status

- [x] All services, Docker Compose stack and Helm chart
- [x] CI: tests, Helm lint, image builds and publishing
- [x] Kubernetes demo with autoscaling, self-healing and pinned monitoring stack
- [x] Load testing and demo runbook
- [x] Train on the full dataset and publish validation metrics
- [x] Grafana dashboard for Athena metrics
- [ ] Retrain button launches a real training job
- [ ] Final demo rehearsal and backup recording

---

## Dataset

[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (Vesta Corporation, via Kaggle): about 590,000 labeled e-commerce transactions, roughly 3.5% fraud. Used for coursework under the competition rules and not redistributed in this repository.
