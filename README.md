# CV Inference Service

[![CI](https://github.com/Raghunath2604/cv-inference-k8s/actions/workflows/ci.yml/badge.svg)](https://github.com/Raghunath2604/cv-inference-k8s/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=flat-square&logo=kubernetes&logoColor=white)](https://kubernetes.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

Containerized computer-vision inference microservice for classifying 64x64 shape images (`circle`, `square`, `triangle`, `star`) using a custom PyTorch `ShapeCNN`, FastAPI serving, Kubernetes autoscaling manifests, Prometheus/Grafana observability, and Locust/Java load testing.

![CV inference architecture](docs/cv-inference-architecture.svg)

## Features

- **Model & Shared Preprocessing (`src/model.py`):** Compact CNN trained from scratch (~94.69% validation accuracy in CI runs) with deterministic image preprocessing shared between training and serving.
- **Hardened Serving API (`src/api.py`):** FastAPI service exposing `/predict`, `/health`, and `/metrics` with optional `X-API-Key` authentication (`API_KEY`) and upload size enforcement (`MAX_UPLOAD_BYTES`, default `10 MiB`).
- **Kubernetes Production Manifests (`k8s/`):** Non-root `Deployment`, `Service`, `ServiceAccount`, `HorizontalPodAutoscaler`, `PodDisruptionBudget`, and `NetworkPolicy`.
- **Observability (`monitoring/`):** Prometheus scrape configuration and provisioned Grafana dashboard for request rate, error rate, and latency percentiles.
- **Load Testing (`loadtest/`):** Both Python (`locustfile.py`, `python_load_test.py`) and dependency-free Java (`loadtest/java/LoadTestClient.java`) load generators.

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Model & Training** | PyTorch (CPU wheel), Pillow |
| **API & Validation** | FastAPI, Uvicorn, Pydantic |
| **Container & Orchestration** | Docker (non-root), Docker Compose, Kubernetes (`HPA`, `PDB`, `NetworkPolicy`) |
| **Monitoring** | `prometheus-client`, Prometheus, Grafana |
| **Testing & QA** | Pytest, Ruff, Locust, Java HTTP/1.1 client, Trivy (CI) |

## Setup & Local Development

Install the CPU-only PyTorch wheel first so `pip` does not download multi-GB CUDA dependencies:

```bash
git clone https://github.com/Raghunath2604/cv-inference-k8s.git
cd cv-inference-k8s

python3.11 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1

pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
pip install -r requirements-dev.txt
```

Generate synthetic data, train the model, and start the API:

```bash
python src/generate_data.py
python -m src.train --epochs 20
uvicorn src.api:app --reload --port 8000
```

## Usage

### Single Inference Request

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@data/val/star/star_0000.png"
```

If `API_KEY` is set in the environment, pass `-H "X-API-Key: <your-key>"`.

### Docker Compose (API + Prometheus + Grafana)

```bash
export GRAFANA_ADMIN_PASSWORD="change-this-password"
export API_KEY="change-this-api-key"
docker compose up --build
```

- Inference API: `http://localhost:8000`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`

### Kubernetes Deployment

```bash
kubectl create secret generic cv-inference-api \
  --from-literal=api-key="$(openssl rand -hex 32)"

kubectl apply -f k8s/serviceaccount.yaml
kubectl apply -f k8s/pdb.yaml
kubectl apply -f k8s/networkpolicy.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml
kubectl rollout status deployment/cv-inference
```

### Load Testing & Verification

```bash
# Unit tests and linter
pytest tests/ -v
ruff check src/ tests/

# Locust load test against running API
locust -f loadtest/locustfile.py --host=http://localhost:8000
```

## License

MIT — see [LICENSE](LICENSE).
