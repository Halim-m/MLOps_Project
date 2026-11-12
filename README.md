# Gas Sensor MLOps Pipeline

An MLOps pipeline that clusters gas sensor data with K-Means and DBSCAN (plus a GMM-based enhanced trainer), detects data drift on a simulated stream and triggers automatic retraining, all running on a local Kubernetes (Kind) cluster.

## Features

- Data loading for the [UCI Gas Sensor Array Drift dataset](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) (16 sensors x 8 features = 128 features, 6 gases), with windowing
- Training of K-Means and DBSCAN models (`src/training/trainer.py`) and an enhanced GMM trainer with optional PCA (`src/training/enhanced_trainer.py`)
- Experiment tracking and model registry with MLflow (PostgreSQL backend, MinIO as S3 artifact store)
- FastAPI inference service with prediction, drift, health, model info and reload endpoints
- Drift detection combining PSI, KS test and mean shift, with automatic retraining
- Stream simulator that replays the dataset against the inference service
- Monitoring with Prometheus and Grafana (dashboard included)
- Jenkins pipeline for lint, tests, image builds, training, model promotion and deployment

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    KUBERNETES CLUSTER (Kind)                    │
│                                                                 │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │
│  │ PostgreSQL  │  │   MinIO     │  │      Prometheus         │ │
│  │  (MLflow    │  │ (S3 Store)  │  │      + Grafana          │ │
│  │  Backend)   │  │             │  │                         │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘ │
│         │               │                     │                 │
│         └───────┬───────┘                     │                 │
│                 │                             │                 │
│         ┌───────▼───────┐                     │                 │
│         │  MLflow       │◄────────────────────┘                 │
│         │  Server       │                                       │
│         └───────────────┘                                       │
│                 │                                               │
│     ┌───────────┴───────────┐                                   │
│     │                       │                                   │
│  ┌──▼──────────┐    ┌──────▼──────┐                            │
│  │  Training   │    │  Inference  │◄───── Stream Simulator     │
│  │  Job        │    │  Service    │                            │
│  │ (K-Means/   │    │  (FastAPI)  │                            │
│  │  GMM)       │    │             │                            │
│  └─────────────┘    └─────────────┘                            │
└─────────────────────────────────────────────────────────────────┘
```

## Tech Stack

- Python, scikit-learn, NumPy, pandas, SciPy, FLAML, Optuna
- MLflow, MinIO, PostgreSQL
- FastAPI, Uvicorn, Prometheus client
- Docker, Kind, Kubernetes (Kustomize), Prometheus, Grafana, Jenkins

## Project Structure

```
MLOps_Project/
├── docker/          # Dockerfiles: base, training, inference, mlflow
├── kubernetes/      # Manifests: storage, mlflow, monitoring, inference, training, retraining, jenkins
├── jenkins/         # Jenkinsfile
├── requirements/    # base, training, inference, dev
├── scripts/         # Kind cluster setup and full-stack deploy
├── src/
│   ├── config/      # Pydantic settings
│   ├── data/        # Dataset loader, windowing, stream simulator
│   ├── models/      # K-Means, DBSCAN, model registry
│   ├── training/    # Trainer and enhanced (GMM) trainer
│   ├── inference/   # FastAPI service
│   ├── drift/       # Drift detector
│   ├── retraining/  # Automatic retraining
│   └── evaluation/  # Evaluation and plots
├── plots/           # Generated plots
└── Makefile
```

## Requirements

- Docker
- [Kind](https://kind.sigs.k8s.io/) and kubectl (for example `brew install kind kubectl`)
- Python 3.10+

## Setup

Run `make help` for all Makefile targets.

```bash
# 1. Create the Kind cluster
make cluster            # ./scripts/setup-kind-cluster.sh

# 2. Deploy secrets, config, storage, MLflow, monitoring and Jenkins
make deploy             # ./scripts/deploy-all.sh

# 3. Build the images and load them into Kind
make build              # build-inference + build-training

# 4. Deploy the inference service and run the first training job
make inference
make train

# 5. Local Python environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements/base.txt   # or: make setup (dev requirements)
```

### Local development

```bash
make dev           # uvicorn src.inference.app:app --reload --port 8000
make train-local   # python -m src.training.trainer --algorithms kmeans,dbscan
```

## Accessing the Services

```bash
kubectl port-forward svc/inference-service 8000:8000 -n gas-sensor-mlops &
kubectl port-forward svc/mlflow-server 5000:5000 -n gas-sensor-mlops &
kubectl port-forward svc/grafana 3000:3000 -n gas-sensor-mlops &
kubectl port-forward svc/prometheus 9090:9090 -n gas-sensor-mlops &
kubectl port-forward svc/minio 9001:9001 -n gas-sensor-mlops &
```

| Service | URL |
|---------|-----|
| Inference API | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| MinIO Console | http://localhost:9001 |

Local development credentials are defined in `kubernetes/base/secrets/secrets-template.yaml` and the deployment manifests under `kubernetes/`. Change them before using the stack anywhere other than a local cluster.

## Configuration

Settings are read by `src/config/settings.py` (Pydantic settings, also from a `.env` file; names are case-insensitive). Main variables:

- MLflow: `MLFLOW_TRACKING_URI`, `MLFLOW_S3_ENDPOINT_URL`, `MLFLOW_EXPERIMENT_NAME`
- MinIO: `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_BUCKET_RAW`, `MINIO_BUCKET_PROCESSED`, `MINIO_BUCKET_ARTIFACTS`, `MINIO_USE_SSL`
- S3 credentials: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`
- Model: `MODEL_NAME`, `MODEL_ALIAS` (`champion` / `challenger`)
- Windowing: `WINDOW_SIZE`, `SLIDE_SIZE`
- Drift: `DRIFT_THRESHOLD_HIGH`, `DRIFT_THRESHOLD_MEDIUM`
- Inference: `INFERENCE_HOST`, `INFERENCE_PORT`

## Running the Stream Simulation

With the port forwards open:

```bash
source venv/bin/activate
PYTHONPATH=$PWD python3 -m src.data.stream_simulator --window-size 100 --slide-size 50 --delay 0.3
```

Other options: `--url`, `--no-retrain`, `--artificial-drift`, `--cooldown`.

During the simulation:
- drift scores are printed in the terminal;
- metrics can be followed live in Grafana;
- a high drift score triggers automatic retraining.

## Enhanced Training (GMM)

```bash
source venv/bin/activate
MLFLOW_TRACKING_URI=http://localhost:5000 \
MLFLOW_S3_ENDPOINT_URL=http://localhost:9000 \
AWS_ACCESS_KEY_ID=<minio-access-key> \
AWS_SECRET_ACCESS_KEY=<minio-secret-key> \
PYTHONPATH=$PWD python3 -m src.training.enhanced_trainer --pca-components 80 --register --promote
```

Other options: `--no-pca`, `--scaler`.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Cluster prediction for 128-feature samples |
| `GET` | `/drift/status` | Current drift status |
| `POST` | `/drift/reference` | Set the drift reference data |
| `POST` | `/drift/reset` | Reset the drift detector |
| `GET` | `/health/live` | Liveness check |
| `GET` | `/health/ready` | Readiness check |
| `GET` | `/model/info` | Loaded model information |
| `POST` | `/reload` | Reload the model from MLflow |

```bash
curl http://localhost:8000/health/ready

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [[...128 values...]]}'

curl http://localhost:8000/model/info
```

## Drift Detection

Drift score = 0.4 x PSI + 0.4 x KS + 0.2 x mean shift

| Score | Level | Action |
|-------|-------|--------|
| > 0.7 | HIGH | Immediate retraining |
| > 0.5 | MEDIUM | Scheduled retraining |
| < 0.5 | LOW | Keep monitoring |

## Plots

```bash
source venv/bin/activate
PYTHONPATH=$PWD python3 -m src.evaluation.creative_plots
```

Plots are saved to `plots/`.

## Tests and CI

`make lint` runs Ruff and mypy; `make test` runs `pytest tests/unit/`. The `tests/` folder currently contains no test modules. The Jenkins pipeline (`jenkins/Jenkinsfile`) runs lint, unit tests, image builds, inference deployment, training, model promotion, model reload and a health check.
