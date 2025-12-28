.PHONY: help setup cluster deploy build train test clean

# Default target
help:
	@echo "Gas Sensor MLOps Pipeline - Available Commands"
	@echo "=============================================="
	@echo ""
	@echo "Setup:"
	@echo "  make setup          - Install Python dependencies"
	@echo "  make cluster        - Create Kind cluster"
	@echo "  make deploy         - Deploy all services to K8s"
	@echo ""
	@echo "Build:"
	@echo "  make build          - Build all Docker images"
	@echo "  make build-inference - Build inference image"
	@echo "  make build-training  - Build training image"
	@echo ""
	@echo "Run:"
	@echo "  make train          - Run training job"
	@echo "  make inference      - Deploy inference service"
	@echo ""
	@echo "Test:"
	@echo "  make test           - Run all tests"
	@echo "  make test-unit      - Run unit tests"
	@echo "  make lint           - Run linters"
	@echo ""
	@echo "Utility:"
	@echo "  make logs-mlflow    - Show MLflow logs"
	@echo "  make logs-inference - Show inference logs"
	@echo "  make status         - Show cluster status"
	@echo "  make clean          - Delete cluster and clean up"

# Variables
CLUSTER_NAME := gas-sensor-mlops
NAMESPACE := gas-sensor-mlops

# Setup
setup:
	pip install -r requirements/dev.txt

cluster:
	./scripts/setup-kind-cluster.sh

deploy:
	./scripts/deploy-all.sh

# Build
build: build-inference build-training

build-inference:
	docker build -t gas-sensor-inference:latest -f docker/inference/Dockerfile .
	kind load docker-image gas-sensor-inference:latest --name $(CLUSTER_NAME)

build-training:
	docker build -t gas-sensor-trainer:latest -f docker/training/Dockerfile .
	kind load docker-image gas-sensor-trainer:latest --name $(CLUSTER_NAME)

# Run
train:
	kubectl apply -f kubernetes/training/job-template.yaml -n $(NAMESPACE)
	kubectl wait --for=condition=complete job/training-job -n $(NAMESPACE) --timeout=3600s
	kubectl logs job/training-job -n $(NAMESPACE)

inference:
	kubectl apply -k kubernetes/inference/ -n $(NAMESPACE)
	kubectl rollout status deployment/inference-service -n $(NAMESPACE)

# Test
test: test-unit

test-unit:
	pytest tests/unit/ -v --cov=src

lint:
	ruff check src/
	mypy src/ --ignore-missing-imports

# Logs
logs-mlflow:
	kubectl logs -f deployment/mlflow-server -n $(NAMESPACE)

logs-inference:
	kubectl logs -f deployment/inference-service -n $(NAMESPACE)

logs-training:
	kubectl logs -f job/training-job -n $(NAMESPACE)

# Status
status:
	@echo "=== Pods ==="
	kubectl get pods -n $(NAMESPACE)
	@echo ""
	@echo "=== Services ==="
	kubectl get svc -n $(NAMESPACE)
	@echo ""
	@echo "=== Jobs ==="
	kubectl get jobs -n $(NAMESPACE)

# Port forwarding (for local access)
port-forward:
	@echo "Starting port forwards..."
	@echo "MLflow: http://localhost:5000"
	@echo "MinIO: http://localhost:9001"
	@echo "Grafana: http://localhost:3000"
	@echo "Press Ctrl+C to stop"
	kubectl port-forward svc/mlflow-server 5000:5000 -n $(NAMESPACE) &
	kubectl port-forward svc/minio 9001:9001 -n $(NAMESPACE) &
	kubectl port-forward svc/grafana 3000:3000 -n $(NAMESPACE) &
	wait

# Clean
clean:
	kind delete cluster --name $(CLUSTER_NAME) || true
	docker rmi gas-sensor-inference:latest gas-sensor-trainer:latest || true

# Local development
dev:
	uvicorn src.inference.app:app --reload --host 0.0.0.0 --port 8000

train-local:
	python -m src.training.trainer --algorithms kmeans,dbscan
