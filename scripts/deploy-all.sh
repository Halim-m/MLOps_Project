#!/bin/bash
set -e

NAMESPACE="gas-sensor-mlops"

echo "=========================================="
echo "  Deploying Gas Sensor MLOps Stack       "
echo "=========================================="

# Check if cluster exists
if ! kubectl cluster-info &> /dev/null; then
    echo "Error: Kubernetes cluster not available"
    echo "Run: ./scripts/setup-kind-cluster.sh first"
    exit 1
fi

# Create namespace if not exists
kubectl create namespace ${NAMESPACE} --dry-run=client -o yaml | kubectl apply -f -

# Apply secrets first
echo "Applying secrets..."
kubectl apply -f kubernetes/base/secrets/secrets-template.yaml

# Apply configmaps
echo "Applying configmaps..."
kubectl apply -f kubernetes/base/configmaps/app-config.yaml

# Deploy storage layer
echo "Deploying PostgreSQL..."
kubectl apply -k kubernetes/storage/postgres/

echo "Deploying MinIO..."
kubectl apply -k kubernetes/storage/minio/

# Wait for storage to be ready
echo "Waiting for PostgreSQL..."
kubectl wait --for=condition=ready pod -l app=postgres -n ${NAMESPACE} --timeout=120s

echo "Waiting for MinIO..."
kubectl wait --for=condition=ready pod -l app=minio -n ${NAMESPACE} --timeout=120s

# Deploy MLflow
echo "Deploying MLflow..."
kubectl apply -k kubernetes/mlflow/

echo "Waiting for MLflow..."
kubectl wait --for=condition=ready pod -l app=mlflow-server -n ${NAMESPACE} --timeout=180s

# Deploy monitoring
echo "Deploying Prometheus..."
kubectl apply -k kubernetes/monitoring/prometheus/

echo "Deploying Grafana..."
kubectl apply -k kubernetes/monitoring/grafana/

# Deploy Jenkins (optional)
echo "Deploying Jenkins..."
kubectl apply -k kubernetes/jenkins/ || echo "Jenkins deployment skipped"

echo ""
echo "=========================================="
echo "  Deployment Complete!                   "
echo "=========================================="
echo ""
echo "Services:"
echo "  MLflow UI:       http://localhost:5000"
echo "  MinIO Console:   http://localhost:9001"
echo "  Grafana:         http://localhost:3000 (admin/admin123)"
echo "  Prometheus:      http://localhost:9090"
echo "  Jenkins:         http://localhost:8080"
echo ""
echo "To build and deploy inference service:"
echo "  1. docker build -t gas-sensor-inference:latest -f docker/inference/Dockerfile ."
echo "  2. kind load docker-image gas-sensor-inference:latest --name gas-sensor-mlops"
echo "  3. kubectl apply -k kubernetes/inference/"
echo ""
echo "To run training job:"
echo "  1. docker build -t gas-sensor-trainer:latest -f docker/training/Dockerfile ."
echo "  2. kind load docker-image gas-sensor-trainer:latest --name gas-sensor-mlops"
echo "  3. kubectl apply -f kubernetes/training/job-template.yaml"
echo ""
