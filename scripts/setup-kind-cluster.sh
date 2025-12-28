#!/bin/bash
set -e

CLUSTER_NAME="gas-sensor-mlops"
NAMESPACE="gas-sensor-mlops"

echo "=========================================="
echo "  Gas Sensor MLOps - Kind Cluster Setup  "
echo "=========================================="

# Check if kind is installed
if ! command -v kind &> /dev/null; then
    echo "Error: kind is not installed. Please install it first:"
    echo "  brew install kind  # macOS"
    echo "  or visit: https://kind.sigs.k8s.io/docs/user/quick-start/#installation"
    exit 1
fi

# Check if kubectl is installed
if ! command -v kubectl &> /dev/null; then
    echo "Error: kubectl is not installed. Please install it first:"
    echo "  brew install kubectl  # macOS"
    exit 1
fi

# Check if docker is running
if ! docker info &> /dev/null; then
    echo "Error: Docker is not running. Please start Docker first."
    exit 1
fi

# Delete existing cluster if exists
if kind get clusters | grep -q "^${CLUSTER_NAME}$"; then
    echo "Deleting existing cluster: ${CLUSTER_NAME}"
    kind delete cluster --name ${CLUSTER_NAME}
fi

echo "Creating Kind cluster: ${CLUSTER_NAME}"

# Create kind cluster with config
# Note: Port 5000 is used by AirPlay on macOS, so using 5050 for MLflow
cat <<EOF | kind create cluster --name ${CLUSTER_NAME} --config=-
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
- role: control-plane
  kubeadmConfigPatches:
  - |
    kind: InitConfiguration
    nodeRegistration:
      kubeletExtraArgs:
        node-labels: "ingress-ready=true"
  extraPortMappings:
  # MLflow UI (5050 instead of 5000 due to macOS AirPlay)
  - containerPort: 30500
    hostPort: 5050
    protocol: TCP
  # MinIO API
  - containerPort: 30900
    hostPort: 9000
    protocol: TCP
  # MinIO Console
  - containerPort: 30901
    hostPort: 9001
    protocol: TCP
  # Grafana
  - containerPort: 30300
    hostPort: 3000
    protocol: TCP
  # Prometheus
  - containerPort: 30909
    hostPort: 9090
    protocol: TCP
  # Jenkins
  - containerPort: 30808
    hostPort: 8888
    protocol: TCP
  # Inference Service
  - containerPort: 30800
    hostPort: 8000
    protocol: TCP
- role: worker
EOF

echo "Waiting for cluster to be ready..."
kubectl wait --for=condition=ready node --all --timeout=180s

echo "Creating namespace: ${NAMESPACE}"
kubectl create namespace ${NAMESPACE} --dry-run=client -o yaml | kubectl apply -f -

# Set default namespace
kubectl config set-context --current --namespace=${NAMESPACE}

echo ""
echo "=========================================="
echo "  Cluster created successfully!          "
echo "=========================================="
echo ""
echo "Cluster Info:"
echo "  Name: ${CLUSTER_NAME}"
echo "  Namespace: ${NAMESPACE}"
echo ""
echo "Port Mappings (localhost):"
echo "  MLflow UI:       http://localhost:5050"
echo "  MinIO API:       http://localhost:9000"
echo "  MinIO Console:   http://localhost:9001"
echo "  Grafana:         http://localhost:3000"
echo "  Prometheus:      http://localhost:9090"
echo "  Jenkins:         http://localhost:8888"
echo "  Inference API:   http://localhost:8000"
echo ""
echo "Next steps:"
echo "  1. Deploy storage: kubectl apply -k kubernetes/storage/"
echo "  2. Deploy MLflow:  kubectl apply -k kubernetes/mlflow/"
echo "  3. Deploy apps:    kubectl apply -k kubernetes/"
echo ""
