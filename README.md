# Gas Sensor MLOps Pipeline

Gaz sensör verileri üzerinde K-Means ve DBSCAN clustering yapan, drift tespit edip otomatik retraining tetikleyen MLOps pipeline.

## Mimari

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

## Gereksinimler

- Docker
- Kind: `brew install kind`
- kubectl: `brew install kubectl`
- Python 3.10+

## Kurulum

```bash
# 1. Kubernetes cluster oluştur
./scripts/setup-kind-cluster.sh

# 2. Tüm servisleri deploy et
kubectl apply -f kubernetes/namespace.yaml
kubectl apply -f kubernetes/storage/
kubectl apply -f kubernetes/mlflow/
kubectl apply -f kubernetes/monitoring/
kubectl apply -f kubernetes/inference/

# 3. Python ortamını hazırla
python3 -m venv venv
source venv/bin/activate
pip install -r requirements/base.txt

# 4. İlk eğitimi yap
kubectl apply -f kubernetes/training/job.yaml
```

## Servislere Erişim

Port forward komutları:

```bash
kubectl port-forward svc/inference-service 8000:8000 -n gas-sensor-mlops &
kubectl port-forward svc/mlflow-server 5000:5000 -n gas-sensor-mlops &
kubectl port-forward svc/grafana 3000:3000 -n gas-sensor-mlops &
kubectl port-forward svc/prometheus 9090:9090 -n gas-sensor-mlops &
kubectl port-forward svc/minio 9001:9001 -n gas-sensor-mlops &
```

### Servis URL ve Şifreleri

| Servis | URL | Kullanıcı | Şifre |
|--------|-----|-----------|-------|
| Grafana | http://localhost:3000 | admin | admin |
| MLflow | http://localhost:5000 | - | - |
| MinIO Console | http://localhost:9001 | minioadmin | minioadmin123 |
| Prometheus | http://localhost:9090 | - | - |
| Inference API | http://localhost:8000/docs | - | - |

## Stream Simülasyonu Çalıştırma

Tüm sistemi uçtan uca test etmek için:

```bash
# 1. Port forward'ları aç
pkill -f "port-forward" || true
kubectl port-forward svc/inference-service 8000:8000 -n gas-sensor-mlops &
kubectl port-forward svc/mlflow-server 5000:5000 -n gas-sensor-mlops &
kubectl port-forward svc/grafana 3000:3000 -n gas-sensor-mlops &
kubectl port-forward svc/prometheus 9090:9090 -n gas-sensor-mlops &
sleep 3

# 2. Simülasyonu başlat
source venv/bin/activate
PYTHONPATH=$PWD python3 -m src.data.stream_simulator --window-size 100 --slide-size 50 --delay 0.3
```

Simülasyon sırasında:
- Terminalde drift skorlarını göreceksiniz
- Grafana'da metrikleri canlı izleyebilirsiniz
- Yüksek drift tespit edildiğinde otomatik retraining tetiklenir

## Gelişmiş Eğitim

Daha iyi accuracy için GMM modeli:

```bash
source venv/bin/activate
MLFLOW_TRACKING_URI=http://localhost:5000 \
MLFLOW_S3_ENDPOINT_URL=http://localhost:9000 \
AWS_ACCESS_KEY_ID=minioadmin \
AWS_SECRET_ACCESS_KEY=minioadmin123 \
PYTHONPATH=$PWD python3 -m src.training.enhanced_trainer --pca-components 80 --register --promote
```

## API Kullanımı

```bash
# Sağlık kontrolü
curl http://localhost:8000/health/ready

# Tahmin
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [[...128 değer...]]}'

# Model bilgisi
curl http://localhost:8000/model/info
```

## Drift Tespiti

Eşik değerleri:
- **> 0.7 (HIGH)**: Anında retraining
- **> 0.5 (MEDIUM)**: Zamanlanmış retraining
- **< 0.5 (LOW)**: İzlemeye devam

Drift skoru = 0.4×PSI + 0.4×KS + 0.2×Mean Shift

## Proje Yapısı

```
Network_Project/
├── docker/                  # Dockerfile'lar
├── kubernetes/              # K8s manifest'leri
├── src/
│   ├── config/             # Ayarlar
│   ├── data/               # Veri yükleme ve windowing
│   ├── models/             # K-Means, DBSCAN, GMM
│   ├── training/           # Eğitim
│   ├── inference/          # FastAPI servisi
│   ├── drift/              # Drift tespiti
│   ├── retraining/         # Otomatik retraining
│   └── evaluation/         # Değerlendirme ve grafikler
├── plots/                   # Oluşturulan grafikler
└── results.md              # Sonuçlar
```

## Grafik Oluşturma

```bash
source venv/bin/activate
PYTHONPATH=$PWD python3 -m src.evaluation.creative_plots
```

Grafikler `plots/` klasörüne kaydedilir.
