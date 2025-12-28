"""Application settings using Pydantic."""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """Application configuration settings."""

    # MLflow Configuration
    mlflow_tracking_uri: str = Field(
        default="http://mlflow-server:5000",
        description="MLflow tracking server URI"
    )
    mlflow_s3_endpoint_url: str = Field(
        default="http://minio:9000",
        description="S3 endpoint URL for MLflow artifacts"
    )
    mlflow_experiment_name: str = Field(
        default="gas-sensor-clustering",
        description="MLflow experiment name"
    )

    # MinIO Configuration
    minio_endpoint: str = Field(default="minio:9000")
    minio_access_key: str = Field(default="minioadmin")
    minio_secret_key: str = Field(default="minioadmin123")
    minio_bucket_raw: str = Field(default="raw-data")
    minio_bucket_processed: str = Field(default="processed-data")
    minio_bucket_artifacts: str = Field(default="mlflow-artifacts")
    minio_use_ssl: bool = Field(default=False)

    # Model Configuration
    model_name: str = Field(
        default="gas-sensor-clustering",
        description="Registered model name in MLflow"
    )
    model_alias: str = Field(
        default="champion",
        description="Model alias to load (champion/challenger)"
    )

    # Windowing Configuration
    window_size: int = Field(
        default=500,
        description="Number of samples per window"
    )
    slide_size: int = Field(
        default=100,
        description="Number of samples to slide (for overlap)"
    )

    # Training Configuration
    kmeans_n_clusters_min: int = Field(default=3)
    kmeans_n_clusters_max: int = Field(default=10)
    dbscan_eps_min: float = Field(default=0.3)
    dbscan_eps_max: float = Field(default=2.0)
    dbscan_min_samples_min: int = Field(default=3)
    dbscan_min_samples_max: int = Field(default=10)

    # Inference Configuration
    inference_host: str = Field(default="0.0.0.0")
    inference_port: int = Field(default=8000)

    # Drift Detection Configuration
    drift_threshold_high: float = Field(
        default=0.7,
        description="High drift threshold - immediate retraining"
    )
    drift_threshold_medium: float = Field(
        default=0.5,
        description="Medium drift threshold - scheduled retraining"
    )

    # AWS credentials for S3/MinIO
    aws_access_key_id: Optional[str] = Field(default=None)
    aws_secret_access_key: Optional[str] = Field(default=None)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Singleton instance
settings = Settings()
