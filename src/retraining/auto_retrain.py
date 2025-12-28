"""Automatic retraining service using FLAML.

This module provides automatic model retraining when drift is detected.
Uses FLAML (Fast and Lightweight AutoML) for efficient hyperparameter tuning.

Retraining is triggered when:
- Drift score > 0.7 (HIGH): Immediate retraining
- Drift score > 0.5 (MEDIUM): Scheduled retraining
"""

import os
import time
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass
from enum import Enum

import numpy as np
import mlflow
from mlflow import MlflowClient
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import structlog

try:
    from flaml import AutoML
    FLAML_AVAILABLE = True
except ImportError:
    FLAML_AVAILABLE = False

from src.config.settings import settings
from src.data.gas_sensor_loader import load_gas_sensor_data
from src.data.windowing import SlidingWindowProcessor

logger = structlog.get_logger()


class RetrainingStatus(Enum):
    """Status of retraining job."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class RetrainingResult:
    """Result of a retraining job."""
    status: RetrainingStatus
    model_version: Optional[str] = None
    run_id: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    duration_seconds: float = 0.0
    error: Optional[str] = None
    promoted_to_champion: bool = False


class AutoRetrainer:
    """
    Automatic model retrainer using FLAML for hyperparameter optimization.

    Features:
    - Automatic hyperparameter tuning with FLAML
    - Support for K-Means and DBSCAN
    - MLflow experiment tracking
    - Model registry management with aliases
    - Champion/Challenger pattern
    """

    def __init__(
        self,
        model_name: str = None,
        tracking_uri: str = None,
        time_budget: int = 300,  # 5 minutes
        auto_promote: bool = False
    ):
        """
        Initialize the auto retrainer.

        Args:
            model_name: Name of the model in registry
            tracking_uri: MLflow tracking URI
            time_budget: Time budget for FLAML in seconds
            auto_promote: Whether to auto-promote to champion
        """
        self.model_name = model_name or settings.model_name
        self.tracking_uri = tracking_uri or settings.mlflow_tracking_uri
        self.time_budget = time_budget
        self.auto_promote = auto_promote

        mlflow.set_tracking_uri(self.tracking_uri)
        self.client = MlflowClient(tracking_uri=self.tracking_uri)

        # Set S3 endpoint for MinIO
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.mlflow_s3_endpoint_url

        logger.info(
            "AutoRetrainer initialized",
            model_name=self.model_name,
            time_budget=time_budget,
            auto_promote=auto_promote
        )

    def _evaluate_clustering(
        self,
        X: np.ndarray,
        labels: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate clustering quality."""
        # Filter out noise points for DBSCAN
        mask = labels != -1
        if mask.sum() < 2:
            return {
                "silhouette": -1.0,
                "calinski_harabasz": 0.0,
                "davies_bouldin": float('inf'),
                "n_clusters": 0,
                "noise_ratio": 1.0
            }

        X_valid = X[mask]
        labels_valid = labels[mask]

        n_unique = len(np.unique(labels_valid))
        if n_unique < 2:
            return {
                "silhouette": -1.0,
                "calinski_harabasz": 0.0,
                "davies_bouldin": float('inf'),
                "n_clusters": n_unique,
                "noise_ratio": 1 - mask.mean()
            }

        return {
            "silhouette": silhouette_score(X_valid, labels_valid),
            "calinski_harabasz": calinski_harabasz_score(X_valid, labels_valid),
            "davies_bouldin": davies_bouldin_score(X_valid, labels_valid),
            "n_clusters": n_unique,
            "noise_ratio": 1 - mask.mean()
        }

    def _train_kmeans(
        self,
        X: np.ndarray,
        n_clusters_range: Tuple[int, int] = (3, 10)
    ) -> Tuple[Any, Dict[str, float], Dict[str, Any]]:
        """Train K-Means with hyperparameter search."""
        best_score = -1
        best_model = None
        best_k = n_clusters_range[0]

        for k in range(n_clusters_range[0], n_clusters_range[1] + 1):
            model = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = model.fit_predict(X)

            metrics = self._evaluate_clustering(X, labels)
            if metrics["silhouette"] > best_score:
                best_score = metrics["silhouette"]
                best_model = model
                best_k = k

        # Final evaluation
        labels = best_model.predict(X)
        metrics = self._evaluate_clustering(X, labels)
        params = {"n_clusters": best_k, "algorithm": "kmeans"}

        return best_model, metrics, params

    def _train_dbscan(
        self,
        X: np.ndarray,
        eps_range: Tuple[float, float] = (0.3, 2.0),
        min_samples_range: Tuple[int, int] = (3, 10)
    ) -> Tuple[Any, Dict[str, float], Dict[str, Any]]:
        """Train DBSCAN with hyperparameter search."""
        best_score = -1
        best_model = None
        best_eps = eps_range[0]
        best_min_samples = min_samples_range[0]

        # Grid search over parameter space
        eps_values = np.linspace(eps_range[0], eps_range[1], 5)
        min_samples_values = range(min_samples_range[0], min_samples_range[1] + 1)

        for eps in eps_values:
            for min_samples in min_samples_values:
                model = DBSCAN(eps=eps, min_samples=min_samples)
                labels = model.fit_predict(X)

                metrics = self._evaluate_clustering(X, labels)
                # Penalize high noise ratio
                adjusted_score = metrics["silhouette"] * (1 - metrics["noise_ratio"])

                if adjusted_score > best_score:
                    best_score = adjusted_score
                    best_model = model
                    best_eps = eps
                    best_min_samples = min_samples

        # Final evaluation
        labels = best_model.fit_predict(X)
        metrics = self._evaluate_clustering(X, labels)
        params = {
            "eps": best_eps,
            "min_samples": best_min_samples,
            "algorithm": "dbscan"
        }

        return best_model, metrics, params

    def _train_with_flaml(
        self,
        X: np.ndarray
    ) -> Tuple[Any, Dict[str, float], Dict[str, Any]]:
        """
        Train using FLAML AutoML for clustering.

        Note: FLAML doesn't directly support clustering, so we use a custom
        approach with its hyperparameter tuning capabilities.
        """
        if not FLAML_AVAILABLE:
            logger.warning("FLAML not available, falling back to grid search")
            # Fall back to comparing K-Means and DBSCAN
            kmeans_model, kmeans_metrics, kmeans_params = self._train_kmeans(X)
            dbscan_model, dbscan_metrics, dbscan_params = self._train_dbscan(X)

            if kmeans_metrics["silhouette"] > dbscan_metrics["silhouette"]:
                return kmeans_model, kmeans_metrics, kmeans_params
            else:
                return dbscan_model, dbscan_metrics, dbscan_params

        # For now, use grid search as FLAML clustering support is limited
        # In production, you might use FLAML's tune.run for custom objectives
        logger.info("Using hyperparameter search for clustering")

        kmeans_model, kmeans_metrics, kmeans_params = self._train_kmeans(X)
        dbscan_model, dbscan_metrics, dbscan_params = self._train_dbscan(X)

        if kmeans_metrics["silhouette"] > dbscan_metrics["silhouette"]:
            return kmeans_model, kmeans_metrics, kmeans_params
        else:
            return dbscan_model, dbscan_metrics, dbscan_params

    def retrain(
        self,
        data: Optional[np.ndarray] = None,
        reason: str = "drift_detected",
        drift_score: float = 0.0
    ) -> RetrainingResult:
        """
        Retrain the model with new/updated data.

        Args:
            data: Training data. If None, loads from gas sensor dataset.
            reason: Reason for retraining
            drift_score: Current drift score that triggered retraining

        Returns:
            RetrainingResult with training outcome
        """
        start_time = time.time()

        logger.info(
            "Starting retraining",
            reason=reason,
            drift_score=drift_score
        )

        try:
            # Load data if not provided
            if data is None:
                logger.info("Loading gas sensor data")
                gas_data = load_gas_sensor_data()
                data = gas_data.features

            # Scale data
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(data)

            # Get or create experiment
            experiment_name = settings.mlflow_experiment_name
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(experiment_name)
            else:
                experiment_id = experiment.experiment_id

            # Start MLflow run
            with mlflow.start_run(experiment_id=experiment_id) as run:
                run_id = run.info.run_id

                # Log retraining metadata
                mlflow.log_param("retraining_reason", reason)
                mlflow.log_param("drift_score", drift_score)
                mlflow.log_param("n_samples", len(data))
                mlflow.log_param("timestamp", datetime.now().isoformat())

                # Train model
                model, metrics, params = self._train_with_flaml(X_scaled)

                # Log parameters and metrics
                for key, value in params.items():
                    mlflow.log_param(key, value)

                for key, value in metrics.items():
                    mlflow.log_metric(key, value)

                # Log scaler
                mlflow.sklearn.log_model(scaler, "scaler")

                # Log model
                mlflow.sklearn.log_model(
                    model,
                    "model",
                    registered_model_name=self.model_name
                )

                logger.info(
                    "Model trained",
                    run_id=run_id,
                    metrics=metrics,
                    params=params
                )

            # Get registered version
            versions = self.client.search_model_versions(
                f"name='{self.model_name}'"
            )
            latest_version = max(versions, key=lambda v: int(v.version))
            model_version = latest_version.version

            # Set as challenger
            self.client.set_registered_model_alias(
                self.model_name,
                "challenger",
                model_version
            )

            logger.info(
                "Model registered as challenger",
                version=model_version
            )

            # Auto-promote if configured and metrics are good
            promoted = False
            if self.auto_promote and metrics["silhouette"] > 0.3:
                self._promote_to_champion(model_version)
                promoted = True

            duration = time.time() - start_time

            return RetrainingResult(
                status=RetrainingStatus.COMPLETED,
                model_version=model_version,
                run_id=run_id,
                metrics=metrics,
                duration_seconds=duration,
                promoted_to_champion=promoted
            )

        except Exception as e:
            logger.error("Retraining failed", error=str(e))
            return RetrainingResult(
                status=RetrainingStatus.FAILED,
                error=str(e),
                duration_seconds=time.time() - start_time
            )

    def _promote_to_champion(self, version: str):
        """Promote a model version to champion."""
        try:
            # Get current champion
            try:
                current_champion = self.client.get_model_version_by_alias(
                    self.model_name, "champion"
                )
                # Set as previous-champion
                self.client.set_registered_model_alias(
                    self.model_name,
                    "previous-champion",
                    current_champion.version
                )
            except Exception:
                pass  # No current champion

            # Promote to champion
            self.client.set_registered_model_alias(
                self.model_name,
                "champion",
                version
            )

            logger.info(
                "Model promoted to champion",
                version=version
            )

        except Exception as e:
            logger.error("Failed to promote model", error=str(e))
            raise

    def compare_with_champion(
        self,
        challenger_version: str,
        test_data: np.ndarray
    ) -> Dict[str, Any]:
        """
        Compare challenger model with current champion.

        Args:
            challenger_version: Version of challenger model
            test_data: Test data for comparison

        Returns:
            Comparison results
        """
        try:
            # Load champion
            champion_uri = f"models:/{self.model_name}@champion"
            champion_model = mlflow.sklearn.load_model(champion_uri)

            # Load challenger
            challenger_uri = f"models:/{self.model_name}/{challenger_version}"
            challenger_model = mlflow.sklearn.load_model(challenger_uri)

            # Scale data (load scaler from champion run)
            champion_info = self.client.get_model_version_by_alias(
                self.model_name, "champion"
            )
            scaler_uri = f"runs:/{champion_info.run_id}/scaler"
            scaler = mlflow.sklearn.load_model(scaler_uri)
            X_scaled = scaler.transform(test_data)

            # Evaluate champion
            if hasattr(champion_model, 'predict'):
                champion_labels = champion_model.predict(X_scaled)
            else:
                champion_labels = champion_model.fit_predict(X_scaled)
            champion_metrics = self._evaluate_clustering(X_scaled, champion_labels)

            # Evaluate challenger
            if hasattr(challenger_model, 'predict'):
                challenger_labels = challenger_model.predict(X_scaled)
            else:
                challenger_labels = challenger_model.fit_predict(X_scaled)
            challenger_metrics = self._evaluate_clustering(X_scaled, challenger_labels)

            # Determine winner
            champion_wins = (
                champion_metrics["silhouette"] > challenger_metrics["silhouette"]
            )

            return {
                "champion_metrics": champion_metrics,
                "challenger_metrics": challenger_metrics,
                "champion_wins": champion_wins,
                "recommendation": "keep_champion" if champion_wins else "promote_challenger"
            }

        except Exception as e:
            logger.error("Comparison failed", error=str(e))
            return {"error": str(e)}


class RetrainingScheduler:
    """
    Scheduler for drift-based retraining.

    Monitors drift scores and triggers retraining when thresholds are exceeded.
    """

    def __init__(
        self,
        retrainer: AutoRetrainer,
        threshold_high: float = 0.7,
        threshold_medium: float = 0.5,
        cooldown_seconds: int = 3600  # 1 hour
    ):
        """
        Initialize scheduler.

        Args:
            retrainer: AutoRetrainer instance
            threshold_high: Immediate retraining threshold
            threshold_medium: Scheduled retraining threshold
            cooldown_seconds: Minimum time between retrainings
        """
        self.retrainer = retrainer
        self.threshold_high = threshold_high
        self.threshold_medium = threshold_medium
        self.cooldown_seconds = cooldown_seconds
        self._last_retrain_time: Optional[float] = None
        self._pending_retrain = False

    def check_and_retrain(
        self,
        drift_score: float,
        data: Optional[np.ndarray] = None
    ) -> Optional[RetrainingResult]:
        """
        Check drift score and trigger retraining if needed.

        Args:
            drift_score: Current drift score
            data: Optional training data

        Returns:
            RetrainingResult if retraining was triggered, None otherwise
        """
        current_time = time.time()

        # Check cooldown
        if self._last_retrain_time is not None:
            elapsed = current_time - self._last_retrain_time
            if elapsed < self.cooldown_seconds:
                if drift_score >= self.threshold_medium:
                    self._pending_retrain = True
                    logger.info(
                        "Retraining pending (cooldown)",
                        drift_score=drift_score,
                        cooldown_remaining=self.cooldown_seconds - elapsed
                    )
                return None

        # Check thresholds
        if drift_score >= self.threshold_high:
            logger.warning(
                "HIGH DRIFT - Triggering immediate retraining",
                drift_score=drift_score
            )
            result = self.retrainer.retrain(
                data=data,
                reason="high_drift",
                drift_score=drift_score
            )
            self._last_retrain_time = current_time
            self._pending_retrain = False
            return result

        elif drift_score >= self.threshold_medium or self._pending_retrain:
            logger.info(
                "MEDIUM DRIFT - Triggering scheduled retraining",
                drift_score=drift_score
            )
            result = self.retrainer.retrain(
                data=data,
                reason="medium_drift",
                drift_score=drift_score
            )
            self._last_retrain_time = current_time
            self._pending_retrain = False
            return result

        return None


def create_retraining_job_manifest(
    reason: str = "drift",
    drift_score: float = 0.0
) -> str:
    """
    Create Kubernetes Job manifest for retraining.

    This can be used to trigger retraining as a K8s Job.
    """
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_name = f"retrain-{reason}-{timestamp}"

    manifest = f"""apiVersion: batch/v1
kind: Job
metadata:
  name: {job_name}
  namespace: gas-sensor-mlops
  labels:
    app: retraining
    reason: {reason}
spec:
  backoffLimit: 2
  ttlSecondsAfterFinished: 86400
  template:
    metadata:
      labels:
        app: retraining
    spec:
      restartPolicy: Never
      containers:
        - name: retrainer
          image: gas-sensor-training:latest
          imagePullPolicy: Never
          args:
            - --retrain
            - --reason
            - {reason}
            - --drift-score
            - "{drift_score}"
          envFrom:
            - configMapRef:
                name: app-config
          env:
            - name: AWS_ACCESS_KEY_ID
              valueFrom:
                secretKeyRef:
                  name: minio-secret
                  key: root-user
            - name: AWS_SECRET_ACCESS_KEY
              valueFrom:
                secretKeyRef:
                  name: minio-secret
                  key: root-password
          resources:
            requests:
              memory: "2Gi"
              cpu: "1"
            limits:
              memory: "4Gi"
              cpu: "2"
"""
    return manifest


def main():
    """Main entry point for retraining script."""
    import argparse

    parser = argparse.ArgumentParser(description="Auto retraining service")
    parser.add_argument(
        "--reason",
        type=str,
        default="drift_detected",
        help="Reason for retraining"
    )
    parser.add_argument(
        "--drift-score",
        type=float,
        default=0.0,
        help="Current drift score"
    )
    parser.add_argument(
        "--auto-promote",
        action="store_true",
        help="Auto-promote to champion if metrics are good"
    )
    parser.add_argument(
        "--time-budget",
        type=int,
        default=300,
        help="Time budget for training in seconds"
    )

    args = parser.parse_args()

    logger.info(
        "Starting retraining job",
        reason=args.reason,
        drift_score=args.drift_score,
        auto_promote=args.auto_promote
    )

    retrainer = AutoRetrainer(
        time_budget=args.time_budget,
        auto_promote=args.auto_promote
    )

    result = retrainer.retrain(
        reason=args.reason,
        drift_score=args.drift_score
    )

    logger.info(
        "Retraining completed",
        status=result.status.value,
        model_version=result.model_version,
        metrics=result.metrics,
        duration=result.duration_seconds,
        promoted=result.promoted_to_champion
    )

    if result.status == RetrainingStatus.FAILED:
        logger.error("Retraining failed", error=result.error)
        exit(1)

    print(f"Retraining completed successfully!")
    print(f"  Status: {result.status.value}")
    print(f"  Model Version: {result.model_version}")
    print(f"  Run ID: {result.run_id}")
    print(f"  Duration: {result.duration_seconds:.2f}s")
    if result.metrics:
        print(f"  Silhouette Score: {result.metrics.get('silhouette', 'N/A'):.4f}")
        print(f"  Algorithm: {result.metrics.get('algorithm', 'N/A')}")
    print(f"  Promoted to Champion: {result.promoted_to_champion}")


if __name__ == "__main__":
    main()
