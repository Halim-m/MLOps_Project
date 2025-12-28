"""Training orchestrator for clustering models.

Trains both K-Means and DBSCAN, logs to MLflow, and registers best model.
"""

import argparse
import os
from typing import Dict, Any, Optional, Tuple
from datetime import datetime

import numpy as np
import mlflow
from mlflow.models.signature import infer_signature
import structlog

from src.config.settings import settings
from src.data.gas_sensor_loader import load_gas_sensor_data, GasSensorData
from src.data.windowing import SlidingWindowProcessor, WindowConfig
from src.models.kmeans_model import KMeansModel, find_optimal_k
from src.models.dbscan_model import DBSCANModel, search_dbscan_params
from src.models.model_registry import ModelRegistryManager

logger = structlog.get_logger()


class ClusteringTrainer:
    """
    Orchestrates K-Means and DBSCAN training with MLflow tracking.

    Example:
        >>> trainer = ClusteringTrainer()
        >>> results = trainer.train(algorithms=["kmeans", "dbscan"])
        >>> trainer.register_best_model(results)
    """

    def __init__(
        self,
        experiment_name: Optional[str] = None,
        tracking_uri: Optional[str] = None
    ):
        """
        Initialize trainer.

        Args:
            experiment_name: MLflow experiment name
            tracking_uri: MLflow tracking URI
        """
        self.experiment_name = experiment_name or settings.mlflow_experiment_name
        self.tracking_uri = tracking_uri or settings.mlflow_tracking_uri

        # Configure MLflow
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

        # Set S3 endpoint for MinIO
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.mlflow_s3_endpoint_url
        os.environ["AWS_ACCESS_KEY_ID"] = settings.minio_access_key
        os.environ["AWS_SECRET_ACCESS_KEY"] = settings.minio_secret_key

        self.registry = ModelRegistryManager(tracking_uri=self.tracking_uri)

        logger.info(
            "ClusteringTrainer initialized",
            experiment=self.experiment_name,
            tracking_uri=self.tracking_uri
        )

    def load_data(
        self,
        window_size: int = 500,
        slide_size: int = 100
    ) -> Tuple[GasSensorData, list]:
        """
        Load and window the gas sensor data.

        Args:
            window_size: Window size for sliding window
            slide_size: Slide size

        Returns:
            Tuple of (raw_data, windows)
        """
        logger.info("Loading gas sensor data")
        data = load_gas_sensor_data()

        logger.info(
            "Data loaded",
            n_samples=data.n_samples,
            n_features=data.n_features,
            batches=list(np.unique(data.batch_ids))
        )

        # Create windows
        config = WindowConfig(window_size=window_size, slide_size=slide_size)
        processor = SlidingWindowProcessor(config)
        windows = list(processor.process(
            data.features,
            data.labels,
            data.batch_ids
        ))

        logger.info(f"Created {len(windows)} windows")

        return data, windows

    def train_kmeans(
        self,
        X: np.ndarray,
        n_clusters_range: Tuple[int, int] = (3, 10),
        parent_run_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Train K-Means with hyperparameter search.

        Args:
            X: Feature matrix
            n_clusters_range: Range of k values to try
            parent_run_id: Parent MLflow run ID for nesting

        Returns:
            Dictionary with best model and metrics.
        """
        logger.info("Training K-Means", n_clusters_range=n_clusters_range)

        with mlflow.start_run(run_name="kmeans_training", nested=parent_run_id is not None):
            mlflow.set_tag("algorithm", "kmeans")
            mlflow.set_tag("model_type", "clustering")

            # Find optimal k
            optimal_k, k_results = find_optimal_k(
                X,
                k_range=n_clusters_range,
                metric="silhouette"
            )

            # Train final model with optimal k
            model = KMeansModel(n_clusters=optimal_k)
            model.fit(X)

            # Calculate metrics
            X_scaled = model.preprocess(X, fit=False)
            metrics = model.calculate_metrics(X_scaled)

            # Log parameters
            mlflow.log_params(model.get_params())
            mlflow.log_params(model.get_fitted_params())

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log k-search results as artifact
            import json
            k_results_json = {str(k): v for k, v in k_results.items()}
            with open("/tmp/k_search_results.json", "w") as f:
                json.dump(k_results_json, f, indent=2, default=float)
            mlflow.log_artifact("/tmp/k_search_results.json")

            # Log model
            signature = infer_signature(X_scaled, model.predict(X, preprocess=False))
            mlflow.sklearn.log_model(
                model.model,
                artifact_path="model",
                signature=signature,
                registered_model_name=None  # Register separately
            )

            # Also log scaler
            mlflow.sklearn.log_model(
                model.scaler,
                artifact_path="scaler"
            )

            run_id = mlflow.active_run().info.run_id

            logger.info(
                "K-Means training complete",
                optimal_k=optimal_k,
                silhouette=metrics.get("silhouette_score"),
                run_id=run_id
            )

            return {
                "algorithm": "kmeans",
                "model": model,
                "metrics": metrics,
                "params": model.get_params(),
                "run_id": run_id,
                "optimal_k": optimal_k
            }

    def train_dbscan(
        self,
        X: np.ndarray,
        eps_range: Tuple[float, float] = (0.3, 2.0),
        min_samples_range: Tuple[int, int] = (3, 10),
        parent_run_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Train DBSCAN with hyperparameter search.

        Args:
            X: Feature matrix
            eps_range: Range of eps values
            min_samples_range: Range of min_samples values
            parent_run_id: Parent MLflow run ID

        Returns:
            Dictionary with best model and metrics.
        """
        logger.info(
            "Training DBSCAN",
            eps_range=eps_range,
            min_samples_range=min_samples_range
        )

        with mlflow.start_run(run_name="dbscan_training", nested=parent_run_id is not None):
            mlflow.set_tag("algorithm", "dbscan")
            mlflow.set_tag("model_type", "clustering")

            # Search for best parameters
            best_params, search_results = search_dbscan_params(
                X,
                eps_range=eps_range,
                min_samples_range=min_samples_range,
                metric="silhouette"
            )

            # Train final model with best params
            model = DBSCANModel(
                eps=best_params["eps"],
                min_samples=best_params["min_samples"]
            )
            model.fit(X)

            # Calculate metrics
            X_scaled = model.preprocess(X, fit=False)
            metrics = model.calculate_metrics(X_scaled)

            # Log parameters
            mlflow.log_params(model.get_params())
            mlflow.log_params(model.get_fitted_params())

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log search results
            import json
            with open("/tmp/dbscan_search_results.json", "w") as f:
                json.dump(search_results, f, indent=2, default=float)
            mlflow.log_artifact("/tmp/dbscan_search_results.json")

            # Log model
            signature = infer_signature(X_scaled, model._labels)
            mlflow.sklearn.log_model(
                model.model,
                artifact_path="model",
                signature=signature
            )

            # Also log scaler
            mlflow.sklearn.log_model(
                model.scaler,
                artifact_path="scaler"
            )

            run_id = mlflow.active_run().info.run_id

            logger.info(
                "DBSCAN training complete",
                eps=best_params["eps"],
                min_samples=best_params["min_samples"],
                n_clusters=model.n_clusters,
                silhouette=metrics.get("silhouette_score"),
                run_id=run_id
            )

            return {
                "algorithm": "dbscan",
                "model": model,
                "metrics": metrics,
                "params": model.get_params(),
                "run_id": run_id,
                "best_params": best_params
            }

    def train(
        self,
        algorithms: list = ["kmeans", "dbscan"],
        window_size: int = 500,
        slide_size: int = 100
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train specified algorithms.

        Args:
            algorithms: List of algorithms to train
            window_size: Window size for data
            slide_size: Slide size

        Returns:
            Dictionary mapping algorithm names to results.
        """
        # Load data
        data, windows = self.load_data(window_size, slide_size)

        # Use all data for training
        X = data.features

        results = {}

        with mlflow.start_run(run_name=f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            parent_run_id = mlflow.active_run().info.run_id

            mlflow.log_params({
                "window_size": window_size,
                "slide_size": slide_size,
                "n_samples": len(X),
                "n_features": X.shape[1],
                "algorithms": ",".join(algorithms)
            })

            if "kmeans" in algorithms:
                results["kmeans"] = self.train_kmeans(
                    X,
                    n_clusters_range=(
                        settings.kmeans_n_clusters_min,
                        settings.kmeans_n_clusters_max
                    ),
                    parent_run_id=parent_run_id
                )

            if "dbscan" in algorithms:
                results["dbscan"] = self.train_dbscan(
                    X,
                    eps_range=(settings.dbscan_eps_min, settings.dbscan_eps_max),
                    min_samples_range=(
                        settings.dbscan_min_samples_min,
                        settings.dbscan_min_samples_max
                    ),
                    parent_run_id=parent_run_id
                )

            # Log comparison
            if len(results) > 1:
                comparison = self._compare_results(results)
                mlflow.log_params({
                    "best_algorithm": comparison["best_algorithm"],
                    "best_silhouette": comparison["best_score"]
                })

        return results

    def _compare_results(self, results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Compare training results and find best."""
        best_algo = None
        best_score = -1

        for algo, result in results.items():
            score = result["metrics"].get("silhouette_score", -1)
            if score > best_score:
                best_score = score
                best_algo = algo

        return {
            "best_algorithm": best_algo,
            "best_score": best_score,
            "all_scores": {
                algo: result["metrics"].get("silhouette_score", -1)
                for algo, result in results.items()
            }
        }

    def register_best_model(
        self,
        results: Dict[str, Dict[str, Any]],
        as_challenger: bool = True
    ) -> str:
        """
        Register the best model to MLflow registry.

        Args:
            results: Training results
            as_challenger: If True, register as challenger

        Returns:
            Version string of registered model.
        """
        comparison = self._compare_results(results)
        best_algo = comparison["best_algorithm"]
        best_result = results[best_algo]

        logger.info(
            "Registering best model",
            algorithm=best_algo,
            score=comparison["best_score"]
        )

        if as_challenger:
            version = self.registry.register_as_challenger(best_result["run_id"])
        else:
            mv = self.registry.register_model(
                best_result["run_id"],
                alias=ModelRegistryManager.ALIAS_CHAMPION
            )
            version = mv.version

        logger.info("Model registered", version=version, alias="challenger" if as_challenger else "champion")
        return version


def main():
    """Main training entry point."""
    parser = argparse.ArgumentParser(description="Train clustering models")
    parser.add_argument(
        "--algorithms",
        type=str,
        default="kmeans,dbscan",
        help="Comma-separated list of algorithms"
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=500,
        help="Window size for data"
    )
    parser.add_argument(
        "--slide-size",
        type=int,
        default=100,
        help="Slide size"
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="Register best model as challenger"
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Promote to champion after registration"
    )

    args = parser.parse_args()

    algorithms = [a.strip() for a in args.algorithms.split(",")]

    trainer = ClusteringTrainer()
    results = trainer.train(
        algorithms=algorithms,
        window_size=args.window_size,
        slide_size=args.slide_size
    )

    print("\n=== Training Results ===")
    for algo, result in results.items():
        print(f"\n{algo.upper()}:")
        print(f"  Silhouette Score: {result['metrics'].get('silhouette_score', 'N/A'):.4f}")
        print(f"  Clusters: {result['metrics'].get('n_clusters', 'N/A')}")
        print(f"  Run ID: {result['run_id']}")

    if args.register:
        version = trainer.register_best_model(results, as_challenger=True)
        print(f"\nRegistered as challenger: v{version}")

        if args.promote:
            trainer.registry.promote_to_champion(version)
            print(f"Promoted to champion: v{version}")


if __name__ == "__main__":
    main()
