"""Enhanced training with supervised accuracy metrics.

This module provides improved training with:
- Supervised accuracy calculation using Hungarian algorithm
- Feature engineering and PCA dimensionality reduction
- Comprehensive MLflow metrics logging
- Better hyperparameter optimization
"""

import os
import argparse
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    v_measure_score,
    homogeneity_score,
    completeness_score,
    confusion_matrix
)
from sklearn.model_selection import ParameterGrid
import mlflow
from mlflow.models.signature import infer_signature
import structlog

from src.config.settings import settings
from src.data.gas_sensor_loader import load_gas_sensor_data, GasSensorData

logger = structlog.get_logger()


def calculate_cluster_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Calculate clustering accuracy using Hungarian algorithm.

    Maps predicted clusters to true labels optimally to maximize accuracy.

    Args:
        y_true: True labels
        y_pred: Predicted cluster assignments

    Returns:
        Tuple of (accuracy, optimal_mapping)
    """
    n_true_classes = len(np.unique(y_true))
    n_pred_clusters = len(np.unique(y_pred[y_pred >= 0]))

    mask = y_pred >= 0
    y_true_valid = y_true[mask]
    y_pred_valid = y_pred[mask]

    if len(y_true_valid) == 0:
        return 0.0, np.array([])

    max_clusters = max(n_true_classes, n_pred_clusters)
    cost_matrix = np.zeros((max_clusters, max_clusters))

    for true_label in np.unique(y_true_valid):
        for pred_label in np.unique(y_pred_valid):
            cost_matrix[int(true_label - 1), int(pred_label)] = np.sum(
                (y_true_valid == true_label) & (y_pred_valid == pred_label)
            )

    row_ind, col_ind = linear_sum_assignment(-cost_matrix)

    total_correct = cost_matrix[row_ind, col_ind].sum()
    accuracy = total_correct / len(y_true_valid)

    mapping = np.zeros(max_clusters, dtype=int)
    mapping[col_ind] = row_ind + 1

    return accuracy, mapping


def calculate_per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[int, float]:
    """Calculate accuracy for each class."""
    mask = y_pred >= 0
    y_true_valid = y_true[mask]
    y_pred_valid = y_pred[mask]

    accuracy, mapping = calculate_cluster_accuracy(y_true, y_pred)

    # Map predictions to true labels
    y_pred_mapped = mapping[y_pred_valid]

    per_class_acc = {}
    for label in np.unique(y_true_valid):
        label_mask = y_true_valid == label
        if label_mask.sum() > 0:
            correct = (y_pred_mapped[label_mask] == label).sum()
            per_class_acc[int(label)] = correct / label_mask.sum()

    return per_class_acc


def calculate_cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate cluster purity."""
    mask = y_pred >= 0
    y_true_valid = y_true[mask]
    y_pred_valid = y_pred[mask]

    if len(y_true_valid) == 0:
        return 0.0

    total_purity = 0
    for cluster in np.unique(y_pred_valid):
        cluster_mask = y_pred_valid == cluster
        if cluster_mask.sum() > 0:
            labels_in_cluster = y_true_valid[cluster_mask]
            most_common_count = np.max(np.bincount(labels_in_cluster.astype(int)))
            total_purity += most_common_count

    return total_purity / len(y_true_valid)


class EnhancedClusteringTrainer:
    """
    Enhanced clustering trainer with supervised metrics and feature engineering.
    """

    GAS_LABELS = {
        1: "Ethanol",
        2: "Ethylene",
        3: "Ammonia",
        4: "Acetaldehyde",
        5: "Acetone",
        6: "Toluene"
    }

    def __init__(
        self,
        experiment_name: Optional[str] = None,
        tracking_uri: Optional[str] = None,
        use_pca: bool = True,
        pca_components: int = 50
    ):
        """
        Initialize enhanced trainer.

        Args:
            experiment_name: MLflow experiment name
            tracking_uri: MLflow tracking URI
            use_pca: Whether to apply PCA dimensionality reduction
            pca_components: Number of PCA components
        """
        self.experiment_name = experiment_name or settings.mlflow_experiment_name
        self.tracking_uri = tracking_uri or settings.mlflow_tracking_uri
        self.use_pca = use_pca
        self.pca_components = pca_components

        # Configure MLflow
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

        # Set S3 endpoint for MinIO
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.mlflow_s3_endpoint_url
        os.environ["AWS_ACCESS_KEY_ID"] = settings.minio_access_key
        os.environ["AWS_SECRET_ACCESS_KEY"] = settings.minio_secret_key

        self.scaler = None
        self.pca = None

        logger.info(
            "EnhancedClusteringTrainer initialized",
            experiment=self.experiment_name,
            tracking_uri=self.tracking_uri,
            use_pca=use_pca,
            pca_components=pca_components
        )

    def preprocess(
        self,
        X: np.ndarray,
        fit: bool = True,
        scaler_type: str = "standard"
    ) -> np.ndarray:
        """
        Preprocess features with scaling and optional PCA.

        Args:
            X: Feature matrix
            fit: Whether to fit the transformers
            scaler_type: Type of scaler ('standard', 'robust', 'minmax')

        Returns:
            Preprocessed features
        """
        if fit:
            if scaler_type == "standard":
                self.scaler = StandardScaler()
            elif scaler_type == "robust":
                self.scaler = RobustScaler()
            elif scaler_type == "minmax":
                self.scaler = MinMaxScaler()
            else:
                self.scaler = StandardScaler()

            X_scaled = self.scaler.fit_transform(X)

            if self.use_pca:
                n_components = min(self.pca_components, X.shape[1], X.shape[0])
                self.pca = PCA(n_components=n_components, random_state=42)
                X_processed = self.pca.fit_transform(X_scaled)
                logger.info(
                    f"PCA applied: {X.shape[1]} -> {X_processed.shape[1]} features, "
                    f"explained variance: {self.pca.explained_variance_ratio_.sum():.2%}"
                )
            else:
                X_processed = X_scaled
        else:
            X_scaled = self.scaler.transform(X)
            X_processed = self.pca.transform(X_scaled) if self.use_pca else X_scaled

        return X_processed

    def calculate_all_metrics(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate comprehensive clustering metrics.

        Args:
            X: Feature matrix (preprocessed)
            y_true: True labels
            y_pred: Predicted cluster assignments

        Returns:
            Dictionary of all metrics
        """
        metrics = {}

        # Supervised metrics (using true labels)
        accuracy, mapping = calculate_cluster_accuracy(y_true, y_pred)
        metrics["accuracy"] = accuracy
        metrics["cluster_purity"] = calculate_cluster_purity(y_true, y_pred)
        metrics["adjusted_rand_index"] = adjusted_rand_score(y_true, y_pred)
        metrics["normalized_mutual_info"] = normalized_mutual_info_score(y_true, y_pred)
        metrics["v_measure"] = v_measure_score(y_true, y_pred)
        metrics["homogeneity"] = homogeneity_score(y_true, y_pred)
        metrics["completeness"] = completeness_score(y_true, y_pred)

        # Unsupervised metrics
        mask = y_pred >= 0
        X_valid = X[mask]
        y_pred_valid = y_pred[mask]

        n_unique = len(np.unique(y_pred_valid))
        if n_unique >= 2 and len(X_valid) > n_unique:
            metrics["silhouette_score"] = silhouette_score(X_valid, y_pred_valid)
            metrics["calinski_harabasz"] = calinski_harabasz_score(X_valid, y_pred_valid)
            metrics["davies_bouldin"] = davies_bouldin_score(X_valid, y_pred_valid)
        else:
            metrics["silhouette_score"] = -1.0
            metrics["calinski_harabasz"] = 0.0
            metrics["davies_bouldin"] = float('inf')

        # Cluster statistics
        metrics["n_clusters"] = n_unique
        metrics["noise_ratio"] = 1 - mask.mean()

        # Per-class accuracy
        per_class_acc = calculate_per_class_accuracy(y_true, y_pred)
        for label, acc in per_class_acc.items():
            gas_name = self.GAS_LABELS.get(label, f"class_{label}")
            metrics[f"accuracy_{gas_name.lower()}"] = acc

        return metrics

    def train_kmeans_grid(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        n_clusters_range: Tuple[int, int] = (4, 10)
    ) -> Tuple[Any, Dict[str, float], Dict[str, Any]]:
        """
        Train K-Means with extensive grid search optimizing for accuracy.
        """
        logger.info("Training K-Means with extensive grid search")

        # Extended parameter grid
        param_grid = {
            'n_clusters': [6],  # We know there are 6 gas types
            'init': ['k-means++'],
            'n_init': [50, 100],  # More initializations
            'max_iter': [1000],
            'algorithm': ['lloyd', 'elkan']
        }

        best_accuracy = -1
        best_model = None
        best_params = {}

        for params in ParameterGrid(param_grid):
            model = KMeans(
                n_clusters=params['n_clusters'],
                init=params['init'],
                n_init=params['n_init'],
                max_iter=params['max_iter'],
                algorithm=params['algorithm'],
                random_state=42
            )
            labels = model.fit_predict(X)
            accuracy, _ = calculate_cluster_accuracy(y_true, labels)

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model = model
                best_params = params

        labels = best_model.predict(X)
        metrics = self.calculate_all_metrics(X, y_true, labels)

        logger.info(
            "K-Means training complete",
            best_params=best_params,
            accuracy=metrics['accuracy']
        )

        return best_model, metrics, {**best_params, 'algorithm': 'kmeans'}

    def train_spectral(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        n_clusters_range: Tuple[int, int] = (4, 8)
    ) -> Tuple[Any, Dict[str, float], Dict[str, Any]]:
        """
        Train Spectral Clustering.
        """
        logger.info("Training Spectral Clustering")

        best_accuracy = -1
        best_model = None
        best_k = n_clusters_range[0]

        # Use subset for spectral clustering (computationally expensive)
        n_samples = min(5000, len(X))
        indices = np.random.choice(len(X), n_samples, replace=False)
        X_subset = X[indices]
        y_subset = y_true[indices]

        for k in range(n_clusters_range[0], n_clusters_range[1] + 1):
            try:
                model = SpectralClustering(
                    n_clusters=k,
                    affinity='nearest_neighbors',
                    n_neighbors=10,
                    random_state=42,
                    n_jobs=-1
                )
                labels = model.fit_predict(X_subset)
                accuracy, _ = calculate_cluster_accuracy(y_subset, labels)

                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_model = model
                    best_k = k
            except Exception as e:
                logger.warning(f"Spectral clustering failed for k={k}: {e}")
                continue

        if best_model is None:
            logger.warning("Spectral clustering failed, falling back to K-Means")
            return self.train_kmeans_grid(X, y_true, n_clusters_range)

        # Refit on subset
        labels = best_model.fit_predict(X_subset)
        metrics = self.calculate_all_metrics(X_subset, y_subset, labels)

        return best_model, metrics, {'n_clusters': best_k, 'algorithm': 'spectral'}

    def train_agglomerative(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        n_clusters_range: Tuple[int, int] = (4, 10)
    ) -> Tuple[Any, Dict[str, float], Dict[str, Any]]:
        """
        Train Agglomerative Clustering with various linkage methods.
        """
        logger.info("Training Agglomerative Clustering")

        best_accuracy = -1
        best_model = None
        best_params = {}

        # Focus on n_clusters=6 since we know there are 6 gas types
        linkages = ['ward', 'complete', 'average', 'single']

        for k in [6]:  # Focus on correct number of clusters
            for linkage in linkages:
                try:
                    model = AgglomerativeClustering(
                        n_clusters=k,
                        linkage=linkage
                    )
                    labels = model.fit_predict(X)
                    accuracy, _ = calculate_cluster_accuracy(y_true, labels)

                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_model = model
                        best_params = {'n_clusters': k, 'linkage': linkage}
                except Exception as e:
                    continue

        labels = best_model.fit_predict(X)
        metrics = self.calculate_all_metrics(X, y_true, labels)

        logger.info(
            "Agglomerative training complete",
            best_params=best_params,
            accuracy=metrics['accuracy']
        )

        return best_model, metrics, {**best_params, 'algorithm': 'agglomerative'}

    def train_gmm(
        self,
        X: np.ndarray,
        y_true: np.ndarray
    ) -> Tuple[Any, Dict[str, float], Dict[str, Any]]:
        """
        Train Gaussian Mixture Model.
        GMM often works better than K-Means for overlapping clusters.
        """
        logger.info("Training Gaussian Mixture Model")

        best_accuracy = -1
        best_model = None
        best_params = {}

        covariance_types = ['full', 'tied', 'diag', 'spherical']

        for cov_type in covariance_types:
            for n_init in [10, 20]:
                try:
                    model = GaussianMixture(
                        n_components=6,
                        covariance_type=cov_type,
                        n_init=n_init,
                        max_iter=500,
                        random_state=42
                    )
                    labels = model.fit_predict(X)
                    accuracy, _ = calculate_cluster_accuracy(y_true, labels)

                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_model = model
                        best_params = {'covariance_type': cov_type, 'n_init': n_init}
                except Exception as e:
                    continue

        labels = best_model.predict(X)
        metrics = self.calculate_all_metrics(X, y_true, labels)

        logger.info(
            "GMM training complete",
            best_params=best_params,
            accuracy=metrics['accuracy']
        )

        return best_model, metrics, {**best_params, 'algorithm': 'gmm', 'n_components': 6}

    def train(
        self,
        batches: Optional[List[int]] = None,
        scaler_type: str = "standard"
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train multiple algorithms and compare.

        Args:
            batches: List of batch IDs to use for training (None = all)
            scaler_type: Type of scaler to use

        Returns:
            Results for each algorithm
        """
        # Load data
        logger.info("Loading gas sensor data")
        data = load_gas_sensor_data()

        if batches:
            mask = np.isin(data.batch_ids, batches)
            X = data.features[mask]
            y = data.labels[mask]
        else:
            X = data.features
            y = data.labels

        logger.info(f"Training data: {len(X)} samples, {X.shape[1]} features")

        # Preprocess
        X_processed = self.preprocess(X, fit=True, scaler_type=scaler_type)

        results = {}

        with mlflow.start_run(run_name=f"enhanced_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            parent_run_id = mlflow.active_run().info.run_id

            # Log preprocessing params
            mlflow.log_params({
                "n_samples": len(X),
                "n_features_original": X.shape[1],
                "n_features_processed": X_processed.shape[1],
                "use_pca": self.use_pca,
                "pca_components": self.pca_components if self.use_pca else 0,
                "scaler_type": scaler_type,
                "n_classes": len(np.unique(y))
            })

            if self.use_pca:
                mlflow.log_metric("pca_explained_variance", self.pca.explained_variance_ratio_.sum())

            # Train K-Means
            with mlflow.start_run(run_name="kmeans_enhanced", nested=True):
                kmeans_model, kmeans_metrics, kmeans_params = self.train_kmeans_grid(
                    X_processed, y, n_clusters_range=(5, 8)
                )
                self._log_run(kmeans_model, kmeans_metrics, kmeans_params)
                results["kmeans"] = {
                    "model": kmeans_model,
                    "metrics": kmeans_metrics,
                    "params": kmeans_params,
                    "run_id": mlflow.active_run().info.run_id
                }

            # Train Agglomerative
            with mlflow.start_run(run_name="agglomerative", nested=True):
                agg_model, agg_metrics, agg_params = self.train_agglomerative(
                    X_processed, y, n_clusters_range=(5, 8)
                )
                self._log_run(agg_model, agg_metrics, agg_params)
                results["agglomerative"] = {
                    "model": agg_model,
                    "metrics": agg_metrics,
                    "params": agg_params,
                    "run_id": mlflow.active_run().info.run_id
                }

            # Train GMM
            with mlflow.start_run(run_name="gmm", nested=True):
                gmm_model, gmm_metrics, gmm_params = self.train_gmm(X_processed, y)
                self._log_run(gmm_model, gmm_metrics, gmm_params)
                results["gmm"] = {
                    "model": gmm_model,
                    "metrics": gmm_metrics,
                    "params": gmm_params,
                    "run_id": mlflow.active_run().info.run_id
                }

            # Find best model
            best_algo = max(results, key=lambda k: results[k]["metrics"]["accuracy"])
            best_result = results[best_algo]

            mlflow.log_params({
                "best_algorithm": best_algo,
                "best_accuracy": best_result["metrics"]["accuracy"]
            })

            logger.info(
                "Training complete",
                best_algorithm=best_algo,
                best_accuracy=best_result["metrics"]["accuracy"]
            )

        return results

    def _log_run(
        self,
        model: Any,
        metrics: Dict[str, float],
        params: Dict[str, Any]
    ):
        """Log a training run to MLflow."""
        # Log parameters
        for key, value in params.items():
            mlflow.log_param(key, value)

        # Log all metrics
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not np.isinf(value):
                mlflow.log_metric(key, value)

        # Log model using artifact_path (compatible with older MLflow)
        import pickle
        import tempfile
        import os as os_module

        # Save model as pickle artifact
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os_module.path.join(tmpdir, "model.pkl")
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
            mlflow.log_artifact(model_path, "model")

            # Log scaler
            if self.scaler is not None:
                scaler_path = os_module.path.join(tmpdir, "scaler.pkl")
                with open(scaler_path, "wb") as f:
                    pickle.dump(self.scaler, f)
                mlflow.log_artifact(scaler_path, "preprocessing")

            # Log PCA
            if self.pca is not None:
                pca_path = os_module.path.join(tmpdir, "pca.pkl")
                with open(pca_path, "wb") as f:
                    pickle.dump(self.pca, f)
                mlflow.log_artifact(pca_path, "preprocessing")

    def register_best_model(
        self,
        results: Dict[str, Dict[str, Any]],
        promote_to_champion: bool = False
    ) -> str:
        """
        Register the best model to MLflow registry.

        Args:
            results: Training results
            promote_to_champion: Whether to promote directly to champion

        Returns:
            Model version
        """
        best_algo = max(results, key=lambda k: results[k]["metrics"]["accuracy"])
        best_result = results[best_algo]

        run_id = best_result["run_id"]
        model_name = settings.model_name

        client = mlflow.MlflowClient()

        # Try to create or get model
        try:
            client.create_registered_model(model_name)
        except Exception:
            pass  # Model already exists

        # Create model version from run artifacts
        source = f"runs:/{run_id}/model"
        mv = client.create_model_version(
            name=model_name,
            source=source,
            run_id=run_id
        )
        version = mv.version

        # Set as challenger
        client.set_registered_model_alias(model_name, "challenger", version)

        logger.info(
            "Model registered as challenger",
            version=version,
            algorithm=best_algo,
            accuracy=best_result["metrics"]["accuracy"]
        )

        if promote_to_champion:
            # Move current champion to previous-champion
            try:
                current_champion = client.get_model_version_by_alias(model_name, "champion")
                client.set_registered_model_alias(model_name, "previous-champion", current_champion.version)
            except Exception:
                pass  # No current champion

            # Promote to champion
            client.set_registered_model_alias(model_name, "champion", version)
            logger.info("Model promoted to champion", version=version)

        return version


def main():
    """Main entry point for enhanced training."""
    parser = argparse.ArgumentParser(description="Enhanced clustering training")
    parser.add_argument(
        "--pca-components",
        type=int,
        default=50,
        help="Number of PCA components"
    )
    parser.add_argument(
        "--no-pca",
        action="store_true",
        help="Disable PCA"
    )
    parser.add_argument(
        "--scaler",
        type=str,
        default="standard",
        choices=["standard", "robust", "minmax"],
        help="Scaler type"
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="Register best model"
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Promote to champion after registration"
    )

    args = parser.parse_args()

    trainer = EnhancedClusteringTrainer(
        use_pca=not args.no_pca,
        pca_components=args.pca_components
    )

    results = trainer.train(scaler_type=args.scaler)

    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)

    for algo, result in results.items():
        print(f"\n{algo.upper()}:")
        print(f"  Accuracy:         {result['metrics']['accuracy']:.4f}")
        print(f"  ARI:              {result['metrics']['adjusted_rand_index']:.4f}")
        print(f"  NMI:              {result['metrics']['normalized_mutual_info']:.4f}")
        print(f"  Silhouette:       {result['metrics']['silhouette_score']:.4f}")
        print(f"  Cluster Purity:   {result['metrics']['cluster_purity']:.4f}")
        print(f"  N Clusters:       {result['metrics']['n_clusters']}")
        print(f"  Run ID:           {result['run_id']}")

        # Per-class accuracy
        print("  Per-class accuracy:")
        for key, value in result['metrics'].items():
            if key.startswith('accuracy_'):
                gas_name = key.replace('accuracy_', '')
                print(f"    - {gas_name}: {value:.4f}")

    # Find best
    best_algo = max(results, key=lambda k: results[k]["metrics"]["accuracy"])
    print(f"\nBEST MODEL: {best_algo.upper()}")
    print(f"  Accuracy: {results[best_algo]['metrics']['accuracy']:.4f}")

    if args.register:
        version = trainer.register_best_model(results, promote_to_champion=args.promote)
        print(f"\nRegistered as: v{version}")
        if args.promote:
            print("Promoted to: champion")


if __name__ == "__main__":
    main()
