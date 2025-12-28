"""DBSCAN clustering model implementation."""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import structlog

from src.models.base import BaseClusteringModel

logger = structlog.get_logger()


class DBSCANModel(BaseClusteringModel):
    """DBSCAN clustering model with MLflow integration."""

    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        metric: str = "euclidean",
        algorithm: str = "auto",
        leaf_size: int = 30,
        n_jobs: int = -1
    ):
        """
        Initialize DBSCAN model.

        Args:
            eps: Maximum distance between samples in a neighborhood
            min_samples: Minimum samples in a neighborhood for core point
            metric: Distance metric
            algorithm: Algorithm for nearest neighbors
            leaf_size: Leaf size for tree algorithms
            n_jobs: Number of parallel jobs (-1 for all cores)
        """
        super().__init__(name="dbscan")
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.n_jobs = n_jobs

        self.model = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric=metric,
            algorithm=algorithm,
            leaf_size=leaf_size,
            n_jobs=n_jobs
        )

        self._core_sample_indices = None

    def fit(self, X: np.ndarray, preprocess: bool = True) -> "DBSCANModel":
        """
        Fit DBSCAN model to data.

        Args:
            X: Feature matrix of shape (n_samples, n_features)
            preprocess: Whether to apply standard scaling

        Returns:
            Self for chaining.
        """
        logger.info(
            "Fitting DBSCAN model",
            n_samples=len(X),
            eps=self.eps,
            min_samples=self.min_samples
        )

        X_processed = self.preprocess(X, fit=True) if preprocess else X
        self._labels = self.model.fit_predict(X_processed)
        self._core_sample_indices = self.model.core_sample_indices_
        self.is_fitted = True

        n_clusters = len(set(self._labels)) - (1 if -1 in self._labels else 0)
        n_noise = (self._labels == -1).sum()

        logger.info(
            "DBSCAN fitting complete",
            n_clusters=n_clusters,
            n_noise=n_noise,
            n_core_samples=len(self._core_sample_indices)
        )

        return self

    def predict(self, X: np.ndarray, preprocess: bool = True) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Note: DBSCAN doesn't have a native predict method.
        New points are assigned to nearest core point's cluster or -1.

        Args:
            X: Feature matrix
            preprocess: Whether to apply scaling

        Returns:
            Array of cluster labels.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        X_processed = self.preprocess(X, fit=False) if preprocess else X

        # Get core samples and their labels
        core_samples = self.model.components_
        core_labels = self._labels[self._core_sample_indices]

        # Use nearest neighbors to assign labels
        nn = NearestNeighbors(n_neighbors=1, metric=self.metric)
        nn.fit(core_samples)

        distances, indices = nn.kneighbors(X_processed)
        labels = np.array([
            core_labels[idx[0]] if dist[0] <= self.eps else -1
            for dist, idx in zip(distances, indices)
        ])

        return labels

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters for MLflow logging."""
        return {
            "algorithm": "dbscan",
            "eps": self.eps,
            "min_samples": self.min_samples,
            "metric": self.metric,
            "leaf_size": self.leaf_size
        }

    def get_fitted_params(self) -> Dict[str, Any]:
        """Get parameters after fitting."""
        if not self.is_fitted:
            return {}

        n_clusters = len(set(self._labels)) - (1 if -1 in self._labels else 0)
        n_noise = (self._labels == -1).sum()

        return {
            "n_clusters_found": n_clusters,
            "n_noise_points": int(n_noise),
            "n_core_samples": len(self._core_sample_indices),
            "noise_ratio": float(n_noise / len(self._labels))
        }

    @property
    def core_sample_indices(self) -> Optional[np.ndarray]:
        """Get indices of core samples."""
        return self._core_sample_indices

    @property
    def n_clusters(self) -> Optional[int]:
        """Get number of clusters found."""
        if not self.is_fitted:
            return None
        return len(set(self._labels)) - (1 if -1 in self._labels else 0)


def estimate_eps(
    X: np.ndarray,
    min_samples: int = 5,
    n_neighbors: Optional[int] = None
) -> float:
    """
    Estimate optimal eps using k-distance graph method.

    Args:
        X: Feature matrix
        min_samples: min_samples parameter for DBSCAN
        n_neighbors: Number of neighbors for k-distance (default: min_samples)

    Returns:
        Estimated eps value.
    """
    if n_neighbors is None:
        n_neighbors = min_samples

    logger.info("Estimating eps using k-distance method", n_neighbors=n_neighbors)

    nn = NearestNeighbors(n_neighbors=n_neighbors)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)

    # Get k-th nearest neighbor distance
    k_distances = distances[:, -1]
    k_distances = np.sort(k_distances)

    # Find elbow point (simple gradient method)
    gradients = np.gradient(k_distances)
    elbow_idx = np.argmax(gradients)
    eps = k_distances[elbow_idx]

    logger.info("Eps estimated", eps=eps)
    return float(eps)


def search_dbscan_params(
    X: np.ndarray,
    eps_range: Tuple[float, float] = (0.1, 2.0),
    min_samples_range: Tuple[int, int] = (3, 10),
    n_eps_steps: int = 10,
    metric: str = "silhouette"
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Search for optimal DBSCAN parameters.

    Args:
        X: Feature matrix
        eps_range: Range of eps values to try
        min_samples_range: Range of min_samples values
        n_eps_steps: Number of eps values to try
        metric: Metric to optimize

    Returns:
        Tuple of (best_params, all_results)
    """
    logger.info(
        "Searching DBSCAN parameters",
        eps_range=eps_range,
        min_samples_range=min_samples_range
    )

    # Scale data once
    scaler_temp = DBSCANModel(eps=0.5).scaler
    X_scaled = scaler_temp.fit_transform(X)

    eps_values = np.linspace(eps_range[0], eps_range[1], n_eps_steps)
    results = []
    best_score = -float("inf") if metric != "davies_bouldin" else float("inf")
    best_params = None

    for eps in eps_values:
        for min_samples in range(min_samples_range[0], min_samples_range[1] + 1):
            model = DBSCANModel(eps=eps, min_samples=min_samples)
            model.fit(X_scaled, preprocess=False)

            n_clusters = model.n_clusters
            if n_clusters < 2:
                continue

            metrics = model.calculate_metrics(X_scaled)
            metrics["eps"] = eps
            metrics["min_samples"] = min_samples
            results.append(metrics)

            # Check if best
            score = metrics.get(f"{metric}_score", -1)
            is_better = (
                score > best_score if metric != "davies_bouldin"
                else score < best_score
            )

            if is_better and score != -1:
                best_score = score
                best_params = {
                    "eps": eps,
                    "min_samples": min_samples,
                    "score": score,
                    "n_clusters": n_clusters
                }

            logger.debug(
                f"eps={eps:.2f}, min_samples={min_samples}",
                n_clusters=n_clusters,
                score=score
            )

    if best_params:
        logger.info("Best DBSCAN parameters found", **best_params)
    else:
        logger.warning("No valid DBSCAN configuration found")
        best_params = {"eps": eps_range[1] / 2, "min_samples": 5}

    return best_params, results
