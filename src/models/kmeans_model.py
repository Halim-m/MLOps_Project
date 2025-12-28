"""K-Means clustering model implementation."""

from typing import Dict, Any, Optional, Tuple
import numpy as np
from sklearn.cluster import KMeans
import structlog

from src.models.base import BaseClusteringModel

logger = structlog.get_logger()


class KMeansModel(BaseClusteringModel):
    """K-Means clustering model with MLflow integration."""

    def __init__(
        self,
        n_clusters: int = 6,
        init: str = "k-means++",
        max_iter: int = 300,
        n_init: int = 10,
        random_state: int = 42
    ):
        """
        Initialize K-Means model.

        Args:
            n_clusters: Number of clusters
            init: Initialization method ('k-means++' or 'random')
            max_iter: Maximum iterations
            n_init: Number of initializations
            random_state: Random seed for reproducibility
        """
        super().__init__(name="kmeans")
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state

        self.model = KMeans(
            n_clusters=n_clusters,
            init=init,
            max_iter=max_iter,
            n_init=n_init,
            random_state=random_state
        )

    def fit(self, X: np.ndarray, preprocess: bool = True) -> "KMeansModel":
        """
        Fit K-Means model to data.

        Args:
            X: Feature matrix of shape (n_samples, n_features)
            preprocess: Whether to apply standard scaling

        Returns:
            Self for chaining.
        """
        logger.info(
            "Fitting K-Means model",
            n_samples=len(X),
            n_clusters=self.n_clusters
        )

        X_processed = self.preprocess(X, fit=True) if preprocess else X
        self._labels = self.model.fit_predict(X_processed)
        self.is_fitted = True

        logger.info(
            "K-Means fitting complete",
            inertia=self.model.inertia_,
            n_iter=self.model.n_iter_
        )

        return self

    def predict(self, X: np.ndarray, preprocess: bool = True) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Args:
            X: Feature matrix
            preprocess: Whether to apply scaling

        Returns:
            Array of cluster labels.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        X_processed = self.preprocess(X, fit=False) if preprocess else X
        return self.model.predict(X_processed)

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters for MLflow logging."""
        return {
            "algorithm": "kmeans",
            "n_clusters": self.n_clusters,
            "init": self.init,
            "max_iter": self.max_iter,
            "n_init": self.n_init,
            "random_state": self.random_state
        }

    def get_fitted_params(self) -> Dict[str, Any]:
        """Get parameters after fitting."""
        if not self.is_fitted:
            return {}

        return {
            "inertia": float(self.model.inertia_),
            "n_iter": int(self.model.n_iter_),
            "n_features_in": int(self.model.n_features_in_)
        }

    @property
    def cluster_centers(self) -> Optional[np.ndarray]:
        """Get cluster centers."""
        if not self.is_fitted:
            return None
        return self.model.cluster_centers_

    @property
    def inertia(self) -> Optional[float]:
        """Get inertia (sum of squared distances to centers)."""
        if not self.is_fitted:
            return None
        return self.model.inertia_


def find_optimal_k(
    X: np.ndarray,
    k_range: Tuple[int, int] = (2, 15),
    metric: str = "silhouette",
    random_state: int = 42
) -> Tuple[int, Dict[int, Dict[str, float]]]:
    """
    Find optimal number of clusters using specified metric.

    Args:
        X: Feature matrix
        k_range: Range of k values to try (min, max)
        metric: Metric to optimize ('silhouette', 'calinski_harabasz', 'davies_bouldin')
        random_state: Random seed

    Returns:
        Tuple of (optimal_k, results_dict)
    """
    logger.info(
        "Finding optimal k",
        k_range=k_range,
        metric=metric
    )

    results = {}
    scaler_temp = KMeansModel(n_clusters=2).scaler
    X_scaled = scaler_temp.fit_transform(X)

    for k in range(k_range[0], k_range[1] + 1):
        model = KMeansModel(n_clusters=k, random_state=random_state)
        model.fit(X_scaled, preprocess=False)  # Already scaled
        metrics = model.calculate_metrics(X_scaled)
        metrics["inertia"] = model.inertia
        results[k] = metrics

        logger.debug(
            f"k={k}",
            silhouette=metrics.get("silhouette_score", -1),
            inertia=metrics.get("inertia", 0)
        )

    # Find optimal k based on metric
    if metric == "silhouette":
        optimal_k = max(results, key=lambda k: results[k].get("silhouette_score", -1))
    elif metric == "calinski_harabasz":
        optimal_k = max(results, key=lambda k: results[k].get("calinski_harabasz_score", 0))
    elif metric == "davies_bouldin":
        optimal_k = min(results, key=lambda k: results[k].get("davies_bouldin_score", float("inf")))
    else:
        raise ValueError(f"Unknown metric: {metric}")

    logger.info(
        "Optimal k found",
        optimal_k=optimal_k,
        score=results[optimal_k].get(f"{metric}_score")
    )

    return optimal_k, results
