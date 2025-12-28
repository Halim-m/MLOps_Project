"""Base classes for clustering models."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score


class BaseClusteringModel(ABC):
    """Abstract base class for clustering models."""

    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        self._labels = None

    @abstractmethod
    def fit(self, X: np.ndarray, **kwargs) -> "BaseClusteringModel":
        """Fit the model to data."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels for new data."""
        pass

    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters for logging."""
        pass

    def fit_predict(self, X: np.ndarray, **kwargs) -> np.ndarray:
        """Fit and return cluster labels."""
        self.fit(X, **kwargs)
        return self._labels

    def preprocess(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Preprocess data with scaling."""
        if fit:
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    def calculate_metrics(self, X: np.ndarray, labels: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Calculate clustering metrics.

        Args:
            X: Feature matrix
            labels: Cluster labels (uses fitted labels if None)

        Returns:
            Dictionary of metric names to values.
        """
        if labels is None:
            labels = self._labels

        if labels is None:
            raise ValueError("No labels available. Fit the model first.")

        # Filter out noise points for metrics (DBSCAN returns -1 for noise)
        valid_mask = labels != -1
        n_valid = valid_mask.sum()
        n_clusters = len(set(labels[valid_mask]))

        metrics = {
            "n_samples": len(labels),
            "n_valid_samples": int(n_valid),
            "n_clusters": n_clusters,
            "noise_ratio": float((labels == -1).sum() / len(labels))
        }

        # Only calculate metrics if we have at least 2 clusters and enough samples
        if n_clusters >= 2 and n_valid >= 2:
            X_valid = X[valid_mask]
            labels_valid = labels[valid_mask]

            try:
                metrics["silhouette_score"] = float(silhouette_score(X_valid, labels_valid))
            except Exception:
                metrics["silhouette_score"] = -1.0

            try:
                metrics["calinski_harabasz_score"] = float(calinski_harabasz_score(X_valid, labels_valid))
            except Exception:
                metrics["calinski_harabasz_score"] = 0.0

            try:
                metrics["davies_bouldin_score"] = float(davies_bouldin_score(X_valid, labels_valid))
            except Exception:
                metrics["davies_bouldin_score"] = float("inf")
        else:
            metrics["silhouette_score"] = -1.0
            metrics["calinski_harabasz_score"] = 0.0
            metrics["davies_bouldin_score"] = float("inf")

        return metrics
