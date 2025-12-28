"""Model loading utilities for inference service."""

from typing import Optional, Any
import threading

import mlflow
from mlflow import MlflowClient
import numpy as np
import structlog

from src.config.settings import settings

logger = structlog.get_logger()


class ModelHolder:
    """
    Thread-safe model holder for inference service.

    Manages model loading, reloading, and access.
    """

    def __init__(self):
        self._model: Optional[Any] = None
        self._scaler: Optional[Any] = None
        self._version: Optional[str] = None
        self._run_id: Optional[str] = None
        self._alias: Optional[str] = None
        self._model_name: Optional[str] = None
        self._lock = threading.Lock()
        self._client: Optional[MlflowClient] = None

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None

    @property
    def version(self) -> Optional[str]:
        """Get loaded model version."""
        return self._version

    @property
    def run_id(self) -> Optional[str]:
        """Get run ID of loaded model."""
        return self._run_id

    @property
    def model(self) -> Optional[Any]:
        """Get the model."""
        return self._model

    @property
    def scaler(self) -> Optional[Any]:
        """Get the scaler."""
        return self._scaler

    def _get_client(self) -> MlflowClient:
        """Get or create MLflow client."""
        if self._client is None:
            self._client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        return self._client

    def load_model(
        self,
        model_name: Optional[str] = None,
        alias: Optional[str] = None,
        version: Optional[str] = None
    ) -> bool:
        """
        Load model from MLflow registry.

        Args:
            model_name: Registered model name
            alias: Model alias (champion/challenger)
            version: Specific version to load (overrides alias)

        Returns:
            True if successful.
        """
        model_name = model_name or settings.model_name
        alias = alias or settings.model_alias

        with self._lock:
            try:
                client = self._get_client()

                # Get model version info
                if version:
                    mv = client.get_model_version(model_name, version)
                else:
                    mv = client.get_model_version_by_alias(model_name, alias)

                model_uri = f"models:/{model_name}/{mv.version}"

                logger.info(
                    "Loading model",
                    model_uri=model_uri,
                    version=mv.version,
                    alias=alias
                )

                # Load model
                self._model = mlflow.sklearn.load_model(model_uri)

                # Try to load scaler
                try:
                    scaler_uri = f"runs:/{mv.run_id}/scaler"
                    self._scaler = mlflow.sklearn.load_model(scaler_uri)
                    logger.info("Scaler loaded")
                except Exception as e:
                    logger.warning("Could not load scaler", error=str(e))
                    self._scaler = None

                self._version = mv.version
                self._run_id = mv.run_id
                self._alias = alias
                self._model_name = model_name

                logger.info(
                    "Model loaded successfully",
                    version=self._version,
                    run_id=self._run_id
                )

                return True

            except Exception as e:
                logger.error("Failed to load model", error=str(e))
                raise

    def reload(self) -> bool:
        """Reload the current model (refresh from registry)."""
        if not self._model_name:
            raise ValueError("No model previously loaded")

        return self.load_model(
            model_name=self._model_name,
            alias=self._alias
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions with loaded model.

        Args:
            X: Feature matrix

        Returns:
            Cluster labels.
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded")

        # Apply scaling if scaler is available
        if self._scaler is not None:
            X = self._scaler.transform(X)

        # Handle both K-Means (has predict) and DBSCAN (has fit_predict)
        if hasattr(self._model, 'predict'):
            return self._model.predict(X)
        elif hasattr(self._model, 'fit_predict'):
            # For DBSCAN, we need to use fit_predict
            # Note: This will re-fit the model, which is not ideal for production
            # In production, consider using a pre-computed model or nearest-neighbor approach
            return self._model.fit_predict(X)
        else:
            raise ValueError("Model does not support prediction")

    def get_info(self) -> dict:
        """Get model information."""
        return {
            "loaded": self.is_loaded,
            "model_name": self._model_name,
            "version": self._version,
            "run_id": self._run_id,
            "alias": self._alias,
            "has_scaler": self._scaler is not None
        }
