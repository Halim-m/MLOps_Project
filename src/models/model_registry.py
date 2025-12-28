"""MLflow Model Registry manager with alias support.

Manages model versioning with champion/challenger pattern:
- champion: Current production model
- challenger: New candidate model
- previous-champion: Rollback target
"""

from typing import Dict, Any, Optional, List
import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
import structlog

from src.config.settings import settings

logger = structlog.get_logger()


class ModelRegistryManager:
    """
    Manages MLflow model registry with champion/challenger aliases.

    Example:
        >>> manager = ModelRegistryManager()
        >>> manager.register_as_challenger(run_id="abc123")
        >>> manager.compare_models()
        >>> manager.promote_to_champion()
    """

    ALIAS_CHAMPION = "champion"
    ALIAS_CHALLENGER = "challenger"
    ALIAS_PREVIOUS = "previous-champion"

    def __init__(
        self,
        model_name: Optional[str] = None,
        tracking_uri: Optional[str] = None
    ):
        """
        Initialize the registry manager.

        Args:
            model_name: Name of the registered model
            tracking_uri: MLflow tracking URI
        """
        self.model_name = model_name or settings.model_name
        self.tracking_uri = tracking_uri or settings.mlflow_tracking_uri

        mlflow.set_tracking_uri(self.tracking_uri)
        self.client = MlflowClient(tracking_uri=self.tracking_uri)

        logger.info(
            "ModelRegistryManager initialized",
            model_name=self.model_name,
            tracking_uri=self.tracking_uri
        )

    def _ensure_model_exists(self):
        """Ensure the registered model exists."""
        try:
            self.client.get_registered_model(self.model_name)
        except mlflow.exceptions.MlflowException:
            logger.info("Creating registered model", name=self.model_name)
            self.client.create_registered_model(
                name=self.model_name,
                description="Gas Sensor Clustering Model"
            )

    def register_model(
        self,
        run_id: str,
        artifact_path: str = "model",
        alias: Optional[str] = None
    ) -> ModelVersion:
        """
        Register a model from a run.

        Args:
            run_id: MLflow run ID containing the model
            artifact_path: Path to model artifact within run
            alias: Optional alias to set

        Returns:
            ModelVersion object.
        """
        self._ensure_model_exists()

        model_uri = f"runs:/{run_id}/{artifact_path}"
        logger.info("Registering model", run_id=run_id, model_uri=model_uri)

        mv = mlflow.register_model(model_uri, self.model_name)

        if alias:
            self.set_alias(mv.version, alias)

        logger.info(
            "Model registered",
            version=mv.version,
            alias=alias
        )

        return mv

    def register_as_challenger(self, run_id: str, artifact_path: str = "model") -> str:
        """
        Register a new model version as challenger.

        Args:
            run_id: MLflow run ID
            artifact_path: Path to model artifact

        Returns:
            Version string.
        """
        mv = self.register_model(run_id, artifact_path, alias=self.ALIAS_CHALLENGER)
        return mv.version

    def set_alias(self, version: str, alias: str):
        """Set an alias for a model version."""
        logger.info("Setting alias", version=version, alias=alias)
        self.client.set_registered_model_alias(
            name=self.model_name,
            alias=alias,
            version=version
        )

    def delete_alias(self, alias: str):
        """Delete an alias."""
        try:
            self.client.delete_registered_model_alias(
                name=self.model_name,
                alias=alias
            )
            logger.info("Alias deleted", alias=alias)
        except mlflow.exceptions.MlflowException as e:
            logger.warning("Failed to delete alias", alias=alias, error=str(e))

    def get_model_by_alias(self, alias: str) -> Optional[ModelVersion]:
        """Get model version by alias."""
        try:
            return self.client.get_model_version_by_alias(
                name=self.model_name,
                alias=alias
            )
        except mlflow.exceptions.MlflowException:
            return None

    def get_champion(self) -> Optional[ModelVersion]:
        """Get current champion model."""
        return self.get_model_by_alias(self.ALIAS_CHAMPION)

    def get_challenger(self) -> Optional[ModelVersion]:
        """Get current challenger model."""
        return self.get_model_by_alias(self.ALIAS_CHALLENGER)

    def promote_to_champion(self, version: Optional[str] = None):
        """
        Promote a version to champion.

        If version is None, promotes current challenger.
        Archives current champion as previous-champion.

        Args:
            version: Version to promote (default: current challenger)
        """
        if version is None:
            challenger = self.get_challenger()
            if challenger is None:
                raise ValueError("No challenger model to promote")
            version = challenger.version

        logger.info("Promoting to champion", version=version)

        # Archive current champion if exists
        current_champion = self.get_champion()
        if current_champion:
            logger.info(
                "Archiving current champion",
                version=current_champion.version
            )
            self.delete_alias(self.ALIAS_CHAMPION)
            self.set_alias(current_champion.version, self.ALIAS_PREVIOUS)

        # Set new champion
        self.set_alias(version, self.ALIAS_CHAMPION)

        logger.info("Champion promoted", version=version)

    def rollback_champion(self):
        """Rollback to previous champion."""
        previous = self.get_model_by_alias(self.ALIAS_PREVIOUS)
        if previous is None:
            raise ValueError("No previous champion to rollback to")

        logger.info("Rolling back to previous champion", version=previous.version)
        self.promote_to_champion(previous.version)

    def compare_models(self) -> Dict[str, Any]:
        """
        Compare champion and challenger models.

        Returns:
            Dictionary with comparison results.
        """
        champion = self.get_champion()
        challenger = self.get_challenger()

        result = {
            "champion": None,
            "challenger": None,
            "comparison": None
        }

        if champion:
            champion_run = self.client.get_run(champion.run_id)
            result["champion"] = {
                "version": champion.version,
                "run_id": champion.run_id,
                "metrics": champion_run.data.metrics,
                "params": champion_run.data.params
            }

        if challenger:
            challenger_run = self.client.get_run(challenger.run_id)
            result["challenger"] = {
                "version": challenger.version,
                "run_id": challenger.run_id,
                "metrics": challenger_run.data.metrics,
                "params": challenger_run.data.params
            }

        # Compare if both exist
        if champion and challenger:
            champ_score = result["champion"]["metrics"].get("silhouette_score", -1)
            chall_score = result["challenger"]["metrics"].get("silhouette_score", -1)

            result["comparison"] = {
                "champion_silhouette": champ_score,
                "challenger_silhouette": chall_score,
                "challenger_is_better": chall_score > champ_score,
                "improvement": chall_score - champ_score
            }

        return result

    def load_model(self, alias: str = "champion"):
        """
        Load a model by alias.

        Args:
            alias: Model alias to load

        Returns:
            Loaded model object.
        """
        model_uri = f"models:/{self.model_name}@{alias}"
        logger.info("Loading model", model_uri=model_uri)
        return mlflow.sklearn.load_model(model_uri)

    def load_champion(self):
        """Load the champion model."""
        return self.load_model(self.ALIAS_CHAMPION)

    def load_challenger(self):
        """Load the challenger model."""
        return self.load_model(self.ALIAS_CHALLENGER)

    def list_versions(self) -> List[ModelVersion]:
        """List all model versions."""
        return self.client.search_model_versions(f"name='{self.model_name}'")

    def get_latest_version(self) -> Optional[ModelVersion]:
        """Get the latest model version."""
        versions = self.list_versions()
        if not versions:
            return None
        return max(versions, key=lambda v: int(v.version))


if __name__ == "__main__":
    # Test registry manager
    manager = ModelRegistryManager()
    print(f"Model name: {manager.model_name}")
    print(f"Champion: {manager.get_champion()}")
    print(f"Challenger: {manager.get_challenger()}")
