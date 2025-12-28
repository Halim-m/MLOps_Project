"""API endpoints for inference service."""

from typing import List, Optional, Dict, Any
from datetime import datetime

import numpy as np
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge
import structlog

from src.config.settings import settings
from src.drift.detector import WindowedDriftDetector, DriftSeverity

logger = structlog.get_logger()

router = APIRouter()

# Prometheus metrics
PREDICTIONS_TOTAL = Counter(
    "predictions_total",
    "Total predictions made",
    ["model_version", "cluster"]
)

PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

CLUSTER_DISTRIBUTION = Gauge(
    "cluster_distribution",
    "Current cluster distribution",
    ["cluster"]
)

DATA_DRIFT_SCORE = Gauge(
    "data_drift_score",
    "Current data drift score"
)

DRIFT_PSI_SCORE = Gauge(
    "drift_psi_score",
    "Population Stability Index score"
)

DRIFT_KS_SCORE = Gauge(
    "drift_ks_score",
    "Kolmogorov-Smirnov test score"
)

DRIFT_SEVERITY = Gauge(
    "drift_severity",
    "Drift severity level (0=low, 1=medium, 2=high, 3=critical)"
)

RETRAINING_REQUIRED = Gauge(
    "retraining_required",
    "Whether retraining is required (0=no, 1=yes)"
)

MODEL_VERSION = Gauge(
    "model_version_info",
    "Current model version",
    ["version", "alias"]
)

# Global drift detector (initialized when reference data is available)
_drift_detector: Optional[WindowedDriftDetector] = None


def get_drift_detector() -> Optional[WindowedDriftDetector]:
    """Get the drift detector instance."""
    return _drift_detector


def initialize_drift_detector(reference_data: np.ndarray):
    """Initialize drift detector with reference data."""
    global _drift_detector
    _drift_detector = WindowedDriftDetector(
        reference_data=reference_data,
        window_size=settings.window_size,
        threshold_high=settings.drift_threshold_high,
        threshold_medium=settings.drift_threshold_medium
    )
    logger.info(
        "Drift detector initialized",
        window_size=settings.window_size,
        threshold_high=settings.drift_threshold_high,
        threshold_medium=settings.drift_threshold_medium
    )


# Request/Response schemas
class PredictionRequest(BaseModel):
    """Request schema for predictions."""

    features: List[List[float]] = Field(
        ...,
        description="List of feature vectors (128 features each for gas sensor data)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "features": [[0.1] * 128, [0.2] * 128]
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for predictions."""

    clusters: List[int]
    model_version: str
    prediction_time_ms: float
    drift_warning: bool = False
    drift_score: float = 0.0
    drift_severity: str = "low"


class DriftResponse(BaseModel):
    """Response schema for drift status."""

    score: float
    severity: str
    requires_retraining: bool
    window_fill_ratio: float
    details: Optional[Dict[str, Any]] = None


class HealthResponse(BaseModel):
    """Response schema for health checks."""

    status: str
    model_loaded: bool
    model_version: Optional[str]
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Response schema for model info."""

    model_name: str
    version: Optional[str]
    alias: Optional[str]
    run_id: Optional[str]
    loaded: bool
    has_scaler: bool


class ReloadResponse(BaseModel):
    """Response schema for reload endpoint."""

    status: str
    previous_version: Optional[str]
    new_version: Optional[str]


class ReferenceDataRequest(BaseModel):
    """Request schema for setting reference data."""

    features: List[List[float]] = Field(
        ...,
        description="Reference data features for drift detection"
    )


def get_model_holder():
    """Dependency to get model holder."""
    from src.inference.app import model_holder
    return model_holder


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    model_holder=Depends(get_model_holder)
):
    """
    Predict cluster assignments for input features.

    - **features**: List of feature vectors (128 features each)
    """
    if not model_holder.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please wait or call /reload."
        )

    start_time = datetime.now()

    try:
        X = np.array(request.features)

        # Validate input shape
        if len(X.shape) != 2:
            raise HTTPException(
                status_code=400,
                detail="Features must be a 2D array"
            )

        if X.shape[1] != 128:
            raise HTTPException(
                status_code=400,
                detail=f"Expected 128 features per sample, got {X.shape[1]}"
            )

        # Make prediction
        with PREDICTION_LATENCY.time():
            clusters = model_holder.predict(X).tolist()

        # Calculate prediction time
        prediction_time = (datetime.now() - start_time).total_seconds() * 1000

        # Update metrics
        version = model_holder.version or "unknown"
        for cluster in clusters:
            PREDICTIONS_TOTAL.labels(
                model_version=version,
                cluster=str(cluster)
            ).inc()

        # Update cluster distribution
        unique, counts = np.unique(clusters, return_counts=True)
        for c, count in zip(unique, counts):
            CLUSTER_DISTRIBUTION.labels(cluster=str(c)).set(count)

        # Drift detection
        drift_score = 0.0
        drift_severity = "low"
        drift_warning = False

        if _drift_detector is not None:
            drift_result = _drift_detector.add_batch(X)
            if drift_result is not None:
                drift_score = drift_result.score
                drift_severity = drift_result.severity.value
                drift_warning = drift_result.requires_retraining or drift_result.requires_monitoring

                # Update drift metrics
                DATA_DRIFT_SCORE.set(drift_score)
                DRIFT_SEVERITY.set(_severity_to_int(drift_result.severity))
                RETRAINING_REQUIRED.set(1 if drift_result.requires_retraining else 0)

                if drift_result.details:
                    DRIFT_PSI_SCORE.set(drift_result.details.get("psi_score", 0))
                    DRIFT_KS_SCORE.set(drift_result.details.get("ks_score", 0))

                if drift_result.requires_retraining:
                    logger.warning(
                        "HIGH DRIFT DETECTED - Retraining required!",
                        drift_score=drift_score,
                        severity=drift_severity
                    )

        logger.info(
            "Prediction completed",
            n_samples=len(clusters),
            prediction_time_ms=prediction_time,
            drift_score=drift_score,
            drift_severity=drift_severity
        )

        return PredictionResponse(
            clusters=clusters,
            model_version=version,
            prediction_time_ms=prediction_time,
            drift_warning=drift_warning,
            drift_score=drift_score,
            drift_severity=drift_severity
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Prediction failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/drift/status", response_model=DriftResponse)
async def drift_status():
    """Get current drift detection status."""
    if _drift_detector is None:
        raise HTTPException(
            status_code=503,
            detail="Drift detector not initialized. POST to /drift/reference first."
        )

    result = _drift_detector.last_result
    if result is None:
        return DriftResponse(
            score=0.0,
            severity="unknown",
            requires_retraining=False,
            window_fill_ratio=_drift_detector.window_fill_ratio,
            details={"message": "Not enough data yet for drift detection"}
        )

    return DriftResponse(
        score=result.score,
        severity=result.severity.value,
        requires_retraining=result.requires_retraining,
        window_fill_ratio=_drift_detector.window_fill_ratio,
        details=result.details
    )


@router.post("/drift/reference")
async def set_reference_data(request: ReferenceDataRequest):
    """
    Set reference data for drift detection.

    This should be called with training data to establish baseline distribution.
    """
    try:
        reference_data = np.array(request.features)

        if len(reference_data.shape) != 2:
            raise HTTPException(
                status_code=400,
                detail="Reference data must be 2D array"
            )

        if reference_data.shape[1] != 128:
            raise HTTPException(
                status_code=400,
                detail=f"Expected 128 features, got {reference_data.shape[1]}"
            )

        if len(reference_data) < 100:
            raise HTTPException(
                status_code=400,
                detail="Need at least 100 samples for reference data"
            )

        initialize_drift_detector(reference_data)

        return {
            "status": "initialized",
            "n_samples": len(reference_data),
            "n_features": reference_data.shape[1]
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to set reference data", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/drift/reset")
async def reset_drift_window():
    """Reset the drift detection window."""
    if _drift_detector is None:
        raise HTTPException(
            status_code=503,
            detail="Drift detector not initialized"
        )

    _drift_detector.reset_window()
    return {"status": "window_reset"}


@router.get("/health/live", response_model=HealthResponse)
async def liveness(model_holder=Depends(get_model_holder)):
    """
    Kubernetes liveness probe.

    Returns healthy if the service is running.
    """
    return HealthResponse(
        status="alive",
        model_loaded=model_holder.is_loaded,
        model_version=model_holder.version,
        timestamp=datetime.now().isoformat()
    )


@router.get("/health/ready", response_model=HealthResponse)
async def readiness(model_holder=Depends(get_model_holder)):
    """
    Kubernetes readiness probe.

    Returns ready only if model is loaded.
    """
    if not model_holder.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )

    return HealthResponse(
        status="ready",
        model_loaded=True,
        model_version=model_holder.version,
        timestamp=datetime.now().isoformat()
    )


@router.get("/model/info", response_model=ModelInfoResponse)
async def model_info(model_holder=Depends(get_model_holder)):
    """Get information about the loaded model."""
    info = model_holder.get_info()
    return ModelInfoResponse(
        model_name=info.get("model_name") or settings.model_name,
        version=info.get("version"),
        alias=info.get("alias"),
        run_id=info.get("run_id"),
        loaded=info.get("loaded", False),
        has_scaler=info.get("has_scaler", False)
    )


@router.post("/reload", response_model=ReloadResponse)
async def reload_model(
    alias: Optional[str] = None,
    model_holder=Depends(get_model_holder)
):
    """
    Reload model from registry.

    Optionally specify a different alias to load.
    """
    previous_version = model_holder.version

    try:
        if alias:
            model_holder.load_model(alias=alias)
        else:
            model_holder.reload()

        new_version = model_holder.version

        # Update version metric
        MODEL_VERSION.labels(
            version=new_version or "unknown",
            alias=alias or settings.model_alias
        ).set(1)

        logger.info(
            "Model reloaded",
            previous_version=previous_version,
            new_version=new_version
        )

        return ReloadResponse(
            status="reloaded",
            previous_version=previous_version,
            new_version=new_version
        )

    except Exception as e:
        logger.error("Reload failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


def _severity_to_int(severity: DriftSeverity) -> int:
    """Convert severity to integer for Prometheus."""
    mapping = {
        DriftSeverity.LOW: 0,
        DriftSeverity.MEDIUM: 1,
        DriftSeverity.HIGH: 2,
        DriftSeverity.CRITICAL: 3
    }
    return mapping.get(severity, 0)
