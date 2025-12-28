"""FastAPI inference service for Gas Sensor clustering."""

import os
from contextlib import asynccontextmanager
from typing import Optional

import mlflow
import numpy as np
import structlog
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator

from src.config.settings import settings
from src.inference.endpoints import router
from src.inference.model_loader import ModelHolder

logger = structlog.get_logger()

# Global model holder
model_holder = ModelHolder()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting inference service")

    # Configure MLflow
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.mlflow_s3_endpoint_url
    if settings.aws_access_key_id:
        os.environ["AWS_ACCESS_KEY_ID"] = settings.aws_access_key_id
    if settings.aws_secret_access_key:
        os.environ["AWS_SECRET_ACCESS_KEY"] = settings.aws_secret_access_key

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    # Load model
    try:
        model_holder.load_model(
            model_name=settings.model_name,
            alias=settings.model_alias
        )
        logger.info(
            "Model loaded successfully",
            model_name=settings.model_name,
            alias=settings.model_alias,
            version=model_holder.version
        )
    except Exception as e:
        logger.warning(
            "Failed to load model on startup",
            error=str(e),
            model_name=settings.model_name
        )
        # Don't fail startup - model can be loaded later

    yield

    # Shutdown
    logger.info("Shutting down inference service")


# Create FastAPI app
app = FastAPI(
    title="Gas Sensor Clustering API",
    description="Inference service for Gas Sensor clustering with drift detection",
    version="1.0.0",
    lifespan=lifespan
)

# Add Prometheus instrumentation
Instrumentator().instrument(app).expose(app)

# Include routers
app.include_router(router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "Gas Sensor Clustering API",
        "version": "1.0.0",
        "model_loaded": model_holder.is_loaded,
        "model_version": model_holder.version
    }


# Export model_holder for use in endpoints
def get_model_holder() -> ModelHolder:
    """Get the model holder instance."""
    return model_holder
