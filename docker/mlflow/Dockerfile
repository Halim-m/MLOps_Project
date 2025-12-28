FROM python:3.12-slim

LABEL maintainer="MLOps Pipeline"
LABEL description="MLflow Server with S3 (MinIO) support"

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install MLflow and dependencies
RUN pip install --no-cache-dir \
    mlflow==2.19.0 \
    psycopg2-binary==2.9.10 \
    boto3==1.35.0

# Create non-root user
RUN useradd -m -u 1000 mlflow
USER mlflow

# Expose port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

# Default command
ENTRYPOINT ["mlflow", "server"]
CMD ["--host", "0.0.0.0", "--port", "5000"]
