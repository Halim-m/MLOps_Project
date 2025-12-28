FROM python:3.12-slim as base

LABEL maintainer="MLOps Pipeline"
LABEL description="Base image for Gas Sensor MLOps services"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 appuser

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements/base.txt /app/requirements/base.txt

# Install base dependencies
RUN pip install --no-cache-dir -r /app/requirements/base.txt

# Copy source code
COPY src/ /app/src/

# Change ownership
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser
