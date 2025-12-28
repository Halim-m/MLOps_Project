"""Real-time stream simulator for gas sensor data.

Sends data in sliding windows to inference service and monitors drift.
Automatically triggers retraining when drift threshold is exceeded.
"""

import os
import sys
import time
import json
import argparse
import subprocess
from datetime import datetime
from typing import Optional, Dict, Any
from dataclasses import dataclass
from urllib.request import Request, urlopen
from urllib.error import URLError

import numpy as np
import structlog

from src.data.gas_sensor_loader import load_gas_sensor_data, GasSensorData
from src.config.settings import settings

logger = structlog.get_logger()


@dataclass
class StreamConfig:
    """Configuration for stream simulation."""
    inference_url: str = "http://localhost:8000"
    window_size: int = 100  # samples per window
    slide_size: int = 50    # slide between windows
    delay_seconds: float = 2.0  # delay between windows
    drift_threshold_high: float = 0.7
    drift_threshold_medium: float = 0.5
    auto_retrain: bool = True
    retraining_cooldown: int = 300  # 5 minutes


class StreamSimulator:
    """
    Real-time stream simulator for gas sensor data.

    Sends windowed data to inference service and monitors drift.
    """

    def __init__(self, config: StreamConfig):
        self.config = config
        self._data: Optional[GasSensorData] = None
        self._last_retrain_time: float = 0
        self._retraining_in_progress: bool = False
        self._total_predictions: int = 0
        self._drift_events: int = 0
        self._retraining_count: int = 0

    def _http_request(self, url: str, data: Optional[dict] = None) -> dict:
        """Make HTTP request to inference service."""
        try:
            if data:
                req = Request(
                    url,
                    data=json.dumps(data).encode(),
                    headers={'Content-Type': 'application/json'}
                )
            else:
                req = Request(url)

            with urlopen(req, timeout=30) as response:
                return json.loads(response.read())
        except URLError as e:
            logger.error("HTTP request failed", url=url, error=str(e))
            raise

    def load_data(self) -> None:
        """Load gas sensor dataset."""
        logger.info("Loading gas sensor data...")
        self._data = load_gas_sensor_data()
        logger.info(
            "Data loaded",
            n_samples=self._data.n_samples,
            n_batches=len(np.unique(self._data.batch_ids))
        )

    def initialize_drift_detector(self) -> None:
        """Initialize drift detector with reference data from first batches."""
        if self._data is None:
            raise ValueError("Data not loaded")

        # Use first 2 batches as reference data
        ref_data = self._data.get_batches_range(1, 2)

        logger.info(
            "Initializing drift detector with reference data",
            n_samples=ref_data.n_samples
        )

        url = f"{self.config.inference_url}/drift/reference"
        response = self._http_request(url, {"features": ref_data.features.tolist()})

        logger.info("Drift detector initialized", response=response)

    def check_service_health(self) -> bool:
        """Check if inference service is ready."""
        try:
            url = f"{self.config.inference_url}/health/ready"
            response = self._http_request(url)
            return response.get("status") == "ready"
        except Exception as e:
            logger.warning("Health check failed", error=str(e))
            return False

    def trigger_retraining(self, drift_score: float, reason: str = "drift") -> None:
        """Trigger Kubernetes retraining job."""
        current_time = time.time()

        # Check cooldown
        if current_time - self._last_retrain_time < self.config.retraining_cooldown:
            remaining = self.config.retraining_cooldown - (current_time - self._last_retrain_time)
            logger.info(
                "Retraining cooldown active",
                remaining_seconds=int(remaining)
            )
            return

        if self._retraining_in_progress:
            logger.info("Retraining already in progress")
            return

        self._retraining_in_progress = True
        self._last_retrain_time = current_time

        logger.warning(
            "TRIGGERING RETRAINING",
            drift_score=drift_score,
            reason=reason
        )

        # Create unique job name (K8s requires lowercase, alphanumeric, - or .)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        reason_clean = reason.replace("_", "-").lower()
        job_name = f"retrain-{reason_clean}-{timestamp}"

        # Generate job manifest
        job_manifest = f"""apiVersion: batch/v1
kind: Job
metadata:
  name: {job_name}
  namespace: gas-sensor-mlops
  labels:
    app: auto-retraining
    reason: {reason}
spec:
  backoffLimit: 2
  ttlSecondsAfterFinished: 3600
  template:
    metadata:
      labels:
        app: auto-retraining
    spec:
      restartPolicy: Never
      initContainers:
        - name: wait-for-mlflow
          image: busybox:1.36
          command: ["sh", "-c", "until nc -z mlflow-server 5000; do sleep 2; done"]
      containers:
        - name: retrainer
          image: gas-sensor-training:latest
          imagePullPolicy: Never
          command: ["python", "-m", "src.retraining.auto_retrain"]
          args: ["--reason={reason}", "--drift-score={drift_score}", "--auto-promote"]
          envFrom:
            - configMapRef:
                name: app-config
          env:
            - name: AWS_ACCESS_KEY_ID
              valueFrom:
                secretKeyRef:
                  name: minio-secret
                  key: root-user
            - name: AWS_SECRET_ACCESS_KEY
              valueFrom:
                secretKeyRef:
                  name: minio-secret
                  key: root-password
          resources:
            requests:
              memory: "1Gi"
              cpu: "500m"
            limits:
              memory: "2Gi"
              cpu: "1000m"
"""

        # Apply job via kubectl
        try:
            proc = subprocess.run(
                ["kubectl", "apply", "-f", "-"],
                input=job_manifest,
                capture_output=True,
                text=True,
                timeout=30
            )

            if proc.returncode == 0:
                logger.info("Retraining job created", job_name=job_name)
                self._retraining_count += 1
            else:
                logger.error("Failed to create retraining job", error=proc.stderr)

        except subprocess.TimeoutExpired:
            logger.error("kubectl command timed out")
        except FileNotFoundError:
            logger.error("kubectl not found")
        finally:
            self._retraining_in_progress = False

    def send_window(self, features: np.ndarray) -> Dict[str, Any]:
        """Send a window of data to inference service."""
        url = f"{self.config.inference_url}/predict"
        response = self._http_request(url, {"features": features.tolist()})
        return response

    def run(self, batches: Optional[range] = None) -> None:
        """
        Run the stream simulation.

        Args:
            batches: Range of batch IDs to process (default: 3-10 for drift simulation)
        """
        if self._data is None:
            self.load_data()

        # Default: use batches 3-10 (after reference data)
        if batches is None:
            batches = range(3, 11)

        # Get data for specified batches
        all_batches = []
        for batch_id in batches:
            try:
                batch_data = self._data.get_batch(batch_id)
                all_batches.append(batch_data)
                logger.info(f"Loaded batch {batch_id}: {batch_data.n_samples} samples")
            except Exception as e:
                logger.warning(f"Could not load batch {batch_id}: {e}")

        if not all_batches:
            logger.error("No data to process")
            return

        # Concatenate all batch features
        all_features = np.vstack([b.features for b in all_batches])
        total_samples = len(all_features)

        logger.info(
            "Starting stream simulation",
            total_samples=total_samples,
            window_size=self.config.window_size,
            slide_size=self.config.slide_size,
            delay=self.config.delay_seconds
        )

        # Calculate number of windows
        n_windows = (total_samples - self.config.window_size) // self.config.slide_size + 1

        print("\n" + "="*70)
        print("REAL-TIME STREAM SIMULATION")
        print("="*70)
        print(f"Total samples: {total_samples}")
        print(f"Window size: {self.config.window_size}")
        print(f"Slide size: {self.config.slide_size}")
        print(f"Expected windows: {n_windows}")
        print(f"Auto-retrain: {self.config.auto_retrain}")
        print("="*70 + "\n")

        start_time = time.time()

        for window_idx in range(n_windows):
            start_idx = window_idx * self.config.slide_size
            end_idx = start_idx + self.config.window_size

            if end_idx > total_samples:
                break

            window_data = all_features[start_idx:end_idx]

            try:
                response = self.send_window(window_data)

                self._total_predictions += len(response.get("clusters", []))
                drift_score = response.get("drift_score", 0)
                drift_severity = response.get("drift_severity", "low")
                drift_warning = response.get("drift_warning", False)

                # Calculate progress
                progress = (window_idx + 1) / n_windows * 100
                elapsed = time.time() - start_time

                # Status display
                status_icon = "🟢" if drift_severity == "low" else ("🟡" if drift_severity == "medium" else "🔴")

                print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                      f"Window {window_idx+1:3d}/{n_windows} | "
                      f"Samples {start_idx:5d}-{end_idx:5d} | "
                      f"Drift: {drift_score:.4f} {status_icon} {drift_severity.upper():6s} | "
                      f"Progress: {progress:5.1f}%")

                # Handle drift
                if drift_warning:
                    self._drift_events += 1

                    if drift_severity == "high" and self.config.auto_retrain:
                        print(f"\n{'!'*70}")
                        print(f"HIGH DRIFT DETECTED! Score: {drift_score:.4f}")
                        print(f"Triggering automatic retraining...")
                        print(f"{'!'*70}\n")

                        self.trigger_retraining(drift_score, "high_drift")

            except Exception as e:
                logger.error("Window processing failed", window=window_idx, error=str(e))
                print(f"[ERROR] Window {window_idx}: {e}")

            # Delay between windows
            time.sleep(self.config.delay_seconds)

        # Final summary
        total_time = time.time() - start_time
        print("\n" + "="*70)
        print("SIMULATION COMPLETE")
        print("="*70)
        print(f"Total time: {total_time:.1f}s")
        print(f"Windows processed: {n_windows}")
        print(f"Total predictions: {self._total_predictions}")
        print(f"Drift events: {self._drift_events}")
        print(f"Retraining triggered: {self._retraining_count}")
        print("="*70 + "\n")

    def run_with_artificial_drift(self) -> None:
        """
        Run simulation with artificial drift injection.

        First sends normal data, then gradually injects drift.
        """
        if self._data is None:
            self.load_data()

        # Phase 1: Normal data (batches 3-5)
        print("\n" + "="*70)
        print("PHASE 1: NORMAL DATA (Batches 3-5)")
        print("="*70)

        normal_data = self._data.get_batches_range(3, 5)
        self._stream_data(normal_data.features, phase="normal")

        # Phase 2: Gradual drift (batches 6-8)
        print("\n" + "="*70)
        print("PHASE 2: GRADUAL DRIFT (Batches 6-8)")
        print("="*70)

        drift_data = self._data.get_batches_range(6, 8)
        self._stream_data(drift_data.features, phase="drift")

        # Phase 3: Heavy drift (batches 9-10) with artificial noise
        print("\n" + "="*70)
        print("PHASE 3: HEAVY DRIFT (Batches 9-10 + Noise)")
        print("="*70)

        heavy_data = self._data.get_batches_range(9, 10)
        # Add artificial drift
        noise = np.random.randn(*heavy_data.features.shape) * 2
        drifted_features = heavy_data.features + noise
        self._stream_data(drifted_features, phase="heavy_drift")

    def _stream_data(self, features: np.ndarray, phase: str = "unknown") -> None:
        """Stream a set of features to inference service."""
        n_samples = len(features)
        n_windows = (n_samples - self.config.window_size) // self.config.slide_size + 1

        for window_idx in range(n_windows):
            start_idx = window_idx * self.config.slide_size
            end_idx = start_idx + self.config.window_size

            if end_idx > n_samples:
                break

            window_data = features[start_idx:end_idx]

            try:
                response = self.send_window(window_data)

                drift_score = response.get("drift_score", 0)
                drift_severity = response.get("drift_severity", "low")
                drift_warning = response.get("drift_warning", False)

                status_icon = "🟢" if drift_severity == "low" else ("🟡" if drift_severity == "medium" else "🔴")

                print(f"[{phase.upper():12s}] Window {window_idx+1:3d}/{n_windows} | "
                      f"Drift: {drift_score:.4f} {status_icon} | "
                      f"Severity: {drift_severity}")

                if drift_severity == "high" and self.config.auto_retrain:
                    self._drift_events += 1
                    print(f"\n>>> HIGH DRIFT DETECTED! Triggering retraining... <<<\n")
                    self.trigger_retraining(drift_score, f"{phase}_drift")

            except Exception as e:
                print(f"[ERROR] {e}")

            time.sleep(self.config.delay_seconds)


def main():
    """Main entry point for stream simulator."""
    parser = argparse.ArgumentParser(description="Real-time stream simulator")
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="Inference service URL"
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=100,
        help="Window size (samples)"
    )
    parser.add_argument(
        "--slide-size",
        type=int,
        default=50,
        help="Slide size between windows"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Delay between windows (seconds)"
    )
    parser.add_argument(
        "--no-retrain",
        action="store_true",
        help="Disable automatic retraining"
    )
    parser.add_argument(
        "--artificial-drift",
        action="store_true",
        help="Use artificial drift injection mode"
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=300,
        help="Retraining cooldown (seconds)"
    )

    args = parser.parse_args()

    config = StreamConfig(
        inference_url=args.url,
        window_size=args.window_size,
        slide_size=args.slide_size,
        delay_seconds=args.delay,
        auto_retrain=not args.no_retrain,
        retraining_cooldown=args.cooldown
    )

    simulator = StreamSimulator(config)

    # Wait for service to be ready
    print("Waiting for inference service...")
    for i in range(30):
        if simulator.check_service_health():
            print("Inference service is ready!")
            break
        time.sleep(2)
    else:
        print("ERROR: Inference service not available")
        sys.exit(1)

    # Load data and initialize
    simulator.load_data()
    simulator.initialize_drift_detector()

    # Run simulation
    if args.artificial_drift:
        simulator.run_with_artificial_drift()
    else:
        simulator.run()


if __name__ == "__main__":
    main()
