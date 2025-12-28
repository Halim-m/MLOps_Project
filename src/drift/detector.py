"""Drift detection algorithms for monitoring data and model drift.

Implements multiple drift detection methods:
- Population Stability Index (PSI)
- Kolmogorov-Smirnov Test (KS-test)
- Maximum Mean Discrepancy (MMD) - simplified version

Drift Thresholds:
- High (>0.7): Immediate retraining required
- Medium (>0.5): Schedule retraining
- Low (<0.5): Continue monitoring
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import numpy as np
from scipy import stats
import structlog

logger = structlog.get_logger()


class DriftSeverity(Enum):
    """Drift severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class DriftResult:
    """Result of drift detection."""
    score: float
    severity: DriftSeverity
    method: str
    feature_scores: Optional[Dict[str, float]] = None
    details: Optional[Dict[str, Any]] = None

    @property
    def requires_retraining(self) -> bool:
        """Check if retraining is required based on severity."""
        return self.severity in (DriftSeverity.HIGH, DriftSeverity.CRITICAL)

    @property
    def requires_monitoring(self) -> bool:
        """Check if enhanced monitoring is needed."""
        return self.severity == DriftSeverity.MEDIUM


class DriftDetector:
    """
    Multi-method drift detector for monitoring data distribution changes.

    Uses ensemble of methods to detect drift:
    - PSI for overall distribution shift
    - KS-test for statistical significance
    - Feature-wise analysis for interpretability
    """

    def __init__(
        self,
        reference_data: np.ndarray,
        threshold_high: float = 0.7,
        threshold_medium: float = 0.5,
        n_bins: int = 10
    ):
        """
        Initialize drift detector with reference data.

        Args:
            reference_data: Reference/baseline data (training data distribution)
            threshold_high: Score above which triggers immediate retraining
            threshold_medium: Score above which triggers scheduled retraining
            n_bins: Number of bins for PSI calculation
        """
        self.reference_data = reference_data
        self.threshold_high = threshold_high
        self.threshold_medium = threshold_medium
        self.n_bins = n_bins

        # Pre-compute reference statistics
        self._reference_stats = self._compute_statistics(reference_data)
        self._reference_bins = self._compute_bins(reference_data)

        logger.info(
            "DriftDetector initialized",
            n_samples=len(reference_data),
            n_features=reference_data.shape[1] if len(reference_data.shape) > 1 else 1,
            threshold_high=threshold_high,
            threshold_medium=threshold_medium
        )

    def _compute_statistics(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute statistics for reference data."""
        return {
            "mean": np.mean(data, axis=0),
            "std": np.std(data, axis=0),
            "min": np.min(data, axis=0),
            "max": np.max(data, axis=0),
            "median": np.median(data, axis=0),
            "q25": np.percentile(data, 25, axis=0),
            "q75": np.percentile(data, 75, axis=0)
        }

    def _compute_bins(self, data: np.ndarray) -> List[np.ndarray]:
        """Compute bin edges for each feature."""
        bins = []
        n_features = data.shape[1] if len(data.shape) > 1 else 1

        for i in range(n_features):
            feature_data = data[:, i] if len(data.shape) > 1 else data
            # Use quantile-based bins for robustness
            bin_edges = np.percentile(
                feature_data,
                np.linspace(0, 100, self.n_bins + 1)
            )
            # Ensure unique bin edges
            bin_edges = np.unique(bin_edges)
            if len(bin_edges) < 3:
                bin_edges = np.array([feature_data.min(), feature_data.max()])
            bins.append(bin_edges)

        return bins

    def calculate_psi(
        self,
        current_data: np.ndarray,
        epsilon: float = 1e-10
    ) -> Tuple[float, Dict[int, float]]:
        """
        Calculate Population Stability Index (PSI).

        PSI measures how much a distribution has shifted from baseline.

        PSI interpretation:
        - PSI < 0.1: No significant change
        - 0.1 <= PSI < 0.2: Moderate change
        - PSI >= 0.2: Significant change

        We normalize to 0-1 scale for consistency with other metrics.

        Args:
            current_data: Current/production data
            epsilon: Small value to avoid division by zero

        Returns:
            Tuple of (overall_psi, feature_psi_dict)
        """
        n_features = current_data.shape[1] if len(current_data.shape) > 1 else 1
        feature_psis = {}

        for i in range(n_features):
            ref_feature = self.reference_data[:, i] if len(self.reference_data.shape) > 1 else self.reference_data
            cur_feature = current_data[:, i] if len(current_data.shape) > 1 else current_data

            bin_edges = self._reference_bins[i]

            ref_hist, _ = np.histogram(ref_feature, bins=bin_edges)
            cur_hist, _ = np.histogram(cur_feature, bins=bin_edges)

            ref_props = (ref_hist + epsilon) / (ref_hist.sum() + epsilon * len(ref_hist))
            cur_props = (cur_hist + epsilon) / (cur_hist.sum() + epsilon * len(cur_hist))

            psi = np.sum((cur_props - ref_props) * np.log(cur_props / ref_props))
            feature_psis[i] = float(psi)

        overall_psi = np.mean(list(feature_psis.values()))
        normalized_psi = min(overall_psi / 0.25, 1.0)

        return normalized_psi, feature_psis

    def calculate_ks_test(
        self,
        current_data: np.ndarray,
        alpha: float = 0.05
    ) -> Tuple[float, Dict[int, Tuple[float, float]]]:
        """
        Calculate Kolmogorov-Smirnov test for each feature.

        KS test measures the maximum difference between two CDFs.

        Args:
            current_data: Current/production data
            alpha: Significance level

        Returns:
            Tuple of (drift_score, feature_results)
            where feature_results is {feature_idx: (ks_statistic, p_value)}
        """
        n_features = current_data.shape[1] if len(current_data.shape) > 1 else 1
        feature_results = {}
        significant_drifts = 0
        total_ks = 0.0

        for i in range(n_features):
            ref_feature = self.reference_data[:, i] if len(self.reference_data.shape) > 1 else self.reference_data
            cur_feature = current_data[:, i] if len(current_data.shape) > 1 else current_data

            ks_stat, p_value = stats.ks_2samp(ref_feature, cur_feature)
            feature_results[i] = (float(ks_stat), float(p_value))
            total_ks += ks_stat

            if p_value < alpha:
                significant_drifts += 1

        proportion_drifted = significant_drifts / n_features
        avg_ks = total_ks / n_features
        drift_score = 0.6 * proportion_drifted + 0.4 * avg_ks

        return drift_score, feature_results

    def calculate_mean_shift(self, current_data: np.ndarray) -> Tuple[float, Dict[int, float]]:
        """
        Calculate normalized mean shift for each feature.

        Measures how much the mean has shifted relative to the standard deviation.

        Args:
            current_data: Current/production data

        Returns:
            Tuple of (overall_shift, feature_shifts)
        """
        n_features = current_data.shape[1] if len(current_data.shape) > 1 else 1
        feature_shifts = {}

        ref_mean = self._reference_stats["mean"]
        ref_std = self._reference_stats["std"]

        cur_mean = np.mean(current_data, axis=0)

        for i in range(n_features):
            if ref_std[i] > 0:
                shift = abs(cur_mean[i] - ref_mean[i]) / ref_std[i]
            else:
                shift = 0.0 if cur_mean[i] == ref_mean[i] else 1.0
            feature_shifts[i] = min(shift / 3.0, 1.0)

        overall_shift = np.mean(list(feature_shifts.values()))

        return overall_shift, feature_shifts

    def detect(self, current_data: np.ndarray) -> DriftResult:
        """
        Detect drift using ensemble of methods.

        Args:
            current_data: Current/production data to check for drift

        Returns:
            DriftResult with score, severity, and details
        """
        if len(current_data) < 10:
            logger.warning("Insufficient data for drift detection", n_samples=len(current_data))
            return DriftResult(
                score=0.0,
                severity=DriftSeverity.LOW,
                method="insufficient_data",
                details={"error": "Need at least 10 samples for drift detection"}
            )

        psi_score, psi_features = self.calculate_psi(current_data)
        ks_score, ks_features = self.calculate_ks_test(current_data)
        mean_shift, shift_features = self.calculate_mean_shift(current_data)

        ensemble_score = 0.4 * psi_score + 0.4 * ks_score + 0.2 * mean_shift

        if ensemble_score >= self.threshold_high:
            severity = DriftSeverity.HIGH
        elif ensemble_score >= self.threshold_medium:
            severity = DriftSeverity.MEDIUM
        else:
            severity = DriftSeverity.LOW

        feature_scores = {
            i: (psi_features.get(i, 0) + ks_features.get(i, (0, 1))[0] + shift_features.get(i, 0)) / 3
            for i in range(len(psi_features))
        }
        top_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)[:5]

        result = DriftResult(
            score=float(ensemble_score),
            severity=severity,
            method="ensemble",
            feature_scores={f"feature_{k}": v for k, v in feature_scores.items()},
            details={
                "psi_score": float(psi_score),
                "ks_score": float(ks_score),
                "mean_shift_score": float(mean_shift),
                "top_drifting_features": [
                    {"feature": f"feature_{idx}", "score": score}
                    for idx, score in top_features
                ],
                "thresholds": {
                    "high": self.threshold_high,
                    "medium": self.threshold_medium
                }
            }
        )

        logger.info(
            "Drift detection completed",
            score=result.score,
            severity=result.severity.value,
            psi=psi_score,
            ks=ks_score,
            requires_retraining=result.requires_retraining
        )

        return result


class WindowedDriftDetector:
    """
    Drift detector that maintains a sliding window of recent predictions.

    Useful for streaming/real-time drift detection.
    """

    def __init__(
        self,
        reference_data: np.ndarray,
        window_size: int = 500,
        threshold_high: float = 0.7,
        threshold_medium: float = 0.5
    ):
        """
        Initialize windowed drift detector.

        Args:
            reference_data: Reference/baseline data
            window_size: Size of sliding window for current data
            threshold_high: High drift threshold
            threshold_medium: Medium drift threshold
        """
        self.detector = DriftDetector(
            reference_data,
            threshold_high=threshold_high,
            threshold_medium=threshold_medium
        )
        self.window_size = window_size
        self._window: List[np.ndarray] = []
        self._last_result: Optional[DriftResult] = None

    def add_sample(self, sample: np.ndarray) -> Optional[DriftResult]:
        """
        Add a sample to the window and check for drift if window is full.

        Args:
            sample: Single sample (1D array of features)

        Returns:
            DriftResult if window is full, None otherwise
        """
        self._window.append(sample)

        # Keep window at max size
        if len(self._window) > self.window_size:
            self._window.pop(0)

        # Only detect when window is full
        if len(self._window) >= self.window_size:
            current_data = np.array(self._window)
            self._last_result = self.detector.detect(current_data)
            return self._last_result

        return None

    def add_batch(self, samples: np.ndarray) -> Optional[DriftResult]:
        """
        Add a batch of samples and check for drift.

        Args:
            samples: Batch of samples (2D array)

        Returns:
            DriftResult if enough data, None otherwise
        """
        for sample in samples:
            self._window.append(sample)

        # Keep window at max size
        while len(self._window) > self.window_size:
            self._window.pop(0)

        # Detect if we have enough data
        if len(self._window) >= min(100, self.window_size):
            current_data = np.array(self._window)
            self._last_result = self.detector.detect(current_data)
            return self._last_result

        return None

    @property
    def last_result(self) -> Optional[DriftResult]:
        """Get the last drift detection result."""
        return self._last_result

    @property
    def window_fill_ratio(self) -> float:
        """Get current window fill ratio."""
        return len(self._window) / self.window_size

    def reset_window(self):
        """Clear the current window."""
        self._window = []
        self._last_result = None
