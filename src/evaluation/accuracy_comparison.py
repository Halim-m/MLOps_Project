"""
Accuracy comparison between static and dynamic (drift-aware) models.

Compares:
1. Static Model: Trained once on initial batches, never updated
2. Dynamic Model: Updated when drift is detected (our system)

Uses true labels from the dataset to calculate clustering accuracy.
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score,
    v_measure_score,
    accuracy_score
)
from scipy.optimize import linear_sum_assignment
import structlog

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.gas_sensor_loader import load_gas_sensor_data, GasSensorData
from src.drift.detector import DriftDetector, DriftSeverity

logger = structlog.get_logger()


def cluster_accuracy(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """
    Calculate clustering accuracy using Hungarian algorithm.

    Maps predicted clusters to true labels optimally and calculates accuracy.
    """
    # Handle noise points (-1 in DBSCAN)
    mask = pred_labels != -1
    if mask.sum() == 0:
        return 0.0

    true_labels = true_labels[mask]
    pred_labels = pred_labels[mask]

    # Get unique labels
    true_unique = np.unique(true_labels)
    pred_unique = np.unique(pred_labels)

    # Build confusion matrix
    n_true = len(true_unique)
    n_pred = len(pred_unique)

    # Create mapping
    true_map = {label: i for i, label in enumerate(true_unique)}
    pred_map = {label: i for i, label in enumerate(pred_unique)}

    # Cost matrix (negative because we want to maximize matches)
    cost_matrix = np.zeros((n_pred, n_true))

    for i, t in enumerate(true_labels):
        p = pred_labels[i]
        cost_matrix[pred_map[p], true_map[t]] += 1

    # Hungarian algorithm to find optimal assignment
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)

    # Calculate accuracy
    total_correct = cost_matrix[row_ind, col_ind].sum()
    accuracy = total_correct / len(true_labels)

    return accuracy


@dataclass
class EvaluationResult:
    """Result of model evaluation on a batch."""
    batch_id: int
    accuracy: float
    ari: float  # Adjusted Rand Index
    nmi: float  # Normalized Mutual Information
    homogeneity: float
    completeness: float
    v_measure: float
    n_samples: int
    n_clusters_pred: int
    n_clusters_true: int
    drift_score: float = 0.0
    model_retrained: bool = False


class AccuracyComparison:
    """
    Compare static vs dynamic model accuracy over time.
    """

    def __init__(
        self,
        n_clusters: int = 6,  # 6 gas types in dataset
        drift_threshold: float = 0.7,
        reference_batches: Tuple[int, int] = (1, 2)
    ):
        self.n_clusters = n_clusters
        self.drift_threshold = drift_threshold
        self.reference_batches = reference_batches
        self.data: Optional[GasSensorData] = None

    def load_data(self) -> None:
        """Load gas sensor dataset."""
        logger.info("Loading gas sensor data...")
        self.data = load_gas_sensor_data()
        logger.info(
            "Data loaded",
            n_samples=self.data.n_samples,
            n_features=self.data.n_features,
            unique_labels=np.unique(self.data.labels).tolist()
        )

    def train_model(self, X: np.ndarray) -> Tuple[KMeans, StandardScaler]:
        """Train K-Means model on data."""
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        model.fit(X_scaled)

        return model, scaler

    def evaluate_model(
        self,
        model: KMeans,
        scaler: StandardScaler,
        X: np.ndarray,
        y_true: np.ndarray,
        batch_id: int,
        drift_score: float = 0.0,
        retrained: bool = False
    ) -> EvaluationResult:
        """Evaluate model on a batch."""
        X_scaled = scaler.transform(X)
        y_pred = model.predict(X_scaled)

        # Calculate metrics
        acc = cluster_accuracy(y_true, y_pred)
        ari = adjusted_rand_score(y_true, y_pred)
        nmi = normalized_mutual_info_score(y_true, y_pred)
        homogeneity = homogeneity_score(y_true, y_pred)
        completeness = completeness_score(y_true, y_pred)
        v_measure = v_measure_score(y_true, y_pred)

        return EvaluationResult(
            batch_id=batch_id,
            accuracy=acc,
            ari=ari,
            nmi=nmi,
            homogeneity=homogeneity,
            completeness=completeness,
            v_measure=v_measure,
            n_samples=len(X),
            n_clusters_pred=len(np.unique(y_pred)),
            n_clusters_true=len(np.unique(y_true)),
            drift_score=drift_score,
            model_retrained=retrained
        )

    def run_static_evaluation(self) -> List[EvaluationResult]:
        """
        Evaluate static model (trained once, never updated).
        """
        if self.data is None:
            self.load_data()

        logger.info("Running STATIC model evaluation...")

        # Train on reference batches
        ref_data = self.data.get_batches_range(*self.reference_batches)
        model, scaler = self.train_model(ref_data.features)

        logger.info(
            "Static model trained",
            reference_batches=self.reference_batches,
            n_samples=ref_data.n_samples
        )

        results = []
        all_batches = sorted(np.unique(self.data.batch_ids))

        for batch_id in all_batches:
            batch_data = self.data.get_batch(batch_id)

            result = self.evaluate_model(
                model, scaler,
                batch_data.features,
                batch_data.labels,
                batch_id
            )
            results.append(result)

            logger.info(
                f"Static - Batch {batch_id}",
                accuracy=f"{result.accuracy:.4f}",
                ari=f"{result.ari:.4f}",
                nmi=f"{result.nmi:.4f}"
            )

        return results

    def run_dynamic_evaluation(self) -> List[EvaluationResult]:
        """
        Evaluate dynamic model (updated when drift detected).
        """
        if self.data is None:
            self.load_data()

        logger.info("Running DYNAMIC model evaluation...")

        # Train initial model on reference batches
        ref_data = self.data.get_batches_range(*self.reference_batches)
        model, scaler = self.train_model(ref_data.features)

        # Initialize drift detector
        drift_detector = DriftDetector(
            reference_data=scaler.transform(ref_data.features),
            threshold_high=self.drift_threshold
        )

        logger.info(
            "Dynamic model initialized",
            reference_batches=self.reference_batches,
            n_samples=ref_data.n_samples
        )

        results = []
        all_batches = sorted(np.unique(self.data.batch_ids))
        training_data = ref_data.features.copy()
        training_labels = ref_data.labels.copy()
        retrain_count = 0

        for batch_id in all_batches:
            batch_data = self.data.get_batch(batch_id)
            X_scaled = scaler.transform(batch_data.features)

            # Check drift
            drift_result = drift_detector.detect(X_scaled)
            drift_score = drift_result.score

            # Retrain if high drift
            retrained = False
            if drift_result.severity == DriftSeverity.HIGH and batch_id > self.reference_batches[1]:
                logger.warning(
                    f"HIGH DRIFT detected at batch {batch_id}",
                    drift_score=f"{drift_score:.4f}"
                )

                # Add recent data to training set (sliding window approach)
                training_data = np.vstack([training_data[-5000:], batch_data.features])
                training_labels = np.concatenate([training_labels[-5000:], batch_data.labels])

                # Retrain model
                model, scaler = self.train_model(training_data)

                # Update drift detector reference
                drift_detector = DriftDetector(
                    reference_data=scaler.transform(training_data[-2000:]),
                    threshold_high=self.drift_threshold
                )

                retrained = True
                retrain_count += 1

                logger.info(f"Model retrained (count: {retrain_count})")

            # Evaluate
            result = self.evaluate_model(
                model, scaler,
                batch_data.features,
                batch_data.labels,
                batch_id,
                drift_score=drift_score,
                retrained=retrained
            )
            results.append(result)

            # Accumulate data for future retraining
            if batch_id > self.reference_batches[1]:
                training_data = np.vstack([training_data, batch_data.features])
                training_labels = np.concatenate([training_labels, batch_data.labels])

            status = "RETRAINED" if retrained else ""
            logger.info(
                f"Dynamic - Batch {batch_id} {status}",
                accuracy=f"{result.accuracy:.4f}",
                drift=f"{drift_score:.4f}",
                ari=f"{result.ari:.4f}"
            )

        logger.info(f"Total retraining count: {retrain_count}")
        return results

    def plot_comparison(
        self,
        static_results: List[EvaluationResult],
        dynamic_results: List[EvaluationResult],
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot comparison between static and dynamic models.
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Static vs Dynamic Model Comparison\n(Gas Sensor Drift Dataset)', fontsize=14, fontweight='bold')

        batches = [r.batch_id for r in static_results]
        static_acc = [r.accuracy for r in static_results]
        dynamic_acc = [r.accuracy for r in dynamic_results]
        static_ari = [r.ari for r in static_results]
        dynamic_ari = [r.ari for r in dynamic_results]
        static_nmi = [r.nmi for r in static_results]
        dynamic_nmi = [r.nmi for r in dynamic_results]
        drift_scores = [r.drift_score for r in dynamic_results]
        retrain_points = [r.batch_id for r in dynamic_results if r.model_retrained]

        # Plot 1: Accuracy over batches
        ax1 = axes[0, 0]
        ax1.plot(batches, static_acc, 'r-o', label='Static Model', linewidth=2, markersize=8)
        ax1.plot(batches, dynamic_acc, 'g-s', label='Dynamic Model (Ours)', linewidth=2, markersize=8)

        # Mark retraining points
        for rp in retrain_points:
            idx = batches.index(rp)
            ax1.axvline(x=rp, color='blue', linestyle='--', alpha=0.5)
            ax1.plot(rp, dynamic_acc[idx], 'b^', markersize=12, label='Retrain' if rp == retrain_points[0] else '')

        ax1.set_xlabel('Batch ID (Time →)', fontsize=11)
        ax1.set_ylabel('Clustering Accuracy', fontsize=11)
        ax1.set_title('Accuracy Over Time', fontsize=12, fontweight='bold')
        ax1.legend(loc='lower left')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)

        # Plot 2: ARI comparison
        ax2 = axes[0, 1]
        ax2.plot(batches, static_ari, 'r-o', label='Static Model', linewidth=2, markersize=8)
        ax2.plot(batches, dynamic_ari, 'g-s', label='Dynamic Model', linewidth=2, markersize=8)
        ax2.set_xlabel('Batch ID (Time →)', fontsize=11)
        ax2.set_ylabel('Adjusted Rand Index', fontsize=11)
        ax2.set_title('ARI Over Time', fontsize=12, fontweight='bold')
        ax2.legend(loc='lower left')
        ax2.grid(True, alpha=0.3)

        # Plot 3: Drift score with accuracy overlay
        ax3 = axes[1, 0]
        ax3_twin = ax3.twinx()

        line1 = ax3.plot(batches, drift_scores, 'b-', label='Drift Score', linewidth=2)
        ax3.axhline(y=self.drift_threshold, color='red', linestyle='--', label=f'Threshold ({self.drift_threshold})')
        ax3.fill_between(batches, 0, drift_scores, alpha=0.3)

        line2 = ax3_twin.plot(batches, dynamic_acc, 'g-s', label='Dynamic Accuracy', linewidth=2)
        line3 = ax3_twin.plot(batches, static_acc, 'r-o', label='Static Accuracy', linewidth=2)

        ax3.set_xlabel('Batch ID (Time →)', fontsize=11)
        ax3.set_ylabel('Drift Score', fontsize=11, color='blue')
        ax3_twin.set_ylabel('Accuracy', fontsize=11, color='green')
        ax3.set_title('Drift Score vs Accuracy', fontsize=12, fontweight='bold')

        lines = line1 + line2 + line3
        labels = [l.get_label() for l in lines]
        ax3.legend(lines, labels, loc='lower left')
        ax3.grid(True, alpha=0.3)

        # Plot 4: Summary bar chart
        ax4 = axes[1, 1]

        metrics = ['Accuracy', 'ARI', 'NMI', 'V-Measure']
        static_means = [
            np.mean(static_acc),
            np.mean(static_ari),
            np.mean(static_nmi),
            np.mean([r.v_measure for r in static_results])
        ]
        dynamic_means = [
            np.mean(dynamic_acc),
            np.mean(dynamic_ari),
            np.mean(dynamic_nmi),
            np.mean([r.v_measure for r in dynamic_results])
        ]

        x = np.arange(len(metrics))
        width = 0.35

        bars1 = ax4.bar(x - width/2, static_means, width, label='Static Model', color='red', alpha=0.7)
        bars2 = ax4.bar(x + width/2, dynamic_means, width, label='Dynamic Model', color='green', alpha=0.7)

        ax4.set_ylabel('Score', fontsize=11)
        ax4.set_title('Average Metrics Comparison', fontsize=12, fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(metrics)
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for bar, val in zip(bars1, static_means):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        for bar, val in zip(bars2, dynamic_means):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")

        plt.show()

        # Print summary
        print("\n" + "="*70)
        print("ACCURACY COMPARISON SUMMARY")
        print("="*70)
        print(f"\n{'Metric':<20} {'Static Model':<15} {'Dynamic Model':<15} {'Improvement':<15}")
        print("-"*70)

        for i, metric in enumerate(metrics):
            improvement = dynamic_means[i] - static_means[i]
            pct = (improvement / static_means[i] * 100) if static_means[i] > 0 else 0
            print(f"{metric:<20} {static_means[i]:<15.4f} {dynamic_means[i]:<15.4f} {improvement:+.4f} ({pct:+.1f}%)")

        print("-"*70)
        print(f"\nRetraining triggered: {len(retrain_points)} times")
        print(f"Batches with retraining: {retrain_points}")

        # Calculate per-batch improvement
        improvements = [d - s for s, d in zip(static_acc, dynamic_acc)]
        print(f"\nPer-batch accuracy improvement:")
        for i, (batch, imp) in enumerate(zip(batches, improvements)):
            marker = "↑" if imp > 0 else "↓" if imp < 0 else "="
            print(f"  Batch {batch}: {marker} {imp:+.4f}")

        print("="*70)


def main():
    """Run the comparison."""
    comparison = AccuracyComparison(
        n_clusters=6,  # 6 gas types
        drift_threshold=0.7,
        reference_batches=(1, 2)
    )

    # Load data
    comparison.load_data()

    # Run evaluations
    print("\n" + "="*70)
    print("STATIC MODEL EVALUATION")
    print("="*70)
    static_results = comparison.run_static_evaluation()

    print("\n" + "="*70)
    print("DYNAMIC MODEL EVALUATION")
    print("="*70)
    dynamic_results = comparison.run_dynamic_evaluation()

    # Plot comparison
    comparison.plot_comparison(
        static_results,
        dynamic_results,
        save_path="accuracy_comparison.png"
    )


if __name__ == "__main__":
    main()
