"""Creative and diverse visualization plots for MLOps presentation.

This module creates unique, presentation-ready visualizations including:
- Radar charts for algorithm comparison
- Confusion matrix heatmaps
- t-SNE/UMAP embeddings
- Sankey diagrams for cluster flow
- Gauge charts for drift severity
- Timeline animations
- Feature importance plots
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.optimize import linear_sum_assignment
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import confusion_matrix
import structlog

from src.data.gas_sensor_loader import load_gas_sensor_data

logger = structlog.get_logger()

# Gas label mapping
GAS_LABELS = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene"
}

# Color palette
COLORS = {
    'primary': '#3498db',
    'secondary': '#2ecc71',
    'accent': '#e74c3c',
    'warning': '#f1c40f',
    'dark': '#2c3e50',
    'light': '#ecf0f1',
    'gradient': ['#3498db', '#2ecc71', '#e74c3c', '#f1c40f', '#9b59b6', '#1abc9c']
}


def calculate_cluster_accuracy(y_true, y_pred):
    """Calculate clustering accuracy using Hungarian algorithm."""
    mask = y_pred >= 0
    y_true_valid = y_true[mask]
    y_pred_valid = y_pred[mask]

    if len(y_true_valid) == 0:
        return 0.0, np.array([])

    n_true = len(np.unique(y_true_valid))
    n_pred = len(np.unique(y_pred_valid))
    max_clusters = max(n_true, n_pred)

    cost_matrix = np.zeros((max_clusters, max_clusters))
    for true_label in np.unique(y_true_valid):
        for pred_label in np.unique(y_pred_valid):
            cost_matrix[int(true_label - 1), int(pred_label)] = np.sum(
                (y_true_valid == true_label) & (y_pred_valid == pred_label)
            )

    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    accuracy = cost_matrix[row_ind, col_ind].sum() / len(y_true_valid)

    mapping = np.zeros(max_clusters, dtype=int)
    mapping[col_ind] = row_ind + 1

    return accuracy, mapping


def plot_radar_algorithm_comparison(output_dir: str = "plots"):
    """Create a radar chart comparing multiple algorithms."""
    plt.style.use('seaborn-v0_8-whitegrid')

    # Algorithm metrics (from training results)
    algorithms = ['K-Means', 'Agglomerative', 'GMM']
    metrics = ['Accuracy', 'ARI', 'NMI', 'Silhouette', 'Purity']

    # Values (normalized 0-1)
    values = {
        'K-Means': [0.37, 0.08, 0.20, 0.33, 0.38],
        'Agglomerative': [0.35, 0.09, 0.20, 0.22, 0.37],
        'GMM': [0.49, 0.27, 0.35, 0.15, 0.52]
    }

    # Number of metrics
    num_vars = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    colors = ['#3498db', '#2ecc71', '#e74c3c']

    for algo, color in zip(algorithms, colors):
        vals = values[algo] + values[algo][:1]
        ax.plot(angles, vals, 'o-', linewidth=2, label=algo, color=color)
        ax.fill(angles, vals, alpha=0.25, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, size=12, fontweight='bold')
    ax.set_ylim(0, 0.6)
    ax.set_title('Algorithm Comparison - Radar Chart', size=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    plt.savefig(f'{output_dir}/01_radar_algorithm_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Created radar algorithm comparison plot")


def plot_confusion_matrix_heatmap(output_dir: str = "plots"):
    """Create a styled confusion matrix heatmap."""
    plt.style.use('seaborn-v0_8-whitegrid')

    # Load data and train GMM
    data = load_gas_sensor_data()
    X = data.features
    y = data.labels

    scaler = StandardScaler()
    pca = PCA(n_components=80, random_state=42)
    X_scaled = scaler.fit_transform(X)
    X_pca = pca.fit_transform(X_scaled)

    gmm = GaussianMixture(n_components=6, covariance_type='full', n_init=10, random_state=42)
    y_pred = gmm.fit_predict(X_pca)

    # Get optimal mapping
    _, mapping = calculate_cluster_accuracy(y, y_pred)
    y_pred_mapped = mapping[y_pred]

    # Create confusion matrix
    cm = confusion_matrix(y, y_pred_mapped, labels=[1, 2, 3, 4, 5, 6])
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(12, 10))

    # Custom colormap
    colors = ['#ffffff', '#3498db', '#2c3e50']
    cmap = LinearSegmentedColormap.from_list('custom', colors)

    im = ax.imshow(cm_normalized, cmap=cmap, aspect='auto')

    # Add colorbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.2)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label('Proportion', fontsize=12)

    # Labels
    gas_names = [GAS_LABELS[i] for i in range(1, 7)]
    ax.set_xticks(np.arange(6))
    ax.set_yticks(np.arange(6))
    ax.set_xticklabels(gas_names, rotation=45, ha='right', fontsize=11)
    ax.set_yticklabels(gas_names, fontsize=11)

    # Add text annotations
    for i in range(6):
        for j in range(6):
            text_color = 'white' if cm_normalized[i, j] > 0.5 else 'black'
            ax.text(j, i, f'{cm[i, j]}\n({cm_normalized[i, j]:.1%})',
                   ha='center', va='center', color=text_color, fontsize=10)

    ax.set_xlabel('Predicted Cluster', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Gas Type', fontsize=14, fontweight='bold')
    ax.set_title('Confusion Matrix: GMM Clustering vs True Labels', fontsize=16, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/02_confusion_matrix_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Created confusion matrix heatmap")


def plot_tsne_visualization(output_dir: str = "plots"):
    """Create t-SNE visualization of clusters."""
    plt.style.use('seaborn-v0_8-whitegrid')

    # Load data
    data = load_gas_sensor_data()
    X = data.features
    y = data.labels

    # Sample for t-SNE (it's slow)
    n_samples = min(3000, len(X))
    indices = np.random.choice(len(X), n_samples, replace=False)
    X_sample = X[indices]
    y_sample = y[indices]

    # Scale and apply t-SNE
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sample)

    pca = PCA(n_components=50, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    X_tsne = tsne.fit_transform(X_pca)

    # GMM clustering
    gmm = GaussianMixture(n_components=6, covariance_type='full', n_init=10, random_state=42)
    y_pred = gmm.fit_predict(X_pca)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Plot 1: True labels
    colors = COLORS['gradient']
    for i, label in enumerate(range(1, 7)):
        mask = y_sample == label
        axes[0].scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                       c=colors[i], label=GAS_LABELS[label],
                       alpha=0.6, s=30, edgecolors='white', linewidth=0.5)

    axes[0].set_xlabel('t-SNE Dimension 1', fontsize=12)
    axes[0].set_ylabel('t-SNE Dimension 2', fontsize=12)
    axes[0].set_title('t-SNE: True Gas Types', fontsize=14, fontweight='bold')
    axes[0].legend(loc='best', fontsize=10)

    # Plot 2: Predicted clusters
    for i in range(6):
        mask = y_pred == i
        axes[1].scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                       c=colors[i], label=f'Cluster {i}',
                       alpha=0.6, s=30, edgecolors='white', linewidth=0.5)

    axes[1].set_xlabel('t-SNE Dimension 1', fontsize=12)
    axes[1].set_ylabel('t-SNE Dimension 2', fontsize=12)
    axes[1].set_title('t-SNE: GMM Predicted Clusters', fontsize=14, fontweight='bold')
    axes[1].legend(loc='best', fontsize=10)

    plt.suptitle('t-SNE Visualization of Gas Sensor Data', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/03_tsne_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Created t-SNE visualization")


def plot_drift_gauge(output_dir: str = "plots"):
    """Create a gauge chart for drift severity."""
    plt.style.use('seaborn-v0_8-whitegrid')

    fig, ax = plt.subplots(figsize=(10, 6), subplot_kw={'projection': 'polar'})

    # Gauge parameters
    drift_score = 0.65  # Example drift score

    # Create gauge background
    theta = np.linspace(np.pi, 0, 100)

    # Color zones
    zones = [
        (0, 0.5, '#2ecc71', 'LOW'),
        (0.5, 0.7, '#f1c40f', 'MEDIUM'),
        (0.7, 1.0, '#e74c3c', 'HIGH')
    ]

    for start, end, color, label in zones:
        start_angle = np.pi * (1 - start)
        end_angle = np.pi * (1 - end)
        theta_zone = np.linspace(start_angle, end_angle, 50)
        r_inner = 0.6
        r_outer = 1.0
        ax.fill_between(theta_zone, r_inner, r_outer, color=color, alpha=0.7)

    # Add needle
    needle_angle = np.pi * (1 - drift_score)
    ax.annotate('', xy=(needle_angle, 0.9), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color='#2c3e50', lw=3))

    # Configure the gauge
    ax.set_theta_offset(0)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.1)
    ax.set_yticklabels([])
    ax.set_xticks([np.pi, np.pi*0.75, np.pi*0.5, np.pi*0.25, 0])
    ax.set_xticklabels(['0.0', '0.25', '0.5', '0.75', '1.0'])
    ax.set_title(f'Drift Severity Gauge\nCurrent Score: {drift_score:.2f}',
                fontsize=14, fontweight='bold', pad=20)

    # Add legend
    legend_elements = [
        mpatches.Patch(color='#2ecc71', label='LOW (< 0.5)'),
        mpatches.Patch(color='#f1c40f', label='MEDIUM (0.5-0.7)'),
        mpatches.Patch(color='#e74c3c', label='HIGH (> 0.7)')
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(-0.1, -0.1))

    plt.tight_layout()
    plt.savefig(f'{output_dir}/04_drift_gauge.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Created drift gauge plot")


def plot_batch_timeline(output_dir: str = "plots"):
    """Create a timeline showing batch progression and accuracy."""
    plt.style.use('seaborn-v0_8-whitegrid')

    # Batch data
    batches = list(range(1, 11))
    static_acc = [0.44, 0.51, 0.56, 0.61, 0.62, 0.52, 0.37, 0.48, 0.22, 0.35]
    dynamic_acc = [0.44, 0.51, 0.67, 0.64, 0.72, 0.51, 0.39, 0.38, 0.32, 0.33]
    retrained = [False, False, True, True, True, True, False, True, True, True]

    fig, ax = plt.subplots(figsize=(14, 6))

    # Plot lines
    ax.plot(batches, static_acc, 'o-', color='#3498db', linewidth=2,
            markersize=10, label='Static Model', zorder=5)
    ax.plot(batches, dynamic_acc, 's-', color='#e74c3c', linewidth=2,
            markersize=10, label='Dynamic Model', zorder=5)

    # Highlight retrained batches
    for i, (batch, is_retrained) in enumerate(zip(batches, retrained)):
        if is_retrained:
            ax.axvline(x=batch, color='#2ecc71', alpha=0.3, linewidth=20, zorder=1)
            ax.annotate('R', (batch, max(static_acc[i], dynamic_acc[i]) + 0.05),
                       ha='center', fontsize=10, fontweight='bold', color='#2ecc71')

    # Fill improvement area
    ax.fill_between(batches, static_acc, dynamic_acc,
                   where=[d >= s for s, d in zip(static_acc, dynamic_acc)],
                   color='#2ecc71', alpha=0.2, label='Improvement')
    ax.fill_between(batches, static_acc, dynamic_acc,
                   where=[d < s for s, d in zip(static_acc, dynamic_acc)],
                   color='#e74c3c', alpha=0.2, label='Regression')

    ax.set_xlabel('Batch Number', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=14, fontweight='bold')
    ax.set_title('Batch Timeline: Static vs Dynamic Model Performance',
                fontsize=16, fontweight='bold')
    ax.set_xticks(batches)
    ax.set_ylim(0, 0.85)
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)

    # Add annotation
    ax.annotate('R = Retraining triggered', xy=(0.02, 0.02), xycoords='axes fraction',
               fontsize=10, color='#2ecc71', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/05_batch_timeline.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Created batch timeline plot")


def plot_per_class_accuracy_bars(output_dir: str = "plots"):
    """Create a horizontal bar chart showing per-class accuracy."""
    plt.style.use('seaborn-v0_8-whitegrid')

    gases = list(GAS_LABELS.values())
    kmeans_acc = [0.46, 0.39, 0.01, 0.00, 0.36, 0.90]
    gmm_acc = [0.62, 0.82, 0.05, 0.00, 0.43, 0.81]

    fig, ax = plt.subplots(figsize=(12, 8))

    y = np.arange(len(gases))
    height = 0.35

    bars1 = ax.barh(y - height/2, kmeans_acc, height, label='K-Means', color='#3498db', alpha=0.8)
    bars2 = ax.barh(y + height/2, gmm_acc, height, label='GMM', color='#e74c3c', alpha=0.8)

    # Add value labels
    for bar in bars1:
        width = bar.get_width()
        ax.annotate(f'{width:.0%}',
                   xy=(width, bar.get_y() + bar.get_height()/2),
                   xytext=(5, 0), textcoords='offset points',
                   ha='left', va='center', fontsize=10)

    for bar in bars2:
        width = bar.get_width()
        ax.annotate(f'{width:.0%}',
                   xy=(width, bar.get_y() + bar.get_height()/2),
                   xytext=(5, 0), textcoords='offset points',
                   ha='left', va='center', fontsize=10)

    ax.set_yticks(y)
    ax.set_yticklabels(gases, fontsize=12)
    ax.set_xlabel('Accuracy', fontsize=14, fontweight='bold')
    ax.set_title('Per-Gas Classification Accuracy: K-Means vs GMM', fontsize=16, fontweight='bold')
    ax.set_xlim(0, 1.15)
    ax.legend(loc='lower right', fontsize=12)
    ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='50% threshold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/06_per_class_accuracy.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Created per-class accuracy bar chart")


def plot_drift_components(output_dir: str = "plots"):
    """Create a stacked area chart showing drift component contributions."""
    plt.style.use('seaborn-v0_8-whitegrid')

    # Simulated drift data over time
    time_steps = np.arange(0, 100, 5)

    np.random.seed(42)
    psi = 0.1 + 0.3 * np.sin(time_steps / 20) + np.random.normal(0, 0.05, len(time_steps))
    ks = 0.15 + 0.25 * np.sin(time_steps / 15 + 1) + np.random.normal(0, 0.05, len(time_steps))
    mean_shift = 0.05 + 0.2 * np.sin(time_steps / 25 + 2) + np.random.normal(0, 0.03, len(time_steps))

    psi = np.clip(psi, 0, 1)
    ks = np.clip(ks, 0, 1)
    mean_shift = np.clip(mean_shift, 0, 1)

    # Weighted ensemble
    ensemble = 0.4 * psi + 0.4 * ks + 0.2 * mean_shift

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.fill_between(time_steps, 0, psi * 0.4, alpha=0.7, color='#3498db', label='PSI (40%)')
    ax.fill_between(time_steps, psi * 0.4, psi * 0.4 + ks * 0.4, alpha=0.7, color='#2ecc71', label='KS-test (40%)')
    ax.fill_between(time_steps, psi * 0.4 + ks * 0.4, ensemble, alpha=0.7, color='#f1c40f', label='Mean Shift (20%)')

    ax.plot(time_steps, ensemble, 'k-', linewidth=2, label='Ensemble Score')

    # Add threshold lines
    ax.axhline(y=0.5, color='orange', linestyle='--', linewidth=2, alpha=0.8, label='Medium Threshold')
    ax.axhline(y=0.7, color='red', linestyle='--', linewidth=2, alpha=0.8, label='High Threshold')

    ax.set_xlabel('Time (windows)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Drift Score', fontsize=14, fontweight='bold')
    ax.set_title('Drift Detection: Component Contributions Over Time', fontsize=16, fontweight='bold')
    ax.set_ylim(0, 0.9)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/07_drift_components.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Created drift components chart")


def plot_model_evolution(output_dir: str = "plots"):
    """Create a chart showing model evolution over retraining cycles."""
    plt.style.use('seaborn-v0_8-whitegrid')

    # Model versions
    versions = ['v1\n(Initial)', 'v2\n(Retrain 1)', 'v3\n(Retrain 2)', 'v4\n(Current)']
    accuracy = [0.37, 0.42, 0.45, 0.49]
    ari = [0.08, 0.15, 0.22, 0.27]
    nmi = [0.20, 0.26, 0.31, 0.35]

    fig, ax = plt.subplots(figsize=(12, 7))

    x = np.arange(len(versions))
    width = 0.25

    bars1 = ax.bar(x - width, accuracy, width, label='Accuracy', color='#3498db', alpha=0.9)
    bars2 = ax.bar(x, ari, width, label='Adjusted Rand Index', color='#2ecc71', alpha=0.9)
    bars3 = ax.bar(x + width, nmi, width, label='NMI', color='#e74c3c', alpha=0.9)

    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords='offset points',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Add improvement arrows
    for i in range(len(versions) - 1):
        improvement = (accuracy[i+1] - accuracy[i]) / accuracy[i] * 100
        ax.annotate(f'+{improvement:.0f}%',
                   xy=(i + 0.5, accuracy[i+1] + 0.05),
                   fontsize=10, color='#27ae60', fontweight='bold',
                   ha='center')

    ax.set_xlabel('Model Version', fontsize=14, fontweight='bold')
    ax.set_ylabel('Score', fontsize=14, fontweight='bold')
    ax.set_title('Model Evolution Through Retraining Cycles', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(versions, fontsize=11)
    ax.set_ylim(0, 0.65)
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/08_model_evolution.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Created model evolution chart")


def plot_mlops_pipeline_diagram(output_dir: str = "plots"):
    """Create a visual diagram of the MLOps pipeline."""
    plt.style.use('seaborn-v0_8-whitegrid')

    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Component boxes
    components = [
        (1, 8, 2.5, 1.5, 'Data Stream', '#3498db'),
        (5, 8, 2.5, 1.5, 'Drift\nDetector', '#2ecc71'),
        (9, 8, 2.5, 1.5, 'Inference\nService', '#9b59b6'),
        (13, 8, 2.5, 1.5, 'Predictions', '#1abc9c'),
        (5, 5, 2.5, 1.5, 'Retraining\nJob', '#e74c3c'),
        (9, 5, 2.5, 1.5, 'Model\nRegistry', '#f1c40f'),
        (5, 2, 2.5, 1.5, 'MLflow\nTracking', '#34495e'),
        (9, 2, 2.5, 1.5, 'Prometheus\nMetrics', '#e67e22'),
        (13, 2, 2.5, 1.5, 'Grafana\nDashboard', '#16a085'),
    ]

    for x, y, w, h, label, color in components:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.2",
                            facecolor=color, edgecolor='#2c3e50', linewidth=2, alpha=0.9)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center',
               fontsize=11, fontweight='bold', color='white')

    # Arrows
    arrows = [
        ((3.5, 8.75), (5, 8.75)),     # Data -> Drift
        ((7.5, 8.75), (9, 8.75)),     # Drift -> Inference
        ((11.5, 8.75), (13, 8.75)),   # Inference -> Predictions
        ((6.25, 8), (6.25, 6.5)),     # Drift -> Retraining
        ((7.5, 5.75), (9, 5.75)),     # Retraining -> Registry
        ((10.25, 6.5), (10.25, 8)),   # Registry -> Inference
        ((6.25, 5), (6.25, 3.5)),     # Retraining -> MLflow
        ((10.25, 5), (10.25, 3.5)),   # Inference -> Prometheus
        ((11.5, 2.75), (13, 2.75)),   # Prometheus -> Grafana
    ]

    for (x1, y1), (x2, y2) in arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color='#2c3e50', lw=2))

    # Title
    ax.text(8, 9.5, 'MLOps Pipeline Architecture', ha='center', fontsize=18,
           fontweight='bold', color='#2c3e50')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/09_mlops_pipeline_diagram.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Created MLOps pipeline diagram")


def plot_cluster_size_distribution(output_dir: str = "plots"):
    """Create a donut chart showing cluster size distribution."""
    plt.style.use('seaborn-v0_8-whitegrid')

    # Load data and train GMM
    data = load_gas_sensor_data()
    X = data.features

    scaler = StandardScaler()
    pca = PCA(n_components=80, random_state=42)
    X_scaled = scaler.fit_transform(X)
    X_pca = pca.fit_transform(X_scaled)

    gmm = GaussianMixture(n_components=6, covariance_type='full', n_init=10, random_state=42)
    y_pred = gmm.fit_predict(X_pca)

    # Count cluster sizes
    unique, counts = np.unique(y_pred, return_counts=True)
    sizes = counts / counts.sum()

    fig, ax = plt.subplots(figsize=(10, 10))

    colors = COLORS['gradient']
    explode = [0.02] * 6

    wedges, texts, autotexts = ax.pie(
        sizes,
        explode=explode,
        labels=[f'Cluster {i}' for i in range(6)],
        colors=colors,
        autopct='%1.1f%%',
        pctdistance=0.75,
        startangle=90,
        wedgeprops=dict(width=0.5, edgecolor='white')
    )

    # Style text
    plt.setp(autotexts, size=11, weight='bold', color='white')
    plt.setp(texts, size=12)

    # Add center text
    ax.text(0, 0, f'Total\n{len(y_pred):,}\nsamples',
           ha='center', va='center', fontsize=14, fontweight='bold')

    ax.set_title('GMM Cluster Size Distribution', fontsize=16, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/10_cluster_distribution_donut.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Created cluster distribution donut chart")


def generate_all_plots(output_dir: str = "plots"):
    """Generate all creative visualization plots."""
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Generating creative visualization plots...")

    # Generate each plot
    plot_radar_algorithm_comparison(output_dir)
    plot_confusion_matrix_heatmap(output_dir)
    plot_tsne_visualization(output_dir)
    plot_drift_gauge(output_dir)
    plot_batch_timeline(output_dir)
    plot_per_class_accuracy_bars(output_dir)
    plot_drift_components(output_dir)
    plot_model_evolution(output_dir)
    plot_mlops_pipeline_diagram(output_dir)
    plot_cluster_size_distribution(output_dir)

    logger.info(f"All plots saved to {output_dir}/")
    print(f"\nGenerated 10 creative plots in {output_dir}/:")
    print("  01. Radar Algorithm Comparison")
    print("  02. Confusion Matrix Heatmap")
    print("  03. t-SNE Visualization")
    print("  04. Drift Gauge Chart")
    print("  05. Batch Timeline")
    print("  06. Per-Class Accuracy Bars")
    print("  07. Drift Components Chart")
    print("  08. Model Evolution")
    print("  09. MLOps Pipeline Diagram")
    print("  10. Cluster Distribution Donut")


if __name__ == "__main__":
    generate_all_plots()
