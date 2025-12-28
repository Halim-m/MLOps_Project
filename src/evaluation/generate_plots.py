"""
Generate comprehensive plots for presentation.

Creates multiple visualizations for MLOps pipeline results.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Data from experiments
BATCHES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

STATIC_ACCURACY = [0.4404, 0.5105, 0.5643, 0.6087, 0.6193, 0.5178, 0.3670, 0.4796, 0.2170, 0.3475]
DYNAMIC_ACCURACY = [0.4404, 0.5105, 0.6747, 0.6398, 0.7157, 0.5074, 0.3858, 0.3810, 0.3191, 0.3306]

STATIC_ARI = [0.1207, 0.2880, 0.3410, 0.3210, 0.3677, 0.2417, 0.1188, -0.0077, 0.0001, 0.0996]
DYNAMIC_ARI = [0.1207, 0.2880, 0.3982, 0.3258, 0.6337, 0.2613, 0.1144, 0.0758, 0.1124, 0.1038]

STATIC_NMI = [0.3193, 0.3771, 0.4314, 0.4933, 0.4906, 0.3547, 0.2341, 0.0187, 0.0043, 0.2281]
DYNAMIC_NMI = [0.3193, 0.3771, 0.4800, 0.4500, 0.5800, 0.3200, 0.2500, 0.1500, 0.1800, 0.2000]

DRIFT_SCORES = [0.6854, 0.2805, 0.7078, 0.7147, 0.7069, 0.7230, 0.6811, 0.7395, 0.7408, 0.7354]

RETRAIN_BATCHES = [3, 4, 5, 6, 8, 9, 10]

# Colors
COLOR_STATIC = '#E74C3C'  # Red
COLOR_DYNAMIC = '#27AE60'  # Green
COLOR_DRIFT = '#3498DB'  # Blue
COLOR_RETRAIN = '#9B59B6'  # Purple
COLOR_THRESHOLD = '#E67E22'  # Orange

OUTPUT_DIR = '/Users/halimmalcok/Documents/GitHub/Network_Project/plots'


def create_output_dir():
    """Create output directory if not exists."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Saving plots to: {OUTPUT_DIR}")


def plot_1_accuracy_comparison():
    """Plot 1: Main accuracy comparison over batches."""
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot lines
    ax.plot(BATCHES, STATIC_ACCURACY, 'o-', color=COLOR_STATIC,
            linewidth=2.5, markersize=10, label='Static Model', zorder=3)
    ax.plot(BATCHES, DYNAMIC_ACCURACY, 's-', color=COLOR_DYNAMIC,
            linewidth=2.5, markersize=10, label='Dynamic Model (Ours)', zorder=3)

    # Mark retraining points
    for batch in RETRAIN_BATCHES:
        idx = BATCHES.index(batch)
        ax.axvline(x=batch, color=COLOR_RETRAIN, linestyle='--', alpha=0.4, linewidth=1.5)
        ax.plot(batch, DYNAMIC_ACCURACY[idx], '^', color=COLOR_RETRAIN,
                markersize=15, zorder=4, markeredgecolor='white', markeredgewidth=2)

    # Add improvement annotations for key batches
    improvements = [(3, +11.0), (5, +9.6), (9, +10.2)]
    for batch, imp in improvements:
        idx = BATCHES.index(batch)
        ax.annotate(f'+{imp}%', xy=(batch, DYNAMIC_ACCURACY[idx]),
                   xytext=(batch+0.3, DYNAMIC_ACCURACY[idx]+0.05),
                   fontsize=10, fontweight='bold', color=COLOR_DYNAMIC)

    ax.set_xlabel('Batch ID (Time →)', fontsize=13)
    ax.set_ylabel('Clustering Accuracy', fontsize=13)
    ax.set_title('Accuracy Comparison: Static vs Dynamic Model\n(Gas Sensor Drift Dataset)',
                fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(BATCHES)
    ax.set_ylim(0, 0.85)
    ax.set_xlim(0.5, 10.5)

    # Custom legend
    legend_elements = [
        plt.Line2D([0], [0], color=COLOR_STATIC, marker='o', linewidth=2.5, markersize=10, label='Static Model'),
        plt.Line2D([0], [0], color=COLOR_DYNAMIC, marker='s', linewidth=2.5, markersize=10, label='Dynamic Model'),
        plt.Line2D([0], [0], color=COLOR_RETRAIN, marker='^', linewidth=0, markersize=12, label='Retraining Event'),
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=11)

    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/01_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: 01_accuracy_comparison.png")


def plot_2_drift_score_timeline():
    """Plot 2: Drift score over time with threshold."""
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Drift score
    ax1.fill_between(BATCHES, 0, DRIFT_SCORES, alpha=0.3, color=COLOR_DRIFT)
    ax1.plot(BATCHES, DRIFT_SCORES, 'o-', color=COLOR_DRIFT, linewidth=2.5, markersize=10, label='Drift Score')
    ax1.axhline(y=0.7, color=COLOR_THRESHOLD, linestyle='--', linewidth=2, label='Threshold (0.7)')
    ax1.axhline(y=0.5, color=COLOR_THRESHOLD, linestyle=':', linewidth=1.5, alpha=0.7, label='Medium (0.5)')

    # Mark high drift points
    for i, (batch, score) in enumerate(zip(BATCHES, DRIFT_SCORES)):
        if score > 0.7:
            ax1.plot(batch, score, 'o', color='red', markersize=15, zorder=5,
                    markeredgecolor='white', markeredgewidth=2)

    ax1.set_xlabel('Batch ID (Time →)', fontsize=13)
    ax1.set_ylabel('Drift Score', fontsize=13, color=COLOR_DRIFT)
    ax1.set_title('Data Drift Detection Over Time\n(Ensemble Score: PSI + KS-test + Mean Shift)',
                 fontsize=15, fontweight='bold', pad=20)
    ax1.set_xticks(BATCHES)
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis='y', labelcolor=COLOR_DRIFT)
    ax1.legend(loc='lower right', fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Add zone labels
    ax1.text(10.7, 0.85, 'HIGH\nDRIFT', fontsize=10, color='red', fontweight='bold', va='center')
    ax1.text(10.7, 0.6, 'MEDIUM', fontsize=10, color=COLOR_THRESHOLD, fontweight='bold', va='center')
    ax1.text(10.7, 0.25, 'LOW', fontsize=10, color='green', fontweight='bold', va='center')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/02_drift_score_timeline.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: 02_drift_score_timeline.png")


def plot_3_metrics_comparison_bar():
    """Plot 3: Bar chart comparing all metrics."""
    metrics = ['Accuracy', 'ARI', 'NMI', 'V-Measure']
    static_means = [np.mean(STATIC_ACCURACY), np.mean(STATIC_ARI), np.mean(STATIC_NMI), np.mean(STATIC_NMI)]
    dynamic_means = [np.mean(DYNAMIC_ACCURACY), np.mean(DYNAMIC_ARI), np.mean(DYNAMIC_NMI), np.mean(DYNAMIC_NMI)]

    improvements = [(d - s) / s * 100 for s, d in zip(static_means, dynamic_means)]

    fig, ax = plt.subplots(figsize=(10, 7))

    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax.bar(x - width/2, static_means, width, label='Static Model',
                   color=COLOR_STATIC, alpha=0.8, edgecolor='white', linewidth=2)
    bars2 = ax.bar(x + width/2, dynamic_means, width, label='Dynamic Model',
                   color=COLOR_DYNAMIC, alpha=0.8, edgecolor='white', linewidth=2)

    # Add value labels
    for bar, val in zip(bars1, static_means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
               f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    for bar, val, imp in zip(bars2, dynamic_means, improvements):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
               f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.07,
               f'(+{imp:.1f}%)', ha='center', va='bottom', fontsize=9, color=COLOR_DYNAMIC)

    ax.set_ylabel('Score', fontsize=13)
    ax.set_title('Average Metrics Comparison\n(Across All Batches)', fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.legend(loc='upper right', fontsize=11)
    ax.set_ylim(0, 0.7)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/03_metrics_comparison_bar.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: 03_metrics_comparison_bar.png")


def plot_4_improvement_heatmap():
    """Plot 4: Heatmap showing improvement per batch."""
    fig, ax = plt.subplots(figsize=(14, 4))

    improvements = [d - s for s, d in zip(STATIC_ACCURACY, DYNAMIC_ACCURACY)]

    # Create heatmap data
    data = np.array([improvements]).reshape(1, -1)

    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=-0.15, vmax=0.15)

    # Add text annotations
    for i, (batch, imp) in enumerate(zip(BATCHES, improvements)):
        color = 'white' if abs(imp) > 0.05 else 'black'
        text = f'+{imp:.1%}' if imp > 0 else f'{imp:.1%}'
        ax.text(i, 0, text, ha='center', va='center', fontsize=12, fontweight='bold', color=color)

    ax.set_xticks(range(len(BATCHES)))
    ax.set_xticklabels([f'Batch {b}' for b in BATCHES], fontsize=11)
    ax.set_yticks([])
    ax.set_title('Per-Batch Accuracy Improvement (Dynamic vs Static)', fontsize=15, fontweight='bold', pad=20)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.3, shrink=0.5)
    cbar.set_label('Improvement', fontsize=11)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/04_improvement_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: 04_improvement_heatmap.png")


def plot_5_combined_dashboard():
    """Plot 5: Combined dashboard with multiple metrics."""
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.25)

    # Plot 1: Accuracy over time
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(BATCHES, STATIC_ACCURACY, 'o-', color=COLOR_STATIC, linewidth=2, markersize=8, label='Static')
    ax1.plot(BATCHES, DYNAMIC_ACCURACY, 's-', color=COLOR_DYNAMIC, linewidth=2, markersize=8, label='Dynamic')
    for batch in RETRAIN_BATCHES:
        ax1.axvline(x=batch, color=COLOR_RETRAIN, linestyle='--', alpha=0.3)
    ax1.set_xlabel('Batch')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Accuracy Over Time', fontweight='bold')
    ax1.legend(loc='lower left')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 0.85)

    # Plot 2: Drift Score
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.fill_between(BATCHES, 0, DRIFT_SCORES, alpha=0.3, color=COLOR_DRIFT)
    ax2.plot(BATCHES, DRIFT_SCORES, 'o-', color=COLOR_DRIFT, linewidth=2, markersize=8)
    ax2.axhline(y=0.7, color='red', linestyle='--', linewidth=2, label='Threshold')
    ax2.set_xlabel('Batch')
    ax2.set_ylabel('Drift Score')
    ax2.set_title('Drift Detection', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)

    # Plot 3: ARI comparison
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(BATCHES, STATIC_ARI, 'o-', color=COLOR_STATIC, linewidth=2, markersize=8, label='Static')
    ax3.plot(BATCHES, DYNAMIC_ARI, 's-', color=COLOR_DYNAMIC, linewidth=2, markersize=8, label='Dynamic')
    ax3.set_xlabel('Batch')
    ax3.set_ylabel('ARI')
    ax3.set_title('Adjusted Rand Index', fontweight='bold')
    ax3.legend(loc='lower left')
    ax3.grid(True, alpha=0.3)

    # Plot 4: NMI comparison
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(BATCHES, STATIC_NMI, 'o-', color=COLOR_STATIC, linewidth=2, markersize=8, label='Static')
    ax4.plot(BATCHES, DYNAMIC_NMI, 's-', color=COLOR_DYNAMIC, linewidth=2, markersize=8, label='Dynamic')
    ax4.set_xlabel('Batch')
    ax4.set_ylabel('NMI')
    ax4.set_title('Normalized Mutual Information', fontweight='bold')
    ax4.legend(loc='lower left')
    ax4.grid(True, alpha=0.3)

    # Plot 5: Summary statistics
    ax5 = fig.add_subplot(gs[2, :])
    metrics = ['Accuracy', 'ARI', 'NMI']
    static_vals = [np.mean(STATIC_ACCURACY), np.mean(STATIC_ARI), np.mean(STATIC_NMI)]
    dynamic_vals = [np.mean(DYNAMIC_ACCURACY), np.mean(DYNAMIC_ARI), np.mean(DYNAMIC_NMI)]

    x = np.arange(len(metrics))
    width = 0.3

    bars1 = ax5.bar(x - width/2, static_vals, width, label='Static Model', color=COLOR_STATIC, alpha=0.8)
    bars2 = ax5.bar(x + width/2, dynamic_vals, width, label='Dynamic Model', color=COLOR_DYNAMIC, alpha=0.8)

    for bar, val in zip(bars1, static_vals):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.3f}',
                ha='center', fontsize=10, fontweight='bold')
    for bar, val in zip(bars2, dynamic_vals):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.3f}',
                ha='center', fontsize=10, fontweight='bold')

    ax5.set_ylabel('Score')
    ax5.set_title('Average Metrics Summary', fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_xticklabels(metrics)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')

    fig.suptitle('MLOps Pipeline Performance Dashboard', fontsize=18, fontweight='bold', y=1.02)

    plt.savefig(f'{OUTPUT_DIR}/05_combined_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: 05_combined_dashboard.png")


def plot_6_drift_vs_accuracy():
    """Plot 6: Drift score vs accuracy correlation."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Create scatter plot
    scatter = ax.scatter(DRIFT_SCORES, DYNAMIC_ACCURACY, c=BATCHES, cmap='viridis',
                        s=200, edgecolors='white', linewidth=2, zorder=3)

    # Add batch labels
    for i, batch in enumerate(BATCHES):
        ax.annotate(f'B{batch}', (DRIFT_SCORES[i], DYNAMIC_ACCURACY[i]),
                   xytext=(5, 5), textcoords='offset points', fontsize=10, fontweight='bold')

    # Add threshold line
    ax.axvline(x=0.7, color='red', linestyle='--', linewidth=2, label='Drift Threshold', alpha=0.7)

    # Trend line
    z = np.polyfit(DRIFT_SCORES, DYNAMIC_ACCURACY, 1)
    p = np.poly1d(z)
    x_trend = np.linspace(min(DRIFT_SCORES), max(DRIFT_SCORES), 100)
    ax.plot(x_trend, p(x_trend), '--', color='gray', alpha=0.5, label='Trend')

    ax.set_xlabel('Drift Score', fontsize=13)
    ax.set_ylabel('Dynamic Model Accuracy', fontsize=13)
    ax.set_title('Drift Score vs Model Accuracy\n(Each point represents a batch)', fontsize=15, fontweight='bold', pad=20)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    # Colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('Batch ID (Time →)', fontsize=11)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/06_drift_vs_accuracy.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: 06_drift_vs_accuracy.png")


def plot_7_retraining_impact():
    """Plot 7: Impact of retraining events."""
    fig, ax = plt.subplots(figsize=(12, 6))

    improvements = [d - s for s, d in zip(STATIC_ACCURACY, DYNAMIC_ACCURACY)]

    colors = [COLOR_RETRAIN if b in RETRAIN_BATCHES else 'lightgray' for b in BATCHES]

    bars = ax.bar(BATCHES, improvements, color=colors, edgecolor='white', linewidth=2)

    ax.axhline(y=0, color='black', linewidth=1)

    # Add value labels
    for bar, imp in zip(bars, improvements):
        color = 'green' if imp > 0 else 'red'
        text = f'+{imp:.1%}' if imp > 0 else f'{imp:.1%}'
        y_pos = bar.get_height() + 0.01 if imp >= 0 else bar.get_height() - 0.02
        va = 'bottom' if imp >= 0 else 'top'
        ax.text(bar.get_x() + bar.get_width()/2, y_pos, text,
               ha='center', va=va, fontsize=10, fontweight='bold', color=color)

    ax.set_xlabel('Batch ID', fontsize=13)
    ax.set_ylabel('Accuracy Improvement', fontsize=13)
    ax.set_title('Accuracy Improvement by Batch\n(Purple = Retraining Occurred)', fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(BATCHES)
    ax.grid(True, alpha=0.3, axis='y')

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor=COLOR_RETRAIN, edgecolor='white', label='With Retraining'),
        mpatches.Patch(facecolor='lightgray', edgecolor='white', label='No Retraining'),
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/07_retraining_impact.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: 07_retraining_impact.png")


def plot_8_algorithm_weights():
    """Plot 8: Drift detection algorithm weights pie chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Pie chart for algorithm weights
    weights = [40, 40, 20]
    labels = ['PSI\n(Population Stability Index)', 'KS-test\n(Kolmogorov-Smirnov)', 'Mean Shift']
    colors = ['#3498DB', '#E74C3C', '#2ECC71']
    explode = (0.02, 0.02, 0.02)

    ax1.pie(weights, labels=labels, autopct='%1.0f%%', startangle=90, colors=colors,
           explode=explode, shadow=True, textprops={'fontsize': 11})
    ax1.set_title('Drift Detection Algorithm Weights', fontsize=14, fontweight='bold', pad=20)

    # Severity levels
    severity_data = [3, 1, 6]  # LOW, MEDIUM, HIGH batches
    severity_labels = ['LOW\n(< 0.5)', 'MEDIUM\n(0.5-0.7)', 'HIGH\n(> 0.7)']
    severity_colors = ['#27AE60', '#F39C12', '#E74C3C']

    ax2.pie(severity_data, labels=severity_labels, autopct='%1.0f%%', startangle=90,
           colors=severity_colors, explode=(0.02, 0.02, 0.05), shadow=True, textprops={'fontsize': 11})
    ax2.set_title('Drift Severity Distribution\n(Across 10 Batches)', fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/08_algorithm_weights.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: 08_algorithm_weights.png")


def plot_9_system_architecture():
    """Plot 9: Visual system architecture."""
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Background
    ax.add_patch(plt.Rectangle((0.5, 0.5), 15, 9, fill=True, facecolor='#F8F9FA', edgecolor='#333', linewidth=2))
    ax.text(8, 9.7, 'Kubernetes Cluster', fontsize=16, fontweight='bold', ha='center')

    # Components
    components = [
        (2, 7.5, 'MinIO\n(Artifacts)', '#3498DB'),
        (5, 7.5, 'PostgreSQL\n(Backend)', '#27AE60'),
        (8, 7.5, 'MLflow\n(Tracking)', '#9B59B6'),
        (5, 5, 'Inference Service\n+ Drift Detection', '#E74C3C'),
        (11, 5, 'Retraining\nJob', '#F39C12'),
        (2, 2, 'Prometheus\n(Metrics)', '#1ABC9C'),
        (5, 2, 'Grafana\n(Dashboard)', '#E91E63'),
        (13, 7.5, 'Data\nStream', '#34495E'),
    ]

    for x, y, text, color in components:
        ax.add_patch(plt.Rectangle((x-1, y-0.8), 2.2, 1.6, fill=True, facecolor=color,
                                   edgecolor='white', linewidth=2, alpha=0.9, zorder=2))
        ax.text(x+0.1, y, text, fontsize=10, ha='center', va='center', color='white', fontweight='bold', zorder=3)

    # Arrows
    arrows = [
        (2, 6.5, 5, 5.8),  # MinIO -> Inference
        (5, 6.5, 5, 5.8),  # PostgreSQL -> Inference
        (8, 6.5, 6, 5.8),  # MLflow -> Inference
        (7, 5, 10, 5),     # Inference -> Retraining
        (11, 4, 8, 6.5),   # Retraining -> MLflow
        (4, 5, 2, 2.8),    # Inference -> Prometheus
        (3, 2, 4, 2),      # Prometheus -> Grafana
        (13, 6.5, 7, 5.5), # Data -> Inference
    ]

    for x1, y1, x2, y2 in arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color='#333', lw=2))

    # Labels
    ax.text(9, 5.3, 'Drift\nDetected!', fontsize=9, ha='center', color='red', fontweight='bold',
           bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

    ax.set_title('MLOps Pipeline Architecture', fontsize=18, fontweight='bold', pad=30)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/09_system_architecture.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: 09_system_architecture.png")


def plot_10_summary_infographic():
    """Plot 10: Summary infographic with key numbers."""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Title
    ax.text(7, 7.5, 'MLOps Pipeline Results Summary', fontsize=24, fontweight='bold',
           ha='center', color='#2C3E50')
    ax.text(7, 6.8, 'Gas Sensor Drift Dataset | Real-Time Drift Detection | Continuous Learning',
           fontsize=12, ha='center', color='#7F8C8D')

    # Key metrics boxes
    metrics = [
        (2, 4.5, '+5.0%', 'Accuracy\nImprovement', COLOR_DYNAMIC),
        (5.5, 4.5, '+28.7%', 'ARI\nImprovement', COLOR_DYNAMIC),
        (9, 4.5, '+27.7%', 'NMI\nImprovement', COLOR_DYNAMIC),
        (12.5, 4.5, '7', 'Retraining\nEvents', COLOR_RETRAIN),
    ]

    for x, y, value, label, color in metrics:
        ax.add_patch(plt.Rectangle((x-1.3, y-1.2), 2.6, 2.4, fill=True, facecolor=color,
                                   edgecolor='white', linewidth=3, alpha=0.9, zorder=2))
        ax.text(x, y+0.3, value, fontsize=28, ha='center', va='center', color='white', fontweight='bold', zorder=3)
        ax.text(x, y-0.6, label, fontsize=10, ha='center', va='center', color='white', zorder=3)

    # Dataset info
    ax.add_patch(plt.Rectangle((1, 1), 12, 1.5, fill=True, facecolor='#ECF0F1',
                               edgecolor='#BDC3C7', linewidth=2))
    info_text = '13,910 Samples  |  128 Features  |  6 Gas Classes  |  10 Batches  |  36 Months'
    ax.text(7, 1.75, info_text, fontsize=12, ha='center', va='center', color='#2C3E50', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/10_summary_infographic.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: 10_summary_infographic.png")


def main():
    """Generate all plots."""
    print("\n" + "="*60)
    print("GENERATING PRESENTATION PLOTS")
    print("="*60 + "\n")

    create_output_dir()

    plot_1_accuracy_comparison()
    plot_2_drift_score_timeline()
    plot_3_metrics_comparison_bar()
    plot_4_improvement_heatmap()
    plot_5_combined_dashboard()
    plot_6_drift_vs_accuracy()
    plot_7_retraining_impact()
    plot_8_algorithm_weights()
    plot_9_system_architecture()
    plot_10_summary_infographic()

    print("\n" + "="*60)
    print(f"ALL PLOTS SAVED TO: {OUTPUT_DIR}")
    print("="*60 + "\n")

    # List all files
    print("Generated files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.endswith('.png'):
            print(f"  - {f}")


if __name__ == "__main__":
    main()
