#!/usr/bin/env python3
"""
Generate publication-quality figures for paper and presentation
"""

import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

# Create output directory
output_dir = Path("figures")
output_dir.mkdir(exist_ok=True)

# Load results
results_dir = Path("results")
results_files = list(results_dir.glob("15node_*.json"))

if not results_files:
    print("❌ No results files found!")
    exit(1)

latest_results = max(results_files, key=lambda p: p.stat().st_mtime)

with open(latest_results) as f:
    results = json.load(f)

print("=" * 70)
print(" GENERATING PUBLICATION FIGURES")
print("=" * 70)
print()

# ============================================================================
# FIGURE 1: Model Accuracy Comparison
# ============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

models = []
accuracies = []

if 'static_gnn' in results:
    if 'gcn' in results['static_gnn']:
        models.append('GCN')
        accuracies.append(results['static_gnn']['gcn']['metrics']['accuracy'] * 100)
    
    if 'graphsage' in results['static_gnn']:
        models.append('GraphSAGE')
        accuracies.append(results['static_gnn']['graphsage']['metrics']['accuracy'] * 100)

if 'temporal_gnn' in results and 'metrics' in results['temporal_gnn']:
    models.append('Temporal GNN')
    accuracies.append(results['temporal_gnn']['metrics']['accuracy'] * 100)

colors = ['#2ecc71', '#3498db', '#e74c3c']
bars = ax.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}%',
            ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
ax.set_title('GNN Model Accuracy on 15-Node Network', fontsize=16, fontweight='bold', pad=20)
ax.set_ylim([95, 102])
ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5, label='Perfect Accuracy')
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'accuracy_comparison.png', dpi=300, bbox_inches='tight')
print("  ✓ Generated: accuracy_comparison.png")

# ============================================================================
# FIGURE 2: Metrics Comparison (Precision, Recall, F1)
# ============================================================================

fig, ax = plt.subplots(figsize=(12, 6))

metrics_names = ['Precision', 'Recall', 'F1 Score']
x = np.arange(len(models))
width = 0.25

if 'static_gnn' in results and 'gcn' in results['static_gnn']:
    gcn_metrics = results['static_gnn']['gcn']['metrics']
    gcn_vals = [gcn_metrics['precision'], gcn_metrics['recall'], gcn_metrics['f1']]
else:
    gcn_vals = [0, 0, 0]

if 'static_gnn' in results and 'graphsage' in results['static_gnn']:
    sage_metrics = results['static_gnn']['graphsage']['metrics']
    sage_vals = [sage_metrics['precision'], sage_metrics['recall'], sage_metrics['f1']]
else:
    sage_vals = [0, 0, 0]

if 'temporal_gnn' in results and 'metrics' in results['temporal_gnn']:
    temp_metrics = results['temporal_gnn']['metrics']
    temp_vals = [temp_metrics['precision'], temp_metrics['recall'], temp_metrics['f1']]
else:
    temp_vals = [0, 0, 0]

for i, metric in enumerate(metrics_names):
    vals = [gcn_vals[i], sage_vals[i], temp_vals[i]]
    ax.bar(x + i*width, vals, width, label=metric, alpha=0.8)

ax.set_xlabel('Model', fontsize=14, fontweight='bold')
ax.set_ylabel('Score', fontsize=14, fontweight='bold')
ax.set_title('Model Performance Metrics Comparison', fontsize=16, fontweight='bold', pad=20)
ax.set_xticks(x + width)
ax.set_xticklabels(models)
ax.legend(fontsize=12)
ax.set_ylim([0, 1.1])
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'metrics_comparison.png', dpi=300, bbox_inches='tight')
print("  ✓ Generated: metrics_comparison.png")

# ============================================================================
# FIGURE 3: Network Topology Diagram
# ============================================================================

fig, ax = plt.subplots(figsize=(12, 10))

# Define layers and positions
layers = {
    'Optical': ['O1', 'O2', 'O3'],
    'MPLS/Router': ['R1', 'R2', 'R3', 'R4'],
    'Switch': ['SW1', 'SW2', 'SW3', 'SW4'],
    'Application': ['APP1', 'APP2', 'APP3', 'APP4']
}

colors_map = {
    'Optical': '#e74c3c',
    'MPLS/Router': '#3498db',
    'Switch': '#2ecc71',
    'Application': '#f39c12'
}

y_positions = [3, 2, 1, 0]
node_positions = {}

for layer_idx, (layer_name, nodes) in enumerate(layers.items()):
    y = y_positions[layer_idx]
    x_start = (4 - len(nodes)) / 2
    
    for node_idx, node in enumerate(nodes):
        x = x_start + node_idx
        node_positions[node] = (x, y)
        
        # Draw node
        circle = plt.Circle((x, y), 0.15, color=colors_map[layer_name], 
                           alpha=0.7, edgecolor='black', linewidth=2)
        ax.add_patch(circle)
        
        # Add label
        ax.text(x, y, node, ha='center', va='center', 
               fontsize=10, fontweight='bold', color='white')

# Draw connections (simplified - connect layers)
for i in range(len(y_positions) - 1):
    layer_name = list(layers.keys())[i]
    next_layer = list(layers.keys())[i + 1]
    
    for node1 in layers[layer_name]:
        for node2 in layers[next_layer]:
            x1, y1 = node_positions[node1]
            x2, y2 = node_positions[node2]
            ax.plot([x1, x2], [y1, y2], 'gray', alpha=0.3, linewidth=1)

# Add layer labels
for idx, layer_name in enumerate(layers.keys()):
    ax.text(-0.8, y_positions[idx], layer_name, 
           fontsize=14, fontweight='bold', va='center',
           bbox=dict(boxstyle='round', facecolor=colors_map[layer_name], 
                    alpha=0.5, edgecolor='black'))

ax.set_xlim([-1.5, 4.5])
ax.set_ylim([-0.5, 3.5])
ax.set_aspect('equal')
ax.axis('off')
ax.set_title('15-Node Multi-Layer Network Topology', 
            fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(output_dir / 'network_topology.png', dpi=300, bbox_inches='tight')
print("  ✓ Generated: network_topology.png")

# ============================================================================
# FIGURE 4: Experiment Overview
# ============================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Pie chart of fault types
fault_types = ['Baseline', 'Latency Faults', 'Packet Loss Faults']
fault_counts = [1, 9, 10]
colors_pie = ['#95a5a6', '#3498db', '#e74c3c']

ax1.pie(fault_counts, labels=fault_types, colors=colors_pie, autopct='%1.0f%%',
       startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
ax1.set_title('Experiment Distribution (20 total)', fontsize=14, fontweight='bold')

# Bar chart of samples
categories = ['Total\nExperiments', 'Total\nSamples', 'Faulty\nSamples', 'Normal\nSamples']
values = [
    results['total_experiments'],
    results['total_samples'],
    results['total_samples'] * 0.033,  # Approximate from fault rate
    results['total_samples'] * 0.967
]

bars = ax2.bar(categories, values, color=['#3498db', '#2ecc71', '#e74c3c', '#95a5a6'], 
              alpha=0.7, edgecolor='black', linewidth=1.5)

for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height):,}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
ax2.set_title('Dataset Statistics', fontsize=14, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'experiment_overview.png', dpi=300, bbox_inches='tight')
print("  ✓ Generated: experiment_overview.png")

# ============================================================================
# FIGURE 5: Confusion Matrix (Simple version)
# ============================================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

model_names = ['GCN', 'GraphSAGE', 'Temporal GNN']
model_keys = [
    ('static_gnn', 'gcn'),
    ('static_gnn', 'graphsage'),
    ('temporal_gnn', None)
]

for ax, model_name, (key1, key2) in zip(axes, model_names, model_keys):
    if key2:
        metrics = results[key1][key2]['metrics']
    else:
        metrics = results[key1]['metrics']
    
    tp = metrics.get('tp', 0)
    fp = metrics.get('fp', 0)
    fn = metrics.get('fn', 0)
    tn = metrics.get('tn', 0)
    
    cm = np.array([[tn, fp], [fn, tp]])
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
               xticklabels=['Normal', 'Faulty'],
               yticklabels=['Normal', 'Faulty'],
               cbar=False, annot_kws={'fontsize': 14, 'fontweight': 'bold'})
    
    ax.set_title(model_name, fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)

plt.tight_layout()
plt.savefig(output_dir / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
print("  ✓ Generated: confusion_matrices.png")

print()
print("=" * 70)
print(" ✅ ALL FIGURES GENERATED SUCCESSFULLY")
print("=" * 70)
print()
print(f"Output directory: {output_dir.absolute()}")
print()
print("Files created:")
print("  1. accuracy_comparison.png     - Model accuracy bar chart")
print("  2. metrics_comparison.png      - Precision/Recall/F1 comparison")
print("  3. network_topology.png        - 15-node network diagram")
print("  4. experiment_overview.png     - Dataset statistics")
print("  5. confusion_matrices.png      - Classification results")
print()
print("These figures are ready for:")
print("  • Research paper")
print("  • Presentation slides")
print("  • Thesis documentation")
print("  • Demo video")
print()
