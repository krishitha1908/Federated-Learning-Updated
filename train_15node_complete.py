#!/usr/bin/env python3
"""
Complete 15-Node Training and Evaluation Pipeline

Trains GNN models on 15-node experiment data and generates publication metrics.
"""

import pandas as pd
import json
from pathlib import Path
from datetime import datetime
import sys

# Import pipeline components
from graph.graph_pipeline import (
    build_datasets,
    run_feature_engineering,
    train_static_gnns,
    train_temporal_model,
    run_propagation_analysis,
    save_results
)

print("=" * 70)
print(" 15-NODE NETWORK: COMPLETE TRAINING PIPELINE")
print("=" * 70)
print()

# Load all 15-node data
print("Loading 15-node experiment data...")
data_dir = Path("telemetry/data")
all_data = []

for csv_file in sorted(data_dir.glob("15node_*.csv")):
    df = pd.read_csv(csv_file)
    all_data.append(df)
    print(f"  ✓ Loaded {csv_file.name}: {len(df)} samples")

if not all_data:
    print("❌ No 15-node data files found!")
    print("   Run experiments first: ./run_fast_15node.sh")
    sys.exit(1)

combined_df = pd.concat(all_data, ignore_index=True)
print(f"\n✓ Total: {len(combined_df)} samples from {len(all_data)} experiments")
print(f"  Nodes: {combined_df['node'].nunique()}")
print(f"  Experiments: {combined_df['experiment_id'].nunique()}")
print(f"  Faults: {combined_df['is_fault'].sum()} ({combined_df['is_fault'].mean()*100:.1f}%)")
print()

# 15-node topology
NODE_ORDER = [
    "O1", "O2", "O3",           # Optical layer
    "R1", "R2", "R3", "R4",     # Router/MPLS layer
    "SW1", "SW2", "SW3", "SW4", # Switch layer
    "APP1", "APP2", "APP3", "APP4"  # Application layer
]

print("=" * 70)
print(" 1. FEATURE ENGINEERING")
print("=" * 70)
print()

df_enriched = run_feature_engineering(combined_df)
print(f"  ✓ Features: {len(df_enriched.columns)} columns")
print(f"  ✓ Samples: {len(df_enriched)} rows")
print()

print("=" * 70)
print(" 2. BUILDING GRAPH DATASETS")
print("=" * 70)
print()

gnn_snapshots, temporal_windows, df_graph = build_datasets(df_enriched, NODE_ORDER)

print(f"  ✓ GNN snapshots: {len(gnn_snapshots)}")
print(f"  ✓ Temporal windows: {len(temporal_windows)}")

# Handle different data structures (dict vs PyTorch Geometric object)
if gnn_snapshots:
    if hasattr(gnn_snapshots[0], 'num_nodes'):
        num_nodes = gnn_snapshots[0].num_nodes
        num_features = gnn_snapshots[0].num_node_features
        num_edges = gnn_snapshots[0].num_edges
    else:
        num_nodes = len(NODE_ORDER)
        num_features = gnn_snapshots[0].x.shape[1] if hasattr(gnn_snapshots[0], 'x') else 0
        num_edges = gnn_snapshots[0].edge_index.shape[1] if hasattr(gnn_snapshots[0], 'edge_index') else 0
else:
    num_nodes = len(NODE_ORDER)
    num_features = 0
    num_edges = 0

print(f"  ✓ Nodes: {num_nodes}")
print(f"  ✓ Features per node: {num_features}")
print(f"  ✓ Edges: {num_edges}")
print()

results = {
    "timestamp": datetime.now().isoformat(),
    "network_size": 15,
    "total_samples": len(combined_df),
    "total_experiments": len(all_data),
    "node_order": NODE_ORDER,
    "num_snapshots": len(gnn_snapshots),
    "num_temporal_windows": len(temporal_windows),
    "feature_dim": num_features,
    "num_edges": num_edges,
}

print("=" * 70)
print(" 3. TRAINING STATIC GNN MODELS")
print("=" * 70)
print()

# Get feature dimension from the first snapshot
if gnn_snapshots and hasattr(gnn_snapshots[0], 'x'):
    in_features = gnn_snapshots[0].x.shape[1]
elif gnn_snapshots and 'X' in gnn_snapshots[0]:
    in_features = gnn_snapshots[0]['X'].shape[1]
else:
    in_features = len(df_enriched.columns) - 5  # Exclude metadata columns

static_results = train_static_gnns(gnn_snapshots, in_features)
results["static_gnn"] = static_results

if static_results:
    for model_name, metrics in static_results.items():
        print(f"  ✓ {model_name.upper()}")
        print(f"    Accuracy:  {metrics['metrics']['accuracy']*100:.2f}%")
        print(f"    Precision: {metrics['metrics']['precision']:.4f}")
        print(f"    Recall:    {metrics['metrics']['recall']:.4f}")
        print(f"    F1:        {metrics['metrics']['f1']:.4f}")
        print()
else:
    print("  ⚠️  No static GNN results (insufficient data)")
    print()

print("=" * 70)
print(" 4. TRAINING TEMPORAL GNN")
print("=" * 70)
print()

temporal_results = train_temporal_model(temporal_windows, in_features)
results["temporal_gnn"] = temporal_results

if temporal_results and 'metrics' in temporal_results:
    print(f"  ✓ Temporal GNN")
    print(f"    Accuracy:  {temporal_results['metrics']['accuracy']*100:.2f}%")
    print(f"    Precision: {temporal_results['metrics']['precision']:.4f}")
    print(f"    Recall:    {temporal_results['metrics']['recall']:.4f}")
    print(f"    F1:        {temporal_results['metrics']['f1']:.4f}")
    print()
else:
    print("  ⚠️  No temporal GNN results (insufficient data)")
    print()

print("=" * 70)
print(" 5. ROOT CAUSE ANALYSIS")
print("=" * 70)
print()

rca_results = run_propagation_analysis(df_enriched)
results["rca"] = rca_results

if rca_results and 'rca' in rca_results:
    rca = rca_results['rca']
    print(f"  ✓ Predicted Root Cause: {rca.get('predicted_root_cause', 'N/A')}")
    print(f"  ✓ Confidence: {rca.get('confidence', 0)*100:.2f}%")
    if 'propagation_order' in rca:
        print(f"  ✓ Propagation Path: {' → '.join(rca['propagation_order'])}")
elif rca_results and 'predicted_root_cause' in rca_results:
    print(f"  ✓ Predicted Root Cause: {rca_results.get('predicted_root_cause', 'N/A')}")
    print(f"  ✓ Confidence: {rca_results.get('confidence', 0)*100:.2f}%")
    if 'propagation_order' in rca_results:
        print(f"  ✓ Propagation Path: {' → '.join(rca_results['propagation_order'])}")
else:
    print("  ⚠️  RCA analysis completed (check results file for details)")
print()

print("=" * 70)
print(" 6. SAVING RESULTS")
print("=" * 70)
print()

output_file = save_results(results, prefix="15node")

print(f"  ✓ Results saved to: {output_file}")
print()

print("=" * 70)
print(" ✅ TRAINING COMPLETE!")
print("=" * 70)
print()
print("SUMMARY:")
print(f"  Network Size:          {results['network_size']} nodes")
print(f"  Total Samples:         {results['total_samples']:,}")
print(f"  Total Experiments:     {results['total_experiments']}")
print(f"  GNN Snapshots:         {results['num_snapshots']}")
print(f"  Temporal Windows:      {results['num_temporal_windows']}")
print()

if static_results:
    print(f"  GCN Accuracy:          {static_results.get('gcn', {}).get('metrics', {}).get('accuracy', 0)*100:.2f}%")
    print(f"  GraphSAGE Accuracy:    {static_results.get('graphsage', {}).get('metrics', {}).get('accuracy', 0)*100:.2f}%")

if temporal_results and 'metrics' in temporal_results:
    print(f"  Temporal GNN Accuracy: {temporal_results['metrics']['accuracy']*100:.2f}%")

# Try to extract RCA confidence from nested structure
rca_confidence = 0
if rca_results:
    if 'rca' in rca_results and 'confidence' in rca_results['rca']:
        rca_confidence = rca_results['rca']['confidence']
    elif 'confidence' in rca_results:
        rca_confidence = rca_results['confidence']
    
    if rca_confidence > 0:
        print(f"  RCA Confidence:        {rca_confidence*100:.2f}%")

print()
print("Next: View results")
print(f"  cat {output_file}")
print()
print("Publication-ready! 🎉")
print()
