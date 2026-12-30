#!/usr/bin/env python3
"""
Simple Normalization Pipeline
Phase 6: Calculate baseline statistics
Phase 7: Normalize using per-node z-score
"""

import json
import statistics
from pathlib import Path

RESULTS_DIR = Path("experiments/results")
LABELED_DIR = Path("experiments/labeled")
NORM_DIR = Path("experiments/normalization")
NORM_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# PHASE 6: CALCULATE BASELINE STATISTICS
# ============================================================================

print("=" * 70)
print(" PHASE 6: CALCULATE BASELINE STATISTICS")
print("=" * 70)

baseline_stats = {}  # {node: {feature: {mean, std, min, max}}}

# Features to track
FEATURES = [
    "interface_rx_bytes",
    "interface_tx_bytes",
    "cpu_usage_percent",
    "memory_usage_percent"
]

all_nodes = ["R1", "R2", "APP1", "APP2", "APP3"]

# Initialize
for node in all_nodes:
    baseline_stats[node] = {}
    for feature in FEATURES:
        baseline_stats[node][feature] = []

# Collect baseline phase data from all measurements
print("\n[1] Collecting baseline phase data...")

measurement_files = list(RESULTS_DIR.glob("*_measurements.json"))

for meas_file in measurement_files:
    with open(meas_file) as f:
        measurements = json.load(f)
    
    # Extract baseline phase only
    baseline_snapshots = measurements.get("measurements", {}).get("baseline", {})
    
    for snap_num_str, snapshot_data in baseline_snapshots.items():
        for node, node_metrics in snapshot_data.get("nodes", {}).items():
            # Collect feature values
            for feature in FEATURES:
                if feature in node_metrics:
                    value = node_metrics[feature]
                    if isinstance(value, (int, float)):
                        baseline_stats[node][feature].append(float(value))

print(f"  ✓ Processed {len(measurement_files)} measurement files")

# Calculate statistics
print("\n[2] Calculating per-node statistics...")

for node in all_nodes:
    print(f"\n  {node}:")
    for feature in FEATURES:
        values = baseline_stats[node][feature]
        
        if len(values) > 1:
            mean = statistics.mean(values)
            stdev = statistics.stdev(values)
            min_val = min(values)
            max_val = max(values)
            
            baseline_stats[node][feature] = {
                "mean": mean,
                "std": stdev,
                "min": min_val,
                "max": max_val,
                "count": len(values)
            }
            
            print(f"    {feature}: mean={mean:.2f}, std={stdev:.2f} ({len(values)} samples)")
        else:
            # Fallback if no data
            baseline_stats[node][feature] = {
                "mean": 0.0,
                "std": 1.0,
                "min": 0.0,
                "max": 0.0,
                "count": 0
            }

# Save baseline statistics
stats_file = NORM_DIR / "baseline_statistics.json"
with open(stats_file, 'w') as f:
    json.dump({
        "description": "Per-node baseline statistics for z-score normalization",
        "baseline_stats": baseline_stats,
        "features": FEATURES,
        "nodes": all_nodes
    }, f, indent=2)

print(f"\n✓ Baseline statistics saved to: {stats_file}")

# ============================================================================
# PHASE 7: NORMALIZE EXPERIMENTS
# ============================================================================

print("\n" + "=" * 70)
print(" PHASE 7: NORMALIZE EXPERIMENTS USING PER-NODE Z-SCORE")
print("=" * 70)

NORMALIZED_DIR = Path("experiments/normalized")
NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)

def normalize_value(node, feature, value, stats):
    """Apply z-score normalization"""
    if node not in stats or feature not in stats[node]:
        return None
    
    node_stats = stats[node][feature]
    mean = node_stats.get("mean", 0.0)
    std = node_stats.get("std", 1.0)
    
    if std == 0:
        std = 1.0
    
    normalized = (float(value) - mean) / std
    return normalized

# Normalize each experiment
print("\n[1] Normalizing experiments...")

labeled_files = sorted(LABELED_DIR.glob("*_labeled.json"))

for i, labeled_file in enumerate(labeled_files, 1):
    scenario_id = labeled_file.stem.replace("_labeled", "")
    
    # Load measurements
    meas_file = RESULTS_DIR / f"{scenario_id}_measurements.json"
    with open(meas_file) as f:
        measurements = json.load(f)
    
    # Load labeled data
    with open(labeled_file) as f:
        labeled_data = json.load(f)
    
    # Create normalized dataset
    normalized_data = {
        "scenario_id": scenario_id,
        "scenario_metadata": labeled_data["scenario_metadata"],
        "normalized_snapshots": []
    }
    
    # Process each snapshot
    for labeled_snapshot in labeled_data["snapshots"]:
        phase = labeled_snapshot["phase"]
        snap_num = labeled_snapshot["snapshot_number"]
        
        # Get measurements for this snapshot
        measurements_in_phase = measurements["measurements"][phase]
        snapshot_meas = measurements_in_phase.get(str(snap_num), {})
        
        normalized_snapshot = {
            "phase": phase,
            "snapshot_number": snap_num,
            "timestamp": labeled_snapshot["timestamp"],
            "node_data": {}
        }
        
        # Normalize each node
        for node, label_info in labeled_snapshot["node_labels"].items():
            node_metrics = snapshot_meas.get("nodes", {}).get(node, {})
            
            normalized_metrics = {}
            
            # Normalize each feature
            for feature in FEATURES:
                if feature in node_metrics:
                    value = node_metrics[feature]
                    normalized_value = normalize_value(node, feature, value, baseline_stats)
                    
                    if normalized_value is not None:
                        normalized_metrics[feature] = normalized_value
            
            # Add label
            normalized_snapshot["node_data"][node] = {
                "features": normalized_metrics,
                "label": label_info["label"],
                "label_type": label_info["label_type"]
            }
        
        normalized_data["normalized_snapshots"].append(normalized_snapshot)
    
    # Save normalized data
    norm_file = NORMALIZED_DIR / f"{scenario_id}_normalized.json"
    with open(norm_file, 'w') as f:
        json.dump(normalized_data, f, indent=2)
    
    print(f"  ✓ [{i}/{len(labeled_files)}] {scenario_id}")

print(f"\n✓ Normalized {len(labeled_files)} experiments")

# ============================================================================
# VERIFICATION
# ============================================================================

print("\n" + "=" * 70)
print(" NORMALIZATION VERIFICATION")
print("=" * 70)

print("\n[1] Checking normalization effectiveness...")

# Sample a few normalized snapshots
sample_normalized_file = NORMALIZED_DIR / "FAULT_LAT_R1_L_001_normalized.json"

with open(sample_normalized_file) as f:
    sample_data = json.load(f)

# Calculate mean and std of normalized features
all_normalized_values = []

for snapshot in sample_data["normalized_snapshots"]:
    for node, node_data in snapshot["node_data"].items():
        for feature, value in node_data["features"].items():
            if isinstance(value, (int, float)):
                all_normalized_values.append(value)

if all_normalized_values:
    sample_mean = statistics.mean(all_normalized_values)
    sample_std = statistics.stdev(all_normalized_values) if len(all_normalized_values) > 1 else 0
    
    print(f"  Sample normalized values (from {sample_normalized_file.name}):")
    print(f"    Mean: {sample_mean:.3f} (target: ≈0)")
    print(f"    Std: {sample_std:.3f} (target: ≈1)")
    
    if abs(sample_mean) < 0.5 and 0.5 < sample_std < 2.0:
        print(f"    ✓ Normalization effective")
    else:
        print(f"    ⚠ Normalization check: values outside expected range")

print("\n" + "=" * 70)
print(" NORMALIZATION COMPLETE")
print("=" * 70)
print(f"\nResults:")
print(f"  Baseline statistics: {NORM_DIR / 'baseline_statistics.json'}")
print(f"  Normalized experiments: {NORMALIZED_DIR} ({len(list(NORMALIZED_DIR.glob('*.json')))} files)")
print(f"  Features normalized: {len(FEATURES)}")
print(f"  Nodes normalized: {len(all_nodes)}")
print()
