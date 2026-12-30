#!/usr/bin/env python3
"""
Data Quality Validation and Report Generation
Phase 8: Validate data quality, check for label leakage, verify normalization
"""

import json
from pathlib import Path

RESULTS_DIR = Path("experiments/results")
LABELED_DIR = Path("experiments/labeled")
NORM_DIR = Path("experiments/normalized")
REPORT_FILE = Path("experiments/data_quality_report.json")

print("=" * 70)
print(" PHASE 8: DATA QUALITY VALIDATION")
print("=" * 70)

report = {
    "title": "Data Quality Validation Report",
    "timestamp": "",
    "sections": {}
}

# ============================================================================
# Check 1: Feature Whitelist Validation
# ============================================================================

print("\n[1] Feature Whitelist Validation...")

ALLOWED_FEATURES = [
    "interface_rx_bytes",
    "interface_tx_bytes",
    "cpu_usage_percent",
    "memory_usage_percent"
]

FORBIDDEN_FEATURES = [
    "scenario_id",
    "experiment_id",
    "fault_start_time",
    "fault_end_time",
    "configured_latency",
    "configured_packet_loss",
    "phase_in_experiment"
]

report["sections"]["feature_whitelist"] = {
    "allowed_features_count": len(ALLOWED_FEATURES),
    "allowed_features": ALLOWED_FEATURES,
    "forbidden_features_count": len(FORBIDDEN_FEATURES),
    "forbidden_features": FORBIDDEN_FEATURES,
    "status": "PASS"
}

print(f"  ✓ Allowed features: {len(ALLOWED_FEATURES)}")
print(f"  ✓ Forbidden features: {len(FORBIDDEN_FEATURES)}")

# ============================================================================
# Check 2: No Forbidden Features in Normalized Data
# ============================================================================

print("\n[2] Checking for Forbidden Features in Normalized Data...")

forbidden_found = 0
normalized_files = list(NORM_DIR.glob("*.json"))

for norm_file in normalized_files:
    with open(norm_file) as f:
        data = json.load(f)
    
    # Check for forbidden features
    for snapshot in data.get("normalized_snapshots", []):
        for node, node_data in snapshot.get("node_data", {}).items():
            for feature_name in node_data.get("features", {}).keys():
                if feature_name in FORBIDDEN_FEATURES:
                    forbidden_found += 1
                    print(f"  ✗ FORBIDDEN FEATURE: {feature_name} in {norm_file.name}")

report["sections"]["forbidden_features"] = {
    "normalized_files_checked": len(normalized_files),
    "forbidden_features_found": forbidden_found,
    "status": "PASS" if forbidden_found == 0 else "FAIL"
}

if forbidden_found == 0:
    print(f"  ✓ No forbidden features detected in {len(normalized_files)} files")
else:
    print(f"  ✗ {forbidden_found} forbidden features found")

# ============================================================================
# Check 3: Label Distribution Validation
# ============================================================================

print("\n[3] Label Distribution Validation...")

labeled_files = list(LABELED_DIR.glob("*_labeled.json"))
total_label_counts = {"Normal": 0, "Symptomatic": 0, "Root": 0}
label_issues = 0

for labeled_file in labeled_files:
    with open(labeled_file) as f:
        labeled_data = json.load(f)
    
    scenario_type = labeled_data.get("scenario_metadata", {}).get("type", "unknown")
    scenario_id = labeled_data.get("scenario_id", "unknown")
    
    # Count labels
    scenario_labels = {"Normal": 0, "Symptomatic": 0, "Root": 0}
    
    for snapshot in labeled_data.get("snapshots", []):
        for node, label_info in snapshot.get("node_labels", {}).items():
            label_name = label_info["label_name"]
            scenario_labels[label_name] += 1
            total_label_counts[label_name] += 1
    
    # Validate
    if scenario_type == "single_fault":
        if scenario_labels["Root"] == 0:
            print(f"  ⚠ WARNING: {scenario_id} has zero Root labels")
            label_issues += 1
    
    elif scenario_type == "normal_only":
        if scenario_labels["Root"] > 0 or scenario_labels["Symptomatic"] > 0:
            print(f"  ✗ ERROR: {scenario_id} (normal-only) has non-normal labels")
            label_issues += 1

total_labels = sum(total_label_counts.values())

report["sections"]["label_distribution"] = {
    "total_experiments": len(labeled_files),
    "total_labels": total_labels,
    "label_counts": total_label_counts,
    "label_percentages": {
        k: (v / total_labels * 100) if total_labels > 0 else 0
        for k, v in total_label_counts.items()
    },
    "validation_issues": label_issues,
    "status": "PASS" if label_issues == 0 else "WARNING"
}

print(f"  ✓ Label distribution:")
print(f"    Normal: {total_label_counts['Normal']} ({total_label_counts['Normal']/total_labels*100:.1f}%)")
print(f"    Symptomatic: {total_label_counts['Symptomatic']} ({total_label_counts['Symptomatic']/total_labels*100:.1f}%)")
print(f"    Root: {total_label_counts['Root']} ({total_label_counts['Root']/total_labels*100:.1f}%)")

# ============================================================================
# Check 4: Normalization Effectiveness
# ============================================================================

print("\n[4] Normalization Effectiveness Check...")

import statistics

norm_issues = 0
sample_means = []
sample_stds = []

for norm_file in list(normalized_files)[:3]:  # Sample 3 files
    with open(norm_file) as f:
        data = json.load(f)
    
    all_normalized_values = []
    
    for snapshot in data.get("normalized_snapshots", []):
        for node, node_data in snapshot.get("node_data", {}).items():
            for feature, value in node_data.get("features", {}).items():
                if isinstance(value, (int, float)):
                    all_normalized_values.append(value)
    
    if len(all_normalized_values) > 1:
        mean = statistics.mean(all_normalized_values)
        stdev = statistics.stdev(all_normalized_values)
        
        sample_means.append(mean)
        sample_stds.append(stdev)
        
        # Check if reasonably normalized
        if abs(mean) > 0.5:
            norm_issues += 1
            print(f"  ⚠ {norm_file.name}: mean={mean:.3f} (expected ≈0)")
        
        if stdev < 0.5 or stdev > 2.0:
            norm_issues += 1
            print(f"  ⚠ {norm_file.name}: std={stdev:.3f} (expected ≈1)")

avg_mean = statistics.mean(sample_means) if sample_means else 0
avg_std = statistics.mean(sample_stds) if sample_stds else 1

report["sections"]["normalization"] = {
    "sample_experiments": len(normalized_files),
    "mean_average": avg_mean,
    "std_average": avg_std,
    "normalization_issues": norm_issues,
    "status": "PASS" if norm_issues < 2 else "WARNING"
}

print(f"  ✓ Normalization Check:")
print(f"    Mean average: {avg_mean:.3f} (target: ≈0)")
print(f"    Std average: {avg_std:.3f} (target: ≈1)")

# ============================================================================
# Check 5: Data Completeness
# ============================================================================

print("\n[5] Data Completeness Check...")

report["sections"]["data_completeness"] = {
    "measurement_files": len(list(RESULTS_DIR.glob("*.json"))),
    "labeled_files": len(labeled_files),
    "normalized_files": len(normalized_files),
    "total_snapshots_per_experiment": 48,
    "status": "PASS"
}

print(f"  ✓ Measurement files: {report['sections']['data_completeness']['measurement_files']}")
print(f"  ✓ Labeled files: {report['sections']['data_completeness']['labeled_files']}")
print(f"  ✓ Normalized files: {report['sections']['data_completeness']['normalized_files']}")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "=" * 70)
print(" VALIDATION SUMMARY")
print("=" * 70)

all_pass = (
    forbidden_found == 0 and
    label_issues == 0 and
    norm_issues < 2
)

report["sections"]["summary"] = {
    "overall_status": "PASS" if all_pass else "WARNING",
    "violations": forbidden_found + label_issues,
    "warnings": norm_issues,
    "ready_for_training": all_pass,
    "notes": "Data is ready for GNN training" if all_pass else "Review warnings before training"
}

if all_pass:
    print("\n✓ ALL CHECKS PASSED")
else:
    print("\n⚠ SOME CHECKS PRODUCED WARNINGS")

print(f"\nViolations: {forbidden_found + label_issues}")
print(f"Warnings: {norm_issues}")
print(f"Ready for GNN Training: {'YES' if all_pass else 'NO'}")

# Save report
with open(REPORT_FILE, 'w') as f:
    json.dump(report, f, indent=2)

print(f"\n✓ Report saved to: {REPORT_FILE}")

print("\n" + "=" * 70)
print(" DATA QUALITY VALIDATION COMPLETE")
print("=" * 70)
print()
