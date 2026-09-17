#!/usr/bin/env python3
"""
Quick test of the full preprocessing and baseline detection pipeline.

Uses only enhanced schema datasets (all 17 columns).
"""

import logging
logging.basicConfig(level=logging.INFO)

from pathlib import Path

# Load and preprocess
from preprocessing.pipeline import load_datasets, preprocess_for_ml

dfs = load_datasets([
    Path("telemetry/data/fault_packet_loss_30.csv"),
    Path("telemetry/data/fault_packet_loss_10.csv"),
    Path("telemetry/data/fault_packet_loss_50.csv"),
    Path("telemetry/data/fault_latency_50ms.csv"),
    Path("telemetry/data/recovery_telemetry.csv"),
], column_subset=[
    "timestamp", "experiment_id", "node", "domain", "role", "interface",
    "fault_label", "cpu_load", "memory_available_kb",
    "rx_packets", "tx_packets", "rx_errors", "tx_errors",
    "packet_loss_percentage", "avg_latency_ms", "min_latency_ms", "max_latency_ms",
])

result = preprocess_for_ml(dfs, target_col="is_fault", random_state=42)

print(f"Preprocessed: {len(result['X_train'])} train, {len(result['X_val'])} val, {len(result['X_test'])} test")
print(f"Features: {len(result['feature_columns'])}")
print(f"X_train dtypes: {dict(result['X_train'].dtypes.items())}")
print(f"Classes: {result['target_classes']}")

# Run all baseline models for comparison
from models.baseline_detector import (
    evaluate_all_models,
    RandomForestDetector,
    LogisticRegressionDetector,
    XGBoostDetector,
)

models_dict = {
    "RandomForest": RandomForestDetector(n_estimators=10, max_depth=5, random_state=42),
    "LogisticRegression": LogisticRegressionDetector(),
    "XGBoost": XGBoostDetector(n_estimators=10, max_depth=5, random_state=42),
}

metrics = evaluate_all_models(
    models=models_dict,
    X_train=result['X_train'],
    y_train=result['y_train'],
    X_val=result['X_val'],
    y_val=result['y_val'],
    classes=result['target_classes'],
)

print("\nModel comparison (validation set):")
for name, m in metrics.items():
    print(f"\n{name}:")
    for k, v in m.items():
        if 'accuracy' in k or 'precision' in k or 'recall' in k or 'f1' in k:
            print(f"  {k}: {v:.4f}")

print("\n✅ Pipeline test complete!")
