#!/usr/bin/env python3
"""Demo script for baseline model training - suitable for screenshots."""

from models.baseline_detector import RandomForestDetector, evaluate_model
from preprocessing.pipeline import preprocess_for_ml
import pandas as pd

print('='*60)
print('BASELINE MODEL TRAINING DEMO')
print('='*60)

# Load dataset
print('\n[*] Loading dataset: fault_packet_loss_10.csv')
dfs = [pd.read_csv('telemetry/data/fault_packet_loss_10.csv')]
print(f'   Loaded {len(dfs[0])} samples')

# Preprocess
print('\n[*] Preprocessing data...')
result = preprocess_for_ml(dfs, target_col='is_fault', random_state=42)

print(f'   [OK] Train samples: {result["X_train"].shape[0]}')
print(f'   [OK] Validation samples: {result["X_val"].shape[0]}')
print(f'   [OK] Test samples: {result["X_test"].shape[0]}')
print(f'   [OK] Feature dimensions: {result["X_train"].shape[1]}')

# Train model
print('\n[*] Training Random Forest model...')
model = RandomForestDetector(n_estimators=50, max_depth=10, random_state=42)
model.fit(result['X_train'], result['y_train'])
print('   [OK] Model trained successfully')

# Evaluate
print('\n[*] Evaluation Results:')
y_pred_train = model.predict(result['X_train'])
y_pred_test = model.predict(result['X_test'])

train_metrics = evaluate_model(result['y_train'], y_pred_train)
test_metrics = evaluate_model(result['y_test'], y_pred_test)

print(f'   Train Accuracy: {train_metrics["accuracy"]:.2%}')
print(f'   Test Accuracy:  {test_metrics["accuracy"]:.2%}')

if 'precision' in test_metrics and test_metrics.get('precision', 0) > 0:
    print(f'   Precision:      {test_metrics["precision"]:.2%}')
    print(f'   Recall:         {test_metrics["recall"]:.2%}')
    print(f'   F1-Score:       {test_metrics["f1"]:.2%}')

print('\n' + '='*60)
print('[SUCCESS] BASELINE MODEL DEMO COMPLETE')
print('='*60)
