#!/usr/bin/env python3
"""
Test script for privacy-preserving federated learning pipeline.

Tests:
1. Data loading and partitioning across domains
2. Federated training with differential privacy
3. Comparison of centralized vs federated performance
4. Privacy-utility tradeoff analysis
"""

import logging
import numpy as np
logging.basicConfig(level=logging.INFO)

from privacy.integration import run_full_pipeline, PrivacyPreservingTrainer, PrivacyConfig

# Test 1: Run full pipeline
print("=" * 60)
print("Test 1: Full Federated Learning Pipeline")
print("=" * 60)

centralized_metrics, federated_metrics, tradeoff_df = run_full_pipeline(
    model_type="RandomForest",
    epsilon=1.0,
    num_rounds=5
)

print(f"\nCentralized accuracy: {centralized_metrics.get('accuracy', 0):.4f}")
print(f"Federated accuracy: {federated_metrics.get('accuracy', 0):.4f}")

# Test 2: Privacy-utility tradeoff
print("\n" + "=" * 60)
print("Test 2: Privacy-Utility Tradeoff")
print("=" * 60)

print("\nTradeoff analysis results:")
print(tradeoff_df.to_string(index=False))

# Test 3: Multiple models
print("\n" + "=" * 60)
print("Test 3: Different Model Types")
print("=" * 60)

for model_type in ["RandomForest", "LogisticRegression"]:
    print(f"\n--- Testing {model_type} ---")
    privacy_config = PrivacyConfig(epsilon=1.0, num_rounds=3)
    trainer = PrivacyPreservingTrainer(model_type=model_type, privacy_config=privacy_config)
    
    try:
        trainer.load_and_partition_data()
        client_data = trainer.simulator.create_federated_clients(trainer.model_factory)
        
        # Train centralized
        centralized_metrics = trainer.train_centralized(
            X_train=np.vstack([d.X_train for d in trainer.simulator.domain_data.values()]),
            y_train=np.concatenate([d.y_train for d in trainer.simulator.domain_data.values()]),
            X_test=np.vstack([d.X_test for d in trainer.simulator.domain_data.values()]),
            y_test=np.concatenate([d.y_test for d in trainer.simulator.domain_data.values()]),
            classes=[0, 1]
        )
        
        # Train federated
        federated_metrics = trainer.train_federated(client_data, classes=[0, 1])
        
        print(f"  Centralized: acc={centralized_metrics.get('accuracy', 0):.4f}")
        print(f"  Federated: acc={federated_metrics.get('accuracy', 0):.4f}")
    except Exception as e:
        print(f"  Error: {e}")

print("\n" + "=" * 60)
print("ALL TESTS COMPLETE!")
print("=" * 60)
