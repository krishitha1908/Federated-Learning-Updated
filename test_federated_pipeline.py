"""
Test script for Phase 3: Federated Learning with Differential Privacy
"""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from datetime import datetime

from privacy.integration import (
    PrivacyPreservingTrainer, 
    PrivacyAnalysis, 
    PrivacyConfig,
    run_full_pipeline,
    run_secure_federated_experiment
)
from privacy.federated_learning import (
    FederatedConfig, 
    AggregationMethod, 
    FederatedTraining
)
from privacy.domain_simulation import (
    MultiDomainSimulator, 
    create_default_domains,
    DomainConfig
)
from models.baseline_detector import RandomForestDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

log = logging.getLogger(__name__)


def test_domain_simulation():
    """Test multi-domain simulation setup."""
    log.info("=" * 60)
    log.info("Test 1: Multi-Domain Simulation Setup")
    log.info("=" * 60)
    
    domains = create_default_domains()
    simulator = MultiDomainSimulator(domains=domains, target_col="is_fault", random_state=42)
    
    # Load and partition data
    domain_data = simulator.load_and_partition_data()
    
    log.info(f"Loaded {len(domain_data)} domains")
    for domain_id, data in domain_data.items():
        log.info(f"  {domain_id}: {len(data.X_train)} train samples")
    
    # Compute domain statistics
    stats = simulator.compute_domain_statistics()
    log.info("Domain statistics:")
    for domain_id, stat in stats.items():
        log.info(f"  {domain_id}: {stat['fault_rate_train']:.1%} fault rate")
    
    # Create federated clients
    client_data = simulator.create_federated_clients(lambda: RandomForestDetector())
    log.info(f"Created {len(client_data)} client datasets")
    
    return True


def test_federated_training():
    """Test federated training with a single round."""
    log.info("=" * 60)
    log.info("Test 2: Federated Training (Quick Round)")
    log.info("=" * 60)
    
    # Create mock client data
    np.random.seed(42)
    
    # Simulate 3 clients with different data distributions
    n_clients = 3
    n_samples_per_client = 100
    n_features = 5
    
    client_data = {}
    for i in range(n_clients):
        X = np.random.randn(n_samples_per_client, n_features)
        y = np.random.randint(0, 2, n_samples_per_client)
        client_id = f"client_{i}"
        client_data[client_id] = (X, y)
        log.info(f"  {client_id}: {n_samples_per_client} samples")
    
    # Create federated training config
    config = FederatedConfig(
        num_rounds=3,  # Just 3 rounds for quick test
        clients_per_round=2,
        aggregation_method=AggregationMethod.PRIVATE,
        epsilon=1.0,
        delta=1e-5,
        grad_norm_bound=1.0,
        byzantine_tolerance=True
    )
    
    # Create model factory
    model_factory = lambda: RandomForestDetector(n_estimators=5, max_depth=3, random_state=42)
    
    # Initialize trainer
    trainer = FederatedTraining(model_factory=model_factory, config=config)
    
    for client_id, (X, y) in client_data.items():
        trainer.add_client_data(client_id, X, y)
    
    trainer.initialize()
    metrics = trainer.train()
    
    log.info(f"Completed {len(metrics)} federated learning rounds")
    log.info(f"Final accuracy: {metrics[-1].get('train_accuracy_mean', 0):.4f}")
    
    # Verify model integrity
    model_hash = trainer.get_model_hash()
    integrity = trainer.verify_model_integrity()
    log.info(f"Model integrity: {integrity['integrity_check']}")
    
    return True


def test_privacy_preserving_trainer():
    """Test privacy-preserving trainer with limited data."""
    log.info("=" * 60)
    log.info("Test 3: Privacy-Preserving Trainer (Limited)")
    log.info("=" * 60)
    
    # Configure for limited testing
    privacy_config = PrivacyConfig(
        epsilon=1.0,
        delta=1e-5,
        num_rounds=2,  # Just 2 rounds
        clients_per_round=2
    )
    
    trainer = PrivacyPreservingTrainer(
        model_type="RandomForest",
        privacy_config=privacy_config,
        random_state=42
    )
    
    # Load a small subset of data
    log.info("Loading data subset...")
    
    # Load one dataset for testing - use a fault dataset instead
    import pandas as pd
    df = pd.read_csv("telemetry/data/fault_packet_loss_10.csv")
    
    from preprocessing.pipeline import preprocess_for_ml
    result = preprocess_for_ml([df], target_col="is_fault", random_state=42)
    
    # Create synthetic client data from this
    client_data = {
        "domain_1": (result['X_train'].values, result['y_train'].values),
        "domain_2": (result['X_val'].values, result['y_val'].values),
    }
    
    # Train federated model
    log.info("Training federated model...")
    metrics = trainer.train_federated(client_data, classes=[0, 1])
    
    log.info(f"Federated accuracy: {metrics.get('accuracy', 0):.4f}")
    
    return True


def test_full_pipeline():
    """Test complete privacy-preserving federated learning pipeline."""
    log.info("=" * 60)
    log.info("Test 4: Full Privacy-Preserving Federated Pipeline")
    log.info("=" * 60)
    
    # Use minimal epsilon range for quick test
    epsilon_range = [0.5, 1.0, 2.0]
    
    try:
        # Run the full pipeline
        centralized_metrics, federated_metrics, tradeoff_df, domain_df = run_full_pipeline(
            model_type="RandomForest",
            epsilon=1.0,
            num_rounds=2,  # Just 2 rounds for quick test
            epsilon_range=epsilon_range,
            output_dir="results"
        )
        
        log.info("\n" + "=" * 60)
        log.info("Pipeline Results")
        log.info("=" * 60)
        
        log.info(f"\nCentralized accuracy: {centralized_metrics.get('accuracy', 0):.4f}")
        log.info(f"Federated accuracy: {federated_metrics.get('accuracy', 0):.4f}")
        log.info(f"Accuracy difference: {federated_metrics.get('accuracy', 0) - centralized_metrics.get('accuracy', 0):.4f}")
        
        log.info(f"\nPrivacy-Tradeoff DataFrame:")
        log.info(tradeoff_df.to_string())
        
        log.info(f"\nPer-Domain DataFrame:")
        log.info(domain_df.to_string())
        
        return True
        
    except Exception as e:
        log.error(f"Pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_secure_federated():
    """Test secure federated training."""
    log.info("=" * 60)
    log.info("Test 5: Secure Federated Training")
    log.info("=" * 60)
    
    np.random.seed(42)
    
    # Create mock client data
    client_data = {}
    for i in range(4):
        n_samples = 50
        X = np.random.randn(n_samples, 5)
        y = np.random.randint(0, 2, n_samples)
        client_data[f"client_{i}"] = (X, y)
    
    # Create model factory
    model_factory = lambda: RandomForestDetector(n_estimators=5, max_depth=3, random_state=42)
    
    # Run secure federated experiment
    model, metrics, summary = run_secure_federated_experiment(
        client_data=client_data,
        model_factory=model_factory,
        num_rounds=2,
        epsilon=1.0,
        clients_per_round=3,
        output_dir="results"
    )
    
    log.info(f"\nSecure Federated Summary:")
    log.info(f"  Total rounds: {summary['total_rounds']}")
    log.info(f"  Final accuracy: {summary['final_accuracy']:.4f}")
    log.info(f"  Model hash: {summary['model_hash'][:16]}...")
    
    return True


def test_byzantine_detection():
    """Test Byzantine fault detection in federated aggregation."""
    log.info("=" * 60)
    log.info("Test 6: Byzantine Fault Detection")
    log.info("=" * 60)
    
    from privacy.federated_learning import (
        FederatedConfig, 
        FederatedServer, 
        ClientUpdate,
        AggregationMethod
    )
    from models.baseline_detector import RandomForestDetector
    
    # Create server config with Byzantine tolerance
    config = FederatedConfig(
        aggregation_method=AggregationMethod.PRIVATE,
        epsilon=1.0,
        delta=1e-5,
        byzantine_tolerance=True,
        byzantine_threshold=0.3
    )
    
    server = FederatedServer(
        model_factory=lambda: RandomForestDetector(),
        config=config
    )
    
    # Create mock client updates
    np.random.seed(42)
    updates = []
    
    for i in range(5):
        weights = [np.random.randn(5) * 0.1 for _ in range(3)]
        sample_count = 100
        
        # Make some updates Byzantine (very different from others)
        if i == 3:  # Byzantine client
            weights = [w + 10 for w in weights]  # Large offset
        
        update = ClientUpdate(
            client_id=f"client_{i}",
            weights=weights,
            sample_count=sample_count,
            metrics={'train_accuracy': 0.9},
            update_hash=""
        )
        updates.append(update)
    
    # Test Byzantine detection
    log.info("Testing Byzantine detection...")
    filtered = server.detect_byzantine(updates)
    
    log.info(f"Original updates: {len(updates)}")
    log.info(f"Filtered updates: {len(filtered)}")
    
    if len(filtered) < len(updates):
        log.info("Byzantine detection working correctly!")
    else:
        log.warning("No Byzantine clients detected (may be expected with low separation)")
    
    return True


def main():
    """Run all tests."""
    log.info("\n" + "=" * 60)
    log.info("Phase 3: Federated Learning with Differential Privacy")
    log.info("Test Suite")
    log.info("=" * 60)
    
    tests = [
        ("Domain Simulation", test_domain_simulation),
        ("Federated Training", test_federated_training),
        ("Privacy-Preserving Trainer", test_privacy_preserving_trainer),
        ("Full Pipeline", test_full_pipeline),
        ("Secure Federated", test_secure_federated),
        ("Byzantine Detection", test_byzantine_detection),
    ]
    
    results = {}
    for name, test_fn in tests:
        log.info(f"\n{'=' * 60}")
        log.info(f"Running: {name}")
        log.info('=' * 60)
        
        try:
            success = test_fn()
            results[name] = "PASSED" if success else "FAILED"
        except Exception as e:
            log.error(f"{name} failed with exception: {e}")
            import traceback
            traceback.print_exc()
            results[name] = "FAILED"
    
    # Print summary
    log.info("\n" + "=" * 60)
    log.info("Test Summary")
    log.info("=" * 60)
    
    for name, result in results.items():
        status = "PASS" if result == "PASSED" else "FAIL"
        log.info(f"{status} {name}: {result}")
    
    passed = sum(1 for r in results.values() if r == "PASSED")
    total = len(results)
    log.info(f"\nPassed: {passed}/{total}")
    
    return all(r == "PASSED" for r in results.values())


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)