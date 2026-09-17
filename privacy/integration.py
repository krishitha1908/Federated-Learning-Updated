"""
Integration Module - Connects federated learning with existing models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import logging
from copy import deepcopy
import json
from pathlib import Path
from datetime import datetime

from models.baseline_detector import RandomForestDetector, LogisticRegressionDetector, XGBoostDetector, SKLearnClassifier, evaluate_model
from privacy.federated_learning import FederatedTraining, FederatedConfig, AggregationMethod, run_secure_federated_training
from privacy.domain_simulation import MultiDomainSimulator, DomainConfig, create_default_domains, DomainData

log = logging.getLogger(__name__)


@dataclass
class PrivacyConfig:
    epsilon: float = 1.0
    delta: float = 1e-5
    grad_norm_bound: float = 1.0
    num_rounds: int = 10
    clients_per_round: int = 3
    noise_multiplier: float = 0.1


class PrivacyPreservingTrainer:
    """
    Privacy-preserving federated learning trainer.
    
    Combines federated learning with differential privacy to train
    models across multiple domains while preserving data privacy.
    """
    
    def __init__(
        self, 
        model_type: str = "RandomForest", 
        privacy_config: PrivacyConfig = None, 
        target_col: str = "is_fault",
        random_state: int = 42
    ):
        self.model_type = model_type
        self.privacy_config = privacy_config or PrivacyConfig()
        self.target_col = target_col
        self.random_state = random_state
        self.model_factory = self._create_model_factory()
        self.simulator = MultiDomainSimulator(
            domains=create_default_domains(), 
            target_col=target_col,
            random_state=random_state
        )
        self.federated_model: Optional[SKLearnClassifier] = None
        self.federated_metrics: Dict = {}
        self.centralized_model: Optional[SKLearnClassifier] = None
        self.centralized_metrics: Dict = {}
        self.tradeoff_results: List[Dict] = []
        
        np.random.seed(random_state)

    def _create_model_factory(self) -> Callable[[], SKLearnClassifier]:
        if self.model_type == "RandomForest":
            return lambda: RandomForestDetector(n_estimators=10, max_depth=5, random_state=self.random_state)
        elif self.model_type == "LogisticRegression":
            return lambda: LogisticRegressionDetector(random_state=self.random_state)
        elif self.model_type == "XGBoost":
            return lambda: XGBoostDetector(n_estimators=10, max_depth=5, random_state=self.random_state)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def load_and_partition_data(self) -> Dict[str, DomainData]:
        """Load and partition data across all domains."""
        return self.simulator.load_and_partition_data()

    def train_centralized(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, classes: List[str] = None) -> Dict:
        """Train centralized model (baseline)."""
        log.info("Training centralized model...")
        import pandas as pd
        model = self._create_model_factory()()
        model.fit(pd.DataFrame(X_train), pd.Series(y_train))
        y_pred = model.predict(pd.DataFrame(X_test))
        metrics = evaluate_model(pd.Series(y_test), y_pred, classes=classes)
        self.centralized_model = model
        self.centralized_metrics = metrics
        log.info(f"Centralized accuracy: {metrics['accuracy']:.4f}")
        return metrics

    def train_federated(self, client_data: Dict[str, Tuple[np.ndarray, np.ndarray]], classes: List[str] = None) -> Dict:
        """Train federated model with privacy guarantees."""
        log.info("Training federated model with privacy...")
        import pandas as pd
        
        fed_config = FederatedConfig(
            num_rounds=self.privacy_config.num_rounds,
            clients_per_round=self.privacy_config.clients_per_round,
            aggregation_method=AggregationMethod.PRIVATE,
            epsilon=self.privacy_config.epsilon,
            delta=self.privacy_config.delta,
            grad_norm_bound=self.privacy_config.grad_norm_bound,
            participation_rate=1.0,
            byzantine_tolerance=True
        )
        
        trainer = FederatedTraining(model_factory=self.model_factory, config=fed_config)
        
        for client_id, (X, y) in client_data.items():
            trainer.add_client_data(client_id, X, y)
        
        trainer.initialize()
        metrics_history = trainer.train()
        
        self.federated_model = trainer.get_global_model()
        
        # Evaluate on first client's test data
        first_client = list(client_data.keys())[0]
        X_test, y_test = self.simulator.get_test_data(first_client)
        y_pred = self.federated_model.predict(pd.DataFrame(X_test))
        metrics = evaluate_model(pd.Series(y_test), y_pred, classes=classes)
        
        # Add federated metrics
        metrics['train_rounds'] = len(metrics_history)
        metrics['final_epsilon'] = self.privacy_config.epsilon
        
        self.federated_metrics = metrics
        log.info(f"Federated accuracy: {metrics['accuracy']:.4f}")
        return metrics

    def compare_models(self, classes: List[str] = None) -> Dict:
        """Compare centralized vs federated model performance."""
        comparison = {
            'centralized': self.centralized_metrics,
            'federated': self.federated_metrics,
            'privacy_budget': {
                'epsilon': self.privacy_config.epsilon,
                'delta': self.privacy_config.delta
            }
        }
        
        if 'accuracy' in self.centralized_metrics and 'accuracy' in self.federated_metrics:
            acc_diff = self.federated_metrics['accuracy'] - self.centralized_metrics['accuracy']
            comparison['accuracy_diff'] = acc_diff
            comparison['accuracy_diff_pct'] = acc_diff / max(self.centralized_metrics['accuracy'], 1e-8)
        
        return comparison

    def save_results(self, output_dir: str = "results"):
        """Save training results to JSON."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'privacy_config': {
                'epsilon': self.privacy_config.epsilon,
                'delta': self.privacy_config.delta,
                'grad_norm_bound': self.privacy_config.grad_norm_bound,
                'num_rounds': self.privacy_config.num_rounds
            },
            'centralized_metrics': self.centralized_metrics,
            'federated_metrics': self.federated_metrics,
            'tradeoff_results': self.tradeoff_results
        }
        
        filepath = output_path / f"privacy_preserving_training_{self.privacy_config.epsilon:.2f}.json"
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        log.info(f"Results saved to {filepath}")


class PrivacyAnalysis:
    """
    Analyze privacy-accuracy tradeoff in federated learning.
    
    Provides comprehensive analysis of how privacy budget (epsilon)
    affects model accuracy across multiple domains.
    """
    
    def __init__(self):
        self.results: List[Dict] = []
        self.tradeoff_curve: List[Dict] = []
        self.domain_results: Dict[str, List[Dict]] = {}

    def analyze_privacy_utility_tradeoff(
        self, 
        trainer: PrivacyPreservingTrainer, 
        epsilon_values: List[float] = [0.1, 0.5, 1.0, 2.0, 5.0]
    ) -> pd.DataFrame:
        """
        Analyze privacy-accuracy tradeoff across different epsilon values.
        
        Parameters
        ----------
        trainer           : PrivacyPreservingTrainer instance
        epsilon_values    : List of epsilon values to test
        
        Returns
        -------
        DataFrame with tradeoff analysis results
        """
        results = []
        
        log.info("=" * 60)
        log.info("Privacy-Utility Tradeoff Analysis")
        log.info("=" * 60)
        log.info(f"Testing epsilon values: {epsilon_values}")
        
        original_epsilon = trainer.privacy_config.epsilon
        
        for epsilon in epsilon_values:
            # Set epsilon for this run
            trainer.privacy_config.epsilon = epsilon
            trainer.privacy_config.delta = 1e-5 / len(epsilon_values)  # Advanced composition
            
            # Load and prepare data
            trainer.load_and_partition_data()
            client_data = trainer.simulator.create_federated_clients(trainer.model_factory)
            
            # Train centralized baseline
            log.info(f"\n--- Epsilon = {epsilon:.2f} ---")
            
            centralized_X = np.vstack([d.X_train for d in trainer.simulator.domain_data.values()])
            centralized_y = np.concatenate([d.y_train for d in trainer.simulator.domain_data.values()])
            centralized_test_X = np.vstack([d.X_test for d in trainer.simulator.domain_data.values()])
            centralized_test_y = np.concatenate([d.y_test for d in trainer.simulator.domain_data.values()])
            
            centralized_metrics = trainer.train_centralized(
                X_train=centralized_X,
                y_train=centralized_y,
                X_test=centralized_test_X,
                y_test=centralized_test_y,
                classes=[0, 1]
            )
            
            # Train federated
            federated_metrics = trainer.train_federated(client_data, classes=[0, 1])
            
            # Record results
            result = {
                'epsilon': epsilon,
                'delta': trainer.privacy_config.delta,
                'cent_accuracy': centralized_metrics.get('accuracy', 0),
                'federated_accuracy': federated_metrics.get('accuracy', 0),
                'accuracy_diff': federated_metrics.get('accuracy', 0) - centralized_metrics.get('accuracy', 0),
                'cent_precision': centralized_metrics.get('precision', 0),
                'federated_precision': federated_metrics.get('precision', 0),
                'cent_recall': centralized_metrics.get('recall', 0),
                'federated_recall': federated_metrics.get('recall', 0),
                'cent_f1': centralized_metrics.get('f1', 0),
                'federated_f1': federated_metrics.get('f1', 0),
                'cent_f1_macro': centralized_metrics.get('f1_macro', 0),
                'federated_f1_macro': federated_metrics.get('f1_macro', 0)
            }
            
            results.append(result)
            self.results.append(result)
            
            # Calculate privacy loss
            privacy_loss = self._estimate_privacy_loss(epsilon, trainer.privacy_config.delta)
            result['privacy_loss'] = privacy_loss
            
            log.info(f"ε={epsilon:.2f}: Centralized={result['cent_accuracy']:.4f}, "
                    f"Federated={result['federated_accuracy']:.4f}, "
                    f"Diff={result['accuracy_diff']:.4f}")
            
            # Save intermediate results
            trainer.save_results()
        
        # Restore original epsilon
        trainer.privacy_config.epsilon = original_epsilon
        
        # Create tradeoff curve
        self.tradeoff_curve = results
        
        return pd.DataFrame(results)

    def _estimate_privacy_loss(self, epsilon: float, delta: float) -> float:
        """Estimate privacy loss as epsilon * (1 + log(1/delta))."""
        return epsilon * (1 + np.log(1 / max(delta, 1e-10)))

    def analyze_per_domain_performance(
        self, 
        trainer: PrivacyPreservingTrainer,
        epsilon: float = 1.0
    ) -> pd.DataFrame:
        """
        Analyze performance per domain under privacy budget.
        
        Parameters
        ----------
        trainer    : PrivacyPreservingTrainer instance
        epsilon    : Privacy budget
        
        Returns
        -------
        DataFrame with per-domain metrics
        """
        trainer.privacy_config.epsilon = epsilon
        trainer.load_and_partition_data()
        client_data = trainer.simulator.create_federated_clients(trainer.model_factory)
        
        # Train federated model
        federated_metrics = trainer.train_federated(client_data, classes=[0, 1])
        
        # Get per-domain metrics
        domain_results = []
        for domain_id in trainer.simulator.domain_data.keys():
            X_test, y_test = trainer.simulator.get_test_data(domain_id)
            y_pred = trainer.federated_model.predict(pd.DataFrame(X_test))
            metrics = evaluate_model(pd.Series(y_test), y_pred, classes=[0, 1])
            
            domain_results.append({
                'domain_id': domain_id,
                'domain_name': trainer.simulator.domain_data[domain_id].domain_name,
                'accuracy': metrics.get('accuracy', 0),
                'precision': metrics.get('precision', 0),
                'recall': metrics.get('recall', 0),
                'f1_score': metrics.get('f1', 0),
                'test_samples': len(y_test)
            })
        
        self.domain_results[epsilon] = domain_results
        
        return pd.DataFrame(domain_results)

    def compute_privacy_utility_curve(self) -> pd.DataFrame:
        """
        Compute privacy-utility curve from results.
        
        Returns DataFrame with:
        - epsilon
        - accuracy
        - privacy_cost (epsilon * log(1/delta))
        """
        if not self.results:
            return pd.DataFrame()
        
        curve_data = []
        for result in self.results:
            privacy_cost = result['epsilon'] * np.log(1 / result['delta'])
            curve_data.append({
                'epsilon': result['epsilon'],
                'accuracy': result['federated_accuracy'],
                'privacy_cost': privacy_cost,
                'accuracy_diff': result['accuracy_diff']
            })
        
        return pd.DataFrame(curve_data)

    def get_privacy_account(self, trainer: PrivacyPreservingTrainer) -> Dict:
        """Get current privacy account state."""
        return {
            'epsilon': trainer.privacy_config.epsilon,
            'delta': trainer.privacy_config.delta,
            'grad_norm_bound': trainer.privacy_config.grad_norm_bound,
            'num_rounds': trainer.privacy_config.num_rounds,
            'clients_per_round': trainer.privacy_config.clients_per_round
        }

    def save_tradeoff_analysis(self, output_dir: str = "results"):
        """Save complete tradeoff analysis to file."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'tradeoff_results': self.results,
            'tradeoff_curve': self.tradeoff_curve,
            'domain_results': {
                str(k): v for k, v in self.domain_results.items()
            }
        }
        
        filepath = output_path / "privacy_tradeoff_analysis.json"
        with open(filepath, 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        
        log.info(f"Tradeoff analysis saved to {filepath}")


def run_full_pipeline(
    model_type: str = "RandomForest", 
    epsilon: float = 1.0, 
    num_rounds: int = 10,
    epsilon_range: List[float] = None,
    output_dir: str = "results"
) -> Tuple[Dict, Dict, pd.DataFrame, pd.DataFrame]:
    """
    Run complete privacy-preserving federated learning pipeline.
    
    Parameters
    ----------
    model_type      : Model type (RandomForest, LogisticRegression, XGBoost)
    epsilon         : Initial privacy budget
    num_rounds      : Number of federated learning rounds
    epsilon_range   : Range of epsilon values for tradeoff analysis
    output_dir      : Output directory for results
    
    Returns
    -------
    Tuple of (centralized_metrics, federated_metrics, tradeoff_df, domain_df)
    """
    log.info("=" * 60)
    log.info("Privacy-Preserving Federated Learning Pipeline")
    log.info("=" * 60)
    
    # Default epsilon range if not provided
    epsilon_range = epsilon_range or [0.1, 0.5, 1.0, 2.0, 5.0]
    
    # Initialize trainer
    privacy_config = PrivacyConfig(
        epsilon=epsilon, 
        num_rounds=num_rounds,
        noise_multiplier=0.1
    )
    trainer = PrivacyPreservingTrainer(
        model_type=model_type, 
        privacy_config=privacy_config
    )
    
    # Load and partition data
    log.info("Loading and partitioning data...")
    trainer.load_and_partition_data()
    client_data = trainer.simulator.create_federated_clients(trainer.model_factory)
    
    log.info(f"Loaded {len(client_data)} domains:")
    for domain_id in client_data.keys():
        log.info(f"  - {domain_id}: {len(client_data[domain_id][0])} samples")
    
    # Train centralized baseline
    log.info("\n--- Centralized Training (Baseline) ---")
    centralized_X = np.vstack([d.X_train for d in trainer.simulator.domain_data.values()])
    centralized_y = np.concatenate([d.y_train for d in trainer.simulator.domain_data.values()])
    centralized_test_X = np.vstack([d.X_test for d in trainer.simulator.domain_data.values()])
    centralized_test_y = np.concatenate([d.y_test for d in trainer.simulator.domain_data.values()])
    
    centralized_metrics = trainer.train_centralized(
        X_train=centralized_X,
        y_train=centralized_y,
        X_test=centralized_test_X,
        y_test=centralized_test_y,
        classes=[0, 1]
    )
    
    # Train federated model
    log.info("\n--- Federated Training (Privacy-Preserving) ---")
    federated_metrics = trainer.train_federated(client_data, classes=[0, 1])
    
    # Privacy-accuracy tradeoff analysis
    log.info("\n--- Privacy-Utility Tradeoff Analysis ---")
    analyzer = PrivacyAnalysis()
    tradeoff_df = analyzer.analyze_privacy_utility_tradeoff(trainer, epsilon_range)
    
    # Per-domain analysis
    log.info("\n--- Per-Domain Performance ---")
    domain_df = analyzer.analyze_per_domain_performance(trainer, epsilon=epsilon)
    
    # Save results
    analyzer.save_tradeoff_analysis(output_dir)
    trainer.save_results(output_dir)
    
    # Print summary
    log.info("\n" + "=" * 60)
    log.info("Pipeline Complete!")
    log.info("=" * 60)
    log.info(f"Centralized accuracy: {centralized_metrics.get('accuracy', 0):.4f}")
    log.info(f"Federated accuracy: {federated_metrics.get('accuracy', 0):.4f}")
    log.info(f"Privacy budget (ε): {epsilon}")
    log.info(f"Privacy-accuracy tradeoff analyzed across {len(epsilon_range)} epsilon values")
    
    return centralized_metrics, federated_metrics, tradeoff_df, domain_df


def run_secure_federated_experiment(
    client_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    model_factory: Callable[[], SKLearnClassifier],
    num_rounds: int = 10,
    epsilon: float = 1.0,
    clients_per_round: int = 3,
    output_dir: str = "results"
) -> Tuple[SKLearnClassifier, List[Dict], Dict]:
    """
    Run secure federated training experiment.
    
    Parameters
    ----------
    client_data         : Client data dictionary
    model_factory       : Model factory function
    num_rounds          : Number of rounds
    epsilon             : Privacy budget
    clients_per_round   : Clients per round
    output_dir          : Output directory
    
    Returns
    -------
    Tuple of (model, metrics, summary)
    """
    log.info(f"Running secure federated training (ε={epsilon}, rounds={num_rounds})")
    
    config = FederatedConfig(
        num_rounds=num_rounds,
        clients_per_round=clients_per_round,
        aggregation_method=AggregationMethod.SECURE,
        epsilon=epsilon,
        delta=1e-5,
        grad_norm_bound=1.0,
        byzantine_tolerance=True,
        byzantine_threshold=0.3
    )
    
    trainer = FederatedTraining(model_factory=model_factory, config=config)
    
    for client_id, (X, y) in client_data.items():
        trainer.add_client_data(client_id, X, y)
    
    trainer.initialize()
    metrics = trainer.train()
    
    global_model = trainer.get_global_model()
    agg_history = trainer.get_aggregation_history()
    
    summary = {
        "total_rounds": num_rounds,
        "epsilon": epsilon,
        "clients_per_round": clients_per_round,
        "final_accuracy": metrics[-1].get("train_accuracy_mean", 0) if metrics else 0,
        "total_clients": len(client_data),
        "model_hash": trainer.get_model_hash()
    }
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'summary': summary,
        'metrics_history': metrics,
        'aggregation_history': agg_history
    }
    
    filepath = output_path / f"secure_federated_{epsilon:.2f}.json"
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    log.info(f"Secure federated results saved to {filepath}")
    
    return global_model, metrics, summary
