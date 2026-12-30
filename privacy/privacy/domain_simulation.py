"""
Domain Simulation Module - Simulates multi-domain federated learning environment.

Network Domains:
- Optical Domain: O1, O2 nodes with optical link metrics
- IP/MPLS Domain: R1, R2 nodes with routing metrics
- Datacenter Domain: SW1 node with switch metrics
- Application Domain: APP1 node with application-level metrics

Each domain has:
- Local telemetry data
- Domain-specific features
- Local model training capability
- Privacy-preserving contributions to global model
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from pathlib import Path

from preprocessing.pipeline import preprocess_for_ml

log = logging.getLogger(__name__)


@dataclass
class DomainConfig:
    """Configuration for a network domain."""
    domain_id: str
    data_path: str
    sample_fraction: float = 1.0
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    target_col: str = "is_fault"
    domain_name: str = ""
    nodes: List[str] = None
    features: List[str] = None


@dataclass
class DomainData:
    """Preprocessed data for a single domain."""
    domain_id: str
    domain_name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    sample_counts: Dict[str, int]


@dataclass
class DomainMetrics:
    """Metrics for a single domain."""
    domain_id: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    train_samples: int
    val_samples: int
    test_samples: int
    feature_dim: int


class MultiDomainSimulator:
    """
    Multi-domain federated learning simulator.
    
    Simulates a realistic network with 4 domains:
    1. Optical Domain (O1, O2) - Optical link metrics
    2. IP/MPLS Domain (R1, R2) - Routing metrics
    3. Datacenter Domain (SW1) - Switch metrics
    4. Application Domain (APP1) - Application-level metrics
    
    Each domain maintains its own data and trains locally,
    contributing to a global federated model while preserving
    data privacy.
    """
    
    def __init__(
        self, 
        domains: List[DomainConfig], 
        target_col: str = "is_fault",
        random_state: int = 42
    ):
        self.domains = domains
        self.target_col = target_col
        self.random_state = random_state
        self.domain_data: Dict[str, DomainData] = {}
        self.global_scaler = None
        self.global_encoder = None
        self.domain_metrics: Dict[str, DomainMetrics] = {}
        self.federated_metrics_history: List[Dict] = []
        
        np.random.seed(random_state)

    def load_and_partition_data(self) -> Dict[str, DomainData]:
        """
        Load and partition data for all domains.
        
        Returns
        -------
        Dictionary mapping domain_id to DomainData
        """
        log.info("=" * 60)
        log.info("Loading Multi-Domain Data")
        log.info("=" * 60)
        
        for i, domain in enumerate(self.domains):
            log.info(f"Processing domain: {domain.domain_id} ({domain.domain_name or 'Unnamed'})")
            
            # Load data
            if isinstance(domain.data_path, pd.DataFrame):
                df = domain.data_path
            else:
                df = pd.read_csv(domain.data_path)
            
            # Create is_fault column if not present
            if self.target_col not in df.columns:
                df['is_fault'] = (df['fault_label'] != 'normal').astype(int)
            
            # Preprocess data
            result = preprocess_for_ml(
                [df], 
                target_col=self.target_col, 
                random_state=self.random_state + i
            )
            
            # Extract partitions
            X_train = result['X_train'].values
            y_train = result['y_train'].values
            X_val = result['X_val'].values
            y_val = result['y_val'].values
            X_test = result['X_test'].values
            y_test = result['y_test'].values
            feature_names = result['feature_columns']
            
            # Apply sample fraction if specified
            if domain.sample_fraction < 1.0:
                n_train = int(len(X_train) * domain.sample_fraction)
                indices = np.random.choice(len(X_train), n_train, replace=False)
                X_train = X_train[indices]
                y_train = y_train[indices]
                log.info(f"  Sampled {domain.sample_fraction:.0%} of training data: {n_train} samples")
            
            # Store domain data
            domain_data = DomainData(
                domain_id=domain.domain_id,
                domain_name=domain.domain_name or domain.domain_id,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                feature_names=feature_names,
                sample_counts={
                    'train': len(X_train),
                    'val': len(X_val),
                    'test': len(X_test)
                }
            )
            
            self.domain_data[domain.domain_id] = domain_data
            
            # Log domain statistics
            log.info(f"  Train: {len(X_train):5d} | Val: {len(X_val):5d} | Test: {len(X_test):5d}")
            log.info(f"  Features: {len(feature_names)} | Fault rate: {y_train.mean():.1%}")
        
        return self.domain_data

    def get_client_data(self, domain_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """Get training data for a specific domain."""
        if domain_id not in self.domain_data:
            raise ValueError(f"Domain {domain_id} not found")
        data = self.domain_data[domain_id]
        return data.X_train, data.y_train

    def get_test_data(self, domain_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """Get test data for a specific domain."""
        if domain_id not in self.domain_data:
            raise ValueError(f"Domain {domain_id} not found")
        data = self.domain_data[domain_id]
        return data.X_test, data.y_test

    def get_all_domains(self) -> List[str]:
        """Get list of all domain IDs."""
        return list(self.domain_data.keys())

    def get_feature_dimensions(self) -> int:
        """Get feature dimension from first domain."""
        if not self.domain_data:
            raise ValueError("No domain data loaded")
        first_domain = list(self.domain_data.values())[0]
        return first_domain.X_train.shape[1]

    def create_federated_clients(self, model_factory) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Create client data dictionary for federated learning."""
        clients = {}
        for domain_id, data in self.domain_data.items():
            X = np.vstack([data.X_train, data.X_val])
            y = np.concatenate([data.y_train, data.y_val])
            clients[domain_id] = (X, y)
        return clients

    def compute_domain_statistics(self) -> Dict[str, Dict]:
        """Compute statistics for each domain."""
        stats = {}
        for domain_id, data in self.domain_data.items():
            stats[domain_id] = {
                'name': data.domain_name,
                'train_samples': len(data.y_train),
                'val_samples': len(data.y_val),
                'test_samples': len(data.y_test),
                'feature_dim': data.X_train.shape[1],
                'fault_rate_train': float(data.y_train.mean()),
                'fault_rate_val': float(data.y_val.mean()),
                'fault_rate_test': float(data.y_test.mean()),
                'mean_packet_loss_train': float(data.X_train[:, 0].mean()) if data.X_train.shape[1] > 0 else 0,
                'mean_latency_train': float(data.X_train[:, 1].mean()) if data.X_train.shape[1] > 1 else 0
            }
        return stats

    def set_domain_metrics(self, domain_id: str, metrics: Dict[str, float], train_samples: int):
        """Set metrics for a domain."""
        self.domain_metrics[domain_id] = DomainMetrics(
            domain_id=domain_id,
            accuracy=metrics.get('accuracy', 0),
            precision=metrics.get('precision', 0),
            recall=metrics.get('recall', 0),
            f1_score=metrics.get('f1', 0),
            train_samples=train_samples,
            val_samples=len(self.domain_data[domain_id].y_val),
            test_samples=len(self.domain_data[domain_id].y_test),
            feature_dim=self.domain_data[domain_id].X_train.shape[1]
        )

    def get_domain_metrics_df(self) -> pd.DataFrame:
        """Get metrics as DataFrame."""
        if not self.domain_metrics:
            return pd.DataFrame()
        
        metrics_list = []
        for domain_id, metrics in self.domain_metrics.items():
            metrics_list.append({
                'domain_id': metrics.domain_id,
                'domain_name': self.domain_data[domain_id].domain_name,
                'accuracy': metrics.accuracy,
                'precision': metrics.precision,
                'recall': metrics.recall,
                'f1_score': metrics.f1_score,
                'train_samples': metrics.train_samples,
                'test_samples': metrics.test_samples
            })
        
        return pd.DataFrame(metrics_list)

    def add_federated_metrics(self, round_num: int, domain_metrics: Dict[str, Dict]):
        """Add metrics for a federated learning round."""
        for domain_id, metrics in domain_metrics.items():
            self.federated_metrics_history.append({
                'round': round_num,
                'domain_id': domain_id,
                'accuracy': metrics.get('accuracy', 0),
                'loss': metrics.get('loss', 0)
            })


def create_default_domains() -> List[DomainConfig]:
    """
    Create default network domain configurations.
    
    Returns 4 domains representing the network topology:
    1. Optical Domain (O1, O2) - First in propagation path
    2. IP/MPLS Domain (R1, R2) - Routing layer
    3. Datacenter Domain (SW1) - Switch layer
    4. Application Domain (APP1) - Application layer
    """
    domains = [
        DomainConfig(
            domain_id="optical_domain",
            data_path="telemetry/data/fault_packet_loss_10.csv",
            domain_name="Optical Domain",
            sample_fraction=0.8,
            nodes=["O1", "O2"],
            features=["packet_loss_percentage", "avg_latency_ms", "rx_packets_delta", "tx_packets_delta"]
        ),
        DomainConfig(
            domain_id="mpls_domain",
            data_path="telemetry/data/fault_packet_loss_30.csv",
            domain_name="IP/MPLS Domain",
            sample_fraction=0.8,
            nodes=["R1", "R2"],
            features=["packet_loss_percentage", "avg_latency_ms", "rx_packets_delta", "tx_packets_delta"]
        ),
        DomainConfig(
            domain_id="datacenter_domain",
            data_path="telemetry/data/fault_packet_loss_50.csv",
            domain_name="Datacenter Domain",
            sample_fraction=0.8,
            nodes=["SW1"],
            features=["packet_loss_percentage", "avg_latency_ms", "rx_packets_delta", "tx_packets_delta"]
        ),
        DomainConfig(
            domain_id="application_domain",
            data_path="telemetry/data/fault_latency_50ms.csv",
            domain_name="Application Domain",
            sample_fraction=0.8,
            nodes=["APP1"],
            features=["packet_loss_percentage", "avg_latency_ms", "rx_packets_delta", "tx_packets_delta"]
        ),
        DomainConfig(
            domain_id="recovery_domain",
            data_path="telemetry/data/recovery_telemetry.csv",
            domain_name="Recovery Domain",
            sample_fraction=0.8,
            nodes=["O1", "O2", "R1", "R2", "SW1", "APP1"],
            features=["packet_loss_percentage", "avg_latency_ms", "rx_packets_delta", "tx_packets_delta"]
        )
    ]
    return domains


def create_optimized_domains() -> List[DomainConfig]:
    """
    Create optimized domain configuration with synthetic data generation.
    
    This creates more balanced datasets with varying fault conditions
    to better simulate realistic multi-domain network scenarios.
    """
    import os
    from telemetry.enhanced_collector import generate_synthetic_telemetry
    
    domains = []
    
    # Optical Domain - primary fault source
    domains.append(DomainConfig(
        domain_id="optical_domain",
        data_path="telemetry/data/fault_packet_loss_10.csv",
        domain_name="Optical Domain (O1-O2)",
        sample_fraction=1.0,
        nodes=["O1", "O2"],
        train_ratio=0.7, val_ratio=0.15, test_ratio=0.15
    ))
    
    # IP/MPLS Domain - propagation path
    domains.append(DomainConfig(
        domain_id="mpls_domain",
        data_path="telemetry/data/fault_packet_loss_30.csv",
        domain_name="IP/MPLS Domain (R1-R2)",
        sample_fraction=1.0,
        nodes=["R1", "R2"],
        train_ratio=0.7, val_ratio=0.15, test_ratio=0.15
    ))
    
    # Datacenter Domain - downstream impact
    domains.append(DomainConfig(
        domain_id="datacenter_domain",
        data_path="telemetry/data/fault_packet_loss_50.csv",
        domain_name="Datacenter Domain (SW1)",
        sample_fraction=1.0,
        nodes=["SW1"],
        train_ratio=0.7, val_ratio=0.15, test_ratio=0.15
    ))
    
    # Application Domain - end-user impact
    domains.append(DomainConfig(
        domain_id="application_domain",
        data_path="telemetry/data/fault_latency_50ms.csv",
        domain_name="Application Domain (APP1)",
        sample_fraction=1.0,
        nodes=["APP1"],
        train_ratio=0.7, val_ratio=0.15, test_ratio=0.15
    ))
    
    # Recovery Domain - post-failure recovery
    domains.append(DomainConfig(
        domain_id="recovery_domain",
        data_path="telemetry/data/recovery_telemetry.csv",
        domain_name="Recovery Domain",
        sample_fraction=1.0,
        nodes=["O1", "O2", "R1", "R2", "SW1", "APP1"],
        train_ratio=0.7, val_ratio=0.15, test_ratio=0.15
    ))
    
    return domains


def analyze_domain_imbalance(domain_data: Dict[str, DomainData]) -> Dict[str, float]:
    """
    Analyze class imbalance across domains.
    
    Returns
    -------
    Dictionary mapping domain_id to fault_rate
    """
    imbalance = {}
    for domain_id, data in domain_data.items():
        fault_rate = data.y_train.mean()
        imbalance[domain_id] = fault_rate
        log.info(f"{domain_id}: Fault rate = {fault_rate:.2%}")
    return imbalance
