"""
Federated Graph Learning - integrates GNN/TGNN models with the FL framework.

Each network domain acts as an FL client that:
1. Owns its local graph snapshots (subgraph of the full topology)
2. Trains a local GCN/GraphSAGE or TemporalGNN model
3. Shares only model weights — never raw telemetry

The server aggregates weights using FedAvg (with optional differential
privacy noise) and distributes the global model back to all clients.

Key design decisions
--------------------
- Weight sharing only: raw adjacency and feature matrices stay local.
- Compatible with existing privacy/federated_learning.py DP machinery.
- Supports both static GNN (per-snapshot) and Temporal GNN (per-window).
- Byzantine tolerance: reuses distance-based outlier detection from Phase 3.
- Gradient clipping + Gaussian noise can be applied before aggregation.

Usage
-----
    from graph.federated_graph import FederatedGraphTrainer, GraphFLConfig

    config  = GraphFLConfig(num_rounds=10, epsilon=1.0)
    trainer = FederatedGraphTrainer(config=config)
    trainer.add_domain("optical", snapshots_optical, labels_optical)
    trainer.add_domain("mpls",    snapshots_mpls,    labels_mpls)
    trainer.initialize(in_features=12)
    results = trainer.train()
"""

import hashlib
import json
import logging
import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from graph.gnn_model import (
    GCNFaultDetector,
    GraphSAGEFaultDetector,
    build_gnn_dataset,
    create_gnn_model,
    evaluate_gnn,
    get_model_weights,
    set_model_weights,
    train_gnn,
)
from graph.temporal_gnn import (
    TemporalGNN,
    build_temporal_dataset,
    evaluate_temporal_gnn,
    train_temporal_gnn,
)

log = logging.getLogger(__name__)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class GraphFLConfig:
    """Configuration for federated graph learning."""
    num_rounds:         int   = 10
    clients_per_round:  int   = 3
    # Model
    model_type:         str   = "gcn"      # "gcn" | "graphsage" | "temporal"
    hidden_dim:         int   = 32
    num_gnn_layers:     int   = 2
    gru_hidden:         int   = 32
    gru_layers:         int   = 1
    dropout:            float = 0.2
    # Training per round
    local_epochs:       int   = 50
    local_lr:           float = 1e-3
    local_weight_decay: float = 5e-4
    # Temporal GNN windows
    window_len:         int   = 5
    window_step:        int   = 1
    # Differential privacy
    epsilon:            float = 1.0
    delta:              float = 1e-5
    grad_norm_bound:    float = 1.0
    apply_dp:           bool  = True
    # Byzantine tolerance
    byzantine_tolerance: bool  = True
    byzantine_threshold: float = 5.0    # MAD multiplier for outlier detection


# ============================================================================
# Client update container
# ============================================================================

@dataclass
class GNNClientUpdate:
    client_id:    str
    weights:      List[np.ndarray]
    sample_count: int
    metrics:      Dict[str, float]
    update_hash:  str = ""


# ============================================================================
# Domain client
# ============================================================================

class GraphFLClient:
    """
    Federated learning client that holds local graph data for one domain.

    Supports both static (per-snapshot) and temporal (per-window) GNN training.
    """

    def __init__(
        self,
        client_id: str,
        config: GraphFLConfig,
        in_features: int,
    ):
        self.client_id   = client_id
        self.config      = config
        self.in_features = in_features

        # Local graph snapshots (static GNN) or temporal samples (TGNN)
        self.gnn_samples:      List[Dict] = []
        self.temporal_samples: List[Dict] = []

        # Local model (initialised when global weights are set)
        self.local_model: Optional[nn.Module] = None
        self._build_model()

    def _build_model(self) -> None:
        cfg = self.config
        if cfg.model_type == "temporal":
            self.local_model = TemporalGNN(
                in_features=self.in_features,
                gnn_hidden=cfg.hidden_dim,
                gru_hidden=cfg.gru_hidden,
                gnn_layers=cfg.num_gnn_layers,
                gru_layers=cfg.gru_layers,
                aggregator="gcn",
                dropout=cfg.dropout,
            )
        else:
            self.local_model = create_gnn_model(
                model_type=cfg.model_type,
                in_features=self.in_features,
                hidden_dim=cfg.hidden_dim,
                num_layers=cfg.num_gnn_layers,
                dropout=cfg.dropout,
            )
        log.debug(
            "Client %s: created %s model (%d params)",
            self.client_id, cfg.model_type,
            sum(p.numel() for p in self.local_model.parameters()),
        )

    def set_global_weights(self, weights: List[np.ndarray]) -> None:
        """Load global model weights into local model."""
        set_model_weights(self.local_model, weights)

    def add_gnn_samples(self, samples: List[Dict]) -> None:
        """Add static per-snapshot graph samples."""
        self.gnn_samples = samples

    def add_temporal_samples(self, samples: List[Dict]) -> None:
        """Add sliding-window temporal samples."""
        self.temporal_samples = samples

    @property
    def sample_count(self) -> int:
        if self.config.model_type == "temporal":
            return max(len(self.temporal_samples), 1)
        return max(len(self.gnn_samples), 1)

    def train_local(self) -> GNNClientUpdate:
        """
        Train local model for `local_epochs` epochs and return a weight update.
        """
        cfg = self.config

        if cfg.model_type == "temporal":
            if not self.temporal_samples:
                log.warning("Client %s: no temporal samples, skipping", self.client_id)
                return GNNClientUpdate(
                    client_id=self.client_id,
                    weights=get_model_weights(self.local_model),
                    sample_count=0,
                    metrics={},
                )
            history = train_temporal_gnn(
                self.local_model,
                self.temporal_samples,
                epochs=cfg.local_epochs,
                lr=cfg.local_lr,
                weight_decay=cfg.local_weight_decay,
                patience=max(10, cfg.local_epochs // 3),
                verbose=False,
            )
            metrics = evaluate_temporal_gnn(self.local_model, self.temporal_samples)

        else:  # static GNN
            if not self.gnn_samples:
                log.warning("Client %s: no GNN samples, skipping", self.client_id)
                return GNNClientUpdate(
                    client_id=self.client_id,
                    weights=get_model_weights(self.local_model),
                    sample_count=0,
                    metrics={},
                )
            # Aggregate all snapshots: for small N graphs we train on each snapshot
            all_As = [s["A"] for s in self.gnn_samples]
            all_Xs = [s["X"] for s in self.gnn_samples]
            all_ys = [s["y"] for s in self.gnn_samples]

            # Stack into a combined "batch" (train on mean A/X/y for simplicity)
            A_mean = np.mean(all_As, axis=0)
            X_mean = np.mean(all_Xs, axis=0)
            y_mean = (np.mean(all_ys, axis=0) >= 0.5).astype(np.float32)

            history = train_gnn(
                self.local_model,
                A_mean, X_mean, y_mean,
                epochs=cfg.local_epochs,
                lr=cfg.local_lr,
                weight_decay=cfg.local_weight_decay,
                patience=max(10, cfg.local_epochs // 3),
                verbose=False,
            )
            metrics = evaluate_gnn(self.local_model, A_mean, X_mean, y_mean)

        metrics["final_loss"] = (
            history["train_loss"][-1] if history["train_loss"] else 0.0
        )

        weights     = get_model_weights(self.local_model)
        update_hash = self._hash_weights(weights)

        log.info(
            "Client %s: trained %d epochs | acc=%.3f | loss=%.4f",
            self.client_id,
            len(history["train_loss"]),
            metrics.get("accuracy", 0.0),
            metrics.get("final_loss", 0.0),
        )

        return GNNClientUpdate(
            client_id=self.client_id,
            weights=weights,
            sample_count=self.sample_count,
            metrics=metrics,
            update_hash=update_hash,
        )

    @staticmethod
    def _hash_weights(weights: List[np.ndarray]) -> str:
        data = json.dumps([w.tolist() for w in weights], default=str)
        return hashlib.sha256(data.encode()).hexdigest()


# ============================================================================
# Federated graph server
# ============================================================================

class GraphFLServer:
    """
    Parameter server for federated GNN training.

    Responsibilities:
    - Maintain global model weights
    - Select clients for each round
    - Aggregate client updates (FedAvg + optional DP noise)
    - Byzantine detection
    - Track round metrics
    """

    def __init__(self, config: GraphFLConfig, in_features: int):
        self.config      = config
        self.in_features = in_features
        self.round_num   = 0

        # Build global model
        cfg = config
        if cfg.model_type == "temporal":
            self.global_model: nn.Module = TemporalGNN(
                in_features=in_features,
                gnn_hidden=cfg.hidden_dim,
                gru_hidden=cfg.gru_hidden,
                gnn_layers=cfg.num_gnn_layers,
                gru_layers=cfg.gru_layers,
                aggregator="gcn",
                dropout=cfg.dropout,
            )
        else:
            self.global_model = create_gnn_model(
                model_type=cfg.model_type,
                in_features=in_features,
                hidden_dim=cfg.hidden_dim,
                num_layers=cfg.num_gnn_layers,
                dropout=cfg.dropout,
            )

        self.global_weights: List[np.ndarray] = get_model_weights(self.global_model)
        self.metrics_history: List[Dict]       = []

        log.info(
            "GraphFLServer: %s model, %d params",
            cfg.model_type,
            sum(p.numel() for p in self.global_model.parameters()),
        )

    def select_clients(self, available: List[str]) -> List[str]:
        n = min(self.config.clients_per_round, len(available))
        n = max(1, n)
        indices = np.random.choice(len(available), n, replace=False)
        return [available[i] for i in indices]

    def detect_byzantine(
        self, updates: List[GNNClientUpdate]
    ) -> List[GNNClientUpdate]:
        """Distance-based Byzantine outlier detection (same logic as Phase 3)."""
        if not self.config.byzantine_tolerance or len(updates) <= 2:
            return updates

        # Flatten each update's weights into a single vector
        vectors = []
        for u in updates:
            flat = np.concatenate([w.flatten() for w in u.weights])
            vectors.append(flat)
        vectors = np.array(vectors)

        n = len(vectors)
        dists = np.zeros(n)
        for i in range(n):
            diffs = [np.linalg.norm(vectors[i] - vectors[j]) for j in range(n) if j != i]
            dists[i] = np.mean(diffs) if diffs else 0.0

        median  = np.median(dists)
        mad     = np.median(np.abs(dists - median)) + 1e-8
        cutoff  = median + self.config.byzantine_threshold * mad

        # Safety: never filter more than 1/3 of clients (prevents over-filtering
        # on small datasets where natural variance is high)
        valid = [u for u, d in zip(updates, dists) if d <= cutoff]
        max_filter = max(0, len(updates) - len(updates) // 3)
        if len(valid) < max_filter:
            # Too aggressive — sort by distance and keep the closest max_filter
            sorted_pairs = sorted(zip(dists, updates), key=lambda x: x[0])
            valid = [u for _, u in sorted_pairs[:max_filter]]
            log.debug(
                "Byzantine threshold too tight — keeping %d/%d by distance",
                len(valid), len(updates),
            )

        n_filtered = len(updates) - len(valid)
        if n_filtered > 0:
            log.warning(
                "Byzantine detection: filtered %d / %d clients (threshold=%.4f)",
                n_filtered, len(updates), cutoff,
            )
        return valid

    def _add_dp_noise(self, weights: List[np.ndarray]) -> List[np.ndarray]:
        """
        Add calibrated Gaussian noise for (ε, δ)-differential privacy.

        σ = sqrt(2 ln(1.25/δ)) * Δ / ε    where  Δ = grad_norm_bound
        """
        eps = self.config.epsilon / max(self.config.num_rounds, 1)   # per-round budget
        delta = self.config.delta
        clip  = self.config.grad_norm_bound

        sigma = math.sqrt(2 * math.log(1.25 / delta)) * clip / eps
        noisy = []
        for w in weights:
            # Clip first
            norm = np.linalg.norm(w)
            if norm > clip:
                w = w * (clip / norm)
            # Add noise
            noisy.append(w + np.random.normal(0, sigma, w.shape).astype(np.float32))
        return noisy

    def aggregate(self, updates: List[GNNClientUpdate]) -> List[np.ndarray]:
        """
        FedAvg aggregation, optionally with DP noise and Byzantine filtering.

        Weighted average where weight = number of local samples.
        """
        if not updates:
            return self.global_weights

        # Byzantine filter
        valid = self.detect_byzantine(updates)
        if not valid:
            log.warning("All updates filtered by Byzantine detection — keeping global")
            return self.global_weights

        total = sum(u.sample_count for u in valid)
        if total == 0:
            total = len(valid)

        n_params = len(valid[0].weights)
        aggregated: List[np.ndarray] = []

        for p_idx in range(n_params):
            acc = np.zeros_like(valid[0].weights[p_idx], dtype=np.float64)
            for u in valid:
                w = u.sample_count / total
                acc += w * u.weights[p_idx].astype(np.float64)
            aggregated.append(acc.astype(np.float32))

        # Differential privacy noise
        if self.config.apply_dp:
            aggregated = self._add_dp_noise(aggregated)

        return aggregated

    def update_global_model(self, updates: List[GNNClientUpdate]) -> Dict:
        """Aggregate updates and apply to global model. Returns round metrics."""
        new_weights = self.aggregate(updates)
        set_model_weights(self.global_model, new_weights)
        self.global_weights = new_weights
        self.round_num += 1

        # Collect metrics
        round_metrics: Dict = {
            "round":           self.round_num,
            "n_clients":       len(updates),
            "n_valid_clients": len(self.detect_byzantine(updates)),
            "epsilon":         self.config.epsilon,
            "dp_applied":      self.config.apply_dp,
        }
        for u in updates:
            for k, v in u.metrics.items():
                if isinstance(v, (int, float)):
                    key = f"{u.client_id}_{k}"
                    round_metrics[key] = round(float(v), 4)

        # Mean accuracy across clients
        accs = [u.metrics.get("accuracy", 0.0) for u in updates if u.metrics]
        if accs:
            round_metrics["mean_accuracy"] = round(float(np.mean(accs)), 4)

        self.metrics_history.append(round_metrics)

        log.info(
            "Round %2d | clients=%d | mean_acc=%.3f | ε=%.2f",
            self.round_num,
            len(updates),
            round_metrics.get("mean_accuracy", 0.0),
            self.config.epsilon,
        )
        return round_metrics


# ============================================================================
# Federated graph trainer (orchestrator)
# ============================================================================

class FederatedGraphTrainer:
    """
    High-level orchestrator for federated GNN training across network domains.

    Each domain = one FL client with its own graph data.

    Usage
    -----
        trainer = FederatedGraphTrainer(config)
        trainer.add_domain("optical", gnn_samples_optical, temporal_samples_optical)
        trainer.add_domain("mpls",    gnn_samples_mpls,    temporal_samples_mpls)
        trainer.initialize(in_features=12)
        results = trainer.train()
    """

    def __init__(self, config: Optional[GraphFLConfig] = None):
        self.config  = config or GraphFLConfig()
        self.server:  Optional[GraphFLServer]         = None
        self.clients: Dict[str, GraphFLClient]        = {}
        self._domain_gnn_data:      Dict[str, List[Dict]] = {}
        self._domain_temporal_data: Dict[str, List[Dict]] = {}

    def add_domain(
        self,
        domain_id: str,
        gnn_samples: Optional[List[Dict]] = None,
        temporal_samples: Optional[List[Dict]] = None,
    ) -> None:
        """
        Register a domain with its local data.

        Parameters
        ----------
        domain_id        : unique identifier (e.g. "optical", "mpls")
        gnn_samples      : static per-snapshot samples from build_gnn_dataset()
        temporal_samples : sliding-window samples from build_temporal_dataset()
        """
        self._domain_gnn_data[domain_id]      = gnn_samples      or []
        self._domain_temporal_data[domain_id] = temporal_samples or []
        log.info(
            "Registered domain '%s': %d GNN samples, %d temporal windows",
            domain_id,
            len(self._domain_gnn_data[domain_id]),
            len(self._domain_temporal_data[domain_id]),
        )

    def initialize(self, in_features: int) -> None:
        """Create server and clients. Must be called after add_domain()."""
        self.server = GraphFLServer(self.config, in_features)

        for domain_id in self._domain_gnn_data:
            client = GraphFLClient(domain_id, self.config, in_features)
            client.add_gnn_samples(self._domain_gnn_data[domain_id])
            client.add_temporal_samples(self._domain_temporal_data[domain_id])
            # Seed client with global initial weights
            client.set_global_weights(self.server.global_weights)
            self.clients[domain_id] = client

        log.info(
            "Initialized FederatedGraphTrainer: %d domains, %d rounds, model=%s",
            len(self.clients),
            self.config.num_rounds,
            self.config.model_type,
        )

    def train_round(self) -> List[GNNClientUpdate]:
        """Run one round of federated training."""
        if self.server is None:
            raise RuntimeError("Call initialize() before train_round()")

        available = list(self.clients.keys())
        selected  = self.server.select_clients(available)

        # Distribute current global weights
        for cid in selected:
            self.clients[cid].set_global_weights(self.server.global_weights)

        # Local training
        updates = [self.clients[cid].train_local() for cid in selected]

        # Server aggregation
        self.server.update_global_model(updates)
        return updates

    def train(self, rounds: Optional[int] = None) -> Dict:
        """
        Run full federated training for `rounds` rounds.

        Returns a results dict with metrics history and final model info.
        """
        if self.server is None:
            raise RuntimeError("Call initialize() before train()")

        n_rounds = rounds or self.config.num_rounds

        log.info("=" * 60)
        log.info("Starting Federated GNN Training")
        log.info("  Model   : %s", self.config.model_type)
        log.info("  Rounds  : %d", n_rounds)
        log.info("  Domains : %s", list(self.clients.keys()))
        log.info("  DP      : ε=%.2f, δ=%.1e", self.config.epsilon, self.config.delta)
        log.info("=" * 60)

        for r in range(n_rounds):
            self.train_round()

        results = self._build_results()
        log.info(
            "Training complete. Final mean accuracy: %.3f",
            results.get("final_mean_accuracy", 0.0),
        )
        return results

    def evaluate_global_model(self) -> Dict[str, Dict]:
        """
        Evaluate the global model on each domain's local data.

        Returns per-domain metrics dict.
        """
        if self.server is None:
            raise RuntimeError("Call initialize() and train() first.")

        global_weights = self.server.global_weights
        per_domain: Dict[str, Dict] = {}

        for domain_id, client in self.clients.items():
            # Temporarily load global weights
            set_model_weights(client.local_model, global_weights)
            client.local_model.eval()

            cfg = self.config
            if cfg.model_type == "temporal":
                if client.temporal_samples:
                    metrics = evaluate_temporal_gnn(
                        client.local_model, client.temporal_samples
                    )
                else:
                    metrics = {"accuracy": 0.0, "note": "no temporal samples"}
            else:
                if client.gnn_samples:
                    all_As = [s["A"] for s in client.gnn_samples]
                    all_Xs = [s["X"] for s in client.gnn_samples]
                    all_ys = [s["y"] for s in client.gnn_samples]
                    A_mean = np.mean(all_As, axis=0)
                    X_mean = np.mean(all_Xs, axis=0)
                    y_mean = (np.mean(all_ys, axis=0) >= 0.5).astype(np.float32)
                    metrics = evaluate_gnn(client.local_model, A_mean, X_mean, y_mean)
                else:
                    metrics = {"accuracy": 0.0, "note": "no GNN samples"}

            per_domain[domain_id] = metrics
            log.info(
                "Global eval — domain '%s': acc=%.3f, f1=%.3f",
                domain_id,
                metrics.get("accuracy", 0.0),
                metrics.get("f1", 0.0),
            )

        return per_domain

    def get_global_model(self) -> nn.Module:
        if self.server is None:
            raise RuntimeError("Not initialized.")
        return self.server.global_model

    def get_metrics_history(self) -> List[Dict]:
        if self.server is None:
            return []
        return self.server.metrics_history

    def _build_results(self) -> Dict:
        history = self.server.metrics_history if self.server else []
        accs    = [m.get("mean_accuracy", 0.0) for m in history if "mean_accuracy" in m]
        return {
            "model_type":           self.config.model_type,
            "num_rounds":           self.config.num_rounds,
            "epsilon":              self.config.epsilon,
            "delta":                self.config.delta,
            "dp_applied":           self.config.apply_dp,
            "byzantine_tolerance":  self.config.byzantine_tolerance,
            "num_domains":          len(self.clients),
            "domain_ids":           list(self.clients.keys()),
            "metrics_history":      history,
            "final_mean_accuracy":  round(float(accs[-1]), 4) if accs else 0.0,
            "best_mean_accuracy":   round(float(max(accs)), 4) if accs else 0.0,
        }


# ============================================================================
# Convenience runner
# ============================================================================

def run_federated_gnn(
    domain_gnn_data: Dict[str, List[Dict]],
    domain_temporal_data: Dict[str, List[Dict]],
    in_features: int,
    config: Optional[GraphFLConfig] = None,
) -> Tuple[nn.Module, Dict]:
    """
    Run complete federated GNN training across domains.

    Parameters
    ----------
    domain_gnn_data      : {domain_id: [gnn_sample, ...]}
    domain_temporal_data : {domain_id: [temporal_sample, ...]}
    in_features          : node feature dimension
    config               : GraphFLConfig; defaults used if None

    Returns
    -------
    (global_model, results_dict)
    """
    if config is None:
        config = GraphFLConfig()

    trainer = FederatedGraphTrainer(config)

    for domain_id in domain_gnn_data:
        trainer.add_domain(
            domain_id,
            gnn_samples=domain_gnn_data.get(domain_id, []),
            temporal_samples=domain_temporal_data.get(domain_id, []),
        )

    trainer.initialize(in_features)
    results = trainer.train()

    # Per-domain evaluation with global model
    results["per_domain_eval"] = trainer.evaluate_global_model()

    return trainer.get_global_model(), results


# ============================================================================
# Privacy analysis for graph FL
# ============================================================================

def compute_privacy_accuracy_tradeoff(
    domain_gnn_data: Dict[str, List[Dict]],
    domain_temporal_data: Dict[str, List[Dict]],
    in_features: int,
    epsilon_values: Optional[List[float]] = None,
    base_config: Optional[GraphFLConfig] = None,
) -> Dict:
    """
    Evaluate GNN accuracy across multiple privacy budgets (ε values).

    Returns a dict with per-ε accuracy results comparable to Phase 3's analysis.
    """
    if epsilon_values is None:
        epsilon_values = [0.5, 1.0, 2.0, 5.0]

    if base_config is None:
        base_config = GraphFLConfig(num_rounds=5, local_epochs=30)

    tradeoff: Dict = {"epsilon_values": epsilon_values, "results": []}

    # Baseline: no DP
    no_dp_config = deepcopy(base_config)
    no_dp_config.apply_dp = False
    no_dp_config.epsilon  = float("inf")

    _, baseline_results = run_federated_gnn(
        domain_gnn_data, domain_temporal_data, in_features, no_dp_config
    )
    baseline_acc = baseline_results.get("final_mean_accuracy", 0.0)
    tradeoff["baseline_accuracy"] = baseline_acc
    log.info("Baseline (no DP): accuracy=%.3f", baseline_acc)

    for eps in epsilon_values:
        cfg       = deepcopy(base_config)
        cfg.apply_dp = True
        cfg.epsilon  = eps

        _, res = run_federated_gnn(
            domain_gnn_data, domain_temporal_data, in_features, cfg
        )
        acc  = res.get("final_mean_accuracy", 0.0)
        drop = round(baseline_acc - acc, 4)

        entry = {
            "epsilon":         eps,
            "accuracy":        acc,
            "accuracy_drop":   drop,
            "relative_drop_%": round(100 * drop / max(baseline_acc, 1e-8), 2),
        }
        tradeoff["results"].append(entry)
        log.info("ε=%.1f: accuracy=%.3f (drop=%.4f)", eps, acc, drop)

    return tradeoff


# ============================================================================
# Main (quick smoke test)
# ============================================================================

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    import pandas as pd
    from graph.topology import (
        build_graph, get_adjacency_matrix, get_node_feature_matrix,
        add_telemetry_to_graph, build_time_window_graph, NODE_ORDER,
    )
    from graph.propagation import compute_baseline_stats, compute_node_anomaly_scores
    from graph.gnn_model import build_gnn_dataset

    # Build base graph
    G = build_graph()
    try:
        df_fault  = pd.read_csv("telemetry/data/fault_packet_loss_30.csv")
        df_normal = pd.read_csv("telemetry/data/normal_telemetry.csv")
        for d in [df_fault, df_normal]:
            d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        df_all = pd.concat([df_normal, df_fault], ignore_index=True)
        G = add_telemetry_to_graph(G, df_all)
    except FileNotFoundError:
        df_all = None

    _, feat_names = get_node_feature_matrix(G, NODE_ORDER)
    F = len(feat_names)
    N = len(NODE_ORDER)
    print(f"N={N}, F={F}")

    # Build GNN dataset
    if df_all is not None:
        snaps     = build_time_window_graph(df_all, window_size="30s")
        baseline  = compute_baseline_stats(df_all)
        score_df  = compute_node_anomaly_scores(df_all, baseline, window_size="30s")
        gnn_data  = build_gnn_dataset(snaps, score_df, NODE_ORDER)
    else:
        A_base = get_adjacency_matrix(G, NODE_ORDER)
        X_base, _ = get_node_feature_matrix(G, NODE_ORDER)
        import pandas as pd
        gnn_data = [
            {
                "A": A_base,
                "X": X_base + np.random.randn(*X_base.shape) * 0.05,
                "y": np.random.randint(0, 2, N).astype(np.float32),
                "timestamp": pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(seconds=10 * i),
            }
            for i in range(20)
        ]

    from graph.temporal_gnn import build_temporal_dataset
    temp_data = build_temporal_dataset(gnn_data, window_len=3, step=1)

    # Simulate 3 domains
    domain_gnn  = {"optical": gnn_data[:8], "mpls": gnn_data[4:14], "dc": gnn_data[8:]}
    domain_temp = {
        "optical": build_temporal_dataset(gnn_data[:8],  window_len=3, step=1),
        "mpls":    build_temporal_dataset(gnn_data[4:14], window_len=3, step=1),
        "dc":      build_temporal_dataset(gnn_data[8:],  window_len=3, step=1),
    }

    config = GraphFLConfig(
        num_rounds=3,
        clients_per_round=3,
        model_type="gcn",
        hidden_dim=16,
        num_gnn_layers=1,
        local_epochs=20,
        epsilon=1.0,
        apply_dp=True,
        byzantine_tolerance=True,
    )

    model, results = run_federated_gnn(domain_gnn, domain_temp, F, config)
    print(f"\nFederated GNN Results:")
    print(f"  Rounds         : {results['num_rounds']}")
    print(f"  Final mean acc : {results['final_mean_accuracy']:.3f}")
    print(f"  DP applied     : {results['dp_applied']} (ε={results['epsilon']})")
    print(f"  Per-domain eval:")
    for d, m in results.get("per_domain_eval", {}).items():
        print(f"    {d}: acc={m.get('accuracy', 0):.3f}")
