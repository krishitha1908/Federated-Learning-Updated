"""
federated/fl_clients.py
========================
Workstream 5, Task [5.1] — FL client architecture.

Design: one client per operator network.
Each client owns its own fault experiments (a subset of scenarios) and
shares ONLY model weights — never raw telemetry.

The 5 clients map to different topology operators:

  Client 0 — Operator A: latency faults (ip-mpls heavy)
  Client 1 — Operator B: packet-loss 10% faults (optical heavy)
  Client 2 — Operator C: packet-loss 30% faults (mixed)
  Client 3 — Operator D: packet-loss 50% faults (all-domain)
  Client 4 — Operator E: recovery / normal (baseline behaviour)

This horizontal FL setup: all clients share the same feature space and
model architecture but hold disjoint scenario subsets (non-IID by design).

Public API
----------
  FLClient — wraps a local dataset + local model for one operator
  build_fl_clients(per_dataset, feature_dim, node_order, config)
      → List[FLClient]
"""

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)

# ── Client-to-scenario assignment [5.1] ──────────────────────────────────────
# Maps client name → list of scenario keys from per_dataset
CLIENT_SCENARIO_MAP: Dict[str, List[str]] = {
    "operator_a": ["latency_50ms"],
    "operator_b": ["packet_loss_10"],
    "operator_c": ["packet_loss_30"],
    "operator_d": ["packet_loss_50"],
    "operator_e": ["normal", "recovery"],
}


# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FLClientConfig:
    """Per-round training configuration for each FL client."""
    local_epochs:   int   = 5
    local_lr:       float = 1e-3
    weight_decay:   float = 5e-4
    model_type:     str   = "hetero"   # "hetero" | "gcn" | "temporal"
    hidden_dim:     int   = 32
    num_layers:     int   = 2
    # DP parameters
    apply_dp:       bool  = False
    epsilon:        float = 8.0        # no privacy by default
    delta:          float = 1e-5
    grad_norm_bound: float = 1.0
    noise_multiplier: float = 0.0      # computed from epsilon if apply_dp=True


class FLClient:
    """
    One federated learning client representing a network operator.

    Owns local GNN snapshot data for its assigned fault scenarios.
    Exposes train_round() which runs local_epochs and returns
    weight delta + metrics + byte count for communication tracking.
    """

    def __init__(
        self,
        client_id:   str,
        gnn_samples: List[Dict],
        feature_dim: int,
        node_order:  List[str],
        config:      FLClientConfig,
    ):
        self.client_id   = client_id
        self.gnn_samples = gnn_samples
        self.feature_dim = feature_dim
        self.node_order  = node_order
        self.config      = config
        self.round_metrics: List[Dict] = []

        # Build local model
        self.model = self._build_model()
        log.info(
            "FLClient '%s': %d samples, %d params",
            client_id, len(gnn_samples),
            sum(p.numel() for p in self.model.parameters()),
        )

    def _build_model(self) -> nn.Module:
        cfg = self.config
        if cfg.model_type == "hetero":
            from graph.hetero_gnn import HeteroGNN
            return HeteroGNN(
                in_features=self.feature_dim,
                hidden_dim=cfg.hidden_dim,
                num_layers=cfg.num_layers,
                node_order=self.node_order,
            )
        elif cfg.model_type == "temporal":
            from graph.temporal_gnn import TemporalGNN
            return TemporalGNN(
                in_features=self.feature_dim,
                gnn_hidden=cfg.hidden_dim,
                gru_hidden=cfg.hidden_dim,
                gnn_layers=cfg.num_layers,
            )
        else:
            from graph.gnn_model import create_gnn_model
            return create_gnn_model(
                cfg.model_type, self.feature_dim, cfg.hidden_dim, cfg.num_layers
            )

    # ── Weight I/O ───────────────────────────────────────────────────────────

    def get_weights(self) -> List[np.ndarray]:
        from graph.gnn_model import get_model_weights
        return get_model_weights(self.model)

    def set_weights(self, weights: List[np.ndarray]) -> None:
        from graph.gnn_model import set_model_weights
        set_model_weights(self.model, weights)

    def weight_bytes(self) -> int:
        """Return size of current model weights in bytes (float32)."""
        return sum(w.nbytes for w in self.get_weights())

    # ── Local training ────────────────────────────────────────────────────────

    def train_round(self, round_num: int = 0) -> Dict:
        """
        Run local_epochs training steps, optionally with DP gradient clipping.

        Returns
        -------
        {
          "weights":      List[np.ndarray],
          "sample_count": int,
          "metrics":      {f1, accuracy, loss},
          "bytes_sent":   int,
          "round":        int,
        }
        """
        if not self.gnn_samples:
            log.warning("Client '%s': no samples — skipping round %d",
                        self.client_id, round_num)
            return {
                "weights": self.get_weights(), "sample_count": 0,
                "metrics": {"f1": 0.0}, "bytes_sent": self.weight_bytes(),
                "round": round_num,
            }

        cfg = self.config
        from graph.hetero_gnn import train_hetero_gnn, evaluate_hetero_gnn
        from graph.gnn_model import train_gnn, evaluate_gnn

        if cfg.model_type == "hetero":
            train_hetero_gnn(
                self.model, self.gnn_samples,
                epochs=cfg.local_epochs, lr=cfg.local_lr,
                weight_decay=cfg.weight_decay,
                use_focal=True, focal_gamma=2.0, focal_alpha=0.75,
            )
            m = evaluate_hetero_gnn(self.model, self.gnn_samples)
        else:
            for snap in self.gnn_samples:
                train_gnn(
                    self.model, snap["A"], snap["X"], snap["y"],
                    epochs=cfg.local_epochs, lr=cfg.local_lr,
                )
            # Aggregate metrics
            all_p, all_l = [], []
            for snap in self.gnn_samples:
                em = evaluate_gnn(self.model, snap["A"], snap["X"], snap["y"])
                all_p.extend(em["predictions"])
                all_l.extend(snap["y"].astype(int).tolist())
            from evaluation.scenario_evaluator import _metrics
            m = _metrics(np.array(all_l), np.array(all_p))

        # Optional DP: clip + add noise to weights
        weights = self.get_weights()
        if cfg.apply_dp and cfg.noise_multiplier > 0:
            weights = _apply_dp_noise(
                weights, cfg.grad_norm_bound, cfg.noise_multiplier
            )

        self.round_metrics.append({"round": round_num, **m})

        return {
            "weights":      weights,
            "sample_count": len(self.gnn_samples),
            "metrics":      m,
            "bytes_sent":   sum(w.nbytes for w in weights),
            "round":        round_num,
        }

    # ── Local-only evaluation ────────────────────────────────────────────────

    def evaluate_local(self, test_samples: List[Dict]) -> Dict:
        """Evaluate local model on external test samples (for local-vs-FL comparison)."""
        if not test_samples:
            return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "accuracy": 0.0}
        from graph.hetero_gnn import evaluate_hetero_gnn
        from graph.gnn_model import evaluate_gnn
        if self.config.model_type == "hetero":
            return evaluate_hetero_gnn(self.model, test_samples)
        all_p, all_l = [], []
        for snap in test_samples:
            em = evaluate_gnn(self.model, snap["A"], snap["X"], snap["y"])
            all_p.extend(em["predictions"])
            all_l.extend(snap["y"].astype(int).tolist())
        from evaluation.scenario_evaluator import _metrics
        return _metrics(np.array(all_l), np.array(all_p))


# ── DP noise helper ───────────────────────────────────────────────────────────

def _apply_dp_noise(
    weights: List[np.ndarray],
    clip_norm: float,
    noise_multiplier: float,
) -> List[np.ndarray]:
    """Clip weight tensors by L2 norm then add Gaussian noise."""
    noisy = []
    for w in weights:
        flat = w.flatten().astype(np.float64)
        norm = np.linalg.norm(flat)
        if norm > clip_norm:
            flat = flat * (clip_norm / (norm + 1e-8))
        flat += np.random.normal(0, noise_multiplier * clip_norm, flat.shape)
        noisy.append(flat.reshape(w.shape).astype(np.float32))
    return noisy


def noise_multiplier_from_epsilon(
    epsilon: float,
    delta:   float,
    n_steps: int,
    clip_norm: float = 1.0,
) -> float:
    """
    Approximate Gaussian mechanism noise multiplier for (epsilon, delta)-DP.

    Uses the analytic formula: sigma ≈ sqrt(2 * ln(1.25/delta)) / epsilon
    (moments accountant gives tighter bounds but requires Opacus).
    """
    if epsilon <= 0:
        return 0.0
    sigma = np.sqrt(2 * np.log(1.25 / delta)) / epsilon
    return float(sigma)


# ── Client builder ────────────────────────────────────────────────────────────

def build_fl_clients(
    per_dataset:   Dict,
    feature_dim:   int,
    node_order:    List[str],
    config:        FLClientConfig,
    scenario_map:  Dict[str, List[str]] = None,
) -> List[FLClient]:
    """
    Build FL clients from the per_dataset dict.

    Each client is assigned the scenarios in CLIENT_SCENARIO_MAP,
    with feature engineering and GNN dataset construction run per client.

    Parameters
    ----------
    per_dataset  : {scenario_name: DataFrame} from load_all_datasets()
    feature_dim  : number of GNN node features
    node_order   : canonical node list
    config       : FLClientConfig
    scenario_map : override CLIENT_SCENARIO_MAP if supplied

    Returns
    -------
    List[FLClient], one per operator in scenario_map
    """
    from features.engineering import compute_features
    from graph.topology import build_time_window_graph
    from graph.propagation import compute_baseline_stats, compute_node_anomaly_scores
    from graph.gnn_model import build_gnn_dataset

    if scenario_map is None:
        scenario_map = CLIENT_SCENARIO_MAP

    clients: List[FLClient] = []

    for client_name, scenario_keys in scenario_map.items():
        client_samples: List[Dict] = []

        for sc_key in scenario_keys:
            df_raw = per_dataset.get(sc_key)
            if df_raw is None:
                log.warning("Client '%s': scenario '%s' not found", client_name, sc_key)
                continue

            try:
                df_feat  = compute_features(df_raw.copy())
                snaps    = build_time_window_graph(df_feat, window_size="30s")
                baseline = compute_baseline_stats(df_feat)
                scores   = compute_node_anomaly_scores(df_feat, baseline, window_size="30s")
                gnn_s    = build_gnn_dataset(snaps, scores, node_order)
                for s in gnn_s:
                    s["scenario"] = sc_key
                client_samples.extend(gnn_s)
                log.info(
                    "  Client '%s' + scenario '%s': %d GNN snaps",
                    client_name, sc_key, len(gnn_s),
                )
            except Exception as exc:
                log.warning("  Client '%s' / '%s' failed: %s", client_name, sc_key, exc)

        client = FLClient(
            client_id   = client_name,
            gnn_samples = client_samples,
            feature_dim = feature_dim,
            node_order  = node_order,
            config      = config,
        )
        clients.append(client)

    log.info("Built %d FL clients", len(clients))
    return clients
