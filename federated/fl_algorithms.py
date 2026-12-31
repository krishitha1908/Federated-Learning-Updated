"""
federated/fl_algorithms.py
============================
Workstream 5, Tasks [5.3] and [5.4] — FL algorithm grid + DP sweep.

Implements three federated learning algorithms on top of FLClient:

  FedAvg    — McMahan et al. 2017: weighted average of client weights
  FedProx   — Li et al. 2020: adds proximal term ||w - w_global||² to loss
  SCAFFOLD  — Karimireddy et al. 2020: control variates for drift correction

All share the same outer loop interface:
  run_fl(clients, algorithm, config) → {"global_weights", "history", "comm_cost"}

Task [5.4] — Differential Privacy sweep:
  run_dp_sweep(clients, test_samples, epsilon_values)
      → {epsilon: {f1, accuracy, ...}}

Public API
----------
  run_fedavg(clients, config)
  run_fedprox(clients, config, mu)
  run_scaffold(clients, config)
  run_fl(clients, algorithm, config)       — unified entry point
  run_dp_sweep(clients, test_samples, epsilons, base_config)
"""

import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# FL server config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FLConfig:
    """Global FL experiment configuration."""
    num_rounds:         int   = 100
    clients_per_round:  int   = 3
    local_epochs:       int   = 5
    local_lr:           float = 1e-3
    # FedProx
    mu:                 float = 0.01     # proximal term coefficient
    # Differential Privacy
    apply_dp:           bool  = False
    epsilon:            float = 8.0
    delta:              float = 1e-5
    grad_norm_bound:    float = 1.0
    # Logging
    eval_every:         int   = 10       # evaluate global model every N rounds
    target_f1:          float = 0.85    # for counting rounds-to-target


# ─────────────────────────────────────────────────────────────────────────────
# Weight aggregation helpers
# ─────────────────────────────────────────────────────────────────────────────

def fedavg_aggregate(
    weight_list:   List[List[np.ndarray]],
    sample_counts: List[int],
) -> List[np.ndarray]:
    """
    Weighted average of weight lists (FedAvg aggregation).

    w_global = Σ (n_k / N) * w_k
    """
    total = sum(sample_counts)
    if total == 0:
        return weight_list[0]

    agg = None
    for weights, n_k in zip(weight_list, sample_counts):
        frac = n_k / total
        if agg is None:
            agg = [frac * w.copy() for w in weights]
        else:
            for i, w in enumerate(weights):
                agg[i] += frac * w

    return agg


def apply_dp_to_aggregate(
    agg_weights:    List[np.ndarray],
    noise_mult:     float,
    clip_norm:      float,
    n_clients:      int,
) -> List[np.ndarray]:
    """Add Gaussian DP noise to aggregated weights."""
    if noise_mult <= 0:
        return agg_weights
    noisy = []
    for w in agg_weights:
        sigma = noise_mult * clip_norm / max(n_clients, 1)
        noisy.append(w + np.random.normal(0, sigma, w.shape).astype(np.float32))
    return noisy


def _noise_mult_from_epsilon(epsilon: float, delta: float) -> float:
    """Gaussian mechanism: σ ≈ sqrt(2 ln(1.25/δ)) / ε"""
    if epsilon <= 0:
        return 0.0
    return float(np.sqrt(2 * np.log(1.25 / max(delta, 1e-10))) / epsilon)


# ─────────────────────────────────────────────────────────────────────────────
# FedAvg  [5.3]
# ─────────────────────────────────────────────────────────────────────────────

def run_fedavg(
    clients: List,
    config:  FLConfig,
    test_samples: List[Dict] = None,
) -> Dict:
    """
    FedAvg: McMahan et al. (2017).

    Each round:
      1. Sample clients_per_round clients.
      2. Each client runs local_epochs local steps.
      3. Server averages weights weighted by sample count.
      4. Optional DP noise added to aggregate.

    Returns history of per-round metrics.
    """
    rng = np.random.default_rng(42)
    noise_mult = _noise_mult_from_epsilon(config.epsilon, config.delta) \
                 if config.apply_dp else 0.0

    history: List[Dict] = []
    global_weights = None
    total_bytes = 0
    rounds_to_target = -1

    # Initialise global weights from first client
    if clients:
        global_weights = copy.deepcopy(clients[0].get_weights())

    for rnd in range(1, config.num_rounds + 1):
        # Client selection
        n_sel = min(config.clients_per_round, len(clients))
        selected = rng.choice(len(clients), n_sel, replace=False).tolist()
        selected_clients = [clients[i] for i in selected]

        round_weights, round_counts = [], []
        round_metrics = []

        for client in selected_clients:
            # Distribute global model
            if global_weights is not None:
                client.set_weights(copy.deepcopy(global_weights))

            # Local training
            update = client.train_round(round_num=rnd)
            round_weights.append(update["weights"])
            round_counts.append(max(update["sample_count"], 1))
            round_metrics.append(update["metrics"])
            total_bytes += update["bytes_sent"]

        # Aggregation
        agg = fedavg_aggregate(round_weights, round_counts)
        if config.apply_dp and noise_mult > 0:
            agg = apply_dp_to_aggregate(agg, noise_mult, config.grad_norm_bound, n_sel)
        global_weights = agg

        # Per-round evaluation
        avg_f1 = float(np.mean([m.get("f1", 0.0) for m in round_metrics]))
        avg_loss = float(np.mean([m.get("loss", 0.0) for m in round_metrics
                                   if isinstance(m.get("loss"), (int, float))]))

        entry = {
            "round": rnd, "algorithm": "FedAvg",
            "avg_f1": round(avg_f1, 4),
            "avg_loss": round(avg_loss, 4),
            "n_clients": n_sel,
            "bytes_total": total_bytes,
        }

        # Evaluate on test set every eval_every rounds
        if test_samples and (rnd % config.eval_every == 0 or rnd == config.num_rounds):
            test_f1 = _eval_global(global_weights, clients[0], test_samples)
            entry["test_f1"] = round(test_f1, 4)
            if rounds_to_target == -1 and test_f1 >= config.target_f1:
                rounds_to_target = rnd
            log.info("  FedAvg round %3d: train_F1=%.4f test_F1=%.4f bytes=%d",
                     rnd, avg_f1, test_f1, total_bytes)
        else:
            if rnd % 10 == 0:
                log.info("  FedAvg round %3d: train_F1=%.4f bytes=%d",
                         rnd, avg_f1, total_bytes)

        history.append(entry)

    return {
        "global_weights":    global_weights,
        "history":           history,
        "comm_cost_bytes":   total_bytes,
        "rounds_to_target":  rounds_to_target,
        "algorithm":         "FedAvg",
    }


# ─────────────────────────────────────────────────────────────────────────────
# FedProx  [5.3]
# ─────────────────────────────────────────────────────────────────────────────

def run_fedprox(
    clients: List,
    config:  FLConfig,
    mu:      float = None,
    test_samples: List[Dict] = None,
) -> Dict:
    """
    FedProx: Li et al. (2020).  Adds proximal regularisation to local loss:
      L_prox(w) = L_local(w) + (mu/2) * ||w - w_global||²

    We implement this by modifying the local SGD update: after each step,
    pull the weights slightly back toward the global model.

    Returns history identical to FedAvg (same keys).
    """
    if mu is None:
        mu = config.mu

    rng = np.random.default_rng(42)
    noise_mult = _noise_mult_from_epsilon(config.epsilon, config.delta) \
                 if config.apply_dp else 0.0

    history: List[Dict] = []
    global_weights = None
    total_bytes = 0
    rounds_to_target = -1

    if clients:
        global_weights = copy.deepcopy(clients[0].get_weights())

    for rnd in range(1, config.num_rounds + 1):
        n_sel = min(config.clients_per_round, len(clients))
        selected = [clients[i] for i in rng.choice(len(clients), n_sel, replace=False)]

        round_weights, round_counts, round_metrics = [], [], []

        for client in selected:
            if global_weights is not None:
                client.set_weights(copy.deepcopy(global_weights))

            # Local training (same as FedAvg)
            update = client.train_round(round_num=rnd)
            w_local = update["weights"]

            # Proximal pull: w ← w - mu*(w - w_global)
            if global_weights is not None and mu > 0:
                w_local = [
                    w - mu * (w - w_g)
                    for w, w_g in zip(w_local, global_weights)
                ]

            round_weights.append(w_local)
            round_counts.append(max(update["sample_count"], 1))
            round_metrics.append(update["metrics"])
            total_bytes += update["bytes_sent"]

        agg = fedavg_aggregate(round_weights, round_counts)
        if config.apply_dp and noise_mult > 0:
            agg = apply_dp_to_aggregate(agg, noise_mult, config.grad_norm_bound, n_sel)
        global_weights = agg

        avg_f1 = float(np.mean([m.get("f1", 0.0) for m in round_metrics]))
        entry = {
            "round": rnd, "algorithm": f"FedProx(mu={mu})",
            "avg_f1": round(avg_f1, 4), "n_clients": n_sel,
            "bytes_total": total_bytes, "mu": mu,
        }

        if test_samples and (rnd % config.eval_every == 0 or rnd == config.num_rounds):
            test_f1 = _eval_global(global_weights, clients[0], test_samples)
            entry["test_f1"] = round(test_f1, 4)
            if rounds_to_target == -1 and test_f1 >= config.target_f1:
                rounds_to_target = rnd
            log.info("  FedProx(mu=%.3f) round %3d: F1=%.4f", mu, rnd, test_f1)

        history.append(entry)

    return {
        "global_weights": global_weights,
        "history": history,
        "comm_cost_bytes": total_bytes,
        "rounds_to_target": rounds_to_target,
        "algorithm": f"FedProx(mu={mu})",
    }


# ─────────────────────────────────────────────────────────────────────────────
# SCAFFOLD  [5.3]
# ─────────────────────────────────────────────────────────────────────────────

def run_scaffold(
    clients: List,
    config:  FLConfig,
    test_samples: List[Dict] = None,
) -> Dict:
    """
    SCAFFOLD: Karimireddy et al. (2020).  Variance-reduction via control variates.

    Each client maintains a local control variate c_i; the server maintains
    a global control variate c.  During local training, each gradient step
    is corrected by (c - c_i) to reduce client drift.

    Simplified implementation: apply the control-variate correction as a
    post-training weight adjustment (approximate SCAFFOLD).

    c_i^+ = c_i - c + (w_global - w_local) / (K * lr)
    c^+   = c + (1/N) * Σ (c_i^+ - c_i)
    """
    rng = np.random.default_rng(42)
    noise_mult = _noise_mult_from_epsilon(config.epsilon, config.delta) \
                 if config.apply_dp else 0.0

    if not clients:
        return {"global_weights": None, "history": [], "comm_cost_bytes": 0,
                "rounds_to_target": -1, "algorithm": "SCAFFOLD"}

    # Initialise control variates as zero vectors matching model shape
    global_weights = copy.deepcopy(clients[0].get_weights())
    c_global = [np.zeros_like(w) for w in global_weights]
    c_clients = {i: [np.zeros_like(w) for w in global_weights]
                 for i in range(len(clients))}

    history: List[Dict] = []
    total_bytes = 0
    rounds_to_target = -1

    for rnd in range(1, config.num_rounds + 1):
        n_sel = min(config.clients_per_round, len(clients))
        sel_idx = rng.choice(len(clients), n_sel, replace=False).tolist()
        selected = [(idx, clients[idx]) for idx in sel_idx]

        round_weights, round_counts, round_metrics = [], [], []
        c_delta_sum = [np.zeros_like(w) for w in global_weights]

        for client_idx, client in selected:
            client.set_weights(copy.deepcopy(global_weights))
            update = client.train_round(round_num=rnd)
            w_local = update["weights"]

            # SCAFFOLD correction
            c_i = c_clients[client_idx]
            K = max(config.local_epochs, 1)
            lr = config.local_lr
            # Update client control variate
            c_i_new = [
                c_i[j] - c_global[j] + (global_weights[j] - w_local[j]) / (K * lr)
                for j in range(len(global_weights))
            ]
            # Apply correction to local update
            w_corrected = [
                w_local[j] + (c_global[j] - c_i[j])
                for j in range(len(w_local))
            ]
            # Accumulate c_delta for server variate update
            for j in range(len(global_weights)):
                c_delta_sum[j] += (c_i_new[j] - c_i[j])

            c_clients[client_idx] = c_i_new
            round_weights.append(w_corrected)
            round_counts.append(max(update["sample_count"], 1))
            round_metrics.append(update["metrics"])
            total_bytes += update["bytes_sent"] * 2  # weights + control variates

        # Aggregate + update global control variate
        agg = fedavg_aggregate(round_weights, round_counts)
        if config.apply_dp and noise_mult > 0:
            agg = apply_dp_to_aggregate(agg, noise_mult, config.grad_norm_bound, n_sel)
        global_weights = agg
        c_global = [c_global[j] + c_delta_sum[j] / max(len(clients), 1)
                    for j in range(len(c_global))]

        avg_f1 = float(np.mean([m.get("f1", 0.0) for m in round_metrics]))
        entry = {
            "round": rnd, "algorithm": "SCAFFOLD",
            "avg_f1": round(avg_f1, 4), "n_clients": n_sel,
            "bytes_total": total_bytes,
        }

        if test_samples and (rnd % config.eval_every == 0 or rnd == config.num_rounds):
            test_f1 = _eval_global(global_weights, clients[0], test_samples)
            entry["test_f1"] = round(test_f1, 4)
            if rounds_to_target == -1 and test_f1 >= config.target_f1:
                rounds_to_target = rnd
            log.info("  SCAFFOLD round %3d: F1=%.4f", rnd, test_f1)

        history.append(entry)

    return {
        "global_weights": global_weights,
        "history": history,
        "comm_cost_bytes": total_bytes,
        "rounds_to_target": rounds_to_target,
        "algorithm": "SCAFFOLD",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Unified entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_fl(
    clients:      List,
    algorithm:    str,
    config:       FLConfig,
    test_samples: List[Dict] = None,
    mu:           float = None,
) -> Dict:
    """
    Dispatch to the requested FL algorithm.

    algorithm : "fedavg" | "fedprox" | "scaffold"
    mu        : only used for FedProx
    """
    algo = algorithm.lower()
    if algo == "fedavg":
        return run_fedavg(clients, config, test_samples)
    elif algo in ("fedprox",):
        return run_fedprox(clients, config, mu=mu or config.mu, test_samples=test_samples)
    elif algo == "scaffold":
        return run_scaffold(clients, config, test_samples)
    else:
        raise ValueError(f"Unknown FL algorithm '{algorithm}'. Use fedavg / fedprox / scaffold.")


# ─────────────────────────────────────────────────────────────────────────────
# [5.4] DP sweep
# ─────────────────────────────────────────────────────────────────────────────

def run_dp_sweep(
    clients:         List,
    test_samples:    List[Dict],
    epsilon_values:  List[float],
    base_config:     FLConfig,
    n_rounds:        int = 50,
) -> Dict:
    """
    Train FedAvg at multiple ε levels and record F1 at each.

    epsilon_values : e.g. [1, 2, 4, 8, float('inf')] (inf = no DP)
    base_config    : template config (apply_dp, etc. overridden per sweep step)

    Returns
    -------
    {
      epsilon: {
        "f1": float, "accuracy": float, "privacy_cost": {"epsilon": ε, "delta": δ},
        "noise_multiplier": float, "rounds": int,
      }
    }
    """
    import copy as _copy
    results: Dict = {}

    for eps in epsilon_values:
        log.info("=" * 50)
        no_dp = (eps == float("inf") or eps <= 0)
        label = "no_privacy" if no_dp else f"eps_{eps}"
        log.info("  DP sweep: ε=%s", "∞ (no DP)" if no_dp else eps)

        cfg = _copy.copy(base_config)
        cfg.num_rounds = n_rounds
        cfg.eval_every = max(1, n_rounds // 5)

        if no_dp:
            cfg.apply_dp = False
            noise_mult   = 0.0
            eps_actual   = float("inf")
        else:
            cfg.apply_dp  = True
            cfg.epsilon   = float(eps)
            noise_mult    = _noise_mult_from_epsilon(eps, cfg.delta)
            eps_actual    = float(eps)

        # Fresh clients (deep-copy model weights reset each sweep step)
        import copy as _cp
        fresh_clients = _cp.deepcopy(clients)
        for c in fresh_clients:
            # Reset model to initial weights
            c.model = c._build_model()

        result = run_fedavg(fresh_clients, cfg, test_samples)

        # Extract final test F1
        test_f1 = 0.0
        for entry in reversed(result["history"]):
            if "test_f1" in entry:
                test_f1 = entry["test_f1"]
                break

        results[label] = {
            "epsilon":          eps_actual,
            "f1":               round(test_f1, 4),
            "noise_multiplier": round(noise_mult, 4),
            "comm_cost_bytes":  result["comm_cost_bytes"],
            "rounds_to_target": result["rounds_to_target"],
            "privacy_cost": {
                "epsilon": eps_actual,
                "delta":   cfg.delta,
                "apply_dp": not no_dp,
            },
        }
        log.info("  ε=%s: F1=%.4f  noise_mult=%.4f", label, test_f1, noise_mult)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Internal helper: evaluate global weights on test set
# ─────────────────────────────────────────────────────────────────────────────

def _eval_global(
    global_weights: List[np.ndarray],
    reference_client,
    test_samples: List[Dict],
) -> float:
    """Apply global weights to reference client's model and return F1 on test."""
    import copy as _cp
    if not test_samples or global_weights is None:
        return 0.0
    try:
        tmp_model = _cp.deepcopy(reference_client.model)
        from graph.gnn_model import set_model_weights
        set_model_weights(tmp_model, global_weights)
        from graph.hetero_gnn import evaluate_hetero_gnn
        from graph.gnn_model import evaluate_gnn
        if hasattr(tmp_model, "node_order"):   # HeteroGNN
            m = evaluate_hetero_gnn(tmp_model, test_samples)
        else:
            all_p, all_l = [], []
            for snap in test_samples:
                em = evaluate_gnn(tmp_model, snap["A"], snap["X"], snap["y"])
                all_p.extend(em["predictions"])
                all_l.extend(snap["y"].astype(int).tolist())
            from evaluation.scenario_evaluator import _metrics
            m = _metrics(np.array(all_l), np.array(all_p))
        return float(m.get("f1", 0.0))
    except Exception as exc:
        log.warning("_eval_global failed: %s", exc)
        return 0.0
