"""
federated/threat_model.py
==========================
Workstream 5, Task [5.5] — Threat model documentation + communication cost.

THREAT MODEL
------------
Following the workstream plan, we document:

  Adversaries considered:
    1. Honest-but-curious (HBC) server: sees all client weight updates
       and the final global model, but follows the protocol.
    2. Outsider: obtains only the final published model.

  What is protected:
    - Raw telemetry (network counters, latency, loss) stays on each client.
    - Per-round weight updates are protected by (ε, δ)-DP noise before
      the server sees them.

  What is NOT protected:
    - Model inversion attacks with many rounds of observation (requires
      additional SecAgg or more DP budget).
    - Malicious clients / model poisoning (outside current scope).
    - The existence and structure of the graph topology is assumed public.

  Threat model scope:
    Privacy unit = one client's local dataset (operator's telemetry).
    Mechanism = Gaussian noise on gradient / weight updates (DP-SGD style).
    Guarantee = (ε, δ)-DP per round; composed across rounds using
                basic composition (conservative) or Rényi DP (tighter).

COMMUNICATION COST
------------------
  measure_comm_cost(clients, n_rounds, algorithm_fn)
      Runs the FL algorithm and records:
        - bytes_per_round: upload + download per round
        - total_bytes: cumulative
        - rounds_to_target_f1: rounds until global F1 ≥ target
        - model_size_bytes: size of one model's weights
"""

import logging
from typing import Callable, Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Threat model document
# ─────────────────────────────────────────────────────────────────────────────

THREAT_MODEL_DOC = {
    "title": "Threat Model for Privacy-Preserving Federated GNN",
    "adversaries": {
        "honest_but_curious_server": {
            "description": (
                "The aggregation server follows the FL protocol correctly "
                "but may attempt to infer client data from weight updates."
            ),
            "access": ["per-round weight updates from each client",
                       "final global model weights"],
            "protected_by": "Gaussian DP noise on weight updates before upload",
        },
        "outsider": {
            "description": "External party who obtains the final published model.",
            "access": ["final global model weights only"],
            "protected_by": "DP noise accumulates across rounds; raw data never leaves clients",
        },
    },
    "protected": [
        "Raw telemetry: network counters, RTT, packet-loss rates",
        "Per-operator topology details (which nodes injected which faults)",
        "Individual fault event timestamps",
        "Per-round local weight updates (protected by DP noise)",
    ],
    "not_protected": [
        "Malicious clients (model poisoning / Byzantine attacks) — "
        "out of scope; would require robust aggregation (e.g., Krum, Trimmed Mean)",
        "Gradient inversion attacks with many rounds and large ε — "
        "requires tighter DP accounting (Rényi / moments accountant)",
        "Graph topology structure — assumed publicly known",
        "Model architecture and hyperparameters",
    ],
    "privacy_unit": "One client's full local dataset (one operator's telemetry)",
    "mechanism": "Gaussian mechanism on weight updates: σ = sqrt(2 ln(1.25/δ)) / ε",
    "composition": "Basic composition (conservative); Rényi DP available via Opacus",
    "delta_choice": (
        "δ = 1 / (number of training samples per client), "
        "ensuring δ << 1/n as recommended by Dwork & Roth (2014)."
    ),
    "references": [
        "McMahan et al. (2017) Communication-Efficient Learning of Deep Networks",
        "Dwork & Roth (2014) The Algorithmic Foundations of Differential Privacy",
        "Mironov (2017) Rényi Differential Privacy",
        "Abadi et al. (2016) Deep Learning with Differential Privacy",
    ],
}


def get_threat_model() -> Dict:
    """Return the full threat model documentation dict."""
    return THREAT_MODEL_DOC


# ─────────────────────────────────────────────────────────────────────────────
# Communication cost measurement
# ─────────────────────────────────────────────────────────────────────────────

def measure_comm_cost(
    clients:        List,
    algorithm_fn:   Callable,
    test_samples:   List[Dict] = None,
    target_f1:      float = 0.85,
) -> Dict:
    """
    Run the FL algorithm and measure actual communication cost.

    Tracks:
      - model_size_bytes: size of one model in bytes (float32 weights)
      - bytes_per_round:  upload from all selected clients per round
      - total_bytes:      cumulative upload across all rounds
      - rounds_to_target: number of rounds until global F1 ≥ target_f1
      - final_f1:         global model F1 at end of training

    Parameters
    ----------
    clients      : List[FLClient]
    algorithm_fn : callable(clients, test_samples) → fl_result dict
    test_samples : global test snapshots for F1 tracking
    target_f1    : F1 threshold for rounds_to_target

    Returns
    -------
    comm_cost dict
    """
    if not clients:
        return {"error": "no clients"}

    model_size = clients[0].weight_bytes()
    log.info(
        "Model size: %d bytes (%.1f KB, %.3f MB)",
        model_size, model_size / 1024, model_size / 1e6,
    )

    result = algorithm_fn(clients, test_samples)
    history = result.get("history", [])

    # Per-round byte tracking
    bytes_per_round = []
    cumulative = 0
    for entry in history:
        bt = entry.get("bytes_total", 0)
        if bytes_per_round:
            delta = bt - cumulative
        else:
            delta = bt
        bytes_per_round.append(delta)
        cumulative = bt

    # Final F1
    final_f1 = 0.0
    for entry in reversed(history):
        if "test_f1" in entry:
            final_f1 = entry["test_f1"]
            break

    rounds_to_target = result.get("rounds_to_target", -1)

    comm_summary = {
        "model_size_bytes":     model_size,
        "model_size_kb":        round(model_size / 1024, 2),
        "model_size_mb":        round(model_size / 1e6, 4),
        "total_bytes":          result.get("comm_cost_bytes", cumulative),
        "total_mb":             round(result.get("comm_cost_bytes", cumulative) / 1e6, 4),
        "rounds_trained":       len(history),
        "rounds_to_target_f1":  rounds_to_target,
        "target_f1":            target_f1,
        "final_f1":             round(final_f1, 4),
        "avg_bytes_per_round":  round(
            float(np.mean(bytes_per_round)) if bytes_per_round else 0, 2
        ),
        "algorithm":            result.get("algorithm", "unknown"),
    }

    log.info(
        "Comm cost: total=%.2f MB  avg=%.0f bytes/round  "
        "rounds_to_F1≥%.2f: %s",
        comm_summary["total_mb"],
        comm_summary["avg_bytes_per_round"],
        target_f1,
        rounds_to_target if rounds_to_target > 0 else "not reached",
    )

    return comm_summary


# ─────────────────────────────────────────────────────────────────────────────
# Privacy budget calculator
# ─────────────────────────────────────────────────────────────────────────────

def compute_privacy_budget(
    epsilon:     float,
    delta:       float,
    n_rounds:    int,
    n_clients:   int,
    sampling_rate: float = 1.0,
) -> Dict:
    """
    Compute (ε_total, δ_total) under basic composition for n_rounds of DP-FL.

    Basic composition: ε_total = n_rounds * ε_per_round
    Stronger bounds available via Rényi DP / moments accountant (Opacus).

    Parameters
    ----------
    epsilon      : ε per round
    delta        : δ per round
    n_rounds     : number of FL rounds
    n_clients    : number of clients (affects sampling rate)
    sampling_rate: fraction of clients selected per round

    Returns
    -------
    {"epsilon_per_round", "epsilon_total_basic", "delta_total", "note"}
    """
    epsilon_total_basic = epsilon * n_rounds
    # Delta under basic composition: 1 - (1 - delta)^n_rounds ≈ n_rounds * delta
    delta_total = min(n_rounds * delta, 1.0)

    return {
        "epsilon_per_round":        epsilon,
        "epsilon_total_basic":      round(epsilon_total_basic, 4),
        "delta_total":              round(delta_total, 8),
        "n_rounds":                 n_rounds,
        "n_clients":                n_clients,
        "sampling_rate":            sampling_rate,
        "noise_multiplier":         round(
            float(np.sqrt(2 * np.log(1.25 / max(delta, 1e-10))) / max(epsilon, 1e-10)), 4
        ),
        "note": (
            "Basic composition gives epsilon_total = n_rounds * epsilon. "
            "Use Opacus moments accountant for tighter (smaller) ε_total."
        ),
    }
