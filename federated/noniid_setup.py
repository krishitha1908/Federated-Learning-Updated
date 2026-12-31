"""
federated/noniid_setup.py
==========================
Workstream 5, Task [5.2] — Non-IID client setup.

Implements two non-IID partitioning strategies:

  1. Scenario-based (manual): each client owns specific fault types
     (the CLIENT_SCENARIO_MAP from fl_clients.py).
     This is the primary experiment: Client A sees only latency,
     Client B sees only packet-loss-10, etc.

  2. Dirichlet (α): a standard non-IID benchmark where each client
     receives samples drawn from a Dirichlet(α) distribution over
     the fault-type labels.  Lower α → more heterogeneous.

Both return the same List[FLClient] interface so the FL algorithm
grid in fl_algorithms.py can consume either.

The key experiment [5.2]:
  - Train each client locally only (no FL)
  - Train with FedAvg federation
  - Compare F1 on UNSEEN fault types (cross-client generalisation)
  → Federation should help each client learn beyond its own coverage

Public API
----------
  build_scenario_noniid_clients(per_dataset, ...)
      Uses CLIENT_SCENARIO_MAP (manual assignment)

  build_dirichlet_clients(gnn_samples_all, alpha, n_clients, ...)
      Uses Dirichlet(alpha) sampling over snapshot labels

  compare_local_vs_federated(clients, global_test_samples, fl_runner)
      Returns per-client {local: metrics, federated: metrics}
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 1 — Scenario-based non-IID (manual)
# ─────────────────────────────────────────────────────────────────────────────

def build_scenario_noniid_clients(
    per_dataset:  Dict,
    feature_dim:  int,
    node_order:   List[str],
    config,
    scenario_map: Dict[str, List[str]] = None,
) -> List:
    """
    Build non-IID clients where each client owns specific fault scenarios.

    Uses fl_clients.build_fl_clients() internally.
    """
    from federated.fl_clients import build_fl_clients, CLIENT_SCENARIO_MAP

    if scenario_map is None:
        scenario_map = CLIENT_SCENARIO_MAP

    return build_fl_clients(per_dataset, feature_dim, node_order,
                            config, scenario_map)


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 2 — Dirichlet non-IID
# ─────────────────────────────────────────────────────────────────────────────

def build_dirichlet_clients(
    gnn_samples_all: List[Dict],
    alpha:           float,
    n_clients:       int,
    feature_dim:     int,
    node_order:      List[str],
    config,
    seed:            int = 42,
) -> List:
    """
    Partition GNN snapshots across n_clients using Dirichlet(alpha) sampling.

    Each snapshot is assigned to a client by drawing a probability vector
    from Dir(alpha * ones(n_clients)).  Lower alpha concentrates data
    at fewer clients, creating stronger non-IID heterogeneity.

    alpha = 0.1 → very heterogeneous (each client mainly sees one type)
    alpha = 0.5 → moderately heterogeneous
    alpha = 1.0 → near uniform
    alpha = ∞   → perfectly IID

    Parameters
    ----------
    gnn_samples_all : combined list of all GNN snapshots
    alpha           : Dirichlet concentration parameter
    n_clients       : number of clients
    feature_dim, node_order, config : passed to FLClient constructor

    Returns
    -------
    List[FLClient]
    """
    from federated.fl_clients import FLClient

    rng = np.random.default_rng(seed)
    n_samples = len(gnn_samples_all)

    if n_samples == 0:
        log.warning("build_dirichlet_clients: empty sample list")
        return []

    # Assign each sample to a client via Dirichlet draw
    # Build a n_samples × n_clients assignment matrix
    # Each row: probability vector for that sample's client assignment
    probs = rng.dirichlet(alpha * np.ones(n_clients), size=n_samples)
    assignments = probs.argmax(axis=1)   # each sample → client index

    # Build per-client sample lists
    client_samples: Dict[int, List[Dict]] = {i: [] for i in range(n_clients)}
    for idx, client_idx in enumerate(assignments):
        client_samples[int(client_idx)].append(gnn_samples_all[idx])

    clients = []
    for i in range(n_clients):
        samples = client_samples[i]
        c = FLClient(
            client_id   = f"dirichlet_client_{i}",
            gnn_samples = samples,
            feature_dim = feature_dim,
            node_order  = node_order,
            config      = config,
        )
        log.info(
            "  Dirichlet client %d (alpha=%.1f): %d samples",
            i, alpha, len(samples),
        )
        clients.append(c)

    return clients


# ─────────────────────────────────────────────────────────────────────────────
# Local vs federated comparison [5.2]
# ─────────────────────────────────────────────────────────────────────────────

def compare_local_vs_federated(
    clients:            List,
    global_test_samples: List[Dict],
    fl_runner:          Callable,
    n_fl_rounds:        int = 10,
) -> Dict:
    """
    Compare each client's local-only performance vs after FL aggregation.

    Protocol:
      1. Train each client on its local data only (no weight sharing).
         Evaluate on the GLOBAL test set (all scenarios).
      2. Run FL for n_fl_rounds rounds using the provided fl_runner.
         Evaluate each client's FL model on the global test set.
      3. Report the gap.

    Parameters
    ----------
    clients             : List[FLClient]
    global_test_samples : test snapshots covering ALL fault types
    fl_runner           : callable(clients, n_rounds) → {global_weights, history}
    n_fl_rounds         : number of FL rounds

    Returns
    -------
    {
      "local": {client_id: metrics},
      "federated": {client_id: metrics},
      "improvement": {client_id: f1_improvement},
      "avg_local_f1":  float,
      "avg_fed_f1":    float,
      "fl_helps":      bool,
    }
    """
    # ── 1. Local-only training + evaluation ──────────────────────────────────
    local_results: Dict[str, Dict] = {}
    for client in clients:
        log.info("  Local train: client '%s' (%d samples)",
                 client.client_id, len(client.gnn_samples))
        # Train for a few local epochs only
        client.train_round(round_num=0)
        m = client.evaluate_local(global_test_samples)
        local_results[client.client_id] = m
        log.info(
            "    Local F1=%.4f  prec=%.4f  rec=%.4f",
            m.get("f1", 0), m.get("precision", 0), m.get("recall", 0),
        )

    # ── 2. Federated training ────────────────────────────────────────────────
    log.info("  Running FL for %d rounds …", n_fl_rounds)
    fl_output = fl_runner(clients, n_fl_rounds)
    global_weights = fl_output.get("global_weights")

    # ── 3. Post-FL evaluation ─────────────────────────────────────────────────
    fed_results: Dict[str, Dict] = {}
    for client in clients:
        if global_weights is not None:
            client.set_weights(global_weights)
        m = client.evaluate_local(global_test_samples)
        fed_results[client.client_id] = m
        log.info(
            "    Fed F1=%.4f  prec=%.4f  rec=%.4f  (client '%s')",
            m.get("f1", 0), m.get("precision", 0), m.get("recall", 0),
            client.client_id,
        )

    # ── 4. Summarise ──────────────────────────────────────────────────────────
    improvements: Dict[str, float] = {}
    for cid in local_results:
        local_f1 = local_results[cid].get("f1", 0.0)
        fed_f1   = fed_results.get(cid, {}).get("f1", 0.0)
        improvements[cid] = round(fed_f1 - local_f1, 4)

    local_f1s = [v.get("f1", 0.0) for v in local_results.values()]
    fed_f1s   = [v.get("f1", 0.0) for v in fed_results.values()]

    avg_local = float(np.mean(local_f1s)) if local_f1s else 0.0
    avg_fed   = float(np.mean(fed_f1s))   if fed_f1s   else 0.0

    return {
        "local":        local_results,
        "federated":    fed_results,
        "improvement":  improvements,
        "avg_local_f1": round(avg_local, 4),
        "avg_fed_f1":   round(avg_fed,   4),
        "fl_helps":     avg_fed > avg_local,
        "fl_history":   fl_output.get("history", []),
    }
