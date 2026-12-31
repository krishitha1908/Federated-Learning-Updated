"""
evaluation/generalization_tests.py
=====================================
Workstream 4, Task [2.2] — Leave-one-out generalisation tests.

Two harder evaluation protocols:

  LeaveOneNodeOut
      For each node N in the topology, all training snapshots where N
      is the fault-root are excluded from training.  The model is then
      tested ONLY on snapshots where N is the root.
      Tests whether the model can detect faults at a node it was never
      trained on as a root.

  LeaveOneFaultTypeOut
      For each fault type F (normal, packet_loss_10, …), all scenarios
      of that type are excluded from training.  The model is tested on
      the left-out type only.
      Tests whether the model generalises to unseen fault signatures.

Both return per-fold results that feed into the statistical rigor
module ([2.4]).

Public API
----------
  run_leave_one_node_out(gnn_samples, model_factory, node_order)
      → {node_name: metrics_dict}

  run_leave_one_fault_type_out(gnn_samples_by_scenario, model_factory)
      → {scenario_name: metrics_dict}
"""

import copy
import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from evaluation.scenario_evaluator import _metrics

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Leave-one-node-out
# ─────────────────────────────────────────────────────────────────────────────

def run_leave_one_node_out(
    gnn_samples:     List[Dict],
    model_factory:   Callable,
    node_order:      List[str],
    train_fn:        Callable,
    eval_fn:         Callable,
    min_test_samples: int = 1,
) -> Dict[str, Dict]:
    """
    For each node in node_order, train on all snapshots where that node
    is NOT labelled as faulty, then test on snapshots where it IS faulty.

    Parameters
    ----------
    gnn_samples     : list of {"A", "X", "y", ...} snapshot dicts
                      y[i] == 1.0  means node i is faulty in this snapshot
    model_factory   : callable() → new untrained model instance
    node_order      : canonical list of node names (matches y vector ordering)
    train_fn        : callable(model, samples) → trains model in-place
    eval_fn         : callable(model, samples) → returns metrics dict
    min_test_samples: skip fold if fewer test samples than this

    Returns
    -------
    {node_name: {"train_size": int, "test_size": int, **metrics}}
    """
    results: Dict[str, Dict] = {}

    for node_idx, node_name in enumerate(node_order):
        # Identify snapshots where this node is the (or a) fault root
        test_mask  = [bool(s["y"][node_idx] > 0) for s in gnn_samples]
        train_mask = [not m for m in test_mask]

        train_samples = [s for s, m in zip(gnn_samples, train_mask) if m]
        test_samples  = [s for s, m in zip(gnn_samples, test_mask)  if m]

        if len(test_samples) < min_test_samples:
            log.info(
                "LOO-node '%s': only %d test samples — skipping",
                node_name, len(test_samples),
            )
            results[node_name] = {
                "skipped": True,
                "reason":  f"only {len(test_samples)} test samples",
                "train_size": len(train_samples),
                "test_size":  len(test_samples),
            }
            continue

        if not train_samples:
            log.warning("LOO-node '%s': empty training set — skipping", node_name)
            results[node_name] = {
                "skipped": True, "reason": "empty train set",
                "train_size": 0, "test_size": len(test_samples),
            }
            continue

        log.info(
            "LOO-node '%s': train=%d test=%d",
            node_name, len(train_samples), len(test_samples),
        )

        model = model_factory()
        try:
            train_fn(model, train_samples)
            m = eval_fn(model, test_samples)
        except Exception as exc:
            log.warning("LOO-node '%s' failed: %s", node_name, exc)
            m = {"error": str(exc)}

        results[node_name] = {
            "train_size": len(train_samples),
            "test_size":  len(test_samples),
            **m,
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Leave-one-fault-type-out
# ─────────────────────────────────────────────────────────────────────────────

def run_leave_one_fault_type_out(
    gnn_samples_by_scenario: Dict[str, List[Dict]],
    model_factory:   Callable,
    train_fn:        Callable,
    eval_fn:         Callable,
    min_test_samples: int = 1,
) -> Dict[str, Dict]:
    """
    For each scenario (fault type), train on all OTHER scenarios and
    evaluate on the left-out one.

    Parameters
    ----------
    gnn_samples_by_scenario : {scenario_name: [snapshot_dicts]}
    model_factory           : callable() → new untrained model
    train_fn                : callable(model, samples)
    eval_fn                 : callable(model, samples) → metrics dict
    min_test_samples        : skip fold if fewer test samples than this

    Returns
    -------
    {scenario_name: {"train_size": int, "test_size": int, **metrics}}
    """
    results: Dict[str, Dict] = {}
    all_scenarios = list(gnn_samples_by_scenario.keys())

    for left_out in all_scenarios:
        test_samples  = gnn_samples_by_scenario[left_out]
        train_samples = []
        for sc, samples in gnn_samples_by_scenario.items():
            if sc != left_out:
                train_samples.extend(samples)

        if len(test_samples) < min_test_samples:
            log.info(
                "LOO-fault '%s': only %d test samples — skipping",
                left_out, len(test_samples),
            )
            results[left_out] = {
                "skipped": True,
                "reason":  f"only {len(test_samples)} test samples",
                "train_size": len(train_samples),
                "test_size":  len(test_samples),
            }
            continue

        if not train_samples:
            log.warning("LOO-fault '%s': empty training set — skipping", left_out)
            results[left_out] = {
                "skipped": True, "reason": "empty train set",
                "train_size": 0, "test_size": len(test_samples),
            }
            continue

        log.info(
            "LOO-fault '%s': train=%d test=%d",
            left_out, len(train_samples), len(test_samples),
        )

        model = model_factory()
        try:
            train_fn(model, train_samples)
            m = eval_fn(model, test_samples)
        except Exception as exc:
            log.warning("LOO-fault '%s' failed: %s", left_out, exc)
            m = {"error": str(exc)}

        results[left_out] = {
            "train_size": len(train_samples),
            "test_size":  len(test_samples),
            **m,
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Summary helper
# ─────────────────────────────────────────────────────────────────────────────

def summarise_loo_results(loo_results: Dict[str, Dict], metric: str = "f1") -> Dict:
    """
    Compute mean ± std of a metric across all non-skipped LOO folds.

    Returns
    -------
    {"mean": float, "std": float, "min": float, "max": float,
     "n_folds": int, "per_fold": {fold_name: value}}
    """
    vals = {}
    for fold_name, m in loo_results.items():
        if m.get("skipped") or "error" in m:
            continue
        v = m.get(metric)
        if v is not None:
            vals[fold_name] = float(v)

    if not vals:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0,
                "n_folds": 0, "per_fold": {}}

    arr = np.array(list(vals.values()))
    return {
        "mean":     round(float(arr.mean()), 4),
        "std":      round(float(arr.std()),  4),
        "min":      round(float(arr.min()),  4),
        "max":      round(float(arr.max()),  4),
        "n_folds":  len(arr),
        "per_fold": vals,
    }
