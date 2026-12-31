"""
evaluation/detection_metrics.py
=================================
Workstream 4, Task [2.3] — Full detection metrics.

Computes:
  • Precision, Recall, F1 per fault type (scenario)
  • Precision, Recall, F1 per network layer (optical / ip-mpls / datacentre / application)
  • False-positive rate (FPR = FP / (FP + TN))
  • Detection delay: snapshots from first faulty ground-truth window to
    first model alarm, converted to wall-clock seconds if timestamps are present
  • PR-AUC per fault type

Public API
----------
  compute_per_fault_metrics(results_by_scenario)
      → {fault_type: metrics_dict}

  compute_per_layer_metrics(gnn_samples, predictions, node_order)
      → {layer_name: metrics_dict}

  compute_detection_delay(gnn_samples, model, node_order, window_seconds)
      → {scenario: delay_windows, delay_seconds}

  full_metrics_report(gnn_splits, model, node_order)
      → complete dict ready for JSON serialisation
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# Layer → node names mapping (from topology.py NODE_LABELS)
LAYER_NODES: Dict[str, List[str]] = {
    "optical":     ["O1", "O2"],
    "ip-mpls":     ["R1", "R2"],
    "datacentre":  ["SW1"],
    "application": ["APP1"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Per-fault-type metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_per_fault_metrics(
    results_by_scenario: Dict[str, Dict],
) -> Dict[str, Dict]:
    """
    Collect precision / recall / F1 / FPR per scenario (fault type).

    Parameters
    ----------
    results_by_scenario : output of ScenarioEvaluator.evaluate()["per_scenario"]

    Returns
    -------
    {scenario_name: {precision, recall, f1, fp_rate, support_positive}}
    """
    out: Dict[str, Dict] = {}
    for sc, m in results_by_scenario.items():
        out[sc] = {
            "precision":        m.get("precision", 0.0),
            "recall":           m.get("recall",    0.0),
            "f1":               m.get("f1",        0.0),
            "fp_rate":          m.get("fp_rate",   0.0),
            "support_positive": m.get("support_positive", 0),
            "pr_auc":           m.get("pr_auc"),
        }
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Per-layer metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_per_layer_metrics(
    gnn_samples:  List[Dict],
    model,
    node_order:   List[str],
    threshold:    float = 0.5,
) -> Dict[str, Dict]:
    """
    Compute detection metrics separately for each network layer.

    For each layer, only the nodes belonging to that layer are considered.
    A node-level TP/FP/FN/TN is accumulated across all test snapshots.

    Parameters
    ----------
    gnn_samples : list of {"A", "X", "y"} static GNN dicts
    model       : trained model with predict_proba(A, X) → (N,) array
    node_order  : canonical node list
    threshold   : decision threshold

    Returns
    -------
    {layer_name: {precision, recall, f1, fp_rate, tp, fp, fn, tn}}
    """
    # Map node name → index
    node_idx = {n: i for i, n in enumerate(node_order)}

    # Accumulators per layer
    counters: Dict[str, Dict[str, int]] = {
        layer: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for layer in LAYER_NODES
    }

    for snap in gnn_samples:
        A, X, y = snap["A"], snap["X"], snap["y"]
        probs = model.predict_proba(A, X)   # (N,)
        preds = (probs >= threshold).astype(int)
        y_int = y.astype(int)

        for layer, nodes in LAYER_NODES.items():
            for node_name in nodes:
                i = node_idx.get(node_name)
                if i is None or i >= len(y_int):
                    continue
                pred = preds[i]
                true = y_int[i]
                if pred == 1 and true == 1:
                    counters[layer]["tp"] += 1
                elif pred == 1 and true == 0:
                    counters[layer]["fp"] += 1
                elif pred == 0 and true == 1:
                    counters[layer]["fn"] += 1
                else:
                    counters[layer]["tn"] += 1

    results: Dict[str, Dict] = {}
    for layer, c in counters.items():
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        prec    = tp / max(tp + fp, 1)
        rec     = tp / max(tp + fn, 1)
        f1      = 2 * prec * rec / max(prec + rec, 1e-8)
        fp_rate = fp / max(fp + tn, 1)
        results[layer] = {
            "precision": round(prec,    4),
            "recall":    round(rec,     4),
            "f1":        round(f1,      4),
            "fp_rate":   round(fp_rate, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Detection delay
# ─────────────────────────────────────────────────────────────────────────────

def compute_detection_delay(
    gnn_samples:    List[Dict],
    model,
    node_order:     List[str],
    window_seconds: float = 30.0,
    threshold:      float = 0.5,
) -> Dict:
    """
    Measure how many snapshots (and seconds) elapse between the FIRST
    ground-truth faulty snapshot and the FIRST model alarm.

    If the model never raises an alarm, delay is set to len(gnn_samples).

    Parameters
    ----------
    gnn_samples    : ordered list of {"A", "X", "y"} dicts
    model          : trained model with predict_proba
    node_order     : canonical node list
    window_seconds : duration of one snapshot window (default 30s)
    threshold      : detection probability threshold

    Returns
    -------
    {
      "first_fault_window":   int (index of first GT-faulty snapshot),
      "first_alarm_window":   int (index of first model alarm, or -1 if never),
      "delay_windows":        int,
      "delay_seconds":        float,
      "missed_detection":     bool,
    }
    """
    first_fault = -1
    first_alarm = -1

    for idx, snap in enumerate(gnn_samples):
        y = snap["y"].astype(int)

        # Ground truth: any node faulty?
        if first_fault == -1 and y.sum() > 0:
            first_fault = idx

        # Model alarm: any node predicted faulty?
        probs = model.predict_proba(snap["A"], snap["X"])
        preds = (probs >= threshold).astype(int)
        if first_alarm == -1 and preds.sum() > 0:
            first_alarm = idx

        if first_fault != -1 and first_alarm != -1:
            break

    if first_fault == -1:
        # No ground-truth fault in this scenario (normal data)
        return {
            "first_fault_window": -1,
            "first_alarm_window": first_alarm,
            "delay_windows":      0,
            "delay_seconds":      0.0,
            "missed_detection":   False,
        }

    if first_alarm == -1 or first_alarm > len(gnn_samples) - 1:
        return {
            "first_fault_window": first_fault,
            "first_alarm_window": -1,
            "delay_windows":      len(gnn_samples) - first_fault,
            "delay_seconds":      (len(gnn_samples) - first_fault) * window_seconds,
            "missed_detection":   True,
        }

    delay_w = max(0, first_alarm - first_fault)
    return {
        "first_fault_window": first_fault,
        "first_alarm_window": first_alarm,
        "delay_windows":      delay_w,
        "delay_seconds":      round(delay_w * window_seconds, 1),
        "missed_detection":   False,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Full metrics report
# ─────────────────────────────────────────────────────────────────────────────

def full_metrics_report(
    splits:         Dict,
    model,
    node_order:     List[str],
    threshold:      float = 0.5,
    window_seconds: float = 30.0,
) -> Dict:
    """
    Produce the complete metrics dict required by the workstream plan [2.3].

    Uses the TEST split.  Call after threshold has been tuned on the val split.

    Returns
    -------
    {
      "aggregate":        {precision, recall, f1, fp_rate, accuracy},
      "per_fault_type":   {scenario: metrics},
      "per_layer":        {layer: metrics},
      "detection_delays": {scenario: delay_dict},
      "threshold":        float,
    }
    """
    from evaluation.scenario_evaluator import ScenarioEvaluator, _metrics

    test_samples = splits["gnn"]["test"] if splits["gnn"]["test"] else splits["gnn"]["val"]

    # Aggregate test metrics
    all_probs, all_labels = [], []
    for snap in test_samples:
        probs = model.predict_proba(snap["A"], snap["X"])
        all_probs.extend(probs.tolist())
        all_labels.extend(snap["y"].astype(int).tolist())

    prob_arr  = np.array(all_probs)
    label_arr = np.array(all_labels)
    pred_arr  = (prob_arr >= threshold).astype(int)
    aggregate = _metrics(label_arr, pred_arr, prob_arr)

    # Per-scenario (fault-type) breakdown
    scenario_groups: Dict[str, List[Dict]] = {}
    for snap in test_samples:
        sc = snap.get("scenario", "unknown")
        scenario_groups.setdefault(sc, []).append(snap)

    per_fault: Dict[str, Dict] = {}
    for sc, snaps in scenario_groups.items():
        p, l = [], []
        for snap in snaps:
            pr = model.predict_proba(snap["A"], snap["X"])
            p.extend(pr.tolist())
            l.extend(snap["y"].astype(int).tolist())
        pa = np.array(p); la = np.array(l)
        pred_a = (pa >= threshold).astype(int)
        per_fault[sc] = _metrics(la, pred_a, pa)

    # Per-layer metrics
    per_layer = compute_per_layer_metrics(test_samples, model, node_order, threshold)

    # Detection delay per scenario
    delays: Dict[str, Dict] = {}
    for sc, snaps in scenario_groups.items():
        delays[sc] = compute_detection_delay(
            snaps, model, node_order, window_seconds, threshold
        )

    return {
        "aggregate":        aggregate,
        "per_fault_type":   per_fault,
        "per_layer":        per_layer,
        "detection_delays": delays,
        "threshold":        threshold,
    }
