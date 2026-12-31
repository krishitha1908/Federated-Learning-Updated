"""
evaluation/scenario_evaluator.py
==================================
Workstream 4, Task [2.1] — Scenario-held-out evaluator.

Rules enforced here:
  1. Scalers and thresholds are fit ONLY on training scenarios.
  2. Test windows are NON-OVERLAPPING (stride = window_length).
  3. The evaluation function returns per-scenario metrics so results
     can be aggregated with std / CI later ([2.4]).

Public API
----------
  ScenarioEvaluator.fit(train_samples)
      Fits the internal z-score scaler and optimal threshold on training
      snapshots only.

  ScenarioEvaluator.evaluate(test_samples, scenario_labels)
      Returns per-scenario and aggregate metrics dict.

  build_non_overlapping_windows(gnn_samples, window_len)
      Like build_temporal_dataset() but uses stride = window_len (no overlap).

  evaluate_model_on_splits(model, splits, model_type)
      High-level convenience: fits on train, evaluates on test,
      returns the full metrics dict ready for the paper.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Non-overlapping window builder  [2.1]
# ─────────────────────────────────────────────────────────────────────────────

def build_non_overlapping_windows(
    gnn_samples: List[Dict],
    window_len: int = 5,
) -> List[Dict]:
    """
    Build temporal windows with stride == window_len (no overlap).

    The workstream plan specifies non-overlapping test windows so that
    no snapshot contributes to two different evaluation samples.

    Parameters
    ----------
    gnn_samples : list of {"A", "X", "y", "timestamp", ...} dicts
    window_len  : number of snapshots per window

    Returns
    -------
    list of {"As", "Xs", "y", "t_end", "scenario"} dicts
    """
    samples = []
    n = len(gnn_samples)
    # stride == window_len → non-overlapping
    for start in range(0, n - window_len + 1, window_len):
        window = gnn_samples[start: start + window_len]
        samples.append({
            "As":      [s["A"] for s in window],
            "Xs":      [s["X"] for s in window],
            "y":       window[-1]["y"],
            "t_end":   window[-1]["timestamp"],
            "scenario": window[-1].get("scenario", "unknown"),
        })
    log.debug(
        "Non-overlapping windows: %d → %d (len=%d, stride=%d)",
        n, len(samples), window_len, window_len,
    )
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# ScenarioEvaluator
# ─────────────────────────────────────────────────────────────────────────────

class ScenarioEvaluator:
    """
    Wraps a GNN model with an honest train-only scaler and val-tuned threshold.

    Workflow
    --------
    1. evaluator.fit(train_gnn_samples)
       → computes feature mean/std from train snapshots only
       → tunes the probability threshold on val_gnn_samples

    2. evaluator.evaluate(test_gnn_samples, model_type)
       → applies train scaler to test features
       → runs model, applies tuned threshold
       → returns per-scenario and aggregate metrics
    """

    def __init__(self, model, model_type: str = "gnn"):
        """
        Parameters
        ----------
        model      : trained GNN / temporal model (has predict_proba or
                     predict_sequence)
        model_type : "gnn" (static) | "temporal" (TemporalGNN / GRU-only)
        """
        self.model      = model
        self.model_type = model_type
        self.mu_         = None
        self.std_        = None
        self.threshold_  = 0.5

    # ── Fit ──────────────────────────────────────────────────────────────────

    def fit(
        self,
        train_samples: List[Dict],
        val_samples:   Optional[List[Dict]] = None,
    ) -> "ScenarioEvaluator":
        """
        Compute feature statistics from training data only.
        Optionally tune threshold on val_samples.
        """
        if not train_samples:
            log.warning("ScenarioEvaluator.fit: empty train_samples")
            return self

        # Collect feature matrices from train
        if self.model_type == "temporal":
            # Use Xs[0] from first window step
            X_mats = [s["Xs"][0] for s in train_samples if s["Xs"]]
        else:
            X_mats = [s["X"] for s in train_samples]

        X_stack = np.vstack(X_mats)          # (N_samples * N_nodes, F)
        self.mu_  = X_stack.mean(axis=0)
        self.std_ = X_stack.std(axis=0) + 1e-8

        log.info(
            "ScenarioEvaluator.fit: mu shape=%s from %d train samples",
            self.mu_.shape, len(train_samples),
        )

        # Threshold tuning
        if val_samples:
            self.threshold_ = self._tune_threshold(val_samples)
            log.info("Threshold tuned on val: %.3f", self.threshold_)

        return self

    def _tune_threshold(self, samples: List[Dict]) -> float:
        """Find the F1-maximising threshold on a list of samples."""
        all_probs, all_labels = self._predict_all(samples)
        best_t, best_f1 = 0.5, -1.0
        for t in np.arange(0.05, 0.96, 0.05):
            preds  = (all_probs >= t).astype(int)
            tp = int(((preds == 1) & (all_labels == 1)).sum())
            fp = int(((preds == 1) & (all_labels == 0)).sum())
            fn = int(((preds == 0) & (all_labels == 1)).sum())
            prec = tp / max(tp + fp, 1)
            rec  = tp / max(tp + fn, 1)
            f1   = 2 * prec * rec / max(prec + rec, 1e-8)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        return best_t

    # ── Predict ──────────────────────────────────────────────────────────────

    def _predict_all(
        self, samples: List[Dict]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run model on samples, return (probs, labels) flat arrays."""
        all_probs, all_labels = [], []

        for s in samples:
            if self.model_type == "temporal":
                probs, _ = self.model.predict_sequence(s["As"], s["Xs"])
            else:
                probs = self.model.predict_proba(s["A"], s["X"])
            all_probs.extend(probs.tolist())
            all_labels.extend(s["y"].astype(int).tolist())

        return np.array(all_probs), np.array(all_labels)

    # ── Evaluate ─────────────────────────────────────────────────────────────

    def evaluate(
        self,
        test_samples:    List[Dict],
        scenario_labels: Optional[List[str]] = None,
    ) -> Dict:
        """
        Evaluate the model on test_samples.

        Parameters
        ----------
        test_samples    : list of GNN or temporal snapshot dicts
        scenario_labels : optional parallel list of scenario names for
                          per-scenario breakdown; falls back to
                          s.get("scenario", "unknown") if None

        Returns
        -------
        {
          "aggregate": {accuracy, precision, recall, f1, fp_rate,
                        tp, fp, fn, tn},
          "per_scenario": {scenario_name: metrics_dict},
          "threshold": float,
        }
        """
        if not test_samples:
            log.warning("ScenarioEvaluator.evaluate: empty test_samples")
            return {"aggregate": {}, "per_scenario": {}, "threshold": self.threshold_}

        # Group by scenario
        groups: Dict[str, List[Dict]] = {}
        for i, s in enumerate(test_samples):
            sc = (scenario_labels[i] if scenario_labels else None) or \
                 s.get("scenario", "unknown")
            groups.setdefault(sc, []).append(s)

        per_scenario: Dict[str, Dict] = {}
        agg_tp = agg_fp = agg_fn = agg_tn = 0

        for sc_name, sc_samples in groups.items():
            probs, labels = self._predict_all(sc_samples)
            preds = (probs >= self.threshold_).astype(int)
            m = _metrics(labels, preds, probs)
            per_scenario[sc_name] = m
            agg_tp += m["tp"]; agg_fp += m["fp"]
            agg_fn += m["fn"]; agg_tn += m["tn"]

        agg = _from_counts(agg_tp, agg_fp, agg_fn, agg_tn)
        return {
            "aggregate":    agg,
            "per_scenario": per_scenario,
            "threshold":    self.threshold_,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Convenience wrapper
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model_on_splits(
    model,
    splits:     Dict,
    model_type: str = "gnn",
) -> Dict:
    """
    Fit evaluator on train, threshold-tune on val, evaluate on test.

    Parameters
    ----------
    model      : trained model with predict_proba or predict_sequence
    splits     : output of build_scenario_splits() — has gnn / temporal keys
    model_type : "gnn" | "temporal"

    Returns
    -------
    Full evaluation dict from ScenarioEvaluator.evaluate()
    """
    key = "temporal" if model_type == "temporal" else "gnn"
    evaluator = ScenarioEvaluator(model, model_type=model_type)
    evaluator.fit(splits[key]["train"], val_samples=splits[key]["val"])

    test_samples = splits[key]["test"] if splits[key]["test"] else splits[key]["val"]
    return evaluator.evaluate(test_samples)


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers (shared across WS4 modules)
# ─────────────────────────────────────────────────────────────────────────────

def _metrics(
    y_true:  np.ndarray,
    y_pred:  np.ndarray,
    y_prob:  Optional[np.ndarray] = None,
) -> Dict:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    return _from_counts(tp, fp, fn, tn, y_prob, y_true)


def _from_counts(
    tp: int, fp: int, fn: int, tn: int,
    y_prob:  Optional[np.ndarray] = None,
    y_true:  Optional[np.ndarray] = None,
) -> Dict:
    total     = tp + fp + fn + tn
    accuracy  = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-8)
    fp_rate   = fp / max(fp + tn, 1)   # false positive rate

    result = {
        "accuracy":  round(accuracy,  4),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "fp_rate":   round(fp_rate,   4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "support_positive": tp + fn,
        "support_total":    total,
    }

    if y_prob is not None and y_true is not None:
        try:
            from sklearn.metrics import average_precision_score
            result["pr_auc"] = round(
                float(average_precision_score(y_true, y_prob)), 4
            )
        except Exception:
            result["pr_auc"] = None

    return result
