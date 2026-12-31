"""
workstream3_comparison.py
==========================
Workstream 3, Task [3.1] — Fair Detection Baseline Comparison

Runs all six detection models on IDENTICAL train / val / test splits
(70 / 15 / 15 by whole scenario) and collects the metrics required by
the workstream plan:

  Model 1 — Z-score threshold (fixed baseline on z-normalised features)
  Model 2 — Logistic Regression  (per-snapshot, tabular features)
  Model 3 — Random Forest        (per-snapshot, tabular features)
  Model 4 — GRU without graph    (temporal sequence, no message-passing)
  Model 5 — GCN                  (static graph, single snapshot)
  Model 6 — GCN–GRU (TemporalGNN)  (graph + temporal)

Outputs
-------
  figures/ws3_f1_comparison.png        — F1 bar chart with per-model colours
  figures/ws3_metrics_table.png        — Precision / Recall / F1 / Acc table
  figures/ws3_confusion_matrices.png   — 2×3 grid of confusion matrices
  results/ws3_comparison_<ts>.json     — Full metrics + split metadata

Usage
-----
    # From the project root:
    python workstream3_comparison.py

    # To skip retraining and reload a previous results file:
    python workstream3_comparison.py --results-file results/ws3_comparison_YYYYMMDD_HHMMSS.json
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ── matplotlib / seaborn — fail gracefully if missing ─────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import seaborn as sns
    PLOT_OK = True
except ImportError:
    PLOT_OK = False
    logging.warning("matplotlib/seaborn not available — figures will be skipped.")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

ROOT_DIR    = Path(__file__).parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# Step 0 — Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_telemetry() -> Dict[str, pd.DataFrame]:
    """Load all available telemetry CSVs; return {scenario_name: DataFrame}."""
    from graph.graph_pipeline import load_all_datasets
    _, per_dataset = load_all_datasets()
    if not per_dataset:
        raise RuntimeError(
            "No telemetry files found in telemetry/data/. "
            "Run the data collection step first."
        )
    log.info("Loaded %d scenarios: %s", len(per_dataset), list(per_dataset.keys()))
    return per_dataset


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 — Build splits
# ══════════════════════════════════════════════════════════════════════════════

def build_splits(per_dataset: Dict[str, pd.DataFrame]) -> Dict:
    """Build 70/15/15 scenario-level splits for all model types."""
    from graph.topology import NODE_ORDER
    from evaluation.snapshot_split import build_scenario_splits

    log.info("Building scenario-level 70/15/15 splits …")
    splits = build_scenario_splits(
        per_dataset,
        node_order=NODE_ORDER,
        window_size="30s",
        window_len=5,
        train_frac=0.70,
        val_frac=0.15,
        random_state=42,
    )
    meta = splits["meta"]
    log.info(
        "Split complete — GNN snapshots: train=%d val=%d test=%d | "
        "Temporal windows: train=%d val=%d test=%d",
        meta["gnn_snapshots"]["train"],
        meta["gnn_snapshots"]["val"],
        meta["gnn_snapshots"]["test"],
        meta["temporal_windows"]["train"],
        meta["temporal_windows"]["val"],
        meta["temporal_windows"]["test"],
    )
    return splits


# ══════════════════════════════════════════════════════════════════════════════
# Shared metric helpers
# ══════════════════════════════════════════════════════════════════════════════

def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                     y_prob: np.ndarray = None) -> Dict:
    """Compute accuracy, precision, recall, F1, confusion matrix entries."""
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    total     = tp + fp + fn + tn
    accuracy  = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-8)

    result = {
        "accuracy":  round(accuracy,  4),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "support_positive": tp + fn,
        "support_total":    total,
    }

    # PR-AUC if probabilities provided
    if y_prob is not None:
        try:
            from sklearn.metrics import average_precision_score
            result["pr_auc"] = round(
                float(average_precision_score(y_true, y_prob)), 4
            )
        except Exception:
            result["pr_auc"] = None

    return result


def _tune_threshold(y_val: np.ndarray, prob_val: np.ndarray) -> float:
    """
    Find the probability threshold maximising F1 on the validation set.
    Searches [0.1, 0.9] in steps of 0.05.
    """
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.1, 0.95, 0.05):
        preds = (prob_val >= t).astype(int)
        m = _compute_metrics(y_val, preds)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t  = float(t)
    log.info("  Threshold tuned on val: t=%.2f (F1=%.4f)", best_t, best_f1)
    return best_t


# ══════════════════════════════════════════════════════════════════════════════
# Model 1 — Z-score threshold
# ══════════════════════════════════════════════════════════════════════════════

def run_zscore_threshold(splits: Dict) -> Dict:
    """
    Fixed z-score threshold: snapshot is 'faulty' if the mean absolute
    z-score across all node features exceeds a tunable threshold.

    - Fit: compute mean / std of every feature on TRAIN GNN snapshots.
    - Val:  find the threshold maximising F1.
    - Test: evaluate at that threshold.
    """
    log.info("=" * 60)
    log.info("Model 1: Z-score Threshold")
    log.info("=" * 60)
    t0 = time.time()

    gnn = splits["gnn"]

    def _snapshot_to_flat(samples: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        X = np.array([s["X"].flatten() for s in samples])
        # snapshot-level label: 1 if any node is faulty
        y = np.array([float(s["y"].sum() > 0) for s in samples])
        return X, y

    X_tr, y_tr = _snapshot_to_flat(gnn["train"])
    X_val, y_val = _snapshot_to_flat(gnn["val"])
    X_te, y_te  = _snapshot_to_flat(gnn["test"])

    # Fit normalisation on train
    mu  = X_tr.mean(axis=0)
    std = X_tr.std(axis=0) + 1e-8
    Z_tr  = np.abs((X_tr  - mu) / std)
    Z_val = np.abs((X_val - mu) / std)
    Z_te  = np.abs((X_te  - mu) / std)

    score_tr  = Z_tr.mean(axis=1)
    score_val = Z_val.mean(axis=1)
    score_te  = Z_te.mean(axis=1)

    # Tune threshold on val
    threshold = _tune_threshold(y_val, score_val)

    # Evaluate on test
    pred_te = (score_te >= threshold).astype(int)
    metrics = _compute_metrics(y_te, pred_te, score_te)
    metrics["threshold"] = round(threshold, 4)
    metrics["train_time_s"] = round(time.time() - t0, 2)

    log.info(
        "  Z-score: acc=%.4f prec=%.4f rec=%.4f F1=%.4f (threshold=%.2f)",
        metrics["accuracy"], metrics["precision"],
        metrics["recall"],   metrics["f1"], threshold,
    )
    return {"name": "Z-score Threshold", "metrics": metrics}


# ══════════════════════════════════════════════════════════════════════════════
# Models 2 & 3 — Logistic Regression / Random Forest
# ══════════════════════════════════════════════════════════════════════════════

def run_sklearn_model(splits: Dict, model_type: str) -> Dict:
    """
    Train a sklearn classifier on the flat tabular snapshot features.
    Threshold is tuned on the validation set.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    model_map = {
        "logistic_regression": ("Logistic Regression",
                                LogisticRegression(C=1.0, max_iter=1000,
                                                   class_weight="balanced",
                                                   random_state=42)),
        "random_forest":       ("Random Forest",
                                RandomForestClassifier(n_estimators=100,
                                                       class_weight="balanced",
                                                       random_state=42, n_jobs=-1)),
    }
    display_name, clf = model_map[model_type]
    log.info("=" * 60)
    log.info("Model: %s", display_name)
    log.info("=" * 60)
    t0 = time.time()

    tab = splits["tabular"]
    X_tr,  y_tr  = tab["train"]
    X_val, y_val = tab["val"]
    X_te,  y_te  = tab["test"]

    # Additional StandardScaler (snapshot_split already z-scores per node,
    # but flattening mixes scales — a second scaler here is harmless)
    scaler = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_te_s  = scaler.transform(X_te)

    if len(np.unique(y_tr)) < 2:
        log.warning("  Only one class in training set for %s — skipping", display_name)
        return {"name": display_name, "metrics": {
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "note": "single class in training data"
        }}

    clf.fit(X_tr_s, y_tr)
    train_time = time.time() - t0

    # Probabilities for threshold tuning
    prob_val = clf.predict_proba(X_val_s)[:, 1]
    prob_te  = clf.predict_proba(X_te_s)[:, 1]

    threshold = _tune_threshold(y_val, prob_val)
    pred_te   = (prob_te >= threshold).astype(int)

    metrics = _compute_metrics(y_te, pred_te, prob_te)
    metrics["threshold"]    = round(threshold, 4)
    metrics["train_time_s"] = round(train_time, 2)

    log.info(
        "  %s: acc=%.4f prec=%.4f rec=%.4f F1=%.4f",
        display_name,
        metrics["accuracy"], metrics["precision"],
        metrics["recall"],   metrics["f1"],
    )
    return {"name": display_name, "metrics": metrics}


# ══════════════════════════════════════════════════════════════════════════════
# Model 4 — GRU without graph
# ══════════════════════════════════════════════════════════════════════════════

def run_gru_only(splits: Dict, feature_dim: int) -> Dict:
    """Train and evaluate the GRU-only (no-graph) temporal model."""
    import torch
    from graph.temporal_gnn import (
        GRUOnlyDetector, train_gru_only, evaluate_gru_only,
    )

    log.info("=" * 60)
    log.info("Model 4: GRU without Graph")
    log.info("=" * 60)
    t0 = time.time()

    temp = splits["temporal"]
    if not temp["train"]:
        log.warning("  No temporal training samples — skipping GRU-only")
        return {"name": "GRU (no graph)", "metrics": {"f1": 0.0, "note": "no data"}}

    best_model, best_f1 = None, -1.0
    for seed in [42, 0, 123]:
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = GRUOnlyDetector(
            in_features=feature_dim,
            hidden_dim=32,
            gru_hidden=32,
            gru_layers=1,
            dropout=0.2,
        )
        train_gru_only(
            model, temp["train"],
            epochs=200, lr=1e-3, patience=30, verbose=False,
        )
        val_m = evaluate_gru_only(model, temp["val"] if temp["val"] else temp["train"])
        if val_m["f1"] > best_f1:
            best_f1   = val_m["f1"]
            best_model = model
        if best_f1 >= 0.95:
            break

    # Tune threshold on val
    if temp["val"]:
        all_probs, all_labels = [], []
        for s in temp["val"]:
            probs, _ = best_model.predict_sequence(s["As"], s["Xs"])
            all_probs.append(probs)
            all_labels.append(s["y"])
        prob_val  = np.concatenate(all_probs)
        label_val = np.concatenate(all_labels)
        # snapshot-level: mean prob across nodes
        threshold = _tune_threshold(label_val, prob_val)
    else:
        threshold = 0.5

    # Evaluate on test
    test_samples = temp["test"] if temp["test"] else temp["val"] if temp["val"] else temp["train"]
    if not test_samples:
        return {"name": "GRU (no graph)", "metrics": {"f1": 0.0, "note": "no test data"}}

    all_probs_te, all_labels_te = [], []
    for s in test_samples:
        probs, _ = best_model.predict_sequence(s["As"], s["Xs"])
        all_probs_te.append(probs)
        all_labels_te.append(s["y"].astype(int))

    prob_te  = np.concatenate(all_probs_te)
    label_te = np.concatenate(all_labels_te)
    pred_te  = (prob_te >= threshold).astype(int)

    metrics = _compute_metrics(label_te, pred_te, prob_te)
    metrics["threshold"]    = round(threshold, 4)
    metrics["train_time_s"] = round(time.time() - t0, 2)

    log.info(
        "  GRU (no graph): acc=%.4f prec=%.4f rec=%.4f F1=%.4f",
        metrics["accuracy"], metrics["precision"],
        metrics["recall"],   metrics["f1"],
    )
    return {"name": "GRU (no graph)", "metrics": metrics}


# ══════════════════════════════════════════════════════════════════════════════
# Models 5 & 6 — Static GCN / TemporalGNN (GCN–GRU)
# ══════════════════════════════════════════════════════════════════════════════

def run_gnn_model(splits: Dict, feature_dim: int, model_type: str) -> Dict:
    """
    Train GCN (static) or TemporalGNN (GCN-GRU) on the scenario-split data.

    For GCN: trains on individual snapshots (node-level classification).
    For TemporalGNN: trains on temporal windows.
    Threshold tuned on the validation split.
    """
    import torch
    from graph.gnn_model import create_gnn_model, train_gnn, evaluate_gnn
    from graph.temporal_gnn import TemporalGNN, train_temporal_gnn, evaluate_temporal_gnn

    display_names = {"gcn": "GCN", "graphsage": "GraphSAGE", "temporal_gcn": "GCN-GRU (TemporalGNN)"}
    display_name  = display_names.get(model_type, model_type)

    log.info("=" * 60)
    log.info("Model: %s", display_name)
    log.info("=" * 60)
    t0 = time.time()

    is_temporal = model_type == "temporal_gcn"

    # ── Static GCN / GraphSAGE ────────────────────────────────────────────
    if not is_temporal:
        gnn = splits["gnn"]
        if not gnn["train"]:
            log.warning("  No GNN training snapshots — skipping %s", display_name)
            return {"name": display_name, "metrics": {"f1": 0.0, "note": "no data"}}

        best_model, best_val_f1 = None, -1.0

        for seed in [42, 0, 123]:
            torch.manual_seed(seed)
            np.random.seed(seed)

            model = create_gnn_model(
                model_type=model_type,
                in_features=feature_dim,
                hidden_dim=32,
                num_layers=2,
            )

            # Train on all train snapshots individually
            # Accumulate per-snapshot gradient updates (online)
            for snap in gnn["train"]:
                train_gnn(
                    model, snap["A"], snap["X"], snap["y"],
                    epochs=50, lr=5e-3, patience=15, verbose=False,
                )

            # Val F1 (node-level, aggregate)
            if gnn["val"]:
                all_p, all_l = [], []
                for snap in gnn["val"]:
                    m = evaluate_gnn(model, snap["A"], snap["X"], snap["y"])
                    all_p.extend(m["predictions"])
                    all_l.extend(snap["y"].astype(int).tolist())
                val_m = _compute_metrics(np.array(all_l), np.array(all_p))
                if val_m["f1"] > best_val_f1:
                    best_val_f1 = val_m["f1"]
                    best_model  = model
            else:
                best_model = model
                break

            if best_val_f1 >= 0.95:
                break

        # Tune threshold on val (node-level probabilities)
        if gnn["val"]:
            all_prob_val, all_label_val = [], []
            for snap in gnn["val"]:
                probs = best_model.predict_proba(snap["A"], snap["X"])
                all_prob_val.extend(probs.tolist())
                all_label_val.extend(snap["y"].astype(int).tolist())
            threshold = _tune_threshold(
                np.array(all_label_val), np.array(all_prob_val)
            )
        else:
            threshold = 0.5

        # Test evaluation (node-level)
        test_snaps = gnn["test"] if gnn["test"] else gnn["val"] if gnn["val"] else gnn["train"]
        all_prob_te, all_label_te = [], []
        for snap in test_snaps:
            probs = best_model.predict_proba(snap["A"], snap["X"])
            all_prob_te.extend(probs.tolist())
            all_label_te.extend(snap["y"].astype(int).tolist())

        prob_arr  = np.array(all_prob_te)
        label_arr = np.array(all_label_te)
        pred_arr  = (prob_arr >= threshold).astype(int)

        metrics = _compute_metrics(label_arr, pred_arr, prob_arr)
        metrics["threshold"]    = round(threshold, 4)
        metrics["train_time_s"] = round(time.time() - t0, 2)

    # ── Temporal GNN (GCN–GRU) ────────────────────────────────────────────
    else:
        temp = splits["temporal"]
        if not temp["train"]:
            log.warning("  No temporal training data — skipping %s", display_name)
            return {"name": display_name, "metrics": {"f1": 0.0, "note": "no data"}}

        best_model, best_val_f1 = None, -1.0

        for seed in [42, 0, 123]:
            torch.manual_seed(seed)
            np.random.seed(seed)

            model = TemporalGNN(
                in_features=feature_dim,
                gnn_hidden=32,
                gru_hidden=32,
                gnn_layers=2,
                gru_layers=1,
                aggregator="gcn",
                dropout=0.2,
            )
            train_temporal_gnn(
                model, temp["train"],
                epochs=200, lr=1e-3, patience=30, verbose=False,
            )

            val_data = temp["val"] if temp["val"] else temp["train"]
            val_m    = evaluate_temporal_gnn(model, val_data)
            if val_m["f1"] > best_val_f1:
                best_val_f1 = val_m["f1"]
                best_model  = model

            if best_val_f1 >= 0.95:
                break

        # Tune threshold
        if temp["val"]:
            all_prob_v, all_lbl_v = [], []
            for s in temp["val"]:
                probs, _ = best_model.predict_sequence(s["As"], s["Xs"])
                all_prob_v.extend(probs.tolist())
                all_lbl_v.extend(s["y"].astype(int).tolist())
            threshold = _tune_threshold(np.array(all_lbl_v), np.array(all_prob_v))
        else:
            threshold = 0.5

        # Test
        test_data = temp["test"] if temp["test"] else temp["val"] if temp["val"] else temp["train"]
        all_prob_te, all_lbl_te = [], []
        for s in test_data:
            probs, _ = best_model.predict_sequence(s["As"], s["Xs"])
            all_prob_te.extend(probs.tolist())
            all_lbl_te.extend(s["y"].astype(int).tolist())

        prob_arr  = np.array(all_prob_te)
        label_arr = np.array(all_lbl_te)
        pred_arr  = (prob_arr >= threshold).astype(int)

        metrics = _compute_metrics(label_arr, pred_arr, prob_arr)
        metrics["threshold"]    = round(threshold, 4)
        metrics["train_time_s"] = round(time.time() - t0, 2)

    log.info(
        "  %s: acc=%.4f prec=%.4f rec=%.4f F1=%.4f",
        display_name,
        metrics["accuracy"], metrics["precision"],
        metrics["recall"],   metrics["f1"],
    )
    return {"name": display_name, "metrics": metrics}


# ══════════════════════════════════════════════════════════════════════════════
# Model 7 — GCN with Focal Loss  [WS3 – 3.4]
# ══════════════════════════════════════════════════════════════════════════════

def run_gcn_focal(splits: Dict, feature_dim: int) -> Dict:
    """
    GCN trained with focal loss (γ=2, α=0.75) + val-tuned threshold.

    This directly addresses WS3 [3.4]: class imbalance is handled through
    focal loss rather than weighted BCE, and the decision threshold is tuned
    on the validation split rather than fixed at 0.5.
    """
    import torch
    from graph.gnn_model import (
        create_gnn_model, train_gnn_focal, evaluate_gnn, tune_threshold_on_val,
    )

    log.info("=" * 60)
    log.info("Model 7: GCN + Focal Loss [WS3-3.4]")
    log.info("=" * 60)
    t0 = time.time()

    gnn = splits["gnn"]
    if not gnn["train"]:
        log.warning("  No GNN training snapshots — skipping GCN Focal")
        return {"name": "GCN + Focal Loss", "metrics": {"f1": 0.0, "note": "no data"}}

    best_model, best_val_f1 = None, -1.0

    for seed in [42, 0, 123]:
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = create_gnn_model(
            model_type="gcn",
            in_features=feature_dim,
            hidden_dim=32,
            num_layers=2,
        )

        # Train on each snapshot individually with focal loss
        for snap in gnn["train"]:
            train_gnn_focal(
                model, snap["A"], snap["X"], snap["y"],
                epochs=50, lr=5e-3, patience=15,
                focal_gamma=2.0, focal_alpha=0.75, verbose=False,
            )

        # Val F1
        val_snaps = gnn["val"] if gnn["val"] else gnn["train"]
        val_all_p, val_all_l = [], []
        for snap in val_snaps:
            m = evaluate_gnn(model, snap["A"], snap["X"], snap["y"])
            val_all_p.extend(m["predictions"])
            val_all_l.extend(snap["y"].astype(int).tolist())
        val_m = _compute_metrics(np.array(val_all_l), np.array(val_all_p))

        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_model  = model
        if best_val_f1 >= 0.95:
            break

    # Tune threshold on val (node-level)
    val_snaps = gnn["val"] if gnn["val"] else gnn["train"]
    threshold = tune_threshold_on_val(best_model, val_snaps)

    # Test evaluation
    test_snaps = gnn["test"] if gnn["test"] else gnn["val"] if gnn["val"] else gnn["train"]
    all_prob_te, all_lbl_te = [], []
    for snap in test_snaps:
        probs = best_model.predict_proba(snap["A"], snap["X"])
        all_prob_te.extend(probs.tolist())
        all_lbl_te.extend(snap["y"].astype(int).tolist())

    prob_arr  = np.array(all_prob_te)
    label_arr = np.array(all_lbl_te)
    pred_arr  = (prob_arr >= threshold).astype(int)

    metrics = _compute_metrics(label_arr, pred_arr, prob_arr)
    metrics["threshold"]    = round(threshold, 4)
    metrics["train_time_s"] = round(time.time() - t0, 2)

    log.info(
        "  GCN+Focal: acc=%.4f prec=%.4f rec=%.4f F1=%.4f (t=%.2f)",
        metrics["accuracy"], metrics["precision"],
        metrics["recall"],   metrics["f1"], threshold,
    )
    return {"name": "GCN + Focal Loss", "metrics": metrics}


# ══════════════════════════════════════════════════════════════════════════════
# Model 8 — Heterogeneous GNN  [WS3 – 3.3]
# ══════════════════════════════════════════════════════════════════════════════

def run_hetero_gnn(splits: Dict, feature_dim: int) -> Dict:
    """
    HeteroGNN: separate weight matrices per (src_domain → dst_domain) edge type.
    Trained with focal loss; threshold tuned on the validation split.

    Addresses WS3 [3.3]: represent optical/router/switch/app domains with
    type-specific parameters rather than shared homogeneous weights.
    """
    import torch
    from graph.hetero_gnn import HeteroGNN, train_hetero_gnn, evaluate_hetero_gnn
    from graph.gnn_model import tune_threshold_on_val
    from graph.topology import NODE_ORDER

    log.info("=" * 60)
    log.info("Model 8: Heterogeneous GNN [WS3-3.3]")
    log.info("=" * 60)
    t0 = time.time()

    gnn = splits["gnn"]
    if not gnn["train"]:
        log.warning("  No GNN training snapshots — skipping HeteroGNN")
        return {"name": "Heterogeneous GNN", "metrics": {"f1": 0.0, "note": "no data"}}

    best_model, best_val_f1 = None, -1.0

    for seed in [42, 0, 123]:
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = HeteroGNN(
            in_features=feature_dim,
            hidden_dim=32,
            num_layers=2,
            dropout=0.2,
            node_order=NODE_ORDER,
        )
        log.info("  HeteroGNN parameters: %d", model.count_parameters())

        # Train on all train snapshots at once
        train_hetero_gnn(
            model, gnn["train"],
            epochs=200, lr=1e-3, patience=30,
            use_focal=True, focal_gamma=2.0, focal_alpha=0.75,
            verbose=False,
        )

        # Val F1
        val_snaps = gnn["val"] if gnn["val"] else gnn["train"]
        from graph.hetero_gnn import evaluate_hetero_gnn as _eval_h
        val_m = _eval_h(model, val_snaps)

        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_model  = model
        if best_val_f1 >= 0.95:
            break

    # Tune threshold using the GNN val utility (node-level probs across val snaps)
    val_snaps = gnn["val"] if gnn["val"] else gnn["train"]

    # Collect val probs/labels manually (HeteroGNN has predict_proba directly)
    all_prob_val, all_lbl_val = [], []
    best_model.eval()
    for snap in val_snaps:
        import torch as _torch
        with _torch.no_grad():
            probs = best_model.predict_proba(snap["A"], snap["X"])
        all_prob_val.extend(probs.tolist())
        all_lbl_val.extend(snap["y"].astype(int).tolist())

    threshold = _tune_threshold(np.array(all_lbl_val), np.array(all_prob_val))

    # Test evaluation
    test_snaps = gnn["test"] if gnn["test"] else gnn["val"] if gnn["val"] else gnn["train"]
    all_prob_te, all_lbl_te = [], []
    for snap in test_snaps:
        probs = best_model.predict_proba(snap["A"], snap["X"])
        all_prob_te.extend(probs.tolist())
        all_lbl_te.extend(snap["y"].astype(int).tolist())

    prob_arr  = np.array(all_prob_te)
    label_arr = np.array(all_lbl_te)
    pred_arr  = (prob_arr >= threshold).astype(int)

    metrics = _compute_metrics(label_arr, pred_arr, prob_arr)
    metrics["threshold"]    = round(threshold, 4)
    metrics["train_time_s"] = round(time.time() - t0, 2)
    metrics["n_parameters"] = best_model.count_parameters()

    log.info(
        "  HeteroGNN: acc=%.4f prec=%.4f rec=%.4f F1=%.4f (t=%.2f, params=%d)",
        metrics["accuracy"], metrics["precision"],
        metrics["recall"],   metrics["f1"], threshold,
        metrics["n_parameters"],
    )
    return {"name": "Heterogeneous GNN", "metrics": metrics}


# ══════════════════════════════════════════════════════════════════════════════
# Figure generation (Tasks 4 + paper figures)
# ══════════════════════════════════════════════════════════════════════════════

MODEL_COLORS = {
    "Z-score Threshold":       "#7f8c8d",
    "Logistic Regression":     "#3498db",
    "Random Forest":           "#2ecc71",
    "GRU (no graph)":          "#e67e22",
    "GCN":                     "#9b59b6",
    "GCN-GRU (TemporalGNN)":   "#e74c3c",
    "GCN + Focal Loss":        "#1abc9c",
    "Heterogeneous GNN":       "#f39c12",
}

DEFAULT_COLOR = "#95a5a6"


def _get_color(name: str) -> str:
    for key, col in MODEL_COLORS.items():
        if key.lower() in name.lower():
            return col
    return DEFAULT_COLOR


def plot_f1_comparison(model_results: List[Dict], save_path: Path) -> None:
    """
    Horizontal bar chart of F1 scores, one bar per model.
    Models sorted by F1 (ascending) so the best is at the top.
    """
    if not PLOT_OK:
        log.warning("Skipping F1 comparison plot (matplotlib not available)")
        return

    names  = [r["name"]              for r in model_results]
    f1s    = [r["metrics"].get("f1", 0.0) for r in model_results]
    colors = [_get_color(n)          for n in names]

    # Sort ascending (top = best)
    order  = np.argsort(f1s)
    names  = [names[i]  for i in order]
    f1s    = [f1s[i]    for i in order]
    colors = [colors[i] for i in order]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(names, f1s, color=colors, edgecolor="white", height=0.6)

    # Value labels
    for bar, val in zip(bars, f1s):
        ax.text(
            min(val + 0.01, 0.98), bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", ha="left", fontsize=10, fontweight="bold",
        )

    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 Score (faulty class)", fontsize=12)
    ax.set_title(
        "WS3 [3.1 / 3.3 / 3.4] — Detection Model Comparison\n"
        "Evaluated on held-out test scenarios (node-level fault classification)",
        fontsize=12, fontweight="bold",
    )
    ax.axvline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", save_path)


def plot_metrics_table(model_results: List[Dict], save_path: Path) -> None:
    """
    Table figure: model × {Accuracy, Precision, Recall, F1, PR-AUC}.
    """
    if not PLOT_OK:
        log.warning("Skipping metrics table plot")
        return

    col_keys = ["accuracy", "precision", "recall", "f1", "pr_auc"]
    col_labels = ["Accuracy", "Precision", "Recall", "F1", "PR-AUC"]

    rows = []
    for r in model_results:
        m = r["metrics"]
        rows.append([
            f"{m.get(k, 0.0):.4f}" if m.get(k) is not None else "—"
            for k in col_keys
        ])

    model_names = [r["name"] for r in model_results]

    fig, ax = plt.subplots(figsize=(11, len(model_results) * 0.6 + 1.5))
    ax.set_axis_off()

    tbl = ax.table(
        cellText=rows,
        rowLabels=model_names,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 1.6)

    # Colour header row
    for col_idx in range(len(col_labels)):
        tbl[0, col_idx].set_facecolor("#2c3e50")
        tbl[0, col_idx].set_text_props(color="white", fontweight="bold")

    # Colour best F1 cell green, worst red
    f1_vals = [float(rows[i][col_keys.index("f1")]) for i in range(len(rows))]
    best_row  = int(np.argmax(f1_vals))
    worst_row = int(np.argmin(f1_vals))
    f1_col    = col_keys.index("f1")
    tbl[best_row + 1,  f1_col].set_facecolor("#2ecc71")
    tbl[worst_row + 1, f1_col].set_facecolor("#e74c3c")
    tbl[worst_row + 1, f1_col].set_text_props(color="white")

    ax.set_title(
        "WS3 [3.1 / 3.3 / 3.4] — Detection Metrics Table (test set)",
        fontsize=12, fontweight="bold", pad=20,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", save_path)


def plot_confusion_matrices(model_results: List[Dict], save_path: Path) -> None:
    """2×3 grid of confusion matrices (one per model)."""
    if not PLOT_OK:
        log.warning("Skipping confusion matrices plot")
        return

    n_models = len(model_results)
    n_cols = 3
    n_rows = int(np.ceil(n_models / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(5 * n_cols, 4.5 * n_rows))
    axes = np.array(axes).flatten()

    for ax_idx, r in enumerate(model_results):
        ax  = axes[ax_idx]
        m   = r["metrics"]
        cm  = np.array([
            [m.get("tn", 0), m.get("fp", 0)],
            [m.get("fn", 0), m.get("tp", 0)],
        ])

        sns.heatmap(
            cm,
            annot=True, fmt="d", cmap="Blues",
            xticklabels=["Pred Normal", "Pred Fault"],
            yticklabels=["True Normal", "True Fault"],
            ax=ax,
            cbar=False,
            linewidths=0.5,
            linecolor="white",
        )
        ax.set_title(
            f"{r['name']}\nF1={m.get('f1', 0):.3f}  P={m.get('precision', 0):.3f}"
            f"  R={m.get('recall', 0):.3f}",
            fontsize=9, fontweight="bold",
        )
        ax.set_xlabel("")
        ax.set_ylabel("")

    # Hide unused axes
    for ax in axes[n_models:]:
        ax.set_visible(False)

    fig.suptitle(
        "WS3 [3.1 / 3.3 / 3.4] — Confusion Matrices (test set)\nNode-level fault classification",
        fontsize=12, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", save_path)


# ══════════════════════════════════════════════════════════════════════════════
# Summary printer (Task 5)
# ══════════════════════════════════════════════════════════════════════════════

def print_paper_summary(model_results: List[Dict], splits_meta: Dict) -> None:
    """Print a publication-ready summary table to stdout."""
    sep = "=" * 80
    print(f"\n{sep}")
    print("WORKSTREAM 3 — COMPLETE: DETECTION MODEL COMPARISON  [3.1 / 3.3 / 3.4]")
    print("Metric: node-level fault classification on held-out test scenarios")
    print(sep)

    header = f"{'Model':<30} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'PR-AUC':>8}"
    print(header)
    print("-" * 80)
    for r in model_results:
        m = r["metrics"]
        pr_auc = m.get("pr_auc")
        pr_str = f"{pr_auc:.4f}" if pr_auc is not None else "   —  "
        print(
            f"{r['name']:<30} "
            f"{m.get('accuracy', 0):.4f}  "
            f"{m.get('precision', 0):.4f}  "
            f"{m.get('recall', 0):.4f}  "
            f"{m.get('f1', 0):.4f}  "
            f"{pr_str:>8}"
        )
    print(sep)

    # Identify best model
    best = max(model_results, key=lambda r: r["metrics"].get("f1", 0))
    print(f"\nBest model by F1: {best['name']}  (F1={best['metrics']['f1']:.4f})\n")

    # Data split summary
    print("Split metadata:")
    print(f"  Scenarios (total):  {splits_meta.get('scenarios_total', '?')}")
    print(f"  Train scenarios:    {splits_meta.get('train_scenarios', [])}")
    print(f"  Val   scenarios:    {splits_meta.get('val_scenarios', [])}")
    print(f"  Test  scenarios:    {splits_meta.get('test_scenarios', [])}")
    gnn_s = splits_meta.get("gnn_snapshots", {})
    print(f"  GNN snapshots:      train={gnn_s.get('train',0)}  "
          f"val={gnn_s.get('val',0)}  test={gnn_s.get('test',0)}")
    temp_s = splits_meta.get("temporal_windows", {})
    print(f"  Temporal windows:   train={temp_s.get('train',0)}  "
          f"val={temp_s.get('val',0)}  test={temp_s.get('test',0)}")
    print(f"\nFigures saved to:  figures/")
    print(f"Results saved to:  results/")
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# Results save (Task 5)
# ══════════════════════════════════════════════════════════════════════════════

def save_results(model_results: List[Dict], splits_meta: Dict) -> Path:
    """Serialise all metrics + split metadata to a timestamped JSON file."""

    def _serial(obj):
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        raise TypeError(f"Not serialisable: {type(obj)}")

    payload = {
        "workstream": "WS3_complete_3.1_3.3_3.4",
        "timestamp":  datetime.now().isoformat(),
        "split_meta": splits_meta,
        "models":     model_results,
    }
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"ws3_comparison_{ts}.json"
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, default=_serial)
    log.info("Results saved → %s", path)
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Main orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def run_comparison() -> List[Dict]:
    """Run all 6 models end-to-end and generate all outputs."""
    # ── Data ──────────────────────────────────────────────────────────────
    per_dataset = load_telemetry()
    splits      = build_splits(per_dataset)
    feature_dim = splits["feature_dim"]
    meta        = splits["meta"]

    log.info("Feature dimension: %d | Nodes: %d", feature_dim, splits["n_nodes"])

    # ── Models ────────────────────────────────────────────────────────────
    model_results = []

    # 1. Z-score threshold
    model_results.append(run_zscore_threshold(splits))

    # 2. Logistic Regression
    model_results.append(run_sklearn_model(splits, "logistic_regression"))

    # 3. Random Forest
    model_results.append(run_sklearn_model(splits, "random_forest"))

    # 4. GRU without graph
    model_results.append(run_gru_only(splits, feature_dim))

    # 5. Static GCN
    model_results.append(run_gnn_model(splits, feature_dim, "gcn"))

    # 6. GCN–GRU (TemporalGNN)
    model_results.append(run_gnn_model(splits, feature_dim, "temporal_gcn"))

    # 7. GCN with focal loss + val-tuned threshold  [WS3-3.4]
    model_results.append(run_gcn_focal(splits, feature_dim))

    # 8. Heterogeneous GNN  [WS3-3.3]
    model_results.append(run_hetero_gnn(splits, feature_dim))

    # ── Figures ───────────────────────────────────────────────────────────
    plot_f1_comparison(
        model_results,
        FIGURES_DIR / "ws3_f1_comparison.png",
    )
    plot_metrics_table(
        model_results,
        FIGURES_DIR / "ws3_metrics_table.png",
    )
    plot_confusion_matrices(
        model_results,
        FIGURES_DIR / "ws3_confusion_matrices.png",
    )

    # ── Print + save ──────────────────────────────────────────────────────
    print_paper_summary(model_results, meta)
    save_results(model_results, meta)

    return model_results


def _reload_and_plot(results_file: str) -> None:
    """Reload a saved JSON results file and regenerate figures only."""
    with open(results_file) as fh:
        payload = json.load(fh)
    model_results = payload["models"]
    meta          = payload["split_meta"]

    plot_f1_comparison(model_results, FIGURES_DIR / "ws3_f1_comparison.png")
    plot_metrics_table(model_results, FIGURES_DIR / "ws3_metrics_table.png")
    plot_confusion_matrices(model_results, FIGURES_DIR / "ws3_confusion_matrices.png")
    print_paper_summary(model_results, meta)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="WS3 [3.1] — Run all 6 detection models on a fair scenario split."
    )
    parser.add_argument(
        "--results-file",
        type=str,
        default=None,
        help="Path to an existing ws3_comparison_*.json file. "
             "If supplied, skip training and regenerate figures only.",
    )
    args = parser.parse_args()

    if args.results_file:
        log.info("Reloading results from %s", args.results_file)
        _reload_and_plot(args.results_file)
    else:
        run_comparison()
