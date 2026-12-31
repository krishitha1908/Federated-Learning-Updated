"""
workstream4_evaluation.py
==========================
Workstream 4 — Detection Evaluation and Graph Validation

Orchestrates all WS4 tasks:

  [2.1] Scenario-held-out evaluation with train-only scaler + tuned threshold
  [2.2] Leave-one-node-out + leave-one-fault-type-out generalisation tests
  [2.3] Full metrics: per fault type, per network layer, detection delay, FPR
  [2.4] 5-seed mean±std, Wilcoxon signed-rank test, bootstrap 95% CI
  [3.2] Graph ablations (real / no-graph / shuffled) + window-length sweep

Models evaluated:
  • HeteroGNN  (best from WS3 — most honest comparison point)
  • GCN–GRU TemporalGNN  (second-best from WS3)
  • Z-score Threshold  (non-graph baseline for Wilcoxon comparison)

Outputs
-------
  figures/ws4_graph_ablation.png   — real vs no-graph vs shuffled F1 bar
  figures/ws4_window_ablation.png  — F1 vs window length k line chart
  figures/ws4_layer_metrics.png    — per-layer precision/recall/F1
  figures/ws4_fault_type_metrics.png — per fault-type F1 bar
  figures/ws4_error_bars.png       — mean±std across 5 seeds
  results/ws4_evaluation_<ts>.json — full results

Usage
-----
    python workstream4_evaluation.py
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

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOT_OK = True
except ImportError:
    PLOT_OK = False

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
# Data loading + splits (reuse WS3 infrastructure)
# ══════════════════════════════════════════════════════════════════════════════

def load_data_and_splits():
    from graph.graph_pipeline import load_all_datasets
    from graph.topology import NODE_ORDER
    from evaluation.snapshot_split import build_scenario_splits

    _, per_dataset = load_all_datasets()
    if not per_dataset:
        raise RuntimeError("No telemetry files found.")

    log.info("Building 70/15/15 splits …")
    splits = build_scenario_splits(
        per_dataset, node_order=NODE_ORDER,
        window_size="30s", window_len=5,
        train_frac=0.70, val_frac=0.15, random_state=42,
    )
    return per_dataset, splits, NODE_ORDER


# ══════════════════════════════════════════════════════════════════════════════
# Model factories
# ══════════════════════════════════════════════════════════════════════════════

def _make_hetero(feature_dim: int, node_order: List[str]):
    """Return a fresh HeteroGNN."""
    from graph.hetero_gnn import HeteroGNN
    return HeteroGNN(in_features=feature_dim, hidden_dim=32,
                     num_layers=2, dropout=0.2, node_order=node_order)

def _make_temporal(feature_dim: int):
    """Return a fresh TemporalGNN (GCN–GRU)."""
    from graph.temporal_gnn import TemporalGNN
    return TemporalGNN(in_features=feature_dim, gnn_hidden=32, gru_hidden=32,
                       gnn_layers=2, gru_layers=1, aggregator="gcn", dropout=0.2)

def _make_gcn(feature_dim: int):
    """Return a fresh static GCN."""
    from graph.gnn_model import create_gnn_model
    return create_gnn_model("gcn", in_features=feature_dim, hidden_dim=32, num_layers=2)


# ══════════════════════════════════════════════════════════════════════════════
# Shared train / eval callables
# ══════════════════════════════════════════════════════════════════════════════

def _train_hetero(model, samples):
    from graph.hetero_gnn import train_hetero_gnn
    train_hetero_gnn(model, samples, epochs=200, lr=1e-3, patience=30,
                     use_focal=True, focal_gamma=2.0, focal_alpha=0.75)

def _eval_hetero(model, samples):
    from graph.hetero_gnn import evaluate_hetero_gnn
    return evaluate_hetero_gnn(model, samples)

def _train_temporal(model, samples):
    from graph.temporal_gnn import train_temporal_gnn
    train_temporal_gnn(model, samples, epochs=200, lr=1e-3, patience=30)

def _eval_temporal(model, samples):
    from graph.temporal_gnn import evaluate_temporal_gnn
    return evaluate_temporal_gnn(model, samples)

def _train_gcn_snap(model, samples):
    """Train static GCN snapshot-by-snapshot."""
    from graph.gnn_model import train_gnn
    for snap in samples:
        train_gnn(model, snap["A"], snap["X"], snap["y"],
                  epochs=50, lr=5e-3, patience=15)

def _eval_gcn_snap(model, samples):
    """Evaluate static GCN over all snapshots (node-level)."""
    from graph.gnn_model import evaluate_gnn
    all_p, all_l = [], []
    for snap in samples:
        m = evaluate_gnn(model, snap["A"], snap["X"], snap["y"])
        all_p.extend(m["predictions"])
        all_l.extend(snap["y"].astype(int).tolist())
    from evaluation.scenario_evaluator import _metrics
    return _metrics(np.array(all_l), np.array(all_p))


# ══════════════════════════════════════════════════════════════════════════════
# [2.1] Scenario-held-out evaluation
# ══════════════════════════════════════════════════════════════════════════════

def run_scenario_evaluation(splits: Dict, feature_dim: int,
                             node_order: List[str]) -> Dict:
    log.info("=" * 60)
    log.info("[2.1] Scenario-held-out evaluation")
    log.info("=" * 60)
    from evaluation.scenario_evaluator import ScenarioEvaluator

    results = {}

    # HeteroGNN
    model = _make_hetero(feature_dim, node_order)
    _train_hetero(model, splits["gnn"]["train"])
    ev = ScenarioEvaluator(model, model_type="gnn")
    ev.fit(splits["gnn"]["train"], val_samples=splits["gnn"]["val"])
    test_s = splits["gnn"]["test"] or splits["gnn"]["val"]
    r = ev.evaluate(test_s)
    results["hetero_gnn"] = r
    log.info("  HeteroGNN [2.1]: F1=%.4f  FPR=%.4f",
             r["aggregate"].get("f1", 0), r["aggregate"].get("fp_rate", 0))

    # TemporalGNN
    model_t = _make_temporal(feature_dim)
    _train_temporal(model_t, splits["temporal"]["train"])
    ev_t = ScenarioEvaluator(model_t, model_type="temporal")
    ev_t.fit(splits["temporal"]["train"], val_samples=splits["temporal"]["val"])
    test_t = splits["temporal"]["test"] or splits["temporal"]["val"]
    r_t = ev_t.evaluate(test_t)
    results["temporal_gnn"] = r_t
    log.info("  TemporalGNN [2.1]: F1=%.4f  FPR=%.4f",
             r_t["aggregate"].get("f1", 0), r_t["aggregate"].get("fp_rate", 0))

    return results


# ══════════════════════════════════════════════════════════════════════════════
# [2.2] Leave-one-out generalisation
# ══════════════════════════════════════════════════════════════════════════════

def run_generalisation(splits: Dict, per_dataset: Dict,
                        feature_dim: int, node_order: List[str]) -> Dict:
    log.info("=" * 60)
    log.info("[2.2] Leave-one-out generalisation tests")
    log.info("=" * 60)

    from evaluation.generalization_tests import (
        run_leave_one_node_out, run_leave_one_fault_type_out, summarise_loo_results,
    )

    all_gnn = (splits["gnn"]["train"] + splits["gnn"]["val"] + splits["gnn"]["test"])

    # -- Leave-one-node-out --
    log.info("  Running leave-one-node-out …")
    loo_node = run_leave_one_node_out(
        gnn_samples    = all_gnn,
        model_factory  = lambda: _make_hetero(feature_dim, node_order),
        node_order     = node_order,
        train_fn       = _train_hetero,
        eval_fn        = _eval_hetero,
        min_test_samples = 1,
    )
    loo_node_summary = summarise_loo_results(loo_node, metric="f1")
    log.info("  LOO-node F1: mean=%.4f ± %.4f over %d folds",
             loo_node_summary["mean"], loo_node_summary["std"],
             loo_node_summary["n_folds"])

    # -- Leave-one-fault-type-out --
    log.info("  Running leave-one-fault-type-out …")
    # Build per-scenario GNN samples dict
    gnn_by_scenario: Dict[str, List] = {}
    for snap in all_gnn:
        sc = snap.get("scenario", "unknown")
        gnn_by_scenario.setdefault(sc, []).append(snap)

    loo_fault = run_leave_one_fault_type_out(
        gnn_samples_by_scenario = gnn_by_scenario,
        model_factory           = lambda: _make_hetero(feature_dim, node_order),
        train_fn                = _train_hetero,
        eval_fn                 = _eval_hetero,
        min_test_samples        = 1,
    )
    loo_fault_summary = summarise_loo_results(loo_fault, metric="f1")
    log.info("  LOO-fault F1: mean=%.4f ± %.4f over %d folds",
             loo_fault_summary["mean"], loo_fault_summary["std"],
             loo_fault_summary["n_folds"])

    return {
        "loo_node":         loo_node,
        "loo_node_summary": loo_node_summary,
        "loo_fault":        loo_fault,
        "loo_fault_summary": loo_fault_summary,
    }


# ══════════════════════════════════════════════════════════════════════════════
# [2.3] Full metrics report
# ══════════════════════════════════════════════════════════════════════════════

def run_full_metrics(splits: Dict, feature_dim: int, node_order: List[str]) -> Dict:
    log.info("=" * 60)
    log.info("[2.3] Full detection metrics")
    log.info("=" * 60)

    from evaluation.detection_metrics import full_metrics_report
    from evaluation.scenario_evaluator import ScenarioEvaluator

    model = _make_hetero(feature_dim, node_order)
    _train_hetero(model, splits["gnn"]["train"])
    # Tune threshold on val
    ev = ScenarioEvaluator(model, model_type="gnn")
    ev.fit(splits["gnn"]["train"], val_samples=splits["gnn"]["val"])
    threshold = ev.threshold_

    report = full_metrics_report(
        splits, model, node_order,
        threshold=threshold, window_seconds=30.0,
    )
    log.info("  Aggregate: F1=%.4f  FPR=%.4f",
             report["aggregate"].get("f1", 0),
             report["aggregate"].get("fp_rate", 0))
    log.info("  Per-layer: %s",
             {k: v["f1"] for k, v in report["per_layer"].items()})
    return report


# ══════════════════════════════════════════════════════════════════════════════
# [2.4] Statistical rigor
# ══════════════════════════════════════════════════════════════════════════════

def run_statistical_rigor(splits: Dict, feature_dim: int,
                           node_order: List[str]) -> Dict:
    log.info("=" * 60)
    log.info("[2.4] Statistical rigor: 5-seed mean±std, Wilcoxon, bootstrap CI")
    log.info("=" * 60)

    from evaluation.statistical_tests import (
        run_multi_seed, wilcoxon_test, bootstrap_ci, format_mean_std,
    )

    train_s = splits["gnn"]["train"]
    test_s  = splits["gnn"]["test"] or splits["gnn"]["val"]

    # -- 5-seed evaluation: HeteroGNN vs Z-score baseline --
    log.info("  5-seed HeteroGNN …")
    hetero_ms = run_multi_seed(
        model_factory = lambda: _make_hetero(feature_dim, node_order),
        train_fn      = _train_hetero,
        eval_fn       = _eval_hetero,
        train_samples = train_s,
        test_samples  = test_s,
        seeds         = [42, 0, 1, 2, 3],
    )
    log.info("  HeteroGNN 5-seed F1: %s", format_mean_std(hetero_ms, "f1"))

    log.info("  5-seed TemporalGNN …")
    temp_train = splits["temporal"]["train"]
    temp_test  = splits["temporal"]["test"] or splits["temporal"]["val"]
    tgnn_ms = run_multi_seed(
        model_factory = lambda: _make_temporal(feature_dim),
        train_fn      = _train_temporal,
        eval_fn       = _eval_temporal,
        train_samples = temp_train,
        test_samples  = temp_test,
        seeds         = [42, 0, 1, 2, 3],
    )
    log.info("  TemporalGNN 5-seed F1: %s", format_mean_std(tgnn_ms, "f1"))

    # -- Wilcoxon: HeteroGNN vs TemporalGNN (across seeds) --
    hetero_f1s = [r["metrics"].get("f1", 0.0) for r in hetero_ms["per_seed"]]
    tgnn_f1s   = [r["metrics"].get("f1", 0.0) for r in tgnn_ms["per_seed"]]
    wx = wilcoxon_test(hetero_f1s, tgnn_f1s, metric="f1")
    log.info(
        "  Wilcoxon (HeteroGNN vs TemporalGNN): p=%.4f  significant=%s",
        wx["p_value"], wx["significant"],
    )

    # -- Bootstrap CI for HeteroGNN F1 --
    ci = bootstrap_ci(hetero_f1s, metric="f1", n_boot=2000)
    log.info("  HeteroGNN bootstrap CI: %s", ci)

    return {
        "hetero_gnn_multiseed": hetero_ms,
        "temporal_gnn_multiseed": tgnn_ms,
        "wilcoxon_hetero_vs_temporal": wx,
        "hetero_bootstrap_ci": ci,
    }


# ══════════════════════════════════════════════════════════════════════════════
# [3.2] Graph + window ablations
# ══════════════════════════════════════════════════════════════════════════════

def run_ablations(splits: Dict, feature_dim: int, node_order: List[str]) -> Dict:
    log.info("=" * 60)
    log.info("[3.2] Graph and window-length ablations")
    log.info("=" * 60)

    from evaluation.graph_ablations import run_graph_ablations, run_window_ablations

    # -- Static GCN graph ablations (real / no-graph / shuffled) --
    log.info("  Static GCN graph ablations …")
    graph_abl = run_graph_ablations(
        gnn_samples   = splits["gnn"],
        model_factory = lambda: _make_gcn(feature_dim),
        train_fn      = _train_gcn_snap,
        eval_fn       = _eval_gcn_snap,
        seed          = 42,
    )
    for variant, m in graph_abl.items():
        log.info("  GCN %s: F1=%.4f  prec=%.4f  rec=%.4f",
                 variant, m.get("f1", 0), m.get("precision", 0), m.get("recall", 0))

    # -- HeteroGNN graph ablations --
    log.info("  HeteroGNN graph ablations …")
    hetero_graph_abl = run_graph_ablations(
        gnn_samples   = splits["gnn"],
        model_factory = lambda: _make_hetero(feature_dim, node_order),
        train_fn      = _train_hetero,
        eval_fn       = _eval_hetero,
        seed          = 42,
    )
    for variant, m in hetero_graph_abl.items():
        log.info("  HeteroGNN %s: F1=%.4f", variant, m.get("f1", 0))

    # -- Temporal window-length ablations k=1,3,5,10 --
    log.info("  TemporalGNN window-length ablation (k=1,3,5,10) …")
    window_abl = run_window_ablations(
        gnn_samples   = splits["gnn"],
        model_factory = lambda: _make_temporal(feature_dim),
        train_fn      = _train_temporal,
        eval_fn       = _eval_temporal,
        window_lengths = [1, 3, 5, 10],
    )
    for k, m in window_abl.items():
        log.info("  k=%d: F1=%.4f", k, m.get("f1", 0))

    return {
        "gcn_graph_ablations":    graph_abl,
        "hetero_graph_ablations": hetero_graph_abl,
        "window_ablations":       {str(k): v for k, v in window_abl.items()},
    }


# ══════════════════════════════════════════════════════════════════════════════
# Figure generation
# ══════════════════════════════════════════════════════════════════════════════

def _bar_chart(names, values, title, xlabel, colors, save_path, baseline_line=None):
    if not PLOT_OK:
        return
    fig, ax = plt.subplots(figsize=(8, max(3, len(names) * 0.65)))
    bars = ax.barh(names, values, color=colors, edgecolor="white", height=0.55)
    for bar, v in zip(bars, values):
        ax.text(min(v + 0.01, 0.98), bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", ha="left", fontsize=9, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")
    if baseline_line is not None:
        ax.axvline(baseline_line, color="red", linestyle="--",
                   linewidth=1.0, alpha=0.6, label=f"Baseline={baseline_line:.3f}")
        ax.legend(fontsize=8)
    ax.set_axisbelow(True); ax.xaxis.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    log.info("Saved: %s", save_path)


def plot_graph_ablation(ablation_results: Dict) -> None:
    if not PLOT_OK:
        return
    # Use HeteroGNN ablations (more interesting than homogeneous GCN)
    data = ablation_results.get("hetero_graph_ablations", {})
    if not data:
        data = ablation_results.get("gcn_graph_ablations", {})
    if not data:
        return

    names   = ["No-graph (I)", "Shuffled graph", "Real topology"]
    keys    = ["no_graph",      "shuffled",        "real"]
    colors  = ["#e74c3c",       "#e67e22",          "#2ecc71"]
    f1s     = [data.get(k, {}).get("f1", 0.0) for k in keys]

    # Also add GCN comparison if both available
    gcn_data = ablation_results.get("gcn_graph_ablations", {})
    if gcn_data and gcn_data != data:
        names  += ["GCN No-graph", "GCN Shuffled", "GCN Real"]
        keys   += ["no_graph",     "shuffled",      "real"]
        colors += ["#c0392b",      "#d35400",        "#27ae60"]
        f1s    += [gcn_data.get(k, {}).get("f1", 0.0) for k in ["no_graph","shuffled","real"]]

    _bar_chart(
        names, f1s,
        title   = "WS4 [3.2] — Graph Ablation\n(Real topology vs no-graph vs shuffled)",
        xlabel  = "F1 Score (faulty class)",
        colors  = colors,
        save_path = FIGURES_DIR / "ws4_graph_ablation.png",
        baseline_line = data.get("no_graph", {}).get("f1"),
    )


def plot_window_ablation(ablation_results: Dict) -> None:
    if not PLOT_OK:
        return
    data = ablation_results.get("window_ablations", {})
    if not data:
        return

    ks   = sorted([int(k) for k in data.keys()])
    f1s  = [data.get(str(k), {}).get("f1", 0.0) for k in ks]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, f1s, marker="o", linewidth=2, color="#3498db", markersize=8)
    for k, f in zip(ks, f1s):
        ax.annotate(f"{f:.3f}", (k, f), textcoords="offset points",
                    xytext=(5, 5), fontsize=9, fontweight="bold")
    ax.set_xlabel("Window length k (snapshots)", fontsize=11)
    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_title("WS4 [3.2] — Temporal Window Ablation\n(TemporalGNN F1 vs window length k)",
                 fontsize=11, fontweight="bold")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.05)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "ws4_window_ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", FIGURES_DIR / "ws4_window_ablation.png")


def plot_layer_metrics(full_metrics: Dict) -> None:
    if not PLOT_OK:
        return
    data = full_metrics.get("per_layer", {})
    if not data:
        return

    layers = list(data.keys())
    metric_keys = ["precision", "recall", "f1"]
    colors      = ["#3498db",   "#e74c3c",  "#2ecc71"]
    x = np.arange(len(layers))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (mk, col) in enumerate(zip(metric_keys, colors)):
        vals = [data[l].get(mk, 0.0) for l in layers]
        bars = ax.bar(x + i * width, vals, width, label=mk.capitalize(),
                      color=col, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels([l.capitalize() for l in layers], fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("WS4 [2.3] — Per-Layer Detection Metrics (HeteroGNN, test set)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_axisbelow(True); ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "ws4_layer_metrics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", FIGURES_DIR / "ws4_layer_metrics.png")


def plot_fault_type_metrics(full_metrics: Dict) -> None:
    if not PLOT_OK:
        return
    data = full_metrics.get("per_fault_type", {})
    if not data:
        return

    names   = list(data.keys())
    f1s     = [data[n].get("f1", 0.0) for n in names]
    colors  = plt.cm.tab10(np.linspace(0, 0.9, len(names)))

    _bar_chart(
        names, f1s,
        title     = "WS4 [2.3] — F1 by Fault Type (HeteroGNN, test set)",
        xlabel    = "F1 Score",
        colors    = [matplotlib.colors.to_hex(c) for c in colors],
        save_path = FIGURES_DIR / "ws4_fault_type_metrics.png",
    )


def plot_error_bars(stat_results: Dict) -> None:
    if not PLOT_OK:
        return
    hetero = stat_results.get("hetero_gnn_multiseed", {})
    tgnn   = stat_results.get("temporal_gnn_multiseed", {})
    if not hetero or not tgnn:
        return

    metric_keys = ["accuracy", "precision", "recall", "f1"]
    models      = ["HeteroGNN", "TemporalGNN"]
    data        = [hetero, tgnn]
    colors      = ["#f39c12", "#9b59b6"]
    x = np.arange(len(metric_keys))
    width = 0.3

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (model_name, d, col) in enumerate(zip(models, data, colors)):
        means = [d["mean"].get(k, 0.0) for k in metric_keys]
        stds  = [d["std"].get(k, 0.0)  for k in metric_keys]
        bars = ax.bar(x + i * width, means, width, yerr=stds, label=model_name,
                      color=col, edgecolor="white", capsize=4)
        for bar, m_v, s_v in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s_v + 0.01,
                    f"{m_v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([k.capitalize() for k in metric_keys], fontsize=10)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Score (mean ± std, 5 seeds)", fontsize=11)
    ax.set_title("WS4 [2.4] — Mean ± Std across 5 Random Seeds",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_axisbelow(True); ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "ws4_error_bars.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", FIGURES_DIR / "ws4_error_bars.png")


# ══════════════════════════════════════════════════════════════════════════════
# Paper summary printer
# ══════════════════════════════════════════════════════════════════════════════

def print_ws4_summary(all_results: Dict) -> None:
    sep = "=" * 80
    print(f"\n{sep}")
    print("WORKSTREAM 4 — DETECTION EVALUATION AND GRAPH VALIDATION")
    print(sep)

    # [2.1] Scenario evaluation
    se = all_results.get("scenario_evaluation", {})
    if se:
        print("\n[2.1] Scenario-held-out evaluation:")
        for model_name, r in se.items():
            agg = r.get("aggregate", {})
            print(f"  {model_name:<20}  F1={agg.get('f1',0):.4f}  "
                  f"Prec={agg.get('precision',0):.4f}  "
                  f"Rec={agg.get('recall',0):.4f}  "
                  f"FPR={agg.get('fp_rate',0):.4f}")

    # [2.2] LOO
    gen = all_results.get("generalisation", {})
    if gen:
        print("\n[2.2] Leave-one-out generalisation (HeteroGNN):")
        ns = gen.get("loo_node_summary", {})
        fs = gen.get("loo_fault_summary", {})
        print(f"  LOO-node  F1: {ns.get('mean',0):.4f} ± {ns.get('std',0):.4f}  "
              f"({ns.get('n_folds',0)} folds)")
        print(f"  LOO-fault F1: {fs.get('mean',0):.4f} ± {fs.get('std',0):.4f}  "
              f"({fs.get('n_folds',0)} folds)")

    # [2.3] Full metrics
    fm = all_results.get("full_metrics", {})
    if fm:
        print("\n[2.3] Per-layer F1 (HeteroGNN):")
        for layer, lm in fm.get("per_layer", {}).items():
            print(f"  {layer:<14}  F1={lm.get('f1',0):.4f}  "
                  f"FPR={lm.get('fp_rate',0):.4f}")
        print("  Detection delays (snapshots from fault start to first alarm):")
        for sc, d in fm.get("detection_delays", {}).items():
            print(f"  {sc:<20}  delay={d.get('delay_windows',0)} windows  "
                  f"({d.get('delay_seconds',0):.0f}s)  "
                  f"missed={d.get('missed_detection',False)}")

    # [2.4] Statistical
    st = all_results.get("statistical_rigor", {})
    if st:
        from evaluation.statistical_tests import format_mean_std, format_ci
        print("\n[2.4] Statistical rigor:")
        hms = st.get("hetero_gnn_multiseed", {})
        tms = st.get("temporal_gnn_multiseed", {})
        if hms:
            print(f"  HeteroGNN  F1: {format_mean_std(hms, 'f1')}  (5 seeds)")
        if tms:
            print(f"  TemporalGNN F1: {format_mean_std(tms, 'f1')}  (5 seeds)")
        wx = st.get("wilcoxon_hetero_vs_temporal", {})
        if wx:
            print(f"  Wilcoxon (HeteroGNN vs TemporalGNN): "
                  f"p={wx.get('p_value',1.0):.4f}  "
                  f"significant={wx.get('significant',False)}")
        ci = st.get("hetero_bootstrap_ci", {})
        if ci:
            print(f"  Bootstrap 95% CI (HeteroGNN F1): {format_ci(ci)}")

    # [3.2] Ablations
    abl = all_results.get("ablations", {})
    if abl:
        print("\n[3.2] Graph ablations (HeteroGNN):")
        gha = abl.get("hetero_graph_ablations", {})
        for variant in ["real", "shuffled", "no_graph"]:
            m = gha.get(variant, {})
            print(f"  {variant:<14}  F1={m.get('f1',0):.4f}")
        print("\n[3.2] Window-length ablation (TemporalGNN):")
        wa = abl.get("window_ablations", {})
        for k in sorted([int(x) for x in wa.keys()]):
            m = wa.get(str(k), {})
            print(f"  k={k:<3}  F1={m.get('f1',0):.4f}")

    print(f"\nFigures → figures/ws4_*.png")
    print(f"Results → results/ws4_evaluation_*.json")
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# Results save
# ══════════════════════════════════════════════════════════════════════════════

def save_results(results: Dict) -> Path:
    def _serial(obj):
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        if isinstance(obj, pd.Timestamp):   return str(obj)
        raise TypeError(f"Not serialisable: {type(obj)}")

    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"ws4_evaluation_{ts}.json"
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2, default=_serial)
    log.info("Results saved → %s", path)
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def run_ws4() -> Dict:
    per_dataset, splits, node_order = load_data_and_splits()
    feature_dim = splits["feature_dim"]

    log.info("Feature dim=%d  Nodes=%d", feature_dim, splits["n_nodes"])
    log.info("Split: train=%d val=%d test=%d GNN snaps",
             len(splits["gnn"]["train"]), len(splits["gnn"]["val"]),
             len(splits["gnn"]["test"]))

    all_results = {"workstream": "WS4", "timestamp": datetime.now().isoformat()}

    # [2.1]
    all_results["scenario_evaluation"] = run_scenario_evaluation(
        splits, feature_dim, node_order)

    # [2.2]
    all_results["generalisation"] = run_generalisation(
        splits, per_dataset, feature_dim, node_order)

    # [2.3]
    all_results["full_metrics"] = run_full_metrics(
        splits, feature_dim, node_order)

    # [2.4]
    all_results["statistical_rigor"] = run_statistical_rigor(
        splits, feature_dim, node_order)

    # [3.2]
    all_results["ablations"] = run_ablations(splits, feature_dim, node_order)

    # Figures
    plot_graph_ablation(all_results["ablations"])
    plot_window_ablation(all_results["ablations"])
    plot_layer_metrics(all_results["full_metrics"])
    plot_fault_type_metrics(all_results["full_metrics"])
    plot_error_bars(all_results["statistical_rigor"])

    # Summary + save
    print_ws4_summary(all_results)
    save_results(all_results)

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="WS4 — Detection evaluation and graph validation."
    )
    args = parser.parse_args()
    run_ws4()
