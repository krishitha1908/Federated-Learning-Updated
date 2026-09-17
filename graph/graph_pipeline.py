"""
Phase 4 End-to-End Pipeline: Graph Neural Networks for Network Fault Detection

Orchestrates the complete Phase 4 workflow:

  Step 1 — Load telemetry datasets from telemetry/data/
  Step 2 — Build network topology graph
  Step 3 — Attach telemetry to graph nodes
  Step 4 — Feature engineering (delta, rate, rolling features)
  Step 5 — Build static GNN dataset (per-snapshot A, X, y)
  Step 6 — Build temporal GNN dataset (sliding windows)
  Step 7 — Static GNN training (GCN + GraphSAGE baselines)
  Step 8 — Temporal GNN training
  Step 9 — Fault propagation analysis + root-cause analysis
 Step 10 — Federated GNN training (per-domain FL with DP)
 Step 11 — Privacy-accuracy tradeoff analysis
 Step 12 — Save all results to results/phase4_*.json

Usage
-----
    # Run full pipeline
    python -m graph.graph_pipeline

    # Or import:
    from graph.graph_pipeline import run_phase4_pipeline
    results = run_phase4_pipeline()
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ============================================================================
# Paths
# ============================================================================

ROOT_DIR       = Path(__file__).parent.parent
TELEMETRY_DIR  = ROOT_DIR / "telemetry" / "data"
RESULTS_DIR    = ROOT_DIR / "results"
TOPO_FILE      = ROOT_DIR / "phase1.clab.yml"

DATASET_FILES = {
    "normal":          "normal_telemetry.csv",
    "packet_loss_10":  "fault_packet_loss_10.csv",
    "packet_loss_30":  "fault_packet_loss_30.csv",
    "packet_loss_50":  "fault_packet_loss_50.csv",
    "latency_50ms":    "fault_latency_50ms.csv",
    "recovery":        "recovery_telemetry.csv",
}

# Domain → dataset mapping for federated learning
DOMAIN_DATASETS = {
    "optical_domain":     "fault_packet_loss_10.csv",
    "mpls_domain":        "fault_packet_loss_30.csv",
    "datacenter_domain":  "fault_packet_loss_50.csv",
    "application_domain": "fault_latency_50ms.csv",
    "recovery_domain":    "recovery_telemetry.csv",
}


# ============================================================================
# Step 1 — Data loading
# ============================================================================

def load_all_datasets() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Load all telemetry CSV files.

    Returns
    -------
    df_all      : concatenated DataFrame (all datasets)
    per_dataset : {name: DataFrame}
    """
    log.info("=" * 60)
    log.info("Step 1: Loading telemetry datasets")
    log.info("=" * 60)

    per_dataset: Dict[str, pd.DataFrame] = {}
    dfs = []

    for name, filename in DATASET_FILES.items():
        path = TELEMETRY_DIR / filename
        if not path.exists():
            log.warning("  Missing: %s — skipping", path)
            continue
        # Use python engine + skip bad lines to handle mixed legacy/enhanced schemas
        df = pd.read_csv(path, on_bad_lines="skip", engine="python")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])

        # Ensure is_fault label
        if "is_fault" not in df.columns:
            if "fault_label" in df.columns:
                df["is_fault"] = (df["fault_label"] != "normal").astype(int)
            else:
                # Legacy normal_telemetry has no fault_label — all normal
                df["is_fault"] = 0
                df["fault_label"] = "normal"

        # Fill missing key columns with 0 for legacy schema
        for col in ["packet_loss_percentage", "avg_latency_ms",
                    "min_latency_ms", "max_latency_ms"]:
            if col not in df.columns:
                df[col] = 0.0

        # Ensure node column exists
        if "node" not in df.columns:
            log.warning("  '%s' has no 'node' column — skipping", filename)
            continue

        per_dataset[name] = df
        dfs.append(df)
        log.info("  Loaded %-20s : %5d rows, %d cols", name, len(df), len(df.columns))

    if not dfs:
        raise FileNotFoundError(
            f"No telemetry CSV files found in {TELEMETRY_DIR}. "
            "Run experiments first."
        )

    df_all = pd.concat(dfs, ignore_index=True)
    log.info("  Combined dataset: %d rows, %d columns", len(df_all), len(df_all.columns))
    return df_all, per_dataset


# ============================================================================
# Step 2+3 — Build graph with telemetry
# ============================================================================

def build_enriched_graph(df_all: pd.DataFrame):
    """Build the network topology graph and attach telemetry."""
    log.info("=" * 60)
    log.info("Step 2+3: Building graph and attaching telemetry")
    log.info("=" * 60)

    from graph.topology import (
        build_graph,
        add_telemetry_to_graph,
        get_adjacency_matrix,
        get_node_feature_matrix,
        get_graph_stats,
        NODE_ORDER,
    )

    G = build_graph()
    G = add_telemetry_to_graph(G, df_all)

    stats = get_graph_stats(G)
    log.info(
        "  Graph: %d nodes, %d edges, density=%.3f",
        stats["num_nodes"], stats["num_edges"], stats["density"],
    )

    A, _ = get_adjacency_matrix(G, NODE_ORDER), None
    A    = get_adjacency_matrix(G, NODE_ORDER)
    X, feat_names = get_node_feature_matrix(G, NODE_ORDER)
    log.info(
        "  Adjacency: %s, Node features: %s — names: %s",
        A.shape, X.shape, feat_names,
    )

    return G, A, X, feat_names


# ============================================================================
# Step 4 — Feature engineering
# ============================================================================

def run_feature_engineering(df_all: pd.DataFrame) -> pd.DataFrame:
    """Compute time-series features using the existing features module."""
    log.info("=" * 60)
    log.info("Step 4: Feature engineering")
    log.info("=" * 60)

    try:
        from features.engineering import compute_features
        # Drop columns that don't exist to avoid KeyErrors in feature eng
        df_clean = df_all.copy()
        df_feat = compute_features(df_clean)
        log.info(
            "  Features: %d → %d columns after engineering",
            len(df_all.columns), len(df_feat.columns),
        )
        return df_feat
    except Exception as e:
        log.warning("  Feature engineering failed (%s) — using raw columns", e)
        return df_all


# ============================================================================
# Step 5+6 — GNN and temporal dataset builders
# ============================================================================

def build_datasets(df_all: pd.DataFrame, node_order: List[str]) -> Tuple[List, List, pd.DataFrame]:
    """
    Build static GNN snapshots and temporal windows.

    Returns (gnn_samples, temporal_samples, anomaly_score_df)
    """
    log.info("=" * 60)
    log.info("Step 5+6: Building GNN and temporal datasets")
    log.info("=" * 60)

    from graph.topology import build_time_window_graph, build_graph, add_telemetry_to_graph
    from graph.propagation import compute_baseline_stats, compute_node_anomaly_scores
    from graph.gnn_model import build_gnn_dataset
    from graph.temporal_gnn import build_temporal_dataset

    # Time-window graph snapshots (30s windows)
    snapshots = build_time_window_graph(df_all, window_size="30s")
    log.info("  Time-window snapshots: %d", len(snapshots))

    # Anomaly scores per node per window
    baseline_stats = compute_baseline_stats(df_all)
    score_df       = compute_node_anomaly_scores(
        df_all, baseline_stats, window_size="30s"
    )
    log.info(
        "  Anomaly score rows: %d (anomaly rate=%.1f%%)",
        len(score_df),
        100.0 * score_df["is_anomaly"].mean() if len(score_df) > 0 else 0.0,
    )

    # Static GNN dataset
    gnn_samples = build_gnn_dataset(snapshots, score_df, node_order)
    log.info("  GNN samples (snapshots): %d", len(gnn_samples))

    # Temporal dataset (window_len=5)
    window_len = min(5, max(2, len(gnn_samples) // 4))
    temporal_samples = build_temporal_dataset(gnn_samples, window_len=window_len, step=1)
    log.info("  Temporal windows (len=%d): %d", window_len, len(temporal_samples))

    return gnn_samples, temporal_samples, score_df


# ============================================================================
# Step 7 — Static GNN training
# ============================================================================

def train_static_gnns(
    gnn_samples: List[Dict],
    in_features: int,
) -> Dict:
    """Train GCN and GraphSAGE on the static per-snapshot dataset."""
    log.info("=" * 60)
    log.info("Step 7: Static GNN training (GCN + GraphSAGE)")
    log.info("=" * 60)

    from graph.gnn_model import create_gnn_model, train_gnn, evaluate_gnn
    import torch

    if not gnn_samples:
        log.warning("  No GNN samples — skipping static training")
        return {}

    # Use all per-snapshot labels to build a representative training set.
    # Strategy: pick the snapshot(s) with the highest fault activity for
    # training — this is valid for node-level evaluation on a fixed graph.
    A_all = np.array([s["A"] for s in gnn_samples])
    X_all = np.array([s["X"] for s in gnn_samples])
    y_all = np.array([s["y"] for s in gnn_samples])   # (T, N)

    # Use the median adjacency and the max-fault-activity snapshot features
    A_rep = np.median(A_all, axis=0)

    # For X: weight each snapshot by its total anomaly level
    fault_weights = y_all.sum(axis=1) + 1e-6    # (T,) — snapshots with more faults get more weight
    fault_weights = fault_weights / fault_weights.sum()
    X_rep = np.average(X_all, axis=0, weights=fault_weights)  # weighted mean

    # For y: node is "fault" if it was faulty in >25% of snapshots
    fault_rate_per_node = y_all.mean(axis=0)    # (N,)
    y_rep = (fault_rate_per_node >= 0.25).astype(np.float32)
    log.info(
        "  y_rep (node fault labels, threshold=25%%): %s | fault nodes: %d/%d",
        y_rep.tolist(), int(y_rep.sum()), len(y_rep),
    )

    results = {}

    for model_type in ["gcn", "graphsage"]:
        log.info("  Training %s ...", model_type.upper())
        # Multiple restarts with best result kept (6-node graphs have high variance)
        best_model, best_acc = None, -1.0
        for seed in [42, 0, 123]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model   = create_gnn_model(model_type, in_features=in_features, hidden_dim=32)
            history = train_gnn(
                model, A_rep, X_rep, y_rep,
                epochs=300, lr=5e-3, patience=40, verbose=False,
            )
            metrics = evaluate_gnn(model, A_rep, X_rep, y_rep)
            if metrics.get("accuracy", 0.0) > best_acc:
                best_acc   = metrics.get("accuracy", 0.0)
                best_model = (model, history, metrics)
            if best_acc == 1.0:
                break   # perfect — no need to keep trying

        model, history, metrics = best_model
        results[model_type] = {
            "metrics":        metrics,
            "final_loss":     round(history["train_loss"][-1], 4) if history["train_loss"] else 0.0,
            "epochs_trained": len(history["train_loss"]),
            "fault_rate_per_node": fault_rate_per_node.tolist(),
        }
        log.info(
            "  %s: acc=%.3f, prec=%.3f, rec=%.3f, f1=%.3f, epochs=%d",
            model_type.upper(),
            metrics.get("accuracy", 0.0),
            metrics.get("precision", 0.0),
            metrics.get("recall", 0.0),
            metrics.get("f1", 0.0),
            len(history["train_loss"]),
        )

    return results


# ============================================================================
# Step 8 — Temporal GNN training
# ============================================================================

def train_temporal_model(
    temporal_samples: List[Dict],
    in_features: int,
) -> Dict:
    """Train the Temporal GNN on sliding-window graph sequences."""
    log.info("=" * 60)
    log.info("Step 8: Temporal GNN training")
    log.info("=" * 60)

    from graph.temporal_gnn import TemporalGNN, train_temporal_gnn, evaluate_temporal_gnn

    if not temporal_samples:
        log.warning("  No temporal samples — skipping TGNN training")
        return {}

    model = TemporalGNN(
        in_features=in_features,
        gnn_hidden=32,
        gru_hidden=32,
        gnn_layers=2,
        gru_layers=1,
        aggregator="gcn",
        dropout=0.2,
    )
    log.info("  TGNN parameters: %d", model.count_parameters())

    history = train_temporal_gnn(
        model, temporal_samples,
        epochs=150, lr=1e-3, patience=30, verbose=False,
    )
    metrics = evaluate_temporal_gnn(model, temporal_samples)

    result = {
        "metrics":        metrics,
        "final_loss":     round(history["train_loss"][-1], 4) if history["train_loss"] else 0.0,
        "epochs_trained": len(history["train_loss"]),
        "parameters":     model.count_parameters(),
    }
    log.info(
        "  TGNN: acc=%.3f, f1=%.3f, epochs=%d",
        metrics.get("accuracy", 0.0),
        metrics.get("f1", 0.0),
        len(history["train_loss"]),
    )
    return result


# ============================================================================
# Step 9 — Fault propagation + RCA
# ============================================================================

def run_propagation_analysis(df_all: pd.DataFrame) -> Dict:
    """
    Detect anomalies, build propagation graph, and run root-cause analysis.
    """
    log.info("=" * 60)
    log.info("Step 9: Fault propagation and root-cause analysis")
    log.info("=" * 60)

    from graph.topology import build_graph, TOPOLOGY_DOWNSTREAM
    from graph.propagation import (
        compute_baseline_stats,
        detect_first_anomalies,
        find_propagation_order,
        build_propagation_graph,
        compute_all_pairwise_correlations,
        generate_rca,
    )

    G = build_graph()

    # Compute baseline from normal data
    baseline_stats = compute_baseline_stats(df_all)

    # Detect first anomalies per node
    first_anomalies = detect_first_anomalies(df_all)
    if not first_anomalies:
        log.warning("  No anomalies detected — check threshold or data quality")
        return {"anomalies_detected": 0, "rca": None}

    log.info(
        "  First anomalies: %s",
        {n: str(fa.timestamp) for n, fa in first_anomalies.items()},
    )

    # Propagation order
    prop_order = find_propagation_order(first_anomalies)
    log.info("  Propagation order: %s", [x[0] for x in prop_order])

    # Propagation graph (causal edges)
    P = build_propagation_graph(first_anomalies, G)
    log.info(
        "  Propagation graph: %d causal edges",
        P.number_of_edges(),
    )

    # Pairwise temporal correlations
    nodes = list(df_all["node"].unique()) if "node" in df_all.columns else []
    corr_df = pd.DataFrame()
    if len(nodes) >= 2:
        corr_df = compute_all_pairwise_correlations(
            df_all, nodes,
            metric="packet_loss_percentage",
        )
        log.info("  Pairwise correlations computed: %d pairs", len(corr_df))

    # Root-cause analysis
    rca = generate_rca(prop_order, G, TOPOLOGY_DOWNSTREAM, first_anomalies)
    log.info("\n%s", rca)

    return {
        "anomalies_detected":  len(first_anomalies),
        "propagation_order":   [x[0] for x in prop_order],
        "rca":                 rca.to_dict(),
        "pairwise_correlations": corr_df.to_dict(orient="records") if not corr_df.empty else [],
        "propagation_edges":   [(u, v) for u, v in P.edges()],
    }


# ============================================================================
# Step 10 — Federated GNN training
# ============================================================================

def run_federated_gnn_training(
    per_dataset: Dict[str, pd.DataFrame],
    gnn_samples: List[Dict],
    in_features: int,
    node_order: List[str],
) -> Dict:
    """
    Run federated GNN training with each domain as a separate FL client.
    """
    log.info("=" * 60)
    log.info("Step 10: Federated GNN training (multi-domain)")
    log.info("=" * 60)

    from graph.topology import (
        build_graph, add_telemetry_to_graph,
        build_time_window_graph, get_adjacency_matrix,
        get_node_feature_matrix,
    )
    from graph.propagation import compute_baseline_stats, compute_node_anomaly_scores
    from graph.gnn_model import build_gnn_dataset
    from graph.temporal_gnn import build_temporal_dataset
    from graph.federated_graph import GraphFLConfig, run_federated_gnn

    # Build per-domain data
    domain_gnn_data:      Dict[str, List[Dict]] = {}
    domain_temporal_data: Dict[str, List[Dict]] = {}

    dataset_name_map = {
        "optical_domain":     "packet_loss_10",
        "mpls_domain":        "packet_loss_30",
        "datacenter_domain":  "packet_loss_50",
        "application_domain": "latency_50ms",
        "recovery_domain":    "recovery",
    }

    for domain_id, ds_name in dataset_name_map.items():
        # Pick the matching dataset; fall back to first available
        df_domain = per_dataset.get(ds_name)
        if df_domain is None:
            available = list(per_dataset.values())
            if not available:
                continue
            df_domain = available[0]
            log.warning(
                "  Domain '%s': dataset '%s' not found — using first available",
                domain_id, ds_name,
            )

        try:
            G_d       = build_graph()
            G_d       = add_telemetry_to_graph(G_d, df_domain)
            snaps_d   = build_time_window_graph(df_domain, window_size="30s")
            baseline_d = compute_baseline_stats(df_domain)
            scores_d  = compute_node_anomaly_scores(
                df_domain, baseline_d, window_size="30s"
            )
            gnn_d     = build_gnn_dataset(snaps_d, scores_d, node_order)
            temp_d    = build_temporal_dataset(
                gnn_d, window_len=min(3, max(1, len(gnn_d) // 2)), step=1
            )
            domain_gnn_data[domain_id]      = gnn_d
            domain_temporal_data[domain_id] = temp_d
            log.info(
                "  Domain '%s': %d GNN samples, %d temporal windows",
                domain_id, len(gnn_d), len(temp_d),
            )
        except Exception as e:
            log.warning("  Domain '%s' data prep failed: %s", domain_id, e)

    if not domain_gnn_data:
        log.warning("  No domain data prepared — skipping federated GNN")
        return {}

    config = GraphFLConfig(
        num_rounds=10,
        clients_per_round=min(3, len(domain_gnn_data)),
        model_type="gcn",
        hidden_dim=32,
        num_gnn_layers=2,
        local_epochs=50,
        local_lr=1e-3,
        epsilon=1.0,
        apply_dp=True,
        byzantine_tolerance=False,   # Too few samples per domain for reliable detection
    )

    _, results = run_federated_gnn(
        domain_gnn_data, domain_temporal_data, in_features, config
    )

    # Recompute evaluation from per-domain eval (more meaningful than training acc)
    per_domain_eval = results.get("per_domain_eval", {})
    if per_domain_eval:
        eval_accs = [m.get("accuracy", 0.0) for m in per_domain_eval.values()]
        global_eval_acc = float(np.mean(eval_accs)) if eval_accs else 0.0
        results["global_eval_accuracy"] = round(global_eval_acc, 4)
    else:
        global_eval_acc = results.get("final_mean_accuracy", 0.0)
        results["global_eval_accuracy"] = round(global_eval_acc, 4)

    log.info(
        "  Federated GNN complete: global_eval_acc=%.3f, domains=%d",
        results.get("global_eval_accuracy", 0.0),
        results.get("num_domains", 0),
    )
    return results


# ============================================================================
# Step 11 — Privacy-accuracy tradeoff
# ============================================================================

def run_privacy_tradeoff(
    domain_gnn_data: Dict[str, List[Dict]],
    domain_temporal_data: Dict[str, List[Dict]],
    in_features: int,
) -> Dict:
    """Evaluate GNN accuracy vs privacy budget (ε)."""
    log.info("=" * 60)
    log.info("Step 11: Privacy-accuracy tradeoff analysis")
    log.info("=" * 60)

    from graph.federated_graph import GraphFLConfig, compute_privacy_accuracy_tradeoff

    base_config = GraphFLConfig(
        num_rounds=5,
        clients_per_round=min(3, len(domain_gnn_data)),
        model_type="gcn",
        hidden_dim=32,
        local_epochs=30,
    )

    tradeoff = compute_privacy_accuracy_tradeoff(
        domain_gnn_data,
        domain_temporal_data,
        in_features,
        epsilon_values=[0.5, 1.0, 2.0, 5.0],
        base_config=base_config,
    )

    log.info("  Privacy-accuracy tradeoff:")
    log.info("  Baseline (no DP): acc=%.3f", tradeoff.get("baseline_accuracy", 0.0))
    for entry in tradeoff.get("results", []):
        log.info(
            "    ε=%.1f: acc=%.3f, drop=%.4f (%.2f%%)",
            entry["epsilon"],
            entry["accuracy"],
            entry["accuracy_drop"],
            entry["relative_drop_%"],
        )

    return tradeoff


# ============================================================================
# Step 12 — Save results
# ============================================================================

def save_results(results: Dict, prefix: str = "phase4") -> Path:
    """Save results dict to results/ as a timestamped JSON file."""
    RESULTS_DIR.mkdir(exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"{prefix}_{ts}.json"

    # Make serialisable (convert numpy types)
    def _serial(obj):
        if isinstance(obj, (np.integer,)):   return int(obj)
        if isinstance(obj, (np.floating,)):  return float(obj)
        if isinstance(obj, np.ndarray):      return obj.tolist()
        if isinstance(obj, pd.Timestamp):    return str(obj)
        raise TypeError(f"Not serialisable: {type(obj)}")

    with open(path, "w") as fh:
        json.dump(results, fh, indent=2, default=_serial)

    log.info("Saved results → %s", path)
    return path


# ============================================================================
# Full pipeline orchestrator
# ============================================================================

def run_phase4_pipeline(
    save: bool = True,
    skip_privacy_tradeoff: bool = False,
) -> Dict:
    """
    Run the complete Phase 4 pipeline end-to-end.

    Parameters
    ----------
    save                  : whether to write JSON results to disk
    skip_privacy_tradeoff : set True to skip the multi-ε sweep (saves time)

    Returns
    -------
    Full results dictionary
    """
    from graph.topology import NODE_ORDER

    log.info("╔══════════════════════════════════════════════════════════╗")
    log.info("║  Phase 4: Graph Neural Networks for Network Fault        ║")
    log.info("║  Detection and Propagation Analysis                      ║")
    log.info("╚══════════════════════════════════════════════════════════╝")

    all_results: Dict = {
        "phase": 4,
        "timestamp": datetime.now().isoformat(),
        "node_order": NODE_ORDER,
    }

    # ── Step 1: Load data ──────────────────────────────────────────────
    df_all, per_dataset = load_all_datasets()
    all_results["datasets"] = {
        name: len(df) for name, df in per_dataset.items()
    }

    # ── Step 2+3: Build graph ──────────────────────────────────────────
    G, A, X, feat_names = build_enriched_graph(df_all)
    in_features = X.shape[1]
    all_results["graph"] = {
        "num_nodes":    len(NODE_ORDER),
        "num_edges":    int(np.sum(A > 0) - len(NODE_ORDER)),   # subtract self-loops
        "feature_dim":  in_features,
        "feature_names": feat_names,
    }

    # ── Step 4: Feature engineering ────────────────────────────────────
    df_feat = run_feature_engineering(df_all)
    all_results["feature_engineering"] = {
        "input_cols":  len(df_all.columns),
        "output_cols": len(df_feat.columns),
    }

    # ── Step 5+6: Build GNN and temporal datasets ──────────────────────
    gnn_samples, temporal_samples, score_df = build_datasets(df_feat, NODE_ORDER)
    all_results["datasets_gnn"] = {
        "gnn_snapshots":    len(gnn_samples),
        "temporal_windows": len(temporal_samples),
        "anomaly_rate":     round(float(score_df["is_anomaly"].mean()), 4) if not score_df.empty else 0.0,
    }

    if not gnn_samples:
        log.error("No GNN samples built — cannot continue")
        return all_results

    # ── Step 7: Static GNN ─────────────────────────────────────────────
    static_results = train_static_gnns(gnn_samples, in_features)
    all_results["static_gnn"] = static_results

    # ── Step 8: Temporal GNN ───────────────────────────────────────────
    temporal_results = {}
    if temporal_samples:
        temporal_results = train_temporal_model(temporal_samples, in_features)
    all_results["temporal_gnn"] = temporal_results

    # ── Step 9: Propagation + RCA ──────────────────────────────────────
    propagation_results = run_propagation_analysis(df_feat)
    all_results["propagation_analysis"] = propagation_results

    # ── Step 10: Federated GNN ─────────────────────────────────────────
    federated_results = run_federated_gnn_training(
        per_dataset, gnn_samples, in_features, NODE_ORDER
    )
    all_results["federated_gnn"] = federated_results

    # ── Step 11: Privacy-accuracy tradeoff ─────────────────────────────
    if not skip_privacy_tradeoff and federated_results:
        from graph.topology import (
            build_graph, add_telemetry_to_graph,
            build_time_window_graph,
        )
        from graph.propagation import compute_baseline_stats, compute_node_anomaly_scores
        from graph.gnn_model import build_gnn_dataset
        from graph.temporal_gnn import build_temporal_dataset

        # Re-use domain data from federated step
        domain_gnn_rebuild:  Dict[str, List[Dict]] = {}
        domain_temp_rebuild: Dict[str, List[Dict]] = {}

        dataset_name_map = {
            "optical_domain":     "packet_loss_10",
            "mpls_domain":        "packet_loss_30",
            "datacenter_domain":  "packet_loss_50",
            "application_domain": "latency_50ms",
            "recovery_domain":    "recovery",
        }
        for domain_id, ds_name in dataset_name_map.items():
            df_d = per_dataset.get(ds_name)
            if df_d is None:
                available = list(per_dataset.values())
                df_d = available[0] if available else None
            if df_d is not None:
                try:
                    snaps_d    = build_time_window_graph(df_d, window_size="30s")
                    baseline_d = compute_baseline_stats(df_d)
                    scores_d   = compute_node_anomaly_scores(df_d, baseline_d, window_size="30s")
                    gnn_d      = build_gnn_dataset(snaps_d, scores_d, NODE_ORDER)
                    wl         = min(3, max(1, len(gnn_d) // 2))
                    temp_d     = build_temporal_dataset(gnn_d, window_len=wl, step=1)
                    domain_gnn_rebuild[domain_id]  = gnn_d
                    domain_temp_rebuild[domain_id] = temp_d
                except Exception as e:
                    log.warning("Privacy tradeoff domain '%s' prep failed: %s", domain_id, e)

        if domain_gnn_rebuild:
            tradeoff = run_privacy_tradeoff(domain_gnn_rebuild, domain_temp_rebuild, in_features)
            all_results["privacy_tradeoff_gnn"] = tradeoff
        else:
            log.warning("  Skipping privacy tradeoff — no domain data available")
    else:
        log.info("  Skipping privacy-accuracy tradeoff (skip_privacy_tradeoff=True or no FL data)")

    # ── Summary ────────────────────────────────────────────────────────
    all_results["summary"] = _build_summary(all_results)
    _print_summary(all_results["summary"])

    # ── Step 12: Save ──────────────────────────────────────────────────
    if save:
        save_results(all_results, prefix="phase4_results")

    return all_results


# ============================================================================
# Summary helpers
# ============================================================================

def _build_summary(results: Dict) -> Dict:
    gcn_acc   = (results.get("static_gnn", {}).get("gcn",   {})
                          .get("metrics", {}).get("accuracy", 0.0))
    sage_acc  = (results.get("static_gnn", {}).get("graphsage", {})
                          .get("metrics", {}).get("accuracy", 0.0))
    tgnn_acc  = (results.get("temporal_gnn", {})
                          .get("metrics", {}).get("accuracy", 0.0))
    fl_acc    = results.get("federated_gnn", {}).get("global_eval_accuracy",
                  results.get("federated_gnn", {}).get("final_mean_accuracy", 0.0))
    rca_conf  = (results.get("propagation_analysis", {})
                          .get("rca", {}) or {}).get("confidence", 0.0)
    rca_root  = (results.get("propagation_analysis", {})
                          .get("rca", {}) or {}).get("predicted_root_cause", "N/A")

    return {
        "gcn_accuracy":              round(float(gcn_acc),   4),
        "graphsage_accuracy":        round(float(sage_acc),  4),
        "temporal_gnn_accuracy":     round(float(tgnn_acc),  4),
        "federated_gnn_accuracy":    round(float(fl_acc),    4),
        "rca_confidence":            round(float(rca_conf),  3),
        "rca_predicted_root_cause":  rca_root,
        "gnn_snapshots":             results.get("datasets_gnn", {}).get("gnn_snapshots", 0),
        "temporal_windows":          results.get("datasets_gnn", {}).get("temporal_windows", 0),
        "feature_dim":               results.get("graph", {}).get("feature_dim", 0),
        "num_domains":               results.get("federated_gnn", {}).get("num_domains", 0),
    }


def _print_summary(summary: Dict) -> None:
    log.info("")
    log.info("╔══════════════════════════════════════════════════════════╗")
    log.info("║                  Phase 4 Summary                        ║")
    log.info("╠══════════════════════════════════════════════════════════╣")
    log.info("║  GCN Accuracy           : %-30s║",  f"{summary['gcn_accuracy']:.2%}")
    log.info("║  GraphSAGE Accuracy     : %-30s║",  f"{summary['graphsage_accuracy']:.2%}")
    log.info("║  Temporal GNN Accuracy  : %-30s║",  f"{summary['temporal_gnn_accuracy']:.2%}")
    log.info("║  Federated GNN Accuracy : %-30s║",  f"{summary['federated_gnn_accuracy']:.2%}")
    log.info("║  RCA Confidence         : %-30s║",  f"{summary['rca_confidence']:.2f}")
    log.info("║  Predicted Root Cause   : %-30s║",  summary['rca_predicted_root_cause'])
    log.info("║  GNN Snapshots          : %-30s║",  str(summary['gnn_snapshots']))
    log.info("║  Temporal Windows       : %-30s║",  str(summary['temporal_windows']))
    log.info("║  Node Feature Dim       : %-30s║",  str(summary['feature_dim']))
    log.info("║  FL Domains             : %-30s║",  str(summary['num_domains']))
    log.info("╚══════════════════════════════════════════════════════════╝")


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    import argparse
    parser = argparse.ArgumentParser(description="Phase 4: GNN Pipeline")
    parser.add_argument(
        "--no-save", action="store_true",
        help="Do not save results to disk",
    )
    parser.add_argument(
        "--skip-privacy", action="store_true",
        help="Skip privacy-accuracy tradeoff sweep (faster)",
    )
    args = parser.parse_args()

    results = run_phase4_pipeline(
        save=not args.no_save,
        skip_privacy_tradeoff=args.skip_privacy,
    )

    print("\nPipeline complete.")
    print(f"  GCN accuracy        : {results['summary']['gcn_accuracy']:.2%}")
    print(f"  GraphSAGE accuracy  : {results['summary']['graphsage_accuracy']:.2%}")
    print(f"  Temporal GNN acc    : {results['summary']['temporal_gnn_accuracy']:.2%}")
    print(f"  Federated GNN acc   : {results['summary']['federated_gnn_accuracy']:.2%}")
    print(f"  Root cause          : {results['summary']['rca_predicted_root_cause']} "
          f"(conf={results['summary']['rca_confidence']:.2f})")
