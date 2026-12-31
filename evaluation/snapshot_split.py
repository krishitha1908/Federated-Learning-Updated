"""
evaluation/snapshot_split.py
-----------------------------
Snapshot-level train / val / test split for GNN experiments.

Workstream 3 requirement [2.1 / 3.1]:
  Split data by WHOLE SCENARIO (dataset name) so no telemetry from
  the same injection run appears in both train and test.

  Approximate ratios:  70 % train | 15 % val | 15 % test
  Stratified by fault type so every split contains representative variety.

The module exposes two functions:

  split_snapshots(gnn_samples, scenario_labels, ...)
      Low-level: takes a flat list of GNN snapshot dicts plus a parallel
      list of scenario names, returns three index sets.

  build_scenario_splits(per_dataset, node_order, ...)
      High-level: takes the per_dataset dict from graph_pipeline.load_all_datasets(),
      runs feature-engineering + anomaly scoring for each scenario, builds
      GNN + temporal datasets, then splits them 70/15/15 at the SCENARIO level.
      Returns ready-to-use train/val/test lists for every model type.

Usage
-----
    from evaluation.snapshot_split import build_scenario_splits

    splits = build_scenario_splits(per_dataset, node_order)
    # splits["gnn"]["train"]     -> List[Dict{A,X,y}]
    # splits["temporal"]["test"] -> List[Dict{As,Xs,y}]
    # splits["tabular"]["train"] -> (X_train np.ndarray, y_train np.ndarray)
    # splits["meta"]             -> scenario / sample counts per split
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ============================================================================
# Scenario-level index split
# ============================================================================

def split_scenario_indices(
    scenario_names: List[str],
    scenario_has_faults: Optional[Dict[str, bool]] = None,
    train_frac: float = 0.70,
    val_frac:   float = 0.15,
    random_state: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Given a parallel list of scenario labels (one per snapshot), return
    three lists of snapshot indices: train, val, test.

    Whole scenarios are kept together — no snapshot from the same scenario
    straddles two splits.

    When ``scenario_has_faults`` is provided, the split is stratified so
    that BOTH the validation AND test sets each contain at least one
    fault-bearing scenario (and at least one normal scenario when possible).
    This prevents the degenerate case where all-normal data is assigned to
    test, giving trivially-high accuracy and 0 F1.

    Parameters
    ----------
    scenario_names       : length-N list; scenario_names[i] is the scenario/dataset
                           name for snapshot i.
    scenario_has_faults  : {scenario_name: bool} — whether the scenario contains
                           any faulty samples.  If None, falls back to random split.
    train_frac           : target fraction for training (default 0.70)
    val_frac             : target fraction for validation (default 0.15)
    random_state         : NumPy random seed for reproducibility

    Returns
    -------
    train_idx, val_idx, test_idx : lists of integer indices into scenario_names
    """
    unique_scenarios = list(dict.fromkeys(scenario_names))   # preserve order, dedupe
    rng = np.random.default_rng(random_state)

    n = len(unique_scenarios)

    if scenario_has_faults is not None:
        # Stratified split: separate fault-bearing from normal scenarios
        fault_scens  = [s for s in unique_scenarios if scenario_has_faults.get(s, False)]
        normal_scens = [s for s in unique_scenarios if not scenario_has_faults.get(s, False)]

        rng.shuffle(fault_scens)
        rng.shuffle(normal_scens)

        # Assign at least 1 fault scenario to val and 1 to test
        val_fault  = fault_scens[:1]  if len(fault_scens) >= 3 else []
        test_fault = fault_scens[1:2] if len(fault_scens) >= 2 else fault_scens[:1]
        train_fault = [s for s in fault_scens if s not in val_fault and s not in test_fault]

        # Distribute normal scenarios mostly to train
        n_normal_val  = max(0, min(1, len(normal_scens) - 1))
        n_normal_test = max(0, min(1, len(normal_scens) - n_normal_val - 1))
        val_normal   = normal_scens[:n_normal_val]
        test_normal  = normal_scens[n_normal_val: n_normal_val + n_normal_test]
        train_normal = normal_scens[n_normal_val + n_normal_test:]

        train_set = set(train_fault + train_normal)
        val_set   = set(val_fault   + val_normal)
        test_set  = set(test_fault  + test_normal)

        log.info(
            "Stratified split: fault_scens=%s  normal_scens=%s",
            fault_scens, normal_scens,
        )
    else:
        # Plain random split
        shuffled = list(unique_scenarios)
        rng.shuffle(shuffled)
        n_val   = max(1, round(n * val_frac))
        n_test  = max(1, round(n * (1.0 - train_frac - val_frac)))
        n_train = n - n_val - n_test
        train_set = set(shuffled[:n_train])
        val_set   = set(shuffled[n_train: n_train + n_val])
        test_set  = set(shuffled[n_train + n_val:])

    train_idx = [i for i, s in enumerate(scenario_names) if s in train_set]
    val_idx   = [i for i, s in enumerate(scenario_names) if s in val_set]
    test_idx  = [i for i, s in enumerate(scenario_names) if s in test_set]

    log.info(
        "Scenario split: %d scenarios → train=%d val=%d test=%d | "
        "snapshots → train=%d val=%d test=%d",
        n, len(train_set), len(val_set), len(test_set),
        len(train_idx), len(val_idx), len(test_idx),
    )
    log.info("  train=%s | val=%s | test=%s", sorted(train_set), sorted(val_set), sorted(test_set))
    return train_idx, val_idx, test_idx


# ============================================================================
# High-level builder
# ============================================================================

def build_scenario_splits(
    per_dataset: Dict[str, pd.DataFrame],
    node_order:  List[str],
    window_size: str  = "30s",
    window_len:  int  = 5,
    train_frac:  float = 0.70,
    val_frac:    float = 0.15,
    random_state: int  = 42,
) -> Dict:
    """
    Build train / val / test splits from the per-dataset telemetry dict.

    Processes every dataset independently (feature engineering, anomaly
    scoring, GNN snapshot building) so each scenario's telemetry is kept
    intact.  Splits are assigned at the SCENARIO level (whole dataset =
    one scenario here).

    Returns
    -------
    A dict with keys:

        "gnn" : {
            "train" : List[Dict],   # {A, X, y, timestamp, scenario}
            "val"   : List[Dict],
            "test"  : List[Dict],
        }
        "temporal" : {
            "train" : List[Dict],   # {As, Xs, y, t_end, scenario}
            "val"   : List[Dict],
            "test"  : List[Dict],
        }
        "tabular" : {
            "train" : (X np.ndarray, y np.ndarray),
            "val"   : (X np.ndarray, y np.ndarray),
            "test"  : (X np.ndarray, y np.ndarray),
        }
        "feature_dim" : int         # F — number of GNN node features
        "n_nodes"     : int         # N
        "meta"        : Dict        # scenario/sample counts per split
    """
    from graph.topology import (
        build_graph, add_telemetry_to_graph,
        build_time_window_graph, get_adjacency_matrix, get_node_feature_matrix,
        NODE_ORDER,
    )
    from graph.propagation import compute_baseline_stats, compute_node_anomaly_scores
    from graph.gnn_model import build_gnn_dataset
    from graph.temporal_gnn import build_temporal_dataset
    from features.engineering import compute_features

    # ------------------------------------------------------------------ #
    # 1. Build per-scenario GNN snapshots
    # ------------------------------------------------------------------ #
    all_gnn_samples:  List[Dict] = []
    all_temp_samples: List[Dict] = []
    scenario_of_snap: List[str]  = []   # parallel to all_gnn_samples
    scenario_of_temp: List[str]  = []   # parallel to all_temp_samples
    scenario_has_faults: Dict[str, bool] = {}  # tracks which scenarios have fault samples

    # Determine feature dimension from the first available dataset
    feature_dim = None
    n_nodes     = len(node_order)

    for scenario_name, df_raw in per_dataset.items():
        log.info("  Processing scenario '%s' (%d rows)", scenario_name, len(df_raw))
        try:
            # Feature engineering
            df_feat = compute_features(df_raw.copy())

            # Graph snapshots
            snaps = build_time_window_graph(df_feat, window_size=window_size)
            if not snaps:
                log.warning("    No snapshots for '%s' — skipping", scenario_name)
                continue

            # Anomaly scores
            baseline  = compute_baseline_stats(df_feat)
            score_df  = compute_node_anomaly_scores(df_feat, baseline,
                                                     window_size=window_size)

            # GNN dataset
            gnn_snaps = build_gnn_dataset(snaps, score_df, node_order)
            if not gnn_snaps:
                continue

            # Determine feature dim once
            if feature_dim is None:
                feature_dim = gnn_snaps[0]["X"].shape[1]

            # Tag each snapshot with its scenario name
            for s in gnn_snaps:
                s["scenario"] = scenario_name
            all_gnn_samples.extend(gnn_snaps)
            scenario_of_snap.extend([scenario_name] * len(gnn_snaps))

            # Record whether this scenario contains any faulty nodes
            has_faults = any(s["y"].sum() > 0 for s in gnn_snaps)
            scenario_has_faults[scenario_name] = has_faults

            # Temporal windows
            wl = min(window_len, max(2, len(gnn_snaps) // 2))
            temp_snaps = build_temporal_dataset(gnn_snaps, window_len=wl, step=1)
            for s in temp_snaps:
                s["scenario"] = scenario_name
            all_temp_samples.extend(temp_snaps)
            scenario_of_temp.extend([scenario_name] * len(temp_snaps))

            log.info(
                "    '%s': %d GNN snaps, %d temporal windows, F=%d",
                scenario_name, len(gnn_snaps), len(temp_snaps), feature_dim,
            )

        except Exception as exc:
            log.warning("    Scenario '%s' failed: %s", scenario_name, exc, exc_info=True)

    if not all_gnn_samples:
        raise RuntimeError("No GNN samples built — check telemetry data.")

    # ------------------------------------------------------------------ #
    # 2. Split at scenario level (70 / 15 / 15)
    # ------------------------------------------------------------------ #
    gnn_train_idx, gnn_val_idx, gnn_test_idx = split_scenario_indices(
        scenario_of_snap,
        scenario_has_faults=scenario_has_faults,
        train_frac=train_frac,
        val_frac=val_frac,
        random_state=random_state,
    )
    temp_train_idx, temp_val_idx, temp_test_idx = split_scenario_indices(
        scenario_of_temp,
        scenario_has_faults=scenario_has_faults,
        train_frac=train_frac,
        val_frac=val_frac,
        random_state=random_state,
    )

    def _select(lst, idx):
        return [lst[i] for i in idx]

    gnn_splits = {
        "train": _select(all_gnn_samples, gnn_train_idx),
        "val":   _select(all_gnn_samples, gnn_val_idx),
        "test":  _select(all_gnn_samples, gnn_test_idx),
    }
    temp_splits = {
        "train": _select(all_temp_samples, temp_train_idx),
        "val":   _select(all_temp_samples, temp_val_idx),
        "test":  _select(all_temp_samples, temp_test_idx),
    }

    # ------------------------------------------------------------------ #
    # 3. Build flat tabular arrays for sklearn baselines (same split)
    # ------------------------------------------------------------------ #
    def _to_tabular(samples: List[Dict]):
        """Flatten (N snapshots × N_nodes) → 2-D numpy arrays."""
        if not samples:
            return np.empty((0, feature_dim * n_nodes)), np.empty((0,))
        X_rows, y_rows = [], []
        for s in samples:
            X_rows.append(s["X"].flatten())   # (F*N,)
            y_rows.append(float(s["y"].sum() > 0))  # 1 if any node is faulty
        return np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.float32)

    tabular_splits = {
        "train": _to_tabular(gnn_splits["train"]),
        "val":   _to_tabular(gnn_splits["val"]),
        "test":  _to_tabular(gnn_splits["test"]),
    }

    # ------------------------------------------------------------------ #
    # 4. Metadata summary
    # ------------------------------------------------------------------ #
    meta = {
        "scenarios_total": len(per_dataset),
        "gnn_snapshots":   {k: len(v) for k, v in gnn_splits.items()},
        "temporal_windows": {k: len(v) for k, v in temp_splits.items()},
        "tabular_samples": {k: int(tabular_splits[k][0].shape[0])
                             for k in tabular_splits},
        "feature_dim": feature_dim,
        "n_nodes":     n_nodes,
        "train_scenarios": list({s["scenario"] for s in gnn_splits["train"]}),
        "val_scenarios":   list({s["scenario"] for s in gnn_splits["val"]}),
        "test_scenarios":  list({s["scenario"] for s in gnn_splits["test"]}),
    }

    log.info("Split summary: %s", meta)

    return {
        "gnn":         gnn_splits,
        "temporal":    temp_splits,
        "tabular":     tabular_splits,
        "feature_dim": feature_dim,
        "n_nodes":     n_nodes,
        "meta":        meta,
    }
