"""
evaluation/graph_ablations.py
================================
Workstream 4, Task [3.2] — Graph and temporal ablations.

Three graph structure ablations:
  no-graph      Replace A with the identity matrix (I).
                Each node only receives its own features — no message passing.

  shuffled-graph Randomly rewire edges while preserving in/out degree count.
                Tests whether the REAL topology adds value over arbitrary structure.

  real-graph    The actual topology adjacency (baseline).

Three temporal window length ablations:
  k = 1, 3, 5, 10  snapshots per temporal window.
  At k=1 the GRU reduces to a linear classifier on the current snapshot.

The ablations are designed to answer:
  "Does the real topology outperform no-graph and shuffled-graph?" (RQ1 graph claim)

Public API
----------
  build_ablation_adjacencies(A_real, node_order, seed)
      → {"real": A, "no_graph": I, "shuffled": A_shuffled}

  run_graph_ablations(gnn_samples, model_factory, train_fn, eval_fn)
      → {"real": metrics, "no_graph": metrics, "shuffled": metrics}

  run_window_ablations(gnn_samples, model_factory, window_lengths)
      → {k: metrics}
"""

import copy
import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Adjacency variants
# ─────────────────────────────────────────────────────────────────────────────

def build_ablation_adjacencies(
    A_real:     np.ndarray,
    node_order: List[str] = None,
    seed:       int = 42,
) -> Dict[str, np.ndarray]:
    """
    Build three adjacency matrices for the graph ablation experiment.

    Parameters
    ----------
    A_real      : (N, N) real normalised adjacency from topology
    node_order  : node names (used only for logging)
    seed        : random seed for shuffled-graph

    Returns
    -------
    {
      "real":     A_real (unchanged),
      "no_graph": identity matrix of same shape,
      "shuffled": randomly rewired adjacency preserving row-normalisation,
    }
    """
    N = A_real.shape[0]

    # --- no-graph: identity (self-loops only, no neighbourhood aggregation) ---
    A_identity = np.eye(N, dtype=np.float32)

    # --- shuffled-graph: random permutation of edge destinations --------
    rng = np.random.default_rng(seed)
    A_shuffled = np.zeros((N, N), dtype=np.float32)

    # Collect existing directed edges (non-diagonal entries in A_real > 0)
    src_rows, dst_cols = np.where(
        (A_real > 0) & (~np.eye(N, dtype=bool))
    )
    n_edges = len(src_rows)

    if n_edges > 0:
        # Randomly reassign destinations while keeping edge count
        new_dsts = rng.permutation(np.arange(N))[:n_edges]
        # Avoid self-loops in shuffled graph
        for i, (src, dst) in enumerate(zip(src_rows, new_dsts)):
            new_dst = dst
            if new_dst == src:
                # Swap with next available
                new_dst = (dst + 1) % N
            A_shuffled[src, new_dst] = 1.0

    # Add self-loops and row-normalise (match real topology convention)
    A_shuffled += np.eye(N, dtype=np.float32)
    row_sums = A_shuffled.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    A_shuffled = A_shuffled / row_sums

    log.info(
        "Ablation adjacencies built: N=%d, real_edges=%d, shuffled_edges=%d",
        N, n_edges, int((A_shuffled > 0).sum() - N),  # subtract self-loops
    )

    return {
        "real":     A_real.astype(np.float32),
        "no_graph": A_identity,
        "shuffled": A_shuffled,
    }


def _replace_adjacency(gnn_samples: List[Dict], A_new: np.ndarray) -> List[Dict]:
    """Return a copy of gnn_samples with every 'A' replaced by A_new."""
    return [dict(s, A=A_new) for s in gnn_samples]


def _replace_adjacency_temporal(
    temp_samples: List[Dict], A_new: np.ndarray
) -> List[Dict]:
    """Return a copy of temporal samples with every adjacency in As replaced."""
    out = []
    for s in temp_samples:
        new_s = dict(s)
        new_s["As"] = [A_new for _ in s["As"]]
        out.append(new_s)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Graph ablation runner
# ─────────────────────────────────────────────────────────────────────────────

def run_graph_ablations(
    gnn_samples:   List[Dict],
    model_factory: Callable,
    train_fn:      Callable,
    eval_fn:       Callable,
    seed:          int = 42,
) -> Dict[str, Dict]:
    """
    Run three graph ablations (real / no-graph / shuffled) on static GNN data.

    For each variant:
      1. Replace every snapshot's adjacency with the ablation version.
      2. Train a fresh model on the modified train samples.
      3. Evaluate on the modified test samples.

    Parameters
    ----------
    gnn_samples   : {"train": [...], "val": [...], "test": [...]} from splits["gnn"]
    model_factory : callable() → new untrained model
    train_fn      : callable(model, samples)
    eval_fn       : callable(model, samples) → metrics dict
    seed          : RNG seed for shuffled adjacency

    Returns
    -------
    {"real": metrics, "no_graph": metrics, "shuffled": metrics}
    """
    if isinstance(gnn_samples, dict):
        train = gnn_samples.get("train", [])
        test  = gnn_samples.get("test",  []) or gnn_samples.get("val", [])
    else:
        raise ValueError("gnn_samples must be the gnn split dict with train/val/test keys")

    if not train:
        log.warning("run_graph_ablations: empty train set")
        return {}

    # Pick a representative A_real from first training snapshot
    A_real = train[0]["A"]
    adjacencies = build_ablation_adjacencies(A_real, seed=seed)

    results: Dict[str, Dict] = {}

    for variant_name, A_variant in adjacencies.items():
        log.info("  Graph ablation: %s", variant_name)

        train_v = _replace_adjacency(train, A_variant)
        test_v  = _replace_adjacency(test,  A_variant)

        model = model_factory()
        try:
            train_fn(model, train_v)
            m = eval_fn(model, test_v)
        except Exception as exc:
            log.warning("  Ablation '%s' failed: %s", variant_name, exc)
            m = {"error": str(exc), "f1": 0.0}

        results[variant_name] = m
        log.info(
            "  %s: F1=%.4f  prec=%.4f  rec=%.4f",
            variant_name,
            m.get("f1",        0.0),
            m.get("precision", 0.0),
            m.get("recall",    0.0),
        )

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Window-length ablation runner
# ─────────────────────────────────────────────────────────────────────────────

def run_window_ablations(
    gnn_samples:    Dict,
    model_factory:  Callable,
    train_fn:       Callable,
    eval_fn:        Callable,
    window_lengths: List[int] = None,
) -> Dict[int, Dict]:
    """
    Train and evaluate a temporal model for each window length k.

    For each k, the temporal dataset is rebuilt from the GNN snapshots using
    stride = k (non-overlapping windows), then a fresh model is trained.

    Parameters
    ----------
    gnn_samples    : splits["gnn"] dict with train/val/test snapshot lists
    model_factory  : callable() → new untrained temporal model
    train_fn       : callable(model, temporal_samples)
    eval_fn        : callable(model, temporal_samples) → metrics dict
    window_lengths : list of k values to test (default [1, 3, 5, 10])

    Returns
    -------
    {k: metrics_dict}
    """
    from graph.temporal_gnn import build_temporal_dataset

    if window_lengths is None:
        window_lengths = [1, 3, 5, 10]

    train_snaps = gnn_samples.get("train", [])
    test_snaps  = gnn_samples.get("test",  []) or gnn_samples.get("val", [])

    results: Dict[int, Dict] = {}

    for k in window_lengths:
        log.info("  Window ablation: k=%d", k)

        # Non-overlapping temporal windows
        train_w = build_temporal_dataset(train_snaps, window_len=k, step=k)
        test_w  = build_temporal_dataset(test_snaps,  window_len=k, step=k)

        if not train_w:
            log.warning("  k=%d: empty training windows — skipping", k)
            results[k] = {"skipped": True, "f1": 0.0}
            continue
        if not test_w:
            log.warning("  k=%d: empty test windows — skipping", k)
            results[k] = {"skipped": True, "f1": 0.0}
            continue

        model = model_factory()
        try:
            train_fn(model, train_w)
            m = eval_fn(model, test_w)
        except Exception as exc:
            log.warning("  k=%d failed: %s", k, exc)
            m = {"error": str(exc), "f1": 0.0}

        results[k] = m
        log.info(
            "  k=%d: F1=%.4f  prec=%.4f  rec=%.4f  windows(train=%d, test=%d)",
            k, m.get("f1", 0.0), m.get("precision", 0.0), m.get("recall", 0.0),
            len(train_w), len(test_w),
        )

    return results
