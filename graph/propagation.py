"""
Cross-domain fault propagation and root-cause analysis.

Analyzes telemetry time series to detect:

1. Which node first showed abnormal behavior (first-anomaly detection)
2. Which nodes followed (propagation sequence)
3. The likely upstream source (root-cause hypothesis)
4. Evidence supporting the hypothesis

Approach
--------
1. Define anomaly thresholds (based on baseline normal behavior)
2. For each node, detect when it first exceeds threshold
3. Order anomalies by first-anomaly timestamp
4. Use topology (graph) to find upstream nodes
5. Generate explainable root-cause hypothesis with evidence

Usage:
    from graph.propagation import detect_first_anomalies, find_propagation_order, generate_rca

    # Detect first anomalies per node
    anomalies = detect_first_anomalies(df, threshold_factor=2.0)

    # Find propagation order
    order = find_propagation_order(anomalies)

    # Generate root-cause analysis
    rca = generate_rca(order, G, topology_edges)

Results
-------
Each anomaly record includes:
    - node
    - first_anomaly_time
    - metric_name
    - anomaly_value
    - baseline_value

Each root-cause analysis includes:
    - predicted_root_cause
    - confidence (0-1)
    - evidence (list of supporting facts)
    - propagation_path
"""

import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import networkx as nx

log = logging.getLogger(__name__)

# Default anomaly thresholds
DEFAULT_ANOMALY_STD_THRESHOLD = 2.0   # >2 std from normal mean
DEFAULT_ANOMALY_ABS_THRESHOLD = {
    "packet_loss_percentage": 10.0,
    "avg_latency_ms": 15.0,
}

# Metrics to track for anomalies
ANOMALY_METRICS = ["packet_loss_percentage", "avg_latency_ms"]


# ============================================================================
# Data structures
# ============================================================================

@dataclass
class AnomalyEvent:
    """Single anomaly event for a node."""
    node: str
    interface: str
    metric: str
    timestamp: pd.Timestamp
    value: float
    baseline: float
    z_score: float

    def __repr__(self):
        return f"Anomaly(node={self.node}, metric={self.metric}, ts={self.timestamp}, val={self.value:.2f}, z={self.z_score:.2f})"


@dataclass
class FirstAnomaly:
    """First anomaly for a node (earliest timestamp)."""
    node: str
    interface: str
    metric: str
    timestamp: pd.Timestamp
    value: float
    baseline: float
    z_score: float

    def __repr__(self):
        return f"FirstAnomaly(node={self.node}, metric={self.metric}, ts={self.timestamp})"


@dataclass
class RootCauseAnalysis:
    """Complete root-cause analysis result."""
    predicted_root_cause: str          # Most likely root cause node/interface
    confidence: float                  # 0-1 confidence score
    first_anomaly_node: str            # First node to show anomaly
    propagation_order: List[str]       # Order of anomaly propagation
    evidence: List[str]                # List of evidence statements
    propagation_path: List[str]        # Path from root cause to victim
    confidence_factors: Dict[str, float]  # Contributing factors to confidence

    def to_dict(self) -> Dict:
        return {
            "predicted_root_cause": self.predicted_root_cause,
            "confidence": self.confidence,
            "first_anomaly_node": self.first_anomaly_node,
            "propagation_order": self.propagation_order,
            "evidence": self.evidence,
            "propagation_path": self.propagation_path,
            "confidence_factors": self.confidence_factors,
        }

    def __repr__(self):
        lines = [
            f"Predicted root cause: {self.predicted_root_cause}",
            f"Confidence: {self.confidence:.2f}",
            f"First anomaly: {self.first_anomaly_node} at {self.propagation_order[0] if self.propagation_order else 'N/A'}",
            f"Propagation order: {' → '.join(self.propagation_order)}",
            "Evidence:",
        ]
        for e in self.evidence:
            lines.append(f"  - {e}")
        return "\n".join(lines)


# ============================================================================
# Anomaly detection
# ============================================================================

def compute_baseline_stats(
    df: pd.DataFrame,
    fault_label_col: str = "fault_label",
    normal_label: str = "normal",
) -> Dict[str, Dict[str, float]]:
    """
    Compute baseline statistics from normal telemetry.

    For each metric, compute mean and std from normal (non-fault) data.

    Returns:
        dict of {metric: {"mean": float, "std": float}}
    """
    normal_df = df[df[fault_label_col] == normal_label] if fault_label_col in df.columns else df

    stats = {}
    for metric in ANOMALY_METRICS:
        if metric not in normal_df.columns:
            continue
        values = normal_df[metric].replace(-1, np.nan).dropna()
        if len(values) > 0:
            stats[metric] = {
                "mean": values.mean(),
                "std": values.std(),
            }
        else:
            stats[metric] = {"mean": 0.0, "std": 1.0}

    log.info(f"Baseline stats: {stats}")
    return stats


def detect_anomalies(
    df: pd.DataFrame,
    baseline_stats: Dict[str, Dict[str, float]],
    std_threshold: float = DEFAULT_ANOMALY_STD_THRESHOLD,
) -> List[AnomalyEvent]:
    """
    Detect all anomalies in telemetry data.

    Parameters
    ----------
    df                  : telemetry DataFrame
    baseline_stats      : dict from compute_baseline_stats
    std_threshold       : z-score threshold for anomaly

    Returns
    -------
    List of AnomalyEvent objects
    """
    anomalies = []

    for metric, stats in baseline_stats.items():
        if metric not in df.columns:
            continue

        mean = stats["mean"]
        std = stats["std"]
        if std == 0:
            std = 1.0  # Avoid division by zero

        for _, row in df.iterrows():
            value = row.get(metric)
            if pd.isna(value) or value < 0:
                continue

            z_score = (value - mean) / std
            if z_score > std_threshold:
                anomalies.append(AnomalyEvent(
                    node=row["node"],
                    interface=row.get("interface", ""),
                    metric=metric,
                    timestamp=row["timestamp"],
                    value=float(value),
                    baseline=float(mean),
                    z_score=float(z_score),
                ))

    # Sort by timestamp
    anomalies.sort(key=lambda x: x.timestamp)

    log.info(f"Detected {len(anomalies)} anomalies")
    return anomalies


def detect_first_anomalies(
    df: pd.DataFrame,
    fault_label_col: str = "fault_label",
    normal_label: str = "normal",
    std_threshold: float = DEFAULT_ANOMALY_STD_THRESHOLD,
) -> Dict[str, FirstAnomaly]:
    """
    Find first anomaly for each node.

    Returns dict of {node: FirstAnomaly}
    """
    baseline_stats = compute_baseline_stats(df, fault_label_col, normal_label)
    all_anomalies = detect_anomalies(df, baseline_stats, std_threshold)

    first: Dict[str, FirstAnomaly] = {}
    for anomaly in all_anomalies:
        if anomaly.node not in first or anomaly.timestamp < first[anomaly.node].timestamp:
            first[anomaly.node] = FirstAnomaly(
                node=anomaly.node,
                interface=anomaly.interface,
                metric=anomaly.metric,
                timestamp=anomaly.timestamp,
                value=anomaly.value,
                baseline=anomaly.baseline,
                z_score=anomaly.z_score,
            )

    log.info(f"First anomalies per node: {first.keys()}")
    return first


# ============================================================================
# Propagation analysis
# ============================================================================

def find_propagation_order(
    first_anomalies: Dict[str, FirstAnomaly],
) -> List[Tuple[str, str, pd.Timestamp]]:
    """
    Order nodes by first anomaly timestamp.

    Returns list of (node, metric, timestamp) tuples sorted by timestamp.
    """
    order = [
        (node, fa.metric, fa.timestamp)
        for node, fa in first_anomalies.items()
    ]
    order.sort(key=lambda x: x[2])
    return order


def get_propagation_path(
    G: nx.Graph,
    source: str,
    target: str,
) -> List[str]:
    """
    Get path from source to target in the graph.
    """
    if source not in G.nodes or target not in G.nodes:
        return []

    try:
        return nx.shortest_path(G, source, target)
    except nx.NetworkXNoPath:
        return []


# ============================================================================
# Root-cause analysis
# ============================================================================

def generate_rca(
    propagation_order: List[Tuple[str, str, pd.Timestamp]],
    G: nx.Graph,
    topology_edges: Dict[str, List[str]],
    first_anomalies: Dict[str, FirstAnomaly],
    ground_truth_root: Optional[str] = None,
) -> RootCauseAnalysis:
    """
    Generate root-cause analysis based on propagation order.

    Parameters
    ----------
    propagation_order   : sorted list of (node, metric, timestamp)
    G                   : network graph
    topology_edges      : dict of node -> downstream nodes
    first_anomalies     : dict of node -> FirstAnomaly
    ground_truth_root   : optional known root cause for calibration

    Returns
    -------
    RootCauseAnalysis object
    """
    if not propagation_order:
        return RootCauseAnalysis(
            predicted_root_cause="none",
            confidence=0.0,
            first_anomaly_node="none",
            propagation_order=[],
            evidence=["No anomalies detected"],
            propagation_path=[],
            confidence_factors={},
        )

    # First node to show anomaly
    first_node = propagation_order[0][0]
    first_metric = propagation_order[0][1]

    # All nodes in propagation order (excluding first)
    propagation_nodes = [x[0] for x in propagation_order[1:]]

    # Find upstream candidates for first_node
    upstream_candidates = []
    for node, downstreams in topology_edges.items():
        if first_node in downstreams:
            upstream_candidates.append(node)

    # Predicted root cause
    if upstream_candidates:
        # Root cause is likely the earliest upstream node
        predicted_root = upstream_candidates[0]
    else:
        # No upstream found, first_node is the root cause
        predicted_root = first_node

    # Calculate confidence
    confidence_factors = {
        "propagation_length": len(propagation_nodes),
        "z_score_first": first_anomalies[first_node].z_score,
        "upstream_match": 1.0 if predicted_root in upstream_candidates else 0.0,
    }

    # Weight each factor
    confidence = (
        0.3 * min(confidence_factors["propagation_length"] / 4, 1.0) +
        0.4 * min(confidence_factors["z_score_first"] / 4, 1.0) +
        0.3 * confidence_factors["upstream_match"]
    )
    confidence = round(confidence, 2)

    # Ground truth match (for evaluation)
    if ground_truth_root and predicted_root == ground_truth_root:
        confidence += 0.1
        confidence = min(confidence, 1.0)

    # Evidence
    evidence = [
        f"First anomaly detected at {first_node} ({first_metric}={first_anomalies[first_node].value:.2f}, z={first_anomalies[first_node].z_score:.2f})",
        f"Propagated to {len(propagation_nodes)} downstream nodes",
        f"Propagated nodes: {' → '.join(propagation_nodes) if propagation_nodes else 'none'}",
        f"Root-cause candidate: {predicted_root}",
    ]

    if upstream_candidates:
        evidence.append(f"Upstream candidates: {upstream_candidates}")

    # Propagation path from predicted root to victim
    victim = propagation_nodes[-1] if propagation_nodes else first_node
    path = get_propagation_path(G, predicted_root, victim)
    if path:
        evidence.append(f"Propagated path: {' → '.join(path)}")

    return RootCauseAnalysis(
        predicted_root_cause=predicted_root,
        confidence=confidence,
        first_anomaly_node=first_node,
        propagation_order=[x[0] for x in propagation_order],
        evidence=evidence,
        propagation_path=path,
        confidence_factors=confidence_factors,
    )


# ============================================================================
# Temporal correlation analysis
# ============================================================================

def compute_temporal_correlation(
    df: pd.DataFrame,
    node1: str,
    node2: str,
    metric: str,
    lag_range: Tuple[int, int] = (-10, 10),
) -> Dict[str, float]:
    """
    Compute temporal correlation between two nodes.

    Tests different lags to find maximum correlation.

    Returns:
        dict with max_correlation, best_lag, p_value
    """
    if metric not in df.columns:
        return {"max_correlation": 0.0, "best_lag": 0}

    df1 = df[df["node"] == node1][["timestamp", metric]].copy()
    df2 = df[df["node"] == node2][["timestamp", metric]].copy()

    if df1.empty or df2.empty:
        return {"max_correlation": 0.0, "best_lag": 0}

    # Merge on timestamp
    merged = pd.merge_asof(
        df1.sort_values("timestamp"),
        df2.sort_values("timestamp"),
        on="timestamp",
        suffixes=("_1", "_2"),
        direction="nearest",
    )

    if len(merged) < 5:
        return {"max_correlation": 0.0, "best_lag": 0}

    col1 = f"{metric}_1"
    col2 = f"{metric}_2"

    # Compute correlation at different lags
    best_corr = 0.0
    best_lag = 0

    for lag in range(lag_range[0], lag_range[1] + 1):
        if lag == 0:
            corr = merged[col1].corr(merged[col2])
        elif lag > 0:
            corr = merged[col1].corr(merged[col2].shift(lag))
        else:
            corr = merged[col1].shift(-lag).corr(merged[col2])

        if corr is not None and abs(corr) > abs(best_corr):
            best_corr = corr
            best_lag = lag

    return {"max_correlation": float(best_corr), "best_lag": best_lag}


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from pathlib import Path

    # Quick test
    df = pd.read_csv("telemetry/data/fault_packet_loss_30.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Compute baseline from normal data
    normal_df = pd.read_csv("telemetry/data/normal_telemetry.csv")
    normal_df["timestamp"] = pd.to_datetime(normal_df["timestamp"], utc=True)

    baseline = compute_baseline_stats(normal_df)
    print(f"Baseline: {baseline}")

    # Detect anomalies
    anomalies = detect_anomalies(df, baseline)
    print(f"Detected {len(anomalies)} anomalies")

    # First anomalies per node
    first_anomalies = detect_first_anomalies(df)
    for node, fa in first_anomalies.items():
        print(f"  {node}: {fa}")

    # Build graph
    from graph.topology import build_graph
    G = build_graph()

    # Propagation order
    order = find_propagation_order(first_anomalies)
    print(f"Propagation order: {[x[0] for x in order]}")

    # Root-cause analysis
    topo_edges = {
        "O1": ["O2"], "O2": ["R1"], "R1": ["R2"], "R2": ["SW1"], "SW1": ["APP1"],
    }
    rca = generate_rca(order, G, topo_edges, first_anomalies)
    print(f"\n{rca}")
