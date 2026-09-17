"""
Cross-domain fault propagation and root-cause analysis.

Analyzes telemetry time series to detect:
1. Which node first showed abnormal behaviour (first-anomaly detection)
2. Which nodes followed (propagation sequence)
3. The likely upstream root cause
4. Evidence supporting the hypothesis

Extended for Phase 4:
- Temporal correlation analysis (lagged cross-correlation)
- Propagation speed estimation
- Confidence scoring per propagation path
- Per-window anomaly scoring for the temporal GNN

Usage:
    from graph.propagation import (
        detect_first_anomalies,
        find_propagation_order,
        generate_rca,
        build_propagation_graph,
        score_propagation_sequence,
    )
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import networkx as nx
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

# ============================================================================
# Thresholds and metric configuration
# ============================================================================

DEFAULT_ANOMALY_STD_THRESHOLD: float = 2.0
DEFAULT_ANOMALY_ABS: Dict[str, float] = {
    "packet_loss_percentage": 10.0,
    "avg_latency_ms": 15.0,
}

ANOMALY_METRICS: List[str] = [
    "packet_loss_percentage",
    "avg_latency_ms",
    "delta_rx_errors",
    "delta_tx_errors",
    "rx_errors_rate",
    "tx_errors_rate",
]


# ============================================================================
# Data structures
# ============================================================================

@dataclass
class AnomalyEvent:
    """Single point-in-time anomaly for one node/metric."""
    node: str
    interface: str
    metric: str
    timestamp: pd.Timestamp
    value: float
    baseline: float
    z_score: float

    def __repr__(self) -> str:
        return (
            f"Anomaly(node={self.node}, metric={self.metric}, "
            f"ts={self.timestamp}, val={self.value:.2f}, z={self.z_score:.2f})"
        )


@dataclass
class FirstAnomaly:
    """Earliest anomaly event for a node."""
    node: str
    interface: str
    metric: str
    timestamp: pd.Timestamp
    value: float
    baseline: float
    z_score: float

    def __repr__(self) -> str:
        return (
            f"FirstAnomaly(node={self.node}, metric={self.metric}, "
            f"ts={self.timestamp})"
        )


@dataclass
class PropagationLink:
    """Directed propagation link between two nodes."""
    source: str
    target: str
    delay_seconds: float        # time lag from source anomaly to target anomaly
    correlation: float          # cross-correlation coefficient
    confidence: float           # 0-1 confidence this link is causal

    def __repr__(self) -> str:
        return (
            f"PropLink({self.source}→{self.target}, "
            f"delay={self.delay_seconds:.1f}s, corr={self.correlation:.2f}, "
            f"conf={self.confidence:.2f})"
        )


@dataclass
class RootCauseAnalysis:
    """Complete root-cause analysis result."""
    predicted_root_cause: str
    confidence: float
    first_anomaly_node: str
    propagation_order: List[str]
    evidence: List[str]
    propagation_path: List[str]
    confidence_factors: Dict[str, float]
    propagation_links: List[PropagationLink] = field(default_factory=list)
    anomaly_timestamps: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "predicted_root_cause":  self.predicted_root_cause,
            "confidence":            self.confidence,
            "first_anomaly_node":    self.first_anomaly_node,
            "propagation_order":     self.propagation_order,
            "evidence":              self.evidence,
            "propagation_path":      self.propagation_path,
            "confidence_factors":    self.confidence_factors,
            "propagation_links": [
                {
                    "source": l.source, "target": l.target,
                    "delay_seconds": l.delay_seconds,
                    "correlation": l.correlation,
                    "confidence": l.confidence,
                }
                for l in self.propagation_links
            ],
            "anomaly_timestamps": self.anomaly_timestamps,
        }

    def __repr__(self) -> str:
        lines = [
            f"Predicted root cause : {self.predicted_root_cause}",
            f"Confidence           : {self.confidence:.2f}",
            f"First anomaly node   : {self.first_anomaly_node}",
            f"Propagation order    : {' → '.join(self.propagation_order)}",
            "Evidence:",
        ]
        for e in self.evidence:
            lines.append(f"  - {e}")
        return "\n".join(lines)


# ============================================================================
# Baseline statistics
# ============================================================================

def compute_baseline_stats(
    df: pd.DataFrame,
    fault_label_col: str = "fault_label",
    normal_label: str = "normal",
    metrics: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute per-metric mean and std from normal (non-fault) telemetry.

    Parameters
    ----------
    df              : combined telemetry DataFrame
    fault_label_col : column that indicates fault condition
    normal_label    : label value that means "no fault"
    metrics         : list of metric columns; defaults to ANOMALY_METRICS

    Returns
    -------
    {metric: {"mean": float, "std": float, "n": int}}
    """
    if metrics is None:
        metrics = ANOMALY_METRICS

    if fault_label_col in df.columns:
        normal_df = df[df[fault_label_col] == normal_label]
    else:
        normal_df = df

    stats: Dict[str, Dict[str, float]] = {}
    for metric in metrics:
        if metric not in normal_df.columns:
            continue
        values = normal_df[metric].replace(-1, np.nan).dropna()
        if len(values) > 0:
            stats[metric] = {
                "mean": float(values.mean()),
                "std":  float(values.std()) if values.std() > 0 else 1.0,
                "n":    int(len(values)),
            }
        else:
            stats[metric] = {"mean": 0.0, "std": 1.0, "n": 0}

    log.debug("Baseline stats: %s", stats)
    return stats


# ============================================================================
# Anomaly detection
# ============================================================================

def detect_anomalies(
    df: pd.DataFrame,
    baseline_stats: Dict[str, Dict[str, float]],
    std_threshold: float = DEFAULT_ANOMALY_STD_THRESHOLD,
) -> List[AnomalyEvent]:
    """
    Detect all anomaly events in telemetry data.

    An event is generated whenever a metric exceeds `std_threshold` standard
    deviations above its baseline mean.

    Returns a list sorted by timestamp.
    """
    anomalies: List[AnomalyEvent] = []

    for metric, stats in baseline_stats.items():
        if metric not in df.columns:
            continue

        mean = stats["mean"]
        std  = max(stats["std"], 1e-6)

        for _, row in df.iterrows():
            value = row.get(metric)
            if pd.isna(value) or value < 0:
                continue
            z_score = (float(value) - mean) / std
            if z_score > std_threshold:
                anomalies.append(AnomalyEvent(
                    node=str(row.get("node", "unknown")),
                    interface=str(row.get("interface", "")),
                    metric=metric,
                    timestamp=row["timestamp"],
                    value=float(value),
                    baseline=float(mean),
                    z_score=float(z_score),
                ))

    anomalies.sort(key=lambda x: x.timestamp)
    log.info("Detected %d anomaly events", len(anomalies))
    return anomalies


def detect_first_anomalies(
    df: pd.DataFrame,
    fault_label_col: str = "fault_label",
    normal_label: str = "normal",
    std_threshold: float = DEFAULT_ANOMALY_STD_THRESHOLD,
    metrics: Optional[List[str]] = None,
) -> Dict[str, FirstAnomaly]:
    """
    Find the earliest anomaly event per node.

    Returns {node_name: FirstAnomaly}.
    """
    baseline_stats = compute_baseline_stats(df, fault_label_col, normal_label, metrics)
    all_anomalies  = detect_anomalies(df, baseline_stats, std_threshold)

    first: Dict[str, FirstAnomaly] = {}
    for ev in all_anomalies:
        if ev.node not in first or ev.timestamp < first[ev.node].timestamp:
            first[ev.node] = FirstAnomaly(
                node=ev.node,
                interface=ev.interface,
                metric=ev.metric,
                timestamp=ev.timestamp,
                value=ev.value,
                baseline=ev.baseline,
                z_score=ev.z_score,
            )

    log.info("First anomalies per node: %s", list(first.keys()))
    return first


def compute_node_anomaly_scores(
    df: pd.DataFrame,
    baseline_stats: Dict[str, Dict[str, float]],
    std_threshold: float = DEFAULT_ANOMALY_STD_THRESHOLD,
    time_col: str = "timestamp",
    node_col: str = "node",
    window_size: str = "10s",
) -> pd.DataFrame:
    """
    Compute a scalar anomaly score per (node, time-window).

    The score = mean z-score across all anomalous metrics in the window.
    This is used as a node-level label / supervision signal for the GNN.

    Returns a DataFrame with columns: [window_start, node, anomaly_score, is_anomaly]
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
        df[time_col] = pd.to_datetime(df[time_col], utc=True)

    records = []
    df = df.set_index(time_col)

    for win_start, group in df.resample(window_size):
        if group.empty:
            continue
        group = group.reset_index()
        for node, node_group in group.groupby(node_col):
            z_scores = []
            for metric, stats in baseline_stats.items():
                if metric not in node_group.columns:
                    continue
                vals = node_group[metric].replace(-1, np.nan).dropna()
                if vals.empty:
                    continue
                mean, std = stats["mean"], max(stats["std"], 1e-6)
                z = (vals.mean() - mean) / std
                z_scores.append(max(0.0, float(z)))

            score = float(np.mean(z_scores)) if z_scores else 0.0
            records.append({
                "window_start": win_start,
                "node": node,
                "anomaly_score": score,
                "is_anomaly": int(score >= std_threshold),
            })

    result = pd.DataFrame(records)
    log.info(
        "Computed anomaly scores: %d windows × nodes, anomaly rate=%.1f%%",
        len(result),
        100.0 * result["is_anomaly"].mean() if len(result) > 0 else 0.0,
    )
    return result


# ============================================================================
# Propagation order and speed
# ============================================================================

def find_propagation_order(
    first_anomalies: Dict[str, FirstAnomaly],
) -> List[Tuple[str, str, pd.Timestamp]]:
    """
    Sort nodes by first-anomaly timestamp.

    Returns list of (node, metric, timestamp) in ascending time order.
    """
    order = [
        (node, fa.metric, fa.timestamp)
        for node, fa in first_anomalies.items()
    ]
    order.sort(key=lambda x: x[2])
    return order


def estimate_propagation_speed(
    first_anomalies: Dict[str, FirstAnomaly],
    G: nx.DiGraph,
) -> Dict[Tuple[str, str], float]:
    """
    Estimate propagation speed (seconds per hop) between adjacent nodes.

    Returns {(node_a, node_b): delay_seconds} for each edge present in G
    where both endpoints have anomaly timestamps.
    """
    speeds: Dict[Tuple[str, str], float] = {}
    for src, dst in G.edges():
        if src in first_anomalies and dst in first_anomalies:
            t_src = first_anomalies[src].timestamp
            t_dst = first_anomalies[dst].timestamp
            delay = (t_dst - t_src).total_seconds()
            speeds[(src, dst)] = delay
    return speeds


def get_propagation_path(G: nx.Graph, source: str, target: str) -> List[str]:
    """Shortest path from source to target; empty list if unreachable."""
    if source not in G.nodes or target not in G.nodes:
        return []
    try:
        return nx.shortest_path(G, source, target)
    except nx.NetworkXNoPath:
        return []


# ============================================================================
# Temporal correlation
# ============================================================================

def compute_temporal_correlation(
    df: pd.DataFrame,
    node1: str,
    node2: str,
    metric: str,
    lag_range: Tuple[int, int] = (-10, 10),
) -> Dict[str, float]:
    """
    Compute cross-correlation between two nodes for a given metric.

    Tests integer lags in `lag_range` (rows, not seconds) and returns
    the lag that maximises |correlation|.

    Returns {max_correlation, best_lag}
    """
    if metric not in df.columns:
        return {"max_correlation": 0.0, "best_lag": 0}

    df1 = df[df["node"] == node1][["timestamp", metric]].sort_values("timestamp")
    df2 = df[df["node"] == node2][["timestamp", metric]].sort_values("timestamp")

    if df1.empty or df2.empty:
        return {"max_correlation": 0.0, "best_lag": 0}

    merged = pd.merge_asof(
        df1, df2, on="timestamp",
        suffixes=("_1", "_2"),
        direction="nearest",
    )

    if len(merged) < 5:
        return {"max_correlation": 0.0, "best_lag": 0}

    col1, col2 = f"{metric}_1", f"{metric}_2"
    best_corr, best_lag = 0.0, 0

    for lag in range(lag_range[0], lag_range[1] + 1):
        s1 = merged[col1]
        s2 = merged[col2].shift(lag) if lag >= 0 else merged[col2].shift(lag)
        corr = s1.corr(s2)
        if corr is not None and not np.isnan(corr) and abs(corr) > abs(best_corr):
            best_corr, best_lag = corr, lag

    return {"max_correlation": float(best_corr), "best_lag": best_lag}


def compute_all_pairwise_correlations(
    df: pd.DataFrame,
    nodes: List[str],
    metric: str = "packet_loss_percentage",
    lag_range: Tuple[int, int] = (-5, 5),
) -> pd.DataFrame:
    """
    Compute pairwise temporal correlations for all node pairs.

    Returns a DataFrame with columns: [node1, node2, max_correlation, best_lag]
    """
    records = []
    for i, n1 in enumerate(nodes):
        for n2 in nodes[i + 1:]:
            result = compute_temporal_correlation(df, n1, n2, metric, lag_range)
            records.append({
                "node1": n1,
                "node2": n2,
                "max_correlation": result["max_correlation"],
                "best_lag": result["best_lag"],
            })
    return pd.DataFrame(records)


# ============================================================================
# Propagation graph construction
# ============================================================================

def build_propagation_graph(
    first_anomalies: Dict[str, FirstAnomaly],
    G: nx.DiGraph,
    correlation_threshold: float = 0.3,
) -> nx.DiGraph:
    """
    Build a directed propagation graph weighted by temporal correlation.

    Each edge (u, v) is added if:
    - (u, v) is an edge in the topology G
    - Both u and v have recorded anomalies
    - u's anomaly precedes v's (causal direction)

    Edge attributes: delay_seconds, confidence
    """
    P = nx.DiGraph()

    # Add all anomaly nodes
    for node, fa in first_anomalies.items():
        P.add_node(node, first_anomaly_ts=str(fa.timestamp), z_score=fa.z_score)

    # Add edges where topology and temporal order agree
    for src, dst in G.edges():
        if src not in first_anomalies or dst not in first_anomalies:
            continue
        t_src = first_anomalies[src].timestamp
        t_dst = first_anomalies[dst].timestamp

        if t_src <= t_dst:   # causal direction: src before dst
            delay = (t_dst - t_src).total_seconds()
            conf  = min(1.0, 1.0 / (1.0 + delay / 60.0))   # decays with delay
            P.add_edge(src, dst, delay_seconds=delay, confidence=conf)

    log.info(
        "Propagation graph: %d nodes, %d causal edges",
        P.number_of_nodes(), P.number_of_edges(),
    )
    return P


def score_propagation_sequence(
    propagation_order: List[Tuple[str, str, pd.Timestamp]],
    G: nx.DiGraph,
    first_anomalies: Dict[str, FirstAnomaly],
) -> List[PropagationLink]:
    """
    Score each adjacent pair in the propagation sequence.

    Returns a list of PropagationLink objects for the most likely
    propagation chain.
    """
    links: List[PropagationLink] = []

    for i in range(len(propagation_order) - 1):
        n1, _, t1 = propagation_order[i]
        n2, _, t2 = propagation_order[i + 1]

        delay = (t2 - t1).total_seconds()

        # Is there a topology edge?
        topology_match = 1.0 if G.has_edge(n1, n2) else 0.5

        # z-score of target node anomaly
        z_score = first_anomalies[n2].z_score if n2 in first_anomalies else 0.0

        # Confidence: topology match + anomaly strength + proximity
        conf = (
            0.5 * topology_match
            + 0.3 * min(z_score / 5.0, 1.0)
            + 0.2 * (1.0 / (1.0 + delay / 30.0))
        )

        links.append(PropagationLink(
            source=n1, target=n2,
            delay_seconds=delay,
            correlation=0.0,         # filled in later if correlation is computed
            confidence=round(conf, 3),
        ))

    return links


# ============================================================================
# Root-cause analysis
# ============================================================================

def generate_rca(
    propagation_order: List[Tuple[str, str, pd.Timestamp]],
    G: nx.DiGraph,
    topology_edges: Dict[str, List[str]],
    first_anomalies: Dict[str, FirstAnomaly],
    ground_truth_root: Optional[str] = None,
) -> RootCauseAnalysis:
    """
    Generate a root-cause analysis from propagation evidence.

    Algorithm
    ---------
    1. The first node in propagation_order is the primary candidate.
    2. If that node has no upstream in the topology, it IS the root.
    3. Otherwise, check upstream nodes — if they also have anomalies but
       with LATER timestamps, still call first_node the root.
    4. Compute confidence from: propagation length, z-score, topology match.

    Parameters
    ----------
    propagation_order   : sorted [(node, metric, timestamp)] from find_propagation_order
    G                   : topology graph
    topology_edges      : downstream adjacency dict
    first_anomalies     : {node: FirstAnomaly}
    ground_truth_root   : optional known root for confidence calibration

    Returns
    -------
    RootCauseAnalysis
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

    first_node, first_metric, _ = propagation_order[0]
    propagation_nodes = [x[0] for x in propagation_order[1:]]

    # Identify upstream candidates in topology
    upstream_candidates = [
        node for node, downstreams in topology_edges.items()
        if first_node in downstreams
    ]

    # Predicted root cause
    if upstream_candidates:
        # Prefer upstream nodes that do NOT appear in propagation (i.e., fault origin)
        non_propagated_upstream = [
            n for n in upstream_candidates
            if n not in [x[0] for x in propagation_order]
        ]
        predicted_root = (
            non_propagated_upstream[0] if non_propagated_upstream
            else upstream_candidates[0]
        )
    else:
        predicted_root = first_node

    # Confidence factors
    fa = first_anomalies.get(first_node)
    z_first = fa.z_score if fa else 0.0

    confidence_factors = {
        "propagation_length": float(len(propagation_nodes)),
        "z_score_first":      float(z_first),
        "upstream_match":     1.0 if predicted_root in upstream_candidates else 0.0,
        "topology_connected": 1.0 if G.has_edge(predicted_root, first_node) else 0.0,
    }

    confidence = (
        0.25 * min(confidence_factors["propagation_length"] / 4.0, 1.0)
        + 0.35 * min(confidence_factors["z_score_first"] / 5.0, 1.0)
        + 0.25 * confidence_factors["upstream_match"]
        + 0.15 * confidence_factors["topology_connected"]
    )

    # Bonus if ground truth matches
    if ground_truth_root and predicted_root == ground_truth_root:
        confidence = min(1.0, confidence + 0.1)

    confidence = round(confidence, 3)

    # Evidence statements
    evidence = [
        f"First anomaly at node '{first_node}' "
        f"(metric={first_metric}, z={z_first:.2f})",
        f"Anomaly propagated to {len(propagation_nodes)} downstream node(s)",
    ]
    if propagation_nodes:
        evidence.append(f"Propagation sequence: {' → '.join([first_node] + propagation_nodes)}")
    if upstream_candidates:
        evidence.append(f"Topology upstream candidates for '{first_node}': {upstream_candidates}")
    evidence.append(f"Predicted root cause: '{predicted_root}' (confidence={confidence:.2f})")

    # Propagation links
    links = score_propagation_sequence(propagation_order, G, first_anomalies)

    # Propagation path from predicted root to last affected node
    victim = propagation_nodes[-1] if propagation_nodes else first_node
    path   = get_propagation_path(G, predicted_root, victim)
    if path:
        evidence.append(f"Topology path: {' → '.join(path)}")

    # Anomaly timestamps
    anomaly_timestamps = {
        node: str(fa.timestamp)
        for node, fa in first_anomalies.items()
    }

    return RootCauseAnalysis(
        predicted_root_cause=predicted_root,
        confidence=confidence,
        first_anomaly_node=first_node,
        propagation_order=[x[0] for x in propagation_order],
        evidence=evidence,
        propagation_path=path,
        confidence_factors=confidence_factors,
        propagation_links=links,
        anomaly_timestamps=anomaly_timestamps,
    )


# ============================================================================
# Main (quick smoke test)
# ============================================================================

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from pathlib import Path
    from graph.topology import build_graph, TOPOLOGY_DOWNSTREAM

    # Load fault data
    df_fault  = pd.read_csv("telemetry/data/fault_packet_loss_30.csv")
    df_normal = pd.read_csv("telemetry/data/normal_telemetry.csv")

    for d in [df_fault, df_normal]:
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)

    df_all = pd.concat([df_normal, df_fault], ignore_index=True)

    # Baseline from normal data
    baseline = compute_baseline_stats(df_all)
    print("Baseline:", baseline)

    # First anomalies
    fa = detect_first_anomalies(df_all)
    for node, ev in fa.items():
        print(f"  {ev}")

    # Build topology graph
    G = build_graph()

    # Propagation order
    order = find_propagation_order(fa)
    print("Propagation order:", [x[0] for x in order])

    # Propagation graph
    P = build_propagation_graph(fa, G)
    print("Propagation graph edges:", list(P.edges(data=True)))

    # RCA
    rca = generate_rca(order, G, TOPOLOGY_DOWNSTREAM, fa)
    print("\n", rca)
