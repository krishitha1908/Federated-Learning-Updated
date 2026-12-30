"""
Network topology graph construction and analysis.

Constructs a NetworkX graph from the Containerlab topology file,
attaches telemetry as node attributes, and provides utilities for:

- Graph creation from phase1.clab.yml
- Node and edge attributes (telemetry, labels)
- Time-windowed graph construction (for temporal GNN)
- Path analysis between nodes
- Adjacency matrix extraction for GNN input
- Node feature matrix extraction

Topology structure (from phase1.clab.yml)
------------------------------------------
O1 → O2 → R1 → R2 → SW1 → APP1

Domains:
    O1, O2  : optical
    R1, R2  : ip-mpls
    SW1     : datacentre
    APP1    : application
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import networkx as nx
import numpy as np
import pandas as pd

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    logging.warning("PyYAML not installed. Install with: pip install pyyaml")

log = logging.getLogger(__name__)

# ============================================================================
# Static topology definitions
# ============================================================================

# Canonical node ordering (used to produce consistent adjacency matrices)
NODE_ORDER = ["O1", "O2", "R1", "R2", "SW1", "APP1"]

# Default topology edges (directed: upstream → downstream)
DEFAULT_EDGES: List[Tuple[str, str]] = [
    ("O1",  "O2"),
    ("O2",  "R1"),
    ("R1",  "R2"),
    ("R2",  "SW1"),
    ("SW1", "APP1"),
]

# Downstream adjacency map (used by propagation analysis)
TOPOLOGY_DOWNSTREAM: Dict[str, List[str]] = {
    "O1":   ["O2"],
    "O2":   ["R1"],
    "R1":   ["R2"],
    "R2":   ["SW1"],
    "SW1":  ["APP1"],
    "APP1": [],
}

# Node metadata
NODE_LABELS: Dict[str, Dict] = {
    "O1":   {"domain": "optical",      "role": "optical-node", "layer": 0},
    "O2":   {"domain": "optical",      "role": "optical-node", "layer": 0},
    "R1":   {"domain": "ip-mpls",      "role": "router",       "layer": 1},
    "R2":   {"domain": "ip-mpls",      "role": "router",       "layer": 1},
    "SW1":  {"domain": "datacentre",   "role": "switch",       "layer": 2},
    "APP1": {"domain": "application",  "role": "application",  "layer": 3},
}

NODE_IPS: Dict[str, str] = {
    "O1":   "10.0.1.1",
    "O2":   "10.0.1.2",
    "R1":   "10.0.2.2",
    "R2":   "10.0.3.2",
    "SW1":  "10.0.4.2",
    "APP1": "10.0.5.2",
}

# Numeric domain encoding (for GNN node features)
DOMAIN_ENCODING: Dict[str, int] = {
    "optical":     0,
    "ip-mpls":     1,
    "datacentre":  2,
    "application": 3,
}

ROLE_ENCODING: Dict[str, int] = {
    "optical-node": 0,
    "router":       1,
    "switch":       2,
    "application":  3,
}

# Telemetry features used as node features for GNN
GNN_NODE_FEATURES = [
    "packet_loss_percentage",
    "avg_latency_ms",
    "cpu_load",
    "delta_rx_packets",
    "delta_tx_packets",
    "delta_rx_errors",
    "delta_tx_errors",
    "rx_packets_per_second",
    "tx_packets_per_second",
]


# ============================================================================
# Topology loading
# ============================================================================

def load_topology(path: Path) -> Dict:
    """Load topology YAML file."""
    if not YAML_AVAILABLE:
        raise ImportError("PyYAML required: pip install pyyaml")

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Topology file not found: {path}")

    with open(path) as fh:
        data = yaml.safe_load(fh)

    log.info(f"Loaded topology from {path}")
    return data


def parse_topology(topo_data: Dict) -> Dict[str, Dict]:
    """
    Parse topology YAML into a simplified node → attributes dict.
    Falls back to NODE_LABELS if YAML parsing fails.
    """
    nodes = {}
    topo_nodes = topo_data.get("topology", {}).get("nodes", {})

    for node_name, node_attrs in topo_nodes.items():
        labels = node_attrs.get("labels", {})
        meta = NODE_LABELS.get(node_name, {})
        nodes[node_name] = {
            "kind":   node_attrs.get("kind", "linux"),
            "image":  node_attrs.get("image", "alpine:latest"),
            "domain": labels.get("domain", meta.get("domain", "unknown")),
            "role":   labels.get("role",   meta.get("role",   "unknown")),
            "layer":  meta.get("layer", -1),
            "ip":     NODE_IPS.get(node_name, "unknown"),
        }

    # If YAML had no nodes section, fall back to static table
    if not nodes:
        log.warning("No nodes found in YAML, using static NODE_LABELS table")
        nodes = {
            name: {**attrs, "ip": NODE_IPS.get(name, "unknown")}
            for name, attrs in NODE_LABELS.items()
        }

    return nodes


# ============================================================================
# Graph construction
# ============================================================================

def build_graph(
    nodes: Optional[Dict] = None,
    edges: Optional[List[Tuple[str, str]]] = None,
    bidirectional: bool = False,
) -> nx.DiGraph:
    """
    Build a directed NetworkX graph from topology data.

    Parameters
    ----------
    nodes           : node_name → attribute dict; defaults to NODE_LABELS
    edges           : list of (from, to) tuples; defaults to DEFAULT_EDGES
    bidirectional   : if True, also add reverse edges (undirected flavour)

    Returns
    -------
    nx.DiGraph with node and edge attributes set
    """
    if nodes is None:
        nodes = {
            name: {**attrs, "ip": NODE_IPS.get(name, "unknown")}
            for name, attrs in NODE_LABELS.items()
        }
    if edges is None:
        edges = DEFAULT_EDGES

    G = nx.DiGraph()

    for node_name, attrs in nodes.items():
        G.add_node(
            node_name,
            domain=attrs.get("domain", "unknown"),
            role=attrs.get("role",   "unknown"),
            layer=attrs.get("layer", -1),
            ip=attrs.get("ip",       "unknown"),
            domain_enc=DOMAIN_ENCODING.get(attrs.get("domain", ""), -1),
            role_enc=ROLE_ENCODING.get(attrs.get("role", ""), -1),
            node_idx=NODE_ORDER.index(node_name) if node_name in NODE_ORDER else -1,
        )

    for src, dst in edges:
        G.add_edge(src, dst, weight=1.0)
        if bidirectional:
            G.add_edge(dst, src, weight=1.0)

    log.info(
        "Built graph: %d nodes, %d edges, directed=%s",
        G.number_of_nodes(), G.number_of_edges(), G.is_directed(),
    )
    return G


def add_telemetry_to_graph(
    G: nx.Graph,
    telemetry_df: pd.DataFrame,
    time_col: str = "timestamp",
    node_col: str = "node",
    feature_cols: Optional[List[str]] = None,
) -> nx.Graph:
    """
    Attach the latest telemetry snapshot as node attributes.

    Parameters
    ----------
    G               : graph to enrich
    telemetry_df    : DataFrame with columns including node and timestamp
    time_col        : timestamp column name
    node_col        : node identifier column name
    feature_cols    : columns to attach; None → all numeric columns

    Returns
    -------
    Graph with telemetry values added to node attribute dicts
    """
    if feature_cols is None:
        feature_cols = [
            c for c in telemetry_df.columns
            if pd.api.types.is_numeric_dtype(telemetry_df[c])
            and c not in (time_col, node_col)
        ]

    # Sort and take latest row per node
    df_sorted = telemetry_df.sort_values(time_col)
    latest = df_sorted.groupby(node_col).last().reset_index()

    added = 0
    for _, row in latest.iterrows():
        node = row[node_col]
        if node in G.nodes:
            for col in feature_cols:
                if col in row.index and pd.notna(row[col]):
                    G.nodes[node][col] = float(row[col])
            added += 1

    log.info("Added telemetry attributes to %d/%d nodes", added, G.number_of_nodes())
    return G


# ============================================================================
# Adjacency & feature matrices for GNN
# ============================================================================

def get_adjacency_matrix(
    G: nx.DiGraph,
    node_order: Optional[List[str]] = None,
    add_self_loops: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """
    Extract the adjacency matrix in a fixed node order.

    Parameters
    ----------
    G               : directed graph
    node_order      : canonical ordering of nodes; defaults to NODE_ORDER
    add_self_loops  : add I to A before normalisation (standard GCN trick)
    normalize       : row-normalise A (D^{-1} A) for message passing

    Returns
    -------
    numpy array of shape (N, N)
    """
    if node_order is None:
        node_order = [n for n in NODE_ORDER if n in G.nodes]

    N = len(node_order)
    idx = {n: i for i, n in enumerate(node_order)}

    A = np.zeros((N, N), dtype=np.float32)
    for src, dst in G.edges():
        if src in idx and dst in idx:
            A[idx[src], idx[dst]] = G[src][dst].get("weight", 1.0)

    if add_self_loops:
        A += np.eye(N, dtype=np.float32)

    if normalize:
        row_sums = A.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0          # avoid div-by-zero
        A = A / row_sums

    return A


def get_node_feature_matrix(
    G: nx.DiGraph,
    node_order: Optional[List[str]] = None,
    feature_keys: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Build the node feature matrix X of shape (N, F).

    Base features always included:
        - domain_enc  (integer encoding)
        - role_enc    (integer encoding)
        - layer       (topological depth 0-3)

    Telemetry features included if present on nodes:
        - packet_loss_percentage, avg_latency_ms, cpu_load, etc.

    Parameters
    ----------
    G               : graph with node attributes (telemetry already attached)
    node_order      : canonical node ordering
    feature_keys    : explicit list of telemetry features to include

    Returns
    -------
    (X, feature_names) — numpy float32 array + list of feature names
    """
    if node_order is None:
        node_order = [n for n in NODE_ORDER if n in G.nodes]

    if feature_keys is None:
        feature_keys = GNN_NODE_FEATURES

    # Structural features always present
    base_keys = ["domain_enc", "role_enc", "layer"]
    all_keys = base_keys + feature_keys

    N = len(node_order)
    F = len(all_keys)

    X = np.zeros((N, F), dtype=np.float32)
    used_keys = []

    for f_idx, key in enumerate(all_keys):
        col_vals = []
        for n in node_order:
            val = G.nodes[n].get(key, 0.0)
            col_vals.append(float(val) if val is not None else 0.0)
        X[:, f_idx] = col_vals
        used_keys.append(key)

    log.debug("Node feature matrix: shape=%s, features=%s", X.shape, used_keys)
    return X, used_keys


def get_edge_index(
    G: nx.DiGraph,
    node_order: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Return COO-format edge index of shape (2, E).

    Compatible with PyTorch Geometric conventions (but doesn't require PyG).
    """
    if node_order is None:
        node_order = [n for n in NODE_ORDER if n in G.nodes]

    idx = {n: i for i, n in enumerate(node_order)}
    sources, targets = [], []

    for src, dst in G.edges():
        if src in idx and dst in idx:
            sources.append(idx[src])
            targets.append(idx[dst])

    return np.array([sources, targets], dtype=np.int64)


# ============================================================================
# Time-windowed graph sequence
# ============================================================================

def build_time_window_graph(
    telemetry_df: pd.DataFrame,
    window_size: str = "10s",
    node_col: str = "node",
    time_col: str = "timestamp",
    feature_cols: Optional[List[str]] = None,
) -> List[Tuple[nx.DiGraph, pd.Timestamp]]:
    """
    Build a sequence of topology snapshots, one per time window.

    Each snapshot has telemetry aggregated over that window attached
    as node attributes.  This sequence is the input to the temporal GNN.

    Parameters
    ----------
    telemetry_df    : DataFrame with node + timestamp columns
    window_size     : pandas resample frequency string
    node_col        : node identifier column
    time_col        : timestamp column
    feature_cols    : telemetry features to include per node

    Returns
    -------
    List of (graph_snapshot, window_start_timestamp) tuples, ordered in time
    """
    if feature_cols is None:
        feature_cols = [
            c for c in telemetry_df.columns
            if pd.api.types.is_numeric_dtype(telemetry_df[c])
            and c not in (time_col, node_col)
        ]

    df = telemetry_df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
        df[time_col] = pd.to_datetime(df[time_col], utc=True)

    df = df.set_index(time_col)

    snapshots = []
    for window_start, group in df.resample(window_size):
        if group.empty:
            continue

        # Aggregate: mean per node in this window
        agg = group.reset_index().groupby(node_col)[feature_cols].mean().reset_index()

        G = build_graph()
        for _, row in agg.iterrows():
            node = row[node_col]
            if node in G.nodes:
                for col in feature_cols:
                    if col in row.index and pd.notna(row[col]):
                        G.nodes[node][col] = float(row[col])

        snapshots.append((G, window_start))

    log.info("Built %d time-window graph snapshots (window=%s)", len(snapshots), window_size)
    return snapshots


# ============================================================================
# Path and propagation utilities
# ============================================================================

def get_paths(
    G: nx.Graph,
    source: str,
    target: str,
    max_paths: int = 3,
) -> List[List[str]]:
    """All simple paths from source to target (up to max_paths)."""
    if source not in G.nodes or target not in G.nodes:
        return []
    return list(nx.all_simple_paths(G, source, target, cutoff=10))[:max_paths]


def get_shortest_path(G: nx.Graph, source: str, target: str) -> Optional[List[str]]:
    """Shortest path from source to target, or None if unreachable."""
    if source not in G.nodes or target not in G.nodes:
        return None
    try:
        return nx.shortest_path(G, source, target)
    except nx.NetworkXNoPath:
        return None


def find_propagation_path(
    G: nx.Graph,
    anomaly_nodes: List[str],
) -> List[Tuple[str, List[Tuple[str, List[str]]]]]:
    """
    For each anomaly node, find downstream reachable nodes and paths.

    Returns list of (anomaly_node, [(downstream_node, path), ...]).
    """
    propagation = []
    for anomaly in anomaly_nodes:
        if anomaly not in G.nodes:
            continue
        downstream = []
        for node in G.nodes:
            if node != anomaly and nx.has_path(G, anomaly, node):
                path = nx.shortest_path(G, anomaly, node)
                downstream.append((node, path))
        propagation.append((anomaly, downstream))
    return propagation


# ============================================================================
# Graph statistics
# ============================================================================

def get_graph_stats(G: nx.Graph) -> Dict:
    """Compute basic graph statistics."""
    stats: Dict = {
        "num_nodes":           G.number_of_nodes(),
        "num_edges":           G.number_of_edges(),
        "density":             nx.density(G),
        "is_directed":         G.is_directed(),
        "node_list":           list(G.nodes()),
        "edge_list":           list(G.edges()),
    }
    try:
        stats["average_clustering"] = nx.average_clustering(G)
    except Exception:
        stats["average_clustering"] = 0.0
    return stats


def get_node_degrees(G: nx.Graph, top_n: int = 5) -> List[Tuple[str, int]]:
    """Return top-N nodes by out-degree."""
    degrees = sorted(G.degree(), key=lambda x: x[1], reverse=True)
    return degrees[:top_n]


def graph_to_dict(G: nx.DiGraph) -> Dict:
    """
    Serialise graph to a JSON-friendly dictionary.
    Useful for saving snapshots to results/.
    """
    return {
        "nodes": {n: dict(G.nodes[n]) for n in G.nodes},
        "edges": [{"src": u, "dst": v, **G[u][v]} for u, v in G.edges()],
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
    }


# ============================================================================
# Main (quick smoke test)
# ============================================================================

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Build base graph
    G = build_graph()
    print("Nodes:", list(G.nodes(data=True)))
    print("Edges:", list(G.edges()))
    print("Stats:", get_graph_stats(G))

    # Adjacency matrix
    A = get_adjacency_matrix(G)
    print("Adjacency matrix:\n", A)

    # Node feature matrix (no telemetry attached yet — structural features only)
    X, feat_names = get_node_feature_matrix(G)
    print("Node features shape:", X.shape)
    print("Feature names:", feat_names)

    # Test with telemetry
    try:
        df = pd.read_csv("telemetry/data/fault_packet_loss_30.csv")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        G = add_telemetry_to_graph(G, df)
        X, feat_names = get_node_feature_matrix(G)
        print("With telemetry — node feature matrix shape:", X.shape)
    except Exception as e:
        log.warning("Could not load telemetry for smoke test: %s", e)
