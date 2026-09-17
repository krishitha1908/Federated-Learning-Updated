"""
Network topology graph construction and analysis.

Constructs a NetworkX graph from the Containerlab topology file,
attaches telemetry as node attributes, and provides utilities for:

- Graph creation from phase1.clab.yml
- Node and edge attributes (telemetry, labels)
- Time-windowed graph construction (for temporal analysis)
- Path analysis between nodes
- Propagation detection

Usage:
    from graph.topology import load_topology, build_graph, get_paths

    # Load topology from YAML
    topo = load_topology("phase1.clab.yml")

    # Build static graph
    G = build_graph(topo)

    # Get paths
    paths = get_paths(G, "O1", "APP1")
    print(f"O1 → APP1 paths: {paths}")

Dependencies
------------
- networkx (required)

Topology structure (from phase1.clab.yml)
------------------------------------------
O1 (optical) → O2 (optical) → R1 (ip-mpls) → R2 (ip-mpls) → SW1 (datacentre) → APP1 (application)

Nodes:
    - O1, O2: optical layer
    - R1, R2: IP/MPLS layer
    - SW1: data centre layer
    - APP1: application layer

Edges:
    - O1:eth1 → O2:eth1
    - O2:eth2 → R1:eth1
    - R1:eth2 → R2:eth1
    - R2:eth2 → SW1:eth1
    - SW1:eth2 → APP1:eth1
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import networkx as nx
import pandas as pd

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    logging.warning("PyYAML not installed. Install with: pip install pyyaml")

log = logging.getLogger(__name__)

# Default topology edges (from phase1.clab.yml)
DEFAULT_EDGES = [
    ("O1", "O2"),
    ("O2", "R1"),
    ("R1", "R2"),
    ("R2", "SW1"),
    ("SW1", "APP1"),
]

# Node labels (from phase1.clab.yml)
NODE_LABELS = {
    "O1":   {"domain": "optical", "role": "optical-node"},
    "O2":   {"domain": "optical", "role": "optical-node"},
    "R1":   {"domain": "ip-mpls", "role": "router"},
    "R2":   {"domain": "ip-mpls", "role": "router"},
    "SW1":  {"domain": "datacentre", "role": "switch"},
    "APP1": {"domain": "application", "role": "application"},
}

# Node IP addresses (from phase1.clab.yml)
NODE_IPS = {
    "O1":   "10.0.1.1",
    "O2":   "10.0.1.2",
    "R1":   "10.0.2.2",
    "R2":   "10.0.3.2",
    "SW1":  "10.0.4.2",
    "APP1": "10.0.5.2",
}


# ============================================================================
# Topology loading
# ============================================================================

def load_topology(path: Path) -> Dict:
    """
    Load topology from YAML file.

    Returns dict with nodes and their attributes.
    """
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
    Parse topology YAML into a simplified node->attributes dict.
    """
    nodes = {}
    for node_name, node_attrs in topo_data.get("topology", {}).get("nodes", {}).items():
        labels = node_attrs.get("labels", {})
        nodes[node_name] = {
            "kind": node_attrs.get("kind", "linux"),
            "image": node_attrs.get("image", "alpine:latest"),
            "domain": labels.get("domain", "unknown"),
            "role": labels.get("role", "unknown"),
            "ip": NODE_IPS.get(node_name, "unknown"),
        }

    return nodes


# ============================================================================
# Graph construction
# ============================================================================

def build_graph(
    nodes: Optional[Dict] = None,
    edges: List[Tuple[str, str]] = None,
) -> nx.DiGraph:
    """
    Build a directed graph from topology data.

    Parameters
    ----------
    nodes   : dict of node_name -> attributes; if None, uses default
    edges   : list of (from_node, to_node) tuples; if None, uses default

    Returns
    -------
    DiGraph with nodes and edges
    """
    if nodes is None:
        nodes = {
            name: {"domain": attrs["domain"], "role": attrs["role"], "ip": ip}
            for name, attrs, ip in zip(
                NODE_LABELS.keys(),
                NODE_LABELS.values(),
                NODE_IPS.values()
            )
        }

    if edges is None:
        edges = DEFAULT_EDGES

    G = nx.DiGraph()

    # Add nodes with attributes
    for node_name, attrs in nodes.items():
        G.add_node(
            node_name,
            domain=attrs.get("domain", "unknown"),
            role=attrs.get("role", "unknown"),
            ip=attrs.get("ip", "unknown"),
        )

    # Add edges
    for from_node, to_node in edges:
        G.add_edge(from_node, to_node)

    log.info(f"Built graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

    return G


def add_telemetry_to_graph(
    G: nx.Graph,
    telemetry_df: pd.DataFrame,
    time_col: str = "timestamp",
    node_col: str = "node",
    feature_cols: Optional[List[str]] = None,
) -> nx.Graph:
    """
    Add latest telemetry as node attributes.

    For each node, take the most recent telemetry snapshot and attach
    it as node attributes.

    Parameters
    ----------
    G               : input graph
    telemetry_df    : DataFrame with telemetry data
    time_col        : column containing timestamps
    node_col        : column containing node names
    feature_cols    : columns to attach; if None, uses numeric columns

    Returns
    -------
    Graph with telemetry attributes added to nodes
    """
    if feature_cols is None:
        feature_cols = [
            c for c in telemetry_df.columns
            if pd.api.types.is_numeric_dtype(telemetry_df[c]) and c != "timestamp"
        ]

    # Get latest telemetry per node
    telemetry_df = telemetry_df.sort_values(time_col)
    latest = telemetry_df.groupby(node_col).last().reset_index()

    for _, row in latest.iterrows():
        node = row[node_col]
        if node in G.nodes:
            for col in feature_cols:
                if col in row:
                    G.nodes[node][col] = row[col]

    log.info(f"Added telemetry to {len(latest)} nodes")
    return G


def build_time_window_graph(
    telemetry_df: pd.DataFrame,
    window_size: str = "10s",
    node_col: str = "node",
    time_col: str = "timestamp",
    feature_cols: Optional[List[str]] = None,
) -> List[nx.Graph]:
    """
    Build a sequence of graphs, one per time window.

    This enables temporal/graph-based analysis where each graph snapshot
    represents the network state at a point in time.

    Parameters
    ----------
    telemetry_df    : DataFrame with telemetry data
    window_size     : pandas frequency string (e.g., "10s", "1min")
    node_col        : column containing node names
    time_col        : column containing timestamps
    feature_cols    : columns to attach as node attributes

    Returns
    -------
    List of Graph objects, one per time window
    """
    if feature_cols is None:
        feature_cols = [
            c for c in telemetry_df.columns
            if pd.api.types.is_numeric_dtype(telemetry_df[c]) and c not in (time_col, node_col)
        ]

    # Convert to datetime if needed
    telemetry_df = telemetry_df.copy()
    if not pd.api.types.is_datetime64_any_dtype(telemetry_df[time_col]):
        telemetry_df[time_col] = pd.to_datetime(telemetry_df[time_col], utc=True)

    # Resample by time window
    telemetry_df = telemetry_df.set_index(time_col)

    # Aggregate per node per window
    def agg_func(x):
        if pd.api.types.is_numeric_dtype(x):
            return x.mean()
        return x.iloc[0]

    windowed = telemetry_df.groupby([pd.Grouper(freq=window_size), node_col]).agg(agg_func).reset_index()

    # Build one graph per time window
    graphs = []
    for window_start, group in windowed.groupby(pd.Grouper(freq=window_size)):
        G = build_graph()
        for _, row in group.iterrows():
            node = row[node_col]
            if node in G.nodes:
                for col in feature_cols:
                    if col in row:
                        G.nodes[node][f"{col}_{window_start.isoformat()}"] = row[col]
        graphs.append(G)

    log.info(f"Built {len(graphs)} time-window graphs")
    return graphs


# ============================================================================
# Path and propagation analysis
# ============================================================================

def get_paths(
    G: nx.Graph,
    source: str,
    target: str,
    max_paths: int = 3,
) -> List[List[str]]:
    """
    Get all simple paths from source to target.

    Parameters
    ----------
    G           : input graph
    source      : source node
    target      : target node
    max_paths   : maximum number of paths to return

    Returns
    -------
    List of paths, where each path is a list of nodes
    """
    if source not in G.nodes or target not in G.nodes:
        return []

    paths = list(nx.all_simple_paths(G, source, target, cutoff=10))[:max_paths]
    return paths


def get_shortest_path(G: nx.Graph, source: str, target: str) -> Optional[List[str]]:
    """
    Get shortest path from source to target.
    """
    if source not in G.nodes or target not in G.nodes:
        return None

    try:
        return nx.shortest_path(G, source, target)
    except nx.NetworkXNoPath:
        return None


def find_propagation_path(
    G: nx.Graph,
    anomaly_nodes: List[str],
) -> List[Tuple[str, List[str]]]:
    """
    Find propagation paths from a set of anomaly nodes.

    For each anomaly node, find downstream nodes and the path to them.

    Parameters
    ----------
    G               : input graph
    anomaly_nodes   : list of nodes that showed anomaly

    Returns
    -------
    List of (anomaly_node, [downstream_nodes]) tuples
    """
    propagation = []

    for anomaly in anomaly_nodes:
        if anomaly not in G.nodes:
            continue

        # Find all nodes reachable from anomaly
        downstream = []
        for node in G.nodes:
            if node != anomaly and nx.has_path(G, anomaly, node):
                path = nx.shortest_path(G, anomaly, node)
                downstream.append((node, path))

        propagation.append((anomaly, downstream))

    return propagation


# ============================================================================
# Graph utilities
# ============================================================================

def get_graph_stats(G: nx.Graph) -> Dict:
    """
    Compute basic graph statistics.
    """
    return {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "density": nx.density(G),
        "average_clustering": nx.average_clustering(G),
        "is_directed": G.is_directed(),
    }


def get_node_degrees(G: nx.Graph, top_n: int = 5) -> List[Tuple[str, int]]:
    """
    Get nodes with highest degree.
    """
    degrees = sorted(G.degree(), key=lambda x: x[1], reverse=True)
    return degrees[:top_n]


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Quick test
    topo = load_topology("phase1.clab.yml")
    nodes = parse_topology(topo)
    G = build_graph(nodes)

    print(f"Nodes: {list(G.nodes())}")
    print(f"Edges: {list(G.edges())}")
    print(f"Stats: {get_graph_stats(G)}")

    paths = get_paths(G, "O1", "APP1")
    print(f"Paths O1→APP1: {paths}")

    # Test with telemetry
    try:
        df = pd.read_csv("telemetry/data/normal_telemetry.csv")
        df = df.sort_values("timestamp").groupby("node").last().reset_index()
        G_telem = add_telemetry_to_graph(G, df)
        print(f"Graph with telemetry: {list(G_telem.nodes(data=True))[:3]}")
    except Exception as e:
        log.warning(f"Could not load telemetry: {e}")
