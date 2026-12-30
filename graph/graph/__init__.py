# graph package — Phase 4: Graph Neural Networks
#
# Modules:
#   topology        — graph construction, adjacency matrix, node features
#   propagation     — anomaly detection, propagation analysis, RCA
#   gnn_model       — GCN / GraphSAGE fault detector (pure PyTorch)
#   temporal_gnn    — Temporal GNN (GCN + GRU) for time-series propagation
#   federated_graph — Federated GNN training with differential privacy
#   graph_pipeline  — End-to-end Phase 4 orchestration pipeline

from graph.topology import (
    build_graph,
    load_topology,
    parse_topology,
    add_telemetry_to_graph,
    build_time_window_graph,
    get_adjacency_matrix,
    get_node_feature_matrix,
    get_edge_index,
    get_paths,
    get_shortest_path,
    NODE_ORDER,
    DEFAULT_EDGES,
    TOPOLOGY_DOWNSTREAM,
    NODE_LABELS,
)

from graph.propagation import (
    compute_baseline_stats,
    detect_anomalies,
    detect_first_anomalies,
    find_propagation_order,
    build_propagation_graph,
    generate_rca,
    compute_temporal_correlation,
    compute_node_anomaly_scores,
    score_propagation_sequence,
    AnomalyEvent,
    FirstAnomaly,
    RootCauseAnalysis,
    PropagationLink,
)

from graph.gnn_model import (
    GCNFaultDetector,
    GraphSAGEFaultDetector,
    GCNLayer,
    GraphSAGELayer,
    create_gnn_model,
    train_gnn,
    evaluate_gnn,
    build_gnn_dataset,
    get_model_weights,
    set_model_weights,
)

from graph.temporal_gnn import (
    TemporalGNN,
    SpatialEncoder,
    build_temporal_dataset,
    train_temporal_gnn,
    evaluate_temporal_gnn,
    predict_propagation_sequence,
)

from graph.federated_graph import (
    FederatedGraphTrainer,
    GraphFLClient,
    GraphFLServer,
    GraphFLConfig,
    GNNClientUpdate,
    run_federated_gnn,
    compute_privacy_accuracy_tradeoff,
)

__all__ = [
    # topology
    "build_graph", "load_topology", "parse_topology",
    "add_telemetry_to_graph", "build_time_window_graph",
    "get_adjacency_matrix", "get_node_feature_matrix", "get_edge_index",
    "get_paths", "get_shortest_path",
    "NODE_ORDER", "DEFAULT_EDGES", "TOPOLOGY_DOWNSTREAM", "NODE_LABELS",
    # propagation
    "compute_baseline_stats", "detect_anomalies", "detect_first_anomalies",
    "find_propagation_order", "build_propagation_graph", "generate_rca",
    "compute_temporal_correlation", "compute_node_anomaly_scores",
    "score_propagation_sequence",
    "AnomalyEvent", "FirstAnomaly", "RootCauseAnalysis", "PropagationLink",
    # gnn_model
    "GCNFaultDetector", "GraphSAGEFaultDetector", "GCNLayer", "GraphSAGELayer",
    "create_gnn_model", "train_gnn", "evaluate_gnn", "build_gnn_dataset",
    "get_model_weights", "set_model_weights",
    # temporal_gnn
    "TemporalGNN", "SpatialEncoder",
    "build_temporal_dataset", "train_temporal_gnn",
    "evaluate_temporal_gnn", "predict_propagation_sequence",
    # federated_graph
    "FederatedGraphTrainer", "GraphFLClient", "GraphFLServer",
    "GraphFLConfig", "GNNClientUpdate",
    "run_federated_gnn", "compute_privacy_accuracy_tradeoff",
]
