"""
Temporal Graph Neural Network (TGNN) for time-series fault propagation.

Combines a spatial GNN (GCN or GraphSAGE) with a temporal model (GRU) to
capture how fault signals evolve across both the network graph AND time.

Architecture
------------

For a sequence of T graph snapshots, each snapshot t has:
    A_t  : (N, N) adjacency matrix
    X_t  : (N, F) node feature matrix

Step 1 — Spatial encoding (per snapshot):
    Z_t = GNN(A_t, X_t)         Z_t ∈ ℝ^{N × H_gnn}

Step 2 — Temporal encoding (across snapshots per node):
    For each node v, the sequence [Z_{1,v}, Z_{2,v}, ..., Z_{T,v}] is fed
    into a GRU.  The final hidden state h_T ∈ ℝ^{H_gru} summarises the
    temporal evolution of that node.

Step 3 — Classification:
    logit_v = Linear(h_T_v)      → fault probability in [0,1]

Usage
-----
    from graph.temporal_gnn import TemporalGNN, train_temporal_gnn

    model   = TemporalGNN(in_features=12, gnn_hidden=32, gru_hidden=32)
    history = train_temporal_gnn(model, snapshots, labels, epochs=100)
    probs   = model.predict_sequence(snapshots)  # (T, N)
"""

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from graph.gnn_model import (
    GCNFaultDetector,
    GCNLayer,
    GraphSAGEFaultDetector,
    GraphSAGELayer,
    get_model_weights,
    set_model_weights,
)

log = logging.getLogger(__name__)


# ============================================================================
# Spatial encoder (shared across time steps)
# ============================================================================

class SpatialEncoder(nn.Module):
    """
    Lightweight GNN used as the spatial encoder inside the TGNN.

    Produces node embeddings Z ∈ ℝ^{N × gnn_hidden} for each graph snapshot.
    Supports both GCN and GraphSAGE aggregators.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 32,
        num_layers: int = 2,
        aggregator: str = "gcn",
        dropout: float = 0.2,
    ):
        super().__init__()
        self.aggregator = aggregator.lower()
        self.dropout_p  = dropout

        layers = []
        for i in range(num_layers):
            fan_in = in_features if i == 0 else hidden_dim
            if self.aggregator == "gcn":
                layers.append(GCNLayer(fan_in, hidden_dim))
            else:  # graphsage
                layers.append(GraphSAGELayer(fan_in, hidden_dim))
        self.layers  = nn.ModuleList(layers)
        self.dropout = nn.Dropout(p=dropout)
        self.out_dim = hidden_dim

    def forward(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        A : (N, N) normalised adjacency
        X : (N, F) node features

        Returns
        -------
        Z : (N, hidden_dim) node embeddings
        """
        H = X
        for i, layer in enumerate(self.layers):
            H = layer(A, H)
            H = F.relu(H)
            if i < len(self.layers) - 1:
                H = self.dropout(H)
        return H


# ============================================================================
# Temporal GNN
# ============================================================================

class TemporalGNN(nn.Module):
    """
    Spatial-temporal GNN for per-node fault classification over time.

    Parameters
    ----------
    in_features     : input node feature dimension
    gnn_hidden      : hidden dimension of spatial GNN encoder
    gru_hidden      : hidden dimension of GRU temporal encoder
    gnn_layers      : number of GCN/GraphSAGE layers
    gru_layers      : number of GRU layers
    aggregator      : spatial aggregator — "gcn" or "graphsage"
    dropout         : dropout rate
    """

    def __init__(
        self,
        in_features: int,
        gnn_hidden: int = 32,
        gru_hidden: int = 32,
        gnn_layers: int = 2,
        gru_layers: int = 1,
        aggregator: str = "gcn",
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gnn_hidden  = gnn_hidden
        self.gru_hidden  = gru_hidden
        self.aggregator  = aggregator

        self.spatial_encoder = SpatialEncoder(
            in_features=in_features,
            hidden_dim=gnn_hidden,
            num_layers=gnn_layers,
            aggregator=aggregator,
            dropout=dropout,
        )

        # GRU processes the per-node embedding sequence
        self.gru = nn.GRU(
            input_size=gnn_hidden,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,       # input shape: (N, T, gnn_hidden)
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        self.dropout    = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(gru_hidden, 1)
        nn.init.xavier_uniform_(self.classifier.weight)

    def forward(
        self,
        snapshot_As: List[torch.Tensor],
        snapshot_Xs: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Process a temporal sequence of graph snapshots.

        Parameters
        ----------
        snapshot_As : list of T adjacency tensors, each (N, N)
        snapshot_Xs : list of T feature tensors,   each (N, F)

        Returns
        -------
        probs : (N,) fault probability for each node at the END of the sequence
        """
        T = len(snapshot_As)
        N = snapshot_Xs[0].shape[0]

        # Step 1: Spatial encoding — one embedding per snapshot per node
        # spatial_seq shape: (T, N, gnn_hidden)
        spatial_seq = []
        for t in range(T):
            Z_t = self.spatial_encoder(snapshot_As[t], snapshot_Xs[t])  # (N, gnn_hidden)
            spatial_seq.append(Z_t)

        # Stack to (T, N, gnn_hidden) then transpose to (N, T, gnn_hidden)
        spatial_tensor = torch.stack(spatial_seq, dim=0)    # (T, N, H)
        node_sequences = spatial_tensor.permute(1, 0, 2)    # (N, T, H)

        # Step 2: Temporal encoding — GRU over the T time steps per node
        gru_out, _ = self.gru(node_sequences)               # (N, T, gru_hidden)
        final_hidden = gru_out[:, -1, :]                    # (N, gru_hidden) — last step

        # Step 3: Per-node classification
        logits = self.classifier(final_hidden).squeeze(-1)  # (N,)
        return torch.sigmoid(logits)

    def predict_sequence(
        self,
        snapshot_As: List[np.ndarray],
        snapshot_Xs: List[np.ndarray],
        threshold: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Numpy-friendly prediction over a snapshot sequence.

        Returns
        -------
        probs : (N,) probabilities
        preds : (N,) binary predictions
        """
        As = [torch.FloatTensor(a) for a in snapshot_As]
        Xs = [torch.FloatTensor(x) for x in snapshot_Xs]

        self.eval()
        with torch.no_grad():
            probs = self.forward(As, Xs).cpu().numpy()

        preds = (probs >= threshold).astype(int)
        return probs, preds

    def get_node_embeddings(
        self,
        snapshot_As: List[torch.Tensor],
        snapshot_Xs: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Return final GRU hidden state embeddings for all nodes.  (N, gru_hidden)
        Used for downstream analysis and federated weight extraction.
        """
        spatial_seq = [
            self.spatial_encoder(snapshot_As[t], snapshot_Xs[t])
            for t in range(len(snapshot_As))
        ]
        node_sequences = torch.stack(spatial_seq, dim=0).permute(1, 0, 2)
        gru_out, _     = self.gru(node_sequences)
        return gru_out[:, -1, :]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================================
# Sliding-window dataset builder
# ============================================================================

def build_temporal_dataset(
    all_snapshots: List[Dict],      # output of gnn_model.build_gnn_dataset()
    window_len: int = 5,
    step: int = 1,
) -> List[Dict]:
    """
    Create sliding-window training samples from a sequence of graph snapshots.

    Each sample:
        {
            "As"  : list[np.ndarray]  — T adjacency matrices
            "Xs"  : list[np.ndarray]  — T node feature matrices
            "y"   : np.ndarray (N,)   — label at the LAST step in the window
            "t_end": timestamp
        }

    Parameters
    ----------
    all_snapshots : list of {"A", "X", "y", "timestamp"} dicts
    window_len    : number of time steps per sample
    step          : stride between windows
    """
    samples = []
    n = len(all_snapshots)

    for start in range(0, n - window_len + 1, step):
        window = all_snapshots[start: start + window_len]
        samples.append({
            "As":   [s["A"] for s in window],
            "Xs":   [s["X"] for s in window],
            "y":    window[-1]["y"],            # label at the final step
            "t_end": window[-1]["timestamp"],
        })

    log.info(
        "Built temporal dataset: %d windows (len=%d, step=%d)",
        len(samples), window_len, step,
    )
    return samples


# ============================================================================
# Training
# ============================================================================

def train_temporal_gnn(
    model: TemporalGNN,
    temporal_samples: List[Dict],
    epochs: int = 150,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    pos_weight: Optional[float] = None,
    patience: int = 30,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Train the TemporalGNN on sliding-window graph sequence samples.

    Parameters
    ----------
    model            : TemporalGNN instance
    temporal_samples : list of {As, Xs, y} dicts (from build_temporal_dataset)
    epochs           : max training epochs
    lr               : learning rate
    weight_decay     : L2 regularisation
    pos_weight       : BCEWithLogitsLoss positive-class weight; auto if None
    patience         : early-stopping patience
    verbose          : log loss every 20 epochs

    Returns
    -------
    history : {"train_loss", "train_acc"} lists
    """
    if not temporal_samples:
        log.warning("No temporal samples to train on")
        return {"train_loss": [], "train_acc": []}

    # Compute positive-class weight across all samples
    if pos_weight is None:
        all_y = np.concatenate([s["y"] for s in temporal_samples])
        n_pos = float(all_y.sum())
        n_neg = float(len(all_y) - n_pos)
        pos_weight = n_neg / max(n_pos, 1.0)
    pw = torch.tensor([pos_weight], dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimiser = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    history: Dict[str, List[float]] = {"train_loss": [], "train_acc": []}
    best_loss  = float("inf")
    no_improve = 0

    model.train()

    for epoch in range(epochs):
        epoch_loss  = 0.0
        epoch_acc   = 0.0
        n_samples   = 0

        for sample in temporal_samples:
            As_t = [torch.FloatTensor(a) for a in sample["As"]]
            Xs_t = [torch.FloatTensor(x) for x in sample["Xs"]]
            y_t  = torch.FloatTensor(sample["y"])

            optimiser.zero_grad()

            # Forward — use model layers directly to get logits for BCEWithLogitsLoss
            T  = len(As_t)
            N  = Xs_t[0].shape[0]

            spatial_seq = [
                model.spatial_encoder(As_t[t], Xs_t[t])
                for t in range(T)
            ]
            node_seq   = torch.stack(spatial_seq, dim=0).permute(1, 0, 2)  # (N, T, H)
            gru_out, _ = model.gru(node_seq)
            final_h    = gru_out[:, -1, :]                                   # (N, gru_h)
            logits     = model.classifier(final_h).squeeze(-1)              # (N,)

            loss = criterion(logits, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()

            with torch.no_grad():
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()
                acc   = (preds == y_t).float().mean().item()

            epoch_loss += loss.item()
            epoch_acc  += acc
            n_samples  += 1

        avg_loss = epoch_loss / max(n_samples, 1)
        avg_acc  = epoch_acc  / max(n_samples, 1)

        history["train_loss"].append(avg_loss)
        history["train_acc"].append(avg_acc)

        if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
            log.info("Epoch %3d | loss=%.4f | acc=%.4f", epoch, avg_loss, avg_acc)

        # Early stopping
        if avg_loss < best_loss - 1e-4:
            best_loss  = avg_loss
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("Early stopping at epoch %d", epoch)
                break

    model.eval()
    return history


def evaluate_temporal_gnn(
    model: TemporalGNN,
    temporal_samples: List[Dict],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Evaluate TemporalGNN across all temporal windows.

    Returns aggregate accuracy, precision, recall, f1 over all node-timesteps.
    """
    model.eval()
    all_preds, all_labels = [], []

    for sample in temporal_samples:
        probs, preds = model.predict_sequence(sample["As"], sample["Xs"], threshold)
        all_preds.append(preds)
        all_labels.append(sample["y"].astype(int))

    if not all_preds:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    acc       = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "accuracy":  round(acc,       4),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_windows": len(temporal_samples),
    }


# ============================================================================
# Propagation prediction from temporal model
# ============================================================================

def predict_propagation_sequence(
    model: TemporalGNN,
    snapshots: List[Dict],
    node_order: List[str],
    window_len: int = 5,
    threshold: float = 0.5,
) -> Dict:
    """
    Run the trained TGNN over ALL windows in chronological order and
    produce a propagation timeline: at which timestep was each node
    first predicted as faulty.

    Returns
    -------
    {
        "predicted_fault_nodes": {node: first_fault_window_idx},
        "propagation_order":     [node, ...] sorted by first detection,
        "per_window_probs":      List[(timestamp, {node: prob})],
    }
    """
    temporal_samples = build_temporal_dataset(snapshots, window_len=window_len, step=1)

    first_fault: Dict[str, int] = {}
    per_window_probs = []

    for w_idx, sample in enumerate(temporal_samples):
        probs, preds = model.predict_sequence(sample["As"], sample["Xs"], threshold)
        t_end = sample["t_end"]

        node_probs = {node: float(probs[i]) for i, node in enumerate(node_order)}
        per_window_probs.append((t_end, node_probs))

        for i, node in enumerate(node_order):
            if preds[i] == 1 and node not in first_fault:
                first_fault[node] = w_idx

    propagation_order = sorted(first_fault.keys(), key=lambda n: first_fault[n])

    return {
        "predicted_fault_nodes": first_fault,
        "propagation_order":     propagation_order,
        "per_window_probs":      per_window_probs,
    }


# ============================================================================
# GRU-only detector (no graph — ablation baseline for WS3 [3.1])
# ============================================================================

class GRUOnlyDetector(nn.Module):
    """
    Pure GRU temporal model for per-node fault classification — NO graph structure.

    Treats each node independently: at every time step, the node's raw feature
    vector is fed directly into a GRU (no message-passing over neighbours).
    This is the "GRU without graph" ablation baseline required by workstream 3.

    Architecture
    ------------
    For T snapshots, each with N nodes and F features:

      1. Linear projection  : (N, F) → (N, hidden_dim)   per time step
      2. GRU (per node)     : (N, T, hidden_dim) → (N, gru_hidden)
      3. Classifier         : (N, gru_hidden)   → (N,) fault probability

    Parameters
    ----------
    in_features : F — number of raw node features
    hidden_dim  : projection dimension fed into the GRU
    gru_hidden  : GRU hidden state size
    gru_layers  : number of stacked GRU layers
    dropout     : dropout on projection output
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 32,
        gru_hidden: int = 32,
        gru_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(gru_hidden, 1)
        nn.init.xavier_uniform_(self.classifier.weight)

    def forward(
        self,
        snapshot_Xs: List[torch.Tensor],       # list of T tensors, each (N, F)
        snapshot_As: Optional[List[torch.Tensor]] = None,  # ignored — here for API compat
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        snapshot_Xs : list of T tensors, each (N, F) — raw node features per time step
        snapshot_As : ignored (kept for API compatibility with TemporalGNN callers)

        Returns
        -------
        probs : (N,) fault probability for each node
        """
        # Project each snapshot: (N, F) → (N, hidden_dim)
        projected = [self.projection(X) for X in snapshot_Xs]  # T × (N, H)

        # Stack to (T, N, H) then transpose to (N, T, H)
        seq_tensor   = torch.stack(projected, dim=0)   # (T, N, H)
        node_seq     = seq_tensor.permute(1, 0, 2)     # (N, T, H)

        gru_out, _ = self.gru(node_seq)                # (N, T, gru_hidden)
        final_h    = gru_out[:, -1, :]                 # (N, gru_hidden)

        logits = self.classifier(final_h).squeeze(-1)  # (N,)
        return torch.sigmoid(logits)

    def predict_sequence(
        self,
        snapshot_As: List[np.ndarray],
        snapshot_Xs: List[np.ndarray],
        threshold: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Numpy-friendly wrapper — mirrors TemporalGNN.predict_sequence()."""
        Xs = [torch.FloatTensor(x) for x in snapshot_Xs]
        self.eval()
        with torch.no_grad():
            probs = self.forward(Xs).cpu().numpy()
        preds = (probs >= threshold).astype(int)
        return probs, preds

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_gru_only(
    model: GRUOnlyDetector,
    temporal_samples: List[Dict],
    epochs: int = 150,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    pos_weight: Optional[float] = None,
    patience: int = 30,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Train the GRU-only detector.  Interface identical to train_temporal_gnn().
    """
    if not temporal_samples:
        return {"train_loss": [], "train_acc": []}

    if pos_weight is None:
        all_y    = np.concatenate([s["y"] for s in temporal_samples])
        n_pos    = float(all_y.sum())
        n_neg    = float(len(all_y) - n_pos)
        pos_weight = n_neg / max(n_pos, 1.0)

    pw        = torch.tensor([pos_weight], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: Dict[str, List[float]] = {"train_loss": [], "train_acc": []}
    best_loss, no_improve = float("inf"), 0

    model.train()
    for epoch in range(epochs):
        epoch_loss, epoch_acc, n_samples = 0.0, 0.0, 0

        for sample in temporal_samples:
            Xs_t = [torch.FloatTensor(x) for x in sample["Xs"]]
            y_t  = torch.FloatTensor(sample["y"])

            optimiser.zero_grad()

            # Forward — raw logits for BCEWithLogitsLoss
            projected  = [model.projection(X) for X in Xs_t]
            seq_tensor = torch.stack(projected, dim=0).permute(1, 0, 2)
            gru_out, _ = model.gru(seq_tensor)
            logits     = model.classifier(gru_out[:, -1, :]).squeeze(-1)

            loss = criterion(logits, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()

            with torch.no_grad():
                probs = torch.sigmoid(logits)
                acc   = ((probs >= 0.5).float() == y_t).float().mean().item()

            epoch_loss += loss.item()
            epoch_acc  += acc
            n_samples  += 1

        avg_loss = epoch_loss / max(n_samples, 1)
        avg_acc  = epoch_acc  / max(n_samples, 1)
        history["train_loss"].append(avg_loss)
        history["train_acc"].append(avg_acc)

        if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
            log.info("GRU-only Epoch %3d | loss=%.4f | acc=%.4f", epoch, avg_loss, avg_acc)

        if avg_loss < best_loss - 1e-4:
            best_loss, no_improve = avg_loss, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("GRU-only early stopping at epoch %d", epoch)
                break

    model.eval()
    return history


def evaluate_gru_only(
    model: GRUOnlyDetector,
    temporal_samples: List[Dict],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate GRU-only model — interface identical to evaluate_temporal_gnn()."""
    return evaluate_temporal_gnn(model, temporal_samples, threshold)


# ============================================================================
# Main (quick smoke test)
# ============================================================================

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    import pandas as pd
    from graph.topology import (
        build_graph, get_adjacency_matrix, get_node_feature_matrix,
        add_telemetry_to_graph, build_time_window_graph, NODE_ORDER,
    )
    from graph.propagation import compute_baseline_stats, compute_node_anomaly_scores
    from graph.gnn_model import build_gnn_dataset

    try:
        df_fault  = pd.read_csv("telemetry/data/fault_packet_loss_30.csv")
        df_normal = pd.read_csv("telemetry/data/normal_telemetry.csv")
        for d in [df_fault, df_normal]:
            d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        df_all = pd.concat([df_normal, df_fault], ignore_index=True)
    except FileNotFoundError:
        log.warning("Telemetry not found — using synthetic data")
        df_all = None

    # Determine feature dimension
    G_base = build_graph()
    if df_all is not None:
        G_base = add_telemetry_to_graph(G_base, df_all)
    _, feat_names = get_node_feature_matrix(G_base, NODE_ORDER)
    F = len(feat_names)
    N = len(NODE_ORDER)

    print(f"Nodes={N}, Features={F}")

    # Build snapshot sequence (use real data if available, else synthetic)
    if df_all is not None:
        snapshots_raw = build_time_window_graph(df_all, window_size="30s")
        baseline      = compute_baseline_stats(df_all)
        score_df      = compute_node_anomaly_scores(df_all, baseline, window_size="30s")
        gnn_dataset   = build_gnn_dataset(snapshots_raw, score_df, NODE_ORDER)
    else:
        # Synthetic fallback: T=10 snapshots
        T = 10
        A = get_adjacency_matrix(G_base, NODE_ORDER)
        X, _ = get_node_feature_matrix(G_base, NODE_ORDER)
        import pandas as pd
        ts = pd.Timestamp("2024-01-01", tz="UTC")
        gnn_dataset = [
            {"A": A, "X": X + np.random.randn(*X.shape) * 0.1,
             "y": np.random.randint(0, 2, N).astype(np.float32),
             "timestamp": ts + pd.Timedelta(seconds=10 * i)}
            for i in range(T)
        ]

    # Build temporal windows
    temporal_samples = build_temporal_dataset(gnn_dataset, window_len=3, step=1)
    print(f"Temporal windows: {len(temporal_samples)}")

    if temporal_samples:
        # Create and train TGNN
        model = TemporalGNN(
            in_features=F,
            gnn_hidden=16,
            gru_hidden=16,
            gnn_layers=1,
            gru_layers=1,
        )
        print(f"TGNN parameters: {model.count_parameters()}")
        history = train_temporal_gnn(model, temporal_samples, epochs=30, verbose=True)
        metrics = evaluate_temporal_gnn(model, temporal_samples)
        print(f"TGNN evaluation: {metrics}")

        # Propagation prediction
        result = predict_propagation_sequence(model, gnn_dataset, NODE_ORDER, window_len=3)
        print(f"Predicted fault nodes: {result['predicted_fault_nodes']}")
        print(f"Propagation order: {result['propagation_order']}")
