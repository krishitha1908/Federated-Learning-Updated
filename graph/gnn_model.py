"""
Graph Neural Network models for network fault detection.

Implements GCN and GraphSAGE from scratch using PyTorch (no torch_geometric
dependency).  Both models learn node embeddings by aggregating neighbourhood
information through the topology adjacency matrix, then classify each node
as faulty or healthy.

Architecture overview
---------------------
Input  : X ∈ ℝ^{N×F}  — node feature matrix
         A ∈ ℝ^{N×N}  — row-normalised adjacency (with self-loops)

GCN    : H^{(l+1)} = σ( A · H^{(l)} · W^{(l)} )
         Standard Kipf & Welling (2017) layer

GraphSAGE: H^{(l+1)}_v = σ( W · CONCAT( H^{(l)}_v, MEAN(H^{(l)}_u, u∈N(v)) ) )
           Hamilton et al. (2017) mean aggregator

Output : per-node fault probability  ∈ [0, 1]^N
         (binary classification: 0=normal, 1=fault)

Usage
-----
    from graph.gnn_model import GCNFaultDetector, GraphSAGEFaultDetector, train_gnn

    model = GCNFaultDetector(in_features=12, hidden_dim=32, num_layers=2)
    metrics = train_gnn(model, A, X, y, epochs=100)
    probs   = model.predict_proba(A, X)   # shape (N,)
"""

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ============================================================================
# GCN layer
# ============================================================================

class GCNLayer(nn.Module):
    """
    Single graph convolutional layer.

    H_out = σ( Â · H_in · W )
    where Â = D^{-1/2} (A + I) D^{-1/2}  (symmetric normalisation)
    or    Â = D^{-1}  (A + I)              (row normalisation — we precompute this)

    In practice we receive the pre-normalised adjacency from
    topology.get_adjacency_matrix() and just do A_hat @ H @ W.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias   = nn.Parameter(torch.FloatTensor(out_features)) if bias else None
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # Glorot / Xavier uniform initialisation
        std = math.sqrt(2.0 / (self.in_features + self.out_features))
        nn.init.uniform_(self.weight, -std, std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, A: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        A : (N, N) pre-normalised adjacency tensor
        H : (N, in_features) node feature tensor

        Returns
        -------
        (N, out_features) updated node representations
        """
        # Message passing: aggregate neighbour features
        support = torch.mm(H, self.weight)          # (N, out)
        out     = torch.mm(A, support)              # (N, out)  — neighbourhood agg.
        if self.bias is not None:
            out = out + self.bias
        return out


# ============================================================================
# GraphSAGE layer (mean aggregator)
# ============================================================================

class GraphSAGELayer(nn.Module):
    """
    GraphSAGE layer with mean neighbourhood aggregation.

    H_out_v = σ( W_self · H_v  ‖  W_neigh · mean(H_u, u∈N(v)) )

    The two weight matrices are concatenated then projected, matching the
    original Hamilton et al. (2017) formulation.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        # Project self + aggregated neighbour (concatenated)
        self.linear = nn.Linear(in_features * 2, out_features, bias=bias)
        nn.init.xavier_uniform_(self.linear.weight)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)

    def forward(self, A: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        A : (N, N) normalised adjacency (row sums = 1 gives mean aggregation)
        H : (N, in_features)

        Returns
        -------
        (N, out_features)
        """
        # Mean neighbour aggregation via normalised adjacency
        neigh_agg = torch.mm(A, H)                      # (N, in_features)
        combined  = torch.cat([H, neigh_agg], dim=1)    # (N, 2*in_features)
        return self.linear(combined)


# ============================================================================
# GCN fault detector
# ============================================================================

class GCNFaultDetector(nn.Module):
    """
    Multi-layer GCN for per-node binary fault classification.

    Architecture: GCNLayer × num_layers → Linear → Sigmoid

    Attributes
    ----------
    in_features : number of input node features
    hidden_dim  : width of hidden GCN layers
    num_layers  : number of GCN message-passing steps
    dropout     : dropout probability applied between layers
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim  = hidden_dim
        self.num_layers  = num_layers
        self.dropout_p   = dropout

        layers = []
        for i in range(num_layers):
            fan_in  = in_features if i == 0 else hidden_dim
            layers.append(GCNLayer(fan_in, hidden_dim))
        self.gcn_layers = nn.ModuleList(layers)

        self.dropout    = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.classifier.weight)

    def forward(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        A : (N, N) normalised adjacency
        X : (N, F) node features

        Returns
        -------
        (N,) fault probabilities in [0, 1]
        """
        H = X
        for i, layer in enumerate(self.gcn_layers):
            H = layer(A, H)
            H = F.relu(H)
            if i < self.num_layers - 1:
                H = self.dropout(H)

        # Per-node classification
        logits = self.classifier(H).squeeze(-1)     # (N,)
        return torch.sigmoid(logits)

    def get_embeddings(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """Return the final hidden-layer node embeddings before classification."""
        H = X
        for i, layer in enumerate(self.gcn_layers):
            H = layer(A, H)
            H = F.relu(H)
            if i < self.num_layers - 1:
                H = self.dropout(H)
        return H                                    # (N, hidden_dim)

    def predict(self, A: torch.Tensor, X: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Binary predictions (0/1) for each node."""
        with torch.no_grad():
            probs = self.forward(A, X)
        return (probs >= threshold).long()

    def predict_proba(
        self,
        A: np.ndarray,
        X: np.ndarray,
    ) -> np.ndarray:
        """
        Numpy-friendly interface — accepts arrays, returns numpy array of shape (N,).
        """
        A_t = torch.FloatTensor(A)
        X_t = torch.FloatTensor(X)
        self.eval()
        with torch.no_grad():
            return self.forward(A_t, X_t).cpu().numpy()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================================
# GraphSAGE fault detector
# ============================================================================

class GraphSAGEFaultDetector(nn.Module):
    """
    Multi-layer GraphSAGE for per-node binary fault classification.

    Uses mean aggregation, which is efficient and works well on small graphs.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim  = hidden_dim
        self.num_layers  = num_layers
        self.dropout_p   = dropout

        layers = []
        for i in range(num_layers):
            fan_in  = in_features if i == 0 else hidden_dim
            layers.append(GraphSAGELayer(fan_in, hidden_dim))
        self.sage_layers = nn.ModuleList(layers)

        self.dropout    = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.classifier.weight)

    def forward(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        A : (N, N) normalised adjacency
        X : (N, F) node features

        Returns
        -------
        (N,) fault probabilities
        """
        H = X
        for i, layer in enumerate(self.sage_layers):
            H = layer(A, H)
            H = F.relu(H)
            if i < self.num_layers - 1:
                H = self.dropout(H)

        logits = self.classifier(H).squeeze(-1)
        return torch.sigmoid(logits)

    def get_embeddings(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """Return final hidden node embeddings."""
        H = X
        for i, layer in enumerate(self.sage_layers):
            H = layer(A, H)
            H = F.relu(H)
            if i < self.num_layers - 1:
                H = self.dropout(H)
        return H

    def predict(self, A: torch.Tensor, X: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        with torch.no_grad():
            probs = self.forward(A, X)
        return (probs >= threshold).long()

    def predict_proba(self, A: np.ndarray, X: np.ndarray) -> np.ndarray:
        A_t = torch.FloatTensor(A)
        X_t = torch.FloatTensor(X)
        self.eval()
        with torch.no_grad():
            return self.forward(A_t, X_t).cpu().numpy()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================================
# Training utilities
# ============================================================================

def _build_node_labels(
    node_order: List[str],
    anomaly_scores: Optional[Dict[str, float]] = None,
    fault_nodes: Optional[List[str]] = None,
) -> torch.Tensor:
    """
    Build a per-node binary label tensor.

    Priority:
    1. If `fault_nodes` list is given, label those nodes as 1.
    2. If `anomaly_scores` dict is given, label nodes with score ≥ 1.0 as 1.
    3. Otherwise all zeros.

    Returns shape (N,) float tensor.
    """
    N = len(node_order)
    labels = torch.zeros(N, dtype=torch.float32)

    if fault_nodes is not None:
        for i, n in enumerate(node_order):
            if n in fault_nodes:
                labels[i] = 1.0
    elif anomaly_scores is not None:
        for i, n in enumerate(node_order):
            if anomaly_scores.get(n, 0.0) >= 1.0:
                labels[i] = 1.0

    return labels


def train_gnn(
    model: nn.Module,
    A: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    pos_weight: Optional[float] = None,
    patience: int = 30,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Train a GNN model (GCN or GraphSAGE) for per-node fault classification.

    Parameters
    ----------
    model       : GCNFaultDetector or GraphSAGEFaultDetector
    A           : (N, N) normalised adjacency matrix (numpy)
    X           : (N, F) node feature matrix (numpy)
    y           : (N,)   binary node labels (numpy, 0 or 1)
    epochs      : maximum training epochs
    lr          : learning rate
    weight_decay: L2 regularisation on weights
    pos_weight  : class-imbalance correction weight for the positive class;
                  None = compute automatically from label distribution
    patience    : early-stopping patience (epochs without loss improvement)
    verbose     : print loss every 20 epochs

    Returns
    -------
    Dict with keys: train_loss, train_acc  (one value per epoch)
    """
    A_t = torch.FloatTensor(A)
    X_t = torch.FloatTensor(X)
    y_t = torch.FloatTensor(y)

    # Positive class weight for imbalanced data
    if pos_weight is None:
        n_pos = y_t.sum().item()
        n_neg = len(y_t) - n_pos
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
        optimiser.zero_grad()

        # Forward pass — get raw logits for BCEWithLogitsLoss
        H = X_t
        if isinstance(model, GCNFaultDetector):
            layers = model.gcn_layers
        else:
            layers = model.sage_layers

        for i, layer in enumerate(layers):
            H = layer(A_t, H)
            H = F.relu(H)
            if i < len(layers) - 1:
                H = model.dropout(H)

        logits = model.classifier(H).squeeze(-1)
        loss   = criterion(logits, y_t)

        loss.backward()
        # Gradient clipping to stabilise training on small graphs
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()

        # Metrics
        with torch.no_grad():
            probs  = torch.sigmoid(logits)
            preds  = (probs >= 0.5).float()
            acc    = (preds == y_t).float().mean().item()

        history["train_loss"].append(float(loss.item()))
        history["train_acc"].append(float(acc))

        if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
            log.info("Epoch %3d | loss=%.4f | acc=%.4f", epoch, loss.item(), acc)

        # Early stopping
        if loss.item() < best_loss - 1e-4:
            best_loss  = loss.item()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("Early stopping at epoch %d (patience=%d)", epoch, patience)
                break

    model.eval()
    return history


# ============================================================================
# Focal loss  [WS3 – 3.4]
# ============================================================================

def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: float = 0.75,
) -> torch.Tensor:
    """
    Binary focal loss for class-imbalanced node classification.

    FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)

    Parameters
    ----------
    logits  : (N,) raw pre-sigmoid logits
    targets : (N,) binary labels {0.0, 1.0}
    gamma   : focusing exponent — down-weights well-classified easy examples
              (2.0 is the standard Lin et al. 2017 default)
    alpha   : positive-class weight (0.75 → more emphasis on fault nodes)

    Why it matters for WS3 [3.4]
    -----------------------------
    Fault nodes are ~3–10 % of the dataset.  Standard BCE, even with
    pos_weight, still accumulates large gradients from the many easy
    "true-normal" predictions.  Focal loss multiplies each sample's loss by
    (1 - p_t)^γ, so confidently-correct normal predictions contribute almost
    zero gradient, letting the model focus on the rare hard fault cases.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t     = torch.sigmoid(logits) * targets + (1 - torch.sigmoid(logits)) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t) ** gamma * bce).mean()


def train_gnn_focal(
    model: nn.Module,
    A: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.75,
    patience: int = 30,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Train a GCN / GraphSAGE model using **focal loss** instead of weighted BCE.

    Drop-in replacement for ``train_gnn()``.  All other parameters are identical.

    Parameters
    ----------
    focal_gamma : γ — focusing exponent (default 2.0)
    focal_alpha : α — positive class weight (default 0.75)

    Returns
    -------
    Dict with keys: train_loss, train_acc  (one value per epoch)
    """
    A_t = torch.FloatTensor(A)
    X_t = torch.FloatTensor(X)
    y_t = torch.FloatTensor(y)

    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: Dict[str, List[float]] = {"train_loss": [], "train_acc": []}
    best_loss, no_improve = float("inf"), 0

    # Determine layer list regardless of model type
    if isinstance(model, GCNFaultDetector):
        layers = model.gcn_layers
    else:
        layers = model.sage_layers

    model.train()
    for epoch in range(epochs):
        optimiser.zero_grad()

        H = X_t
        for i, layer in enumerate(layers):
            H = layer(A_t, H)
            H = F.relu(H)
            if i < len(layers) - 1:
                H = model.dropout(H)

        logits = model.classifier(H).squeeze(-1)
        loss   = focal_loss(logits, y_t, gamma=focal_gamma, alpha=focal_alpha)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()

        with torch.no_grad():
            probs = torch.sigmoid(logits)
            acc   = ((probs >= 0.5).float() == y_t).float().mean().item()

        history["train_loss"].append(float(loss.item()))
        history["train_acc"].append(float(acc))

        if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
            log.info("Focal Epoch %3d | loss=%.4f | acc=%.4f", epoch, loss.item(), acc)

        if loss.item() < best_loss - 1e-4:
            best_loss, no_improve = loss.item(), 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("Focal early stopping at epoch %d (patience=%d)", epoch, patience)
                break

    model.eval()
    return history


def tune_threshold_on_val(
    model: nn.Module,
    val_samples: List[Dict],
    threshold_range: np.ndarray = None,
) -> float:
    """
    Find the probability threshold that maximises F1 on validation snapshots.

    Searches ``threshold_range`` (default: 0.05 to 0.95 in steps of 0.05).
    Returns the best threshold as a float.

    Parameters
    ----------
    model        : trained GCN / GraphSAGE model
    val_samples  : list of {"A", "X", "y"} GNN snapshot dicts (validation set)
    threshold_range : 1-D array of candidate thresholds

    Returns
    -------
    best_threshold : float in (0, 1)
    """
    if threshold_range is None:
        threshold_range = np.arange(0.05, 0.96, 0.05)

    if not val_samples:
        log.warning("tune_threshold_on_val: no validation samples — returning 0.5")
        return 0.5

    # Collect all probabilities and labels across validation snapshots
    model.eval()
    all_probs, all_labels = [], []
    for s in val_samples:
        probs = model.predict_proba(s["A"], s["X"])
        all_probs.extend(probs.tolist())
        all_labels.extend(s["y"].astype(int).tolist())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)

    best_t, best_f1 = 0.5, -1.0
    for t in threshold_range:
        preds = (all_probs >= t).astype(int)
        tp = int(((preds == 1) & (all_labels == 1)).sum())
        fp = int(((preds == 1) & (all_labels == 0)).sum())
        fn = int(((preds == 0) & (all_labels == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            best_t  = float(t)

    log.info("Threshold tuned: t=%.2f → val F1=%.4f", best_t, best_f1)
    return best_t


def evaluate_gnn(
    model: nn.Module,
    A: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Evaluate a trained GNN on node-level labels.

    Returns accuracy, precision, recall, f1, and per-node predictions.
    """
    model.eval()
    probs = model.predict_proba(A, X)
    preds = (probs >= threshold).astype(int)
    y_int = y.astype(int)

    tp = int(((preds == 1) & (y_int == 1)).sum())
    fp = int(((preds == 1) & (y_int == 0)).sum())
    fn = int(((preds == 0) & (y_int == 1)).sum())
    tn = int(((preds == 0) & (y_int == 0)).sum())

    acc       = (tp + tn) / max(len(y_int), 1)
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "accuracy":  round(acc,       4),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "predictions":   preds.tolist(),
        "probabilities": probs.tolist(),
    }


# ============================================================================
# Dataset builder — convert telemetry snapshots to (A, X, y) tensors
# ============================================================================

def build_gnn_dataset(
    snapshots: List[Tuple],          # List[(G, timestamp)]
    anomaly_score_df: "pd.DataFrame",
    node_order: Optional[List[str]] = None,
    feature_keys: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Convert a list of graph snapshots to training samples for the GNN.

    Each sample is a dict:
        {
            "A": np.ndarray (N, N),
            "X": np.ndarray (N, F),
            "y": np.ndarray (N,),    # per-node binary fault labels
            "timestamp": pd.Timestamp,
        }

    Parameters
    ----------
    snapshots          : output of topology.build_time_window_graph()
    anomaly_score_df   : output of propagation.compute_node_anomaly_scores()
    node_order         : canonical node ordering
    feature_keys       : telemetry features to include in X
    """
    import pandas as pd
    from graph.topology import (
        get_adjacency_matrix,
        get_node_feature_matrix,
        NODE_ORDER,
    )

    if node_order is None:
        node_order = NODE_ORDER

    samples = []
    for G, ts in snapshots:
        # Adjacency matrix
        A = get_adjacency_matrix(G, node_order=node_order)

        # Node feature matrix
        X, _ = get_node_feature_matrix(G, node_order=node_order, feature_keys=feature_keys)

        # Node labels from anomaly scores at this window
        window_scores = anomaly_score_df[
            anomaly_score_df["window_start"] == ts
        ] if not anomaly_score_df.empty else pd.DataFrame()

        y = np.zeros(len(node_order), dtype=np.float32)
        if not window_scores.empty:
            for _, row in window_scores.iterrows():
                node = row["node"]
                if node in node_order:
                    y[node_order.index(node)] = float(row["is_anomaly"])

        samples.append({"A": A, "X": X, "y": y, "timestamp": ts})

    log.info("Built GNN dataset: %d samples, %d nodes, %d features",
             len(samples),
             len(node_order),
             samples[0]["X"].shape[1] if samples else 0)
    return samples


# ============================================================================
# Model factory
# ============================================================================

def create_gnn_model(
    model_type: str = "gcn",
    in_features: int = 12,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
) -> nn.Module:
    """
    Factory function for GNN models.

    Parameters
    ----------
    model_type  : "gcn" or "graphsage"
    in_features : number of input node features
    hidden_dim  : hidden layer width
    num_layers  : number of message-passing layers
    dropout     : dropout probability

    Returns
    -------
    GCNFaultDetector or GraphSAGEFaultDetector
    """
    model_type = model_type.lower()
    if model_type == "gcn":
        model = GCNFaultDetector(in_features, hidden_dim, num_layers, dropout)
    elif model_type in ("graphsage", "sage"):
        model = GraphSAGEFaultDetector(in_features, hidden_dim, num_layers, dropout)
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Use 'gcn' or 'graphsage'.")

    log.info(
        "Created %s model: in=%d, hidden=%d, layers=%d, params=%d",
        model_type.upper(), in_features, hidden_dim, num_layers,
        model.count_parameters(),
    )
    return model


def get_model_weights(model: nn.Module) -> List[np.ndarray]:
    """Extract model parameters as a list of numpy arrays (for FL weight sharing)."""
    return [p.detach().cpu().numpy().copy() for p in model.parameters()]


def set_model_weights(model: nn.Module, weights: List[np.ndarray]) -> None:
    """Apply a list of numpy weight arrays to model parameters (for FL aggregation)."""
    with torch.no_grad():
        for param, w in zip(model.parameters(), weights):
            param.copy_(torch.FloatTensor(w))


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
    from graph.topology import build_graph, get_adjacency_matrix, get_node_feature_matrix, NODE_ORDER, add_telemetry_to_graph

    # Build graph with telemetry
    G = build_graph()
    try:
        df = pd.read_csv("telemetry/data/fault_packet_loss_30.csv")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        G = add_telemetry_to_graph(G, df)
    except FileNotFoundError:
        log.warning("Telemetry data not found, using structural features only")

    A, _ = get_adjacency_matrix(G, NODE_ORDER), None
    A    = get_adjacency_matrix(G, NODE_ORDER)
    X, feat_names = get_node_feature_matrix(G, NODE_ORDER)

    N, F = X.shape
    print(f"Graph: {N} nodes, {F} features per node")
    print(f"Adjacency:\n{A}")

    # Synthetic labels — mark O1, O2 as faulty
    y = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])[:N]

    # Train GCN
    gcn = create_gnn_model("gcn", in_features=F, hidden_dim=32, num_layers=2)
    print(f"\nGCN parameters: {gcn.count_parameters()}")
    history = train_gnn(gcn, A, X, y, epochs=100, lr=5e-3, verbose=True)
    metrics = evaluate_gnn(gcn, A, X, y)
    print(f"GCN evaluation: {metrics}")

    # Train GraphSAGE
    sage = create_gnn_model("graphsage", in_features=F, hidden_dim=32, num_layers=2)
    print(f"\nGraphSAGE parameters: {sage.count_parameters()}")
    history_s = train_gnn(sage, A, X, y, epochs=100, lr=5e-3, verbose=True)
    metrics_s = evaluate_gnn(sage, A, X, y)
    print(f"GraphSAGE evaluation: {metrics_s}")

    # Node embeddings
    A_t = torch.FloatTensor(A)
    X_t = torch.FloatTensor(X)
    emb = gcn.get_embeddings(A_t, X_t)
    print(f"\nGCN node embeddings shape: {emb.shape}")
