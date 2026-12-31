"""
graph/hetero_gnn.py
====================
Heterogeneous Graph Neural Network for cross-domain network fault detection.

Workstream 3, Task [3.3]:
  Represent optical, router, switch and application node types with
  SEPARATE weight matrices per (source_type, destination_type) pair.
  This lets the model learn domain-specific propagation patterns rather
  than forcing the same weights across all 4 domains.

Architecture
------------
For each message-passing step:

  1. Per-type projection:
       for each node type t:
           H_t = X_t @ W_proj_t          # project raw features

  2. Heterogeneous aggregation:
       for each edge type (src_type → dst_type):
           M_{s→d} = A_{s→d} @ H_s @ W_msg_{s→d}

  3. Node-type update:
       for each dst_type d:
           H_d_new = σ( CONCAT([M_{*→d}]) @ W_upd_d + b_d )

  4. Final classifier:
       logit_v = Linear(H_v_last) → sigmoid → fault prob

The adjacency matrix is split into per-link-type blocks using the domain
information from topology.NODE_LABELS.

Usage
-----
    from graph.hetero_gnn import HeteroGNN, train_hetero_gnn, evaluate_hetero_gnn

    model = HeteroGNN(in_features=12, hidden_dim=32)
    history = train_hetero_gnn(model, gnn_samples, epochs=200)
    metrics = evaluate_hetero_gnn(model, test_samples)
"""

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

# ── Domain / node-type definitions (must match topology.py) ──────────────────

NODE_TYPES: List[str] = ["optical", "ip-mpls", "datacentre", "application"]

# Map node name → type index
NODE_TYPE_MAP: Dict[str, int] = {
    "O1":   0,   # optical
    "O2":   0,   # optical
    "R1":   1,   # ip-mpls
    "R2":   1,   # ip-mpls
    "SW1":  2,   # datacentre
    "APP1": 3,   # application
}

# All (src_type, dst_type) edge-type pairs that can exist in the topology
# O→O, O→R, R→R, R→SW, SW→APP  (directed)
EDGE_TYPES: List[Tuple[int, int]] = [
    (0, 0),  # optical  → optical
    (0, 1),  # optical  → ip-mpls
    (1, 1),  # ip-mpls  → ip-mpls
    (1, 2),  # ip-mpls  → datacentre
    (2, 3),  # datacentre → application
]

N_TYPES = len(NODE_TYPES)


# ── Utility: build typed sub-adjacency matrices ───────────────────────────────

def build_typed_adjacency(
    A: np.ndarray,
    node_order: List[str],
) -> Dict[Tuple[int, int], np.ndarray]:
    """
    Split a full (N, N) adjacency matrix into per-(src_type, dst_type) blocks.

    Returns a dict mapping (src_type_idx, dst_type_idx) → (N, N) float32 array.
    Each entry A[i, j] is kept only if node_order[i] has src_type and
    node_order[j] has dst_type; all other entries are zeroed.

    Parameters
    ----------
    A          : (N, N) full normalised adjacency
    node_order : canonical list of node names

    Returns
    -------
    Dict[(src_t, dst_t)] → (N, N) sub-adjacency (row-normalised)
    """
    N = len(node_order)
    type_indices = np.array(
        [NODE_TYPE_MAP.get(n, 0) for n in node_order], dtype=np.int64
    )

    typed: Dict[Tuple[int, int], np.ndarray] = {}

    for src_t, dst_t in EDGE_TYPES:
        mask = np.zeros((N, N), dtype=np.float32)
        for i in range(N):
            for j in range(N):
                if type_indices[i] == src_t and type_indices[j] == dst_t:
                    mask[i, j] = A[i, j]

        # Row-normalise the sub-block so message weights sum to 1
        row_sums = mask.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        typed[(src_t, dst_t)] = mask / row_sums

    return typed


# ── Heterogeneous GCN layer ───────────────────────────────────────────────────

class HeteroGCNLayer(nn.Module):
    """
    One heterogeneous message-passing step.

    For each edge type (s, d) there is a separate weight matrix W_{s→d}.
    Messages from all source types are summed at each destination node,
    then passed through a type-specific update projection W_upd_d.

    Parameters
    ----------
    in_features   : input feature dimension (same for all types)
    out_features  : output embedding dimension
    edge_types    : list of (src_type, dst_type) int tuples
    n_types       : number of distinct node types
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        edge_types: List[Tuple[int, int]] = EDGE_TYPES,
        n_types: int = N_TYPES,
    ):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.edge_types   = edge_types
        self.n_types      = n_types

        # Per-edge-type message weight: W_{src→dst}
        self.msg_weights = nn.ParameterDict()
        for s, d in edge_types:
            key = f"{s}_{d}"
            w = nn.Parameter(torch.FloatTensor(in_features, out_features))
            nn.init.xavier_uniform_(w)
            self.msg_weights[key] = w

        # Per-node-type update projection + bias
        self.upd_weights = nn.ParameterList([
            nn.Parameter(torch.FloatTensor(out_features, out_features))
            for _ in range(n_types)
        ])
        self.upd_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(out_features))
            for _ in range(n_types)
        ])
        for w in self.upd_weights:
            nn.init.xavier_uniform_(w)

        # Self-loop projection (type-specific)
        self.self_weights = nn.ParameterList([
            nn.Parameter(torch.FloatTensor(in_features, out_features))
            for _ in range(n_types)
        ])
        for w in self.self_weights:
            nn.init.xavier_uniform_(w)

    def forward(
        self,
        typed_A: Dict[Tuple[int, int], torch.Tensor],  # (src_t,dst_t) → (N,N)
        H: torch.Tensor,                                # (N, in_features)
        type_indices: torch.Tensor,                     # (N,) int64 node type ids
    ) -> torch.Tensor:
        """
        Returns
        -------
        H_new : (N, out_features)
        """
        N = H.shape[0]
        # Accumulate messages into an aggregated tensor per node
        agg = torch.zeros(N, self.out_features, device=H.device)

        for (s, d), A_block in typed_A.items():
            w = self.msg_weights[f"{s}_{d}"]
            # Messages from source nodes: (N, out)
            msg = torch.mm(H, w)
            # Propagate over sub-adjacency to destination nodes: (N, out)
            agg = agg + torch.mm(A_block, msg)

        # Self-loop: type-specific projection of own features
        self_msg = torch.zeros(N, self.out_features, device=H.device)
        for t in range(self.n_types):
            mask = (type_indices == t).float().unsqueeze(-1)   # (N,1)
            self_msg = self_msg + mask * torch.mm(H, self.self_weights[t])

        combined = agg + self_msg   # (N, out_features)

        # Type-specific update projection
        H_new = torch.zeros(N, self.out_features, device=H.device)
        for t in range(self.n_types):
            mask = (type_indices == t).float().unsqueeze(-1)
            upd  = torch.mm(combined, self.upd_weights[t]) + self.upd_biases[t]
            H_new = H_new + mask * upd

        return H_new


# ── Full HeteroGNN model ──────────────────────────────────────────────────────

class HeteroGNN(nn.Module):
    """
    Heterogeneous GNN for per-node binary fault classification.

    Stacks ``num_layers`` HeteroGCNLayers, then classifies each node with a
    type-specific linear head.

    Parameters
    ----------
    in_features : F — raw node feature dimension
    hidden_dim  : embedding width at every layer
    num_layers  : number of het. message-passing steps (default 2)
    dropout     : inter-layer dropout probability
    node_order  : canonical list of node names (used to build typed adjacency)
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2,
        node_order: Optional[List[str]] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim  = hidden_dim
        self.num_layers  = num_layers

        if node_order is None:
            from graph.topology import NODE_ORDER
            node_order = NODE_ORDER
        self.node_order = node_order

        # Build type-index tensor (fixed, registered as buffer so it moves with device)
        type_ids = torch.tensor(
            [NODE_TYPE_MAP.get(n, 0) for n in node_order], dtype=torch.long
        )
        self.register_buffer("type_indices", type_ids)

        # Heterogeneous layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            fan_in = in_features if i == 0 else hidden_dim
            self.layers.append(
                HeteroGCNLayer(fan_in, hidden_dim, EDGE_TYPES, N_TYPES)
            )

        self.dropout    = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.classifier.weight)

    def _get_typed_A_tensors(
        self, A: np.ndarray
    ) -> Dict[Tuple[int, int], torch.Tensor]:
        """Build typed sub-adjacency tensors from a full numpy A."""
        typed_np = build_typed_adjacency(A, self.node_order)
        return {k: torch.FloatTensor(v) for k, v in typed_np.items()}

    def forward(
        self,
        A: np.ndarray,
        X: np.ndarray,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        A : (N, N) full normalised adjacency (numpy)
        X : (N, F) node features (numpy)

        Returns
        -------
        probs : (N,) fault probabilities in [0, 1]
        """
        typed_A = self._get_typed_A_tensors(A)
        H = torch.FloatTensor(X)

        for i, layer in enumerate(self.layers):
            H = layer(typed_A, H, self.type_indices)
            H = F.relu(H)
            if i < self.num_layers - 1:
                H = self.dropout(H)

        logits = self.classifier(H).squeeze(-1)   # (N,)
        return torch.sigmoid(logits)

    def get_logits(self, A: np.ndarray, X: np.ndarray) -> torch.Tensor:
        """Return raw logits (before sigmoid) for use with BCEWithLogitsLoss."""
        typed_A = self._get_typed_A_tensors(A)
        H = torch.FloatTensor(X)

        for i, layer in enumerate(self.layers):
            H = layer(typed_A, H, self.type_indices)
            H = F.relu(H)
            if i < self.num_layers - 1:
                H = self.dropout(H)

        return self.classifier(H).squeeze(-1)     # (N,)

    def predict_proba(self, A: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Numpy-friendly probability prediction. Returns (N,) float32."""
        self.eval()
        with torch.no_grad():
            probs = self.forward(A, X)
        return probs.cpu().numpy()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Training ──────────────────────────────────────────────────────────────────

def train_hetero_gnn(
    model: HeteroGNN,
    gnn_samples: List[Dict],
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    use_focal: bool = True,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.75,
    patience: int = 30,
    verbose: bool = False,
) -> Dict[str, List[float]]:
    """
    Train the HeteroGNN on a list of GNN snapshot dicts.

    Uses focal loss by default to handle class imbalance
    (normal nodes vastly outnumber faulty ones).

    Parameters
    ----------
    model        : HeteroGNN instance
    gnn_samples  : list of {"A", "X", "y"} dicts
    epochs       : max training epochs
    lr           : learning rate
    weight_decay : L2 reg
    use_focal    : if True use focal loss; else use weighted BCE
    focal_gamma  : focusing parameter γ (2.0 is the standard default)
    focal_alpha  : balance factor α for positive class (0.75 up-weights faults)
    patience     : early-stopping patience
    verbose      : log every 20 epochs

    Returns
    -------
    {"train_loss": [...], "train_acc": [...]}
    """
    if not gnn_samples:
        log.warning("No GNN samples for HeteroGNN training")
        return {"train_loss": [], "train_acc": []}

    optimiser = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    history: Dict[str, List[float]] = {"train_loss": [], "train_acc": []}
    best_loss, no_improve = float("inf"), 0

    # Compute global pos_weight for fallback BCE
    all_y    = np.concatenate([s["y"] for s in gnn_samples])
    n_pos    = float(all_y.sum())
    n_neg    = float(len(all_y) - n_pos)
    pos_w    = torch.tensor([n_neg / max(n_pos, 1.0)])

    model.train()

    for epoch in range(epochs):
        epoch_loss, epoch_acc, n_samp = 0.0, 0.0, 0

        for sample in gnn_samples:
            A = sample["A"]
            X = sample["X"]
            y_t = torch.FloatTensor(sample["y"])

            optimiser.zero_grad()
            logits = model.get_logits(A, X)   # raw (N,) logits

            if use_focal:
                loss = _focal_loss(logits, y_t, gamma=focal_gamma, alpha=focal_alpha)
            else:
                criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
                loss = criterion(logits, y_t)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()

            with torch.no_grad():
                probs = torch.sigmoid(logits)
                acc   = ((probs >= 0.5).float() == y_t).float().mean().item()

            epoch_loss += loss.item()
            epoch_acc  += acc
            n_samp     += 1

        avg_loss = epoch_loss / max(n_samp, 1)
        avg_acc  = epoch_acc  / max(n_samp, 1)
        history["train_loss"].append(avg_loss)
        history["train_acc"].append(avg_acc)

        if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
            log.info("HeteroGNN Epoch %3d | loss=%.4f | acc=%.4f", epoch, avg_loss, avg_acc)

        if avg_loss < best_loss - 1e-4:
            best_loss, no_improve = avg_loss, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("HeteroGNN early stopping at epoch %d", epoch)
                break

    model.eval()
    return history


def evaluate_hetero_gnn(
    model: HeteroGNN,
    gnn_samples: List[Dict],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Evaluate HeteroGNN across all GNN snapshot samples (node-level).
    Identical interface to evaluate_gnn() in gnn_model.py.
    """
    model.eval()
    all_probs, all_labels = [], []

    for sample in gnn_samples:
        probs = model.predict_proba(sample["A"], sample["X"])
        all_probs.extend(probs.tolist())
        all_labels.extend(sample["y"].astype(int).tolist())

    if not all_probs:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    prob_arr  = np.array(all_probs)
    label_arr = np.array(all_labels)
    pred_arr  = (prob_arr >= threshold).astype(int)

    tp = int(((pred_arr == 1) & (label_arr == 1)).sum())
    fp = int(((pred_arr == 1) & (label_arr == 0)).sum())
    fn = int(((pred_arr == 0) & (label_arr == 1)).sum())
    tn = int(((pred_arr == 0) & (label_arr == 0)).sum())

    total     = tp + fp + fn + tn
    accuracy  = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "accuracy":  round(accuracy,  4),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "probabilities": prob_arr.tolist(),
        "predictions":   pred_arr.tolist(),
    }


# ── Focal loss ────────────────────────────────────────────────────────────────

def _focal_loss(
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
    logits  : (N,) raw logits (pre-sigmoid)
    targets : (N,) binary labels {0.0, 1.0}
    gamma   : focusing exponent — down-weights easy examples
    alpha   : weight for the positive class (0.75 → more weight on faults)
    """
    bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs    = torch.sigmoid(logits)

    # p_t: prob of the TRUE class
    p_t = probs * targets + (1 - probs) * (1 - targets)

    # α_t: alpha for positives, (1-alpha) for negatives
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)

    focal_weight = alpha_t * (1 - p_t) ** gamma
    return (focal_weight * bce_loss).mean()


# ── Main (smoke test) ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(level=_logging.INFO,
                         format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    from graph.topology import NODE_ORDER, build_graph, get_adjacency_matrix, get_node_feature_matrix

    G = build_graph()
    A = get_adjacency_matrix(G, NODE_ORDER)
    X, feat_names = get_node_feature_matrix(G, NODE_ORDER)
    N, F = X.shape

    print(f"Nodes={N}, Features={F}")
    print(f"Node types: {[NODE_TYPE_MAP.get(n) for n in NODE_ORDER]}")

    # Build typed adjacency
    typed = build_typed_adjacency(A, NODE_ORDER)
    for et, mat in typed.items():
        print(f"  Edge type {NODE_TYPES[et[0]]}→{NODE_TYPES[et[1]]}: non-zero={int((mat > 0).sum())}")

    # Train on synthetic labels (O1=fault root)
    y = np.array([1.0, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    model = HeteroGNN(in_features=F, hidden_dim=16, num_layers=2)
    print(f"HeteroGNN parameters: {model.count_parameters()}")

    samples = [{"A": A, "X": X, "y": y}]
    history = train_hetero_gnn(model, samples, epochs=50, verbose=True)
    metrics = evaluate_hetero_gnn(model, samples)
    print(f"HeteroGNN metrics: {metrics}")
