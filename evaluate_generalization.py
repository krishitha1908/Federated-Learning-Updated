"""
Proper Train-Test Evaluation to Detect Overfitting

Tests if the model truly learned patterns or just memorized data by:
1. Training on old 6 scenarios (730 samples)
2. Testing on new 19 diverse scenarios (1,370 samples)
3. Measuring generalization gap

Expected result if working: 85-95% test accuracy (not 100%)
"""

import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from graph.topology import build_topology_graph
from graph.gnn_model import GNNModel, build_gnn_dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).parent
TELEMETRY_DIR = ROOT_DIR / "telemetry" / "data"

# OLD scenarios for training
TRAIN_FILES = [
    "normal_telemetry.csv",
    "fault_packet_loss_10.csv",
    "fault_packet_loss_30.csv",
    "fault_packet_loss_50.csv",
    "fault_latency_50ms.csv",
    "recovery_telemetry.csv",
]

# NEW diverse scenarios for testing
TEST_FILES = [
    f for f in TELEMETRY_DIR.glob("diverse_*.csv")
]

def load_dataset(files):
    """Load and prepare dataset from list of files"""
    dfs = []
    for filename in files:
        if isinstance(filename, Path):
            path = filename
        else:
            path = TELEMETRY_DIR / filename
        
        if not path.exists():
            continue
            
        df = pd.read_csv(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])
        
        # Ensure is_fault label
        if "is_fault" not in df.columns:
            if "fault_label" in df.columns:
                df["is_fault"] = (df["fault_label"] != "normal").astype(int)
            else:
                df["is_fault"] = 0
        
        # Fill missing columns
        for col in ["packet_loss_percentage", "avg_latency_ms"]:
            if col not in df.columns:
                df[col] = 0.0
                
        dfs.append(df)
    
    if not dfs:
        raise ValueError("No data loaded!")
    
    return pd.concat(dfs, ignore_index=True)

def prepare_gnn_data(df):
    """Convert dataframe to GNN format"""
    # Group by timestamp windows (30s)
    df = df.sort_values("timestamp")
    df["window"] = (df["timestamp"] - df["timestamp"].min()).dt.total_seconds() // 30
    
    snapshots = []
    labels = []
    
    for window_id, window_df in df.groupby("window"):
        if len(window_df) < 3:  # Need at least 3 nodes
            continue
            
        # Build graph for this window
        G = build_topology_graph()
        
        # Aggregate metrics per node
        node_data = window_df.groupby("node").agg({
            "packet_loss_percentage": "mean",
            "avg_latency_ms": "mean",
            "cpu_load": "mean",
            "rx_packets": "sum",
            "tx_packets": "sum",
            "is_fault": "max"  # Window has fault if any node has fault
        }).reset_index()
        
        # Build feature matrix (6 nodes x features)
        node_order = ["O1", "O2", "R1", "R2", "SW1", "APP1"]
        features = []
        
        for node in node_order:
            node_row = node_data[node_data["node"] == node]
            if len(node_row) == 0:
                features.append([0, 0, 0, 0, 0])  # Missing node
            else:
                row = node_row.iloc[0]
                features.append([
                    row["packet_loss_percentage"],
                    row["avg_latency_ms"],
                    row["cpu_load"],
                    row["rx_packets"],
                    row["tx_packets"]
                ])
        
        X = torch.tensor(features, dtype=torch.float32)
        
        # Label: window is faulty if packet loss > 5% OR latency > 20ms
        window_fault = (
            (node_data["packet_loss_percentage"].mean() > 5) or 
            (node_data["avg_latency_ms"].mean() > 20)
        )
        y = torch.tensor([1 if window_fault else 0], dtype=torch.long)
        
        snapshots.append(X)
        labels.append(y)
    
    return snapshots, labels

def evaluate_model(model, snapshots, labels, desc=""):
    """Evaluate model on dataset"""
    model.eval()
    all_preds = []
    all_labels = []
    
    # Use fixed adjacency for 6-node topology
    edge_index = torch.tensor([
        [0, 1, 2, 3, 4],  # From nodes
        [1, 2, 3, 4, 5]   # To nodes
    ], dtype=torch.long)
    
    with torch.no_grad():
        for X, y in zip(snapshots, labels):
            out = model(X, edge_index)
            pred = out.argmax(dim=-1)
            
            # Graph-level prediction (majority vote)
            graph_pred = 1 if pred.sum() >= 3 else 0
            
            all_preds.append(graph_pred)
            all_labels.append(y.item())
    
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    log.info(f"{desc}")
    log.info(f"  Accuracy : {acc:.1%}")
    log.info(f"  Precision: {prec:.1%}")
    log.info(f"  Recall   : {rec:.1%}")
    log.info(f"  F1 Score : {f1:.1%}")
    log.info("")
    
    return acc, prec, rec, f1

def main():
    log.info("=" * 70)
    log.info(" GENERALIZATION TEST: Old vs New Data")
    log.info("=" * 70)
    log.info("")
    
    # Load data
    log.info("Loading datasets...")
    train_df = load_dataset(TRAIN_FILES)
    test_df = load_dataset(TEST_FILES)
    
    log.info(f"  Train (old scenarios): {len(train_df)} rows")
    log.info(f"  Test (new diverse):    {len(test_df)} rows")
    log.info("")
    
    # Prepare GNN data
    log.info("Preparing GNN snapshots...")
    train_snapshots, train_labels = prepare_gnn_data(train_df)
    test_snapshots, test_labels = prepare_gnn_data(test_df)
    
    log.info(f"  Train windows: {len(train_snapshots)}")
    log.info(f"  Test windows:  {len(test_snapshots)}")
    log.info("")
    
    # Train model on OLD data only
    log.info("Training GNN on OLD scenarios (6 experiments)...")
    model = GNNModel(
        in_channels=5,  # 5 features
        hidden_channels=32,
        num_classes=2,
        model_type="gcn",
        num_layers=2
    )
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    edge_index = torch.tensor([
        [0, 1, 2, 3, 4],
        [1, 2, 3, 4, 5]
    ], dtype=torch.long)
    
    model.train()
    for epoch in range(50):
        total_loss = 0
        for X, y in zip(train_snapshots, train_labels):
            optimizer.zero_grad()
            out = model(X, edge_index)
            
            # Use max node prediction as graph prediction
            graph_out = out.max(dim=0, keepdim=True)[0]
            loss = F.cross_entropy(graph_out, y)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            log.info(f"  Epoch {epoch+1}/50, Loss: {total_loss/len(train_snapshots):.4f}")
    
    log.info("")
    log.info("=" * 70)
    log.info(" RESULTS")
    log.info("=" * 70)
    log.info("")
    
    # Evaluate on both sets
    train_acc, _, _, train_f1 = evaluate_model(model, train_snapshots, train_labels, "📊 TRAIN SET (old 6 scenarios):")
    test_acc, _, _, test_f1 = evaluate_model(model, test_snapshots, test_labels, "🎯 TEST SET (new 19 diverse scenarios):")
    
    # Compute generalization gap
    gap = train_acc - test_acc
    
    log.info("=" * 70)
    log.info(" GENERALIZATION ANALYSIS")
    log.info("=" * 70)
    log.info(f"  Train accuracy:  {train_acc:.1%}")
    log.info(f"  Test accuracy:   {test_acc:.1%}")
    log.info(f"  Accuracy gap:    {gap:.1%}")
    log.info("")
    
    if gap < 0.05:
        log.info("  ✅ EXCELLENT: Model generalizes well! (gap < 5%)")
    elif gap < 0.10:
        log.info("  ✓ GOOD: Reasonable generalization (gap < 10%)")
    elif gap < 0.20:
        log.info("  ⚠️  MODERATE: Some overfitting detected (gap < 20%)")
    else:
        log.info("  ❌ POOR: Severe overfitting! (gap >= 20%)")
    
    log.info("")
    
    if test_acc > 0.85:
        log.info("  🎯 Test accuracy > 85%: Model learned meaningful patterns!")
    elif test_acc > 0.70:
        log.info("  📊 Test accuracy > 70%: Decent performance, room for improvement")
    else:
        log.info("  🔴 Test accuracy < 70%: Model struggles with new scenarios")
    
    log.info("")

if __name__ == "__main__":
    main()
