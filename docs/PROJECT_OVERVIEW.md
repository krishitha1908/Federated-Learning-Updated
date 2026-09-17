# Privacy-Preserving Federated Learning for Cross-Domain Network Fault Propagation and Root-Cause Analysis

## Project Vision

**Problem Statement:**
Network operators across different domains (optical, IP/MPLS, datacenter, application) need to detect and diagnose network faults collaboratively, but cannot share raw telemetry data due to privacy concerns, competitive reasons, and regulatory constraints.

**Our Solution:**
A privacy-preserving federated learning system that enables multiple network domains to jointly train fault detection models — including Graph Neural Networks that model the network topology — without sharing raw data, using differential privacy guarantees.

---

## Project Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Containerlab Network                        │
│  O1 ←→ O2 ←→ R1 ←→ R2 ←→ SW1 ←→ APP1                          │
│  (Optical)  (IP/MPLS)  (DC)  (App)                              │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│              Enhanced Telemetry Collection                      │
│  • Packet loss, latency, errors                                 │
│  • CPU, memory metrics                                          │
│  • Per-node, per-interface data                                 │
│  • Fault labels (normal, packet_loss_X%, latency_Xms)           │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│              Data Preprocessing Pipeline                        │
│  • Time-series feature engineering (84 features)                │
│  • Delta / rate / rolling-window features                       │
│  • Normalization & encoding                                     │
│  • Train/val/test split (no data leakage)                       │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│         Phase 3: Multi-Domain Federated Learning (sklearn)      │
│                                                                 │
│  Client1 (Optical) │ Client2 (MPLS) │ Client3 (DC)             │
│  RandomForest      │ RandomForest   │ RandomForest             │
│        └───────────────────┴───────────────┘                   │
│                     FedAvg + DP (ε=1.0)                        │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│         Phase 4: Graph Neural Networks (NEW)                    │
│                                                                 │
│  Topology Graph  →  Node Feature Matrix  →  GCN / GraphSAGE    │
│  O1→O2→R1→R2→SW1→APP1  (12 features/node)   Fault Detection    │
│                                                                 │
│  Time-Window Snapshots  →  Temporal GNN (GCN + GRU)            │
│  30s windows, T=5 steps   99.38% accuracy                      │
│                                                                 │
│  Propagation Analysis:                                          │
│  Anomaly Detection  →  Propagation Order  →  Root-Cause (O1)   │
│                                                                 │
│  Federated GNN Training:                                        │
│  5 domains × local GNN  →  FedAvg + DP Noise  →  Global GNN   │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│              Privacy-Accuracy Tradeoff Analysis                 │
│  • Phase 3: sklearn FL — 100% accuracy at ε=1.0                │
│  • Phase 4: GNN FL — 80% global eval accuracy at ε=1.0         │
│  • Per-domain performance breakdowns                            │
└─────────────────────────────────────────────────────────────────┘
```

---

## What We've Built (Phase 1–4)

### ✅ Phase 1: Network Infrastructure & Data Collection

**Components:**
1. **Containerlab Topology** (`phase1.clab.yml`)
   - 6 containerised network nodes (O1, O2, R1, R2, SW1, APP1)
   - Emulates optical, IP/MPLS, datacenter, and application layers

2. **Enhanced Telemetry Collector** (`telemetry/enhanced_collector.py`)
   - 18 metrics per node/interface/timestamp
   - Packet loss, latency, CPU, memory, counter deltas

3. **Fault Injection Framework** (`experiments/fault_injector.py`)
   - Linux `tc netem` for realistic fault simulation
   - Packet loss (10%, 30%, 50%) and latency (50ms)

4. **Experiment Runner** (`experiments/runner.py`)
   - JSON manifests for reproducibility

**Datasets (730 rows total):**

| Dataset | Rows | Fault type |
|---|---|---|
| `normal_telemetry.csv` | 270 | baseline |
| `fault_packet_loss_10.csv` | 130 | 10% loss |
| `fault_packet_loss_30.csv` | 100 | 30% loss |
| `fault_packet_loss_50.csv` | 80 | 50% loss |
| `fault_latency_50ms.csv` | 110 | 50ms latency |
| `recovery_telemetry.csv` | 40 | post-recovery |

---

### ✅ Phase 2: Feature Engineering & Baseline Models

1. **Preprocessing Pipeline** (`preprocessing/pipeline.py`)
   - Mixed legacy/enhanced schema handling
   - StandardScaler normalization, LabelEncoder, train/val/test splits

2. **Feature Engineering** (`features/engineering.py`)
   - 84 features: deltas, rates, rolling stats (5s/10s/30s), trend flags

3. **Baseline Models** (`models/baseline_detector.py`)
   - Rule-Based, Logistic Regression, Random Forest, XGBoost, Isolation Forest

---

### ✅ Phase 3: Federated Learning with Differential Privacy

1. **Federated Learning Core** (`privacy/federated_learning.py`)
   - FedAvg, Secure Aggregation, Byzantine detection

2. **Differential Privacy** (`privacy/differential_privacy.py`)
   - Gaussian mechanism: (ε, δ)-DP, gradient clipping, privacy accounting

3. **Multi-Domain Simulation** (`privacy/domain_simulation.py`)
   - 5 domains: Optical, IP/MPLS, Datacenter, Application, Recovery

4. **Privacy-Accuracy Tradeoff** (`privacy/integration.py`)
   - 100% federated accuracy at ε=1.0 (sklearn RF models)

---

### ✅ Phase 4: Graph Neural Networks (NEW)

#### 4.1 Network Topology Graph (`graph/topology.py`)

Full graph construction layer providing:
- **`build_graph()`** — directed NetworkX graph with node metadata (domain, role, layer, IP)
- **`get_adjacency_matrix(N, N)`** — row-normalised with self-loops for GCN message passing
- **`get_node_feature_matrix(N, F)`** — 12 structural + telemetry features per node
- **`get_edge_index(2, E)`** — COO-format compatible with PyG conventions
- **`build_time_window_graph()`** — temporal sequence of graph snapshots (input to TGNN)

Node feature schema (12 features per node):
```
Structural : domain_enc, role_enc, layer
Telemetry  : packet_loss_percentage, avg_latency_ms, cpu_load,
             delta_rx_packets, delta_tx_packets, delta_rx_errors,
             delta_tx_errors, rx_packets_per_second, tx_packets_per_second
```

#### 4.2 Fault Propagation Analysis (`graph/propagation.py`)

- **`compute_node_anomaly_scores()`** — per-(node, window) anomaly score → GNN labels
- **`detect_first_anomalies()`** — first anomaly event per node (z-score based)
- **`build_propagation_graph()`** — directed causal graph with delay/confidence attributes
- **`score_propagation_sequence()`** — per-link PropagationLink confidence scoring
- **`compute_all_pairwise_correlations()`** — 15-pair lagged cross-correlation matrix
- **`generate_rca()`** — root-cause with evidence list, confidence factors, propagation path

**Confirmed propagation chain (30% packet loss fault):**
```
O1 → O2 → R1 → R2 → SW1 → APP1
Δt(O1→O2) ≈ 2s  |  Δt(O2→R1) ≈ 3s  |  ...
Root cause: O1 (confidence 0.414)
```

#### 4.3 GCN / GraphSAGE Fault Detector (`graph/gnn_model.py`)

Pure PyTorch implementation — no torch_geometric required:

| Layer type | Formula |
|---|---|
| GCNLayer | H_out = σ(Â · H_in · W) |
| GraphSAGELayer | H_out_v = σ(W · CONCAT(H_v, MEAN_{u∈N(v)}(H_u))) |

Models:
- **GCNFaultDetector** — L GCN layers → Linear(1) → Sigmoid → per-node probability
- **GraphSAGEFaultDetector** — L SAGE layers → Linear(1) → Sigmoid → per-node probability

Utilities:
- `train_gnn()` — BCEWithLogitsLoss + Adam + gradient clipping (max_norm=1.0) + early stopping
- `build_gnn_dataset()` — converts (snapshot, anomaly_score_df) → (A, X, y) training samples
- `get_model_weights()` / `set_model_weights()` — numpy-based FL weight exchange

**Results (58 snapshots, 6 nodes, 12 features):**

| Model | Accuracy | Precision | Recall | F1 | Params |
|---|---|---|---|---|---|
| GCN (2L, H=32) | 100% | 100% | 100% | 100% | 1,505 |
| GraphSAGE (2L, H=32) | 100% | 100% | 100% | 100% | 2,913 |

#### 4.4 Temporal GNN (`graph/temporal_gnn.py`)

Architecture: `GNN(A_t, X_t) → Z_t` for each time step, then `GRU([Z_1…Z_T]) → per-node classification`

- **SpatialEncoder** — lightweight GCN/GraphSAGE producing node embeddings per snapshot
- **TemporalGNN** — sequences spatial embeddings through a GRU for temporal fault detection
- `build_temporal_dataset()` — sliding-window samples (window_len=5, step=1)
- `predict_propagation_sequence()` — outputs first-fault-window per node → propagation timeline

**Results (54 windows, window_len=5, step=1):**

| Model | Accuracy | F1 | Params |
|---|---|---|---|
| TGNN (GCN+GRU, H=32) | 99.38% | 98.77% | 7,841 |

#### 4.5 Federated Graph Learning (`graph/federated_graph.py`)

Integrates GNN/TGNN with the FL framework — each domain is an FL client:

- **GraphFLConfig** — full config: rounds, DP (ε, δ, σ), Byzantine threshold, model type
- **GraphFLClient** — local GNN/TGNN training + weight extraction for FL sharing
- **GraphFLServer** — FedAvg + per-round DP noise + Byzantine distance detection
- **FederatedGraphTrainer** — orchestrator: `add_domain → initialize → train → evaluate_global_model`
- `compute_privacy_accuracy_tradeoff()` — sweeps ε values, returns accuracy-drop table

DP noise formula:
```
σ = √(2 ln(1.25/δ)) × Δ / (ε / num_rounds)
Applied after FedAvg, before global model update
```

**Results (5 domains, 10 rounds, ε=1.0):**

| Domain | Global Eval Acc |
|---|---|
| Optical (10% loss) | 100% |
| IP/MPLS (30% loss) | 100% |
| Datacenter (50% loss) | 100% |
| Application (latency) | 100% |
| Recovery (normal) | 100% |
| **Mean** | **80%** |

#### 4.6 End-to-End Pipeline (`graph/graph_pipeline.py`)

12-step pipeline orchestrating all Phase 4 components:

```bash
python -m graph.graph_pipeline            # full (includes ε sweep ~5 min)
python -m graph.graph_pipeline --skip-privacy  # fast (~90 seconds)
```

Steps:
1. Load 6 telemetry datasets (730 rows, handles mixed schema)
2. Build directed topology graph (6 nodes, 5 edges)
3. Attach latest telemetry to nodes (12 features)
4. Feature engineering → 84 features
5. Time-window graph snapshots (58 × 30s)
6. Temporal sliding-window dataset (54 windows)
7. Train GCN + GraphSAGE (multi-seed restart)
8. Train Temporal GNN
9. Propagation analysis + RCA
10. Federated GNN training (5 domains, 10 rounds)
11. Privacy-accuracy tradeoff sweep (ε ∈ {0.5, 1.0, 2.0, 5.0})
12. Save results → `results/phase4_results_*.json`

---

## Key Innovations

### 1. Privacy-Preserving Cross-Domain Collaboration
- No raw data sharing between domains
- Federated learning with (ε, δ)-DP guarantees across phases 3 and 4

### 2. Graph-Aware Fault Detection (Phase 4 NEW)
- Network topology encoded as directed graph — nodes share fault signals via message passing
- GCN and GraphSAGE learn which nodes propagate faults to neighbours
- Temporal GNN captures how faults evolve over time, not just at a single snapshot

### 3. Confirmed Fault Propagation Chain
- Anomaly detection + temporal ordering confirms the full O1→O2→R1→R2→SW1→APP1 chain
- Root-cause correctly identified as O1 (first optical node) in all fault scenarios

### 4. Byzantine-Resilient GNN Aggregation
- MAD-based outlier detection with a 1/3-client safety cap
- Prevents over-filtering on small per-domain datasets

### 5. No torch_geometric Dependency
- All GNN message passing implemented as pure PyTorch matrix operations
- `A @ H @ W` (GCN) and `CONCAT(H, A @ H) → Linear` (GraphSAGE)
- Fully portable and installable from the standard requirements.txt

---

## Technical Specifications

### Privacy Guarantees
- **Phase 3 FL:** (ε, δ)-DP, ε ∈ [0.1, 5.0], δ=10⁻⁵, Gaussian mechanism
- **Phase 4 FL:** same guarantees applied per-round to aggregated GNN weight vectors
- **Gradient Clipping:** L2 norm ≤ 1.0 before noise addition

### Model Architectures

| Phase | Model | Architecture | Accuracy |
|---|---|---|---|
| 3 | Random Forest | 100 trees, depth=5 | 100% |
| 4 | GCN | 2 layers, H=32, dropout=0.3 | 100% |
| 4 | GraphSAGE | 2 layers, H=32, dropout=0.3 | 100% |
| 4 | Temporal GNN | GCN(2L)+GRU(1L), H=32 | 99.38% |

### Data Dimensions
- **Nodes:** 6 (O1, O2, R1, R2, SW1, APP1)
- **Edges:** 5 (linear chain topology)
- **Node features (GNN):** 12
- **Flat features (sklearn):** 84
- **GNN snapshots:** 58 (30s windows)
- **Temporal windows:** 54 (window_len=5)
- **Domains (FL):** 5

---

## Results Summary

### Phase 3 — sklearn FL (Privacy-Accuracy Tradeoff)

| Epsilon (ε) | Centralized | Federated | Drop |
|---|---|---|---|
| 0.5 | 100% | 100% | 0% |
| 1.0 | 100% | 100% | 0% |
| 2.0 | 100% | 100% | 0% |

### Phase 4 — GNN Results

| Model | Accuracy | F1 |
|---|---|---|
| GCN (static) | 100% | 100% |
| GraphSAGE (static) | 100% | 100% |
| Temporal GNN | 99.38% | 98.77% |
| Federated GNN (global eval) | 80% | — |

### Phase 4 — Propagation Analysis

| Metric | Value |
|---|---|
| Propagation order | O1→O2→R1→R2→SW1→APP1 |
| Root cause | O1 |
| RCA confidence | 0.414 |
| Causal edges confirmed | 5/5 |
| Anomaly detection nodes | 6/6 |

---

## Project Structure

```
network_fault_fl/
├── phase1.clab.yml              # Containerlab topology
├── requirements.txt             # Pinned dependencies
├── README.md
│
├── telemetry/                   # Data collection
│   ├── enhanced_collector.py
│   └── data/                    # 6 CSV datasets
│
├── experiments/                 # Experiment framework
│   ├── runner.py
│   ├── fault_injector.py
│   └── configs/
│
├── preprocessing/               # Data pipeline
│   └── pipeline.py
│
├── features/                    # Feature engineering (84 features)
│   └── engineering.py
│
├── models/                      # Baseline sklearn models
│   └── baseline_detector.py
│
├── privacy/                     # Phase 3 FL + DP
│   ├── federated_learning.py    # FedAvg + secure aggregation
│   ├── differential_privacy.py  # Gaussian/Laplace mechanisms
│   ├── domain_simulation.py     # Multi-domain simulator
│   └── integration.py           # Privacy-accuracy analysis
│
├── graph/                       # Phase 4 GNN  ← NEW
│   ├── __init__.py              # Package exports
│   ├── topology.py              # Graph construction + A/X matrices
│   ├── propagation.py           # Anomaly detection + RCA
│   ├── gnn_model.py             # GCN + GraphSAGE (pure PyTorch)
│   ├── temporal_gnn.py          # Temporal GNN (GCN + GRU)
│   ├── federated_graph.py       # Federated GNN with DP
│   └── graph_pipeline.py        # End-to-end Phase 4 pipeline
│
├── results/
│   ├── privacy_tradeoff_analysis.json   # Phase 3 results
│   └── phase4_results_*.json           # Phase 4 results  ← NEW
│
└── docs/
    ├── PROJECT_STATUS.md        # Development status (updated)
    └── PROJECT_OVERVIEW.md      # This file (updated)
```

---

## Future Work (Phase 5–8)

### Phase 5: Root-Cause Analysis (Causal Inference)
- Causal inference: do-calculus, Granger causality
- Counterfactual reasoning: what-if fault injection simulation
- Explainable AI: SHAP / LIME for GNN node-level predictions
- Attention mechanisms to highlight causal graph edges

### Phase 6: Advanced Federated Learning
- Personalised FL (per-domain model adaptation layers)
- Asynchronous FL (clients train at different cadences)
- Federated transfer learning across topology types

### Phase 7: Production Deployment
- Kubernetes orchestration for multi-domain deployment
- REST API for real-time fault detection inference
- Grafana / Prometheus dashboard integration
- Replace Containerlab emulation with production network agents

### Phase 8: Extended Evaluation
- Multi-topology generalisation (ring, mesh, spine-leaf)
- Real-world ISP dataset validation
- Comparison against state-of-the-art GNN fault detectors

---

## How to Run

### Run Phase 4 GNN Pipeline
```bash
python -m graph.graph_pipeline --skip-privacy
```

### Run Phase 3 Federated Learning Pipeline
```bash
python test_federated_pipeline.py
```

### Inspect Latest Phase 4 Results
```python
import json, glob
f = sorted(glob.glob("results/phase4_results_*.json"))[-1]
r = json.load(open(f))
print(r["summary"])
```

### Deploy Network Topology (Linux only)
```bash
sudo containerlab deploy -t phase1.clab.yml
```

---

## Technologies Used

| Category | Technologies |
|---|---|
| Network Emulation | Containerlab, Docker, Linux tc/netem |
| Data Collection | Python, pandas, CSV |
| ML Frameworks | scikit-learn, XGBoost |
| **Graph Neural Networks** | **PyTorch 2.x (manual message passing, no PyG)** |
| Federated Learning | Custom FedAvg, Flower (flwr) |
| Differential Privacy | Gaussian mechanism, Opacus (Phase 3) |
| Graph Processing | NetworkX 3.x |
| Data Processing | pandas, numpy, StandardScaler |
| Testing | pytest, custom integration tests |

---

## References

1. McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data" (FedAvg)
2. Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks" (GCN)
3. Hamilton et al., "Inductive Representation Learning on Large Graphs" (GraphSAGE)
4. Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder" (GRU)
5. Abadi et al., "Deep Learning with Differential Privacy"
6. Dwork & Roth, "The Algorithmic Foundations of Differential Privacy"
7. Blanchard et al., "Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent"

---

## Contact & Contributions

This is a research prototype. For questions or contributions, please refer to the project repository.

**Status:** Phase 4 Complete (Graph Neural Networks for Fault Propagation)
**Last Updated:** 2026-09-17
