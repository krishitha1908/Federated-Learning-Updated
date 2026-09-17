# Project Status: Phase 1 Complete — Phase 2 In Progress

## Overview

This document tracks progress through the research project for privacy-preserving
federated learning for cross-domain network fault propagation and root-cause analysis.

## Completed (Phase 1)

### 1. Network Setup ✅
- Containerlab topology deployed (`phase1.clab.yml`)
- 6 nodes: O1, O2 (optical), R1, R2 (IP/MPLS), SW1 (data centre), APP1 (application)
- End-to-end connectivity verified (O1 → APP1)

### 2. Telemetry Infrastructure ✅

**Repaired collectors:**
- `telemetry/collector.py` — fixed import bug, added domain/role fields
- `telemetry/fault_collector.py` — delegates to collector, argparse CLI
- `telemetry/network_measurement.py` — returns `MeasurementResult`, full error handling

**New collector:**
- `telemetry/enhanced_collector.py` — full schema with 17 columns including:
  - `domain`, `role`, `fault_label`
  - `packet_loss_percentage`, `avg_latency_ms`, `min_latency_ms`, `max_latency_ms`

**Validation:**
- `validation/dataset_validator.py` — 18 checks including zero-counter detection

### 3. Fault Injection Framework ✅
- `experiments/fault_injector.py` — applies/removes tc/netem faults, verifies via ping
- `experiments/experiment_config.py` — YAML config loader with validation
- `experiments/runner.py` — full orchestration: pre-check → inject → verify → collect → remove → verify recovery

**Config files:**
- `experiments/configs/` — 6 configs: normal, 10%/30%/50% loss, 50ms latency, recovery

### 4. Data Collection ✅

| Dataset | Rows | Status | Mean loss | Mean latency |
|---|---|---|---|---|
| `normal_telemetry.csv` | 430 | ✅ PASS | — | 0.21ms |
| `fault_packet_loss_10.csv` | 130 | ✅ PASS | 7.7% | 0.25ms |
| `fault_packet_loss_30.csv` | 100 | ✅ PASS | 22.0% | 0.31ms |
| `fault_packet_loss_50.csv` | 80 | ✅ PASS | 35.0% | 0.39ms |
| `fault_latency_50ms.csv` | 110 | ✅ PASS | 0.0% | 49.3ms |
| `recovery_telemetry.csv` | 40 | ✅ PASS | 0.0% | 0.30ms |

**Archived (invalid):**
- `fault_packet_loss_30_INVALID_backup.csv` — 260 rows, 100% all-zero counters

### 5. Project Structure ✅
- `requirements.txt` — pinned dependencies
- `README.md` — full documentation
- `docs/` — documentation folder
- Package stubs for all future modules

---

## In Progress (Phase 2)

### 6. Preprocessing Pipeline ✅ (just completed)
- `preprocessing/pipeline.py`
  - Load multiple CSVs
  - Parse timestamps, handle missing values
  - Normalize numerical features (StandardScaler)
  - Encode categorical fields (LabelEncoder)
  - Time-based experiment-aware train/val/test split (no data leakage)

### 7. Feature Engineering ✅ (just completed)
- `features/engineering.py`
  - Delta counters: `delta_rx_packets`, `delta_tx_packets`
  - Rates: `rx_packets_per_second`, `tx_packets_per_second`
  - Error rates: `rx_errors_rate`, `tx_errors_rate`
  - Rolling windows: mean/std/max for 5s, 10s, 30s windows
  - Per-node trend features: `increasing`, `decreasing`

### 8. Baseline Detection Models ✅ (just completed)
- `models/baseline_detector.py`
  - **Rule-based** — threshold on packet loss (%) and latency (ms)
  - **Logistic Regression** — baseline classifier
  - **Random Forest** — ensemble classifier
  - **XGBoost** — gradient boosting (optional, if installed)
  - **Isolation Forest** — anomaly detection for unknown faults

**Evaluation metrics:**
- Accuracy, Precision, Recall, F1-score
- Confusion matrix
- Classification report

### 9. Graph Construction ✅ (just completed)
- `graph/topology.py`
  - Load topology from `phase1.clab.yml`
  - Build NetworkX directed graph
  - Add telemetry as node attributes
  - Time-windowed graph construction

### 10. Propagation Analysis ✅ (just completed)
- `graph/propagation.py`
  - First-anomaly detection per node
  - Propagation order identification
  - Root-cause analysis with confidence scoring
  - Evidence generation
  - Temporal correlation analysis

---

## Next Steps (Phase 3)

### 11. Model Training and Evaluation
- Train baseline models on preprocessed data
- Evaluate on test set
- Compare models
- Tune thresholds for rule-based detector

### 12. End-to-End Pipeline Script
- Create `scripts/run_experiment.py`
- Automate: preprocess → train → evaluate → save results
- Generate plots and reports

### 13. Visualization
- Anomaly propagation plots
- Confusion matrices
- ROC curves
- Per-domain performance breakdowns

### 14. Federated Learning
- Partition dataset into 4 virtual clients
- Implement Federated Averaging with Flower
- Compare centralized vs. federated

### 15. Privacy Protection
- Add differential privacy with Opacus
- Gradient clipping, noise addition
- Track privacy budget (epsilon/delta)

---

## Known Issues

1. **`normal_telemetry.csv`** — legacy data (270 rows) from yesterday appended to new data (160 rows). Contains a 20-hour timestamp gap. This is fine for now but preprocessing will handle it.

2. **`normal_telemetry.csv`** — some duplicate (timestamp, node, interface) combinations (64). Caused by the old schema not having `experiment_id` to disambiguate.

3. **`fault_packet_loss_30.csv`** — regenerated with fixed pipeline. Old file archived as `fault_packet_loss_30_INVALID_backup.csv`.

---

## Quick Start for Next Phase

```bash
# Activate virtual environment
source .venv/bin/activate

# Import modules and run quick test
python3 -c "
from preprocessing.pipeline import load_datasets, preprocess_for_ml
from features.engineering import compute_features
from models.baseline_detector import RuleBasedDetector, evaluate_model

# Load data
dfs = load_datasets([
    'telemetry/data/normal_telemetry.csv',
    'telemetry/data/fault_packet_loss_30.csv'
])

# Preprocess
result = preprocess_for_ml(dfs, random_state=42)
X_train, X_val, X_test = result['X_train'], result['X_val'], result['X_test']
y_train, y_val, y_test = result['y_train'], result['y_val'], result['y_test']

# Rule-based detector
detector = RuleBasedDetector(loss_threshold=15.0, latency_threshold=20.0)
y_pred = detector.predict(X_test)
metrics = evaluate_model(y_test, y_pred)
print(metrics)
"
```

---

## File Tree (Updated)

```
network_fault_fl/
├── telemetry/
│   ├── collector.py              ✅ fixed
│   ├── fault_collector.py        ✅ fixed
│   ├── network_measurement.py    ✅ fixed
│   ├── enhanced_collector.py     ✅ new
│   └── data/
│       ├── normal_telemetry.csv          ✅ 430 rows
│       ├── fault_packet_loss_10.csv      ✅ 130 rows
│       ├── fault_packet_loss_30.csv      ✅ 100 rows
│       ├── fault_packet_loss_50.csv      ✅ 80 rows
│       ├── fault_latency_50ms.csv        ✅ 110 rows
│       ├── recovery_telemetry.csv        ✅ 40 rows
│       └── fault_packet_loss_30_INVALID_backup.csv
│
├── experiments/
│   ├── runner.py                 ✅ new
│   ├── fault_injector.py         ✅ new
│   ├── experiment_config.py      ✅ new
│   └── configs/                  ✅ 6 configs
│
├── validation/
│   └── dataset_validator.py      ✅ new
│
├── preprocessing/                ✅ new
│   └── pipeline.py
│
├── features/                     ✅ new
│   └── engineering.py
│
├── models/                       ✅ new
│   └── baseline_detector.py
│
├── graph/                        ✅ new
│   ├── topology.py
│   └── propagation.py
│
├── requirements.txt              ✅ new
├── README.md                     �� new
└── docs/
    └── PROJECT_STATUS.md         ✅ this file
```
