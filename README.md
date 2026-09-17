# Privacy-Preserving Federated Learning for Cross-Domain Network Fault Propagation and Root-Cause Analysis

> **Research prototype.** The network components are emulated using Linux
> containers running inside Containerlab. They do not represent real optical
> transceivers, MPLS label-switching hardware, or production telecom
> infrastructure. All results are from an emulated environment.

---

## Project Overview

This project detects network faults, models how faults propagate across
multiple network domains, and identifies root causes using machine learning
and Federated Learning — without sharing raw telemetry data between domains.

**Emulated network domains:**

| Domain      | Nodes  | Role                      |
|-------------|--------|---------------------------|
| Optical     | O1, O2 | Optical link abstraction  |
| IP/MPLS     | R1, R2 | Routing abstraction       |
| Data Centre | SW1    | Switch abstraction        |
| Application | APP1   | Application endpoint      |

**Fault propagation path (emulated):**

```
O1 eth1 fault (e.g. packet loss)
        ↓
O2 downstream degradation
        ↓
R1 packet loss / latency increase
        ↓
R2 degradation
        ↓
SW1 traffic impact
        ↓
APP1 latency or packet loss
```

---

## Environment

| Component     | Version / Details                     |
|---------------|---------------------------------------|
| OS            | Windows 11 + WSL2 Ubuntu              |
| Docker        | Required (containers are clab nodes)  |
| Containerlab  | 0.79.0                                |
| Python        | 3.10+                                 |
| ML framework  | PyTorch + scikit-learn                |
| FL framework  | Flower (flwr)                         |

---

## Project Structure

```
network_fault_fl/
├── phase1.clab.yml           # Containerlab topology definition
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
├── telemetry/                # Data collection
│   ├── collector.py          # Basic collector (legacy, preserved)
│   ├── enhanced_collector.py # Full-schema collector (current)
│   ├── fault_collector.py    # Fault-labelled collection wrapper
│   ├── network_measurement.py# Active ping measurements
│   └── data/                 # Raw CSV datasets
│       ├── normal_telemetry.csv
│       ├── fault_packet_loss_10.csv
│       ├── fault_packet_loss_30.csv
│       ├── fault_packet_loss_50.csv
│       ├── fault_latency_50ms.csv
│       └── recovery_telemetry.csv
│
├── experiments/              # Experiment framework
│   ├── runner.py             # Orchestrates full experiment lifecycle
│   ├── fault_injector.py     # tc/netem fault injection + verification
│   ├── experiment_config.py  # YAML config loader + validation
│   ├── configs/              # Per-experiment YAML configs
│   └── results/              # Experiment manifests (JSON)
│
├── validation/               # Data quality
│   └── dataset_validator.py  # Schema, counter, coverage checks
│
├── preprocessing/            # Data cleaning and feature engineering
│   └── (to be implemented)
│
├── features/                 # Time-series feature extraction
│   └── (to be implemented)
│
├── graph/                    # Topology graph construction
│   └── (to be implemented)
│
├── models/                   # Fault detection and RCA models
│   └── (to be implemented)
│
├── federated/                # Federated learning simulation
│   └── (to be implemented)
│
├── privacy/                  # Differential privacy components
│   └── (to be implemented)
│
├── evaluation/               # Metrics and evaluation scripts
│   └── (to be implemented)
│
├── visualization/            # Plots and dashboards
│   └── (to be implemented)
│
├── results/                  # Experiment results and reports
├── configs/                  # Global project configuration
├── scripts/                  # Utility shell scripts
├── docs/                     # Research documentation
└── tests/                    # Unit and integration tests
```

---

## Quick Start

### 1. Deploy the topology

```bash
cd ~/network_fault_fl
sudo containerlab deploy -t phase1.clab.yml
```

### 2. Verify connectivity

```bash
docker exec clab-phase1-O1 ping -c 4 10.0.5.2
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Run a quick smoke test (30 seconds)

```bash
# Normal baseline — 30s with 3 pings per round
python3 -m experiments.runner \
    --config experiments/configs/normal_001.yml \
    --duration 30 --ping-count 3
```

### 5. Run a full fault experiment (5 minutes)

```bash
# 30% packet loss experiment
python3 -m experiments.runner \
    --config experiments/configs/packet_loss_30.yml
```

### 6. Validate collected datasets

```bash
# Validate all CSVs in telemetry/data/
python3 -m validation.dataset_validator --all \
    --report results/data_quality.json
```

---

## Telemetry Schema

Every row in an enhanced telemetry CSV contains:

| Column                  | Type    | Description                                      |
|-------------------------|---------|--------------------------------------------------|
| timestamp               | str     | ISO-8601 collection time                         |
| experiment_id           | str     | Experiment identifier                            |
| node                    | str     | Container node name (O1, O2, R1, R2, SW1, APP1) |
| domain                  | str     | Network domain (optical, ip-mpls, datacentre, application) |
| role                    | str     | Node role                                        |
| interface               | str     | Interface name (eth1, eth2)                      |
| fault_label             | str     | normal / packet_loss_30 / latency_50ms / etc.    |
| cpu_load                | float   | 1-minute load average from /proc/loadavg         |
| memory_available_kb     | int     | Available memory from /proc/meminfo              |
| rx_packets              | int     | Cumulative RX packet counter                     |
| tx_packets              | int     | Cumulative TX packet counter                     |
| rx_errors               | int     | Cumulative RX error counter                      |
| tx_errors               | int     | Cumulative TX error counter                      |
| packet_loss_percentage  | float   | End-to-end ping loss % (-1 if measurement failed)|
| avg_latency_ms          | float   | Average RTT ms (-1 if measurement failed)        |
| min_latency_ms          | float   | Minimum RTT ms (-1 if measurement failed)        |
| max_latency_ms          | float   | Maximum RTT ms (-1 if measurement failed)        |

> **Note:** rx_packets and tx_packets are **cumulative counters**.
> Do not use them directly as rates. The preprocessing pipeline computes
> delta_rx_packets, rx_packets_per_second, etc.

---

## Experiment Configurations

Configs live in `experiments/configs/`. Each YAML file defines one experiment:

```yaml
experiment_id:     packet_loss_30_001
description:       30% packet loss on O1 eth1
fault_type:        packet_loss   # none | packet_loss | latency | corruption | duplication | combined
fault_value:       30
target_node:       O1
target_interface:  eth1
duration_seconds:  300
poll_interval:     5
ping_count:        5
output_file:       telemetry/data/fault_packet_loss_30.csv
source_container:  clab-phase1-O1
destination_ip:    10.0.5.2
overwrite_output:  true
```

Available configs:

| File                    | Fault                        | Duration |
|-------------------------|------------------------------|----------|
| normal_001.yml          | None (baseline)              | 300s     |
| packet_loss_10.yml      | 10% packet loss on O1 eth1   | 300s     |
| packet_loss_30.yml      | 30% packet loss on O1 eth1   | 300s     |
| packet_loss_50.yml      | 50% packet loss on O1 eth1   | 300s     |
| latency_50ms.yml        | 50ms added latency on O1 eth1| 300s     |
| recovery_001.yml        | None (post-fault recovery)   | 120s     |

---

## Development Phases

| Phase | Status      | Description                              |
|-------|-------------|------------------------------------------|
| 1     | In progress | Telemetry, fault injection, data quality |
| 2     | Planned     | Feature engineering, preprocessing       |
| 3     | Planned     | Baseline fault detection models          |
| 4     | Planned     | Graph construction, propagation analysis |
| 5     | Planned     | Root-cause analysis                      |
| 6     | Planned     | Federated learning simulation            |
| 7     | Planned     | Privacy protection (DP, secure agg.)     |
| 8     | Planned     | Evaluation and visualisation             |

---

## Known Limitations

- All network nodes are Alpine Linux containers. They do not emulate real
  optical hardware, MPLS forwarding, or actual switching ASIC behaviour.
- Faults are injected using Linux `tc netem`. Results are specific to this
  emulation and should not be generalised to physical networks.
- The existing `fault_packet_loss_30.csv` contains **invalid data** (all-zero
  counters caused by the `/sys/class/net` path bug). It must be regenerated
  using `experiments/runner.py` with `packet_loss_30.yml`.
- Federated learning is simulated by partitioning the dataset across virtual
  clients. It does not represent real cross-organisation deployment.
- No formal privacy guarantees are claimed until differential privacy is
  mathematically implemented and evaluated.

---

## Reproducibility

- Random seeds are fixed in all ML scripts.
- Experiment manifests (JSON) are saved in `experiments/results/`.
- Data quality reports are saved in `results/`.
- All experiments are driven by YAML config files for reproducibility.

---

## Next Steps

1. Regenerate `fault_packet_loss_30.csv` using the experiment runner.
2. Collect remaining Phase A fault datasets (10%, 50% loss, latency).
3. Implement preprocessing and feature engineering pipeline.
4. Build baseline fault detection model (rule-based → logistic regression → RF).
5. Construct topology graph and propagation analysis.
#   F e d e r a t e d - L e a r n i n g - f o r - N e t w o r k - F a u l t - D e t e c t i o n  
 