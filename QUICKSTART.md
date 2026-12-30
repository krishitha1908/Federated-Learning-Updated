# Quick Start Guide
## Network Fault Detection FL - Mentor Feedback Implementation

This guide walks through the complete pipeline for generating fault injection datasets.

---

## Prerequisites

```bash
# System requirements
- Docker (for containerlab)
- Python 3.8+
- pip packages: pyyaml, docker, numpy

# Install dependencies
pip install -r requirements.txt
```

---

## 1. Generate Fault Scenarios

```bash
python scripts/generate_fault_scenarios.py \
    --output scenarios/fault_scenarios.json
```

**Output**: `scenarios/fault_scenarios_TIMESTAMP.json`
- 360 single-fault scenarios
- 20 compound-fault scenarios
- 20 normal-only scenarios
- ~400 total scenarios

**What it does**:
- Loads configuration from `config/fault_scenarios.yaml`
- Creates systematic matrix: 7 types × 8 targets × 3 severities × 3 reps
- Generates scenario IDs (e.g., FAULT_LAT_R1_LOW_001)
- Each scenario includes timing, implementation method, detection guidance

---

## 2. Setup Lab Environment

```bash
bash scripts/lab_setup.sh
```

**What it does**:
1. Verifies containerlab and Docker
2. Cleans up any existing labs
3. Deploys `phase3_15nodes.clab.yml`
4. Synchronizes clocks
5. Generates Ansible inventory
6. Verifies all 15 containers running
7. Installs traffic control tools

**Expected output**:
```
========================================
 LAB SETUP COMPLETE
========================================

Lab Details:
  Topology: phase3-15nodes
  Containers: 15
  Inventory: clab-phase3-15nodes/ansible-inventory.yml
  Results: experiments/results/
```

---

## 3. Start Network Traffic Generation

**In a separate terminal**:

```bash
python scripts/start_traffic_generation.py \
    --results-dir experiments/results
```

**What it does**:
1. Starts iperf3 servers on APP1, APP2
2. Starts iperf3 clients (APP1↔APP3 100Mbps, APP2↔APP4 100Mbps)
3. Starts continuous ping probes (4 directions)
4. Runs until stopped (Ctrl+C)

**Expected output**:
```
Active iperf3 flows:
  1. app1 → app3
     Bandwidth: 100M, Duration: 3600s
  2. app2 → app4
     Bandwidth: 100M, Duration: 3600s

Active ping probes:
  1. app1 → app3
  2. app2 → app4
  3. app1 → app2
  4. app3 → app4

Traffic will continue running during fault injection experiments.
```

---

## 4. Run Fault Injection Experiments

**In a third terminal**:

```bash
# Run a single scenario
python scripts/inject_faults.py FAULT_LAT_R1_LOW_001

# Or batch run all scenarios
for scenario_id in FAULT_LAT_R1_LOW_001 FAULT_LAT_R1_LOW_002 ...; do
    python scripts/inject_faults.py $scenario_id
done
```

**What it does for each scenario**:
1. **Baseline phase** (3 min):
   - Collect normal operation metrics
   - Per-node interface stats, CPU usage

2. **Fault active phase** (3-5 min):
   - Inject fault (tc, link down, CPU stress, etc.)
   - Verify independently (ping test)
   - Collect metrics every 10 seconds

3. **Recovery phase** (2-3 min):
   - Remove fault
   - Collect recovery metrics

**Output**: `experiments/results/{scenario_id}_measurements.json`

**What's measured** (not configured):
- Ping RTT, jitter, loss
- iperf3 throughput, loss, RTT
- Interface RX/TX bytes, packets, errors, drops
- CPU and memory usage

---

## 5. Label Experiments

```bash
python datasets/labeling.py \
    --results-dir experiments/results \
    --scenarios-file scenarios/fault_scenarios.json \
    --output-dir experiments/labeled
```

**What it does**:
1. Loads measurement files and scenario metadata
2. Labels each node in each snapshot: Normal (0), Symptomatic (1), Root (2)
3. **Root**: Target node with ≥50% overlap with fault interval
4. **Symptomatic**: Downstream nodes showing anomalies
5. **Normal**: All other nodes

**Output**: `experiments/labeled/{scenario_id}_labeled.json`

**Validation**:
- Warns if any experiment has zero Root labels
- Tracks label distribution
- Checks network topology for propagation

---

## 6. Calculate Baseline Statistics

```bash
python datasets/normalization.py calculate \
    --measurements-dir experiments/results \
    --output-dir experiments/normalization
```

**What it does**:
1. Extracts baseline phase from all experiments
2. Calculates per-node statistics (mean, std, min, max)
3. Saves: `experiments/normalization/baseline_statistics.json`

**Why**: Different node types have vastly different counter ranges
- Optical nodes: Terabit/s scale
- Router nodes: Gigabit/s scale  
- App nodes: Megabit/s scale

Per-node normalization makes anomalies comparable across domains.

---

## 7. Normalize Experiments

```bash
python datasets/normalization.py normalize \
    --baseline-stats experiments/normalization/baseline_statistics.json \
    --measurements-dir experiments/results \
    --labeled-dir experiments/labeled \
    --output-dir experiments/normalized
```

**What it does**:
1. Loads baseline statistics per node
2. Applies z-score: normalized = (value - mean) / std
3. Keeps labeled data with normalized features
4. Result: Mean ≈ 0, std ≈ 1 for all features

**Output**: `experiments/normalized/{scenario_id}_normalized.json`

---

## 8. Validate Data Quality

```bash
python datasets/data_quality_validation.py \
    --measurements-dir experiments/results \
    --labeled-dir experiments/labeled \
    --normalized-dir experiments/normalized \
    --output experiments/data_quality_report.json
```

**What it checks**:
1. **No forbidden features**: scenario IDs, timing metadata excluded
2. **Label distribution**: Root labels present for faults
3. **Normalization**: mean ≈ 0, std ≈ 1
4. **Data leakage**: Only measured values, not configured

**Output**: `experiments/data_quality_report.json`

**Expected result**:
```json
{
  "sections": {
    "forbidden_features": {
      "forbidden_features_found": 0,
      "status": "PASS"
    },
    "label_distribution": {
      "total_labels": 32000,
      "label_percentages": {
        "Normal": 88.5,
        "Symptomatic": 8.3,
        "Root": 3.2
      },
      "status": "PASS"
    },
    "summary": {
      "overall_status": "PASS",
      "ready_for_training": true
    }
  }
}
```

---

## 9. Cleanup Lab

```bash
# Simple cleanup
bash scripts/lab_cleanup.sh

# Or with results archiving
bash scripts/lab_cleanup.sh --save-results
```

**What it does**:
1. Stops traffic generation
2. Optionally archives results
3. Destroys lab containers
4. Cleans state files

---

## Complete One-Shot Pipeline

```bash
#!/bin/bash

echo "Step 1: Generate scenarios"
python scripts/generate_fault_scenarios.py

echo "Step 2: Setup lab"
bash scripts/lab_setup.sh

echo "Step 3: Start traffic (background)"
python scripts/start_traffic_generation.py &
TRAFFIC_PID=$!

echo "Step 4: Run fault injections"
# Modify this loop based on your scenario selection
for scenario_id in FAULT_LAT_R1_LOW_001 FAULT_PAC_R2_MED_001; do
    python scripts/inject_faults.py $scenario_id
done

echo "Step 5: Stop traffic"
kill $TRAFFIC_PID

echo "Step 6: Label experiments"
python datasets/labeling.py

echo "Step 7: Calculate baseline"
python datasets/normalization.py calculate

echo "Step 8: Normalize"
python datasets/normalization.py normalize

echo "Step 9: Validate"
python datasets/data_quality_validation.py

echo "Step 10: Cleanup"
bash scripts/lab_cleanup.sh --save-results

echo "Complete!"
```

---

## Expected Results

### After Each Phase

**After fault injection (Step 4)**:
- 400 measurement files
- Each: 20 snapshots × 8 nodes × 20+ metrics
- File size: ~50-100 KB per experiment

**After labeling (Step 6)**:
- 400 labeled datasets
- Per-node labels: Normal/Symptomatic/Root
- Label distribution: ~88% Normal, ~8% Symptomatic, ~3% Root

**After normalization (Step 8)**:
- 400 normalized datasets
- Z-score normalized features
- Mean ≈ 0, std ≈ 1 per feature

**After validation (Step 9)**:
- Data quality report
- Status: PASS (ready for GNN training)
- Violations: 0
- Warnings: <5

---

## Directory Structure After Completion

```
experiments/
├── results/                    # 400 measurement files
│   ├── FAULT_LAT_R1_LOW_001_measurements.json
│   └── ...
├── labeled/                    # 400 labeled datasets
│   ├── FAULT_LAT_R1_LOW_001_labeled.json
│   └── ...
├── normalization/              # Baseline statistics
│   └── baseline_statistics.json
├── normalized/                 # 400 normalized datasets (ready for training)
│   ├── FAULT_LAT_R1_LOW_001_normalized.json
│   └── ...
└── data_quality_report.json    # Validation report
```

---

## Troubleshooting

### Lab Setup Issues

```bash
# Check if containers running
docker ps | grep clab-phase3-15nodes

# Verify connectivity
docker exec clab-phase3-15nodes-r1 ping 8.8.8.8

# Check lab status
clab inspect --all
```

### Fault Injection Issues

```bash
# Check if Docker client can access containers
docker ps

# Verify scenario file exists
ls -la scenarios/fault_scenarios*.json

# Run with verbose logging
python scripts/inject_faults.py FAULT_LAT_R1_LOW_001 --debug
```

### Normalization Issues

```bash
# Check if baseline statistics calculated
ls -la experiments/normalization/

# Check if labeled data exists
ls -la experiments/labeled/

# Run normalization manually
python datasets/normalization.py normalize --verbose
```

---

## Performance Expectations

### Time Estimates

- **Lab setup**: 2-3 minutes
- **Per fault injection**: ~8-10 minutes (3+4+2.5 min + overhead)
- **400 scenarios**: ~53-67 hours
  - Parallelizable across multiple terminals
- **Labeling**: 5-10 minutes
- **Normalization**: 5-10 minutes
- **Validation**: 2-3 minutes

### Storage Estimates

- **Per measurement**: 50-100 KB
- **400 measurements**: 20-40 MB
- **Labeled datasets**: 25-50 MB
- **Normalized datasets**: 25-50 MB
- **Total**: ~100-150 MB

---

## Configuration Customization

### Modify Timing

Edit `config/experiment_timing.yaml`:
```yaml
phases:
  baseline:
    duration_seconds: 180  # Change baseline duration
  fault_active:
    min_duration_seconds: 180  # Change fault window
```

### Modify Fault Types

Edit `config/fault_scenarios.yaml`:
```yaml
fault_types:
  latency:
    severities:
      low:
        min_value: 10    # Adjust severity ranges
        max_value: 20
```

### Select Subset of Scenarios

Modify scenario filtering:
```bash
# Run only latency faults on optical nodes
python scripts/inject_faults.py FAULT_LAT_R1_LOW_001
python scripts/inject_faults.py FAULT_LAT_R2_MED_001
```

---

## Next Steps: GNN Training

After data validation is complete:

1. **Load normalized datasets**:
   ```python
   import json
   datasets = []
   for f in Path('experiments/normalized').glob('*.json'):
       with open(f) as file:
           datasets.append(json.load(file))
   ```

2. **Build graph structure**:
   - Nodes: 15 network nodes
   - Edges: Optical→Router→Edge→App
   - Features: Normalized metrics
   - Labels: Root/Symptomatic/Normal

3. **Train GNN**:
   - Temporal graph layers
   - Root cause detection
   - Symptomatic propagation

---

## Support

For issues or questions:

1. Check configuration files in `config/`
2. Review individual script docstrings
3. Check generated JSON outputs for structure
4. Verify lab status with: `clab inspect --all`
5. Check Docker logs: `docker logs <container_name>`

