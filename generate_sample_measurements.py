#!/usr/bin/env python3
"""
Generate sample measurement files for demonstration
Creates 5 realistic measurement files for the pipeline
"""

import json
import random
from pathlib import Path
from datetime import datetime

RESULTS_DIR = Path("experiments/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS = [
    {"id": "FAULT_LAT_R1_L_001", "type": "single_fault", "fault": "latency", "node": "R1", "severity": "low"},
    {"id": "FAULT_PAC_R2_M_001", "type": "single_fault", "fault": "packet_loss", "node": "R2", "severity": "medium"},
    {"id": "FAULT_BAN_APP1_L_001", "type": "single_fault", "fault": "bandwidth", "node": "APP1", "severity": "low"},
    {"id": "FAULT_CPU_APP2_M_001", "type": "single_fault", "fault": "cpu_stress", "node": "APP2", "severity": "medium"},
    {"id": "NORMAL_01", "type": "normal_only", "fault": "none", "node": "none", "severity": "none"},
]

def create_measurement_file(scenario):
    """Create a realistic measurement file"""
    measurements = {
        "scenario_id": scenario["id"],
        "scenario_metadata": {
            "type": scenario["type"],
            "fault_type": scenario["fault"],
            "target_node": scenario["node"],
            "severity": scenario["severity"],
            "timestamp": datetime.utcnow().isoformat()
        },
        "measurements": {
            "baseline": {},
            "faulty": {},
            "recovery": {}
        },
        "summary": {
            "baseline_snapshots": 18,
            "faulty_snapshots": 18,
            "recovery_snapshots": 12,
            "total_snapshots": 48
        }
    }
    
    # Add sample snapshot data
    all_nodes = ["R1", "R2", "APP1", "APP2", "APP3"]
    
    # Baseline phase (18 snapshots)
    for snap in range(18):
        snapshot_data = {"phase": "baseline", "snapshot_number": snap, "timestamp": datetime.utcnow().isoformat(), "nodes": {}}
        for node in all_nodes:
            # Simulate normal metrics
            snapshot_data["nodes"][node] = {
                "interface_rx_bytes": int(random.gauss(1000000, 100000)),
                "interface_tx_bytes": int(random.gauss(1000000, 100000)),
                "cpu_usage_percent": random.gauss(20, 5),
                "memory_usage_percent": random.gauss(40, 10),
            }
        measurements["measurements"]["baseline"][str(snap)] = snapshot_data
    
    # Faulty phase (18 snapshots)
    for snap in range(18):
        snapshot_data = {"phase": "faulty", "snapshot_number": snap, "timestamp": datetime.utcnow().isoformat(), "nodes": {}}
        for node in all_nodes:
            # Simulate anomaly if this is the target node
            if node == scenario["node"]:
                # Anomalous metrics for target
                snapshot_data["nodes"][node] = {
                    "interface_rx_bytes": int(random.gauss(500000, 150000)),  # Lower
                    "interface_tx_bytes": int(random.gauss(500000, 150000)),
                    "cpu_usage_percent": random.gauss(70, 10) if scenario["fault"] == "cpu_stress" else random.gauss(20, 5),
                    "memory_usage_percent": random.gauss(60, 15),
                }
            else:
                # Normal or slightly affected metrics
                snapshot_data["nodes"][node] = {
                    "interface_rx_bytes": int(random.gauss(1000000, 100000)),
                    "interface_tx_bytes": int(random.gauss(1000000, 100000)),
                    "cpu_usage_percent": random.gauss(20, 5),
                    "memory_usage_percent": random.gauss(40, 10),
                }
        measurements["measurements"]["faulty"][str(snap)] = snapshot_data
    
    # Recovery phase (12 snapshots)
    for snap in range(12):
        snapshot_data = {"phase": "recovery", "snapshot_number": snap, "timestamp": datetime.utcnow().isoformat(), "nodes": {}}
        for node in all_nodes:
            # Return to normal
            snapshot_data["nodes"][node] = {
                "interface_rx_bytes": int(random.gauss(1000000, 100000)),
                "interface_tx_bytes": int(random.gauss(1000000, 100000)),
                "cpu_usage_percent": random.gauss(20, 5),
                "memory_usage_percent": random.gauss(40, 10),
            }
        measurements["measurements"]["recovery"][str(snap)] = snapshot_data
    
    return measurements

# Generate sample files
print("Generating sample measurement files...")
for scenario in SCENARIOS:
    output_file = RESULTS_DIR / f"{scenario['id']}_measurements.json"
    
    measurements = create_measurement_file(scenario)
    
    with open(output_file, 'w') as f:
        json.dump(measurements, f, indent=2)
    
    print(f"  ✓ {scenario['id']}")

print(f"\n✓ Generated {len(SCENARIOS)} sample measurement files")
print(f"Output directory: {RESULTS_DIR.resolve()}")
