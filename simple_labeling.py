#!/usr/bin/env python3
"""
Simple Labeling for Sample Measurements
Applies three-class labels: Normal (0), Symptomatic (1), Root (2)
"""

import json
from pathlib import Path

RESULTS_DIR = Path("experiments/results")
LABELED_DIR = Path("experiments/labeled")
LABELED_DIR.mkdir(parents=True, exist_ok=True)

def label_measurements(scenario_id, scenario_type, target_node):
    """Label measurements with three-class labels"""
    
    # Load measurements
    meas_file = RESULTS_DIR / f"{scenario_id}_measurements.json"
    with open(meas_file) as f:
        measurements = json.load(f)
    
    labeled_data = {
        "scenario_id": scenario_id,
        "scenario_metadata": measurements["scenario_metadata"],
        "snapshots": []
    }
    
    # All nodes in network
    all_nodes = ["R1", "R2", "APP1", "APP2", "APP3"]
    
    # Fault window (baseline ends at snapshot 18, fault runs 18-36, recovery 36-48)
    fault_start_snapshot = 18
    fault_end_snapshot = 36
    
    # Label each snapshot
    for phase in ["baseline", "faulty", "recovery"]:
        snapshots_in_phase = measurements["measurements"][phase]
        
        for snap_num_str, snapshot_data in sorted(snapshots_in_phase.items()):
            snap_num = int(snap_num_str)
            
            # Calculate absolute snapshot time
            if phase == "baseline":
                abs_snap_num = snap_num
            elif phase == "faulty":
                abs_snap_num = 18 + snap_num
            else:  # recovery
                abs_snap_num = 36 + snap_num
            
            labeled_snapshot = {
                "phase": phase,
                "snapshot_number": snap_num,
                "timestamp": snapshot_data.get("timestamp", ""),
                "node_labels": {}
            }
            
            # Label each node
            for node in all_nodes:
                if scenario_type == "normal_only":
                    # All nodes are Normal
                    label = 0
                    label_type = "Normal"
                else:
                    # Single fault scenario
                    if node == target_node:
                        # Check if this snapshot overlaps with fault window
                        if fault_start_snapshot <= abs_snap_num < fault_end_snapshot:
                            label = 2  # Root
                            label_type = "Root"
                        else:
                            label = 0  # Normal (outside fault window)
                            label_type = "Normal"
                    else:
                        # Not target node
                        # Check if downstream of target (for now, just mark as symptomatic during fault)
                        if fault_start_snapshot <= abs_snap_num < fault_end_snapshot:
                            # Downstream propagation
                            label = 1  # Symptomatic
                            label_type = "Symptomatic"
                        else:
                            label = 0  # Normal
                            label_type = "Normal"
                
                labeled_snapshot["node_labels"][node] = {
                    "label": label,
                    "label_type": label_type,
                    "label_name": ["Normal", "Symptomatic", "Root"][label]
                }
            
            labeled_data["snapshots"].append(labeled_snapshot)
    
    # Save labeled data
    output_file = LABELED_DIR / f"{scenario_id}_labeled.json"
    with open(output_file, 'w') as f:
        json.dump(labeled_data, f, indent=2)
    
    return output_file

# Label all measurement files
scenarios = [
    {"id": "FAULT_LAT_R1_L_001", "type": "single_fault", "target": "R1"},
    {"id": "FAULT_PAC_R2_M_001", "type": "single_fault", "target": "R2"},
    {"id": "FAULT_BAN_APP1_L_001", "type": "single_fault", "target": "APP1"},
    {"id": "FAULT_CPU_APP2_M_001", "type": "single_fault", "target": "APP2"},
    {"id": "NORMAL_01", "type": "normal_only", "target": "none"},
]

print("=" * 60)
print(" SIMPLE LABELING")
print("=" * 60)

for scenario in scenarios:
    output_file = label_measurements(scenario["id"], scenario["type"], scenario["target"])
    print(f"✓ {scenario['id']}")

print(f"\n✓ Labeled {len(scenarios)} measurement files")
print(f"Output directory: {LABELED_DIR.resolve()}")

# Generate label statistics
print("\n" + "=" * 60)
print(" LABEL DISTRIBUTION")
print("=" * 60)

total_labels = {"Normal": 0, "Symptomatic": 0, "Root": 0}

for scenario in scenarios:
    labeled_file = LABELED_DIR / f"{scenario['id']}_labeled.json"
    with open(labeled_file) as f:
        labeled = json.load(f)
    
    scenario_labels = {"Normal": 0, "Symptomatic": 0, "Root": 0}
    
    for snapshot in labeled["snapshots"]:
        for node, label_info in snapshot["node_labels"].items():
            label_name = label_info["label_name"]
            scenario_labels[label_name] += 1
            total_labels[label_name] += 1
    
    total_in_scenario = sum(scenario_labels.values())
    print(f"\n{scenario['id']}:")
    print(f"  Normal: {scenario_labels['Normal']} ({scenario_labels['Normal']/total_in_scenario*100:.1f}%)")
    print(f"  Symptomatic: {scenario_labels['Symptomatic']} ({scenario_labels['Symptomatic']/total_in_scenario*100:.1f}%)")
    print(f"  Root: {scenario_labels['Root']} ({scenario_labels['Root']/total_in_scenario*100:.1f}%)")

print("\n" + "=" * 60)
print("OVERALL DISTRIBUTION:")
total_all = sum(total_labels.values())
print(f"  Normal: {total_labels['Normal']} ({total_labels['Normal']/total_all*100:.1f}%)")
print(f"  Symptomatic: {total_labels['Symptomatic']} ({total_labels['Symptomatic']/total_all*100:.1f}%)")
print(f"  Root: {total_labels['Root']} ({total_labels['Root']/total_all*100:.1f}%)")
print("=" * 60)
