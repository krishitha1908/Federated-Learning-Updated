"""
Generate diverse experiment configurations for 15-node network

Creates 40+ experiment scenarios with:
- Diverse fault magnitudes (packet loss, latency)
- Multiple injection points (all 15 nodes)
- Cross-domain faults
- Multi-point failures

Target: 4,000+ samples for publication-ready results
"""

import yaml
from pathlib import Path

# Output directory
CONFIGS_DIR = Path("experiments/configs/15node")
CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

# All 15 nodes
ALL_NODES = [
    "O1", "O2", "O3",           # Optical
    "R1", "R2", "R3", "R4",     # Routers
    "SW1", "SW2", "SW3", "SW4", # Switches
    "APP1", "APP2", "APP3", "APP4"  # Applications
]

# Node groups by layer
OPTICAL_NODES = ["O1", "O2", "O3"]
ROUTER_NODES = ["R1", "R2", "R3", "R4"]
SWITCH_NODES = ["SW1", "SW2", "SW3", "SW4"]
APP_NODES = ["APP1", "APP2", "APP3", "APP4"]

def create_config(name, fault_type, fault_value, target_node, duration=300):
    """Create experiment config"""
    return {
        "experiment_id": f"15node_{name}",
        "duration_seconds": duration,
        "collection_interval_seconds": 2,
        "faults": [
            {
                "fault_type": fault_type,
                "fault_value": fault_value,
                "target_node": target_node,
                "start_time": 60,
                "duration": 180
            }
        ]
    }

def save_config(config, filename):
    """Save config to YAML file"""
    filepath = CONFIGS_DIR / filename
    with open(filepath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"  Created: {filename}")

def main():
    print("=" * 70)
    print(" GENERATING 15-NODE EXPERIMENT CONFIGS")
    print("=" * 70)
    print()
    
    count = 0
    
    # 1. Baseline (no faults)
    print("1. Baseline scenarios...")
    config = {
        "experiment_id": "15node_baseline",
        "duration_seconds": 300,
        "collection_interval_seconds": 2,
        "faults": []
    }
    save_config(config, "baseline.yml")
    count += 1
    
    # 2. Packet loss scenarios (7 levels × 8 nodes = 56 experiments, use subset)
    print("\n2. Packet loss scenarios...")
    loss_levels = [10, 15, 20, 25, 30, 35, 40]
    loss_nodes = ["O1", "O2", "O3", "R1", "R2", "SW1", "SW2", "APP1"]
    
    for loss in loss_levels:
        for node in loss_nodes:
            config = create_config(
                f"loss_{loss}_{node}",
                "packet_loss",
                loss,
                node
            )
            save_config(config, f"loss_{loss}_{node}.yml")
            count += 1
    
    # 3. Latency scenarios (6 levels × 6 nodes = 36 experiments, use subset)
    print("\n3. Latency scenarios...")
    latency_levels = [25, 50, 75, 100, 150, 200]
    latency_nodes = ["O1", "R1", "R3", "SW2", "SW4", "APP2"]
    
    for latency in latency_levels:
        for node in latency_nodes:
            config = create_config(
                f"latency_{latency}_{node}",
                "latency",
                latency,
                node
            )
            save_config(config, f"latency_{latency}_{node}.yml")
            count += 1
    
    # 4. Cross-layer faults (optical affecting applications)
    print("\n4. Cross-layer fault scenarios...")
    cross_scenarios = [
        ("loss", 20, "O1"),
        ("loss", 30, "O2"),
        ("latency", 100, "O3"),
        ("loss", 25, "R1"),
        ("latency", 75, "R4"),
    ]
    
    for fault_type, value, node in cross_scenarios:
        config = create_config(
            f"cross_{fault_type}_{value}_{node}",
            fault_type,
            value,
            node
        )
        save_config(config, f"cross_{fault_type}_{value}_{node}.yml")
        count += 1
    
    print()
    print("=" * 70)
    print(f" COMPLETE: Generated {count} experiment configs")
    print("=" * 70)
    print()
    print(f"Output directory: {CONFIGS_DIR}")
    print()
    print("Expected results:")
    print(f"  - {count} experiments")
    print(f"  - ~150 samples per experiment")
    print(f"  - Total: ~{count * 150:,} samples")
    print()
    print("Next step:")
    print("  Run: ./run_15node_experiments.sh")
    print()

if __name__ == "__main__":
    main()
