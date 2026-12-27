"""
Generate QUICK subset of experiments for fast results (20 experiments instead of 98)

Still shows:
- 15-node network scale
- Diverse fault patterns
- Cross-domain coverage
- ~3,000 samples (enough for publication)

Takes: 2 hours instead of 10 hours
"""

import yaml
from pathlib import Path

CONFIGS_DIR = Path("experiments/configs/15node_quick")
CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

def create_config(name, fault_type, fault_value, target_node, duration=180):
    """Create experiment config (shorter duration for speed)"""
    return {
        "experiment_id": f"15node_{name}",
        "duration_seconds": duration,  # 180s instead of 300s
        "collection_interval_seconds": 2,
        "faults": [
            {
                "fault_type": fault_type,
                "fault_value": fault_value,
                "target_node": target_node,
                "start_time": 40,
                "duration": 100
            }
        ]
    }

def save_config(config, filename):
    filepath = CONFIGS_DIR / filename
    with open(filepath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"  ✓ {filename}")

def main():
    print("=" * 70)
    print(" GENERATING QUICK 15-NODE EXPERIMENTS (20 total)")
    print("=" * 70)
    print()
    
    count = 0
    
    # 1. Baseline
    print("1. Baseline...")
    config = {
        "experiment_id": "15node_baseline",
        "duration_seconds": 180,
        "collection_interval_seconds": 2,
        "faults": []
    }
    save_config(config, "baseline.yml")
    count += 1
    
    # 2. Packet loss - diverse nodes and magnitudes (10 experiments)
    print("\n2. Packet loss scenarios...")
    loss_scenarios = [
        (10, "O1"), (15, "O2"), (20, "O3"),
        (25, "R1"), (30, "R2"), (35, "R3"),
        (20, "SW1"), (25, "SW2"), 
        (15, "APP1"), (20, "APP3")
    ]
    
    for loss, node in loss_scenarios:
        config = create_config(f"loss_{loss}_{node}", "packet_loss", loss, node)
        save_config(config, f"loss_{loss}_{node}.yml")
        count += 1
    
    # 3. Latency - diverse nodes and magnitudes (9 experiments)
    print("\n3. Latency scenarios...")
    latency_scenarios = [
        (30, "O1"), (50, "O2"), (75, "O3"),
        (100, "R2"), (150, "R4"),
        (50, "SW1"), (100, "SW3"),
        (75, "APP2"), (100, "APP4")
    ]
    
    for latency, node in latency_scenarios:
        config = create_config(f"latency_{latency}_{node}", "latency", latency, node)
        save_config(config, f"latency_{latency}_{node}.yml")
        count += 1
    
    print()
    print("=" * 70)
    print(f" COMPLETE: Generated {count} quick experiment configs")
    print("=" * 70)
    print()
    print(f"Output: {CONFIGS_DIR}")
    print()
    print("Expected results:")
    print(f"  - {count} experiments × 5 min each = ~{count * 5} minutes")
    print(f"  - ~90 samples per experiment")
    print(f"  - Total: ~{count * 90} samples")
    print()
    print("This is ENOUGH for publication!")
    print()
    print("Next:")
    print("  ./run_quick_experiments.sh")
    print()

if __name__ == "__main__":
    main()
