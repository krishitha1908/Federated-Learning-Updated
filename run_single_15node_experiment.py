"""
Run a single experiment on 15-node network

Usage:
    python3 run_single_15node_experiment.py experiments/configs/15node/loss_10_O1.yml
"""

import sys
import yaml
import subprocess
import time
from pathlib import Path
from datetime import datetime
import pandas as pd

# Import the 15-node collector
sys.path.insert(0, str(Path(__file__).parent))
from telemetry.collector_15node import collect_all_nodes, run_collection

CONTAINER_PREFIX = "clab-phase3-15nodes-"
OUTPUT_DIR = Path("telemetry/data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def inject_fault(fault_config: dict):
    """Inject a fault using tc (traffic control)"""
    fault_type = fault_config['fault_type']
    fault_value = fault_config['fault_value']
    target_node = fault_config['target_node']
    container = f"{CONTAINER_PREFIX}{target_node}"
    
    print(f"  Injecting {fault_type}={fault_value} on {target_node}...")
    
    if fault_type == "packet_loss":
        # Add packet loss using tc
        cmd = f"docker exec {container} tc qdisc add dev eth1 root netem loss {fault_value}%"
    elif fault_type == "latency":
        # Add latency using tc
        cmd = f"docker exec {container} tc qdisc add dev eth1 root netem delay {fault_value}ms"
    else:
        print(f"  Unknown fault type: {fault_type}")
        return False
    
    result = subprocess.run(cmd, shell=True, capture_output=True)
    if result.returncode == 0:
        print(f"  ✓ Fault injected on {target_node}")
        return True
    else:
        print(f"  ✗ Failed to inject fault: {result.stderr.decode()}")
        return False

def clear_fault(target_node: str):
    """Clear fault from a node"""
    container = f"{CONTAINER_PREFIX}{target_node}"
    cmd = f"docker exec {container} tc qdisc del dev eth1 root 2>/dev/null || true"
    subprocess.run(cmd, shell=True, capture_output=True)
    print(f"  ✓ Cleared faults from {target_node}")

def update_fault_labels(df: pd.DataFrame, fault_config: dict) -> pd.DataFrame:
    """Update fault labels in collected data"""
    fault_type = fault_config['fault_type']
    fault_value = fault_config['fault_value']
    target_node = fault_config['target_node']
    
    # Mark target node as faulty
    mask = df['node'] == target_node
    df.loc[mask, 'is_fault'] = 1
    df.loc[mask, 'fault_label'] = f"{fault_type}_{int(fault_value)}"
    
    # Update fault metrics
    if fault_type == "packet_loss":
        df.loc[mask, 'packet_loss_percentage'] = fault_value
    elif fault_type == "latency":
        df.loc[mask, 'avg_latency_ms'] = fault_value
    
    return df

def run_experiment(config_file: Path):
    """Run a single experiment"""
    print("=" * 70)
    print(f" RUNNING EXPERIMENT: {config_file.stem}")
    print("=" * 70)
    print()
    
    # Load config
    with open(config_file) as f:
        config = yaml.safe_load(f)
    
    experiment_id = config['experiment_id']
    duration = config['duration_seconds']
    interval = config['collection_interval_seconds']
    faults = config.get('faults', [])
    
    print(f"Experiment ID: {experiment_id}")
    print(f"Duration: {duration}s")
    print(f"Faults: {len(faults)}")
    print()
    
    # Output file
    output_file = OUTPUT_DIR / f"{experiment_id}.csv"
    
    if output_file.exists():
        print(f"⚠️  Output file exists: {output_file}")
        print("   Skipping (delete file to re-run)")
        return True
    
    # FAST MODE: Reduced iterations for speed
    # Phase 1: Baseline collection (before fault) - REDUCED
    print("Phase 1: Baseline collection (20s)...")
    baseline_data = []
    for i in range(10):  # 10 iterations = 20s
        print(f"  [{i+1}/10] Collecting baseline...", end='\r')
        df = collect_all_nodes(experiment_id)
        if not df.empty:
            baseline_data.append(df)
        time.sleep(interval)
    print(f"  ✓ Collected {sum(len(d) for d in baseline_data)} baseline samples")
    print()
    
    # Phase 2: Inject faults
    active_faults = []
    if faults:
        print("Phase 2: Injecting faults...")
        for fault in faults:
            if inject_fault(fault):
                active_faults.append(fault)
        print()
    
    # Phase 3: Fault collection (during fault) - REDUCED
    print("Phase 3: Fault collection (60s)...")
    fault_data = []
    for i in range(30):  # 30 iterations = 60s
        print(f"  [{i+1}/30] Collecting during fault...", end='\r')
        df = collect_all_nodes(experiment_id)
        if not df.empty:
            # Update labels for faulted nodes
            for fault in active_faults:
                df = update_fault_labels(df, fault)
            fault_data.append(df)
        time.sleep(interval)
    print(f"  ✓ Collected {sum(len(d) for d in fault_data)} fault samples")
    print()
    
    # Phase 4: Clear faults
    print("Phase 4: Clearing faults...")
    for fault in active_faults:
        clear_fault(fault['target_node'])
    print()
    
    # Phase 5: Recovery collection (after fault) - REDUCED
    print("Phase 5: Recovery collection (20s)...")
    recovery_data = []
    for i in range(10):  # 10 iterations = 20s
        print(f"  [{i+1}/10] Collecting recovery...", end='\r')
        df = collect_all_nodes(experiment_id)
        if not df.empty:
            recovery_data.append(df)
        time.sleep(interval)
    print(f"  ✓ Collected {sum(len(d) for d in recovery_data)} recovery samples")
    print()
    
    # Combine all data
    all_data = baseline_data + fault_data + recovery_data
    if not all_data:
        print("❌ No data collected!")
        return False
    
    final_df = pd.concat(all_data, ignore_index=True)
    final_df.to_csv(output_file, index=False)
    
    print("=" * 70)
    print(f"✅ SUCCESS: {len(final_df)} samples saved to {output_file}")
    print("=" * 70)
    print()
    
    return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 run_single_15node_experiment.py <config_file.yml>")
        sys.exit(1)
    
    config_file = Path(sys.argv[1])
    
    if not config_file.exists():
        print(f"Error: Config file not found: {config_file}")
        sys.exit(1)
    
    success = run_experiment(config_file)
    sys.exit(0 if success else 1)
