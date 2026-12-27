#!/usr/bin/env python3
"""
Complete Pipeline Restart for Large 30-Node Network
====================================================

This script automates the entire data collection and training pipeline
for the new large-scale network topology to address overfitting concerns.

Previous: 6 nodes → 100% accuracy (overfitting)
New:      30 nodes → expect 85-95% accuracy (better generalization)
"""

import os
import sys
import subprocess
import time
import json
from datetime import datetime
from pathlib import Path

# ANSI colors
GREEN = '\033[0;32m'
YELLOW = '\033[1;33m'
RED = '\033[0;31m'
BLUE = '\033[0;34m'
NC = '\033[0m'  # No Color

def log_step(step, message):
    """Print formatted step message"""
    print(f"\n{BLUE}{'='*60}")
    print(f"STEP {step}: {message}")
    print(f"{'='*60}{NC}\n")

def log_success(message):
    """Print success message"""
    print(f"{GREEN}✓ {message}{NC}")

def log_warning(message):
    """Print warning message"""
    print(f"{YELLOW}⚠ {message}{NC}")

def log_error(message):
    """Print error message"""
    print(f"{RED}✗ {message}{NC}")

def run_command(cmd, description, check=True, cwd=None):
    """Run shell command and handle errors"""
    print(f"  Running: {description}")
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            check=check,
            capture_output=True,
            text=True,
            cwd=cwd
        )
        if result.stdout:
            print(f"    {result.stdout.strip()}")
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        log_error(f"{description} failed: {e.stderr}")
        if check:
            raise
        return False

def main():
    """Main pipeline execution"""
    
    print(f"""
{GREEN}╔═══════════════════════════════════════════════════════════════╗
║  LARGE-SCALE NETWORK PIPELINE RESTART                         ║
║  Transitioning from 6-node to 30-node topology                ║
╚═══════════════════════════════════════════════════════════════╝{NC}

Rationale: Previous 6-node network achieved 100% accuracy, suggesting
           overfitting. New 30-node topology will provide better
           generalization testing.

New Topology:
  • Optical Domain:      8 nodes  (O1-O8)
  • IP/MPLS Domain:     10 routers (R1-R10)
  • Datacenter Domain:   6 switches (SW1-SW6)
  • Application Domain:  6 servers (APP1-APP6)
  • Total:              30 nodes, ~30 links
""")

    input(f"{YELLOW}Press ENTER to begin pipeline restart...{NC}")
    
    # Get project root
    project_root = Path(__file__).parent.resolve()
    os.chdir(project_root)
    
    start_time = time.time()
    
    # ========================================
    # STEP 1: Backup old data
    # ========================================
    log_step(1, "Backup Old 6-Node Data")
    
    backup_dir = project_root / f"telemetry/data_backup_6node_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    
    old_data_dir = project_root / "telemetry/data"
    if old_data_dir.exists():
        for csv_file in old_data_dir.glob("*.csv"):
            subprocess.run(f"cp {csv_file} {backup_dir}/", shell=True)
        log_success(f"Backed up old data to: {backup_dir}")
    else:
        log_warning("No old data found to backup")
    
    # ========================================
    # STEP 2: Deploy large topology
    # ========================================
    log_step(2, "Deploy Large 30-Node Topology")
    
    # Destroy old topology
    print("  Cleaning up old topology...")
    run_command(
        "sudo containerlab destroy -t phase1.clab.yml",
        "Destroy old 6-node topology",
        check=False
    )
    run_command(
        "sudo containerlab destroy -t phase2_large.clab.yml",
        "Destroy any existing large topology",
        check=False
    )
    
    time.sleep(3)
    
    # Deploy new topology
    print("\n  Deploying new 30-node topology...")
    run_command(
        "sudo containerlab deploy -t phase2_large.clab.yml --reconfigure",
        "Deploy phase2_large topology"
    )
    
    log_success("Topology deployed")
    print("  Waiting 30 seconds for network stabilization...")
    time.sleep(30)
    
    # ========================================
    # STEP 3: Verify connectivity
    # ========================================
    log_step(3, "Verify Network Connectivity")
    
    test_cases = [
        ("clab-phase2-large-O1", "10.4.1.2", "O1 → APP1"),
        ("clab-phase2-large-O1", "10.4.6.2", "O1 → APP6"),
        ("clab-phase2-large-R1", "10.4.3.2", "R1 → APP3"),
        ("clab-phase2-large-SW1", "10.4.1.2", "SW1 → APP1"),
    ]
    
    all_passed = True
    for container, target, description in test_cases:
        success = run_command(
            f"sudo docker exec {container} ping -c 3 {target} >/dev/null 2>&1",
            description,
            check=False
        )
        if success:
            log_success(f"{description} reachable")
        else:
            log_error(f"{description} FAILED")
            all_passed = False
    
    if not all_passed:
        log_error("Some connectivity tests failed. Check network configuration.")
        sys.exit(1)
    
    # ========================================
    # STEP 4: Data Collection
    # ========================================
    log_step(4, "Collect Telemetry Data (5 experiments × 10 min = 50 min)")
    
    experiments = [
        ("large_normal_baseline.yml", "Baseline (no faults)"),
        ("large_optical_fault.yml", "Optical fault (O3, 30% loss)"),
        ("large_router_fault.yml", "Router fault (R1, 40% loss)"),
        ("large_datacenter_fault.yml", "Datacenter fault (SW3, 75ms latency)"),
        ("large_multi_fault.yml", "Multi-fault scenario"),
    ]
    
    for i, (config_file, description) in enumerate(experiments, 1):
        print(f"\n{YELLOW}Experiment {i}/{len(experiments)}: {description}{NC}")
        config_path = f"experiments/configs/{config_file}"
        
        run_command(
            f"python3 -m experiments.runner --config {config_path}",
            f"Run {description}",
            cwd=project_root
        )
        
        log_success(f"Experiment {i} completed")
        
        if i < len(experiments):
            print("  Waiting 30 seconds before next experiment...")
            time.sleep(30)
    
    # ========================================
    # STEP 5: Validate collected data
    # ========================================
    log_step(5, "Validate Collected Data")
    
    run_command(
        "python3 -m validation.dataset_validator --all --report results/large_network_data_quality.json",
        "Validate all datasets",
        cwd=project_root
    )
    
    log_success("Data validation completed")
    
    # ========================================
    # STEP 6: Data statistics
    # ========================================
    log_step(6, "Compute Data Statistics")
    
    data_files = list(Path("telemetry/data").glob("large_*.csv"))
    
    print(f"\n{YELLOW}Collected Datasets:{NC}")
    print(f"{'File':<40} {'Rows':<10}")
    print("-" * 50)
    
    total_rows = 0
    for data_file in sorted(data_files):
        try:
            with open(data_file) as f:
                row_count = sum(1 for _ in f) - 1  # Subtract header
            print(f"{data_file.name:<40} {row_count:<10}")
            total_rows += row_count
        except Exception as e:
            log_error(f"Could not read {data_file.name}: {e}")
    
    print("-" * 50)
    print(f"{'TOTAL':<40} {total_rows:<10}")
    
    expected_rows_per_exp = 30 * 20  # 30 nodes × 20 samples (10min / 30s)
    expected_total = expected_rows_per_exp * 5  # 5 experiments
    
    print(f"\n  Expected: ~{expected_total} rows")
    print(f"  Collected: {total_rows} rows")
    
    if total_rows < expected_total * 0.8:
        log_warning("Row count is lower than expected. Check collection logs.")
    else:
        log_success("Data collection looks good!")
    
    # ========================================
    # STEP 7: Feature engineering
    # ========================================
    log_step(7, "Feature Engineering (84 features per sample)")
    
    log_warning("Feature engineering will be integrated into training pipeline")
    log_warning("No separate script needed - features computed on-the-fly")
    
    # ========================================
    # STEP 8: Train baseline models
    # ========================================
    log_step(8, "Train Baseline Models (Random Forest, XGBoost)")
    
    log_warning("Baseline training will be triggered separately")
    print("  Run: python3 -m models.train_baselines")
    
    # ========================================
    # STEP 9: Summary
    # ========================================
    elapsed_time = time.time() - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)
    
    print(f"""
{GREEN}╔═══════════════════════════════════════════════════════════════╗
║  PIPELINE RESTART COMPLETED                                   ║
╚═══════════════════════════════════════════════════════════════╝{NC}

Total Time: {minutes} minutes {seconds} seconds

{YELLOW}What's Next:{NC}

1. Train Graph Neural Networks on 30-node topology:
   python3 -m graph.graph_pipeline --large-network

2. Expected Results:
   • Accuracy: 85-95% (down from 100%, indicating better generalization)
   • Precision/Recall: More realistic metrics
   • RCA: Should identify multiple possible root causes (not always 100% confident)

3. Federated Learning with 6 domains (instead of 5):
   • Domain 1: Optical faults (O3, O5)
   • Domain 2: Core router faults (R1, R2)
   • Domain 3: Edge router faults (R5-R10)
   • Domain 4: Datacenter faults (SW1-SW6)
   • Domain 5: Multi-fault scenarios
   • Domain 6: Baseline/recovery

4. Compare old vs new:
   • 6-node model: 100% acc (overfitting)
   • 30-node model: ~90% acc (generalization)

5. Verify no overfitting:
   • Check train vs test accuracy gap
   • Validate on unseen node combinations
   • Test temporal generalization (different time windows)

{BLUE}Data Location:{NC}
  • Raw CSVs: telemetry/data/large_*.csv
  • Old backup: {backup_dir.name}
  • Quality report: results/large_network_data_quality.json

{BLUE}Network Access:{NC}
  • View topology: sudo containerlab inspect -t phase2_large.clab.yml
  • Access node: sudo docker exec -it clab-phase2-large-O1 sh
  • Destroy: sudo containerlab destroy -t phase2_large.clab.yml
""")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Pipeline interrupted by user{NC}")
        sys.exit(1)
    except Exception as e:
        log_error(f"Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
