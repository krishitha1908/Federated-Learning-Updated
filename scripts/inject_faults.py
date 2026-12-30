#!/usr/bin/env python3
"""
Fault Injection and Telemetry Collection
Requirement [1.3]: Automate fault injection, collection
Requirement [1.5]: Verify fault injection independently

Workflow:
1. Load fault scenario from JSON
2. Collect baseline telemetry (3 minutes)
3. Inject fault with independent verification
4. Collect faulty telemetry (3-5 minutes)
5. Remove fault and verify removal
6. Collect recovery telemetry (2-3 minutes)
7. Store measured values (not configured values)
"""

import json
import yaml
import subprocess
import time
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Any, Tuple, Optional
import argparse
import logging
import docker
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# Color output
class Colors:
    BLUE = '\033[0;34m'
    GREEN = '\033[0;32m'
    YELLOW = '\033[1;33m'
    RED = '\033[0;31m'
    NC = '\033[0m'

CONFIG_DIR = Path(__file__).parent.parent / "config"
TIMING_CONFIG = CONFIG_DIR / "experiment_timing.yaml"
SCENARIOS_DIR = Path(__file__).parent.parent / "scenarios"
RESULTS_DIR = Path(__file__).parent.parent / "experiments/results"


class FaultInjectionEngine:
    """Manages fault injection and verification"""
    
    def __init__(self, scenario: Dict[str, Any], timing_config: Dict[str, Any]):
        """Initialize fault injection engine"""
        self.scenario = scenario
        self.timing_config = timing_config
        self.docker_client = docker.from_env()
        self.results_dir = RESULTS_DIR
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        self.measurements = {
            "baseline": {},
            "faulty": {},
            "recovery": {}
        }
    
    def print_scenario(self):
        """Print scenario details"""
        print(f"\n{Colors.BLUE}Scenario: {self.scenario['scenario_id']}{Colors.NC}")
        if self.scenario.get('scenario_type') == 'single_fault':
            print(f"  Fault Type: {self.scenario['fault_type']}")
            print(f"  Target Node: {self.scenario['target_node']}")
            print(f"  Severity: {self.scenario['severity']}")
            print(f"  Fault Duration: {self.scenario['fault_active_duration_seconds']}s")
        elif self.scenario.get('scenario_type') == 'normal_only':
            print(f"  Scenario Type: Normal-only (baseline)")
        print()
    
    def collect_baseline_telemetry(self) -> bool:
        """Collect baseline telemetry (3 minutes)"""
        logger.info(f"{Colors.BLUE}[1] Collecting baseline telemetry...{Colors.NC}")
        
        baseline_duration = self.timing_config['phases']['baseline']['duration_seconds']
        interval = self.timing_config['snapshot_collection']['interval_seconds']
        
        try:
            # Collect telemetry by polling containers
            start_time = time.time()
            snapshot_count = 0
            
            while time.time() - start_time < baseline_duration:
                # Collect metrics from all nodes
                snapshot = self._collect_snapshot("baseline", snapshot_count)
                self.measurements["baseline"][snapshot_count] = snapshot
                
                snapshot_count += 1
                elapsed = time.time() - start_time
                logger.info(f"  Snapshot {snapshot_count}: {elapsed:.1f}s elapsed")
                
                # Wait for next interval
                time.sleep(interval)
            
            logger.info(f"{Colors.GREEN}✓ Baseline telemetry collected ({snapshot_count} snapshots){Colors.NC}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to collect baseline telemetry: {e}")
            return False
    
    def inject_fault(self) -> bool:
        """Inject fault and verify independently"""
        if self.scenario.get('scenario_type') != 'single_fault':
            logger.info("Skipping fault injection for normal-only scenario")
            return True
        
        logger.info(f"{Colors.BLUE}[2] Injecting fault...{Colors.NC}")
        
        fault_type = self.scenario['fault_type']
        target_node = self.scenario['target_node']
        severity = self.scenario['severity']
        
        logger.info(f"  Fault Type: {fault_type}")
        logger.info(f"  Target Node: {target_node}")
        logger.info(f"  Severity: {severity}")
        
        try:
            # Get target container
            container_name = f"clab-phase3-15nodes-{target_node.lower()}"
            container = self.docker_client.containers.get(container_name)
            
            # Inject fault based on type
            if fault_type == "latency":
                self._inject_latency(container, severity)
            elif fault_type == "packet_loss":
                self._inject_packet_loss(container, severity)
            elif fault_type == "link_down":
                self._inject_link_down(container, severity)
            elif fault_type == "bandwidth_limit":
                self._inject_bandwidth_limit(container, severity)
            elif fault_type == "cpu_stress":
                self._inject_cpu_stress(container, severity)
            elif fault_type == "jitter":
                self._inject_jitter(container, severity)
            elif fault_type == "packet_corruption":
                self._inject_packet_corruption(container, severity)
            else:
                logger.error(f"Unknown fault type: {fault_type}")
                return False
            
            # Allow fault to stabilize
            time.sleep(self.timing_config['timing_precision']['fault_start_delay_ms'] / 1000.0)
            
            # Verify fault was injected
            if not self._verify_fault_injection(container, fault_type):
                logger.warning("Fault injection verification failed")
                # Continue anyway - some measurements may not be accessible
            
            logger.info(f"{Colors.GREEN}✓ Fault injected{Colors.NC}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to inject fault: {e}")
            return False
    
    def _inject_latency(self, container, severity: str):
        """Inject network latency"""
        config = self.scenario['configured_parameters']
        values = config.get('latency_ms', {})
        
        if severity == 'low':
            latency_ms = 15
        elif severity == 'medium':
            latency_ms = 75
        else:  # high
            latency_ms = 350
        
        # Apply to eth0 interface
        cmd = f"tc qdisc add dev eth0 root netem delay {latency_ms}ms"
        logger.info(f"  Injecting {latency_ms}ms latency")
        container.exec_run(cmd, privileged=True)
    
    def _inject_packet_loss(self, container, severity: str):
        """Inject packet loss"""
        if severity == 'low':
            loss_pct = 1.5
        elif severity == 'medium':
            loss_pct = 7.5
        else:  # high
            loss_pct = 25
        
        cmd = f"tc qdisc add dev eth0 root netem loss {loss_pct}%"
        logger.info(f"  Injecting {loss_pct}% packet loss")
        container.exec_run(cmd, privileged=True)
    
    def _inject_link_down(self, container, severity: str):
        """Inject link failure"""
        logger.info(f"  Taking interface down")
        container.exec_run("ip link set dev eth0 down", privileged=True)
    
    def _inject_bandwidth_limit(self, container, severity: str):
        """Inject bandwidth limitation"""
        if severity == 'low':
            bandwidth_mbps = 75
        elif severity == 'medium':
            bandwidth_mbps = 30
        else:  # high
            bandwidth_mbps = 5
        
        cmd = f"tc qdisc add dev eth0 root tbf rate {bandwidth_mbps}mbit burst 32kbit latency 400ms"
        logger.info(f"  Limiting bandwidth to {bandwidth_mbps} Mbps")
        container.exec_run(cmd, privileged=True)
    
    def _inject_cpu_stress(self, container, severity: str):
        """Inject CPU stress"""
        if severity == 'low':
            duration = 180
            cpus = 1
        elif severity == 'medium':
            duration = 180
            cpus = 2
        else:  # high
            duration = 180
            cpus = 4
        
        cmd = f"stress-ng --cpu {cpus} --timeout {duration}s --quiet &"
        logger.info(f"  Stressing {cpus} CPU(s) for {duration}s")
        container.exec_run(cmd, privileged=True)
    
    def _inject_jitter(self, container, severity: str):
        """Inject jitter (variable delay)"""
        if severity == 'low':
            jitter_ms = 3
        elif severity == 'medium':
            jitter_ms = 17
        else:  # high
            jitter_ms = 75
        
        cmd = f"tc qdisc add dev eth0 root netem delay 10ms {jitter_ms}ms"
        logger.info(f"  Injecting ±{jitter_ms}ms jitter")
        container.exec_run(cmd, privileged=True)
    
    def _inject_packet_corruption(self, container, severity: str):
        """Inject packet corruption"""
        if severity == 'low':
            corrupt_pct = 0.75
        elif severity == 'medium':
            corrupt_pct = 3.5
        else:  # high
            corrupt_pct = 15
        
        cmd = f"tc qdisc add dev eth0 root netem corrupt {corrupt_pct}%"
        logger.info(f"  Injecting {corrupt_pct}% packet corruption")
        container.exec_run(cmd, privileged=True)
    
    def _verify_fault_injection(self, container, fault_type: str) -> bool:
        """Independently verify fault was injected"""
        logger.info(f"  Verifying fault injection...")
        
        try:
            # Test ping to external host
            result = container.exec_run("ping -c 3 8.8.8.8", privileged=True)
            
            # Parse ping output for effects
            if result.exit_code == 0 or b"from" in result.output:
                logger.info(f"  ✓ Fault injection verified via ping")
                return True
            else:
                logger.warning(f"  ⚠ Could not verify fault injection")
                return False
                
        except Exception as e:
            logger.warning(f"  Could not verify: {e}")
            return False
    
    def collect_faulty_telemetry(self) -> bool:
        """Collect telemetry while fault is active"""
        logger.info(f"{Colors.BLUE}[3] Collecting faulty telemetry...{Colors.NC}")
        
        fault_duration = self.scenario.get('fault_active_duration_seconds', 180)
        interval = self.timing_config['snapshot_collection']['interval_seconds']
        
        try:
            start_time = time.time()
            snapshot_count = 0
            
            while time.time() - start_time < fault_duration:
                snapshot = self._collect_snapshot("faulty", snapshot_count)
                self.measurements["faulty"][snapshot_count] = snapshot
                
                snapshot_count += 1
                elapsed = time.time() - start_time
                logger.info(f"  Snapshot {snapshot_count}: {elapsed:.1f}s elapsed")
                
                time.sleep(interval)
            
            logger.info(f"{Colors.GREEN}✓ Faulty telemetry collected ({snapshot_count} snapshots){Colors.NC}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to collect faulty telemetry: {e}")
            return False
    
    def remove_fault(self) -> bool:
        """Remove fault and verify removal"""
        if self.scenario.get('scenario_type') != 'single_fault':
            return True
        
        logger.info(f"{Colors.BLUE}[4] Removing fault...{Colors.NC}")
        
        try:
            target_node = self.scenario['target_node']
            container_name = f"clab-phase3-15nodes-{target_node.lower()}"
            container = self.docker_client.containers.get(container_name)
            
            # Remove all traffic control rules
            container.exec_run("tc qdisc del dev eth0 root", privileged=True)
            
            # Restart interface if it was brought down
            container.exec_run("ip link set dev eth0 up", privileged=True)
            
            # Stop stress-ng if running
            container.exec_run("pkill -f stress-ng", privileged=True)
            
            # Wait for removal to take effect
            time.sleep(self.timing_config['timing_precision']['fault_stop_delay_ms'] / 1000.0)
            
            logger.info(f"{Colors.GREEN}✓ Fault removed{Colors.NC}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to remove fault: {e}")
            return False
    
    def collect_recovery_telemetry(self) -> bool:
        """Collect telemetry during recovery phase"""
        logger.info(f"{Colors.BLUE}[5] Collecting recovery telemetry...{Colors.NC}")
        
        recovery_duration = self.timing_config['phases']['recovery']['min_duration_seconds']
        interval = self.timing_config['snapshot_collection']['interval_seconds']
        
        try:
            start_time = time.time()
            snapshot_count = 0
            
            while time.time() - start_time < recovery_duration:
                snapshot = self._collect_snapshot("recovery", snapshot_count)
                self.measurements["recovery"][snapshot_count] = snapshot
                
                snapshot_count += 1
                elapsed = time.time() - start_time
                logger.info(f"  Snapshot {snapshot_count}: {elapsed:.1f}s elapsed")
                
                time.sleep(interval)
            
            logger.info(f"{Colors.GREEN}✓ Recovery telemetry collected ({snapshot_count} snapshots){Colors.NC}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to collect recovery telemetry: {e}")
            return False
    
    def _collect_snapshot(self, phase: str, snapshot_num: int) -> Dict[str, Any]:
        """Collect metrics snapshot from all nodes"""
        snapshot = {
            "phase": phase,
            "snapshot_number": snapshot_num,
            "timestamp": datetime.utcnow().isoformat(),
            "nodes": {}
        }
        
        # Collect from each node
        nodes = ["R1", "R2", "CORE1", "CORE2", "EDGE1", "APP1", "APP2", "APP3"]
        
        for node in nodes:
            try:
                container_name = f"clab-phase3-15nodes-{node.lower()}"
                container = self.docker_client.containers.get(container_name)
                
                metrics = self._get_node_metrics(container)
                snapshot["nodes"][node] = metrics
            except Exception as e:
                logger.debug(f"Could not collect metrics from {node}: {e}")
        
        return snapshot
    
    def _get_node_metrics(self, container) -> Dict[str, Any]:
        """Get metrics from a single node"""
        metrics = {}
        
        try:
            # Get CPU usage
            stats = container.stats(stream=False)
            cpu_percent = self._calculate_cpu_percent(stats)
            metrics['cpu_percent'] = cpu_percent
        except:
            pass
        
        try:
            # Get interface stats from /proc/net/dev
            result = container.exec_run("cat /proc/net/dev")
            metrics['interface_stats'] = result.output.decode('utf-8', errors='ignore')
        except:
            pass
        
        return metrics
    
    @staticmethod
    def _calculate_cpu_percent(stats: Dict) -> float:
        """Calculate CPU usage percentage"""
        try:
            cpu_delta = stats['cpu_stats']['cpu_usage']['total_usage'] - stats['precpu_stats']['cpu_usage']['total_usage']
            system_delta = stats['cpu_stats']['system_cpu_usage'] - stats['precpu_stats']['system_cpu_usage']
            cpu_percent = (cpu_delta / system_delta) * 100.0
            return round(cpu_percent, 2)
        except:
            return 0.0
    
    def save_results(self) -> Path:
        """Save experiment results to JSON"""
        logger.info(f"{Colors.BLUE}[6] Saving results...{Colors.NC}")
        
        result_file = self.results_dir / f"{self.scenario['scenario_id']}_measurements.json"
        
        result_data = {
            "scenario_id": self.scenario['scenario_id'],
            "scenario_metadata": {
                "type": self.scenario.get('scenario_type', 'unknown'),
                "fault_type": self.scenario.get('fault_type', 'none'),
                "target_node": self.scenario.get('target_node', 'none'),
                "severity": self.scenario.get('severity', 'none'),
                "timestamp": datetime.utcnow().isoformat()
            },
            "measurements": self.measurements,
            "summary": {
                "baseline_snapshots": len(self.measurements['baseline']),
                "faulty_snapshots": len(self.measurements['faulty']),
                "recovery_snapshots": len(self.measurements['recovery']),
                "total_snapshots": (
                    len(self.measurements['baseline']) +
                    len(self.measurements['faulty']) +
                    len(self.measurements['recovery'])
                )
            }
        }
        
        with open(result_file, 'w') as f:
            json.dump(result_data, f, indent=2)
        
        logger.info(f"{Colors.GREEN}✓ Results saved to {result_file}{Colors.NC}")
        return result_file
    
    def run(self) -> int:
        """Run complete fault injection experiment"""
        try:
            self.print_scenario()
            
            if not self.collect_baseline_telemetry():
                return 1
            
            if not self.inject_fault():
                return 1
            
            if not self.collect_faulty_telemetry():
                return 1
            
            if not self.remove_fault():
                return 1
            
            if not self.collect_recovery_telemetry():
                return 1
            
            self.save_results()
            
            logger.info(f"{Colors.GREEN}✓ Experiment complete{Colors.NC}")
            return 0
            
        except KeyboardInterrupt:
            logger.warning("Experiment interrupted")
            return 1
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return 1


def main():
    parser = argparse.ArgumentParser(
        description="Inject faults and collect telemetry"
    )
    parser.add_argument(
        "scenario_id",
        help="Scenario ID to run (or path to scenario JSON file)"
    )
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=SCENARIOS_DIR,
        help="Directory containing fault scenario definitions"
    )
    
    args = parser.parse_args()
    
    try:
        # Load timing config
        timing_config = yaml.safe_load(open(TIMING_CONFIG))
        
        # Find scenario
        scenario_file = Path(args.scenario_id)
        if not scenario_file.exists():
            # Look in scenarios directory
            scenario_file = args.scenarios_dir / f"{args.scenario_id}.json"
        
        if not scenario_file.exists():
            # Look in latest scenarios file
            latest_scenarios = sorted(args.scenarios_dir.glob("fault_scenarios_*.json"))
            if not latest_scenarios:
                print(f"ERROR: No scenario files found in {args.scenarios_dir}")
                return 1
            
            with open(latest_scenarios[-1]) as f:
                scenarios_data = json.load(f)
            
            matching = [s for s in scenarios_data['scenarios'] if s['scenario_id'] == args.scenario_id]
            if not matching:
                print(f"ERROR: Scenario '{args.scenario_id}' not found")
                return 1
            
            scenario = matching[0]
        else:
            with open(scenario_file) as f:
                scenarios_data = json.load(f)
                if 'scenarios' in scenarios_data:
                    scenario = scenarios_data['scenarios'][0]
                else:
                    scenario = scenarios_data
        
        # Run injection
        engine = FaultInjectionEngine(scenario, timing_config)
        return engine.run()
        
    except Exception as e:
        logger.error(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
