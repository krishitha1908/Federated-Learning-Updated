#!/usr/bin/env python3
"""
Node-Level Labeling with Three Classes
Requirement [1.2]: Correct node-level labels with 50% fault interval rule

Labeling Rules:
- Root: Node where fault was injected AND ≥50% of snapshot overlaps with fault interval
- Symptomatic: Downstream nodes affected by root fault (detected via anomaly propagation)
- Normal: All other nodes/snapshots

Output: Three-class labels {Normal (0), Symptomatic (1), Root (2)}

Important: Labels are NOT added to ML feature set, only used for training targets.
"""

import json
import yaml
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
import logging
import argparse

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
    CYAN = '\033[0;36m'
    NC = '\033[0m'

LABEL_CLASSES = {
    'Normal': 0,
    'Symptomatic': 1,
    'Root': 2
}

LABEL_NAMES = {v: k for k, v in LABEL_CLASSES.items()}

# Network topology for symptomatic node detection
NETWORK_TOPOLOGY = {
    "optical_layer": {
        "nodes": ["R1", "R2", "R3", "R4", "R5"],
        "parent": None,
        "children": ["CORE1", "CORE2"]
    },
    "router_layer": {
        "nodes": ["CORE1", "CORE2"],
        "parent": ["R1", "R2", "R3", "R4", "R5"],
        "children": ["EDGE1", "EDGE2"]
    },
    "edge_layer": {
        "nodes": ["EDGE1", "EDGE2"],
        "parent": ["CORE1", "CORE2"],
        "children": ["APP1", "APP2", "APP3", "APP4", "APP5"]
    },
    "app_layer": {
        "nodes": ["APP1", "APP2", "APP3", "APP4", "APP5"],
        "parent": ["EDGE1", "EDGE2"],
        "children": None
    }
}


class LabelingEngine:
    """Generates node-level labels for each snapshot"""
    
    def __init__(self, timing_config: Dict[str, Any]):
        """Initialize labeling engine with timing configuration"""
        self.timing_config = timing_config
        self.snapshot_interval = timing_config['snapshot_collection']['interval_seconds']
        self.baseline_duration = timing_config['phases']['baseline']['duration_seconds']
        self.min_overlap_ratio = 0.5  # 50% rule
        
        # Build reverse topology (node -> parents/children)
        self.node_topology = self._build_node_topology()
    
    @staticmethod
    def _build_node_topology() -> Dict[str, Dict[str, List[str]]]:
        """Build reverse topology mapping nodes to their upstream/downstream neighbors"""
        topology = {}
        
        for layer, layer_info in NETWORK_TOPOLOGY.items():
            for node in layer_info.get('nodes', []):
                topology[node] = {
                    'upstream': layer_info.get('parent', []),
                    'downstream': layer_info.get('children', [])
                }
        
        return topology
    
    def label_experiment(
        self,
        measurements: Dict[str, Dict],
        scenario: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Label all nodes in all snapshots for an experiment
        
        Args:
            measurements: {phase: {snapshot_num: snapshot_data}}
            scenario: Scenario metadata with fault info
        
        Returns:
            Labeled dataset with per-node, per-snapshot labels
        """
        logger.info(f"{Colors.BLUE}Labeling experiment: {scenario['scenario_id']}{Colors.NC}")
        
        # Extract fault information
        fault_window = self._extract_fault_window(scenario)
        target_node = scenario.get('target_node', 'none')
        
        labeled_data = {
            "scenario_id": scenario['scenario_id'],
            "scenario_metadata": {
                "type": scenario.get('scenario_type', 'unknown'),
                "fault_type": scenario.get('fault_type', 'none'),
                "target_node": target_node,
                "severity": scenario.get('severity', 'none'),
            },
            "fault_window": fault_window,
            "snapshots": []
        }
        
        # Label each snapshot
        all_nodes = self._get_all_nodes()
        label_counts = {node: {'Root': 0, 'Symptomatic': 0, 'Normal': 0} for node in all_nodes}
        
        # Process baseline, faulty, recovery phases
        for phase in ['baseline', 'faulty', 'recovery']:
            if phase not in measurements:
                continue
            
            snapshots_in_phase = measurements[phase]
            
            for snapshot_num, snapshot_data in snapshots_in_phase.items():
                snapshot_time = self._calculate_snapshot_time(phase, snapshot_num)
                
                labeled_snapshot = {
                    "phase": phase,
                    "snapshot_number": snapshot_num,
                    "timestamp": snapshot_data.get('timestamp', ''),
                    "snapshot_time_seconds": snapshot_time,
                    "node_labels": {}
                }
                
                # Label each node
                for node in snapshot_data.get('nodes', {}).keys():
                    label, label_type = self._label_node(
                        node=node,
                        snapshot_time=snapshot_time,
                        fault_window=fault_window,
                        target_node=target_node,
                        measurements=measurements,
                        snapshot_num=snapshot_num,
                        phase=phase
                    )
                    
                    labeled_snapshot['node_labels'][node] = {
                        'label': label,
                        'label_type': label_type,
                        'label_name': LABEL_NAMES[label]
                    }
                    
                    label_counts[node][LABEL_NAMES[label]] += 1
                
                labeled_data['snapshots'].append(labeled_snapshot)
        
        # Validate label distribution
        labeled_data['label_distribution'] = label_counts
        self._validate_label_distribution(label_counts, scenario)
        
        return labeled_data
    
    def _extract_fault_window(self, scenario: Dict[str, Any]) -> Dict[str, Any]:
        """Extract fault window timing information"""
        if scenario.get('scenario_type') != 'single_fault':
            return {
                "fault_active": False,
                "fault_start_time_seconds": None,
                "fault_end_time_seconds": None,
                "total_fault_duration_seconds": 0
            }
        
        # Fault starts after baseline phase
        fault_start = self.baseline_duration
        fault_duration = scenario.get('fault_active_duration_seconds', 180)
        fault_end = fault_start + fault_duration
        
        return {
            "fault_active": True,
            "fault_start_time_seconds": fault_start,
            "fault_end_time_seconds": fault_end,
            "total_fault_duration_seconds": fault_duration,
            "overlap_ratio_threshold": self.min_overlap_ratio
        }
    
    def _calculate_snapshot_time(self, phase: str, snapshot_num: int) -> float:
        """Calculate absolute time (in seconds) for a snapshot"""
        interval = self.snapshot_interval
        
        if phase == 'baseline':
            return snapshot_num * interval
        
        elif phase == 'faulty':
            baseline_end = self.baseline_duration
            return baseline_end + (snapshot_num * interval)
        
        elif phase == 'recovery':
            baseline_end = self.baseline_duration
            faulty_end = baseline_end + self.timing_config['phases']['fault_active']['min_duration_seconds']
            return faulty_end + (snapshot_num * interval)
        
        return 0
    
    def _label_node(
        self,
        node: str,
        snapshot_time: float,
        fault_window: Dict[str, Any],
        target_node: str,
        measurements: Dict,
        snapshot_num: int,
        phase: str
    ) -> Tuple[int, str]:
        """
        Label a single node for a single snapshot
        
        Returns: (label_id, label_name)
            0: Normal
            1: Symptomatic
            2: Root
        """
        
        # If no fault, all nodes are Normal
        if not fault_window['fault_active']:
            return LABEL_CLASSES['Normal'], 'Normal'
        
        # Check if node is root (target node)
        if node == target_node:
            # Root if ≥50% overlap with fault window
            overlap_ratio = self._calculate_overlap_ratio(
                snapshot_time=snapshot_time,
                interval=self.snapshot_interval,
                fault_start=fault_window['fault_start_time_seconds'],
                fault_end=fault_window['fault_end_time_seconds']
            )
            
            if overlap_ratio >= self.min_overlap_ratio:
                return LABEL_CLASSES['Root'], 'Root'
            else:
                return LABEL_CLASSES['Normal'], 'Normal'
        
        # Check if node is symptomatic (downstream of root)
        if self._is_downstream(node, target_node):
            # Symptomatic if anomaly detected during fault window
            if self._has_anomaly_in_window(
                node=node,
                measurements=measurements,
                snapshot_num=snapshot_num,
                phase=phase,
                fault_window=fault_window,
                snapshot_time=snapshot_time
            ):
                return LABEL_CLASSES['Symptomatic'], 'Symptomatic'
        
        # Otherwise Normal
        return LABEL_CLASSES['Normal'], 'Normal'
    
    def _calculate_overlap_ratio(
        self,
        snapshot_time: float,
        interval: float,
        fault_start: float,
        fault_end: float
    ) -> float:
        """
        Calculate what fraction of a snapshot overlaps with fault window
        
        Snapshot spans [snapshot_time, snapshot_time + interval]
        Fault window spans [fault_start, fault_end]
        """
        snapshot_start = snapshot_time
        snapshot_end = snapshot_time + interval
        
        # Calculate overlap
        overlap_start = max(snapshot_start, fault_start)
        overlap_end = min(snapshot_end, fault_end)
        
        if overlap_end <= overlap_start:
            return 0.0
        
        overlap_duration = overlap_end - overlap_start
        snapshot_duration = interval
        
        return overlap_duration / snapshot_duration
    
    def _is_downstream(self, node: str, root: str) -> bool:
        """Check if node is downstream (affected) from root"""
        if node == root:
            return False
        
        # Find root layer
        root_layer = self._find_node_layer(root)
        node_layer = self._find_node_layer(node)
        
        if root_layer is None or node_layer is None:
            return False
        
        # Get layer hierarchy
        layers = ['optical_layer', 'router_layer', 'edge_layer', 'app_layer']
        root_idx = layers.index(root_layer)
        node_idx = layers.index(node_layer)
        
        # Downstream = lower in hierarchy (higher index)
        return node_idx > root_idx
    
    def _find_node_layer(self, node: str) -> Optional[str]:
        """Find which layer a node belongs to"""
        for layer, layer_info in NETWORK_TOPOLOGY.items():
            if node in layer_info.get('nodes', []):
                return layer
        return None
    
    def _has_anomaly_in_window(
        self,
        node: str,
        measurements: Dict,
        snapshot_num: int,
        phase: str,
        fault_window: Dict,
        snapshot_time: float
    ) -> bool:
        """Check if node has anomaly during fault window"""
        
        # Anomaly exists if snapshot overlaps with fault window
        overlap_ratio = self._calculate_overlap_ratio(
            snapshot_time=snapshot_time,
            interval=self.snapshot_interval,
            fault_start=fault_window['fault_start_time_seconds'],
            fault_end=fault_window['fault_end_time_seconds']
        )
        
        # Consider it anomalous if any overlap with fault window
        return overlap_ratio > 0.0
    
    def _get_all_nodes(self) -> List[str]:
        """Get list of all nodes in network"""
        all_nodes = []
        for layer_info in NETWORK_TOPOLOGY.values():
            all_nodes.extend(layer_info.get('nodes', []))
        return all_nodes
    
    def _validate_label_distribution(
        self,
        label_counts: Dict[str, Dict[str, int]],
        scenario: Dict[str, Any]
    ):
        """Validate label distribution and warn about issues"""
        logger.info(f"\n{Colors.CYAN}Label Distribution for {scenario['scenario_id']}:{Colors.NC}")
        
        for node, counts in sorted(label_counts.items()):
            total = sum(counts.values())
            root_count = counts.get('Root', 0)
            symptomatic_count = counts.get('Symptomatic', 0)
            normal_count = counts.get('Normal', 0)
            
            if scenario.get('scenario_type') == 'single_fault':
                if node == scenario.get('target_node'):
                    # Root node should have positive labels
                    if root_count == 0:
                        logger.warning(
                            f"{Colors.YELLOW}  ⚠ {node}: No Root labels (expected for target). "
                            f"Root={root_count}, Symp={symptomatic_count}, Normal={normal_count}{Colors.NC}"
                        )
                    else:
                        logger.info(
                            f"  {node}: Root={root_count}, Symptomatic={symptomatic_count}, Normal={normal_count}"
                        )
                elif self._is_downstream(node, scenario.get('target_node')):
                    # Downstream nodes should have some symptomatic labels
                    if symptomatic_count > 0:
                        logger.info(
                            f"  {node}: Root={root_count}, Symptomatic={symptomatic_count}, Normal={normal_count}"
                        )
                else:
                    # Unrelated nodes should be mostly normal
                    if normal_count == total:
                        logger.debug(
                            f"  {node}: All Normal (unaffected)"
                        )
            else:
                # Normal-only scenario
                if normal_count == total:
                    logger.debug(f"  {node}: All Normal (normal-only scenario)")
                else:
                    logger.warning(
                        f"{Colors.YELLOW}  ⚠ {node}: Non-normal labels in normal-only scenario!{Colors.NC}"
                    )
    
    def save_labeled_data(self, labeled_data: Dict[str, Any], output_dir: Path) -> Path:
        """Save labeled dataset to JSON"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / f"{labeled_data['scenario_id']}_labeled.json"
        
        with open(output_file, 'w') as f:
            json.dump(labeled_data, f, indent=2)
        
        logger.info(f"{Colors.GREEN}✓ Labeled data saved to {output_file}{Colors.NC}")
        return output_file


class BatchLabeler:
    """Labels multiple experiments in batch"""
    
    def __init__(self, timing_config: Dict[str, Any], output_dir: Path):
        """Initialize batch labeler"""
        self.engine = LabelingEngine(timing_config)
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.all_labeled_data = []
    
    def label_experiments(self, results_dir: Path, scenarios_file: Path = None) -> List[Path]:
        """
        Label all experiments in results directory
        
        Args:
            results_dir: Directory containing experiment results
            scenarios_file: Optional path to scenarios JSON for context
        
        Returns:
            List of output file paths
        """
        logger.info(f"{Colors.BLUE}{'='*80}{Colors.NC}")
        logger.info(f"{Colors.BLUE} BATCH LABELING{Colors.NC}")
        logger.info(f"{Colors.BLUE}{'='*80}{Colors.NC}")
        
        output_files = []
        
        # Find all measurement files
        measurement_files = sorted(results_dir.glob("*_measurements.json"))
        logger.info(f"\nFound {len(measurement_files)} measurement files")
        
        # Load scenarios if provided
        scenarios_map = {}
        if scenarios_file and scenarios_file.exists():
            with open(scenarios_file) as f:
                scenarios_data = json.load(f)
                scenarios_map = {s['scenario_id']: s for s in scenarios_data.get('scenarios', [])}
        
        # Label each experiment
        for i, meas_file in enumerate(measurement_files, 1):
            try:
                with open(meas_file) as f:
                    measurements_data = json.load(f)
                
                scenario_id = measurements_data['scenario_id']
                scenario = scenarios_map.get(scenario_id, measurements_data.get('scenario_metadata', {}))
                
                logger.info(f"\n[{i}/{len(measurement_files)}] Processing {scenario_id}...")
                
                labeled = self.engine.label_experiment(
                    measurements=measurements_data['measurements'],
                    scenario=scenario
                )
                
                output_file = self.engine.save_labeled_data(labeled, self.output_dir)
                output_files.append(output_file)
                self.all_labeled_data.append(labeled)
                
            except Exception as e:
                logger.error(f"Error labeling {meas_file}: {e}")
        
        # Save aggregate statistics
        self._save_aggregate_statistics(output_files)
        
        return output_files
    
    def _save_aggregate_statistics(self, output_files: List[Path]):
        """Save aggregate label statistics"""
        stats_file = self.output_dir / "label_statistics.json"
        
        total_snapshots = 0
        total_labeled_nodes = 0
        label_distribution = {'Normal': 0, 'Symptomatic': 0, 'Root': 0}
        
        for labeled_data in self.all_labeled_data:
            for snapshot in labeled_data['snapshots']:
                total_snapshots += 1
                for node, label_info in snapshot['node_labels'].items():
                    total_labeled_nodes += 1
                    label_name = label_info['label_name']
                    label_distribution[label_name] += 1
        
        stats = {
            "total_experiments": len(self.all_labeled_data),
            "total_snapshots": total_snapshots,
            "total_labeled_nodes": total_labeled_nodes,
            "label_distribution": label_distribution,
            "label_distribution_percent": {
                k: (v / total_labeled_nodes * 100) if total_labeled_nodes > 0 else 0
                for k, v in label_distribution.items()
            }
        }
        
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"\n{Colors.GREEN}{'='*80}{Colors.NC}")
        logger.info(f"{Colors.GREEN} LABELING COMPLETE{Colors.NC}")
        logger.info(f"{Colors.GREEN}{'='*80}{Colors.NC}")
        logger.info(f"\nStatistics saved to {stats_file}")
        logger.info(f"\nLabel Distribution:")
        logger.info(f"  Normal: {label_distribution['Normal']} ({stats['label_distribution_percent']['Normal']:.1f}%)")
        logger.info(f"  Symptomatic: {label_distribution['Symptomatic']} ({stats['label_distribution_percent']['Symptomatic']:.1f}%)")
        logger.info(f"  Root: {label_distribution['Root']} ({stats['label_distribution_percent']['Root']:.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Label experiments with three-class labels (Normal/Symptomatic/Root)"
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("experiments/results"),
        help="Directory containing experiment measurement files"
    )
    parser.add_argument(
        "--scenarios-file",
        type=Path,
        help="Path to scenarios JSON for context"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/labeled"),
        help="Output directory for labeled datasets"
    )
    parser.add_argument(
        "--timing-config",
        type=Path,
        default=Path("config/experiment_timing.yaml"),
        help="Path to timing configuration"
    )
    
    args = parser.parse_args()
    
    try:
        # Load timing config
        with open(args.timing_config) as f:
            timing_config = yaml.safe_load(f)
        
        # Batch label experiments
        labeler = BatchLabeler(timing_config, args.output_dir)
        output_files = labeler.label_experiments(args.results_dir, args.scenarios_file)
        
        logger.info(f"\n{Colors.GREEN}Labeled {len(output_files)} experiments{Colors.NC}")
        return 0
        
    except Exception as e:
        logger.error(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
