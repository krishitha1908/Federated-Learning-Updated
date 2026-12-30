#!/usr/bin/env python3
"""
Per-Node Z-Score Normalization
Requirement [1.6]: Normalize each node against its own baseline

Different node types have vastly different counter ranges:
- Optical nodes: High throughput, different metrics
- Router/edge nodes: Transit traffic, medium throughput
- Application nodes: Lower throughput, app-specific metrics

Solution: Per-node normalization using baseline phase statistics
- Calculate μ (mean) and σ (std dev) per node during baseline phase
- Apply z-score: normalized = (value - μ) / σ
- Makes anomalies comparable across all domains

Output: Normalized feature set with per-node statistics for reproducibility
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

# Features to normalize (from feature whitelist)
NUMERIC_FEATURES = [
    'interface_rx_bytes',
    'interface_tx_bytes',
    'interface_rx_packets',
    'interface_tx_packets',
    'interface_rx_errors',
    'interface_tx_errors',
    'interface_rx_dropped',
    'interface_tx_dropped',
    'cpu_usage_percent',
    'memory_usage_percent',
    'interface_rx_rate_mbps',
    'interface_tx_rate_mbps',
    'interface_error_rate',
    'packet_retransmission_ratio',
    'ping_rtt_ms',
    'ping_jitter_ms',
    'ping_loss_percent',
    'iperf3_throughput_mbps',
    'iperf3_loss_packets',
    'iperf3_loss_percent',
    'iperf3_rtt_ms'
]


class BaselineStatisticsCalculator:
    """Calculate per-node baseline statistics from baseline phase"""
    
    def __init__(self):
        """Initialize calculator"""
        self.baseline_stats = {}  # {node_id: {feature: {mean, std, min, max, count}}}
    
    def calculate_from_experiments(
        self,
        measurements_dir: Path,
        output_dir: Path
    ) -> Dict[str, Any]:
        """
        Calculate baseline statistics from all experiments
        
        Uses baseline phase only from all measurements files
        """
        logger.info(f"{Colors.BLUE}{'='*80}{Colors.NC}")
        logger.info(f"{Colors.BLUE} CALCULATING BASELINE STATISTICS{Colors.NC}")
        logger.info(f"{Colors.BLUE}{'='*80}{Colors.NC}\n")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all measurement files
        measurement_files = sorted(measurements_dir.glob("*_measurements.json"))
        logger.info(f"Found {len(measurement_files)} measurement files")
        
        # Collect baseline data from all experiments
        baseline_data = {}  # {node: {feature: [values]}}
        
        for meas_file in measurement_files:
            try:
                with open(meas_file) as f:
                    meas_data = json.load(f)
                
                # Extract baseline phase only
                if 'measurements' not in meas_data or 'baseline' not in meas_data['measurements']:
                    continue
                
                baseline_snapshots = meas_data['measurements']['baseline']
                
                # Collect metrics per node
                for snapshot_num, snapshot_data in baseline_snapshots.items():
                    for node, node_metrics in snapshot_data.get('nodes', {}).items():
                        if node not in baseline_data:
                            baseline_data[node] = {feature: [] for feature in NUMERIC_FEATURES}
                        
                        # Extract numeric features
                        for feature in NUMERIC_FEATURES:
                            if feature in node_metrics:
                                try:
                                    value = float(node_metrics[feature])
                                    baseline_data[node][feature].append(value)
                                except (ValueError, TypeError):
                                    pass
            
            except Exception as e:
                logger.warning(f"Error processing {meas_file}: {e}")
        
        # Calculate statistics
        logger.info(f"\nCalculating statistics for {len(baseline_data)} nodes...")
        
        for node in sorted(baseline_data.keys()):
            self.baseline_stats[node] = {}
            
            for feature in NUMERIC_FEATURES:
                values = baseline_data[node][feature]
                
                if len(values) > 0:
                    self.baseline_stats[node][feature] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)),
                        'min': float(np.min(values)),
                        'max': float(np.max(values)),
                        'count': len(values),
                        'valid_samples': len(values)
                    }
                else:
                    self.baseline_stats[node][feature] = {
                        'mean': 0.0,
                        'std': 1.0,  # Default std to 1 to avoid division by zero
                        'min': 0.0,
                        'max': 0.0,
                        'count': 0,
                        'valid_samples': 0
                    }
            
            logger.info(f"  {node}: {len([f for f in NUMERIC_FEATURES if baseline_data[node][f]])} features with data")
        
        # Save baseline statistics
        stats_output = output_dir / "baseline_statistics.json"
        self._save_statistics(stats_output)
        
        return self.baseline_stats
    
    def _save_statistics(self, output_file: Path):
        """Save baseline statistics to JSON"""
        with open(output_file, 'w') as f:
            json.dump({
                'generated_at': datetime.utcnow().isoformat(),
                'description': 'Per-node baseline statistics for z-score normalization',
                'baseline_stats': self.baseline_stats
            }, f, indent=2)
        
        logger.info(f"{Colors.GREEN}✓ Baseline statistics saved to {output_file}{Colors.NC}")


class NodeNormalizer:
    """Normalize node metrics using per-node baseline statistics"""
    
    def __init__(self, baseline_stats: Dict[str, Dict[str, Dict]]):
        """
        Initialize normalizer with baseline statistics
        
        Args:
            baseline_stats: {node: {feature: {mean, std, ...}}}
        """
        self.baseline_stats = baseline_stats
    
    @classmethod
    def from_file(cls, stats_file: Path) -> 'NodeNormalizer':
        """Load normalizer from baseline statistics file"""
        with open(stats_file) as f:
            data = json.load(f)
            return cls(data['baseline_stats'])
    
    def normalize_value(
        self,
        node: str,
        feature: str,
        value: Any
    ) -> Optional[float]:
        """
        Normalize a single value using z-score
        
        Returns normalized value, or None if unable to normalize
        """
        try:
            value = float(value)
        except (ValueError, TypeError):
            return None
        
        if node not in self.baseline_stats:
            logger.debug(f"Node {node} not in baseline statistics")
            return None
        
        if feature not in self.baseline_stats[node]:
            logger.debug(f"Feature {feature} not in baseline for {node}")
            return None
        
        stats = self.baseline_stats[node][feature]
        
        # Avoid division by zero
        std = stats.get('std', 1.0)
        if std == 0:
            std = 1.0
        
        mean = stats.get('mean', 0.0)
        normalized = (value - mean) / std
        
        return float(normalized)
    
    def normalize_snapshot(
        self,
        node: str,
        node_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Normalize all metrics in a node snapshot
        
        Returns:
            {feature: normalized_value}
        """
        normalized = {}
        
        for feature in NUMERIC_FEATURES:
            if feature in node_metrics:
                normalized_value = self.normalize_value(node, feature, node_metrics[feature])
                if normalized_value is not None:
                    normalized[feature] = normalized_value
        
        return normalized
    
    def normalize_experiment(
        self,
        measurements: Dict[str, Dict],
        labeled_data: Dict[str, Any],
        output_file: Path
    ) -> Dict[str, Any]:
        """
        Normalize complete experiment measurements
        
        Args:
            measurements: {phase: {snapshot_num: snapshot_data}}
            labeled_data: Labeled data with node labels
            output_file: Output file path
        
        Returns:
            Normalized dataset with features and labels
        """
        logger.info(f"Normalizing experiment...")
        
        normalized_snapshots = []
        feature_coverage = {feature: 0 for feature in NUMERIC_FEATURES}
        
        # Process each labeled snapshot
        for labeled_snapshot in labeled_data['snapshots']:
            phase = labeled_snapshot['phase']
            snapshot_num = labeled_snapshot['snapshot_number']
            
            normalized_snapshot = {
                'phase': phase,
                'snapshot_number': snapshot_num,
                'timestamp': labeled_snapshot['timestamp'],
                'node_data': {}
            }
            
            # Normalize each node
            for node, label_info in labeled_snapshot['node_labels'].items():
                # Get original metrics
                if phase not in measurements or snapshot_num not in measurements[phase]:
                    continue
                
                snapshot_data = measurements[phase][snapshot_num]
                if node not in snapshot_data.get('nodes', {}):
                    continue
                
                node_metrics = snapshot_data['nodes'][node]
                
                # Normalize
                normalized_metrics = self.normalize_snapshot(node, node_metrics)
                
                # Track coverage
                for feature in normalized_metrics:
                    feature_coverage[feature] += 1
                
                # Add label
                normalized_snapshot['node_data'][node] = {
                    'features': normalized_metrics,
                    'label': label_info['label'],
                    'label_type': label_info['label_type']
                }
            
            normalized_snapshots.append(normalized_snapshot)
        
        # Create output
        normalized_output = {
            'scenario_id': labeled_data['scenario_id'],
            'scenario_metadata': labeled_data['scenario_metadata'],
            'normalized_snapshots': normalized_snapshots,
            'feature_coverage': feature_coverage,
            'normalization_method': 'per-node z-score',
            'created_at': datetime.utcnow().isoformat()
        }
        
        # Save
        with open(output_file, 'w') as f:
            json.dump(normalized_output, f, indent=2)
        
        logger.info(f"  ✓ Normalized snapshot saved")
        return normalized_output


class BatchNormalizer:
    """Normalize multiple experiments in batch"""
    
    def __init__(self, baseline_stats: Dict[str, Dict[str, Dict]]):
        """Initialize batch normalizer"""
        self.normalizer = NodeNormalizer(baseline_stats)
    
    def normalize_experiments(
        self,
        measurements_dir: Path,
        labeled_dir: Path,
        output_dir: Path
    ) -> List[Path]:
        """
        Normalize all experiments
        
        Args:
            measurements_dir: Directory with measurement files
            labeled_dir: Directory with labeled datasets
            output_dir: Output directory for normalized datasets
        """
        logger.info(f"{Colors.BLUE}{'='*80}{Colors.NC}")
        logger.info(f"{Colors.BLUE} BATCH NORMALIZATION{Colors.NC}")
        logger.info(f"{Colors.BLUE}{'='*80}{Colors.NC}\n")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all labeled files
        labeled_files = sorted(labeled_dir.glob("*_labeled.json"))
        logger.info(f"Found {len(labeled_files)} labeled files\n")
        
        output_files = []
        
        for i, labeled_file in enumerate(labeled_files, 1):
            try:
                # Load labeled data
                with open(labeled_file) as f:
                    labeled_data = json.load(f)
                
                scenario_id = labeled_data['scenario_id']
                
                # Find corresponding measurement file
                meas_file = measurements_dir / f"{scenario_id}_measurements.json"
                if not meas_file.exists():
                    logger.warning(f"Measurement file not found for {scenario_id}")
                    continue
                
                with open(meas_file) as f:
                    measurements = json.load(f)['measurements']
                
                logger.info(f"[{i}/{len(labeled_files)}] Normalizing {scenario_id}...")
                
                # Normalize
                output_file = output_dir / f"{scenario_id}_normalized.json"
                self.normalizer.normalize_experiment(measurements, labeled_data, output_file)
                
                output_files.append(output_file)
                
            except Exception as e:
                logger.error(f"Error normalizing {labeled_file}: {e}")
        
        logger.info(f"\n{Colors.GREEN}{'='*80}{Colors.NC}")
        logger.info(f"{Colors.GREEN} NORMALIZATION COMPLETE{Colors.NC}")
        logger.info(f"{Colors.GREEN}{'='*80}{Colors.NC}")
        logger.info(f"\nNormalized {len(output_files)} experiments")
        
        return output_files


def main():
    parser = argparse.ArgumentParser(
        description="Normalize experiments using per-node z-score normalization"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command')
    
    # Calculate baseline statistics
    calc_parser = subparsers.add_parser('calculate', help='Calculate baseline statistics')
    calc_parser.add_argument(
        '--measurements-dir',
        type=Path,
        default=Path('experiments/results'),
        help='Directory with measurement files'
    )
    calc_parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('experiments/normalization'),
        help='Output directory'
    )
    
    # Normalize experiments
    norm_parser = subparsers.add_parser('normalize', help='Normalize experiments')
    norm_parser.add_argument(
        '--baseline-stats',
        type=Path,
        default=Path('experiments/normalization/baseline_statistics.json'),
        help='Path to baseline statistics file'
    )
    norm_parser.add_argument(
        '--measurements-dir',
        type=Path,
        default=Path('experiments/results'),
        help='Directory with measurement files'
    )
    norm_parser.add_argument(
        '--labeled-dir',
        type=Path,
        default=Path('experiments/labeled'),
        help='Directory with labeled datasets'
    )
    norm_parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('experiments/normalized'),
        help='Output directory for normalized datasets'
    )
    
    args = parser.parse_args()
    
    try:
        if args.command == 'calculate':
            calculator = BaselineStatisticsCalculator()
            calculator.calculate_from_experiments(args.measurements_dir, args.output_dir)
            return 0
        
        elif args.command == 'normalize':
            # Load baseline statistics
            if not args.baseline_stats.exists():
                logger.error(f"Baseline statistics file not found: {args.baseline_stats}")
                logger.info("Run 'calculate' command first")
                return 1
            
            normalizer = NodeNormalizer.from_file(args.baseline_stats)
            batch = BatchNormalizer(normalizer.baseline_stats)
            batch.normalize_experiments(args.measurements_dir, args.labeled_dir, args.output_dir)
            return 0
        
        else:
            parser.print_help()
            return 1
        
    except Exception as e:
        logger.error(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
