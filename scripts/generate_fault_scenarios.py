#!/usr/bin/env python3
"""
Generate systematic fault scenarios from configuration
Implements mentor feedback requirement [1.3]: Design fault scenarios systematically

Generates:
- 5 fault types × 8 targets × 3 severities × 3 reps = 360 single-fault scenarios
- 20 compound-fault scenarios
- 20 normal-only scenarios
Total: ~400 scenarios

Each scenario includes:
- Scenario ID (e.g., FAULT_LAT_R1_LOW_001)
- Fault type, target node, severity, repetition
- Expected fault duration
- Timing metadata (baseline, fault window, recovery)
- Scenario metadata (for reference only, NOT for ML features)
"""

import json
import yaml
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any
import argparse

# Configuration file paths
CONFIG_DIR = Path(__file__).parent.parent / "config"
TIMING_CONFIG = CONFIG_DIR / "experiment_timing.yaml"
FAULT_SCENARIOS_CONFIG = CONFIG_DIR / "fault_scenarios.yaml"

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "scenarios"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class ScenarioGenerator:
    """Generate systematic fault scenarios from YAML configuration"""
    
    def __init__(self, timing_config_path: Path, fault_config_path: Path):
        """Initialize with configuration files"""
        self.timing_config = self._load_yaml(timing_config_path)
        self.fault_config = self._load_yaml(fault_config_path)
        self.scenarios = []
        
    @staticmethod
    def _load_yaml(filepath: Path) -> Dict:
        """Load YAML configuration file"""
        try:
            with open(filepath, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML {filepath}: {e}")
    
    def generate_all_scenarios(self) -> List[Dict[str, Any]]:
        """Generate all scenario combinations"""
        print("=" * 80)
        print(" FAULT SCENARIO GENERATOR")
        print("=" * 80)
        print()
        
        # Generate single-fault scenarios
        self._generate_single_fault_scenarios()
        
        # Generate compound-fault scenarios
        self._generate_compound_fault_scenarios()
        
        # Generate normal-only scenarios
        self._generate_normal_only_scenarios()
        
        return self.scenarios
    
    def _generate_single_fault_scenarios(self):
        """Generate systematic single-fault scenarios"""
        print("1. Generating single-fault scenarios...")
        
        fault_types = self.fault_config['fault_types'].keys()
        primary_targets = self.fault_config['primary_targets']
        severities = self.fault_config['severities']
        repetitions = self.fault_config['repetitions']
        
        scenario_id = 1
        count = 0
        
        for fault_type in fault_types:
            fault_config = self.fault_config['fault_types'][fault_type]
            
            for target in primary_targets:
                for severity in severities:
                    for rep in range(1, repetitions + 1):
                        # Create scenario ID
                        fault_abbr = fault_type[:3].upper()
                        severity_abbr = severity[0].upper()
                        scenario_name = f"FAULT_{fault_abbr}_{target}_{severity_abbr}_{rep:03d}"
                        
                        # Get severity parameters
                        severity_config = fault_config['severities'].get(severity, {})
                        
                        # Create scenario
                        scenario = self._create_scenario(
                            scenario_name,
                            fault_type,
                            target,
                            severity,
                            severity_config,
                            fault_config,
                            scenario_id
                        )
                        
                        self.scenarios.append(scenario)
                        scenario_id += 1
                        count += 1
        
        expected_count = len(list(fault_types)) * len(primary_targets) * len(severities) * repetitions
        print(f"   Generated {count} single-fault scenarios (expected: {expected_count})")
        print(f"   Fault types: {len(list(fault_types))}")
        print(f"   Primary targets: {len(primary_targets)}")
        print(f"   Severities: {len(severities)}")
        print(f"   Repetitions per config: {repetitions}")
    
    def _generate_compound_fault_scenarios(self):
        """Generate compound-fault scenarios"""
        print("\n2. Generating compound-fault scenarios...")
        
        compound_config = self.fault_config['compound_faults']
        count = compound_config['count']
        
        examples = compound_config['examples']
        
        # For now, create placeholder compound scenarios
        for i in range(1, count + 1):
            example = examples[i % len(examples)]
            scenario_name = f"COMPOUND_{i:02d}"
            
            scenario = {
                "scenario_id": scenario_name,
                "scenario_type": "compound_fault",
                "scenario_number": i,
                "total_compound_scenarios": count,
                
                # Fault combination details
                "combination": example['combination'],
                "targets": example['targets'],
                "description": example['description'],
                
                # Timing (from timing config)
                "baseline_duration_seconds": self.timing_config['phases']['baseline']['duration_seconds'],
                "fault_duration_seconds": self.timing_config['phases']['fault_active']['min_duration_seconds'],
                "recovery_duration_seconds": self.timing_config['phases']['recovery']['min_duration_seconds'],
                "total_duration_seconds": (
                    self.timing_config['phases']['baseline']['duration_seconds'] +
                    self.timing_config['phases']['fault_active']['min_duration_seconds'] +
                    self.timing_config['phases']['recovery']['min_duration_seconds']
                ),
                
                # Snapshot collection
                "snapshot_interval_seconds": self.timing_config['snapshot_collection']['interval_seconds'],
                "expected_total_snapshots": self.timing_config['snapshot_collection']['expected_snapshots_per_experiment'],
                "expected_faulty_snapshots": self.timing_config['snapshot_collection']['expected_faulty_snapshots'],
                
                # Metadata flags
                "created_at": datetime.utcnow().isoformat(),
                "note": "Compound fault: not to be used as ML feature"
            }
            
            self.scenarios.append(scenario)
        
        print(f"   Generated {count} compound-fault scenarios")
    
    def _generate_normal_only_scenarios(self):
        """Generate normal-only baseline scenarios"""
        print("\n3. Generating normal-only (baseline) scenarios...")
        
        normal_config = self.fault_config['normal_scenarios']
        count = normal_config['count']
        
        for i in range(1, count + 1):
            scenario_name = f"NORMAL_{i:02d}"
            
            scenario = {
                "scenario_id": scenario_name,
                "scenario_type": "normal_only",
                "scenario_number": i,
                "total_normal_scenarios": count,
                
                # Fault: none
                "fault_type": "none",
                "target_node": "none",
                "severity": "none",
                "description": "Baseline operation - no faults injected",
                
                # Timing
                "baseline_duration_seconds": self.timing_config['phases']['baseline']['duration_seconds'],
                "fault_duration_seconds": 0,  # No fault
                "recovery_duration_seconds": self.timing_config['phases']['recovery']['min_duration_seconds'],
                "total_duration_seconds": (
                    self.timing_config['phases']['baseline']['duration_seconds'] +
                    self.timing_config['phases']['recovery']['min_duration_seconds']
                ),
                
                # Snapshot collection
                "snapshot_interval_seconds": self.timing_config['snapshot_collection']['interval_seconds'],
                "expected_total_snapshots": self.timing_config['snapshot_collection']['expected_snapshots_per_experiment'],
                
                # Metadata flags
                "created_at": datetime.utcnow().isoformat(),
                "note": "Normal-only scenario: for sanity checks and baseline training"
            }
            
            self.scenarios.append(scenario)
        
        print(f"   Generated {count} normal-only scenarios")
    
    def _create_scenario(
        self,
        scenario_name: str,
        fault_type: str,
        target: str,
        severity: str,
        severity_config: Dict,
        fault_config: Dict,
        scenario_id: int
    ) -> Dict[str, Any]:
        """Create a single fault scenario dictionary"""
        
        # Determine fault duration (3-5 minutes)
        fault_duration = self.timing_config['phases']['fault_active']['min_duration_seconds']
        
        scenario = {
            # Identification
            "scenario_id": scenario_name,
            "scenario_number": scenario_id,
            "scenario_type": "single_fault",
            
            # Fault details
            "fault_type": fault_type,
            "target_node": target,
            "severity": severity,
            "severity_level": severity,  # For clarity
            
            # Fault parameters (configured values - NOT for ML features)
            "configured_parameters": self._extract_severity_params(severity_config),
            "implementation_method": fault_config.get('implementation', 'unknown'),
            "detection_method": fault_config.get('detection_method', 'unknown'),
            
            # Timing phases
            "baseline_duration_seconds": self.timing_config['phases']['baseline']['duration_seconds'],
            "fault_active_duration_seconds": fault_duration,
            "recovery_duration_seconds": self.timing_config['phases']['recovery']['min_duration_seconds'],
            "total_duration_seconds": (
                self.timing_config['phases']['baseline']['duration_seconds'] +
                fault_duration +
                self.timing_config['phases']['recovery']['min_duration_seconds']
            ),
            
            # Snapshot collection metadata
            "snapshot_interval_seconds": self.timing_config['snapshot_collection']['interval_seconds'],
            "expected_total_snapshots": self.timing_config['snapshot_collection']['expected_snapshots_per_experiment'],
            "expected_faulty_snapshots": self.timing_config['snapshot_collection']['expected_faulty_snapshots'],
            
            # Timeline (for reference only)
            "fault_start_time_seconds": self.timing_config['phases']['baseline']['duration_seconds'],
            "fault_end_time_seconds": (
                self.timing_config['phases']['baseline']['duration_seconds'] +
                fault_duration
            ),
            
            # Metadata and tracking
            "created_at": datetime.utcnow().isoformat(),
            "created_from": "generate_fault_scenarios.py",
            
            # Important: Flags indicating this is NOT for ML features
            "METADATA_WARNING": "This scenario metadata is for reference only. Do NOT use scenario_id, timing metadata, or configured parameters as ML features.",
            "metadata_allowed_for_ml": False,
        }
        
        return scenario
    
    @staticmethod
    def _extract_severity_params(severity_config: Dict) -> Dict[str, Any]:
        """Extract parameters from severity config"""
        params = {}
        for key, value in severity_config.items():
            if key not in ['description']:
                params[key] = value
        return params
    
    def save_scenarios(self, output_path: Path = None):
        """Save scenarios to JSON file"""
        if output_path is None:
            output_path = OUTPUT_DIR / f"fault_scenarios_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(output_path, 'w') as f:
            json.dump({
                "metadata": {
                    "total_scenarios": len(self.scenarios),
                    "generated_at": datetime.utcnow().isoformat(),
                    "version": "1.0",
                    "description": "Systematic fault scenarios from mentor feedback [1.3]"
                },
                "scenarios": self.scenarios
            }, f, indent=2)
        
        return output_path
    
    def print_summary(self):
        """Print summary statistics"""
        print("\n" + "=" * 80)
        print(" SCENARIO GENERATION SUMMARY")
        print("=" * 80)
        
        total = len(self.scenarios)
        single_fault = len([s for s in self.scenarios if s['scenario_type'] == 'single_fault'])
        compound_fault = len([s for s in self.scenarios if s['scenario_type'] == 'compound_fault'])
        normal_only = len([s for s in self.scenarios if s['scenario_type'] == 'normal_only'])
        
        print(f"\nTotal scenarios generated: {total}")
        print(f"  - Single-fault scenarios: {single_fault}")
        print(f"  - Compound-fault scenarios: {compound_fault}")
        print(f"  - Normal-only scenarios: {normal_only}")
        
        # Summary by fault type
        fault_types = {}
        for scenario in self.scenarios:
            if scenario['scenario_type'] == 'single_fault':
                ft = scenario['fault_type']
                fault_types[ft] = fault_types.get(ft, 0) + 1
        
        if fault_types:
            print(f"\nScenarios by fault type:")
            for ft, count in sorted(fault_types.items()):
                print(f"  - {ft}: {count}")
        
        # Summary by target
        targets = {}
        for scenario in self.scenarios:
            if scenario['scenario_type'] == 'single_fault':
                target = scenario['target_node']
                targets[target] = targets.get(target, 0) + 1
        
        if targets:
            print(f"\nScenarios by target node:")
            for target, count in sorted(targets.items()):
                print(f"  - {target}: {count}")
        
        print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Generate systematic fault scenarios from configuration"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON file path (default: scenarios/fault_scenarios_TIMESTAMP.json)"
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=CONFIG_DIR,
        help="Configuration directory path"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify configurations, don't generate scenarios"
    )
    
    args = parser.parse_args()
    
    try:
        # Verify config files exist
        if not TIMING_CONFIG.exists():
            print(f"ERROR: Timing config not found: {TIMING_CONFIG}")
            return 1
        if not FAULT_SCENARIOS_CONFIG.exists():
            print(f"ERROR: Fault scenarios config not found: {FAULT_SCENARIOS_CONFIG}")
            return 1
        
        # Initialize generator
        generator = ScenarioGenerator(TIMING_CONFIG, FAULT_SCENARIOS_CONFIG)
        
        if args.verify_only:
            print("Configuration files verified successfully!")
            return 0
        
        # Generate scenarios
        scenarios = generator.generate_all_scenarios()
        
        # Save scenarios
        output_path = generator.save_scenarios(args.output)
        print(f"\nScenarios saved to: {output_path}")
        
        # Print summary
        generator.print_summary()
        
        return 0
        
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
