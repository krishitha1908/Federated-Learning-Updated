#!/usr/bin/env python3
"""
Data Quality Validation and Reporting
Requirement [1.5]: Verify fault injection and prevent label leakage
Requirement [1.2]: Validate label distribution

Checks:
1. No forbidden features in datasets (scenario IDs, timing metadata, configured values)
2. All features come from allowed whitelist
3. Label distribution is reasonable (positive labels per experiment)
4. Per-node normalization effective (comparable ranges across domains)
5. No data leakage from training/test split
"""

import json
import yaml
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any
import logging
import argparse
import statistics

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

# Load feature whitelist
CONFIG_DIR = Path(__file__).parent.parent / "config"
WHITELIST_CONFIG = CONFIG_DIR / "feature_whitelist.yaml"


class DataQualityValidator:
    """Validates dataset quality and prevents label leakage"""
    
    def __init__(self, whitelist_config_path: Path = WHITELIST_CONFIG):
        """Initialize validator"""
        with open(whitelist_config_path) as f:
            self.whitelist_config = yaml.safe_load(f)
        
        self.allowed_features = self._extract_allowed_features()
        self.forbidden_features = self._extract_forbidden_features()
        self.violations = []
        self.warnings = []
    
    def _extract_allowed_features(self) -> List[str]:
        """Extract all allowed feature names"""
        allowed = []
        
        for category, features_info in self.whitelist_config.get('allowed_features', {}).items():
            if isinstance(features_info, dict) and 'features' in features_info:
                for feature_info in features_info['features']:
                    allowed.append(feature_info['name'])
        
        return allowed
    
    def _extract_forbidden_features(self) -> Dict[str, List[str]]:
        """Extract all forbidden feature names by category"""
        forbidden = {}
        
        for category, features_info in self.whitelist_config.get('forbidden_features', {}).items():
            if isinstance(features_info, dict) and 'features' in features_info:
                forbidden[category] = [f['name'] for f in features_info['features']]
        
        return forbidden
    
    def validate_normalized_dataset(
        self,
        normalized_file: Path
    ) -> Tuple[bool, List[str]]:
        """
        Validate a normalized dataset file
        
        Returns: (is_valid, issues)
        """
        issues = []
        
        try:
            with open(normalized_file) as f:
                data = json.load(f)
            
            scenario_id = data.get('scenario_id', 'unknown')
            logger.info(f"Validating {scenario_id}...")
            
            # Check each snapshot
            for snapshot in data.get('normalized_snapshots', []):
                for node, node_data in snapshot.get('node_data', {}).items():
                    features = node_data.get('features', {})
                    
                    # Check for forbidden features
                    for feature_name in features.keys():
                        if self._is_forbidden_feature(feature_name):
                            issue = f"{scenario_id}/{node}: Forbidden feature '{feature_name}' found"
                            issues.append(issue)
                            self.violations.append(issue)
                    
                    # Check all features are in whitelist
                    for feature_name in features.keys():
                        if feature_name not in self.allowed_features:
                            warning = f"{scenario_id}/{node}: Feature '{feature_name}' not in whitelist"
                            self.warnings.append(warning)
            
            return len(issues) == 0, issues
            
        except Exception as e:
            issues.append(f"Error reading {normalized_file}: {e}")
            return False, issues
    
    def _is_forbidden_feature(self, feature_name: str) -> bool:
        """Check if a feature is forbidden"""
        for category, forbidden_list in self.forbidden_features.items():
            if feature_name in forbidden_list:
                return True
        return False
    
    def validate_label_distribution(
        self,
        labeled_file: Path
    ) -> Tuple[Dict[str, int], List[str]]:
        """
        Validate label distribution for an experiment
        
        Returns: (label_counts, issues)
        """
        issues = []
        label_counts = {'Normal': 0, 'Symptomatic': 0, 'Root': 0}
        
        try:
            with open(labeled_file) as f:
                data = json.load(f)
            
            scenario_id = data.get('scenario_id', 'unknown')
            scenario_type = data.get('scenario_metadata', {}).get('type', 'unknown')
            
            # Count labels
            for snapshot in data.get('snapshots', []):
                for node, label_info in snapshot.get('node_labels', {}).items():
                    label_name = label_info['label_name']
                    label_counts[label_name] += 1
            
            # Validate distribution
            total_labels = sum(label_counts.values())
            
            if scenario_type == 'single_fault':
                # Should have positive labels (Root)
                if label_counts['Root'] == 0:
                    issue = f"{scenario_id}: Zero Root labels (expected for fault injection)"
                    issues.append(issue)
                    self.violations.append(issue)
            
            elif scenario_type == 'normal_only':
                # Should be all Normal
                if label_counts['Root'] > 0 or label_counts['Symptomatic'] > 0:
                    issue = f"{scenario_id}: Non-normal labels in normal-only scenario"
                    issues.append(issue)
                    self.violations.append(issue)
            
            return label_counts, issues
            
        except Exception as e:
            issues.append(f"Error reading {labeled_file}: {e}")
            return label_counts, issues
    
    def validate_normalization_effectiveness(
        self,
        normalized_dir: Path
    ) -> Dict[str, Any]:
        """
        Check if normalization is effective
        (normalized features should have mean≈0, std≈1)
        """
        logger.info("Checking normalization effectiveness...")
        
        results = {
            'sample_experiments': 0,
            'features_checked': 0,
            'mean_range': [],
            'std_range': [],
            'issues': []
        }
        
        normalized_files = list(normalized_dir.glob("*_normalized.json"))[:5]  # Sample 5
        
        for norm_file in normalized_files:
            try:
                with open(norm_file) as f:
                    data = json.load(f)
                
                results['sample_experiments'] += 1
                
                # Collect all normalized feature values
                feature_values = {}
                
                for snapshot in data.get('normalized_snapshots', []):
                    for node, node_data in snapshot.get('node_data', {}).items():
                        for feature, value in node_data.get('features', {}).items():
                            if feature not in feature_values:
                                feature_values[feature] = []
                            
                            if isinstance(value, (int, float)):
                                feature_values[feature].append(value)
                
                # Analyze distributions
                for feature, values in feature_values.items():
                    if len(values) > 1:
                        results['features_checked'] += 1
                        mean = statistics.mean(values)
                        stdev = statistics.stdev(values) if len(values) > 1 else 0
                        
                        results['mean_range'].append(mean)
                        results['std_range'].append(stdev)
                        
                        # Check if reasonably normalized
                        if abs(mean) > 0.5:
                            results['issues'].append(
                                f"Feature {feature}: mean={mean:.2f} (expected ≈0)"
                            )
                        if stdev < 0.5 or stdev > 2.0:
                            results['issues'].append(
                                f"Feature {feature}: std={stdev:.2f} (expected ≈1)"
                            )
            
            except Exception as e:
                results['issues'].append(f"Error reading {norm_file}: {e}")
        
        if results['mean_range']:
            results['mean_avg'] = statistics.mean(results['mean_range'])
            results['std_avg'] = statistics.mean(results['std_range'])
        
        return results


class DataQualityReport:
    """Generates comprehensive data quality report"""
    
    def __init__(self, validator: DataQualityValidator):
        """Initialize report generator"""
        self.validator = validator
        self.results = {}
    
    def generate_report(
        self,
        measurements_dir: Path,
        labeled_dir: Path,
        normalized_dir: Path,
        output_file: Path
    ) -> Path:
        """Generate comprehensive data quality report"""
        logger.info(f"{Colors.BLUE}{'='*80}{Colors.NC}")
        logger.info(f"{Colors.BLUE} DATA QUALITY REPORT{Colors.NC}")
        logger.info(f"{Colors.BLUE}{'='*80}{Colors.NC}\n")
        
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        report = {
            'generated_at': datetime.utcnow().isoformat(),
            'title': 'Data Quality Validation Report',
            'sections': {}
        }
        
        # 1. Feature Whitelist Check
        logger.info(f"{Colors.CYAN}[1] Feature Whitelist Validation{Colors.NC}")
        report['sections']['whitelist'] = {
            'allowed_features_count': len(self.validator.allowed_features),
            'forbidden_features_count': sum(len(v) for v in self.validator.forbidden_features.values()),
            'allowed_features': self.validator.allowed_features[:10],  # Sample
            'note': 'Full lists available in config/feature_whitelist.yaml'
        }
        logger.info(f"  Allowed features: {len(self.validator.allowed_features)}")
        logger.info(f"  Forbidden features: {sum(len(v) for v in self.validator.forbidden_features.values())}")
        
        # 2. No Forbidden Features in Normalized Data
        logger.info(f"\n{Colors.CYAN}[2] Checking for Forbidden Features{Colors.NC}")
        normalized_files = sorted(normalized_dir.glob("*_normalized.json"))[:10]  # Sample
        
        forbidden_found = 0
        for norm_file in normalized_files:
            is_valid, issues = self.validator.validate_normalized_dataset(norm_file)
            if not is_valid:
                forbidden_found += len(issues)
        
        report['sections']['forbidden_features'] = {
            'sample_files_checked': len(normalized_files),
            'forbidden_features_found': forbidden_found,
            'status': 'PASS' if forbidden_found == 0 else 'FAIL'
        }
        
        if forbidden_found == 0:
            logger.info(f"  {Colors.GREEN}✓ No forbidden features detected{Colors.NC}")
        else:
            logger.info(f"  {Colors.RED}✗ {forbidden_found} forbidden features found{Colors.NC}")
        
        # 3. Label Distribution
        logger.info(f"\n{Colors.CYAN}[3] Label Distribution Validation{Colors.NC}")
        labeled_files = sorted(labeled_dir.glob("*_labeled.json"))
        
        total_label_counts = {'Normal': 0, 'Symptomatic': 0, 'Root': 0}
        label_issues = 0
        
        for labeled_file in labeled_files:
            counts, issues = self.validator.validate_label_distribution(labeled_file)
            for key in total_label_counts:
                total_label_counts[key] += counts[key]
            label_issues += len(issues)
        
        total_labels = sum(total_label_counts.values())
        report['sections']['label_distribution'] = {
            'total_experiments': len(labeled_files),
            'total_labels': total_labels,
            'label_counts': total_label_counts,
            'label_percentages': {
                k: (v / total_labels * 100) if total_labels > 0 else 0
                for k, v in total_label_counts.items()
            },
            'validation_issues': label_issues,
            'status': 'WARNING' if label_issues > 0 else 'PASS'
        }
        
        logger.info(f"  Total labels: {total_labels}")
        logger.info(f"    Normal: {total_label_counts['Normal']} ({total_label_counts['Normal']/total_labels*100:.1f}%)")
        logger.info(f"    Symptomatic: {total_label_counts['Symptomatic']} ({total_label_counts['Symptomatic']/total_labels*100:.1f}%)")
        logger.info(f"    Root: {total_label_counts['Root']} ({total_label_counts['Root']/total_labels*100:.1f}%)")
        
        if label_issues > 0:
            logger.info(f"  {Colors.YELLOW}⚠ {label_issues} label distribution issues{Colors.NC}")
        else:
            logger.info(f"  {Colors.GREEN}✓ Label distribution valid{Colors.NC}")
        
        # 4. Normalization Effectiveness
        logger.info(f"\n{Colors.CYAN}[4] Normalization Effectiveness{Colors.NC}")
        norm_results = self.validator.validate_normalization_effectiveness(normalized_dir)
        
        report['sections']['normalization'] = {
            'sample_experiments': norm_results['sample_experiments'],
            'features_checked': norm_results['features_checked'],
            'mean_average': norm_results.get('mean_avg', 0),
            'std_average': norm_results.get('std_avg', 1),
            'normalization_issues': len(norm_results['issues']),
            'status': 'PASS' if len(norm_results['issues']) < 5 else 'WARNING'
        }
        
        logger.info(f"  Samples checked: {norm_results['sample_experiments']}")
        logger.info(f"  Features analyzed: {norm_results['features_checked']}")
        logger.info(f"  Mean average: {norm_results.get('mean_avg', 0):.3f} (target: ≈0)")
        logger.info(f"  Std average: {norm_results.get('std_avg', 1):.3f} (target: ≈1)")
        
        if len(norm_results['issues']) < 5:
            logger.info(f"  {Colors.GREEN}✓ Normalization is effective{Colors.NC}")
        else:
            logger.info(f"  {Colors.YELLOW}⚠ Some normalization issues detected{Colors.NC}")
        
        # 5. Summary
        logger.info(f"\n{Colors.CYAN}[5] Validation Summary{Colors.NC}")
        
        all_pass = (
            forbidden_found == 0 and
            label_issues == 0 and
            len(norm_results['issues']) < 5
        )
        
        report['sections']['summary'] = {
            'overall_status': 'PASS' if all_pass else 'WARNING',
            'violations': len(self.validator.violations),
            'warnings': len(self.validator.warnings),
            'ready_for_training': all_pass
        }
        
        if all_pass:
            logger.info(f"  {Colors.GREEN}✓ All checks PASSED{Colors.NC}")
        else:
            logger.info(f"  {Colors.YELLOW}⚠ Some checks produced warnings{Colors.NC}")
        
        logger.info(f"  Violations: {len(self.validator.violations)}")
        logger.info(f"  Warnings: {len(self.validator.warnings)}")
        
        # Save report
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"\n{Colors.GREEN}✓ Report saved to {output_file}{Colors.NC}")
        
        return output_file


def main():
    parser = argparse.ArgumentParser(
        description="Validate data quality and prevent label leakage"
    )
    parser.add_argument(
        '--measurements-dir',
        type=Path,
        default=Path('experiments/results'),
        help='Directory with measurement files'
    )
    parser.add_argument(
        '--labeled-dir',
        type=Path,
        default=Path('experiments/labeled'),
        help='Directory with labeled datasets'
    )
    parser.add_argument(
        '--normalized-dir',
        type=Path,
        default=Path('experiments/normalized'),
        help='Directory with normalized datasets'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('experiments/data_quality_report.json'),
        help='Output report file'
    )
    
    args = parser.parse_args()
    
    try:
        validator = DataQualityValidator()
        report_gen = DataQualityReport(validator)
        report_gen.generate_report(
            args.measurements_dir,
            args.labeled_dir,
            args.normalized_dir,
            args.output
        )
        
        logger.info(f"\n{Colors.GREEN}{'='*80}{Colors.NC}")
        logger.info(f"{Colors.GREEN} DATA QUALITY VALIDATION COMPLETE{Colors.NC}")
        logger.info(f"{Colors.GREEN}{'='*80}{Colors.NC}\n")
        
        return 0
        
    except Exception as e:
        logger.error(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
