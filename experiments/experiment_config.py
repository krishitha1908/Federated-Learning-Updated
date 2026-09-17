"""
Experiment configuration loader and schema.

Configs are stored as YAML files under experiments/configs/.
This module loads and validates them, returning typed ExperimentConfig
objects that the runner consumes.

YAML schema example
-------------------
experiment_id:      packet_loss_30_001
description:        30% packet loss on O1 eth1 — Phase A experiment
fault_type:         packet_loss    # packet_loss | latency | corruption |
                                   # duplication | combined | none
fault_value:        30             # % for loss/corruption/duplication,
                                   # ms for latency
target_node:        O1
target_interface:   eth1
duration_seconds:   300
poll_interval:      5
ping_count:         5              # pings per measurement round
jitter_ms:          0              # latency jitter (latency faults only)
combined_loss_pct:  0              # combined fault only
combined_delay_ms:  0              # combined fault only
output_file:        telemetry/data/fault_packet_loss_30.csv
source_container:   clab-phase1-O1
destination_ip:     10.0.5.2
overwrite_output:   false          # true = overwrite, false = append
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

log = logging.getLogger("experiments.experiment_config")

try:
    import yaml
    _YAML_AVAILABLE = True
except ImportError:
    _YAML_AVAILABLE = False
    log.warning("PyYAML not installed. Install with: pip install pyyaml")

VALID_FAULT_TYPES = {
    "none", "packet_loss", "latency", "corruption", "duplication", "combined"
}


@dataclass
class ExperimentConfig:
    """Typed representation of one experiment's configuration."""
    experiment_id:      str
    fault_type:         str
    fault_value:        float
    target_node:        str
    target_interface:   str
    duration_seconds:   int             = 300
    poll_interval:      int             = 5
    ping_count:         int             = 5
    jitter_ms:          float           = 0.0
    combined_loss_pct:  float           = 0.0
    combined_delay_ms:  float           = 0.0
    output_file:        str             = "telemetry/data/experiment.csv"
    source_container:   str             = "clab-phase1-O1"
    destination_ip:     str             = "10.0.5.2"
    overwrite_output:   bool            = False
    description:        str             = ""

    def validate(self) -> list[str]:
        """
        Return a list of validation error messages.
        Empty list means the config is valid.
        """
        errors: list[str] = []

        if not self.experiment_id:
            errors.append("experiment_id must not be empty")

        if self.fault_type not in VALID_FAULT_TYPES:
            errors.append(
                f"fault_type '{self.fault_type}' is not valid. "
                f"Choose from: {sorted(VALID_FAULT_TYPES)}"
            )

        if self.fault_type == "packet_loss" and not (0 < self.fault_value <= 100):
            errors.append(
                f"fault_value {self.fault_value} is out of range for "
                f"packet_loss (must be 0–100%)"
            )

        if self.fault_type == "latency" and self.fault_value <= 0:
            errors.append("fault_value must be > 0 ms for latency faults")

        if self.duration_seconds <= 0:
            errors.append("duration_seconds must be > 0")

        if self.poll_interval <= 0:
            errors.append("poll_interval must be > 0")

        if self.ping_count < 1:
            errors.append("ping_count must be >= 1")

        if not self.target_node:
            errors.append("target_node must not be empty")

        if not self.target_interface:
            errors.append("target_interface must not be empty")

        return errors

    @property
    def fault_label(self) -> str:
        """Fault label used in CSV rows."""
        if self.fault_type == "none":
            return "normal"
        if self.fault_type == "packet_loss":
            return f"packet_loss_{int(self.fault_value)}"
        if self.fault_type == "latency":
            return f"latency_{int(self.fault_value)}ms"
        if self.fault_type == "corruption":
            return f"corruption_{int(self.fault_value)}"
        if self.fault_type == "duplication":
            return f"duplication_{int(self.fault_value)}"
        if self.fault_type == "combined":
            return (
                f"combined_loss{int(self.combined_loss_pct)}"
                f"_delay{int(self.combined_delay_ms)}ms"
            )
        return self.fault_type


def load_config(config_path: Path) -> ExperimentConfig:
    """
    Load and validate an experiment config from a YAML file.

    Raises
    ------
    ImportError   if PyYAML is not installed
    FileNotFoundError  if the config file does not exist
    ValueError    if the config fails validation
    """
    if not _YAML_AVAILABLE:
        raise ImportError("PyYAML is required: pip install pyyaml")

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Config file {config_path} must contain a YAML mapping")

    # Build ExperimentConfig from the dict, with defaults for optional keys
    cfg = ExperimentConfig(
        experiment_id      = str(data.get("experiment_id", "")),
        fault_type         = str(data.get("fault_type", "none")),
        fault_value        = float(data.get("fault_value", 0)),
        target_node        = str(data.get("target_node", "")),
        target_interface   = str(data.get("target_interface", "eth1")),
        duration_seconds   = int(data.get("duration_seconds", 300)),
        poll_interval      = int(data.get("poll_interval", 5)),
        ping_count         = int(data.get("ping_count", 5)),
        jitter_ms          = float(data.get("jitter_ms", 0.0)),
        combined_loss_pct  = float(data.get("combined_loss_pct", 0.0)),
        combined_delay_ms  = float(data.get("combined_delay_ms", 0.0)),
        output_file        = str(data.get("output_file", "telemetry/data/experiment.csv")),
        source_container   = str(data.get("source_container", "clab-phase1-O1")),
        destination_ip     = str(data.get("destination_ip", "10.0.5.2")),
        overwrite_output   = bool(data.get("overwrite_output", False)),
        description        = str(data.get("description", "")),
    )

    errors = cfg.validate()
    if errors:
        raise ValueError(
            f"Config validation failed for {config_path}:\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    log.info("Loaded config: %s from %s", cfg.experiment_id, config_path)
    return cfg


def list_configs(configs_dir: Path = Path("experiments/configs")) -> list[Path]:
    """Return all YAML config files in the given directory."""
    configs_dir = Path(configs_dir)
    if not configs_dir.exists():
        return []
    return sorted(configs_dir.glob("*.yml")) + sorted(configs_dir.glob("*.yaml"))
