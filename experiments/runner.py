"""
Controlled fault-experiment runner.

Orchestrates the full experiment lifecycle:
  1. Load and validate experiment config
  2. Pre-experiment network health check
  3. Apply fault (if fault_type != "none")
  4. Verify fault is active
  5. Collect telemetry for the configured duration
  6. Remove fault (if applied)
  7. Verify network recovery
  8. Save experiment manifest (JSON)

The runner NEVER claims a fault was injected unless the injector verified it.
The runner NEVER claims recovery unless the injector confirmed it.

Usage (from project root):
    python3 -m experiments.runner \
        --config experiments/configs/packet_loss_30.yml

    # Quick smoke-test (30s, 3 pings per round):
    python3 -m experiments.runner \
        --config experiments/configs/packet_loss_30.yml \
        --duration 30 --ping-count 3
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from experiments.experiment_config import ExperimentConfig, load_config
from experiments.fault_injector import FaultConfig, FaultInjector
from telemetry.enhanced_collector import run_enhanced_collection

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("experiments.runner")

MANIFESTS_DIR = Path("experiments/results")


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------

def _save_manifest(manifest: dict, experiment_id: str) -> Path:
    """Save the experiment manifest as JSON."""
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = MANIFESTS_DIR / f"{experiment_id}_{ts}.json"
    with open(path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    log.info("Manifest saved to %s", path)
    return path


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_experiment(
    cfg: ExperimentConfig,
    duration_override: int | None = None,
    ping_count_override: int | None = None,
) -> dict:
    """
    Run one complete fault experiment.

    Parameters
    ----------
    cfg                 : validated ExperimentConfig
    duration_override   : override duration from config (useful for quick tests)
    ping_count_override : override ping_count from config

    Returns
    -------
    manifest dict with all experiment metadata and status fields
    """
    duration   = duration_override   if duration_override   else cfg.duration_seconds
    ping_count = ping_count_override if ping_count_override else cfg.ping_count

    manifest = {
        "experiment_id":      cfg.experiment_id,
        "description":        cfg.description,
        "fault_type":         cfg.fault_type,
        "fault_value":        cfg.fault_value,
        "fault_label":        cfg.fault_label,
        "target_node":        cfg.target_node,
        "target_interface":   cfg.target_interface,
        "output_file":        cfg.output_file,
        "duration_seconds":   duration,
        "poll_interval":      cfg.poll_interval,
        "ping_count":         ping_count,
        "start_time":         None,
        "end_time":           None,
        "pre_check_loss_pct": None,
        "pre_check_avg_ms":   None,
        "injection_success":  None,
        "injection_verified": None,
        "injection_message":  None,
        "collection_status":  None,
        "records_written":    None,
        "removal_success":    None,
        "recovery_verified":  None,
        "recovery_loss_pct":  None,
        "recovery_avg_ms":    None,
        "overall_status":     "incomplete",
        "errors":             [],
    }

    injector = FaultInjector()
    fault_was_applied = False

    # -------------------------------------------------------------------
    # Step 1 — Pre-experiment health check
    # -------------------------------------------------------------------
    log.info("=" * 60)
    log.info("EXPERIMENT: %s", cfg.experiment_id)
    log.info("=" * 60)
    log.info("Step 1: Pre-experiment network health check")

    manifest["start_time"] = datetime.now().isoformat()

    from telemetry.network_measurement import measure_network
    pre_check = measure_network(
        source=cfg.source_container,
        destination=cfg.destination_ip,
        count=10,
    )

    manifest["pre_check_loss_pct"] = pre_check.packet_loss_pct
    manifest["pre_check_avg_ms"]   = pre_check.avg_latency_ms

    if not pre_check.success:
        msg = f"Pre-experiment health check failed: {pre_check.error}"
        log.error(msg)
        manifest["errors"].append(msg)
        manifest["overall_status"] = "failed_pre_check"
        _save_manifest(manifest, cfg.experiment_id)
        return manifest

    log.info(
        "Pre-check OK: loss=%.1f%% avg=%.2fms",
        pre_check.packet_loss_pct, pre_check.avg_latency_ms,
    )

    if pre_check.packet_loss_pct > 5:
        log.warning(
            "Network already shows %.1f%% packet loss before fault injection. "
            "Results may be unreliable.",
            pre_check.packet_loss_pct,
        )
        manifest["errors"].append(
            f"Warning: pre-existing packet loss {pre_check.packet_loss_pct:.1f}%"
        )

    # -------------------------------------------------------------------
    # Step 2 — Inject fault (skip for fault_type == "none")
    # -------------------------------------------------------------------
    if cfg.fault_type != "none":
        log.info("Step 2: Injecting fault — %s", cfg.fault_label)

        fault_cfg = FaultConfig(
            fault_type        = cfg.fault_type,
            fault_value       = cfg.fault_value,
            target_node       = cfg.target_node,
            target_interface  = cfg.target_interface,
            jitter_ms         = cfg.jitter_ms,
            combined_loss_pct = cfg.combined_loss_pct,
            combined_delay_ms = cfg.combined_delay_ms,
        )

        inject_result = injector.apply(fault_cfg)
        manifest["injection_success"]  = inject_result.success
        manifest["injection_verified"] = inject_result.verified
        manifest["injection_message"]  = inject_result.message

        if not inject_result.success:
            msg = f"Fault injection failed: {inject_result.message}"
            log.error(msg)
            manifest["errors"].append(msg)
            manifest["overall_status"] = "failed_injection"
            _save_manifest(manifest, cfg.experiment_id)
            return manifest

        fault_was_applied = True

        if not inject_result.verified:
            log.warning(
                "Fault was applied but could not be verified by network "
                "measurement. Continuing collection but note this in results."
            )
            manifest["errors"].append(
                "Fault applied but not verified by ping measurement"
            )
    else:
        log.info("Step 2: No fault injection (fault_type=none — normal run)")
        manifest["injection_success"]  = True
        manifest["injection_verified"] = True
        manifest["injection_message"]  = "No fault injected (normal experiment)"

    # -------------------------------------------------------------------
    # Step 3 — Collect telemetry
    # -------------------------------------------------------------------
    log.info("Step 3: Collecting telemetry for %ds", duration)

    try:
        collection_result = run_enhanced_collection(
            output_file       = Path(cfg.output_file),
            fault_label       = cfg.fault_label,
            experiment_id     = cfg.experiment_id,
            duration          = duration,
            interval          = cfg.poll_interval,
            source_container  = cfg.source_container,
            destination_ip    = cfg.destination_ip,
            ping_count        = ping_count,
            overwrite         = cfg.overwrite_output,
        )
        manifest["collection_status"] = "success" if collection_result["success"] else "partial"
        manifest["records_written"]   = collection_result["records_written"]
        log.info(
            "Collection done: %d records written to %s",
            collection_result["records_written"],
            cfg.output_file,
        )
        if not collection_result["success"]:
            manifest["errors"].append("Collection reported partial failure — check logs")

    except Exception as exc:  # pylint: disable=broad-except
        msg = f"Telemetry collection raised exception: {exc}"
        log.error(msg)
        manifest["errors"].append(msg)
        manifest["collection_status"] = "failed"
        # Still attempt fault removal below

    # -------------------------------------------------------------------
    # Step 4 — Remove fault
    # -------------------------------------------------------------------
    if fault_was_applied:
        log.info("Step 4: Removing fault")
        remove_result = injector.remove(fault_cfg)
        manifest["removal_success"]   = remove_result.success
        manifest["recovery_verified"] = remove_result.verified
        manifest["recovery_loss_pct"] = remove_result.ping_loss_pct
        manifest["recovery_avg_ms"]   = remove_result.ping_avg_ms

        if not remove_result.success:
            msg = f"Fault removal failed: {remove_result.message}"
            log.error(msg)
            manifest["errors"].append(msg)
        elif not remove_result.verified:
            msg = (
                f"Fault removed but network recovery not confirmed "
                f"(loss={remove_result.ping_loss_pct:.1f}%)"
            )
            log.warning(msg)
            manifest["errors"].append(msg)
        else:
            log.info(
                "Recovery confirmed: loss=%.1f%% avg=%.2fms",
                remove_result.ping_loss_pct, remove_result.ping_avg_ms,
            )
    else:
        manifest["removal_success"]   = True
        manifest["recovery_verified"] = True
        manifest["recovery_loss_pct"] = None
        manifest["recovery_avg_ms"]   = None

    # -------------------------------------------------------------------
    # Step 5 — Finalise manifest
    # -------------------------------------------------------------------
    manifest["end_time"] = datetime.now().isoformat()

    if not manifest["errors"]:
        manifest["overall_status"] = "success"
    elif manifest["collection_status"] in ("success", "partial"):
        manifest["overall_status"] = "success_with_warnings"
    else:
        manifest["overall_status"] = "failed"

    log.info(
        "Experiment %s finished — status: %s",
        cfg.experiment_id, manifest["overall_status"],
    )

    _save_manifest(manifest, cfg.experiment_id)
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run a controlled fault experiment."
    )
    p.add_argument(
        "--config", required=True,
        help="Path to experiment YAML config file.",
    )
    p.add_argument(
        "--duration", type=int, default=None,
        help="Override collection duration (seconds). Useful for quick tests.",
    )
    p.add_argument(
        "--ping-count", type=int, default=None,
        help="Override ping count per round.",
    )
    p.add_argument(
        "--list-configs", action="store_true",
        help="List available experiment configs and exit.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.list_configs:
        from experiments.experiment_config import list_configs
        configs = list_configs()
        if not configs:
            print("No experiment configs found in experiments/configs/")
        else:
            for c in configs:
                print(c)
        sys.exit(0)

    cfg = load_config(Path(args.config))

    result = run_experiment(
        cfg,
        duration_override=args.duration,
        ping_count_override=args.ping_count,
    )

    # Print summary
    print("\n" + "=" * 50)
    print("EXPERIMENT SUMMARY")
    print("=" * 50)
    for key, value in result.items():
        if key != "errors":
            print(f"  {key:<25} {value}")
    if result["errors"]:
        print("\n  Warnings/Errors:")
        for e in result["errors"]:
            print(f"    - {e}")
    print("=" * 50)

    sys.exit(0 if result["overall_status"] in ("success", "success_with_warnings") else 1)
