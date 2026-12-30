"""
Enhanced telemetry collector.

Produces records with the full schema required for fault detection and
propagation analysis:

    timestamp, node, domain, role, interface, fault_label,
    cpu_load, memory_available_kb,
    rx_packets, tx_packets, rx_errors, tx_errors,
    packet_loss_percentage, avg_latency_ms, min_latency_ms, max_latency_ms,
    experiment_id

Design
------
Each polling round:
1. Take one active ping measurement O1 → APP1.
2. Collect interface counters + CPU/mem from every node.
3. Attach the ping result to every row in that round so the dataset
   is flat and self-contained.

The ping result represents end-to-end network health for the window.
Node-local packet_loss_percentage and latency values are the same for
all nodes in that round; per-node anomalies are captured through the
counter deltas that a preprocessing step will compute later.

Usage (from project root):
    python3 -m telemetry.enhanced_collector \
        --output  telemetry/data/normal_telemetry.csv \
        --label   normal \
        --exp-id  normal_001 \
        --duration 300 \
        --interval 5

Safe to import — no collection runs at import time.
"""

import argparse
import csv
import logging
import time
from datetime import datetime
from pathlib import Path

from telemetry.collector import NODE_TOPOLOGY, docker_exec, read_int_metric
from telemetry.network_measurement import measure_network

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("telemetry.enhanced_collector")

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
FIELDNAMES = [
    "timestamp",
    "experiment_id",
    "node",
    "domain",
    "role",
    "interface",
    "fault_label",
    # Resource metrics
    "cpu_load",
    "memory_available_kb",
    # Interface counters (cumulative — compute deltas in preprocessing)
    "rx_packets",
    "tx_packets",
    "rx_errors",
    "tx_errors",
    # End-to-end active measurements (same value for all nodes in a round)
    "packet_loss_percentage",
    "avg_latency_ms",
    "min_latency_ms",
    "max_latency_ms",
]


# ---------------------------------------------------------------------------
# Per-round collection
# ---------------------------------------------------------------------------

def collect_round(
    fault_label: str,
    experiment_id: str,
    source_container: str,
    destination_ip: str,
    ping_count: int,
) -> list[dict]:
    """
    Collect one polling round: ping measurement + all node counters.

    Returns a list of dicts matching FIELDNAMES.
    """
    # -- Active measurement first (blocks for ~ping_count seconds) ----------
    measurement = measure_network(
        source=source_container,
        destination=destination_ip,
        count=ping_count,
    )

    if not measurement.success:
        log.warning(
            "Ping measurement failed: %s — using sentinel values (-1)",
            measurement.error,
        )

    pkt_loss = measurement.packet_loss_pct    # -1 if failed
    avg_lat  = measurement.avg_latency_ms     # -1 if failed
    min_lat  = measurement.min_latency_ms     # -1 if failed
    max_lat  = measurement.max_latency_ms     # -1 if failed

    # -- Node/interface counters --------------------------------------------
    rows = []

    for node, (domain, role, interfaces) in NODE_TOPOLOGY.items():
        timestamp = datetime.now().isoformat()

        load_output = docker_exec(node, "cat /proc/loadavg").split()
        cpu_load = load_output[0] if load_output else 0

        memory = docker_exec(
            node,
            "awk '/MemAvailable/ {print $2}' /proc/meminfo",
        )
        memory_kb = int(memory) if memory.isdigit() else 0

        if not load_output:
            log.warning("Could not read CPU load from node %s", node)
        if not memory:
            log.warning("Could not read memory from node %s", node)

        for interface in interfaces:
            base = f"/sys/class/net/{interface}/statistics"

            rows.append({
                "timestamp":             timestamp,
                "experiment_id":         experiment_id,
                "node":                  node,
                "domain":                domain,
                "role":                  role,
                "interface":             interface,
                "fault_label":           fault_label,
                "cpu_load":              cpu_load,
                "memory_available_kb":   memory_kb,
                "rx_packets":            read_int_metric(node, f"{base}/rx_packets"),
                "tx_packets":            read_int_metric(node, f"{base}/tx_packets"),
                "rx_errors":             read_int_metric(node, f"{base}/rx_errors"),
                "tx_errors":             read_int_metric(node, f"{base}/tx_errors"),
                "packet_loss_percentage": pkt_loss,
                "avg_latency_ms":        avg_lat,
                "min_latency_ms":        min_lat,
                "max_latency_ms":        max_lat,
            })

    return rows


# ---------------------------------------------------------------------------
# Main collection loop
# ---------------------------------------------------------------------------

def run_enhanced_collection(
    output_file: Path,
    fault_label: str,
    experiment_id: str,
    duration: int,
    interval: int,
    source_container: str = "clab-phase1-O1",
    destination_ip: str = "10.0.5.2",
    ping_count: int = 5,
    overwrite: bool = False,
) -> dict:
    """
    Collect enhanced telemetry for `duration` seconds.

    Parameters
    ----------
    output_file       : CSV output path
    fault_label       : label embedded in every row
    experiment_id     : experiment identifier embedded in every row
    duration          : total collection window in seconds
    interval          : pause between rounds (seconds); note that the ping
                        itself takes ~ping_count seconds, so effective period
                        is approximately interval + ping_count seconds
    source_container  : Docker container name for ping source
    destination_ip    : ping destination IP
    ping_count        : number of ping packets per measurement
    overwrite         : if True, truncate existing file; if False, append

    Returns
    -------
    dict with keys: records_written, rounds, output_file, success
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    file_exists = output_file.exists() and not overwrite
    open_mode = "w" if overwrite else "a"

    log.info(
        "Enhanced collection starting — label='%s' exp='%s' → %s  "
        "(duration=%ds interval=%ds ping_count=%d)",
        fault_label, experiment_id, output_file,
        duration, interval, ping_count,
    )

    total_records = 0
    rounds = 0
    success = True

    try:
        with open(output_file, open_mode, newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)

            if not file_exists or overwrite:
                writer.writeheader()

            start_time = time.time()

            while time.time() - start_time < duration:
                try:
                    rows = collect_round(
                        fault_label=fault_label,
                        experiment_id=experiment_id,
                        source_container=source_container,
                        destination_ip=destination_ip,
                        ping_count=ping_count,
                    )
                    writer.writerows(rows)
                    fh.flush()
                    total_records += len(rows)
                    rounds += 1
                    elapsed = time.time() - start_time
                    log.info(
                        "Round %d — %d rows written (%d total, %.0fs/%.0fs)",
                        rounds, len(rows), total_records, elapsed, duration,
                    )
                except Exception as exc:  # pylint: disable=broad-except
                    log.error("Error in collection round %d: %s", rounds + 1, exc)
                    success = False

                remaining = duration - (time.time() - start_time)
                if remaining > interval:
                    time.sleep(interval)
                else:
                    break  # no point sleeping past the end of the window

    except OSError as exc:
        log.error("Cannot open output file %s: %s", output_file, exc)
        success = False

    result = {
        "records_written": total_records,
        "rounds":          rounds,
        "output_file":     str(output_file),
        "success":         success,
    }
    log.info("Collection complete: %s", result)
    return result


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Enhanced telemetry collector with full schema."
    )
    p.add_argument("--output",    default="telemetry/data/normal_telemetry.csv",
                   help="Output CSV path.")
    p.add_argument("--label",     default="normal",
                   help="Fault label (e.g. normal, packet_loss_30, latency_50ms).")
    p.add_argument("--exp-id",    default="exp_001",
                   help="Experiment identifier.")
    p.add_argument("--duration",  type=int, default=300,
                   help="Collection duration in seconds.")
    p.add_argument("--interval",  type=int, default=5,
                   help="Sleep interval between rounds (seconds).")
    p.add_argument("--ping-count", type=int, default=5,
                   help="Ping packets per measurement round.")
    p.add_argument("--source",    default="clab-phase1-O1",
                   help="Source container for ping.")
    p.add_argument("--dest",      default="10.0.5.2",
                   help="Destination IP for ping.")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite output file instead of appending.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_enhanced_collection(
        output_file=Path(args.output),
        fault_label=args.label,
        experiment_id=args.exp_id,
        duration=args.duration,
        interval=args.interval,
        source_container=args.source,
        destination_ip=args.dest,
        ping_count=args.ping_count,
        overwrite=args.overwrite,
    )
