"""
Normal telemetry collector.

Collects interface counters and CPU/memory metrics from all nodes
in the Containerlab phase1 topology and writes them to a CSV file.

Usage (from project root):
    python3 -m telemetry.collector

The module can also be imported safely; collection only starts when
the script is executed directly.
"""

import csv
import logging
import subprocess
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("telemetry.collector")

# ---------------------------------------------------------------------------
# Node topology: name → (domain, role, [interfaces])
# Mirrors the labels defined in phase1.clab.yml
# ---------------------------------------------------------------------------
NODE_TOPOLOGY = {
    "O1":   ("optical",     "optical-node", ["eth1"]),
    "O2":   ("optical",     "optical-node", ["eth1", "eth2"]),
    "R1":   ("ip-mpls",     "router",       ["eth1", "eth2"]),
    "R2":   ("ip-mpls",     "router",       ["eth1", "eth2"]),
    "SW1":  ("datacentre",  "switch",       ["eth1", "eth2"]),
    "APP1": ("application", "application",  ["eth1"]),
}

CONTAINER_PREFIX = "clab-phase1"

# Output path is relative to the project root (where you run the script from).
OUTPUT_FILE = Path("telemetry/data/normal_telemetry.csv")

# Collection parameters
COLLECTION_DURATION_SECONDS = 300
POLL_INTERVAL_SECONDS = 5

# Column order for the CSV
FIELDNAMES = [
    "timestamp",
    "node",
    "domain",
    "role",
    "interface",
    "fault_label",
    "cpu_load",
    "memory_available_kb",
    "rx_packets",
    "tx_packets",
    "rx_errors",
    "tx_errors",
]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def docker_exec(node: str, command: str) -> str:
    """Run a shell command inside a container and return stdout."""
    container = f"{CONTAINER_PREFIX}-{node}"
    try:
        result = subprocess.run(
            ["docker", "exec", container, "sh", "-c", command],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0 and result.stderr:
            log.debug(
                "docker exec [%s] stderr: %s", container, result.stderr.strip()
            )
        return result.stdout.strip()
    except subprocess.TimeoutExpired:
        log.warning("docker exec timed out on node %s", node)
        return ""
    except FileNotFoundError:
        log.error("'docker' command not found. Is Docker installed?")
        return ""


def read_int_metric(node: str, path: str) -> int:
    """Read a single integer from a file inside a container."""
    raw = docker_exec(node, f"cat {path} 2>/dev/null")
    try:
        return int(raw)
    except (ValueError, TypeError):
        return 0


# ---------------------------------------------------------------------------
# Metric collection
# ---------------------------------------------------------------------------

def collect_metrics(fault_label: str = "normal") -> list[dict]:
    """
    Collect one snapshot of metrics from all nodes and interfaces.

    Returns a list of dicts, one per (node, interface) combination.
    """
    rows = []

    for node, (domain, role, interfaces) in NODE_TOPOLOGY.items():
        timestamp = datetime.now().isoformat()

        # CPU: 1-minute load average
        load_output = docker_exec(node, "cat /proc/loadavg").split()
        cpu_load = load_output[0] if load_output else ""

        # Memory: MemAvailable in kB
        memory = docker_exec(
            node,
            "awk '/MemAvailable/ {print $2}' /proc/meminfo",
        )

        if not cpu_load:
            log.warning("Could not read CPU load from node %s", node)
        if not memory:
            log.warning("Could not read memory from node %s", node)

        for interface in interfaces:
            base = f"/sys/class/net/{interface}/statistics"

            rows.append({
                "timestamp":           timestamp,
                "node":                node,
                "domain":              domain,
                "role":                role,
                "interface":           interface,
                "fault_label":         fault_label,
                "cpu_load":            cpu_load if cpu_load else 0,
                "memory_available_kb": memory if memory else 0,
                "rx_packets":          read_int_metric(node, f"{base}/rx_packets"),
                "tx_packets":          read_int_metric(node, f"{base}/tx_packets"),
                "rx_errors":           read_int_metric(node, f"{base}/rx_errors"),
                "tx_errors":           read_int_metric(node, f"{base}/tx_errors"),
            })

    return rows


# ---------------------------------------------------------------------------
# Main collection loop
# ---------------------------------------------------------------------------

def run_collection(
    output_file: Path = OUTPUT_FILE,
    duration: int = COLLECTION_DURATION_SECONDS,
    interval: int = POLL_INTERVAL_SECONDS,
    fault_label: str = "normal",
) -> None:
    """
    Collect telemetry for `duration` seconds and write to `output_file`.

    The file is opened in append mode so that existing data is preserved.
    Pass mode='w' intentionally by calling with a fresh output path for
    each experiment.
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    file_exists = output_file.exists()

    log.info(
        "Starting normal telemetry collection → %s  "
        "(duration=%ds, interval=%ds)",
        output_file,
        duration,
        interval,
    )

    with open(output_file, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)

        # Write header only when creating a new file
        if not file_exists:
            writer.writeheader()

        start_time = time.time()
        rounds = 0

        while time.time() - start_time < duration:
            rows = collect_metrics(fault_label=fault_label)
            writer.writerows(rows)
            fh.flush()
            rounds += 1
            elapsed = time.time() - start_time
            log.info("Round %d — %d records written (%.0fs elapsed)", rounds, len(rows), elapsed)
            time.sleep(interval)

    log.info("Collection complete. Saved to %s", output_file)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_collection()
