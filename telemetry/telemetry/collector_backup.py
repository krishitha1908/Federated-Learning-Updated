import csv
import subprocess
import time
from datetime import datetime

NODES = {
    "O1": ["eth1"],
    "O2": ["eth1", "eth2"],
    "R1": ["eth1", "eth2"],
    "R2": ["eth1", "eth2"],
    "SW1": ["eth1", "eth2"],
    "APP1": ["eth1"],
}

OUTPUT_FILE = "telemetry/data/normal_telemetry.csv"


def docker_exec(node, command):
    container = f"clab-phase1-{node}"

    result = subprocess.run(
        ["docker", "exec", container, "sh", "-c", command],
        capture_output=True,
        text=True
    )

    return result.stdout.strip()


def get_metric(node, path):
    value = docker_exec(node, f"cat {path} 2>/dev/null")

    try:
        return int(value)
    except ValueError:
        return 0


def collect_metrics():
    rows = []

    for node, interfaces in NODES.items():

        timestamp = datetime.now().isoformat()

        load = docker_exec(node, "cat /proc/loadavg").split()
        cpu_load = load[0] if load else "0"

        memory = docker_exec(
            node,
            "awk '/MemAvailable/ {print $2}' /proc/meminfo"
        )

        for interface in interfaces:

            base = f"/sys/class/net/{interface}/statistics"

            rows.append({
                "timestamp": timestamp,
                "node": node,
                "interface": interface,
                "cpu_load": cpu_load,
                "memory_available_kb": memory,
                "rx_packets": get_metric(
                    node, f"{base}/rx_packets"
                ),
                "tx_packets": get_metric(
                    node, f"{base}/tx_packets"
                ),
                "rx_errors": get_metric(
                    node, f"{base}/rx_errors"
                ),
                "tx_errors": get_metric(
                    node, f"{base}/tx_errors"
                ),
            })

    return rows


with open(OUTPUT_FILE, "w", newline="") as file:

    fieldnames = [
        "timestamp",
        "node",
        "interface",
        "cpu_load",
        "memory_available_kb",
        "rx_packets",
        "tx_packets",
        "rx_errors",
        "tx_errors",
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    print("Collecting normal telemetry for 300 seconds...")

    start_time = time.time()

    while time.time() - start_time < 300:

        rows = collect_metrics()
        writer.writerows(rows)

        file.flush()

        print(f"Collected telemetry at {datetime.now()}")

        time.sleep(5)

print("Telemetry collection completed.")
print(f"Saved to {OUTPUT_FILE}")
