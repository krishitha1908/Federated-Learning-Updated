"""
Network measurement utilities.

Performs active measurements (ping) from a source container to a
destination IP and returns structured results.

Alpine Linux ping output format:
    PING 10.0.5.2 (10.0.5.2): 56 data bytes
    ...
    --- 10.0.5.2 ping statistics ---
    10 packets transmitted, 7 packets received, 30% packet loss
    round-trip min/avg/max = 0.123/0.456/0.789 ms

Usage:
    from telemetry.network_measurement import measure_network
    result = measure_network()

    python3 -m telemetry.network_measurement
"""

import logging
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

log = logging.getLogger("telemetry.network_measurement")

# Default source container and destination IP (O1 → APP1)
DEFAULT_SOURCE_CONTAINER = "clab-phase1-O1"
DEFAULT_DESTINATION_IP = "10.0.5.2"
DEFAULT_PING_COUNT = 10
DEFAULT_PING_TIMEOUT = 2  # seconds per ping (-W flag)


@dataclass
class MeasurementResult:
    """Structured result of a single ping measurement."""
    timestamp: str
    source: str
    destination: str
    packet_loss_pct: float          # -1.0 if measurement failed
    avg_latency_ms: float           # -1.0 if measurement failed
    min_latency_ms: float           # -1.0 if measurement failed
    max_latency_ms: float           # -1.0 if measurement failed
    packets_transmitted: int        # 0 if measurement failed
    packets_received: int           # 0 if measurement failed
    raw_output: str = field(repr=False, default="")
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None and self.packet_loss_pct >= 0


def measure_network(
    source: str = DEFAULT_SOURCE_CONTAINER,
    destination: str = DEFAULT_DESTINATION_IP,
    count: int = DEFAULT_PING_COUNT,
    timeout: int = DEFAULT_PING_TIMEOUT,
) -> MeasurementResult:
    """
    Run a ping from `source` container to `destination` IP.

    Returns a MeasurementResult.  All numeric fields are -1 on failure;
    check result.success or result.error before using the values.
    """
    timestamp = datetime.now().isoformat()

    def _fail(msg: str) -> MeasurementResult:
        log.warning("Measurement failed: %s", msg)
        return MeasurementResult(
            timestamp=timestamp,
            source=source,
            destination=destination,
            packet_loss_pct=-1.0,
            avg_latency_ms=-1.0,
            min_latency_ms=-1.0,
            max_latency_ms=-1.0,
            packets_transmitted=0,
            packets_received=0,
            error=msg,
        )

    command = [
        "docker", "exec", source,
        "ping", "-W", str(timeout), "-c", str(count), destination,
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=count * (timeout + 2),  # generous overall timeout
        )
    except subprocess.TimeoutExpired:
        return _fail(f"ping command timed out after {count * (timeout + 2)}s")
    except FileNotFoundError:
        return _fail("'docker' command not found")

    output = result.stdout + result.stderr

    if not output.strip():
        return _fail("ping produced no output — is the container running?")

    # --- Parse packet loss --------------------------------------------------
    # Alpine: "10 packets transmitted, 7 packets received, 30% packet loss"
    loss_match = re.search(r"(\d+(?:\.\d+)?)%\s+packet loss", output)
    tx_match   = re.search(r"(\d+)\s+packets transmitted", output)
    rx_match   = re.search(r"(\d+)\s+packets received",    output)

    if not loss_match:
        return _fail(f"Could not parse packet loss from ping output:\n{output}")

    packet_loss = float(loss_match.group(1))
    tx = int(tx_match.group(1)) if tx_match else 0
    rx = int(rx_match.group(1)) if rx_match else 0

    # --- Parse latency ------------------------------------------------------
    # Alpine: "round-trip min/avg/max = 0.123/0.456/0.789 ms"
    lat_match = re.search(
        r"round-trip\s+min/avg/max\s*=\s*([\d.]+)/([\d.]+)/([\d.]+)",
        output,
    )

    if lat_match:
        min_ms  = float(lat_match.group(1))
        avg_ms  = float(lat_match.group(2))
        max_ms  = float(lat_match.group(3))
    else:
        # 100% packet loss — no RTT stats in output; that is expected
        min_ms = avg_ms = max_ms = -1.0
        if packet_loss < 100:
            log.warning(
                "Could not parse RTT stats despite %.0f%% loss — "
                "raw output:\n%s",
                packet_loss,
                output,
            )

    measurement = MeasurementResult(
        timestamp=timestamp,
        source=source,
        destination=destination,
        packet_loss_pct=packet_loss,
        avg_latency_ms=avg_ms,
        min_latency_ms=min_ms,
        max_latency_ms=max_ms,
        packets_transmitted=tx,
        packets_received=rx,
        raw_output=output,
    )

    log.info(
        "Ping %s→%s: loss=%.0f%% avg=%.3fms min=%.3fms max=%.3fms",
        source, destination,
        measurement.packet_loss_pct,
        measurement.avg_latency_ms,
        measurement.min_latency_ms,
        measurement.max_latency_ms,
    )

    return measurement


if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    m = measure_network()
    print(f"Timestamp:          {m.timestamp}")
    print(f"Source:             {m.source}")
    print(f"Destination:        {m.destination}")
    print(f"Packet loss:        {m.packet_loss_pct}%")
    print(f"Avg latency:        {m.avg_latency_ms} ms")
    print(f"Min latency:        {m.min_latency_ms} ms")
    print(f"Max latency:        {m.max_latency_ms} ms")
    print(f"Packets TX/RX:      {m.packets_transmitted}/{m.packets_received}")
    if m.error:
        print(f"Error:              {m.error}")
