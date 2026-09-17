"""
Fault telemetry collector.

A thin wrapper around telemetry.collector.run_collection that passes
a non-normal fault_label so that fault conditions are recorded in the
data.  The fault itself must be injected externally (via the experiment
runner) before this collector is started.

Usage (from project root):
    python3 -m telemetry.fault_collector --label packet_loss_30 \
            --output telemetry/data/fault_packet_loss_30.csv

The module can be imported safely; collection only starts when executed
directly.
"""

import argparse
import logging
from pathlib import Path

from telemetry.collector import run_collection, COLLECTION_DURATION_SECONDS, POLL_INTERVAL_SECONDS

log = logging.getLogger("telemetry.fault_collector")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect telemetry during an active fault experiment."
    )
    parser.add_argument(
        "--label",
        default="packet_loss_30",
        help="Fault label to embed in every row (e.g. packet_loss_30).",
    )
    parser.add_argument(
        "--output",
        default="telemetry/data/fault_packet_loss_30.csv",
        help="Output CSV path (relative to project root).",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=COLLECTION_DURATION_SECONDS,
        help="Collection duration in seconds.",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=POLL_INTERVAL_SECONDS,
        help="Poll interval in seconds.",
    )

    args = parser.parse_args()

    log.info(
        "Fault collector starting — label='%s', output='%s'",
        args.label,
        args.output,
    )

    run_collection(
        output_file=Path(args.output),
        duration=args.duration,
        interval=args.interval,
        fault_label=args.label,
    )


if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
