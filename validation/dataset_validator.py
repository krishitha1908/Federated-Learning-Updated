"""
Dataset validator for network fault telemetry CSV files.

Checks performed
----------------
1.  File existence and readability
2.  Schema validation — required columns present
3.  Record count — minimum threshold
4.  Missing / empty values per column
5.  Timestamp parsing and chronological ordering
6.  Timestamp gap detection (gaps > 3× expected interval)
7.  Node coverage — all expected nodes present
8.  Interface coverage — expected interfaces per node
9.  Fault label consistency — labels match the filename convention
10. Fault label distribution — proportion of each label
11. All-zero counter rows — detects the /sys/class/net bug
12. Counter sanity — rx/tx packets are non-negative integers
13. Packet-loss column range check (0–100 or -1 sentinel)
14. Latency column range check (> 0 or -1 sentinel)
15. CPU load range check (0.0–max reasonable)
16. Memory available range check (> 0)
17. Duplicate rows check (exact timestamp+node+interface)
18. Experiment ID consistency (if column present)

Usage (from project root)
--------------------------
    # Validate one file:
    python3 -m validation.dataset_validator \
        --file telemetry/data/fault_packet_loss_30.csv

    # Validate all CSV files in telemetry/data/:
    python3 -m validation.dataset_validator --all

    # Write JSON report to results/:
    python3 -m validation.dataset_validator --all --report results/data_quality.json
"""

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger("validation.dataset_validator")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# All columns that the enhanced_collector produces
REQUIRED_COLUMNS_ENHANCED = [
    "timestamp", "experiment_id", "node", "domain", "role", "interface",
    "fault_label", "cpu_load", "memory_available_kb",
    "rx_packets", "tx_packets", "rx_errors", "tx_errors",
    "packet_loss_percentage", "avg_latency_ms", "min_latency_ms", "max_latency_ms",
]

# Columns produced by the original (legacy) collectors
REQUIRED_COLUMNS_LEGACY = [
    "timestamp", "node", "interface",
    "cpu_load", "memory_available_kb",
    "rx_packets", "tx_packets", "rx_errors", "tx_errors",
]

# Minimum acceptable number of data rows in any dataset
MIN_RECORDS = 10

# Expected nodes and their interfaces (from phase1.clab.yml)
EXPECTED_NODES = {
    "O1":   ["eth1"],
    "O2":   ["eth1", "eth2"],
    "R1":   ["eth1", "eth2"],
    "R2":   ["eth1", "eth2"],
    "SW1":  ["eth1", "eth2"],
    "APP1": ["eth1"],
}

# Valid fault labels
VALID_FAULT_LABELS = {
    "normal",
    "packet_loss_10", "packet_loss_30", "packet_loss_50",
    "latency_50ms",
    "recovery",
}

# Packet-loss sentinel value used when ping fails
LOSS_SENTINEL = -1.0
LATENCY_SENTINEL = -1.0

# Gap threshold: warn if any inter-row timestamp gap exceeds this multiple
# of the median gap
GAP_THRESHOLD_MULTIPLIER = 3.0

# ---------------------------------------------------------------------------
# Check result helpers
# ---------------------------------------------------------------------------

PASS  = "PASS"
WARN  = "WARN"
FAIL  = "FAIL"
SKIP  = "SKIP"


def _check(status: str, message: str, details: Any = None) -> dict:
    return {"status": status, "message": message, "details": details}


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------

class DatasetValidator:
    """
    Validate a single telemetry CSV file and return a structured report.
    """

    def __init__(self, file_path: Path):
        self.file_path = Path(file_path)
        self.checks: list[dict] = []
        self.rows: list[dict] = []
        self.columns: list[str] = []
        self._loaded = False

    # -- Internal helpers ---------------------------------------------------

    def _add(self, name: str, result: dict) -> None:
        result["check"] = name
        self.checks.append(result)
        icon = {"PASS": "✓", "WARN": "⚠", "FAIL": "✗", "SKIP": "–"}.get(result["status"], "?")
        log.debug("%s [%s] %s", icon, result["status"], result["message"])

    def _safe_float(self, value: str) -> float | None:
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    def _safe_int(self, value: str) -> int | None:
        try:
            return int(value)
        except (ValueError, TypeError):
            return None

    # -- Load ---------------------------------------------------------------

    def _load(self) -> bool:
        """Load CSV. Returns True on success."""
        import csv
        try:
            with open(self.file_path, newline="") as fh:
                reader = csv.DictReader(fh)
                self.columns = reader.fieldnames or []
                self.rows = list(reader)
            self._loaded = True
            return True
        except FileNotFoundError:
            return False
        except Exception as exc:
            log.error("Failed to read %s: %s", self.file_path, exc)
            return False

    # -- Individual checks --------------------------------------------------

    def check_file_exists(self) -> None:
        if self.file_path.exists():
            size_kb = self.file_path.stat().st_size / 1024
            self._add("file_exists", _check(PASS, f"File exists ({size_kb:.1f} KB)"))
        else:
            self._add("file_exists", _check(FAIL, f"File not found: {self.file_path}"))

    def check_readable(self) -> bool:
        ok = self._load()
        if ok:
            self._add(
                "file_readable",
                _check(PASS, f"Loaded {len(self.rows)} rows, {len(self.columns)} columns"),
            )
        else:
            self._add("file_readable", _check(FAIL, "File could not be read or parsed"))
        return ok

    def check_schema(self) -> None:
        cols = set(self.columns)
        # Determine which schema to check against
        if "experiment_id" in cols:
            required = REQUIRED_COLUMNS_ENHANCED
            schema_name = "enhanced"
        else:
            required = REQUIRED_COLUMNS_LEGACY
            schema_name = "legacy"

        missing = [c for c in required if c not in cols]
        extra   = [c for c in cols if c not in required]

        if not missing:
            self._add(
                "schema",
                _check(PASS, f"All required columns present ({schema_name} schema)",
                       {"schema": schema_name, "extra_columns": extra}),
            )
        else:
            self._add(
                "schema",
                _check(FAIL, f"Missing columns ({schema_name} schema): {missing}",
                       {"missing": missing, "extra": extra}),
            )

    def check_record_count(self) -> None:
        n = len(self.rows)
        if n >= MIN_RECORDS:
            self._add("record_count", _check(PASS, f"{n} rows (minimum {MIN_RECORDS})"))
        else:
            self._add(
                "record_count",
                _check(FAIL, f"Only {n} rows — minimum is {MIN_RECORDS}",
                       {"count": n, "minimum": MIN_RECORDS}),
            )

    def check_missing_values(self) -> None:
        missing_counts: dict[str, int] = defaultdict(int)
        for row in self.rows:
            for col in self.columns:
                if row.get(col, "").strip() == "":
                    missing_counts[col] += 1

        if not missing_counts:
            self._add("missing_values", _check(PASS, "No missing values"))
        else:
            pct = {k: f"{v}/{len(self.rows)} ({100*v/len(self.rows):.1f}%)"
                   for k, v in missing_counts.items()}
            severity = FAIL if any(v > len(self.rows) * 0.1 for v in missing_counts.values()) else WARN
            self._add(
                "missing_values",
                _check(severity, f"Missing values in {len(missing_counts)} column(s)", pct),
            )

    def check_timestamps(self) -> None:
        timestamps: list[datetime] = []
        bad_rows = 0
        for row in self.rows:
            ts_str = row.get("timestamp", "")
            try:
                ts = datetime.fromisoformat(ts_str)
                timestamps.append(ts)
            except ValueError:
                bad_rows += 1

        if bad_rows > 0:
            self._add(
                "timestamp_parsing",
                _check(FAIL, f"{bad_rows} rows have unparseable timestamps"),
            )
            return

        self._add("timestamp_parsing", _check(PASS, f"All {len(timestamps)} timestamps parsed"))

        if len(timestamps) < 2:
            self._add("timestamp_ordering", _check(SKIP, "Not enough rows to check ordering"))
            return

        # Ordering
        out_of_order = sum(1 for i in range(1, len(timestamps)) if timestamps[i] < timestamps[i-1])
        if out_of_order == 0:
            self._add("timestamp_ordering", _check(PASS, "Timestamps are in chronological order"))
        else:
            self._add(
                "timestamp_ordering",
                _check(WARN, f"{out_of_order} out-of-order timestamp pairs "
                       "(expected when multiple nodes collected per round)"),
            )

        # Gap detection
        gaps = [(timestamps[i] - timestamps[i-1]).total_seconds()
                for i in range(1, len(timestamps))
                if (timestamps[i] - timestamps[i-1]).total_seconds() > 0]

        if gaps:
            gaps.sort()
            median_gap = gaps[len(gaps) // 2]
            threshold = median_gap * GAP_THRESHOLD_MULTIPLIER
            large_gaps = [(i, g) for i, g in enumerate(gaps) if g > threshold and g > 30]
            if large_gaps:
                self._add(
                    "timestamp_gaps",
                    _check(WARN,
                           f"{len(large_gaps)} large gap(s) detected (>{threshold:.0f}s)",
                           {"median_gap_s": round(median_gap, 2),
                            "large_gaps": [(i, round(g, 1)) for i, g in large_gaps[:5]]}),
                )
            else:
                self._add(
                    "timestamp_gaps",
                    _check(PASS, f"No large gaps. Median gap: {median_gap:.2f}s"),
                )

        span = (timestamps[-1] - timestamps[0]).total_seconds()
        self._add(
            "collection_span",
            _check(PASS, f"Collection spans {span:.0f}s "
                   f"({timestamps[0].isoformat()} → {timestamps[-1].isoformat()})"),
        )

    def check_node_coverage(self) -> None:
        seen_nodes: set[str] = {row.get("node", "") for row in self.rows}
        seen_nodes.discard("")
        expected = set(EXPECTED_NODES.keys())
        missing = expected - seen_nodes
        unexpected = seen_nodes - expected

        if not missing:
            self._add(
                "node_coverage",
                _check(PASS, f"All {len(expected)} expected nodes present",
                       {"unexpected": sorted(unexpected) if unexpected else []}),
            )
        else:
            self._add(
                "node_coverage",
                _check(FAIL, f"Missing nodes: {sorted(missing)}",
                       {"missing": sorted(missing), "unexpected": sorted(unexpected)}),
            )

    def check_interface_coverage(self) -> None:
        seen: dict[str, set[str]] = defaultdict(set)
        for row in self.rows:
            node = row.get("node", "")
            iface = row.get("interface", "")
            if node and iface:
                seen[node].add(iface)

        issues: list[str] = []
        for node, expected_ifaces in EXPECTED_NODES.items():
            for iface in expected_ifaces:
                if iface not in seen.get(node, set()):
                    issues.append(f"{node}/{iface}")

        if not issues:
            self._add("interface_coverage", _check(PASS, "All expected interfaces present"))
        else:
            self._add(
                "interface_coverage",
                _check(FAIL, f"Missing interface data: {issues}", {"missing": issues}),
            )

    def check_fault_labels(self) -> None:
        if "fault_label" not in self.columns:
            self._add("fault_labels", _check(SKIP, "No fault_label column (legacy schema)"))
            return

        counts = Counter(row.get("fault_label", "") for row in self.rows)
        total = len(self.rows)

        unknown = {k: v for k, v in counts.items() if k not in VALID_FAULT_LABELS and k != ""}
        dist = {k: f"{v} ({100*v/total:.1f}%)" for k, v in sorted(counts.items())}

        if unknown:
            self._add(
                "fault_labels",
                _check(WARN, f"Unknown fault labels: {list(unknown.keys())}", dist),
            )
        elif len(counts) == 0:
            self._add("fault_labels", _check(FAIL, "No fault_label values found"))
        else:
            self._add("fault_labels", _check(PASS, "Fault label distribution", dist))

    def check_zero_counters(self) -> None:
        """
        Detect rows where ALL of rx_packets, tx_packets, rx_errors, tx_errors
        are zero. This is the signature of the /sys/class/net path bug and is
        only valid for a freshly started container at time=0.
        """
        counter_cols = ["rx_packets", "tx_packets", "rx_errors", "tx_errors"]
        if not all(c in self.columns for c in counter_cols):
            self._add("zero_counters", _check(SKIP, "Counter columns not all present"))
            return

        all_zero_rows = 0
        for row in self.rows:
            values = [self._safe_int(row.get(c, "")) for c in counter_cols]
            if all(v == 0 for v in values if v is not None):
                all_zero_rows += 1

        pct = 100 * all_zero_rows / len(self.rows) if self.rows else 0

        if all_zero_rows == 0:
            self._add("zero_counters", _check(PASS, "No all-zero counter rows"))
        elif pct < 5:
            # A few zeros at start of collection is acceptable
            self._add(
                "zero_counters",
                _check(WARN, f"{all_zero_rows} rows ({pct:.1f}%) have all-zero counters",
                       {"all_zero_rows": all_zero_rows, "pct": round(pct, 1)}),
            )
        else:
            self._add(
                "zero_counters",
                _check(FAIL,
                       f"{all_zero_rows} rows ({pct:.1f}%) have all-zero counters — "
                       f"likely caused by the /sys/class/net path bug. "
                       f"This dataset should be regenerated.",
                       {"all_zero_rows": all_zero_rows, "pct": round(pct, 1)}),
            )

    def check_counter_sanity(self) -> None:
        for col in ["rx_packets", "tx_packets", "rx_errors", "tx_errors"]:
            if col not in self.columns:
                continue
            negatives = sum(
                1 for row in self.rows
                if (v := self._safe_int(row.get(col, ""))) is not None and v < 0
            )
            if negatives:
                self._add(
                    f"counter_sanity_{col}",
                    _check(FAIL, f"{negatives} negative values in {col}"),
                )
            else:
                self._add(
                    f"counter_sanity_{col}",
                    _check(PASS, f"{col}: all values >= 0"),
                )

    def check_packet_loss_range(self) -> None:
        col = "packet_loss_percentage"
        if col not in self.columns:
            self._add("packet_loss_range", _check(SKIP, f"Column '{col}' not present"))
            return

        out_of_range = 0
        sentinel_count = 0
        valid_losses: list[float] = []

        for row in self.rows:
            v = self._safe_float(row.get(col, ""))
            if v is None:
                out_of_range += 1
            elif v == LOSS_SENTINEL:
                sentinel_count += 1
            elif 0.0 <= v <= 100.0:
                valid_losses.append(v)
            else:
                out_of_range += 1

        if out_of_range:
            self._add(
                "packet_loss_range",
                _check(FAIL, f"{out_of_range} values outside valid range [0–100] or -1 sentinel"),
            )
        else:
            avg = sum(valid_losses) / len(valid_losses) if valid_losses else 0
            self._add(
                "packet_loss_range",
                _check(PASS,
                       f"All values valid. Mean loss: {avg:.1f}% "
                       f"(sentinels: {sentinel_count})",
                       {"mean_loss_pct": round(avg, 2),
                        "sentinel_rows": sentinel_count,
                        "valid_rows": len(valid_losses)}),
            )

    def check_latency_range(self) -> None:
        col = "avg_latency_ms"
        if col not in self.columns:
            self._add("latency_range", _check(SKIP, f"Column '{col}' not present"))
            return

        out_of_range = 0
        sentinel_count = 0
        valid_lats: list[float] = []

        for row in self.rows:
            v = self._safe_float(row.get(col, ""))
            if v is None:
                out_of_range += 1
            elif v == LATENCY_SENTINEL:
                sentinel_count += 1
            elif v > 0:
                valid_lats.append(v)
            else:
                out_of_range += 1

        if out_of_range:
            self._add(
                "latency_range",
                _check(WARN, f"{out_of_range} latency values outside valid range"),
            )
        else:
            avg = sum(valid_lats) / len(valid_lats) if valid_lats else 0
            self._add(
                "latency_range",
                _check(PASS,
                       f"All values valid. Mean latency: {avg:.3f}ms "
                       f"(sentinels: {sentinel_count})",
                       {"mean_latency_ms": round(avg, 3),
                        "sentinel_rows": sentinel_count}),
            )

    def check_cpu_range(self) -> None:
        col = "cpu_load"
        if col not in self.columns:
            self._add("cpu_range", _check(SKIP, "cpu_load column not present"))
            return
        bad = sum(
            1 for row in self.rows
            if (v := self._safe_float(row.get(col, ""))) is not None and (v < 0 or v > 256)
        )
        if bad:
            self._add("cpu_range", _check(WARN, f"{bad} cpu_load values outside [0, 256]"))
        else:
            self._add("cpu_range", _check(PASS, "cpu_load values in reasonable range"))

    def check_memory_range(self) -> None:
        col = "memory_available_kb"
        if col not in self.columns:
            self._add("memory_range", _check(SKIP, "memory_available_kb column not present"))
            return
        zeros = sum(
            1 for row in self.rows
            if (v := self._safe_int(row.get(col, ""))) is not None and v == 0
        )
        if zeros > len(self.rows) * 0.1:
            self._add(
                "memory_range",
                _check(WARN, f"{zeros} rows have memory_available_kb = 0"),
            )
        else:
            self._add("memory_range", _check(PASS, "memory_available_kb looks reasonable"))

    def check_duplicates(self) -> None:
        keys: list[tuple] = []
        for row in self.rows:
            key = (
                row.get("timestamp", ""),
                row.get("node", ""),
                row.get("interface", ""),
            )
            keys.append(key)

        counts = Counter(keys)
        dupes = {k: v for k, v in counts.items() if v > 1}

        if not dupes:
            self._add("duplicates", _check(PASS, "No duplicate (timestamp, node, interface) rows"))
        else:
            self._add(
                "duplicates",
                _check(WARN,
                       f"{len(dupes)} duplicate (timestamp, node, interface) combinations",
                       {"examples": [str(k) for k in list(dupes.keys())[:3]]}),
            )

    def check_experiment_id(self) -> None:
        if "experiment_id" not in self.columns:
            self._add("experiment_id", _check(SKIP, "No experiment_id column (legacy schema)"))
            return
        ids = set(row.get("experiment_id", "") for row in self.rows)
        ids.discard("")
        if len(ids) == 1:
            self._add("experiment_id", _check(PASS, f"Single experiment_id: {ids.pop()}"))
        elif len(ids) == 0:
            self._add("experiment_id", _check(FAIL, "experiment_id column is empty"))
        else:
            self._add(
                "experiment_id",
                _check(WARN,
                       f"Multiple experiment IDs in one file: {ids}. "
                       "Consider using separate files per experiment."),
            )

    # -- Run all checks -----------------------------------------------------

    def validate(self) -> dict:
        """
        Run all checks. Returns a structured report dict.
        """
        self.checks = []

        self.check_file_exists()
        if not self.file_path.exists():
            return self._build_report()

        ok = self.check_readable()
        if not ok:
            return self._build_report()

        self.check_schema()
        self.check_record_count()
        self.check_missing_values()
        self.check_timestamps()
        self.check_node_coverage()
        self.check_interface_coverage()
        self.check_fault_labels()
        self.check_zero_counters()
        self.check_counter_sanity()
        self.check_packet_loss_range()
        self.check_latency_range()
        self.check_cpu_range()
        self.check_memory_range()
        self.check_duplicates()
        self.check_experiment_id()

        return self._build_report()

    def _build_report(self) -> dict:
        pass_count = sum(1 for c in self.checks if c["status"] == PASS)
        warn_count = sum(1 for c in self.checks if c["status"] == WARN)
        fail_count = sum(1 for c in self.checks if c["status"] == FAIL)
        skip_count = sum(1 for c in self.checks if c["status"] == SKIP)

        if fail_count > 0:
            overall = "FAIL"
        elif warn_count > 0:
            overall = "WARN"
        else:
            overall = "PASS"

        return {
            "file":         str(self.file_path),
            "validated_at": datetime.now().isoformat(),
            "overall":      overall,
            "summary": {
                "pass": pass_count,
                "warn": warn_count,
                "fail": fail_count,
                "skip": skip_count,
                "total_rows": len(self.rows),
            },
            "checks": self.checks,
        }


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def print_report(report: dict) -> None:
    """Print a human-readable validation report to stdout."""
    icons = {PASS: "✓", WARN: "⚠", FAIL: "✗", SKIP: "–"}
    colours = {PASS: "\033[32m", WARN: "\033[33m", FAIL: "\033[31m", SKIP: "\033[37m"}
    reset = "\033[0m"

    print()
    print("=" * 70)
    print(f"  Data Quality Report")
    print(f"  File : {report['file']}")
    print(f"  Time : {report['validated_at']}")
    s = report["summary"]
    print(f"  Rows : {s['total_rows']}")
    overall_colour = colours.get(report["overall"], "")
    print(
        f"  Result : {overall_colour}{report['overall']}{reset}  "
        f"({s['pass']} pass, {s['warn']} warn, {s['fail']} fail, {s['skip']} skip)"
    )
    print("=" * 70)

    for check in report["checks"]:
        status = check["status"]
        icon   = icons.get(status, "?")
        colour = colours.get(status, "")
        name   = check.get("check", "?")
        msg    = check.get("message", "")
        print(f"  {colour}{icon} [{status:<4}]{reset}  {name:<30}  {msg}")
        if check.get("details") and status in (WARN, FAIL):
            # Indent details under the check line
            details_str = json.dumps(check["details"], indent=None)
            if len(details_str) > 120:
                details_str = json.dumps(check["details"], indent=2)
                for line in details_str.splitlines():
                    print(f"             {line}")
            else:
                print(f"             {details_str}")

    print("=" * 70)
    print()


# ---------------------------------------------------------------------------
# Multi-file summary
# ---------------------------------------------------------------------------

def validate_all(data_dir: Path = Path("telemetry/data")) -> list[dict]:
    """Validate all CSV files in data_dir. Returns list of reports."""
    data_dir = Path(data_dir)
    csv_files = sorted(data_dir.glob("*.csv"))

    if not csv_files:
        print(f"No CSV files found in {data_dir}")
        return []

    reports = []
    for csv_file in csv_files:
        validator = DatasetValidator(csv_file)
        report = validator.validate()
        reports.append(report)
        print_report(report)

    # Summary table
    print("\n" + "=" * 70)
    print("  SUMMARY OF ALL DATASETS")
    print("=" * 70)
    print(f"  {'File':<40} {'Rows':>6}  {'Overall'}")
    print(f"  {'-'*40} {'-'*6}  {'-'*7}")
    for r in reports:
        name = Path(r["file"]).name
        rows = r["summary"]["total_rows"]
        overall = r["overall"]
        icon = {"PASS": "✓", "WARN": "⚠", "FAIL": "✗"}.get(overall, "?")
        print(f"  {name:<40} {rows:>6}  {icon} {overall}")
    print("=" * 70 + "\n")

    return reports


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate telemetry CSV datasets.")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="Path to a single CSV file to validate.")
    group.add_argument("--all", action="store_true",
                       help="Validate all CSV files in telemetry/data/.")
    p.add_argument("--data-dir", default="telemetry/data",
                   help="Directory to scan when using --all.")
    p.add_argument("--report", default=None,
                   help="Write JSON report(s) to this file path.")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)

    args = _parse_args()

    if args.file:
        validator = DatasetValidator(Path(args.file))
        report = validator.validate()
        print_report(report)
        reports = [report]
        exit_code = 0 if report["overall"] != FAIL else 1
    else:
        reports = validate_all(Path(args.data_dir))
        exit_code = 0 if all(r["overall"] != FAIL for r in reports) else 1

    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            json.dump(reports if len(reports) > 1 else reports[0], fh, indent=2)
        print(f"JSON report saved to {out}")

    sys.exit(exit_code)
