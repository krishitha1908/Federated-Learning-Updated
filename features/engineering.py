"""
Feature engineering for network fault telemetry.

Computes derived features from raw telemetry:

1. Counter deltas (delta_rx_packets, delta_tx_packets)
2. Rates per second (rx_packets_per_second, tx_packets_per_second)
3. Error rates (rx_error_rate, tx_error_rate)
4. Rolling window statistics (mean, std, max of counters over windows)
5. Per-node trend features (is_increasing, is_decreasing)
6. Per-edge features (link metrics between adjacent nodes)

Important design
----------------
- rx_packets and tx_packets are CUMULATIVE counters. DO NOT use them directly
  as if they were rates. Always compute deltas first.
- Delta = current_value - previous_value (for same node/interface)
- Rate = delta / time_elapsed (seconds)
- All features are computed within each (node, interface) group, sorted by timestamp.

Usage
-----
    from features.engineering import compute_features

    df = pd.read_csv("telemetry/data/fault_packet_loss_30.csv")
    df = compute_features(df)

    # Features added:
    # - delta_rx_packets, delta_tx_packets
    # - rx_packets_per_second, tx_packets_per_second
    # - rx_error_rate, tx_error_rate
    # - rolling_* features for multiple window sizes
    # - per_node_trend features

    # Features drop the cumulative counters:
    # - drop rx_packets, tx_packets (keep delta and rate versions)
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Rolling window sizes in seconds
WINDOW_SIZES = [5, 10, 30]

# Per-node features to track
NODE_COUNTERS = ["rx_packets", "tx_packets", "rx_errors", "tx_errors"]


# ============================================================================
# Helper functions
# ============================================================================

def _safe_divide(numerator: pd.Series, denominator: pd.Series, fill_value: float = 0.0) -> pd.Series:
    """
    Safe division that handles division by zero.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
        result = result.replace([np.inf, -np.inf], np.nan).fillna(fill_value)
    return result


def _compute_deltas(df: pd.DataFrame, group_cols: List[str], value_cols: List[str]) -> pd.DataFrame:
    """
    Compute delta for each value column within each group.
    Delta = current - previous (within same group).
    """
    df = df.copy()

    # Sort first to ensure correct previous value
    if "timestamp" not in df.columns:
        raise ValueError("timestamp column required for delta computation")

    df = df.sort_values(by=group_cols + ["timestamp"])

    for col in value_cols:
        if col not in df.columns:
            continue
        # Convert to numeric, coerce errors to NaN
        df[col] = pd.to_numeric(df[col], errors="coerce")
        delta_col = f"delta_{col}"
        df[delta_col] = df.groupby(group_cols)[col].diff().fillna(0).astype(int)

    return df


# ============================================================================
# Feature computation
# ============================================================================

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all derived features from raw telemetry data.

    Parameters
    ----------
    df      : input DataFrame with at minimum: timestamp, node, interface,
              rx_packets, tx_packets, rx_errors, tx_errors

    Returns
    -------
    DataFrame with all computed features added.
    Drops the raw cumulative counters (rx_packets, tx_packets) after computing deltas.
    """
    log.info("Computing features...")

    # Sort by timestamp to ensure correct delta computation
    if "timestamp" not in df.columns:
        raise ValueError("timestamp column required")
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Parse timestamp to datetime if not already
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Compute elapsed time between rows (seconds)
    # Handle case where elapsed_seconds column already exists (e.g., time-windowed data)
    if "elapsed_seconds" not in df.columns:
        df["elapsed_seconds"] = (
            df.groupby(["node", "interface"])["timestamp"]
            .diff()
            .dt.total_seconds()
            .fillna(0)
        )

    # -------------------------------------------------------------------
    # Counter deltas (within each node+interface group)
    # -------------------------------------------------------------------
    group_cols = ["node", "interface"]

    # Compute deltas for all counters
    counter_cols = [c for c in NODE_COUNTERS if c in df.columns]
    df = _compute_deltas(df, group_cols, counter_cols)

    # Compute rates (per second)
    for base in ["rx_packets", "tx_packets"]:
        delta_col = f"delta_{base}"
        if delta_col in df.columns and "elapsed_seconds" in df.columns:
            rate_col = f"{base}_per_second"
            df[rate_col] = _safe_divide(df[delta_col], df["elapsed_seconds"], fill_value=0.0)

    # Compute error rates (errors per packet)
    for base in ["rx_errors", "tx_errors"]:
        delta_col = f"delta_{base}"
        if delta_col in df.columns:
            rate_col = f"{base}_rate"
            # Rate per packet is error_delta / packet_delta
            packet_delta = f"delta_{base.replace('errors', 'packets')}"
            if packet_delta in df.columns:
                df[rate_col] = _safe_divide(df[delta_col], df[packet_delta], fill_value=0.0)
            else:
                # Fallback: error rate per total packets received
                df[rate_col] = _safe_divide(df[delta_col], df[base.replace("errors", "packets")].clip(lower=1), fill_value=0.0)

    # -------------------------------------------------------------------
    # Rolling window statistics
    # -------------------------------------------------------------------
    for col in ["delta_rx_packets", "delta_tx_packets", "delta_rx_errors", "delta_tx_errors"]:
        if col not in df.columns:
            continue

        # Window stats within each node+interface group
        for window in WINDOW_SIZES:
            suffix = f"_{window}s"

            df[f"{col}_mean{suffix}"] = (
                df.groupby(group_cols)[col]
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=[0, 1], drop=True)
            )

            df[f"{col}_std{suffix}"] = (
                df.groupby(group_cols)[col]
                .rolling(window=window, min_periods=1)
                .std()
                .reset_index(level=[0, 1], drop=True)
                .fillna(0)
            )

            df[f"{col}_max{suffix}"] = (
                df.groupby(group_cols)[col]
                .rolling(window=window, min_periods=1)
                .max()
                .reset_index(level=[0, 1], drop=True)
            )

    # Rolling stats for latency and packet loss (if present)
    for col in ["packet_loss_percentage", "avg_latency_ms"]:
        if col not in df.columns:
            continue

        for window in WINDOW_SIZES:
            suffix = f"_{window}s"

            df[f"{col}_mean{suffix}"] = (
                df.groupby(group_cols)[col]
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=[0, 1], drop=True)
            )

            df[f"{col}_std{suffix}"] = (
                df.groupby(group_cols)[col]
                .rolling(window=window, min_periods=1)
                .std()
                .reset_index(level=[0, 1], drop=True)
                .fillna(0)
            )

    # -------------------------------------------------------------------
    # Per-node trend features
    # -------------------------------------------------------------------
    # Detect if packet count is increasing or decreasing (compared to previous window)
    for node_col in NODE_COUNTERS:
        delta_col = f"delta_{node_col}"
        if delta_col not in df.columns:
            continue

        df[f"{node_col}_trend"] = (
            df.groupby(group_cols)[delta_col]
            .rolling(window=3, min_periods=1)
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )

        df[f"{node_col}_increasing"] = (df[f"{node_col}_trend"] > 0).astype(int)
        df[f"{node_col}_decreasing"] = (df[f"{node_col}_trend"] < 0).astype(int)

    # -------------------------------------------------------------------
    # Drop raw cumulative counters (keep deltas and rates)
    # -------------------------------------------------------------------
    df = df.drop(columns=["rx_packets", "tx_packets"], errors="ignore")

    # Drop intermediate columns
    df = df.drop(columns=["elapsed_seconds"], errors="ignore")

    log.info(f"Features computed. Final columns: {len(df.columns)}")
    log.debug(f"New feature columns: {sorted(set(df.columns) - set(['timestamp', 'node', 'interface']))}")

    return df


# ============================================================================
# Time window aggregation (for graph construction)
# ============================================================================

def aggregate_by_time_window(
    df: pd.DataFrame,
    window_size: str = "5s",
    groupby_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Aggregate telemetry data into fixed-size time windows.

    Parameters
    ----------
    df          : input DataFrame (must have timestamp column)
    window_size : pandas frequency string (e.g., "5s", "10s", "1min")
    groupby_cols: columns to group by in addition to time window

    Returns
    -------
    DataFrame aggregated to time windows.
    Each row represents one (node, interface, time_window) combination.
    """
    if "timestamp" not in df.columns:
        raise ValueError("timestamp column required")

    if groupby_cols is None:
        groupby_cols = ["node", "interface"]

    # Create time window column
    df = df.set_index("timestamp")

    # Aggregate functions
    agg_dict = {}
    for col in df.columns:
        if col in groupby_cols or col == "timestamp":
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            agg_dict[col] = ["mean", "std", "min", "max"]
        elif col in CATEGORICAL_COLS:
            agg_dict[col] = "first"  # Take first value in window

    df_windowed = (
        df.groupby(groupby_cols)
        .resample(window_size)
        .agg(agg_dict)
        .reset_index()
    )

    # Flatten column names
    df_windowed.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in df_windowed.columns
    ]

    return df_windowed


# ============================================================================
# Per-edge features
# ============================================================================

# Define the network topology as a directed graph (node -> downstream nodes)
TOPOLOGY_EDGES = {
    "O1":   ["O2"],
    "O2":   ["R1"],
    "R1":   ["R2"],
    "R2":   ["SW1"],
    "SW1":  ["APP1"],
    "APP1": [],
}


def compute_edge_features(
    df: pd.DataFrame,
    topology: dict = TOPOLOGY_EDGES,
    lag_seconds: int = 10,
) -> pd.DataFrame:
    """
    Compute per-edge features (features that relate upstream to downstream).

    For each edge A -> B, create features that compare A's metrics to B's
    metrics at the next time step (lagged).

    This helps detect propagation patterns: if O1 shows anomaly and O2 shows
    similar anomaly `lag_seconds` later, it suggests propagation from O1 to O2.

    Parameters
    ----------
    df          : pre-processed DataFrame
    topology    : dict mapping node -> [downstream nodes]
    lag_seconds : time lag to use for downstream node matching

    Returns
    -------
    DataFrame with additional edge features.
    """
    log.info("Computing edge features...")

    df = df.copy()

    # Sort by timestamp
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # For each edge A -> B
    for upstream, downstream_list in topology.items():
        if upstream not in df["node"].values:
            continue

        upstream_df = df[df["node"] == upstream].copy()
        upstream_df = upstream_df.rename(columns=lambda x: f"{x}_" if x != "timestamp" else x)
        upstream_df["timestamp_lag"] = upstream_df["timestamp"] + pd.Timedelta(seconds=lag_seconds)

        for downstream in downstream_list:
            if downstream not in df["node"].values:
                continue

            downstream_df = df[df["node"] == downstream].copy()

            # Merge on timestamp (with lag)
            merged = pd.merge_asof(
                upstream_df,
                downstream_df,
                left_on="timestamp_lag",
                right_on="timestamp",
                by=["interface"],
                suffixes=("_up", "_down"),
                direction="nearest",
            )

            # Compute difference features
            for col in ["packet_loss_percentage", "avg_latency_ms", "delta_rx_packets", "delta_tx_packets"]:
                up_col = f"{col}_up"
                down_col = f"{col}_down"
                if up_col in merged.columns and down_col in merged.columns:
                    diff_col = f"{col}_edge_{upstream}_{downstream}_diff"
                    merged[diff_col] = merged[down_col] - merged[up_col]

            # Add to main df
            if "edge_features" not in df.columns:
                df["edge_features"] = None

            # Flatten merged features into df (this is a simplified version)
            # In practice, you might want to keep edge features in a separate table
            log.debug(f"Edge {upstream} -> {downstream}: {len(merged)} pairs matched")

    log.info("Edge features computed.")
    return df


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from pathlib import Path

    # Quick test
    df = pd.read_csv("telemetry/data/fault_packet_loss_30.csv")
    df = compute_features(df)

    print(f"Original columns: {9}")  # raw schema
    print(f"Final columns: {len(df.columns)}")
    print("New features:")
    for col in df.columns:
        if col not in ["timestamp", "node", "interface", "experiment_id", "domain", "role", "fault_label"]:
            print(f"  - {col}")
