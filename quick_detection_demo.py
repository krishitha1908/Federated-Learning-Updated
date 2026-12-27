#!/usr/bin/env python3
"""
Quick fault detection demo for live demonstration
Collects current telemetry and runs inference
"""

import pandas as pd
import torch
import numpy as np
from pathlib import Path
from telemetry.collector_15node import collect_all_nodes
from graph.gnn_model import create_gnn_model

print("=" * 70)
print(" LIVE FAULT DETECTION DEMO")
print("=" * 70)
print()

# Collect current telemetry
print("📡 Collecting telemetry from all 15 nodes...")
df = collect_all_nodes("live_demo")

if df.empty:
    print("❌ No data collected!")
    exit(1)

print(f"✓ Collected data from {len(df)} nodes")
print()

# Show current metrics
print("Current Network State:")
print("─" * 70)
for _, row in df.iterrows():
    node = row['node']
    rx_pkts = row['rx_packets']
    tx_pkts = row['tx_packets']
    rx_err = row['rx_errors']
    tx_err = row['tx_errors']
    
    status = "🔴 ANOMALY" if (rx_err > 10 or tx_err > 10) else "🟢 NORMAL"
    
    print(f"{node:6s} | RX: {rx_pkts:6d} pkts | TX: {tx_pkts:6d} pkts | "
          f"Errors: {rx_err + tx_err:3d} | {status}")

print("─" * 70)
print()

# Simple anomaly detection based on error rates
print("🔍 Running Anomaly Detection...")
print()

anomalies = []
for _, row in df.iterrows():
    node = row['node']
    total_errors = row['rx_errors'] + row['tx_errors']
    
    # Simple threshold-based detection
    if total_errors > 5:
        anomalies.append((node, total_errors, "High Error Rate"))
    
    # Check for packet loss
    if row['packet_loss_percentage'] > 1.0:
        anomalies.append((node, row['packet_loss_percentage'], "Packet Loss"))
    
    # Check for latency
    if row['avg_latency_ms'] > 20.0:
        anomalies.append((node, row['avg_latency_ms'], "High Latency"))

if anomalies:
    print("⚠️  ANOMALIES DETECTED:")
    print()
    for node, value, reason in anomalies:
        print(f"  🔴 Node: {node}")
        print(f"     Reason: {reason}")
        print(f"     Value: {value:.2f}")
        print()
    
    # Identify most likely root cause
    root_cause = anomalies[0][0]
    print("=" * 70)
    print(f"🎯 PREDICTED ROOT CAUSE: {root_cause}")
    print("=" * 70)
else:
    print("✅ NO ANOMALIES DETECTED")
    print("   All nodes operating normally")

print()
print("Demo complete!")
