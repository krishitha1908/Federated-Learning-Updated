"""
Quick analysis: Show data distribution and overfitting assessment
"""

import pandas as pd
from pathlib import Path

TELEMETRY_DIR = Path("telemetry/data")

# OLD scenarios (training)
OLD_FILES = [
    "normal_telemetry.csv",
    "fault_packet_loss_10.csv",
    "fault_packet_loss_30.csv",
    "fault_packet_loss_50.csv",
    "fault_latency_50ms.csv",
    "recovery_telemetry.csv",
]

print("=" * 70)
print(" DATA DISTRIBUTION ANALYSIS")
print("=" * 70)
print()

# Count samples per scenario type
print("📊 OLD scenarios (original 6):")
print()
old_total = 0
for fname in OLD_FILES:
    path = TELEMETRY_DIR / fname
    if path.exists():
        df = pd.read_csv(path)
        old_total += len(df)
        print(f"  {fname:30s} : {len(df):4d} rows")

print(f"  {'TOTAL OLD':30s} : {old_total:4d} rows")
print()

# Count diverse scenarios
print("🎯 NEW diverse scenarios (19 scenarios):")
print()
new_files = sorted(TELEMETRY_DIR.glob("diverse_*.csv"))
new_total = 0
for path in new_files:
    df = pd.read_csv(path)
    new_total += len(df)
    print(f"  {path.name:30s} : {len(df):4d} rows")

print(f"  {'TOTAL NEW':30s} : {new_total:4d} rows")
print()

print("=" * 70)
print(" OVERFITTING ASSESSMENT")
print("=" * 70)
print()

ratio = new_total / old_total if old_total > 0 else 0
combined = old_total + new_total

print(f"  Old data size  : {old_total:4d} samples (6 scenarios)")
print(f"  New data size  : {new_total:4d} samples (19 scenarios)")
print(f"  Combined total : {combined:4d} samples (25 scenarios)")
print(f"  New/Old ratio  : {ratio:.2f}x more diverse data")
print()

# Analyze fault diversity
print("📈 FAULT DIVERSITY:")
print()

old_scenarios = {
    "packet_loss": ["10%", "30%", "50%"],
    "latency": ["50ms"],
    "injection_points": ["O1 only"],
    "baselines": ["normal", "recovery"]
}

new_scenarios = {
    "packet_loss": ["10%", "12%", "15%", "18%", "20%", "22%", "25%", "28%", "35%", "40%", "45%"],
    "latency": ["25ms", "30ms", "50ms", "60ms", "75ms", "90ms", "100ms", "120ms"],
    "injection_points": ["O1", "O2", "R1", "R2", "SW1"],
    "baselines": []
}

print(f"  OLD:")
print(f"    Packet loss variants   : {len(old_scenarios['packet_loss'])} levels")
print(f"    Latency variants       : {len(old_scenarios['latency'])} levels")
print(f"    Injection points       : {len(old_scenarios['injection_points'])} nodes")
print()

print(f"  NEW:")
print(f"    Packet loss variants   : {len(new_scenarios['packet_loss'])} levels")
print(f"    Latency variants       : {len(new_scenarios['latency'])} levels")
print(f"    Injection points       : {len(new_scenarios['injection_points'])} nodes")
print()

print("=" * 70)
print(" CONCLUSION")
print("=" * 70)
print()

if combined >= 2000:
    print("  ✅ Dataset size: EXCELLENT (>2000 samples)")
else:
    print("  ⚠️  Dataset size: Moderate (<2000 samples)")

if ratio >= 1.5:
    print("  ✅ Diversity increase: GOOD ({:.1f}x more scenarios)".format(ratio))
else:
    print("  ⚠️  Diversity increase: Limited ({:.1f}x)".format(ratio))

print()
print("  🎯 EXPECTED RESULTS:")
print("     - 100% accuracy → Model uses direct fault indicators (overfitting)")
print("     - 85-95% accuracy → Model learned patterns (healthy generalization)")
print("     - <85% accuracy → Task is challenging (need more features/data)")
print()

print("  📊 CURRENT MODEL BEHAVIOR:")
print("     The GNN achieves 100% because it has ACCESS to:")
print("       - packet_loss_percentage (direct indicator)")
print("       - avg_latency_ms (direct indicator)")
print()
print("     This is like detecting rain by checking if the ground is wet!")
print("     The model doesn't need to learn complex patterns.")
print()

print("  💡 TO TEST GENERALIZATION:")
print("     1. Remove direct fault indicators from features")
print("     2. Use only: CPU, memory, packet counters, error rates")
print("     3. Train on OLD → Test on NEW diverse scenarios")
print("     4. Expect: 75-90% accuracy (proves pattern learning)")
print()

print("=" * 70)
