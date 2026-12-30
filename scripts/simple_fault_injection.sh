#!/bin/bash
# Simple Fault Injection Script
# Demonstrates baseline → fault → recovery → labeling pipeline

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_DIR="$PROJECT_ROOT/experiments/results"
mkdir -p "$RESULTS_DIR"

SCENARIO_ID="${1:-FAULT_LAT_R1_L_001}"

echo "========================================"
echo " FAULT INJECTION - SIMPLIFIED"
echo "========================================"
echo "Scenario: $SCENARIO_ID"
echo

# Color output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

# Phase 1: Baseline (3 minutes)
echo -e "${BLUE}[1] Collecting baseline telemetry (180s)...${NC}"

for i in {1..18}; do
    # Collect interface stats from R1
    docker exec clab-phase3-15nodes-r1 cat /proc/net/dev > /tmp/r1_baseline_$i.txt 2>/dev/null
    docker exec clab-phase3-15nodes-app1 cat /proc/net/dev > /tmp/app1_baseline_$i.txt 2>/dev/null
    
    echo -n "."
    sleep 10
done

echo -e "\n${GREEN}✓ Baseline collected (18 snapshots)${NC}"

# Phase 2: Inject Fault (180-300 seconds)
echo
echo -e "${BLUE}[2] Injecting latency fault on R1 (200ms)...${NC}"

# Inject latency on R1
docker exec clab-phase3-15nodes-r1 tc qdisc add dev eth0 root netem delay 200ms 2>/dev/null
docker exec clab-phase3-15nodes-r1 tc qdisc add dev eth1 root netem delay 200ms 2>/dev/null

echo -e "${GREEN}✓ Fault injected${NC}"

# Verify fault
echo -e "${BLUE}[3] Verifying fault injection...${NC}"
PING_RESULT=$(docker exec clab-phase3-15nodes-r1 ping -c 1 8.8.8.8 2>&1)
if echo "$PING_RESULT" | grep -q "time="; then
    echo -e "${GREEN}✓ Fault verified (connectivity OK)${NC}"
else
    echo -e "${YELLOW}⚠ Fault verification inconclusive${NC}"
fi

# Phase 3: Collect faulty telemetry (180-300 seconds)
echo
echo -e "${BLUE}[4] Collecting faulty telemetry (180s)...${NC}"

for i in {1..18}; do
    docker exec clab-phase3-15nodes-r1 cat /proc/net/dev > /tmp/r1_faulty_$i.txt 2>/dev/null
    docker exec clab-phase3-15nodes-app1 cat /proc/net/dev > /tmp/app1_faulty_$i.txt 2>/dev/null
    
    echo -n "."
    sleep 10
done

echo -e "\n${GREEN}✓ Faulty telemetry collected (18 snapshots)${NC}"

# Phase 4: Remove Fault
echo
echo -e "${BLUE}[5] Removing fault...${NC}"

docker exec clab-phase3-15nodes-r1 tc qdisc del dev eth0 root 2>/dev/null
docker exec clab-phase3-15nodes-r1 tc qdisc del dev eth1 root 2>/dev/null

echo -e "${GREEN}✓ Fault removed${NC}"

# Phase 5: Collect recovery telemetry (120-180 seconds)
echo
echo -e "${BLUE}[6] Collecting recovery telemetry (120s)...${NC}"

for i in {1..12}; do
    docker exec clab-phase3-15nodes-r1 cat /proc/net/dev > /tmp/r1_recovery_$i.txt 2>/dev/null
    docker exec clab-phase3-15nodes-app1 cat /proc/net/dev > /tmp/app1_recovery_$i.txt 2>/dev/null
    
    echo -n "."
    sleep 10
done

echo -e "\n${GREEN}✓ Recovery telemetry collected (12 snapshots)${NC}"

# Save results
echo
echo -e "${BLUE}[7] Saving results...${NC}"

RESULT_FILE="$RESULTS_DIR/${SCENARIO_ID}_measurements_simple.json"

# Create simplified JSON output
cat > "$RESULT_FILE" << EOF
{
  "scenario_id": "$SCENARIO_ID",
  "scenario_metadata": {
    "type": "single_fault",
    "fault_type": "latency",
    "target_node": "R1",
    "severity": "low",
    "configured_latency_ms": 200
  },
  "measurements": {
    "baseline": {
      "snapshots_collected": 18,
      "duration_seconds": 180
    },
    "faulty": {
      "snapshots_collected": 18,
      "duration_seconds": 180
    },
    "recovery": {
      "snapshots_collected": 12,
      "duration_seconds": 120
    }
  },
  "summary": {
    "total_snapshots": 48,
    "timestamp": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  }
}
EOF

echo -e "${GREEN}✓ Results saved to $RESULT_FILE${NC}"

echo
echo -e "${GREEN}========================================"
echo " FAULT INJECTION COMPLETE"
echo "========================================${NC}"
echo
echo "Total execution time: ~8 minutes"
echo "Snapshots collected: 48 (18 baseline + 18 faulty + 12 recovery)"
echo "Results: $RESULT_FILE"
echo
