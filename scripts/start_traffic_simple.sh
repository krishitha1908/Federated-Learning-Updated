#!/bin/bash
# Simple Traffic Generation Script
# Starts iperf3 flows between application nodes

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_DIR="$PROJECT_ROOT/experiments/results"
mkdir -p "$RESULTS_DIR"

echo "==============================================="
echo " NETWORK TRAFFIC GENERATION (SIMPLIFIED)"
echo "==============================================="
echo

# Color output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${BLUE}[1] Starting iperf3 servers...${NC}"
docker exec -d clab-phase3-15nodes-app1 iperf3 -s -D 2>/dev/null
docker exec -d clab-phase3-15nodes-app2 iperf3 -s -D 2>/dev/null
sleep 2
echo -e "${GREEN}✓ Servers started${NC}"

echo
echo -e "${BLUE}[2] Starting iperf3 flows...${NC}"

# APP1 ↔ APP3
docker exec -d clab-phase3-15nodes-app3 bash -c "iperf3 -c 10.0.21.2 -t 3600 -b 100M -J > $RESULTS_DIR/iperf3_app3_to_app1.json 2>&1 &" 2>/dev/null
echo -e "${GREEN}✓ APP3 → APP1 (100 Mbps)${NC}"

# APP2 ↔ APP4
docker exec -d clab-phase3-15nodes-app4 bash -c "iperf3 -c 10.0.22.2 -t 3600 -b 100M -J > $RESULTS_DIR/iperf3_app4_to_app2.json 2>&1 &" 2>/dev/null
echo -e "${GREEN}✓ APP4 → APP2 (100 Mbps)${NC}"

sleep 2

echo
echo -e "${BLUE}[3] Starting ping probes...${NC}"

# Ping probes
docker exec -d clab-phase3-15nodes-app1 bash -c "ping -D -c 0 10.0.23.2 > $RESULTS_DIR/ping_app1_to_app3.txt 2>&1 &" 2>/dev/null
docker exec -d clab-phase3-15nodes-app2 bash -c "ping -D -c 0 10.0.24.2 > $RESULTS_DIR/ping_app2_to_app4.txt 2>&1 &" 2>/dev/null
docker exec -d clab-phase3-15nodes-app3 bash -c "ping -D -c 0 10.0.21.2 > $RESULTS_DIR/ping_app3_to_app1.txt 2>&1 &" 2>/dev/null
docker exec -d clab-phase3-15nodes-app4 bash -c "ping -D -c 0 10.0.22.2 > $RESULTS_DIR/ping_app4_to_app2.txt 2>&1 &" 2>/dev/null

echo -e "${GREEN}✓ Ping probes started (4 directions)${NC}"

echo
echo -e "${GREEN}===============================================${NC}"
echo -e "${GREEN} TRAFFIC GENERATION ACTIVE${NC}"
echo -e "${GREEN}===============================================${NC}"
echo
echo "Active traffic flows:"
echo "  - iperf3: APP1 ↔ APP3 (100 Mbps)"
echo "  - iperf3: APP2 ↔ APP4 (100 Mbps)"
echo "  - ping: 4 continuous probes"
echo
echo "Duration: Continuous (1 hour)"
echo "Results saved to: $RESULTS_DIR"
echo
echo "Traffic is running in background. Use 'docker ps' to verify."
echo
