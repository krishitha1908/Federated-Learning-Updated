#!/bin/bash

# Deploy Large 30-Node Network and Collect Data
# This script replaces the old 6-node network with a 30-node topology

set -e

echo "=========================================="
echo "LARGE NETWORK DEPLOYMENT AND DATA COLLECTION"
echo "=========================================="
echo ""

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Project root
PROJECT_ROOT="$HOME/network_fault_fl"
cd "$PROJECT_ROOT"

# Step 1: Destroy old topology if exists
echo -e "${YELLOW}Step 1: Cleaning up old topology...${NC}"
sudo containerlab destroy -t phase1.clab.yml 2>/dev/null || true
sudo containerlab destroy -t phase2_large.clab.yml 2>/dev/null || true
sleep 2

# Step 2: Deploy large topology
echo -e "${GREEN}Step 2: Deploying 30-node large topology...${NC}"
sudo containerlab deploy -t phase2_large.clab.yml --reconfigure

echo ""
echo -e "${GREEN}Waiting 30 seconds for network to stabilize...${NC}"
sleep 30

# Step 3: Verify connectivity
echo -e "${YELLOW}Step 3: Verifying network connectivity...${NC}"

echo "  Testing O1 -> APP1..."
sudo docker exec clab-phase2-large-O1 ping -c 3 10.4.1.2 >/dev/null 2>&1 && \
    echo -e "    ${GREEN}✓ O1 -> APP1 reachable${NC}" || \
    echo -e "    ${RED}✗ O1 -> APP1 FAILED${NC}"

echo "  Testing R1 -> APP3..."
sudo docker exec clab-phase2-large-R1 ping -c 3 10.4.3.2 >/dev/null 2>&1 && \
    echo -e "    ${GREEN}✓ R1 -> APP3 reachable${NC}" || \
    echo -e "    ${RED}✗ R1 -> APP3 FAILED${NC}"

echo "  Testing SW1 -> APP1..."
sudo docker exec clab-phase2-large-SW1 ping -c 3 10.4.1.2 >/dev/null 2>&1 && \
    echo -e "    ${GREEN}✓ SW1 -> APP1 reachable${NC}" || \
    echo -e "    ${RED}✗ SW1 -> APP1 FAILED${NC}"

# Step 4: Backup old data
echo -e "${YELLOW}Step 4: Backing up old 6-node data...${NC}"
if [ -d "telemetry/data" ]; then
    BACKUP_DIR="telemetry/data_backup_6node_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$BACKUP_DIR"
    mv telemetry/data/*.csv "$BACKUP_DIR/" 2>/dev/null || true
    echo -e "  ${GREEN}Old data backed up to: $BACKUP_DIR${NC}"
fi

# Step 5: Prepare for data collection
echo -e "${YELLOW}Step 5: Preparing directories...${NC}"
mkdir -p telemetry/data
mkdir -p experiments/results
mkdir -p results

echo ""
echo -e "${GREEN}=========================================="
echo "TOPOLOGY DEPLOYED SUCCESSFULLY"
echo "==========================================${NC}"
echo ""
echo "Network Statistics:"
echo "  - Total Nodes: 30"
echo "  - Optical Domain: 8 nodes (O1-O8)"
echo "  - IP/MPLS Domain: 10 routers (R1-R10)"
echo "  - Datacenter Domain: 6 switches (SW1-SW6)"
echo "  - Application Domain: 6 servers (APP1-APP6)"
echo "  - Total Links: ~30 connections"
echo ""
echo -e "${YELLOW}Next Steps:${NC}"
echo "  1. Collect baseline data:"
echo "     python3 -m experiments.runner --config experiments/configs/large_normal_baseline.yml"
echo ""
echo "  2. Run fault experiments:"
echo "     python3 -m experiments.runner --config experiments/configs/large_optical_fault.yml"
echo "     python3 -m experiments.runner --config experiments/configs/large_router_fault.yml"
echo "     python3 -m experiments.runner --config experiments/configs/large_datacenter_fault.yml"
echo "     python3 -m experiments.runner --config experiments/configs/large_multi_fault.yml"
echo ""
echo "  3. Train models on larger dataset"
echo ""
