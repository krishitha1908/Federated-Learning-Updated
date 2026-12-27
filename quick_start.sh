#!/bin/bash

# Quick start: Fix configs and run all experiments

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

cd ~/network_fault_fl

echo -e "${GREEN}╔═══════════════════════════════════════════════════════════════╗"
echo "║  Quick Start: 20 Diverse Experiments                          ║"
echo "╚═══════════════════════════════════════════════════════════════╝${NC}"
echo ""

# Step 1: Fix configs
echo -e "${YELLOW}Step 1: Creating 20 corrected experiment configs...${NC}"
chmod +x fix_configs.sh
./fix_configs.sh

# Step 2: Run all
echo ""
echo -e "${YELLOW}Step 2: Running all 20 experiments (~2 hours)...${NC}"
echo ""
read -p "Press ENTER to start experiments..."

chmod +x run_all_diverse_experiments.sh
./run_all_diverse_experiments.sh
