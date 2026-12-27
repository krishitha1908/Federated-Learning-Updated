#!/bin/bash

# WSL-compatible restart pipeline for large network
# Run this from WSL Ubuntu, not Windows PowerShell

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${GREEN}╔═══════════════════════════════════════════════════════════════╗"
echo "║  LARGE-SCALE NETWORK PIPELINE RESTART (WSL)                   ║"
echo "║  Transitioning from 6-node to 30-node topology                ║"
echo "╚═══════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "Rationale: Previous 6-node network achieved 100% accuracy, suggesting"
echo "           overfitting. New 30-node topology will provide better"
echo "           generalization testing."
echo ""
echo "New Topology:"
echo "  • Optical Domain:      8 nodes  (O1-O8)"
echo "  • IP/MPLS Domain:     10 routers (R1-R10)"
echo "  • Datacenter Domain:   6 switches (SW1-SW6)"
echo "  • Application Domain:  6 servers (APP1-APP6)"
echo "  • Total:              30 nodes, ~30 links"
echo ""

read -p "Press ENTER to begin pipeline restart..."

# Change to project directory
cd ~/network_fault_fl || { echo -e "${RED}Failed to cd to project directory${NC}"; exit 1; }

START_TIME=$(date +%s)

# ========================================
# STEP 1: Backup old data
# ========================================
echo -e "\n${BLUE}============================================================"
echo "STEP 1: Backup Old 6-Node Data"
echo "============================================================${NC}\n"

BACKUP_DIR="telemetry/data_backup_6node_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR"

if [ -d "telemetry/data" ] && [ "$(ls -A telemetry/data/*.csv 2>/dev/null)" ]; then
    cp telemetry/data/*.csv "$BACKUP_DIR/" 2>/dev/null || true
    echo -e "${GREEN}✓ Backed up old data to: $BACKUP_DIR${NC}"
else
    echo -e "${YELLOW}⚠ No old data found to backup${NC}"
fi

# ========================================
# STEP 2: Deploy large topology
# ========================================
echo -e "\n${BLUE}============================================================"
echo "STEP 2: Deploy Large 30-Node Topology"
echo "============================================================${NC}\n"

echo "  Cleaning up old topology..."
sudo containerlab destroy -t phase1.clab.yml 2>/dev/null || true
sudo containerlab destroy -t phase2_large.clab.yml 2>/dev/null || true
sleep 3

echo ""
echo "  Deploying new 30-node topology..."
if sudo containerlab deploy -t phase2_large.clab.yml --reconfigure; then
    echo -e "${GREEN}✓ Topology deployed${NC}"
else
    echo -e "${RED}✗ Topology deployment failed${NC}"
    exit 1
fi

echo "  Waiting 30 seconds for network stabilization..."
sleep 30

# ========================================
# STEP 3: Verify connectivity
# ========================================
echo -e "\n${BLUE}============================================================"
echo "STEP 3: Verify Network Connectivity"
echo "============================================================${NC}\n"

ALL_PASSED=true

# Test O1 -> APP1
echo -n "  Testing O1 → APP1... "
if sudo docker exec clab-phase2-large-O1 ping -c 3 10.4.1.2 >/dev/null 2>&1; then
    echo -e "${GREEN}✓ Reachable${NC}"
else
    echo -e "${RED}✗ FAILED${NC}"
    ALL_PASSED=false
fi

# Test O1 -> APP6
echo -n "  Testing O1 → APP6... "
if sudo docker exec clab-phase2-large-O1 ping -c 3 10.4.6.2 >/dev/null 2>&1; then
    echo -e "${GREEN}✓ Reachable${NC}"
else
    echo -e "${RED}✗ FAILED${NC}"
    ALL_PASSED=false
fi

# Test R1 -> APP3
echo -n "  Testing R1 → APP3... "
if sudo docker exec clab-phase2-large-R1 ping -c 3 10.4.3.2 >/dev/null 2>&1; then
    echo -e "${GREEN}✓ Reachable${NC}"
else
    echo -e "${RED}✗ FAILED${NC}"
    ALL_PASSED=false
fi

# Test SW1 -> APP1
echo -n "  Testing SW1 → APP1... "
if sudo docker exec clab-phase2-large-SW1 ping -c 3 10.4.1.2 >/dev/null 2>&1; then
    echo -e "${GREEN}✓ Reachable${NC}"
else
    echo -e "${RED}✗ FAILED${NC}"
    ALL_PASSED=false
fi

if [ "$ALL_PASSED" = false ]; then
    echo -e "\n${RED}✗ Some connectivity tests failed. Check network configuration.${NC}"
    exit 1
fi

# ========================================
# STEP 4: Data Collection
# ========================================
echo -e "\n${BLUE}============================================================"
echo "STEP 4: Collect Telemetry Data (5 experiments × 10 min = 50 min)"
echo "============================================================${NC}\n"

EXPERIMENTS=(
    "large_normal_baseline.yml:Baseline (no faults)"
    "large_optical_fault.yml:Optical fault (O3, 30% loss)"
    "large_router_fault.yml:Router fault (R1, 40% loss)"
    "large_datacenter_fault.yml:Datacenter fault (SW3, 75ms latency)"
    "large_multi_fault.yml:Multi-fault scenario"
)

TOTAL_EXP=${#EXPERIMENTS[@]}
CURRENT=0

for exp_info in "${EXPERIMENTS[@]}"; do
    CURRENT=$((CURRENT + 1))
    CONFIG_FILE=$(echo "$exp_info" | cut -d':' -f1)
    DESCRIPTION=$(echo "$exp_info" | cut -d':' -f2)
    
    echo -e "\n${YELLOW}Experiment $CURRENT/$TOTAL_EXP: $DESCRIPTION${NC}"
    
    if python3 -m experiments.runner --config "experiments/configs/$CONFIG_FILE"; then
        echo -e "${GREEN}✓ Experiment $CURRENT completed${NC}"
    else
        echo -e "${RED}✗ Experiment $CURRENT failed${NC}"
        exit 1
    fi
    
    if [ $CURRENT -lt $TOTAL_EXP ]; then
        echo "  Waiting 30 seconds before next experiment..."
        sleep 30
    fi
done

# ========================================
# STEP 5: Validate data
# ========================================
echo -e "\n${BLUE}============================================================"
echo "STEP 5: Validate Collected Data"
echo "============================================================${NC}\n"

if python3 -m validation.dataset_validator --all --report results/large_network_data_quality.json; then
    echo -e "${GREEN}✓ Data validation completed${NC}"
else
    echo -e "${YELLOW}⚠ Data validation encountered warnings${NC}"
fi

# ========================================
# STEP 6: Statistics
# ========================================
echo -e "\n${BLUE}============================================================"
echo "STEP 6: Data Statistics"
echo "============================================================${NC}\n"

echo -e "${YELLOW}Collected Datasets:${NC}"
printf "%-45s %s\n" "File" "Rows"
echo "------------------------------------------------------------"

TOTAL_ROWS=0
for csv_file in telemetry/data/large_*.csv; do
    if [ -f "$csv_file" ]; then
        ROWS=$(wc -l < "$csv_file")
        ROWS=$((ROWS - 1))  # Subtract header
        printf "%-45s %d\n" "$(basename "$csv_file")" "$ROWS"
        TOTAL_ROWS=$((TOTAL_ROWS + ROWS))
    fi
done

echo "------------------------------------------------------------"
printf "%-45s %d\n" "TOTAL" "$TOTAL_ROWS"

EXPECTED_ROWS=$((30 * 20 * 5))  # 30 nodes × 20 samples × 5 experiments
echo ""
echo "  Expected: ~$EXPECTED_ROWS rows"
echo "  Collected: $TOTAL_ROWS rows"

if [ $TOTAL_ROWS -lt $((EXPECTED_ROWS * 80 / 100)) ]; then
    echo -e "${YELLOW}⚠ Row count is lower than expected. Check collection logs.${NC}"
else
    echo -e "${GREEN}✓ Data collection looks good!${NC}"
fi

# ========================================
# STEP 7: Summary
# ========================================
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
MINUTES=$((ELAPSED / 60))
SECONDS=$((ELAPSED % 60))

echo -e "\n${GREEN}╔═══════════════════════════════════════════════════════════════╗"
echo "║  PIPELINE RESTART COMPLETED                                   ║"
echo "╚═══════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "Total Time: $MINUTES minutes $SECONDS seconds"
echo ""
echo -e "${YELLOW}What's Next:${NC}"
echo ""
echo "1. Train Graph Neural Networks on 30-node topology:"
echo "   python3 -m graph.graph_pipeline --large-network"
echo ""
echo "2. Expected Results:"
echo "   • Accuracy: 85-95% (down from 100%, indicating better generalization)"
echo "   • Precision/Recall: More realistic metrics"
echo "   • RCA: Should identify multiple possible root causes (not always 100% confident)"
echo ""
echo "3. Federated Learning with 6 domains (instead of 5):"
echo "   • Domain 1: Optical faults (O3, O5)"
echo "   • Domain 2: Core router faults (R1, R2)"
echo "   • Domain 3: Edge router faults (R5-R10)"
echo "   • Domain 4: Datacenter faults (SW1-SW6)"
echo "   • Domain 5: Multi-fault scenarios"
echo "   • Domain 6: Baseline/recovery"
echo ""
echo "4. Compare old vs new:"
echo "   • 6-node model: 100% acc (overfitting)"
echo "   • 30-node model: ~90% acc (generalization)"
echo ""
echo -e "${BLUE}Data Location:${NC}"
echo "  • Raw CSVs: telemetry/data/large_*.csv"
echo "  • Old backup: $BACKUP_DIR"
echo "  • Quality report: results/large_network_data_quality.json"
echo ""
echo -e "${BLUE}Network Access:${NC}"
echo "  • View topology: sudo containerlab inspect -t phase2_large.clab.yml"
echo "  • Access node: sudo docker exec -it clab-phase2-large-O1 sh"
echo "  • Destroy: sudo containerlab destroy -t phase2_large.clab.yml"
echo ""
echo -e "${GREEN}🎯 Target: 90% accuracy with <3% train-test gap = Success!${NC}"
