#!/bin/bash
# Lab Cleanup Script
# Stops and cleans up containerlab environment after experiments
# Requirement [1.3]: Automate lab cleanup

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE} LAB CLEANUP SCRIPT${NC}"
echo -e "${BLUE}========================================${NC}"
echo

# Check if containerlab is installed
if ! command -v clab &> /dev/null; then
    echo -e "${RED}ERROR: containerlab (clab) not found${NC}"
    exit 1
fi

# Check for running lab
echo -e "${BLUE}[1] Checking for running labs...${NC}"
RUNNING_LABS=$(clab inspect --all 2>/dev/null | grep -c "phase3-15nodes" || true)

if [ $RUNNING_LABS -eq 0 ]; then
    echo -e "${YELLOW}  No running phase3-15nodes lab found${NC}"
else
    echo -e "${GREEN}✓ Found $RUNNING_LABS lab instance(s)${NC}"
fi

# Stop traffic generation if running
echo
echo -e "${BLUE}[2] Stopping traffic generation processes...${NC}"
pkill -f "iperf3" 2>/dev/null || true
pkill -f "ping -D" 2>/dev/null || true
sleep 2
echo -e "${GREEN}✓ Traffic generation stopped${NC}"

# Save results before cleanup (if requested)
if [ "$1" = "--save-results" ] || [ "$1" = "-s" ]; then
    echo
    echo -e "${BLUE}[3] Archiving experiment results...${NC}"
    RESULTS_DIR="$PROJECT_ROOT/experiments/results"
    
    if [ -d "$RESULTS_DIR" ]; then
        TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
        ARCHIVE_DIR="$PROJECT_ROOT/results_archives"
        mkdir -p "$ARCHIVE_DIR"
        
        ARCHIVE_PATH="$ARCHIVE_DIR/results_${TIMESTAMP}.tar.gz"
        tar -czf "$ARCHIVE_PATH" -C "$RESULTS_DIR" . 2>/dev/null || true
        
        echo -e "${GREEN}✓ Results archived to: $ARCHIVE_PATH${NC}"
    fi
fi

# Destroy the lab
echo
echo -e "${BLUE}[4] Destroying containerlab...${NC}"
cd "$PROJECT_ROOT"
clab destroy --all --cleanup 2>&1 || {
    echo -e "${RED}WARNING: Failed to cleanly destroy lab${NC}"
    echo "Attempting force cleanup..."
    docker ps -a | grep "clab-phase3-15nodes" | awk '{print $1}' | xargs docker rm -f 2>/dev/null || true
}
sleep 2
echo -e "${GREEN}✓ Lab destroyed${NC}"

# Remove lab state files
echo
echo -e "${BLUE}[5] Cleaning up state files...${NC}"
rm -rf "$PROJECT_ROOT/clab-phase3-15nodes/.state.clab.yaml" 2>/dev/null || true
rm -rf "$PROJECT_ROOT/clab-phase3-15nodes/.tls" 2>/dev/null || true
echo -e "${GREEN}✓ State files removed${NC}"

# Clean up lab status
echo
echo -e "${BLUE}[6] Updating lab status...${NC}"
LAB_STATUS_FILE="$PROJECT_ROOT/.lab_status"
cat > "$LAB_STATUS_FILE" << EOF
LAB_STATUS=stopped
LAB_STOPPED=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
EOF
echo -e "${GREEN}✓ Lab status updated${NC}"

# Verify cleanup
echo
echo -e "${BLUE}[7] Verifying cleanup...${NC}"
REMAINING=$(docker ps -a | grep -c "clab-phase3-15nodes" || true)
if [ $REMAINING -eq 0 ]; then
    echo -e "${GREEN}✓ No remaining containers${NC}"
else
    echo -e "${YELLOW}⚠ $REMAINING containers still present (may be normal)${NC}"
fi

echo
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN} LAB CLEANUP COMPLETE${NC}"
echo -e "${GREEN}========================================${NC}"
echo

if [ "$1" = "--save-results" ] || [ "$1" = "-s" ]; then
    echo "Results have been archived."
fi

echo "To restart the lab, run: scripts/lab_setup.sh"
echo
