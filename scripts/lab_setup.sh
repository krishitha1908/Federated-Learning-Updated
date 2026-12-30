#!/bin/bash
# Lab Setup Script
# Initializes containerlab environment for fault injection experiments
# Requirement [1.3]: Automate lab startup, injection, collection, cleanup

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG_DIR="$PROJECT_ROOT/config"
CLAB_DIR="$PROJECT_ROOT/clab-phase3-15nodes"
INVENTORY_DIR="$CLAB_DIR"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE} LAB SETUP SCRIPT${NC}"
echo -e "${BLUE}========================================${NC}"
echo

# Check if containerlab is installed
echo -e "${BLUE}[1] Checking prerequisites...${NC}"
if ! command -v clab &> /dev/null; then
    echo -e "${RED}ERROR: containerlab (clab) not found${NC}"
    echo "Install from: https://containerlab.dev/install/"
    exit 1
fi
echo -e "${GREEN}✓ containerlab found${NC}"

if ! command -v docker &> /dev/null; then
    echo -e "${RED}ERROR: docker not found${NC}"
    exit 1
fi
echo -e "${GREEN}✓ docker found${NC}"

# Check if clab file exists
if [ ! -f "$PROJECT_ROOT/phase3_15nodes.clab.yml" ]; then
    echo -e "${RED}ERROR: Containerlab file not found: $PROJECT_ROOT/phase3_15nodes.clab.yml${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Containerlab topology file found${NC}"

# Stop existing lab if running
echo
echo -e "${BLUE}[2] Checking for existing lab...${NC}"
if clab inspect --all 2>/dev/null | grep -q "phase3-15nodes"; then
    echo -e "${YELLOW}  Stopping existing lab...${NC}"
    clab destroy --all --cleanup -y 2>/dev/null || true
    sleep 2
fi
echo -e "${GREEN}✓ Lab cleanup complete${NC}"

# Start new lab
echo
echo -e "${BLUE}[3] Starting containerlab...${NC}"
cd "$PROJECT_ROOT"
clab deploy --topo phase3_15nodes.clab.yml 2>&1 || {
    echo -e "${RED}ERROR: Failed to deploy containerlab${NC}"
    exit 1
}
echo -e "${GREEN}✓ Lab deployed successfully${NC}"

# Wait for containers to stabilize
echo
echo -e "${BLUE}[4] Waiting for containers to stabilize...${NC}"
sleep 10

# Verify all containers are running
echo -e "${BLUE}[5] Verifying container status...${NC}"
docker ps | grep "clab-phase3-15nodes" > /dev/null 2>&1
if [ $? -eq 0 ]; then
    CONTAINER_COUNT=$(docker ps | grep -c "clab-phase3-15nodes" || true)
    echo -e "${GREEN}✓ $CONTAINER_COUNT containers running${NC}"
else
    echo -e "${RED}ERROR: Containers not running${NC}"
    exit 1
fi

# Synchronize clocks across all nodes
echo
echo -e "${BLUE}[6] Synchronizing clocks across nodes...${NC}"
for container in $(docker ps --format "{{.Names}}" | grep "clab-phase3-15nodes"); do
    docker exec "$container" timedatectl set-ntp on 2>/dev/null || true
    docker exec "$container" ntpdate -u pool.ntp.org 2>/dev/null || true
done
echo -e "${GREEN}✓ Clock synchronization initiated${NC}"

# Generate inventory files for Ansible and Nornir
echo
echo -e "${BLUE}[7] Generating inventory files...${NC}"

# Create Ansible inventory
cat > "$INVENTORY_DIR/ansible-inventory.yml" << 'EOF'
---
all:
  hosts:
    optical_layer:
      children:
        - optical_nodes
    router_layer:
      children:
        - router_nodes
    app_layer:
      children:
        - app_nodes

  children:
    optical_nodes:
      hosts:
        R1:
          ansible_host: "clab-phase3-15nodes-r1"
          ansible_connection: docker
        R2:
          ansible_host: "clab-phase3-15nodes-r2"
          ansible_connection: docker
        R3:
          ansible_host: "clab-phase3-15nodes-r3"
          ansible_connection: docker
        R4:
          ansible_host: "clab-phase3-15nodes-r4"
          ansible_connection: docker
        R5:
          ansible_host: "clab-phase3-15nodes-r5"
          ansible_connection: docker

    router_nodes:
      hosts:
        CORE1:
          ansible_host: "clab-phase3-15nodes-core1"
          ansible_connection: docker
        CORE2:
          ansible_host: "clab-phase3-15nodes-core2"
          ansible_connection: docker
        EDGE1:
          ansible_host: "clab-phase3-15nodes-edge1"
          ansible_connection: docker
        EDGE2:
          ansible_host: "clab-phase3-15nodes-edge2"
          ansible_connection: docker

    app_nodes:
      hosts:
        APP1:
          ansible_host: "clab-phase3-15nodes-app1"
          ansible_connection: docker
        APP2:
          ansible_host: "clab-phase3-15nodes-app2"
          ansible_connection: docker
        APP3:
          ansible_host: "clab-phase3-15nodes-app3"
          ansible_connection: docker
        APP4:
          ansible_host: "clab-phase3-15nodes-app4"
          ansible_connection: docker
        APP5:
          ansible_host: "clab-phase3-15nodes-app5"
          ansible_connection: docker
EOF

echo -e "${GREEN}✓ Ansible inventory created${NC}"

# Verify connectivity to all nodes
echo
echo -e "${BLUE}[8] Verifying node connectivity...${NC}"
NODES=("R1" "R2" "R3" "R4" "R5" "CORE1" "CORE2" "EDGE1" "EDGE2" "APP1" "APP2" "APP3" "APP4" "APP5")
for node in "${NODES[@]}"; do
    docker exec "clab-phase3-15nodes-${node,,}" ping -c 1 127.0.0.1 &> /dev/null
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ $node reachable${NC}"
    else
        echo -e "${YELLOW}⚠ $node not yet ready${NC}"
    fi
done

# Enable IP forwarding and configure TC (traffic control) on all nodes
echo
echo -e "${BLUE}[9] Configuring network tools on all nodes...${NC}"
for container in $(docker ps --format "{{.Names}}" | grep "clab-phase3-15nodes"); do
    # Enable IP forwarding
    docker exec "$container" sysctl -w net.ipv4.ip_forward=1 2>/dev/null || true
    
    # Install traffic control tools if needed
    docker exec "$container" which tc &>/dev/null || \
        docker exec "$container" apt-get update && apt-get install -y iproute2 2>/dev/null || true
done
echo -e "${GREEN}✓ Network tools configured${NC}"

# Create experiment results directory
echo
echo -e "${BLUE}[10] Setting up results directory...${NC}"
RESULTS_DIR="$PROJECT_ROOT/experiments/results"
mkdir -p "$RESULTS_DIR"
echo -e "${GREEN}✓ Results directory ready: $RESULTS_DIR${NC}"

# Save lab status
echo
echo -e "${BLUE}[11] Saving lab status...${NC}"
LAB_STATUS_FILE="$PROJECT_ROOT/.lab_status"
cat > "$LAB_STATUS_FILE" << EOF
LAB_STATUS=running
LAB_STARTED=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
LAB_TOPOLOGY=phase3-15nodes
CONTAINER_COUNT=$CONTAINER_COUNT
EOF
echo -e "${GREEN}✓ Lab status saved${NC}"

echo
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN} LAB SETUP COMPLETE${NC}"
echo -e "${GREEN}========================================${NC}"
echo
echo "Lab Details:"
echo "  Topology: phase3-15nodes"
echo "  Containers: $CONTAINER_COUNT"
echo "  Inventory: $INVENTORY_DIR/ansible-inventory.yml"
echo "  Results: $RESULTS_DIR"
echo
echo "Next steps:"
echo "  1. Verify connectivity: docker exec clab-phase3-15nodes-r1 ping 8.8.8.8"
echo "  2. Start traffic generation: scripts/start_traffic_generation.py"
echo "  3. Inject faults: scripts/inject_faults.py"
echo
