#!/bin/bash

# Create 20 diverse fault experiment configurations
# For 6-node topology to prevent overfitting through pattern diversity

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}╔═══════════════════════════════════════════════════════════════╗"
echo "║  Creating 20 Diverse Fault Experiment Configs                ║"
echo "╚═══════════════════════════════════════════════════════════════╝${NC}"
echo ""

cd ~/network_fault_fl
mkdir -p experiments/configs/diverse

# ==========================================
# PACKET LOSS VARIATIONS (8 experiments)
# ==========================================

echo "Creating packet loss experiments..."

# 1. O1: 10% loss (light)
cat > experiments/configs/diverse/loss_10_O1.yml << 'EOF'
experiment_id: diverse_loss_10_O1
description: "10% packet loss on O1 eth1"
fault_type: packet_loss
target_node: O1
target_interface: eth1
loss_percent: 10
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_10_O1.csv
overwrite_output: true
EOF

# 2. O1: 25% loss (moderate)
cat > experiments/configs/diverse/loss_25_O1.yml << 'EOF'
experiment_id: diverse_loss_25_O1
description: "25% packet loss on O1 eth1"
fault_type: packet_loss
target_node: O1
target_interface: eth1
loss_percent: 25
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_25_O1.csv
overwrite_output: true
EOF

# 3. O1: 45% loss (severe)
cat > experiments/configs/diverse/loss_45_O1.yml << 'EOF'
experiment_id: diverse_loss_45_O1
description: "45% packet loss on O1 eth1"
fault_type: packet_loss
target_node: O1
target_interface: eth1
loss_percent: 45
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_45_O1.csv
overwrite_output: true
EOF

# 4. O2: 20% loss (different node!)
cat > experiments/configs/diverse/loss_20_O2.yml << 'EOF'
experiment_id: diverse_loss_20_O2
description: "20% packet loss on O2 eth1 (different injection point)"
fault_type: packet_loss
target_node: O2
target_interface: eth1
loss_percent: 20
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_20_O2.csv
overwrite_output: true
EOF

# 5. R1: 15% loss (router fault)
cat > experiments/configs/diverse/loss_15_R1.yml << 'EOF'
experiment_id: diverse_loss_15_R1
description: "15% packet loss on R1 eth1 (router domain)"
fault_type: packet_loss
target_node: R1
target_interface: eth1
loss_percent: 15
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_15_R1.csv
overwrite_output: true
EOF

# 6. R2: 35% loss
cat > experiments/configs/diverse/loss_35_R2.yml << 'EOF'
experiment_id: diverse_loss_35_R2
description: "35% packet loss on R2 eth2"
fault_type: packet_loss
target_node: R2
target_interface: eth2
loss_percent: 35
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_35_R2.csv
overwrite_output: true
EOF

# 7. SW1: 18% loss (switch fault)
cat > experiments/configs/diverse/loss_18_SW1.yml << 'EOF'
experiment_id: diverse_loss_18_SW1
description: "18% packet loss on SW1 eth1 (switch domain)"
fault_type: packet_loss
target_node: SW1
target_interface: eth1
loss_percent: 18
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_18_SW1.csv
overwrite_output: true
EOF

# 8. O2: 40% loss (severe, different node)
cat > experiments/configs/diverse/loss_40_O2.yml << 'EOF'
experiment_id: diverse_loss_40_O2
description: "40% packet loss on O2 eth2"
fault_type: packet_loss
target_node: O2
target_interface: eth2
loss_percent: 40
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_40_O2.csv
overwrite_output: true
EOF

# ==========================================
# LATENCY VARIATIONS (6 experiments)
# ==========================================

echo "Creating latency experiments..."

# 9. O1: 25ms latency
cat > experiments/configs/diverse/latency_25_O1.yml << 'EOF'
experiment_id: diverse_latency_25_O1
description: "25ms latency on O1 eth1"
fault_type: latency
target_node: O1
target_interface: eth1
delay_ms: 25
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_25_O1.csv
overwrite_output: true
EOF

# 10. O1: 100ms latency (high)
cat > experiments/configs/diverse/latency_100_O1.yml << 'EOF'
experiment_id: diverse_latency_100_O1
description: "100ms latency on O1 eth1"
fault_type: latency
target_node: O1
target_interface: eth1
delay_ms: 100
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_100_O1.csv
overwrite_output: true
EOF

# 11. R1: 50ms latency
cat > experiments/configs/diverse/latency_50_R1.yml << 'EOF'
experiment_id: diverse_latency_50_R1
description: "50ms latency on R1 eth2"
fault_type: latency
target_node: R1
target_interface: eth2
delay_ms: 50
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_50_R1.csv
overwrite_output: true
EOF

# 12. R2: 75ms latency
cat > experiments/configs/diverse/latency_75_R2.yml << 'EOF'
experiment_id: diverse_latency_75_R2
description: "75ms latency on R2 eth2"
fault_type: latency
target_node: R2
target_interface: eth2
delay_ms: 75
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_75_R2.csv
overwrite_output: true
EOF

# 13. SW1: 30ms latency
cat > experiments/configs/diverse/latency_30_SW1.yml << 'EOF'
experiment_id: diverse_latency_30_SW1
description: "30ms latency on SW1 eth2"
fault_type: latency
target_node: SW1
target_interface: eth2
delay_ms: 30
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_30_SW1.csv
overwrite_output: true
EOF

# 14. SW1: 120ms latency (high)
cat > experiments/configs/diverse/latency_120_SW1.yml << 'EOF'
experiment_id: diverse_latency_120_SW1
description: "120ms latency on SW1 eth1"
fault_type: latency
target_node: SW1
target_interface: eth1
delay_ms: 120
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_120_SW1.csv
overwrite_output: true
EOF

# ==========================================
# COMBINED FAULTS (4 experiments)
# ==========================================

echo "Creating combined fault experiments..."

# 15. O1: 12% loss + 20ms latency
cat > experiments/configs/diverse/combined_O1_light.yml << 'EOF'
experiment_id: diverse_combined_O1_light
description: "Combined: 12% loss + 20ms latency on O1"
fault_type: combined
target_node: O1
target_interface: eth1
loss_percent: 12
delay_ms: 20
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_combined_O1_light.csv
overwrite_output: true
EOF

# 16. R1: 20% loss + 40ms latency
cat > experiments/configs/diverse/combined_R1_moderate.yml << 'EOF'
experiment_id: diverse_combined_R1_moderate
description: "Combined: 20% loss + 40ms latency on R1"
fault_type: combined
target_node: R1
target_interface: eth1
loss_percent: 20
delay_ms: 40
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_combined_R1_moderate.csv
overwrite_output: true
EOF

# 17. O1: 15% loss (will need multi-node injection script)
cat > experiments/configs/diverse/multipoint_O1_R2.yml << 'EOF'
experiment_id: diverse_multipoint_O1_R2
description: "Multi-point: O1 15% loss + R2 10% loss"
fault_type: multi_point
target_nodes:
  - node: O1
    interface: eth1
    loss_percent: 15
  - node: R2
    interface: eth1
    loss_percent: 10
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_multipoint_O1_R2.csv
overwrite_output: true
EOF

# 18. O2 + SW1: cross-domain
cat > experiments/configs/diverse/crossdomain_O2_SW1.yml << 'EOF'
experiment_id: diverse_crossdomain_O2_SW1
description: "Cross-domain: O2 18% loss + SW1 25ms latency"
fault_type: multi_point
target_nodes:
  - node: O2
    interface: eth2
    loss_percent: 18
  - node: SW1
    interface: eth1
    delay_ms: 25
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_crossdomain_O2_SW1.csv
overwrite_output: true
EOF

# ==========================================
# BASELINE & RECOVERY (2 experiments)
# ==========================================

echo "Creating baseline and recovery experiments..."

# 19. Normal baseline (extended duration)
cat > experiments/configs/diverse/baseline_normal.yml << 'EOF'
experiment_id: diverse_baseline_normal
description: "Extended normal baseline (no faults)"
fault_type: none
duration_seconds: 600
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_baseline_normal.csv
overwrite_output: true
EOF

# 20. Recovery scenario
cat > experiments/configs/diverse/recovery_scenario.yml << 'EOF'
experiment_id: diverse_recovery_scenario
description: "Recovery: Normal → 30% loss → Normal"
fault_type: recovery
target_node: O1
target_interface: eth1
loss_percent: 30
duration_seconds: 400
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_recovery_scenario.csv
overwrite_output: true
EOF

echo ""
echo -e "${GREEN}✓ Created 20 experiment configurations in experiments/configs/diverse/${NC}"
echo ""
echo "Summary:"
echo "  • Packet loss variations: 8 experiments"
echo "  • Latency variations: 6 experiments"
echo "  • Combined faults: 4 experiments"
echo "  • Baseline & recovery: 2 experiments"
echo "  ────────────────────────────────────"
echo "  • Total: 20 experiments"
echo ""
echo -e "${YELLOW}Next Steps:${NC}"
echo ""
echo "1. Run all 20 experiments (takes ~1.5-2 hours):"
echo "   ./run_all_diverse_experiments.sh"
echo ""
echo "2. Or run them one by one:"
echo "   python3 -m experiments.runner --config experiments/configs/diverse/loss_10_O1.yml"
echo ""
echo "3. Expected data collection:"
echo "   20 experiments × 10 samples × 6 nodes = ~1,200 samples"
echo "   With 30s intervals × 300s = ~3,000 total data points"
echo ""
