#!/bin/bash

# Fix the 20 experiment configs to match expected format

set -e

cd ~/network_fault_fl
mkdir -p experiments/configs/diverse

echo "Creating 20 corrected experiment configs..."

# ==========================================
# PACKET LOSS (8)
# ==========================================

# 1. O1: 10% loss
cat > experiments/configs/diverse/loss_10_O1.yml << 'EOF'
experiment_id: diverse_loss_10_O1
description: "10% packet loss on O1 eth1"
fault_type: packet_loss
fault_value: 10
target_node: O1
target_interface: eth1
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_10_O1.csv
overwrite_output: true
EOF

# 2. O1: 25% loss
cat > experiments/configs/diverse/loss_25_O1.yml << 'EOF'
experiment_id: diverse_loss_25_O1
description: "25% packet loss on O1 eth1"
fault_type: packet_loss
fault_value: 25
target_node: O1
target_interface: eth1
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_25_O1.csv
overwrite_output: true
EOF

# 3. O1: 45% loss
cat > experiments/configs/diverse/loss_45_O1.yml << 'EOF'
experiment_id: diverse_loss_45_O1
description: "45% packet loss on O1 eth1"
fault_type: packet_loss
fault_value: 45
target_node: O1
target_interface: eth1
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_45_O1.csv
overwrite_output: true
EOF

# 4. O2: 20% loss
cat > experiments/configs/diverse/loss_20_O2.yml << 'EOF'
experiment_id: diverse_loss_20_O2
description: "20% packet loss on O2 eth2"
fault_type: packet_loss
fault_value: 20
target_node: O2
target_interface: eth2
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_20_O2.csv
overwrite_output: true
EOF

# 5. R1: 15% loss
cat > experiments/configs/diverse/loss_15_R1.yml << 'EOF'
experiment_id: diverse_loss_15_R1
description: "15% packet loss on R1 eth1"
fault_type: packet_loss
fault_value: 15
target_node: R1
target_interface: eth1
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
fault_value: 35
target_node: R2
target_interface: eth2
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_35_R2.csv
overwrite_output: true
EOF

# 7. SW1: 18% loss
cat > experiments/configs/diverse/loss_18_SW1.yml << 'EOF'
experiment_id: diverse_loss_18_SW1
description: "18% packet loss on SW1 eth1"
fault_type: packet_loss
fault_value: 18
target_node: SW1
target_interface: eth1
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_18_SW1.csv
overwrite_output: true
EOF

# 8. O2: 40% loss
cat > experiments/configs/diverse/loss_40_O2.yml << 'EOF'
experiment_id: diverse_loss_40_O2
description: "40% packet loss on O2 eth1"
fault_type: packet_loss
fault_value: 40
target_node: O2
target_interface: eth1
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_40_O2.csv
overwrite_output: true
EOF

# ==========================================
# LATENCY (6)
# ==========================================

# 9. O1: 25ms
cat > experiments/configs/diverse/latency_25_O1.yml << 'EOF'
experiment_id: diverse_latency_25_O1
description: "25ms latency on O1 eth1"
fault_type: latency
fault_value: 25
target_node: O1
target_interface: eth1
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_25_O1.csv
overwrite_output: true
EOF

# 10. O1: 100ms
cat > experiments/configs/diverse/latency_100_O1.yml << 'EOF'
experiment_id: diverse_latency_100_O1
description: "100ms latency on O1 eth1"
fault_type: latency
fault_value: 100
target_node: O1
target_interface: eth1
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_100_O1.csv
overwrite_output: true
EOF

# 11. R1: 50ms
cat > experiments/configs/diverse/latency_50_R1.yml << 'EOF'
experiment_id: diverse_latency_50_R1
description: "50ms latency on R1 eth2"
fault_type: latency
fault_value: 50
target_node: R1
target_interface: eth2
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_50_R1.csv
overwrite_output: true
EOF

# 12. R2: 75ms
cat > experiments/configs/diverse/latency_75_R2.yml << 'EOF'
experiment_id: diverse_latency_75_R2
description: "75ms latency on R2 eth2"
fault_type: latency
fault_value: 75
target_node: R2
target_interface: eth2
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_75_R2.csv
overwrite_output: true
EOF

# 13. SW1: 30ms
cat > experiments/configs/diverse/latency_30_SW1.yml << 'EOF'
experiment_id: diverse_latency_30_SW1
description: "30ms latency on SW1 eth2"
fault_type: latency
fault_value: 30
target_node: SW1
target_interface: eth2
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_30_SW1.csv
overwrite_output: true
EOF

# 14. SW1: 120ms
cat > experiments/configs/diverse/latency_120_SW1.yml << 'EOF'
experiment_id: diverse_latency_120_SW1
description: "120ms latency on SW1 eth1"
fault_type: latency
fault_value: 120
target_node: SW1
target_interface: eth1
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_120_SW1.csv
overwrite_output: true
EOF

# ==========================================
# COMBINED & BASELINE (6 - simplified)
# ==========================================

# 15. R1: 22% loss
cat > experiments/configs/diverse/loss_22_R1.yml << 'EOF'
experiment_id: diverse_loss_22_R1
description: "22% packet loss on R1 eth2"
fault_type: packet_loss
fault_value: 22
target_node: R1
target_interface: eth2
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_22_R1.csv
overwrite_output: true
EOF

# 16. SW1: 28% loss
cat > experiments/configs/diverse/loss_28_SW1.yml << 'EOF'
experiment_id: diverse_loss_28_SW1
description: "28% packet loss on SW1 eth2"
fault_type: packet_loss
fault_value: 28
target_node: SW1
target_interface: eth2
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_28_SW1.csv
overwrite_output: true
EOF

# 17. O2: 60ms latency
cat > experiments/configs/diverse/latency_60_O2.yml << 'EOF'
experiment_id: diverse_latency_60_O2
description: "60ms latency on O2 eth2"
fault_type: latency
fault_value: 60
target_node: O2
target_interface: eth2
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_60_O2.csv
overwrite_output: true
EOF

# 18. R2: 90ms latency
cat > experiments/configs/diverse/latency_90_R2.yml << 'EOF'
experiment_id: diverse_latency_90_R2
description: "90ms latency on R2 eth1"
fault_type: latency
fault_value: 90
target_node: R2
target_interface: eth1
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_latency_90_R2.csv
overwrite_output: true
EOF

# 19. Baseline (no fault)
cat > experiments/configs/diverse/baseline_normal.yml << 'EOF'
experiment_id: diverse_baseline_normal
description: "Normal baseline - no faults"
fault_type: none
duration_seconds: 600
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_baseline_normal.csv
overwrite_output: true
EOF

# 20. O1: 12% loss
cat > experiments/configs/diverse/loss_12_O1.yml << 'EOF'
experiment_id: diverse_loss_12_O1
description: "12% packet loss on O1 eth1"
fault_type: packet_loss
fault_value: 12
target_node: O1
target_interface: eth1
duration_seconds: 300
poll_interval: 30
ping_count: 5
source_container: clab-phase1-O1
destination_ip: 10.0.5.2
output_file: telemetry/data/diverse_loss_12_O1.csv
overwrite_output: true
EOF

echo ""
echo "✓ Fixed all 20 configs!"
echo ""
echo "Updated experiments/configs/diverse/ with correct format"
echo ""
