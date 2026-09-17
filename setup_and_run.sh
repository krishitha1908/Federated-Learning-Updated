#!/usr/bin/env bash
# =============================================================================
# setup_and_run.sh
#
# One-shot setup + data collection script.
# Run this from your WSL terminal (not from Kiro):
#
#   cd ~/network_fault_fl
#   chmod +x setup_and_run.sh
#   ./setup_and_run.sh
#
# What it does:
#   1. Installs pip and venv (sudo)
#   2. Creates a Python virtual environment
#   3. Installs all project dependencies into the venv
#   4. Redeploys the Containerlab topology (sudo)
#   5. Waits for connectivity to stabilise
#   6. Runs a quick 30-second smoke test
#   7. If smoke test passes, runs all Phase A experiments in order:
#        - normal baseline (5 min)
#        - 10% packet loss (5 min)
#        - 30% packet loss (5 min)  ← regenerates the invalid file
#        - 50% packet loss (5 min)
#        - 50ms latency    (5 min)
#        - recovery        (2 min)
#   8. Validates all collected datasets
#   9. Prints a final summary
#
# Total runtime: ~32 minutes (dominated by the 5-minute experiments)
# =============================================================================

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

LOG_FILE="results/setup_and_run_$(date +%Y%m%d_%H%M%S).log"
mkdir -p results
exec > >(tee -a "$LOG_FILE") 2>&1

echo "======================================================================"
echo "  Network Fault FL — Setup and Data Collection"
echo "  $(date)"
echo "  Log: $LOG_FILE"
echo "======================================================================"

# ── Step 1: Check/create virtual environment ─────────────────────────────
echo ""
echo "[1/9] Checking Python virtual environment at .venv/ ..."
if [ ! -f ".venv/bin/python3" ]; then
    echo "      Creating venv (without-pip, then bootstrapping pip)..."
    python3 -m venv --without-pip .venv
    curl -sSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
    .venv/bin/python3 /tmp/get-pip.py --quiet
    echo "      Created .venv and installed pip."
else
    echo "      .venv already exists."
fi

# ── Step 2: Activate venv ────────────────────────────────────────────────
# shellcheck disable=SC1091
source .venv/bin/activate
echo "      Python: $(python3 --version)"
echo "      Pip:    $(pip --version)"

# ── Step 3: Install dependencies ─────────────────────────────────────────
echo ""
echo "[3/9] Installing Python dependencies..."
pip install --quiet pyyaml pandas numpy scikit-learn xgboost \
    matplotlib seaborn networkx tqdm python-dateutil
echo "      Core dependencies installed."
echo "      NOTE: torch/flwr/opacus not installed yet (large downloads)."
echo "            Install when ready: pip install torch flwr opacus"

# ── Step 4: Backup invalid fault dataset ─────────────────────────────────
echo ""
echo "[4/9] Backing up invalid fault_packet_loss_30.csv..."
if [ -f "telemetry/data/fault_packet_loss_30.csv" ]; then
    cp "telemetry/data/fault_packet_loss_30.csv" \
       "telemetry/data/fault_packet_loss_30_INVALID_$(date +%Y%m%d_%H%M%S).csv"
    echo "      Backed up invalid file."
fi

# ── Step 5: Redeploy Containerlab topology ───────────────────────────────
echo ""
echo "[5/9] Redeploying Containerlab topology..."
# containerlab has setuid bit — runs as root without sudo
containerlab destroy -t phase1.clab.yml --cleanup 2>/dev/null || true
sleep 3
containerlab deploy -t phase1.clab.yml
echo "      Topology deployed."

# Install iproute2 (tc/netem) in O1 — needed for fault injection
echo "      Installing iproute2 in O1 for tc/netem fault injection..."
docker exec clab-phase1-O1 apk add --no-cache iproute2 > /dev/null 2>&1
echo "      iproute2 installed."

# ── Step 6: Wait for connectivity ────────────────────────────────────────
echo ""
echo "[6/9] Waiting 15 seconds for IP addresses and routes to settle..."
sleep 15

echo "      Testing connectivity O1 → APP1..."
MAX_WAIT=60
ELAPSED=0
until docker exec clab-phase1-O1 ping -c 3 -W 2 10.0.5.2 > /dev/null 2>&1; do
    if [ $ELAPSED -ge $MAX_WAIT ]; then
        echo "ERROR: O1 cannot reach APP1 after ${MAX_WAIT}s. Check topology."
        docker exec clab-phase1-O1 ip route show
        exit 1
    fi
    echo "      Not reachable yet, waiting 5s... (${ELAPSED}/${MAX_WAIT}s)"
    sleep 5
    ELAPSED=$((ELAPSED + 5))
done
echo "      Connectivity confirmed: O1 → APP1 reachable."

# ── Step 7: Smoke test (30 seconds) ──────────────────────────────────────
echo ""
echo "[7/9] Running 30-second smoke test (normal collection)..."
python3 -m experiments.runner \
    --config experiments/configs/normal_001.yml \
    --duration 30 \
    --ping-count 3
echo "      Smoke test passed."

# ── Step 8: Run all Phase A experiments ──────────────────────────────────
echo ""
echo "[8/9] Running Phase A experiments..."
echo ""

run_experiment() {
    local config="$1"
    local label="$2"
    echo "----------------------------------------------------------------------"
    echo "  Experiment: $label"
    echo "  Config:     $config"
    echo "  Started:    $(date)"
    echo "----------------------------------------------------------------------"
    python3 -m experiments.runner --config "$config"
    echo "  Finished:   $(date)"
    echo ""
}

# Normal baseline — appends to normal_telemetry.csv
run_experiment "experiments/configs/normal_001.yml"       "Normal baseline"

# Fault experiments
run_experiment "experiments/configs/packet_loss_10.yml"   "10% packet loss"
run_experiment "experiments/configs/packet_loss_30.yml"   "30% packet loss (regenerated)"
run_experiment "experiments/configs/packet_loss_50.yml"   "50% packet loss"
run_experiment "experiments/configs/latency_50ms.yml"     "50ms added latency"

# Recovery — collect normal data immediately after last fault is removed
run_experiment "experiments/configs/recovery_001.yml"     "Post-fault recovery"

echo "      All Phase A experiments complete."

# ── Step 9: Validate all datasets ────────────────────────────────────────
echo ""
echo "[9/9] Validating all collected datasets..."
python3 -m validation.dataset_validator \
    --all \
    --report results/data_quality_phase_a.json

echo ""
echo "======================================================================"
echo "  Setup and collection complete."
echo "  $(date)"
echo "  Results:      experiments/results/"
echo "  Data quality: results/data_quality_phase_a.json"
echo "  Log:          $LOG_FILE"
echo "======================================================================"
