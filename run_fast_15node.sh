#!/bin/bash
# FAST 15-node experiments - optimized for speed

echo "════════════════════════════════════════════════════════════"
echo " 🚀 FAST 15-NODE EXPERIMENTS (20 experiments)"
echo "════════════════════════════════════════════════════════════"
echo ""
echo "OPTIMIZATIONS:"
echo "  • Parallel Docker collection (15 threads)"
echo "  • Reduced collection phases (10-30-10 instead of 30-90-30)"
echo "  • Skipped CPU/memory checks"
echo "  • Reduced timeouts"
echo ""
echo "Expected: ~5-7 min/experiment = ~2 hours total"
echo ""

# Kill any running experiments
echo "Stopping old experiments..."
pkill -f "run_quick_experiments.sh" 2>/dev/null
pkill -f "run_single_15node_experiment.py" 2>/dev/null
sleep 2

source venv/bin/activate

CONFIGS=$(ls experiments/configs/15node_quick/*.yml 2>/dev/null | wc -l)

if [ $CONFIGS -eq 0 ]; then
    echo "❌ No configs found! Run: python3 generate_quick_experiments.py"
    exit 1
fi

echo "Found $CONFIGS experiments"
echo ""

START_TIME=$(date +%s)
COUNT=0
FAILED=0

for config in experiments/configs/15node_quick/*.yml; do
    COUNT=$((COUNT + 1))
    CONFIG_NAME=$(basename $config .yml)
    
    ELAPSED=$(($(date +%s) - START_TIME))
    ELAPSED_MIN=$((ELAPSED / 60))
    
    echo "[$COUNT/$CONFIGS] $CONFIG_NAME (elapsed: ${ELAPSED_MIN}m)"
    
    OUTPUT=$(python3 run_single_15node_experiment.py $config 2>&1)
    
    if echo "$OUTPUT" | grep -qE "(✅|SUCCESS|Output file exists)"; then
        SAMPLES=$(echo "$OUTPUT" | grep -oP '\d+ samples' | head -1)
        echo "  ✓ Success - $SAMPLES"
    else
        echo "  ✗ Failed"
        echo "$OUTPUT" | tail -5
        FAILED=$((FAILED + 1))
    fi
    
    echo ""
done

TOTAL_TIME=$(($(date +%s) - START_TIME))
TOTAL_MIN=$((TOTAL_TIME / 60))

echo "════════════════════════════════════════════════════════════"
echo " ✅ EXPERIMENTS COMPLETE!"
echo "════════════════════════════════════════════════════════════"
echo ""
echo "Total: $COUNT experiments"
echo "Success: $((COUNT - FAILED))"
echo "Failed: $FAILED"
echo "Time: ${TOTAL_MIN} minutes"
echo ""
echo "Data files: telemetry/data/"
ls -lh telemetry/data/15node_*.csv 2>/dev/null | wc -l
echo ""
echo "Total samples:"
wc -l telemetry/data/15node_*.csv 2>/dev/null | tail -1
echo ""
echo "Next steps:"
echo "  1. python3 train_15node_model.py"
echo "  2. python3 generate_publication_results.py"
echo ""
