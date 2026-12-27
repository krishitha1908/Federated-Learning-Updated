#!/bin/bash
# Run QUICK 15-node experiments (20 instead of 98) - Takes ~2 hours

set -e

echo "════════════════════════════════════════════════════════════"
echo " QUICK 15-NODE EXPERIMENTS (20 total, ~2 hours)"
echo "════════════════════════════════════════════════════════════"
echo ""

source venv/bin/activate

CONFIGS=$(ls experiments/configs/15node_quick/*.yml 2>/dev/null | wc -l)

if [ $CONFIGS -eq 0 ]; then
    echo "No configs found! Run: python3 generate_quick_experiments.py"
    exit 1
fi

echo "Found $CONFIGS experiments"
echo "Estimated time: ~$((CONFIGS * 5)) minutes"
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
        echo "  ✓ Success"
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
echo " EXPERIMENTS COMPLETE!"
echo "════════════════════════════════════════════════════════════"
echo ""
echo "Total: $COUNT experiments"
echo "Success: $((COUNT - FAILED))"
echo "Failed: $FAILED"
echo "Time: ${TOTAL_MIN} minutes"
echo ""
echo "Data files: telemetry/data/"
ls telemetry/data/15node_*.csv 2>/dev/null | wc -l
echo ""
echo "Next steps:"
echo "  1. python3 train_15node_quick.py"
echo "  2. python3 generate_publication_metrics.py"
echo ""
