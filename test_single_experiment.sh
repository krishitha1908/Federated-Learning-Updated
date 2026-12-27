#!/bin/bash
# Test a single experiment before running all 98

echo "════════════════════════════════════════════════════════════"
echo " TESTING SINGLE EXPERIMENT ON 15-NODE NETWORK"
echo "════════════════════════════════════════════════════════════"
echo ""

# Use baseline experiment (no faults, quick to test)
TEST_CONFIG="experiments/configs/15node/baseline.yml"

if [ ! -f "$TEST_CONFIG" ]; then
    echo "Error: Test config not found: $TEST_CONFIG"
    exit 1
fi

echo "Running test experiment: baseline"
echo "This should take ~5 minutes..."
echo ""

source venv/bin/activate
python3 run_single_15node_experiment.py $TEST_CONFIG

if [ $? -eq 0 ]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo " ✅ TEST PASSED!"
    echo "════════════════════════════════════════════════════════════"
    echo ""
    echo "Single experiment works correctly."
    echo ""
    echo "Next step: Run ALL experiments (takes 8-10 hours)"
    echo "  chmod +x run_15node_experiments.sh"
    echo "  nohup ./run_15node_experiments.sh > experiments_15node.log 2>&1 &"
    echo ""
    echo "Monitor progress:"
    echo "  tail -f experiments_15node.log"
    echo ""
else
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo " ❌ TEST FAILED"
    echo "════════════════════════════════════════════════════════════"
    echo ""
    echo "Check the error messages above and fix before running all."
    echo ""
fi
