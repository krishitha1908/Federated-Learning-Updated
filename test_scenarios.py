#!/usr/bin/env python3
import json

f = open('scenarios/fault_scenarios.json')
data = json.load(f)
print(f'Total scenarios: {len(data["scenarios"])}')
print(f'First 5 scenarios:')
for s in data['scenarios'][:5]:
    print(f'  - {s["scenario_id"]}')
