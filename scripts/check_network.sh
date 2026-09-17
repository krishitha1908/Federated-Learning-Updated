#!/bin/bash

echo "===== Network Connectivity Check ====="

echo "Checking O1 → O2"
docker exec clab-phase1-01 ping -c 2 10.0.1.2

echo "Checking O2 → R1"
docker exec clab-phase1-02 ping -c 2 10.0.2.2

echo "Checking R1 → R2"
docker exec clab-phase1-R1 ping -c 2 10.0.3.2

echo "Checking R2 → SW1"
docker exec clab-phase1-R2 ping -c 2 10.0.4.2

echo "Checking SW1 → APP1"
docker exec clab-phase1-SW1 ping -c 2 10.0.5.2

echo "===== Check Completed ====="
