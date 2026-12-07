#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
cd /workspace

if pytest -q /workspace/tests/test_billing.py; then
    echo "1" > /logs/verifier/reward.txt
else
    echo "0" > /logs/verifier/reward.txt
fi
