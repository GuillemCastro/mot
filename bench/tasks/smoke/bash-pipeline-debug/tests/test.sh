#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
/workspace/summarize.sh || { echo "0" > /logs/verifier/reward.txt; exit 0; }

expected=$'auth 1 120\nbilling 0 105\nsearch 2 250'
actual=$(tr -d '\r' < /workspace/report.txt | sed '/^[[:space:]]*$/d')

if [ "$actual" = "$expected" ]; then
    echo "1" > /logs/verifier/reward.txt
else
    echo "Expected:"
    echo "$expected"
    echo "Got:"
    echo "$actual"
    echo "0" > /logs/verifier/reward.txt
fi
