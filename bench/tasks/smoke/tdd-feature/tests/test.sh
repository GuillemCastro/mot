#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

python3 - <<'PY'
import sys
import pytest
sys.path.insert(0, "/workspace")
from durations import parse_duration

assert parse_duration("500ms") == 500
assert parse_duration("1.5s") == 1500
assert parse_duration("1h 30m") == 5_400_000
assert parse_duration("2m15s") == 135_000
assert parse_duration("  1d 2h 3m 4s 5ms ") == 86_400_000 + 7_200_000 + 180_000 + 4_000 + 5
assert parse_duration("0s") == 0

for bad in ("", "   ", "-5s", "10w", "1s 2s", "abc", "5", "ms"):
    try:
        parse_duration(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Expected ValueError for {bad!r}")
PY

if [ $? -eq 0 ]; then
    echo "1" > /logs/verifier/reward.txt
else
    echo "0" > /logs/verifier/reward.txt
fi
