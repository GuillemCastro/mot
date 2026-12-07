#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier

python3 - <<'PY'
import inspect
import sys
sys.path.insert(0, "/workspace")
import handlers

def fail_until(n):
    def _fn(attempt):
        if attempt < n:
            raise RuntimeError("transient")
        return f"ok:{attempt}"
    return _fn

# gamma must succeed on 4th attempt (attempt == 3) and use delay *= 2
assert handlers.handle_gamma(fail_until(3)) == "ok:3"
gamma_src = inspect.getsource(handlers.handle_gamma)
assert "max_retries = 4" in gamma_src
assert "delay *= 2" in gamma_src

# alpha, beta, delta must remain untouched (fail on 3rd attempt)
for fn in (handlers.handle_alpha, handlers.handle_beta, handlers.handle_delta):
    src = inspect.getsource(fn)
    assert "max_retries = 2" in src, f"{fn.__name__} was modified"
    assert "delay *= 1" in src, f"{fn.__name__} was modified"
PY

if [ $? -eq 0 ]; then
    echo "1" > /logs/verifier/reward.txt
else
    echo "0" > /logs/verifier/reward.txt
fi
