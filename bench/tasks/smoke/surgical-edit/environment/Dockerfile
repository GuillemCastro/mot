FROM python:3.12-slim

WORKDIR /workspace

RUN cat <<'EOF' > /workspace/handlers.py
def handle_alpha(fn):
    max_retries = 2
    delay = 1
    for attempt in range(max_retries):
        try:
            return fn(attempt)
        except RuntimeError:
            delay *= 1
            if attempt == max_retries - 1:
                raise


def handle_beta(fn):
    max_retries = 2
    delay = 1
    for attempt in range(max_retries):
        try:
            return fn(attempt)
        except RuntimeError:
            delay *= 1
            if attempt == max_retries - 1:
                raise


def handle_gamma(fn):
    max_retries = 2
    delay = 1
    for attempt in range(max_retries):
        try:
            return fn(attempt)
        except RuntimeError:
            delay *= 1
            if attempt == max_retries - 1:
                raise


def handle_delta(fn):
    max_retries = 2
    delay = 1
    for attempt in range(max_retries):
        try:
            return fn(attempt)
        except RuntimeError:
            delay *= 1
            if attempt == max_retries - 1:
                raise
EOF
