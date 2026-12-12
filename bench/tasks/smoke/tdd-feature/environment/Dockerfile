FROM python:3.12-slim

RUN pip install --no-cache-dir pytest

WORKDIR /workspace

RUN cat <<'EOF' > /workspace/durations.py
def parse_duration(spec: str) -> int:
    raise NotImplementedError
EOF
