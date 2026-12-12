FROM python:3.12-slim

WORKDIR /workspace

RUN cat <<'EOF' > /workspace/events.csv
timestamp,service,status,latency_ms
2026-01-01T00:00:01Z,auth,200,45
2026-01-01T00:00:02Z,auth,503,120
2026-01-01T00:00:03Z,auth,200,9
2026-01-01T00:00:04Z,billing,200,15
2026-01-01T00:00:05Z,billing,200,105
2026-01-01T00:00:06Z,search,500,80
2026-01-01T00:00:07Z,search,502,9
2026-01-01T00:00:08Z,search,200,250
EOF

RUN cat <<'EOF' > /workspace/summarize.sh
#!/usr/bin/env bash
set -euo pipefail
# BUGGY implementation
awk -F, '$3 >= 500 { err[$2]++; if ($4 > max[$2]) max[$2] = $4 } END { for (s in err) print s, err[s], max[s] }' /workspace/events.csv > /workspace/report.txt
EOF
RUN chmod +x /workspace/summarize.sh
