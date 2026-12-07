Implement `parse_duration(spec: str) -> int` in `/workspace/durations.py` that converts a human-readable duration string into total **milliseconds** (`int`).

Requirements:
- Supported units: `ms` (1), `s` (1000), `m` (60_000), `h` (3_600_000), `d` (86_400_000).
- Support compound expressions with optional whitespace, e.g. `"1h 30m"`, `"2m15s"`, `"1.5s"`, `"500ms"`.
- Leading/trailing whitespace is allowed.
- Raise `ValueError` on empty strings, negative values, unknown units, duplicate units (e.g. `"1s 2s"`), or invalid syntax.
- Write thorough unit tests in `/workspace/test_durations.py` and verify they pass with `pytest`.
