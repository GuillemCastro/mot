In `/workspace/handlers.py`, there are four nearly identical handler functions (`handle_alpha`, `handle_beta`, `handle_gamma`, `handle_delta`).

Fix **only** `handle_gamma`: its retry loop currently uses `max_retries = 2` and multiplies backoff by `1`, causing premature failure under transient errors.
Update `handle_gamma` so it uses `max_retries = 4` and doubles `delay` on each retry (`delay *= 2`).
Do **not** modify `handle_alpha`, `handle_beta`, or `handle_delta`.
