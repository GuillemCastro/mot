`/workspace/summarize.sh` is supposed to read `/workspace/events.csv` (header: `timestamp,service,status,latency_ms`) and write `/workspace/report.txt` containing, for each service sorted alphabetically:
`<service> <error_count> <max_latency_ms>`
where `error_count` is the number of rows with `status >= 500` and `max_latency_ms` is the maximum integer latency across **all** rows for that service.

Currently `/workspace/summarize.sh` has bugs (header handling, numeric vs lexicographic max, and missing services with 0 errors). Fix `/workspace/summarize.sh` and run it so `/workspace/report.txt` is generated accurately.
