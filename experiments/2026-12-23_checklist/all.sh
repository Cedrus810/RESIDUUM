#!/usr/bin/env bash
# gpu-host, repo root: build, the rest of the re-timing (old build), tests, comparison. Each step
# resumes. Stops at the first failure. To stop by hand: kill this script first, then its children.
R=experiments/2026-12-23_checklist/run.sh
say() { echo "$(date '+%F %T') $*"; }
say build; bash $R build || { say "stopped: build"; exit 1; }
say re-timing; bash experiments/2026-12-23_retime/run.sh >> experiments/2026-12-23_retime/run.log 2>&1; tail -n 1 experiments/2026-12-23_retime/run.log
tail -n 1 experiments/2026-12-23_retime/run.log | grep -q finished || { say "stopped: re-timing"; exit 1; }
say tests; bash $R test; [ "${PIPESTATUS[0]}" = 0 ] || { say "stopped: tests"; exit 1; }
say compare; bash $R compare || { say "stopped: compare"; exit 1; }
say "all finished"
