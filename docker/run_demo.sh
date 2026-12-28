#!/bin/bash
# Live run (Gazebo + the authors' nodes + recorder), then the evaluation. See the Dockerfile header.
# Default: a short drive and 10 scans. FULL=1: the whole tunnel and 110 scans, as in the replication log.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${VSGP_OUT:-$(mktemp -d)}"
mkdir -p "$OUT"
if [ -n "$FULL" ]; then SIM_LIMIT="${SIM_LIMIT:-420}" N_SCANS="${N_SCANS:-110}"; fi
source "$HERE/../devel/setup.bash"
export ROS_LOG_DIR="$OUT/roslog" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

if [ -z "$SKIP_LIVE" ]; then
  roslaunch "$HERE/demo.launch" > "$OUT/roslaunch.log" 2>&1 &
  LAUNCH=$!
  trap 'kill -INT $LAUNCH 2>/dev/null || true' EXIT
  for _ in $(seq 60); do rosparam get /rosdistro > /dev/null 2>&1 && break; sleep 1; done
  timeout -k 30 $(( ${WALL_LIMIT:-5400} + 4000 )) python3 "$HERE/record_scans.py" --out "$OUT" \
    --waypoints "$HERE/../src/waypts_nav_pid/cave_track" \
    --sim-limit "${SIM_LIMIT:-30}" --wall-limit "${WALL_LIMIT:-5400}" --drain 3600
  kill -INT $LAUNCH 2>/dev/null || true
  for _ in $(seq 60); do kill -0 $LAUNCH 2>/dev/null || break; sleep 1; done
  trap - EXIT
fi
timeout -k 30 10800 python3 "$HERE/evaluate.py" --out "$OUT" --n-scans "${N_SCANS:-10}"
