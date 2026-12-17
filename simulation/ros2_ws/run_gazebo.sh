#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
WS="${GDSLAM_WS:-$HOME/gdslam_ws}"
SCENARIO="${1:-$REPO/simulation/scenarios/baseline.yaml}"
shift || true
[[ "$SCENARIO" = /* ]] || SCENARIO="$REPO/$SCENARIO"

source /opt/ros/humble/setup.bash
mkdir -p "$WS"
colcon --log-base "$WS/log" build --base-paths "$HERE/src" \
  --build-base "$WS/build" --install-base "$WS/install" >/dev/null
source "$WS/install/setup.bash"
export GDSLAM_ROOT="$REPO"
export GAZEBO_MODEL_DATABASE_URI=""
ros2 launch gdslam_ros sim.launch.py scenario:="$SCENARIO" "$@"
