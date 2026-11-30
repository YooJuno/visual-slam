#!/usr/bin/env bash
set -eo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
map_yaml=$(realpath "${1:?Pass the occupancy.yaml path}")
output=$(realpath -m "${2:?Pass an output directory}")
shift 2
mkdir -p "$output"
source /opt/ros/jazzy/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-77}"
export OPENBLAS_NUM_THREADS=1
export ROS_LOG_DIR="$output/ros"
ros2 launch "$here/launch.py" map_yaml:="$map_yaml" > "$output/nav2.log" 2>&1 &
nav2_pid=$!
cleanup() {
  kill -INT "$nav2_pid" 2>/dev/null || true
  for ((tries = 0; tries < 20; tries++)); do
    kill -0 "$nav2_pid" 2>/dev/null || break
    sleep 0.1
  done
  kill -TERM "$nav2_pid" 2>/dev/null || true
  wait "$nav2_pid" || true
}
trap cleanup EXIT
python3 -u "$here/drive.py" "$map_yaml" "$output" "$@"
