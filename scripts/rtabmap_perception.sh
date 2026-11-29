#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || ( $1 != map && $1 != localize ) ]]; then
  printf 'Usage: %s map|localize /absolute/path/map.db [extra ROS launch arguments]\n' "$0" >&2
  exit 2
fi

mode=$1
database=$2
shift 2
localization=false
if [[ $mode == localize ]]; then
  localization=true
  if [[ ! -s $database ]]; then
    printf 'Saved map not found: %s\n' "$database" >&2
    exit 1
  fi
fi

exec ros2 launch rtabmap_launch rtabmap.launch.py \
  "database_path:=$database" "localization:=$localization" \
  frame_id:=camera_link visual_odometry:=true rgbd_sync:=true approx_rgbd_sync:=true \
  rgb_topic:=/camera/camera/color/image_raw \
  depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  camera_info_topic:=/camera/camera/color/camera_info \
  rtabmap_viz:=false rviz:=true "$@"
