# RealSense와 ROS 2로 맵핑·재위치추정

Ubuntu 24.04와 ROS 2 Jazzy에서 `realsense2_camera`, `rtabmap_ros`, `imu_filter_madgwick`, RViz2를 사용한다. 아래는 RTAB-Map 실시간 경로다. 레포에 포함된 Python 벤치마크의 `feature_map.npz`와 RTAB-Map의 `.db`는 각각 해당 구현에서 열린다. 명령과 입력 이름은 공식 소스를 기준으로 맞췄으며, 이 레포의 실측 결과는 공개 기록 재생에서 얻었다. [RealSense ROS 2](https://github.com/realsenseai/realsense-ros), [RTAB-Map ROS 2](https://github.com/introlab/rtabmap_ros)

## 1. RGB·깊이·IMU 확인

각 터미널에서 ROS 환경을 불러온 뒤 카메라를 실행한다.

```bash
source /opt/ros/jazzy/setup.bash
ros2 launch realsense2_camera rs_launch.py \
  enable_color:=true enable_depth:=true align_depth.enable:=true \
  enable_sync:=true enable_gyro:=true enable_accel:=true unite_imu_method:=2
```

`/camera/camera/color/image_raw`, `/camera/camera/aligned_depth_to_color/image_raw`, `/camera/camera/color/camera_info`에서 프레임 크기와 수신율을 확인한다. RGB-D 입력만으로 시작할 수 있다. D435i의 관성 데이터로 중력 방향을 쓰려면 아래 필터를 올리고 다음 명령의 `imu_topic:=/imu/data wait_imu_to_init:=true`를 추가한다.

```bash
ros2 run imu_filter_madgwick imu_filter_madgwick_node --ros-args \
  -p use_mag:=false -p publish_tf:=false -r imu/data_raw:=/camera/camera/imu
```

## 2. 지도 생성과 저장

카메라 단독 테스트에는 `camera_link`를 사용한다. 로봇에 장착한다면 `frame_id:=base_link`로 바꾸고 `base_link`에서 카메라로의 고정 장착 변환을 별도로 발행한다.

```bash
mkdir -p "$PWD/maps"
export RGBD_MAP_DB="$PWD/maps/site-a.db"
bash scripts/rtabmap_perception.sh map "$RGBD_MAP_DB"
```

한 바퀴 돌며 이미 본 구역을 다른 시점에서도 다시 관측한다. RViz에서 `/map`과 카메라 궤적을 확인한 뒤 `Ctrl+C`로 정상 종료하여 DB가 닫히게 한다. 기존 파일을 지정하면 이전 기록과 같은 DB를 여므로 새 현장은 새 파일명을 쓴다.

## 3. 같은 지도를 재로딩

```bash
bash scripts/rtabmap_perception.sh localize "$RGBD_MAP_DB"
```

카메라를 지도에 들어 있는 다른 위치에 두고 저장 지도의 특징과 재정합되는지 확인한다. `ros2 run tf2_ros tf2_echo map camera_link`로 위치 변화를 확인하고, 지도에 들어 있는 곳과 지도 밖에서 각각 어떻게 동작하는지 기록한다. `map → odom`은 RTAB-Map이, `odom → camera_link`는 시각 오도메트리가 담당한다. 다른 추정기도 붙일 때 같은 TF 변환을 중복 발행하지 않도록 한다. [RTAB-Map localization 플래그](https://github.com/introlab/rtabmap_ros/blob/ros2/rtabmap_launch/launch/rtabmap.launch.py), [ROS 2 좌표계 역할](https://docs.nav2.org/jazzy/getting_started/navigation_concepts/state_estimation/)

## Isaac ROS 경로

NVIDIA 장비에서는 D435i의 스테레오 데이터를 기록해 cuVSLAM·cuVGL·점유지도를 생성하는 공식 경로도 있다. 이 워크플로에서는 cuVGL이 저장 지도에서 초기 위치를 찾고 cuVSLAM이 그 위치를 이어서 추적한다. 입력 캘리브레이션과 GPU·ROS 버전 요구사항을 해당 릴리스 문서에서 확인한다. [Isaac ROS D435i 지도 제작·재위치추정](https://nvidia-isaac-ros.github.io/v/release-5.1/concepts/visual_global_localization/tutorials/tutorial_map_creation.html)
