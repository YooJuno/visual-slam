# visual-slam

공개 스테레오·RGB-D 기록으로 **Feature Tracking → Visual Odometry → Loop Closure → 3D Point Cloud·2D Occupancy Grid → Visual Relocalization**을 실행합니다. 메인 C++ 경로는 OpenCV·Eigen·Ceres를 사용합니다. [Visual SLAM 글](https://yoojuno.github.io/blog/visual-slam/)

## SLAM Architecture

| 단계 | 입력 | 출력 |
| --- | --- | --- |
| **Front End** | 스테레오·RGB-D 영상과 카메라 보정값 | ORB·PnP-RANSAC으로 구한 raw odometry, 키프레임, 인접·재방문 edge |
| **Back End** | 키프레임 초기 자세와 edge의 상대 변환·가중치 | Eigen·Ceres Pose Graph 최적화로 보정한 자세 |
| **Mapping** | 보정된 키프레임 자세와 depth | 3D Point Cloud, 2D Occupancy Grid, 저장용 feature map |

**Loop Closure**는 Front End에서 재방문을 검출·검증하고, Back End에서 그 제약을 전체 궤적 보정에 적용하는 과정입니다. `track()`이 영상 순서대로 카메라 이동을 추정한 뒤 `collect_edges()`가 인접·재방문 edge를 만듭니다. `solve_pose_graph()`는 두 제약을 함께 풀어 키프레임 자세를 보정합니다. Visual Relocalization은 저장한 feature map을 읽어 새 영상의 자세를 구합니다. [Tracking](cpp/src/tracking.cpp) · [Edge 생성과 최적화](cpp/src/graph.cpp) · [KITTI 02 Loop Closure](https://yoojuno.github.io/blog/visual-slam/#loop-closure)

## C++ 실행

### 빌드

```bash
sudo apt-get install build-essential cmake libopencv-dev libeigen3-dev libceres-dev ffmpeg
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
build/visual_slam --help
```

### KITTI 02 Stereo

**5.07 km · 483.28초 · 스테레오 4,661쌍.** 기준 자세가 공개된 KITTI 00–10 중 기준 궤적의 누적 거리가 가장 긴 시퀀스입니다. `--depth-stride 2`는 왼쪽 영상 4,661장을 보관하고 짝수 번호 스테레오 2,331쌍에서 depth를 만듭니다. 같은 지도에 홀수 번호 영상을 질의합니다. [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

```bash
python -m pip install -e ".[report]"
python scripts/fetch_kitti_sequence.py 02 data/kitti-source
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile
with ZipFile("data/kitti-source/data_odometry_poses.zip") as poses:
    Path("data/kitti-02-pose-matrices.txt").write_bytes(poses.read("dataset/poses/02.txt"))
PY

build/visual_slam stereo data/kitti-source/dataset/sequences/02 data/kitti02-native \
  --reference data/kitti-02-pose-matrices.txt --depth-stride 2 --threads 4
build/visual_slam map data/kitti02-native runs/cpp/kitti02-global \
  --trace --grid-example-s 187.2776
build/visual_slam map data/kitti02-native runs/cpp/kitti02-off --loop off --no-grid
python scripts/render_vslam_features.py data/kitti02-native runs/cpp/kitti02-media \
  --native-run runs/cpp/kitti02-global --clip-seconds 9 --name kitti02-vslam-features --no-header
python scripts/render_kitti_loops.py data/kitti02-native runs/cpp/kitti02-off \
  runs/cpp/kitti02-global runs/cpp/kitti02-comparison
```

![KITTI 02의 현재 영상에 청록색 이전 위치와 빨간색 현재 위치를 이어 표시](docs/media/kitti02-vslam-features.gif)

위 GIF는 338.50–347.21초의 실제 매칭입니다. 전체 주행 2,331프레임을 추적했고 loop edge 22개를 검증했습니다. 위치 APE RMSE는 인접 edge만 적용했을 때 47.09 m, Loop Closure 적용 후 12.62 m였습니다. [재방문 GIF](docs/media/kitti02-cpp-revisit.gif) · [궤적 비교](docs/media/kitti02-cpp-loop.png) · [평가 수치](docs/results/cpp/kitti02/metrics.json)

### 2D Occupancy Grid

저장한 feature map과 원본 depth에서 격자만 다시 생성할 수 있습니다. `--grid-example-s`는 지정 시각에 가까운 키프레임의 픽셀, 지도 좌표, 바닥 기준 높이, 분류를 CSV로 저장합니다.

```bash
build/visual_slam grid data/kitti02-native runs/cpp/kitti02-global/feature_map.yml.gz \
  runs/cpp/kitti02-grid-1m --grid-resolution 1
python scripts/render_cpp_grid.py data/kitti02-native runs/cpp/kitti02-global \
  runs/cpp/kitti02-global/grid-pipeline.png
python scripts/render_grid_resolution.py runs/cpp/kitti02-grid-1m runs/cpp/kitti02-global \
  runs/cpp/kitti02-global/grid-resolution.png --zoom 676 712 -335 -311
```

![KITTI 02 전체의 1.00 m 및 0.50 m 점유 격자와 같은 도로 구간 확대](docs/media/kitti02-grid-resolution.png)

- **한 프레임의 관측** · depth를 3D로 역투영하고 보정된 자세로 옮깁니다. 로컬 바닥 평면 기준으로 분류한 뒤, 바닥까지의 ray로 free를, 장애물의 위치로 hit를 기록합니다. 같은 프레임에서 겹치면 hit를 기록합니다.
- **확정 규칙** · `3 × hit − free`가 −2 이하면 free입니다. hit가 2회 이상이고 점수가 +2 이상이면 occupied입니다. 그 외는 unknown으로 둡니다.
- **KITTI 02** · 유효 관측이 있는 키프레임 1,136개로 1.00 m 격자 949×604셀, 0.50 m 격자 1,895×1,206셀을 만들었습니다. [0.50 m PGM·YAML](docs/results/cpp/kitti02/) · [1.00 m PGM·YAML](docs/results/cpp/kitti02/grid-1m/)

같은 그림에서 관측과 누적 결과를 따로 렌더링하려면 각각 `--panel ground` 또는 `--panel grid`를 지정합니다. [단계별 그림](https://yoojuno.github.io/blog/visual-slam/#2d-occupancy-grid)

### 저장 지도와 RGB-only 질의

도로 전 구간에서 홀수 번호 영상 233장을 골라 위와 같은 저장 지도에 RGB-only 질의를 합니다. 질의마다 처음부터 후보를 찾습니다.

```bash
build/visual_slam localize data/kitti02-native runs/cpp/kitti02-global/feature_map.yml.gz \
  runs/cpp/kitti02-query --stride 20 --offset 1 --rgb-only
python scripts/evaluate_cpp.py data/kitti02-native runs/cpp/kitti02-global --queries runs/cpp/kitti02-query
python scripts/render_cpp_relocalization.py data/kitti02-native runs/cpp/kitti02-global \
  runs/cpp/kitti02-query runs/cpp/kitti02-global runs/cpp/kitti02-query/relocalization.png \
  --timestamp 187
```

233장 모두의 위치를 추정했습니다. 지도에 맞춘 강체 정렬을 적용한 위치 오차는 중앙값 10.45 m, RMSE 12.70 m였습니다. [격자 위의 위치 추정값](docs/media/kitti02-cpp-relocalization.png) · [질의별 결과](docs/results/cpp/kitti02/queries.csv)

### RealSense D435i와 RGB-D

DLR **Minimal Texture Dataset**에서 `10-14/forward_backward_01.bag`과 `10-14/triangle_02.bag` 및 각 공개 `_groundtruth.txt`를 다운로드합니다. 변환 도구는 ROS 설치 없이 `rosbags`로 color·aligned depth와 CameraInfo를 읽습니다. 30 Hz의 3프레임마다 같은 이미지 타임스탬프의 한 쌍을 저장합니다. [DLR 데이터·다운로드](https://huggingface.co/datasets/vslamlab/minimal)

```bash
python -m pip install -e ".[report]"
python -m pip install rosbags==0.11.0

seq=forward_backward_01  # triangle_02도 같은 절차
python scripts/convert_d435i_bag.py "data/d435i-source/$seq.bag" "data/$seq-rgbd" --step 3 \
  --groundtruth "data/d435i-source/${seq}_groundtruth.txt"
build/visual_slam map "data/$seq-rgbd" "runs/cpp/$seq" \
  --keyframe-m 0.15 --loop-min-s 8 --loop-min-m 1 --voxel-m 0.03 --no-grid
python scripts/evaluate_cpp.py "data/$seq-rgbd" "runs/cpp/$seq"
```

`map`은 TUM 방식의 `rgb.txt`, `depth.txt`, `camera.json`을 사용합니다. TUM 원본처럼 JSON이 없는 경우 `--camera configs/tum-fr3.json`으로 지정합니다. D435i에서는 3D `map.ply`를 내보냈습니다. KITTI와 Málaga에서는 도로 격자 `occupancy.pgm`과 `occupancy.yaml`도 생성했습니다.

| 모듈 | 역할 |
| --- | --- |
| [dataset.cpp](cpp/src/dataset.cpp) | 시각 동기화, intrinsics, StereoSGBM, feature map 저장·로드 |
| [tracking.cpp](cpp/src/tracking.cpp) | ORB·Hamming matching, 3D–2D PnP, depth 검증, Lucas–Kanade fallback |
| [graph.cpp](cpp/src/graph.cpp) | ORB retrieval, 양방향 Loop 검증, 회전·위치 초기화, Ceres 최적화 |
| [grid.cpp](cpp/src/grid.cpp) | point cloud 합성, Ground Plane Estimation, Ray Casting, PGM·YAML |
| [main.cpp](cpp/src/main.cpp) | `stereo`·`map`·`grid`·`localize`와 프레임별 기록 |

- `odometry-raw.txt`와 `odometry.txt`는 보정 전후 TUM-format 궤적입니다. `loop-closures.json`은 확인된 재방문 쌍과 잔차를 담습니다.
- `feature_map.yml.gz`에는 보정된 키프레임 자세, depth에서 복원한 3D landmark, ORB descriptor와 검색 signature가 들어갑니다. PGM은 2D 점유 격자입니다.
- KITTI APE는 스케일 고정 강체 정렬로 계산합니다. 위 `stereo --reference FILE`은 공식 기준 자세를 `groundtruth.txt`로 변환합니다. `python scripts/evaluate_cpp.py DATASET RUN`으로 APE를 계산합니다.
- `src/rgbd_map_lab/`에는 Python 기준 구현이 있습니다. 아래 실험은 사용한 구현과 데이터 경로를 함께 확인할 수 있습니다.

### C++ 실험 결과

| 데이터셋 | 추적 프레임 | Loop Edges | 결과 |
| --- | ---: | ---: | --- |
| [KITTI 02](docs/results/cpp/kitti02/) | 2,331/2,331 | 22 | 인접 edge 47.09 m → Loop Closure 12.62 m APE RMSE. RGB-only 질의 233/233 |
| [KITTI 07](docs/results/cpp/kitti07/) | 1,101/1,101 | 3 | 인접 edge만 9.28 m → Loop Closure 적용 2.23 m APE RMSE. RGB-only 홀수 프레임 질의 110/110 |
| [D435i forward_backward_01](docs/results/cpp/d435i-forward/) | 661/661 | 1 | 34.93 → 13.70 cm APE RMSE |
| [D435i triangle_02](docs/results/cpp/d435i-triangle/) | 415/788 | 0 | 추적된 프레임의 APE RMSE 75.23 cm |
| [TUM Long Office](docs/results/cpp/tum-office/) | 498/498 | 12 | 26.34 → 3.64 cm APE RMSE |
| [Málaga 03](docs/results/cpp/malaga03/) | 412/412 | 0 | 0.25 m/셀, 798×514셀 |
| [TartanAir Night 전방](docs/results/cpp/tartan-front/) / [우측](docs/results/cpp/tartan-right/) | 30/83 / 15/83 | 0 | 동일 구간의 두 카메라를 각각 처리 |

[D435i Tracking GIF](docs/media/d435i-cpp-features.gif) · [D435i RGB-D·궤적·3D 점군](docs/media/d435i-cpp-run.png) · [KITTI Loop Closure 비교](docs/media/kitti07-cpp-loop.png)

## KITTI 장거리 도로와 루프 클로징

KITTI Odometry `06`과 `07`은 독일 카를스루에의 실제 차량 주행입니다. 각각 1,101쌍의 정합 흑백 스테레오 영상이 있으며, 114초 동안 `06`은 약 **1.23km**, `07`은 약 **695m**를 주행합니다. 거리 계산에는 KITTI 기준 궤적을 사용했습니다. 맵핑과 루프 검출은 카메라 영상만 읽고, 기준 자세는 실행 후 평가에 사용했습니다. 같은 기준 자세를 합산하면 더 긴 `05`는 약 2.21km, `00`은 약 3.72km입니다. [KITTI Odometry 공식 데이터](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

![KITTI 07 현재 영상 한 장에 이전 청록색 점과 현재 빨간 점을 실제 특징 대응선으로 연결](docs/media/kitti07-vslam-features.gif)

현재 영상 한 장에서 **청록색은 직전 프레임의 픽셀 위치, 빨간색은 현재 프레임의 픽셀 위치**입니다. 선 하나가 PnP-RANSAC과 깊이 검증을 통과한 대응 하나를 잇습니다. KITTI 07 C++ 실행의 9.98–18.92초 중 87프레임을 추적했습니다. 9초 GIF에서 표시한 대응 수의 중앙값은 14쌍이며, 전체 inlier의 중앙값은 788개입니다. [9초 MP4](docs/media/kitti07-vslam-features.mp4) · [프레임별 수치](docs/results/kitti07/feature-trace.csv)

- **시각 오도메트리** · 같은 시각의 정합 스테레오 좌우 시차를 미터 단위의 깊이로 환산합니다. 이전 영상의 ORB 특징을 깊이로 3D 역투영하고 현재 영상의 2D ORB 위치에 대응시킵니다. PnP-RANSAC으로 두 영상 사이의 회전과 이동을 구한 뒤 상대 자세를 이어 붙입니다. [특징점과 자세 계산 코드](src/rgbd_map_lab/features.py) · [오도메트리 코드](src/rgbd_map_lab/mapping.py)

**Python 기준 실행**

| 시퀀스 | 추적 프레임 | 검증 루프 엣지 | 재방문 시간차 중앙값 | 원시 오도메트리 RMSE | 인접 엣지만 RMSE | 루프 포함 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [KITTI 06 · 1.23km](docs/results/kitti06/) | 1,101/1,101 | 23 | 86.0초 | 7.95m | 2.40m | **2.11m** |
| [KITTI 07 · 695m](docs/results/kitti07/) | 1,101/1,101 | 3 | 110.2초 | 9.23m | 11.01m | **3.04m** |

![KITTI 07에서 루프 적용 전후 궤적, 50cm 해상도 2D 점유지도, 루프 잔차 비교](docs/media/kitti07-loop-closure.png)

`07`에서는 출발 인근으로 돌아와 약 110초 간격의 영상 대응으로 끊어져 보이던 궤적을 연결했습니다. 위 그림의 갈색은 인접 엣지만 사용한 궤적, 청록색은 루프가 포함된 궤적, 파선은 KITTI 기준입니다. 두 시퀀스 모두 검증 상대 자세에 대한 잔차 중앙값은 원시 궤적에서 06이 11.06m, 07이 25.49m였고, 보정 뒤 약 2mm였습니다. 이 잔차는 그래프 제약을 얼마나 만족했는지를 보여줍니다. 위치 정확도는 표에서 기준 궤적과 비교한 APE RMSE로 읽습니다.

[KITTI 06 궤적 비교](docs/media/kitti06-loop-closure.png) · [KITTI 06 실제 재방문 GIF](docs/media/kitti06-loop-closure.gif) · [KITTI 07 실제 재방문 GIF](docs/media/kitti07-loop-closure.gif)

### 2D 점유지도 생성

![KITTI 07 실측 깊이에서 바닥과 장애물을 분류하고 관측을 누적해 2D 점유지도 생성](docs/media/kitti07-grid-pipeline.png)

1. **깊이와 자세** · 키프레임의 유효 깊이를 7픽셀 간격으로 샘플링하고 3D로 역투영합니다. 보정된 키프레임 자세로 지도 좌표에 옮깁니다.
2. **바닥과 장애물** · 첫 바닥 평면으로 격자 좌표계를 잡고 키프레임별로 바닥을 다시 추정합니다. 카메라 주변 24m 이내에서 바닥 기준 0.35m 미만의 바닥 관측과 0.35–2.2m의 장애물 후보를 분류합니다.
3. **셀 관측** · 카메라에서 바닥 지점까지 지난 셀에 빈 공간 관측을 기록하고, 장애물은 해당 좌표의 셀에 점유 관측을 남깁니다. 같은 키프레임의 같은 셀에서 겹치면 점유를 기록합니다.
4. **셀 확정** · 점수는 `3 × 점유 관측 수 − 빈 공간 관측 수`입니다. −2 이하는 빈 공간, 2 이상이며 최소 두 키프레임에서 점유를 관측한 셀은 점유, 나머지는 미확정입니다. KITTI 07은 243개 키프레임에서 500×487셀을 만들었고 06은 1,017×100셀입니다. 해상도는 0.5m/셀입니다. [격자 생성 코드](src/rgbd_map_lab/grid.py) · [06 PGM](docs/results/kitti06/occupancy.pgm) · [06 YAML](docs/results/kitti06/occupancy.yaml) · [07 PGM](docs/results/kitti07/occupancy.pgm) · [07 YAML](docs/results/kitti07/occupancy.yaml)

KITTI의 원본 제공자는 Andreas Geiger, Philip Lenz, Raquel Urtasun 및 KITTI 팀입니다. 결과 이미지와 GIF는 KITTI 영상과 기준 자세에 이 실험의 추정 궤적·지도·주석을 합성했습니다. KITTI 기반 파생 자료는 CC BY-NC-SA 3.0을 따릅니다. [데이터와 인용](https://www.cvlibs.net/datasets/kitti/) · [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)

### 루프 검출과 평가 기준

- `--loop-mode global`은 20초 이상 떨어져 있고 추정 누적 이동거리가 60m 이상인 키프레임 중 전체 영상 ORB가 비슷한 후보 최대 8개를 검사합니다. 매핑 경로의 현재 좌표 차이가 큰 후보도 찾을 수 있습니다.
- 두 방향으로 각각 PnP를 풉니다. 방향당 인라이어 48개 이상, 인라이어 비율 40% 이상, 재투영 오차 중앙값 1.6px 이하와 화면 내 분포를 확인합니다. 두 자세를 합성한 잔차가 0.7m 및 3° 이내면 루프 엣지로 추가합니다. 한 번의 재방문에서 여러 시간 쌍이 기록될 수 있습니다.
- 장거리 비교에서는 첫 자세를 고정한 채 전체 그래프의 회전을 먼저 구하고, 그 회전으로 위치를 초기화한 뒤 강건 손실로 두 값을 함께 보정합니다. `--loop-mode off`는 같은 오도메트리와 최적화에서 인접 엣지만 사용합니다. 두 실행을 각각 KITTI 기준에 3차원 강체 정렬한 뒤 APE RMSE를 잽니다. 스케일은 고정합니다. 기본 `local` 모드는 실내 기록에 쓴 근거리 재방문 검색입니다.
- 스테레오 카메라 간격은 0.537m이며, 깊이는 3.5~60m에서 사용합니다. 초기 바닥으로 2D 좌표계를 잡고, 이후는 키프레임별로 바닥을 추정해 도로 경사와 높이 차이를 반영합니다.

<details>
<summary>KITTI 다운로드, 루프 비교, 2D 지도와 GIF 재현</summary>

아래 [설치](#실행)를 완료하고 KITTI 데이터 사용 목적을 등록합니다. 다운로드 스크립트는 22GB 아카이브에서 지정한 시퀀스의 흑백 카메라 두 채널만 가져옵니다. 공식 `data_odometry_gray.zip`을 갖고 있으면 `--gray-zip /path/to/data_odometry_gray.zip`을 추가합니다. [KITTI 등록과 다운로드 안내](https://www.cvlibs.net/datasets/kitti/user_login.php)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
seq=06  # 07도 동일한 명령으로 실행
python scripts/fetch_kitti_sequence.py "$seq" data/kitti-source
python scripts/convert_kitti.py "data/kitti-source/dataset/sequences/$seq" "data/kitti-$seq-rgbd" \
  --reference data/kitti-source/data_odometry_poses.zip

for mode in off global; do
  rgbd-map-lab map "data/kitti-$seq-rgbd" --camera "data/kitti-$seq-rgbd/camera.json" \
    --out "runs/kitti/$seq-$mode" --map-step 1 --features 2400 --keyframe-distance 3 \
    --voxel-m 0.25 --loop-mode "$mode" --grid --grid-resolution 0.5 \
    --grid-range 24 --grid-min-height 0.35
done

python scripts/render_kitti_loops.py "data/kitti-$seq-rgbd" \
  "runs/kitti/$seq-off" "runs/kitti/$seq-global" "runs/kitti/$seq-comparison"

# KITTI 07 카메라 영상에 PnP 인라이어 대응선 표시
if [ "$seq" = 07 ]; then
  python scripts/render_vslam_features.py data/kitti-07-rgbd runs/kitti/07-vslam-features
fi
```

</details>

## KITTI 07 저장 지도에서 AMCL과 Nav2 주행

- **LaserScan 확대** · 빨간 점은 가상 라이다 `/scan`의 유효 측정 끝점, 옅은 빨간 선은 측정 방향, 파란 화살표는 AMCL 추정 위치와 방향입니다. 녹화한 스캔을 AMCL 자세로 지도에 투영해 로봇 주변 20m × 20m를 표시합니다. [코너 구간 12초 GIF](docs/media/kitti07-laser-scan.gif) · [전체 LaserScan MP4](docs/media/kitti07-laser-scan.mp4)

![KITTI 07 지도 위의 빨간 AMCL 추정점과 확대창의 실시간 AMCL 입자 분포](docs/media/kitti07-amcl-nav2.gif)

**49.49m**를 주행해 Nav2 목표에 도착했습니다. 목표 제출부터 약 **44.73초**, 시뮬레이션 기준 최종 목표 위치 오차 **0.74m**, 지도 밖이나 장애물로 인한 이동 차단 **0회**입니다. [MP4](docs/media/kitti07-amcl-nav2.mp4) · [GIF](docs/media/kitti07-amcl-nav2.gif) · [주행 수치](docs/results/kitti07/amcl-nav2-metrics.json) · [시각별 자세와 명령](docs/results/kitti07/amcl-nav2-trace.csv)

- **영상 표시** · 지도에는 주행 중 실제로 받은 `/amcl_pose`를 약 1초 간격의 빨간 점으로 남깁니다. 오른쪽 확대창은 실시간 `/particle_cloud`에서 최대 120개를 고른 실제 AMCL 입자입니다. [표시에 사용한 입자 좌표](docs/results/kitti07/amcl-nav2-particles.csv.gz)
- **지도** · 스테레오 SLAM에서 생성한 KITTI 07의 50cm 점유지도 PGM·YAML을 MapServer로 열었습니다.
- **위치 추정** · 차동구동 시뮬레이터가 가상 라이다 `/scan`과 바이어스를 넣은 휠 `/odom`을 발행했습니다. AMCL은 약 0.63m·6° 어긋난 초기 자세에서 시작해 `map → odom`을 갱신했습니다. [Nav2 AMCL](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/others/configuring_amcl/)
- **피드백 제어** · NavFn A*가 알려진 공간에서 경로를 계획하고 Regulated Pure Pursuit가 `/cmd_vel`을 발행했습니다. 시뮬레이터가 이 명령으로 이동하면 새 스캔이 들어오는 폐루프 구성입니다. [NavFn](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/planners_plugins/configuring_navfn/) · [Regulated Pure Pursuit](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/controller_plugins/configuring_regulated_pp/)
- **위치 오차** · 목표 제출 이후 약 10Hz 기록에서 최신 추정 자세와 시뮬레이션 기준을 비교했습니다. AMCL 위치 RMSE **0.29m**, 시작 자세에서 누적한 휠 오도메트리 위치 RMSE **5.06m**입니다.
- **반복 실행** · 같은 설정으로 다시 실행했을 때 Nav2 목표 도착, AMCL 위치 RMSE 0.33m, 최종 목표 위치 오차 0.80m를 기록했습니다. [반복 실행 수치](docs/results/kitti07/amcl-nav2-repeat-metrics.json)
- **평가 범위** · 가상 라이다는 같은 점유지도의 점유 셀을 대상으로 레이캐스팅합니다. 시뮬레이션 기준 자세는 센서 생성과 평가에 사용했습니다. 실차 및 실제 라이다 운용은 별도 검증이 필요합니다.

<details>
<summary>ROS 2 Jazzy 실행과 MP4·GIF 생성</summary>

프로젝트 루트에서 실행합니다. 렌더링에는 [Python 환경](#실행)과 `ffmpeg`가 필요합니다.

```bash
docker build -t rgbd-map-lab-nav2:jazzy -f sim/nav2/Dockerfile sim/nav2
mkdir -p runs/nav2/demo
docker run --rm --init --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/workspace:ro" -v "$PWD/runs/nav2/demo:/output" \
  rgbd-map-lab-nav2:jazzy bash /workspace/sim/nav2/run.sh \
  /workspace/docs/results/kitti07/occupancy.yaml /output
python scripts/render_nav2_demo.py docs/results/kitti07 runs/nav2/demo runs/nav2/demo/media
python scripts/render_laser_scan.py docs/results/kitti07 runs/nav2/demo runs/nav2/demo/scan-media
```

</details>

## Málaga 회전교차로 2D 점유지도

스페인 말라가의 회전교차로와 접근 도로 약 **270m**를 차량 스테레오 영상으로 재구성했습니다. 10Hz로 뽑은 412프레임의 자세를 모두 추적했고, 빈 공간·장애물·미관측 영역을 **25cm 해상도**로 나눈 2D 지도를 내보냈습니다. 이 구간에서 검증된 루프 엣지는 0개였습니다. 맵핑 뒤 41개 GPS 샘플과 2D 강체 정렬한 경로의 RMS 차이는 7.81m였습니다. [Málaga Urban 원본 데이터](https://w3.ual.es/~jlblanco/datasets/malaga-urban-dataset/)

![Málaga 실제 도로 영상과 스테레오 깊이, 2D 점유지도](docs/media/road-occupancy.png)

[도로 주행 GIF](docs/media/road-occupancy.gif) · [2D 지도 PGM](docs/results/malaga03/occupancy.pgm) · [Nav2 지도 YAML](docs/results/malaga03/occupancy.yaml)

저장 지도 후보 검색에 이미지 전체 ORB 특징을 사용하자, 지도 생성에서 제외한 도로 프레임의 자세 반환 수가 **21/52 → 52/52장**, 질의 지연 중앙값이 **112 → 19ms**로 개선됐습니다. 같은 주행에서 따로 뽑은 51장도 모두 자세를 반환했습니다. 이 평가는 같은 주행의 홀수 프레임을 질의했습니다. 별도 날짜의 도로 재방문 성능과 절대 위치 정확도는 추가 검증이 필요합니다. [2D 지도 위 결과 비교](docs/media/road-relocalization.png) · [프레임별 결과](docs/results/malaga03/retrieval/)

<details>
<summary>Málaga 데이터 준비와 실행</summary>

```bash
python scripts/fetch_data.py malaga03
python scripts/convert_malaga.py data/archives/malaga03.zip data/malaga03-rgbd --stride 2 --max-depth 35
python scripts/convert_malaga.py data/archives/malaga03.zip data/malaga03-heldout-rgbd \
  --first-frame 1 --stride 16 --max-depth 35
rgbd-map-lab map data/malaga03-rgbd --camera data/malaga03-rgbd/camera.json \
  --out runs/malaga03 --map-step 1 --features 1900 --keyframe-distance 1.4 --voxel-m 0.15 \
  --grid --grid-resolution 0.25 --grid-range 22 --grid-min-height 0.33
rgbd-map-lab localize data/malaga03-heldout-rgbd --map runs/malaga03 \
  --out runs/malaga03-query --query-step 1 --features 1900
```

같은 지도에서 비교하려면 `localize`에 `--landmark-retrieval`을, 질의 깊이를 끄려면 `--rgb-only`를 추가합니다. 두 번째 질의 묶음은 `--first-frame 9`로 별도 변환합니다.

</details>

## 저장 지도 재위치추정 예시

![TUM Desk 질의 영상과 저장 지도에서 추정한 위치가 나란히 재생된다](docs/media/desk-relocalization.gif)

*TUM `freiburg1_desk` 기록을 재생한 GIF. 왼쪽은 맵핑에 사용하지 않은 RGB 프레임, 오른쪽의 채워진 점은 저장 지도에서 찾은 위치, 빈 원은 평가용 모션 캡처 위치입니다.*

## 실행

Python 3.11 이상이 필요합니다. Ubuntu에 가상환경 모듈이 없다면 `python3-venv` 패키지를 설치합니다. 아래는 실제 Kinect 기록의 다운로드, 지도 생성, 지도 재로딩, 평가 및 결과 영상 생성까지 실행하는 예입니다.

```bash
git clone https://github.com/YooJuno/visual-slam.git
cd visual-slam
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[report,test]'
python scripts/fetch_data.py desk

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  rgbd-map-lab benchmark data/rgbd_dataset_freiburg1_desk \
  --camera configs/tum-default.json --out runs/desk \
  --map-fraction 0.75 --map-step 3 --query-step 3 --compare --media
```

별도 기록으로 맵핑과 재위치추정을 실행할 수도 있습니다. 각 기록은 `rgb.txt`와 등록된 깊이의 `depth.txt`를 사용합니다. 질의에 RGB만 있을 때는 `--rgb-only`를 지정합니다.

```bash
rgbd-map-lab map /path/to/mapping_recording --camera configs/my-camera.json --out runs/site-a
rgbd-map-lab localize /path/to/query_recording --map runs/site-a --out runs/site-a-queries
```

## 인지 파이프라인과 출력 파일

1. **입력** · `rgb.txt`와 `depth.txt`의 RGB·정합 깊이를 20ms 이내에서 일대일로 연결합니다. 정합 스테레오는 StereoSGBM 시차와 캘리브레이션으로 등록 깊이를 만듭니다.
2. **오도메트리** · 기준 영상 ORB 점을 깊이로 역투영하고, 다음 영상의 2D 대응점과 PnP-RANSAC으로 상대 자세를 계산합니다. 인라이어 수·영상 내 분포·재투영 오차를 확인하고, 깊이가 있으면 예측 깊이와 비교합니다. 직전 프레임에서 실패하면 최근 키프레임과 짧은 양방향 광류 추적을 확인합니다.
3. **루프와 지도** · 이동 거리·각도·경과 시간으로 고른 키프레임에 인접 엣지와 검증된 재방문 엣지를 연결합니다. 첫 자세를 고정하고 포즈 그래프를 보정합니다. 보정한 자세로 3D 점군을 쌓고, 바닥까지 이어지는 광선과 반복 관측한 높이별 장애물을 2D 셀에 누적합니다.
4. **저장 지도에서 위치 찾기** · 각 질의의 이미지 전체 ORB 히스토그램으로 후보 키프레임을 고릅니다. 깊이가 있는 지도 랜드마크로만 자세를 계산합니다. 질의 깊이는 추가 검증에 사용하며 `--rgb-only`로 끌 수 있습니다.

| 출력 | 확인할 것 |
| --- | --- |
| `feature_map.npz` | 캘리브레이션, 키프레임 자세, 3D 랜드마크, 후보 검색용 ORB 히스토그램. `localize --map`으로 다시 엽니다. |
| `odometry-raw.txt`, `odometry.txt` | 첫 RGB 카메라 optical 좌표계에서 보정 전·후의 미터 단위 자세. X는 오른쪽, Y는 아래, Z는 전방입니다. |
| `loop-closures.json` | 검증된 재방문 시각 쌍, 인라이어 수, 루프 제약의 보정 전·후 위치 잔차. |
| `map.ply`, `occupancy.pgm`, `occupancy.yaml` | 3D 점군과 Nav2 MapServer용 2D 점유지도. 흰색은 빈 공간, 검은색은 점유, 회색은 미관측입니다. |
| `occupancy.json` | optical 지도와 `grid` 사이 4×4 변환, 셀 크기, 원점, 관측 요약. `grid`의 X는 첫 카메라 전방, Y는 왼쪽입니다. |
| `metrics.json`, `queries.csv` | 오차, 지연, 질의별 자세 반환과 매칭 실패. |

## 실험 결과

아래 실내·합성 기록 표와 지연 비교는 기존 3D 랜드마크 기반 검색 결과입니다. `--landmark-retrieval`로 재현할 수 있습니다. 새 기본 검색으로 별도 촬영 Desk2를 다시 평가한 수치도 함께 저장했습니다. [Desk2 검색 비교](docs/results/desk2-retrieval/)

| 공개 기록 | 지도 추적 | 지도 APE RMSE 전 → 후 | 지도에서 자세 반환 | 10cm·10° 기준 | 반환 위치오차 중앙값 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TUM Desk · 실제 Kinect | 143/143 | 5.54 → 3.00cm | 47/48 | 47/48 | 3.15cm |
| TUM Long Office · 실제 Asus Xtion | 510/510 | 19.85 → 9.59cm | 75/75 | 0/75 | 12.89cm |
| TartanAir Night · 전방 | 18/83 | 1.82 → 2.68cm | 11/17 | 11/17 | 2.41cm |
| TartanAir Night · 우측 | 18/83 | 1.04 → 0.72cm | 8/17 | 8/17 | 0.74cm |

야간 두 행은 CLAHE와 광류 보조를 켠 실행입니다. 야간 APE는 지도 자세가 남은 18프레임에서만 계산했습니다. Long Office는 질의 75장에 모두 자세를 반환했고 위치오차 중앙값은 12.89cm였습니다. [실행별 JSON과 프레임별 CSV](docs/results/)

TUM Desk에서 전체 63개 키프레임을 검사하면 47/48 프레임이 기준을 통과했고 중앙값은 590.6ms였습니다. 6개 고정 후보는 45/48과 77.4ms, 최대 16개를 순차 검사하는 구성은 **47/48과 80.8ms**였습니다. Intel N150, OpenCV 2스레드에서 입력을 메모리에 읽은 뒤 특징 검출부터 자세 검증까지 측정했습니다. [Desk 원시 결과](docs/results/desk/metrics.json)

같은 RGB-D 지도에서 질의 깊이를 끄고 RGB만 사용한 별도 실행도 **47/48**이 기준을 통과했으며 위치오차 중앙값은 3.15cm였습니다. 데스크 기록에서의 비교이며, 새로운 RGB 카메라를 쓰려면 해당 카메라의 캘리브레이션을 입력합니다. [RGB-only 결과](docs/results/desk-rgb-only/metrics.json)

**별도 촬영 재사용** · `Desk` 지도에 같은 책상 네 개를 별도로 촬영한 `Desk2`를 질의했습니다. 107장 중 81장에 자세를 반환했고 정답이 있는 106장 중 **75장**이 10cm·10° 이내였습니다. 지도에 쓴 `Desk` 구간을 75%에서 100%로 늘려 키프레임을 63개에서 76개로 추가했을 때도 이 기준의 통과 수는 75장이었습니다. [75% 지도](docs/results/desk2-cross/metrics.json), [전체 지도](docs/results/desk2-fullmap/metrics.json), [별도 촬영 GIF](docs/media/desk2-relocalization.gif)

![TUM Long Office의 색상 점군과 동일 좌표계의 키프레임·후반부 재위치추정 결과](docs/media/office-map.png)

*Asus Xtion으로 촬영한 TUM Long Office. 왼쪽은 3D 색상 점군, 오른쪽은 첫 카메라의 X–Z 평면에 투영한 결과입니다.*

![TartanAir V2 야간 장면의 전방과 우측 카메라 동시 프레임](docs/media/night-views.png)

*TartanAir V2 `ArchVizTinyHouseNight`의 동시 프레임. 전방과 우측은 독립적으로 맵핑·평가했습니다. 근거리 벽과 빠른 시점 변화에서 추적이 끊긴 구간을 결과에 포함했습니다.*

[Desk 점군](docs/media/desk-map.png) · [Long Office GIF](docs/media/office-relocalization.gif) · [야간 전방 GIF](docs/media/night-front-relocalization.gif) · [야간 우측 GIF](docs/media/night-right-relocalization.gif)

## RealSense와 ROS 2 연결

D435i에서는 ROS 2 Jazzy에서 RGB·정렬 깊이·`camera_info`가 같은 해상도와 시간 기준으로 들어오는지 확인합니다. `mkdir -p maps`로 저장 경로를 준비하고 `bash scripts/rtabmap_perception.sh map "$PWD/maps/site-a.db"`로 맵핑합니다. 정상 종료한 뒤 `bash scripts/rtabmap_perception.sh localize "$PWD/maps/site-a.db"`로 지도를 다시 엽니다. RTAB-Map이 `map → odom`을, 시각 오도메트리가 `odom → camera_link`를 발행합니다. 이 흐름의 D435i 실측은 남아 있습니다. [카메라·IMU 실행 명령](docs/realsense-ros2.md)

`occupancy.pgm`과 `occupancy.yaml`은 한 폴더에 두고 `nav2_map_server`에 `yaml_filename`과 `frame_id:=grid`를 넘깁니다. 이 레포는 셀 값과 파일 방향을 테스트했습니다. Isaac ROS에는 D435i 스테레오의 cuVSLAM·cuVGL 지도 생성과 초기 위치 추정 경로가 있습니다. [Nav2 MapServer](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/map_server/configuring_map_server/) · [Isaac ROS D435i 워크플로](https://nvidia-isaac-ros.github.io/v/release-5.1/concepts/visual_global_localization/tutorials/tutorial_map_creation.html)

## 폴더

| 경로 | 내용 |
| --- | --- |
| `src/rgbd_map_lab/` | 입력 동기화, ORB·RGB-D 오도메트리, 키프레임 그래프 보정, 점군 저장, 지도 기반 재위치추정, 평가 및 렌더링 |
| `configs/` | Kinect, Asus Xtion, TartanAir V2 카메라 내부 파라미터와 깊이 단위 |
| `scripts/` | 공식 데이터 다운로드와 SHA-256 검증, 다방향 자료 변환, RealSense·RTAB-Map 실행 래퍼 |
| `sim/nav2/` | ROS 2 Jazzy 실행 환경, AMCL·Nav2 설정, 차동구동·가상 라이다 시뮬레이터 |
| `docs/media/` | 공개 기록에서 생성한 점군 이미지와 재위치추정 GIF |
| `docs/results/` | 실행별 수치와 프레임별 결과 CSV |
| `tests/` | 시간 정합, 강체 정렬, 그래프 보정, 지도 저장·재로딩 및 매칭 실패 검사 |

별도 촬영 평가는 같은 사무실에서 진행한 녹화 두 개를 사용했습니다. 조명·가구가 달라진 세션의 지도 재사용과 센서 실시간 지연은 별도 검증 항목입니다. [데이터 상세와 인용](docs/datasets.md)
