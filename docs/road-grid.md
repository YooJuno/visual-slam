# 실제 도로 주행에서 2D 점유지도까지

스페인 말라가의 차량 스테레오 기록 **Málaga Urban Extract 03**을 사용했다. 회전교차로와 접근 도로를 포함한 약 270m 구간이다. Point Grey Bumblebee 2의 원본 스테레오 속도는 20Hz이며, 지도 제작에서는 800×600 정합 스테레오를 10Hz로 처리했다. [데이터·캘리브레이션·라이선스](https://w3.ual.es/~jlblanco/datasets/malaga-urban-dataset/)

![말라가 회전교차로 기록 영상, 스테레오 깊이, 2D 점유지도](media/road-occupancy.png)

## 생성 결과

| 항목 | 측정값 |
| --- | ---: |
| 사용한 기록 길이 | 41.10초 |
| 시각 오도메트리 추적 | 412/412 프레임 |
| 카메라 궤적 길이 추정 | 273.89m |
| 지도에 누적한 키프레임 | 165 |
| 프레임별 유효 깊이 비율 중앙값 | 33.1% |
| 2D 격자 | 783×523셀, 0.25m/셀 |
| 빈 공간 / 점유 / 미관측 | 48,163 / 5,341 / 356,005셀 |

거리 값은 카메라 추정 궤적의 누적 길이다. 별도 진단에서는 GPS 시각 41개에 카메라 궤적을 보간해 2차원 강체 정렬했다. 그 대조의 RMS 차이는 **7.81m**였다. 지도 생성 입력은 좌우 카메라뿐이다. GPS는 지도 생성이 끝난 뒤 대조용으로만 읽었다. [실행 수치](results/malaga03/map-statistics.json), [GPS 대조](results/malaga03/gps-check.json)

## 저장 지도 재위치추정

맵핑에서 제외한 원본 스테레오 영상 52장을 따로 변환하고 저장 지도를 재로딩해 평가했다. 맵핑을 10Hz로 유지하면 412/412 프레임을 추적하고 질의 21/52장에 자세를 반환했다. 5Hz로 낮춘 비교에서는 92/206 프레임을 추적하고 **같은 질의** 15/52장에 자세를 반환했다. 이 수치는 기하 검증을 통과한 자세 개수다. 두 비교 모두 동일한 주행 기록의 서로 다른 프레임으로 시험했다. [10Hz 지도](results/malaga03/localization-10hz.json), [5Hz 지도](results/malaga03/localization-5hz.json)

```bash
python scripts/convert_malaga.py data/archives/malaga03.zip data/malaga03-heldout-rgbd \
  --first-frame 1 --stride 16 --max-depth 35
rgbd-map-lab benchmark data/malaga03-rgbd --camera data/malaga03-rgbd/camera.json \
  --query-dataset data/malaga03-heldout-rgbd --map-fraction 1 --map-step 1 --query-step 1 \
  --features 1900 --keyframe-distance 1.4 --voxel-m 0.15 --out runs/malaga03-10hz
```

같은 비교를 5Hz로 하려면 `--map-step 2 --out runs/malaga03-5hz`로 바꾼다.

## 2D 셀에 증거를 쌓는 방법

1. 정합된 좌·우 영상에서 OpenCV StereoSGBM으로 시차를 계산한다. 좌우 일관성 검사와 캘리브레이션을 적용해 깊이를 미터로 환산한다. 무효 시차는 깊이 이미지에 0으로 남긴다.
2. 시각 오도메트리와 키프레임 그래프로 카메라 자세를 구한다. 첫 키프레임의 깊이에서 바닥 법선을 구해 2D 지도 좌표계를 정하고, 개별 키프레임의 바닥 평면으로 경사 구간의 높이를 보정한다.
3. 카메라의 수평 투영점에서 관측한 바닥까지 광선을 그려 빈 공간 증거를 누적한다. 기준 바닥에서 0.33~2.2m 높이의 끝점은 장애물 후보로 보고, 두 키프레임 이상에서 보고된 셀에 점유 증거를 쌓는다. 카메라마다 최대 수평 거리 22m를 사용한다.
4. 충분한 증거가 없는 셀은 미관측으로 저장한다. `grid`의 X는 초기 카메라 전방의 지면 투영, Y는 좌측이다. `occupancy.json`에는 최초 optical map과 `grid` 사이 4×4 변환 및 셀 수를 담는다.

흰색은 빈 공간, 어두운 색은 점유, 회색은 미관측이다. 이 결과의 범위는 카메라가 관측한 곳에 한정된다. 차선과 통행 방향은 별도 의미 정보가 필요하고 33cm 아래의 낮은 턱은 이 실행의 장애물 집계에 들어가지 않는다. 거리나 높이 조건을 바꾸면 지도에 남는 구조가 달라진다.

## 재현

```bash
python -m pip install -e '.[report,test]'
python scripts/fetch_data.py malaga03
python scripts/convert_malaga.py data/archives/malaga03.zip data/malaga03-rgbd --stride 2 --max-depth 35

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rgbd-map-lab map data/malaga03-rgbd --camera data/malaga03-rgbd/camera.json \
  --out runs/malaga03 --map-step 1 --features 1900 --keyframe-distance 1.4 --voxel-m 0.15 \
  --grid --grid-resolution 0.25 --grid-range 22 --grid-min-height 0.33
python scripts/render_road_grid.py data/malaga03-rgbd runs/malaga03 runs/malaga03/media \
  --gps-archive data/archives/malaga03.zip
```

[occupancy.pgm](results/malaga03/occupancy.pgm)과 [occupancy.yaml](results/malaga03/occupancy.yaml)을 한 폴더에 둔다. ROS 2 Nav2 MapServer에서 YAML을 `yaml_filename`으로 열 수 있다. 이 레포에서는 trinary 셀 값과 PGM 방향을 자동 테스트로 검증했다. ROS 2 실행 환경에서 MapServer에 연결하는 검증은 남아 있다. [Nav2 지도 형식](https://docs.nav2.org/rolling/tutorials/general_tutorials/navigation2_with_keepout_filter/navigation2_with_keepout_filter/)

```bash
ros2 run nav2_map_server map_server --ros-args \
  -p yaml_filename:="$PWD/runs/malaga03/occupancy.yaml" -p frame_id:=grid
# In a separate terminal
ros2 lifecycle set /map_server configure
ros2 lifecycle set /map_server activate
```

## 출처

J. L. Blanco-Claraco, F. Á. Moreno-Dueñas, and J. González-Jiménez. *The Málaga Urban Dataset: High-rate Stereo and Lidars in a Realistic Urban Scenario*, IJRR 2014. 이 레포의 도로 그림과 GIF는 CC BY 4.0 원본 이미지의 일부에 스테레오 깊이, 점유지도와 경로를 합성했다. [공식 데이터](https://w3.ual.es/~jlblanco/datasets/malaga-urban-dataset/), [논문](https://doi.org/10.1177/0278364913507326), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
