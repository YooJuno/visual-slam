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

기존 후보 검색은 스테레오 깊이가 유효한 ORB 점으로만 키프레임을 색인했다. 도로 기준 실행에서 이 방식이 놓친 31장 모두는 가까운 키프레임을 주자 기존 PnP 검증을 통과했다. 이제 키프레임에 **이미지 전체 ORB 특징의 히스토그램**을 따로 보관한다. 후보 검색에는 이 히스토그램을 쓰고, 자세 계산에는 깊이를 얻은 3D 랜드마크와 동일한 기하 검증을 사용한다. 저장 지도 파일은 3.25MB에서 3.72MB로 늘었다. 두 파일의 오도메트리 궤적과 점유지도 PGM은 각각 바이트 단위로 일치했다.

![동일 2D 점유지도 위의 재위치추정 결과 비교. 기존 검색 21/52장, 전체 이미지 검색 52/52장](media/road-relocalization.png)

| 지도 생성에 쓰지 않은 영상 | 3D 랜드마크 ORB | 이미지 전체 ORB | 질의 지연 중앙값, 기존 → 개선 |
| --- | ---: | ---: | ---: |
| Málaga 원본 인덱스 1, 17, … | 21/52 | **52/52** | 112.1 → 19.1ms |
| Málaga 원본 인덱스 9, 25, … | 21/51 | **51/51** | 105.5 → 18.3ms |

표의 분자는 최대 16개 키프레임을 검사해 자세를 반환한 질의 수다. 새 검색에서 첫 묶음의 질의 깊이를 꺼도 **52/52장**에 자세를 반환했다. 질의 지연은 Intel N150에서 OpenCV 2스레드로 프레임을 읽은 뒤부터 자세 검증까지 잰 값이다. 지도 생성, 파일 읽기, 스테레오 깊이 변환은 이 시간에서 뺐다. [두 묶음의 수치와 프레임별 로그](results/malaga03/retrieval/)

두 질의 묶음은 한 번의 주행에서 지도 입력과 겹치지 않는 홀수 프레임을 뽑았다. 검색에는 타임스탬프, GPS, 직전 프레임 자세를 쓰지 않았다. 사후에 타임스탬프로 보간한 맵핑 오도메트리와 비교하면 위치 차이 중앙값은 각각 3.4cm와 4.4cm, 최대는 18.7cm와 64.6cm였다. 같은 카메라 기록에서 만든 궤적과의 일관성 수치다. 도로 재방문과 절대 위치 정확도는 별도 검증이 필요하다. 별도 세션인 실내 TUM Desk2에서는 10cm·10° 기준을 통과한 질의가 75장에서 76장으로 늘었다. [별도 촬영 비교 수치](results/desk2-retrieval/)

### 같은 지도로 두 인덱스 비교

아래 `runs/malaga03` 지도는 다음 절의 명령으로 생성한다. 새 코드에서는 이미지 전체 ORB 검색이 기본이며, `--landmark-retrieval`로 기존 검색을 재현할 수 있다.

```bash
python scripts/convert_malaga.py data/archives/malaga03.zip data/malaga03-heldout-rgbd \
  --first-frame 1 --stride 16 --max-depth 35
rgbd-map-lab localize data/malaga03-heldout-rgbd --map runs/malaga03 \
  --query-step 1 --features 1900 --out runs/malaga03-all-image
rgbd-map-lab localize data/malaga03-heldout-rgbd --map runs/malaga03 \
  --query-step 1 --features 1900 --landmark-retrieval --out runs/malaga03-landmarks
python scripts/compare_road_localization.py runs/malaga03 runs/malaga03-landmarks \
  runs/malaga03-all-image runs/malaga03-comparison
```

두 번째 묶음은 다른 출력 디렉터리에서 `--first-frame 9`로 변환한다. 이전의 프레임률 비교에서는 10Hz 지도에서 412/412장을 추적했고 21/52장의 질의 자세를 반환했다. 5Hz 지도에서는 92/206장을 추적하고 15/52장의 질의 자세를 반환했다. 두 실행 모두 `benchmark --landmark-retrieval`로 재현할 수 있다. [10Hz 기준 실행](results/malaga03/localization-10hz.json), [5Hz 기준 실행](results/malaga03/localization-5hz.json)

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
