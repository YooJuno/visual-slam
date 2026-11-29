# RGB-D Map Lab

공개 RGB-D 기록에서 **시각 오도메트리 → 3D 지도 생성 → 저장 지도의 재위치추정**을 실행하고 결과를 비교하는 인지 실험 레포입니다. 지도를 새로 열어 같은 기록의 후반부 또는 별도로 찍은 기록의 각 프레임을 이전 자세 없이 추정합니다. Python·OpenCV·SciPy로 동작하는 CPU 실험과 RealSense·RTAB-Map의 ROS 2 실행 절차를 담았습니다.

## 실외 도로 2D 점유지도

스페인 말라가의 회전교차로와 접근 도로 약 **270m**를 차량 스테레오 영상으로 재구성했습니다. 사용한 412프레임의 자세를 모두 추적했고, 빈 공간·장애물·미관측 영역을 **25cm 해상도**로 나눈 2D 지도를 내보냈습니다. [도로 데이터와 재현 방법](docs/road-grid.md)

![Málaga 실제 도로 영상과 스테레오 깊이, 2D 점유지도](docs/media/road-occupancy.png)

[도로 주행 GIF](docs/media/road-occupancy.gif) · [2D 지도 PGM](docs/results/malaga03/occupancy.pgm) · [Nav2 지도 YAML](docs/results/malaga03/occupancy.yaml)

저장 지도 후보 검색에 이미지 전체 ORB 특징을 사용하자, 지도 생성에서 제외한 도로 프레임의 자세 반환 수가 **21/52 → 52/52장**, 질의 지연 중앙값이 **112 → 19ms**로 개선됐습니다. 같은 주행에서 따로 뽑은 51장도 모두 자세를 반환했습니다. [2D 지도 위 결과 비교](docs/media/road-relocalization.png) · [평가 조건과 재현 명령](docs/road-grid.md#저장-지도-재위치추정)

## 저장 지도 재위치추정 예시

![TUM Desk 질의 영상과 저장 지도에서 추정한 위치가 나란히 재생된다](docs/media/desk-relocalization.gif)

*TUM `freiburg1_desk` 기록을 재생한 GIF. 왼쪽은 맵핑에 사용하지 않은 RGB 프레임, 오른쪽의 채워진 점은 저장 지도에서 찾은 위치, 빈 원은 평가용 모션 캡처 위치입니다.*

## 실행

Python 3.11 이상이 필요합니다. Ubuntu에 가상환경 모듈이 없다면 `python3-venv` 패키지를 설치합니다. 아래는 실제 Kinect 기록의 다운로드, 지도 생성, 지도 재로딩, 평가 및 결과 영상 생성까지 실행하는 예입니다.

```bash
git clone https://github.com/YooJuno/rgbd-map-lab.git
cd rgbd-map-lab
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

`feature_map.npz`에는 재위치추정에 필요한 키프레임·특징·캘리브레이션이 저장됩니다. `map.ply`는 색상 3D 점군이며 `odometry.txt`와 `odometry-raw.txt`는 지도 보정 전후 궤적을 제공합니다. `metrics.json`과 `queries.csv`에서 오차, 지연, 매칭 실패를 프레임별로 확인할 수 있습니다. [좌표계·지도 형식·평가 방법](docs/pipeline.md)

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

## 구현과 폴더

| 경로 | 내용 |
| --- | --- |
| `src/rgbd_map_lab/` | 입력 동기화, ORB·RGB-D 오도메트리, 키프레임 그래프 보정, 점군 저장, 지도 기반 재위치추정, 평가 및 렌더링 |
| `configs/` | Kinect, Asus Xtion, TartanAir V2 카메라 내부 파라미터와 깊이 단위 |
| `scripts/` | 공식 데이터 다운로드와 SHA-256 검증, 다방향 자료 변환, RealSense·RTAB-Map 실행 래퍼 |
| `docs/media/` | 공개 기록에서 생성한 점군 이미지와 재위치추정 GIF |
| `docs/results/` | 실행별 수치와 프레임별 결과 CSV |
| `tests/` | 시간 정합, 강체 정렬, 그래프 보정, 지도 저장·재로딩 및 매칭 실패 검사 |

- [공개 데이터와 전체 재현 명령](docs/datasets.md)
- [맵핑부터 저장 지도 재위치추정까지](docs/pipeline.md)
- [D435i/RealSense와 ROS 2 Jazzy에서 실시간으로 실행하는 절차](docs/realsense-ros2.md)

별도 촬영 평가는 같은 사무실에서 진행한 녹화 두 개를 사용했습니다. 카메라 장착 상태에서의 D435i 처리 지연과 조명·가구가 달라진 새 세션의 지도 재사용은 별도 검증 항목입니다. 실행 결과의 영상과 그림은 TUM RGB-D 및 TartanAir V2 원본 기록에서 파생됐습니다. [데이터·저자·라이선스](docs/datasets.md)
