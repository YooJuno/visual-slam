# 공개 데이터와 재현 명령

| 이름 | 입력 | 선택 구간 |
| --- | --- | --- |
| TUM `freiburg1_desk` | 실제 Kinect RGB-D, 모션 캡처 | 앞 75% 지도, 뒤 25% 독립 질의 |
| TUM `freiburg1_desk2` | 같은 책상 네 개를 별도로 촬영한 Kinect RGB-D | `desk`로 만든 지도에 `desk2`를 독립 질의 |
| TUM `freiburg3_long_office_household` | 실제 Asus Xtion RGB-D, 모션 캡처 | 앞 82% 지도, 뒤 18% 독립 질의 |
| TartanAir V2 `ArchVizTinyHouseNight`, `Data_easy/P000` | 합성 전방·우측, 동일 좌측 스테레오 그룹의 두 방향, 10Hz | 앞 72% 지도, 뒤 28% 독립 질의, 카메라별 실행 |

원본은 Git에 포함하지 않는다. `fetch_data.py`는 공식 서버에서 아래 실험에 사용한 파일을 받은 후 SHA-256을 검증한다. 압축과 추출을 모두 유지하면 몇 GB의 여유 공간이 필요하다.

```bash
python scripts/fetch_data.py desk
python scripts/fetch_data.py desk2
python scripts/fetch_data.py office
python scripts/fetch_data.py tartan
python scripts/convert_tartanair.py data/tartan-zips data/tartan --trajectory P000
```

TartanAir는 4채널 PNG의 바이트를 부동소수점 깊이로 복원하고, RGB와 일치하는 프레임 번호를 기준으로 16비트 밀리미터 깊이 PNG를 만든다. 두 방향의 P000은 공통 타임스탬프 116개를 가진다. 제공 카메라 자세의 NED 축을 optical 축으로 바꾼 정답 파일은 평가에서만 읽는다. [TartanAir 모달리티 데이터 형식](https://tartanair.org/modalities.html)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

rgbd-map-lab benchmark data/rgbd_dataset_freiburg1_desk --camera configs/tum-default.json \
  --out runs/desk --map-fraction 0.75 --map-step 3 --query-step 3 --compare --media
rgbd-map-lab benchmark data/rgbd_dataset_freiburg1_desk --camera configs/tum-default.json \
  --out runs/desk-rgb-only --map-fraction 0.75 --map-step 3 --query-step 3 --rgb-only
rgbd-map-lab benchmark data/rgbd_dataset_freiburg1_desk --camera configs/tum-default.json \
  --query-dataset data/rgbd_dataset_freiburg1_desk2 --shared-ground-truth \
  --out runs/desk2-cross --map-fraction 0.75 --map-step 3 --query-step 6 --media
rgbd-map-lab benchmark data/rgbd_dataset_freiburg3_long_office_household --camera configs/tum-fr3.json \
  --out runs/office --map-fraction 0.82 --map-step 4 --query-step 6 --media

for view in front right; do
  rgbd-map-lab benchmark "data/tartan/P000-lcam_$view" --camera configs/tartanair-v2.json \
    --out "runs/night-$view" --map-fraction 0.72 --map-step 1 --query-step 2 --clahe --media
  rgbd-map-lab benchmark "data/tartan/P000-lcam_$view" --camera configs/tartanair-v2.json \
    --out "runs/night-$view-baseline" --map-fraction 0.72 --map-step 1 --query-step 2 --no-flow
done
```

`Desk2`에 대해 전체 `Desk` 지도를 비교할 때는 같은 명령에서 `--out runs/desk2-fullmap --map-fraction 1`을 사용한다. 정확도 수치에는 `Desk`와 `Desk2`의 모션 캡처가 공통 좌표계를 사용한다고 가정하고, 지도 제작 구간의 자세로만 정렬한 결과를 사용했다. [TUM Desk·Desk2 수집 설명](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/)

## 데이터 및 결과 이미지 출처

- TUM RGB-D, Jürgen Sturm, Nikolas Engelhard, Felix Endres, Wolfram Burgard, Daniel Cremers. *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012. 결과 이미지와 GIF는 공개 기록의 RGB에 이 레포의 추정 궤적과 주석을 합성했다. [데이터](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), [논문](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)
- TartanAir V2, Carnegie Mellon AirLab 및 공동 제작자. 원본 데이터는 CC BY 4.0이다. 전방·우측 비교 그림은 원본 프레임을 축소해 시각과 방향 라벨을 달았다. [데이터와 라이선스](https://tartanair.org/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
