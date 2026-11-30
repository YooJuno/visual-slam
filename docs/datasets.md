# 공개 데이터와 재현 명령

| 이름 | 입력 | 선택 구간 |
| --- | --- | --- |
| TUM `freiburg1_desk` | 실제 Kinect RGB-D, 모션 캡처 | 앞 75% 지도, 뒤 25% 독립 질의 |
| TUM `freiburg1_desk2` | 같은 책상 네 개를 별도로 촬영한 Kinect RGB-D | `desk`로 만든 지도에 `desk2`를 독립 질의 |
| TUM `freiburg3_long_office_household` | 실제 Asus Xtion RGB-D, 모션 캡처 | 앞 82% 지도, 뒤 18% 독립 질의 |

원본은 Git에 포함하지 않는다. `fetch_data.py`는 공식 서버에서 아래 실험에 사용한 파일을 받은 후 SHA-256을 검증한다. 압축과 추출을 모두 유지하면 몇 GB의 여유 공간이 필요하다.

```bash
python scripts/fetch_data.py desk
python scripts/fetch_data.py desk2
python scripts/fetch_data.py office
```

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
```

`Desk2`에 대해 전체 `Desk` 지도를 비교할 때는 같은 명령에서 `--out runs/desk2-fullmap --map-fraction 1`을 사용한다. 정확도 수치에는 `Desk`와 `Desk2`의 모션 캡처가 공통 좌표계를 사용한다고 가정하고, 지도 제작 구간의 자세로만 정렬한 결과를 사용했다. [TUM Desk·Desk2 수집 설명](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/)

## 데이터 및 결과 이미지 출처

- TUM RGB-D, Jürgen Sturm, Nikolas Engelhard, Felix Endres, Wolfram Burgard, Daniel Cremers. *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012. 결과 이미지와 GIF는 공개 기록의 RGB에 이 레포의 추정 궤적과 주석을 합성했다. [데이터](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), [논문](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)
