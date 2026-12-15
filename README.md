# Human Action Recognition · Jump / Kick / Squat

MediaPipe가 추출한 33개 관절의 3차원 좌표로 점프, 발차기, 스쿼트를 구분합니다. 몸의 움직임으로 게임 캐릭터를 조작하는 상황을 목표로 했습니다.

기본 모델은 정면에서 촬영한 스쿼트를 자주 놓쳤습니다. 촬영 방향과 몸통 크기를 정규화한 E3에 정면 스쿼트 영상 2개를 추가해 E9를 학습했습니다. 최종 테스트 영상 한 편에서 E9는 정답이 있는 **66개 구간 중 65개**를 맞혔습니다.

## 결과 요약

| 모델 | 영상 단위 검증 정확도 | test3 정면 · 최종 | test1 정면 · 진단 | test2 측면 · 진단 |
|---|---:|---:|---:|---:|
| E0 · 원본 좌표와 기본 MLP | 0.979 ± 0.026 | 0.485 | 0.479 | 0.938 |
| E3 · 30 fps 변환, 방향·크기 정규화, 표준화 | 0.926 ± 0.117 | 0.682 | 0.489 | 0.866 |
| **E9 · E3에 정면 스쿼트 2개 추가** | 0.854 ± 0.156 | **0.985** | 0.878 | **1.000** |

- test1과 test2는 오류 원인을 분석하는 데 사용했고, test3는 모델을 정한 후 최종 평가에 사용했습니다. 세 영상 모두 학습과 교차검증에서 제외했습니다.
- E0, E3, E9의 검증 영상 구성이 다릅니다. ± 값은 각 분할에서 시드 3개의 정확도를 먼저 평균한 후 구한 분할 간 표준편차입니다.
- [전체 실험 결과](results/experiments.csv) · [test3 점수](results/test_test3/metrics.csv) · [test3 예측 타임라인](results/test_test3/timeline.png) · [촬영 방향 분석](results/view_analysis.png)

## 1. 설치와 빠른 채점

Python 3.11, MediaPipe 0.10.21, PyTorch 2.x 환경에서 실행했습니다. 저장소 최상위 폴더에서 다음 명령을 실행합니다.

```bash
conda create -n aiml python=3.11 -y
conda activate aiml
pip install -r requirements.txt
python scripts/p4_predict.py --name test3 --models E0 E3 E9 --no-video
```

저장된 모델과 키포인트, 정답 CSV를 읽으므로 영상 다운로드나 재학습 없이 채점할 수 있습니다. `--name`에 `test1` 또는 `test2`를 지정하면 진단용 결과도 확인할 수 있습니다.

test3에서 E0는 32개, E3는 45개, E9는 65개 구간을 맞혔습니다. [E9 예측 CSV](results/test_test3/E9_windows.csv)에서 23.50초에 시작한 구간은 발차기를 점프로 예측했습니다.

## 2. 데이터셋 생성과 학습

저장소의 키포인트를 사용하면 `p1`을 생략하고 `p2 → p3 → p4` 순서로 실행합니다. 실험을 다시 실행하면 `results/`의 해당 결과가 갱신되고, `--final`은 `checkpoints/`에 모델을 다시 저장합니다.

```bash
# v1은 영상 15개, v2는 정면 스쿼트 2개를 더한 17개
python scripts/p2_create_dataset.py
python scripts/p2_create_dataset.py --version v2

# 실험 E0–E9에서 시드 3개씩 사용
python scripts/p3_train.py --exp all --seeds 3

# 각 데이터셋 전체로 최종 모델 학습
python scripts/p3_train.py --final E0 E3 E9
python scripts/p3_train.py --eval-extra E3
python scripts/analyze_views.py

# 최종 테스트 영상의 키포인트로 채점
python scripts/p4_predict.py --name test3 --models E0 E3 E9 --no-video
```

## 3. 데모 영상 만들기

원본 영상과 데모 영상은 저장소에서 제외했습니다. 기존 test3 데모를 만들려면 키포인트를 추출할 때 사용한 영상과 동일한 `data/test_videos/test3.mp4`가 필요합니다.

```bash
python scripts/p4_predict.py --name test3 --models E0 E3 E9
```

마지막 모델인 E9의 예측 동작, 클래스별 확률, 정답과 관절 위치가 `data/output/test3_demo_E9.mp4`에 표시됩니다. 테두리는 정답이면 초록색, 오답이면 빨간색, 정답이 없는 구간이면 회색입니다.

다른 영상으로 시연하려면 영상과 같은 이름의 키포인트를 생성합니다. 예를 들어 `sample.mp4`를 `data/test_videos/`에 놓은 뒤 아래 명령을 실행합니다. 정확도까지 확인하려면 `data/test_videos/sample_labels.csv`에 `start,end,label` 열을 만들고 시작·종료 시각을 초 단위로 입력합니다. [정답 CSV 예시](data/test_videos/test3_labels.csv)를 참고하세요.

```bash
python -c "from scripts.p1_create_raw_keypoints import build_test; build_test()"
python scripts/p4_predict.py --name sample --models E0 E3 E9
```

## 4. 데이터와 평가 방법

| 동작 | 학습 영상 수 | 사용 길이 | 30 fps 변환 후 1초 구간 수 |
|---|---:|---:|---:|
| 점프 | 5 | 34.3초 | 60 |
| 발차기 | 5 | 47.8초 | 89 |
| 스쿼트 | 5 + 2 | 37.2초 + 46.8초 | 67 + 91 |
| 합계 | 15 → 17 | 119.3초 → 166.1초 | 216 → 307 |

- 학습 영상의 YouTube 주소와 사용 구간은 [키포인트 추출 코드](scripts/p1_create_raw_keypoints.py)의 `URLS`와 `EXTRA_URLS`에 있습니다. 추가 후보 중 `QPRoHdrXTYE`와 `-sZF7jLTbcg` 두 영상만 [v2 데이터셋](results/dataset_summary_v2.csv)에 포함됐습니다. `p1` 전체를 다시 실행하면 다운로드 가능 여부에 따라 구성이 달라질 수 있습니다.
- 직접 촬영한 테스트 영상의 길이는 각각 63초, 61초, 53초입니다. E3와 E9는 30 fps로 변환한 뒤 30프레임씩 15프레임 간격으로 예측합니다. 이웃한 1초 구간은 0.5초씩 겹치며, 구간의 중앙 시각에 정답이 있는 경우만 채점합니다. E0는 원본 프레임 속도를 사용하므로 채점 구간 수가 달라질 수 있습니다.
- E0, E3, E9의 입력은 30프레임 × 33관절 × 3좌표입니다. MLP는 2,970 → 128 → 64 → 3 구조이며 파라미터는 388,739개입니다. Adam 학습률은 0.001, 배치 크기는 16, 학습 횟수는 30에폭입니다.

### 검증 점수를 읽는 방법

같은 영상의 구간이 한 분할에서 학습과 검증에 동시에 들어가지 않도록 영상 단위로 나눴습니다.

- **E0**는 무작위 영상 분할을 5번 반복했습니다. 15개 중 서로 다른 9개 영상이 검증에 등장했습니다.
- **E1–E8**은 매번 클래스별로 영상 1개씩을 검증에 사용했습니다. 5번의 분할에서 15개 영상이 각각 한 번 검증에 등장합니다.
- **E9**는 스쿼트 영상 7개에 맞춰 7번 분할했습니다. 점프와 발차기는 각 5개여서 클래스별로 영상 2개가 한 번씩 더 등장합니다.

기존 15개 영상에 한정해 각 구간에 같은 가중치를 주면 E3는 **0.951**, E9는 **0.940**입니다. 아래 코드는 [E3](results/E3/per_video.csv)와 [E9](results/E9/per_video.csv)의 영상별 정답률에 원래의 구간 수를 곱하고 전체 216개 구간으로 나눕니다. 이렇게 하면 여러 번 검증된 영상도 원래 구간 수만큼만 반영됩니다. 두 모델의 학습 데이터와 검증 분할이 다르므로 보조 비교로 사용합니다.

```python
import pandas as pd

videos = pd.read_csv("results/dataset_summary.csv").set_index("video")
weights = videos["windows_resampled"]
for model in ("E3", "E9"):
    scores = pd.read_csv(f"results/{model}/per_video.csv").set_index("video")
    accuracy = (scores["correct"] / scores["n_windows"]).loc[weights.index]
    print(model, round((accuracy * weights).sum() / weights.sum(), 3))
```

## 5. 저장소 구성

| 경로 | 내용 |
|---|---|
| [scripts/](scripts/) | 키포인트 추출, 데이터셋 생성, 학습, 예측, 촬영 방향 분석, 영상 편집 |
| [data/raw_keypoints/](data/raw_keypoints/) | v1 학습 영상 15개의 키포인트 |
| [data/raw_keypoints_extra/](data/raw_keypoints_extra/) | v2에 추가한 정면 스쿼트 2개의 키포인트 |
| [data/test_keypoints/](data/test_keypoints/) | 직접 촬영한 테스트 영상 3개의 키포인트 |
| [data/test_videos/](data/test_videos/) | 테스트 영상별 정답 구간 CSV |
| [data/dataset/](data/dataset/) | 동작별 라벨 번호. 중간 데이터 파일은 `p2`가 생성합니다. |
| [checkpoints/](checkpoints/) | 학습된 E0, E3, E9 모델 |
| [results/](results/) | 실험별 지표, 학습 곡선, 혼동 행렬, 테스트 결과 |

저장소 https://github.com/Hanelbori/AIML-action-recognition-jump-kick-squat
