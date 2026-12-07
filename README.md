# Embedded-AI-Final-Project

ChungAng University Embedded AI Final Project

20223265 조해영, 20214904 조성

ImageNet 사전학습 ViT-B/16의 MLP 은닉 뉴런을 같은 수만큼 제거할 때, 어떤 뉴런을 어느 블록에서 제거해야 분류 정확도가 더 잘 유지되는지 비교한다. 비교 대상은 Magnitude Based Pruning, Variance Based Pruning(VBP), 그리고 제안 방법인 **Dependency Aware Pruning with Grouping(DAPG)** 이다. 코드와 자세한 설명은 모두 [Final_project.ipynb](Final_project.ipynb)에 있다.

## 결과

평가 이미지 20,000장에서 측정한 파인튜닝 전 결과다. 제거율은 MLP 은닉 뉴런 중 제거한 비율이다.

| 방법 | 제거율 | Top-1 (%) | Top-5 (%) | 파라미터 (M) | 크기 (MiB) | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.0 | 85.50 | 97.56 | 86.57 | 330.23 | 12.45 |
| Magnitude | 0.2 | 62.20 | 83.44 | 75.24 | 287.03 | 9.91 |
| Magnitude | 0.4 | 2.34 | 6.33 | 63.90 | 243.76 | 9.34 |
| Magnitude | 0.6 | 0.10 | 0.57 | 52.58 | 200.56 | 9.06 |
| VBP | 0.2 | 84.30 | 97.14 | 75.24 | 287.00 | 9.84 |
| VBP | 0.4 | 78.46 | 94.38 | 63.90 | 243.77 | 9.55 |
| VBP | 0.6 | 39.12 | 62.00 | 52.57 | 200.55 | 9.28 |
| **DAPG** | 0.2 | **84.92** | **97.32** | 75.24 | 287.01 | 10.82 |
| **DAPG** | 0.4 | **81.71** | **96.00** | 63.90 | 243.77 | 9.96 |
| **DAPG** | 0.6 | **70.93** | **90.30** | 52.57 | 200.54 | 8.26 |

- 같은 제거율에서 DAPG의 Top-1이 가장 높다. VBP와의 차이는 제거율 0.2에서 +0.6%p, 0.4에서 +3.2%p, 0.6에서 +31.8%p다.
- Attention과 분류 헤드는 줄이지 않으므로 전체 파라미터는 약 13%, 26%, 39% 줄어든다.
- 크기는 `state_dict` 텐서의 바이트 수다.
- Latency는 AMD Radeon RX 6800에서 배치 크기 1로 10회 예열한 뒤 50회 순전파한 평균이다. 이미지 로딩과 전처리는 포함하지 않는다. 모델마다 한 번 측정한 값이라 같은 제거율에서 방법 간 차이는 측정 편차를 포함한다.

## 방법

세 방법 모두 각 Transformer 블록의 `fc1 → 활성화 함수 → fc2` 사이에 있는 MLP 은닉 뉴런을 제거한다. 뉴런 하나를 제거하면 `fc1`의 출력 한 개와 `fc2`의 입력 한 개가 함께 줄어들고, 블록의 출력 차원은 그대로다.

| 방법 | 뉴런 점수 | 블록별 제거 비율 |
| --- | --- | --- |
| Magnitude Based Pruning | `fc1` 행과 `fc2` 열의 L2 norm 합 | 모든 블록에 같은 비율 |
| VBP | 활성값의 분산 | 12개 블록 전체에서 분산이 작은 순서대로 제거 |
| DAPG | 분산 × `fc2` 열 norm의 제곱 | 원본 모델과의 KL을 측정해 블록마다 결정 |

VBP와 DAPG는 뉴런을 지우기 전에 그 뉴런의 평균 활성값이 내던 기여를 `fc2.bias`에 더한다. 즉 뉴런을 평균값으로 대체한다.

### DAPG

VBP의 두 가지 한계를 보완한다.

1. 분산은 활성값을 평균으로 대체했을 때의 오차다. 그러나 블록의 출력은 `fc2`를 거친 값이므로, 뉴런 `j`의 점수에 `fc2` 가중치의 크기를 반영한다.

```math
s_j = \mathrm{Var}(a_j) \, \lVert W_2[:, j] \rVert_2^2
```

2. 모든 뉴런을 전역 순위로 비교하면 뉴런별 오차가 단순히 더해진다고 가정하게 되어, 여러 블록을 동시에 줄일 때의 효과를 반영하지 못한다. DAPG는 블록별 제거 비율(0~90%, 5% 간격)을 다음 순서로 정한다. KL은 모두 보정 데이터 중 클래스당 1장, 총 1,000장으로 측정한다.

   1. **단일 블록 KL 표**: 블록 하나만 각 비율로 줄였을 때 원본 모델과의 KL을 측정한다.
   2. **시작점**: 블록별 KL이 더해진다고 가정하고, 목표 제거율에서 KL 합이 최소인 블록별 비율을 DP로 구한다.
   3. **상호작용 측정**: 시작점 비율에서 두 블록을 함께 줄였을 때의 KL과 각각 줄였을 때 KL의 합의 차이를 모든 블록 쌍에 대해 구한다.
   4. **그룹화**: 그룹 안 상호작용 크기의 합이 최소가 되도록 블록을 K=3개 그룹으로 나눈다. 가능한 모든 분할을 비교한다.
   5. **비율 배분**: 그룹 안에서는 가산성을 가정한 DP로 나눈다. 그룹 사이의 배분은 모든 블록을 실제로 줄인 모델의 KL을 측정하며 지역 탐색으로 정한다.
   6. **Pruning**: 최종 비율대로 블록마다 점수가 낮은 뉴런을 제거한다.

상호작용 항과 그룹화 기준은 다음과 같다.

```math
I_{lm} = \mathcal{D}_{lm}(r_l, r_m) - \mathcal{D}_l(r_l) - \mathcal{D}_m(r_m)
```

```math
\{G_1, \dots, G_K\} = \arg\min_{G_1, \dots, G_K} \sum_{k=1}^{K} \sum_{l < m,\; l, m \in G_k} \left| I_{lm} \right|
```

### DAPG가 정한 블록별 제거 비율 (%)

| 제거율 | B0 | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 | B9 | B10 | B11 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 15 | 20 | 20 | 45 | 35 | 25 | 15 | 10 | 5 | 10 | 35 | 5 |
| 0.4 | 55 | 25 | 45 | 60 | 90 | 50 | 30 | 15 | 25 | 10 | 40 | 35 |
| 0.6 | 60 | 25 | 75 | 60 | 90 | 90 | 30 | 45 | 90 | 10 | 55 | 90 |

### 가산성 가정과 실측 KL

| 제거율 | 시작점: 단일 블록 KL의 합 | 시작점: 실측 KL | DAPG 최종: 실측 KL | 실측한 그룹 배분 수 |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.0252 | 0.0337 | 0.0300 | 51 |
| 0.4 | 0.1124 | 0.1759 | 0.1598 | 50 |
| 0.6 | 0.2480 | 0.9344 | 0.7178 | 36 |

여러 블록을 함께 줄인 실측 KL은 단일 블록 KL의 합보다 크고, 제거율 0.6에서는 약 3.8배다. 그룹 간 배분을 실측 KL로 정하면 시작점보다 KL이 낮아진다.

## 실험 설정

- **모델**: timm `vit_base_patch16_224` (파라미터 86,567,656개). 전처리는 사전학습 가중치의 평가 설정을 따른다.
- **제거율**: 0.2, 0.4, 0.6
- **환경**: Python 3.13.9, PyTorch 2.15.0 (ROCm), torchvision 0.29.2, AMD Radeon RX 6800 (16 GiB)
- **데이터**: ImageNet-1k 검증 세트의 클래스별 50장을 시드 42로 섞어 나눈다.

| 구분 | 클래스당 | 전체 | 용도 |
| --- | ---: | ---: | --- |
| 보정 | 10장 | 10,000장 | 활성값 통계, DAPG의 KL 측정 |
| 평가 | 20장 | 20,000장 | 모든 모델의 Top-1·Top-5 비교 |
| 파인튜닝 | 전용 20장 + 보정 10장 | 30,000장 | 지식 증류 |

## 파인튜닝 (9장)

DAPG로 줄인 제거율 0.2, 0.4, 0.6 모델을 각각 지식 증류로 튜닝한다.

- Teacher는 원본 Baseline이고 가중치를 고정한다. Student는 DAPG 체크포인트다.
- 손실은 두 모델의 클래스 확률 분포 사이의 KL(student ‖ teacher)이다. 정답 라벨은 쓰지 않는다.
- 파인튜닝 이미지에 `RandomResizedCrop`과 `RandomHorizontalFlip`을 적용한다.
- AdamW(학습률 `1.5e-5`, weight decay `0.01`), 배치 32, 10 epoch, `CosineAnnealingLR`(`T_max=10`, `eta_min=1e-8`), 시드 42

튜닝 전후의 Top-1·Top-5는 `dapg_ft/accuracy.csv`와 `dapg_ft/accuracy.png`에 저장된다.

## Jetson Nano 실행 (10장)

10장의 셀은 제거율 0.6의 파인튜닝된 DAPG 모델 하나를 `nano_bundle.zip`으로 묶는다. 번들에는 PyTorch 체크포인트(변환 없음), 추론 스크립트 `nano_infer.py`, `metadata.json`, 평가 이미지 100장(`samples/images`)이 들어 있다.

Jetson Nano에서 압축을 풀고 `nano_bundle` 폴더에서 실행한다.

```bash
python3 nano_infer.py --input samples/images \
  --checkpoint checkpoints/dapg_ft_ratio0.60.pt \
  --out-dir outputs --device cuda
```

- JetPack/Python과 호환되는 PyTorch, torchvision, timm, NumPy, Pillow가 필요하다.
- `--device`를 생략하면 CUDA를 쓸 수 있을 때 GPU를, 아니면 CPU를 선택한다. `--device cuda`를 주면 CUDA가 없을 때 오류를 낸다.
- `outputs/run.log`에 예측·Top-1 정확도·평균 시간이, `outputs/predictions.csv`에 이미지별 정답·예측·확률·시간이, `outputs/predictions/`에 정답과 예측을 표시한 이미지가 남는다.

## 실행 방법

```bash
pip install -r requirements.txt
```

1. ImageNet-1k 검증 세트 압축 파일을 `val_images.tar.gz`라는 이름으로 저장소 루트에 둔다. 파일명이 `_nXXXXXXXX.JPEG`처럼 synset ID로 끝나야 하고, 1,000개 클래스에 50장씩 있어야 한다. 첫 실행 때 `data/imagenet1k/val/`에 클래스별 폴더로 풀린다 (Colab에서는 `/content/imagenet1k/val`).
2. [Final_project.ipynb](Final_project.ipynb)를 위에서부터 순서대로 실행한다. 7장은 6장의 통계를, 9장은 7장의 체크포인트를, 10장은 9장의 제거율 0.6 체크포인트를 사용한다.

이미 평가한 모델은 `model_image_results_val20k.pt`에 저장된 결과를 다시 쓰고, 9장은 튜닝된 체크포인트가 있으면 재학습하지 않는다. 처음부터 다시 측정하려면 해당 파일을 지운다.

## 파일 구성

| 파일 | 내용 |
| --- | --- |
| [Final_project.ipynb](Final_project.ipynb) | 실험 전체 (0~10장) |
| [model_metrics_val20k.json](model_metrics_val20k.json) | 모델·제거율별 Top-1, Top-5, 파라미터 수, 크기, latency |
| [kl_group_dp_vit_base_patch16_224.json](kl_group_dp_vit_base_patch16_224.json) | DAPG 중간 결과 (단일 블록 KL 표, 상호작용 행렬, 그룹, 블록별 비율) |
| [requirements.txt](requirements.txt) | 필요한 패키지 |

실행하면 다음 파일이 생긴다. `checkpoints/`, `data/`, `model_image_results_val20k.pt`는 저장소에 포함하지 않는다.

| 경로 | 내용 |
| --- | --- |
| `checkpoints/<모델명>_ratio0.xx.pt` | 모델·제거율별 가중치 (`state_dict`) |
| `model_image_results_val20k.pt` | 평가 이미지별 Top-1·Top-5 정답 여부 |
| `dapg_ft/` | 파인튜닝 전후 정확도 표와 그래프 |
| `nano_bundle.zip` | Jetson Nano 실행 번들 |

## License

[MIT](LICENSE)
