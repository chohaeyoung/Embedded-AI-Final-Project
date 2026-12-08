# Embedded-AI-Final-Project

ChungAng University Embedded AI Final Project

20223265 조해영, 20214904 조성

ImageNet 사전학습 ViT-B/16의 MLP 은닉 뉴런을 같은 수만큼 제거할 때, 어떤 뉴런을 어느 블록에서 제거해야 분류 정확도가 더 잘 유지되는지 비교한다. 비교 대상은 Magnitude Based Pruning, Variance Based Pruning(VBP), 그리고 제안 방법인 **Dependency Aware Pruning with Grouping(DAPG)** 이다. 코드와 자세한 설명은 모두 [Final_project.ipynb](Final_project.ipynb)에 있다.

## 1. 실행 명령 (Commands)

코드는 모두 [Final_project.ipynb](Final_project.ipynb)에 있다. 노트북을 위에서부터 한 번 실행하면 압축, 벤치마크 평가, Jetson Nano 번들 생성이 차례로 끝난다.

## 파일 구성

| 파일 | 내용 |
| --- | --- |
| [Final_project.ipynb](Final_project.ipynb) | 실험 전체 (0~10장) |
| [model_metrics.json](model_metrics.json) | 모델·제거율별 Top-1, Top-5, 파라미터 수, 크기, latency |
| [dapg_kl_results.json](dapg_kl_results.json) | DAPG 중간 결과 (단일 블록 KL 표, 상호작용 행렬, 그룹, 블록별 비율) |
| [requirements.txt](requirements.txt) | 필요한 패키지 |
| [val_images.tar.gz](val_images.tar.gz) | 경량화 및 성능 평가에 활용한 ImageNet-1k 데이터 |

 var_images.tar.gz 파일은 [Hugging Face ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k/tree/main/data)에서 다운받았다.


실행하면 다음 파일이 생긴다. `checkpoints/`, `data/`, `model_image_results.pt`, `nano_bundle.zip`은 저장소에 포함하지 않는다.

| 경로 | 내용 |
| --- | --- |
| `checkpoints/<모델명>_ratio0.xx.pt` | 모델·제거율별 가중치 (`state_dict`) |
| `model_image_results.pt` | 평가 이미지별 Top-1·Top-5 정답 여부 |
| `dapg_ft/` | 파인튜닝 전후 정확도 표와 그래프 |
| `nano_bundle.zip` | Jetson Nano 실행 번들 |


### 준비

- Windows에서 아래 명령만 실행하면 CPU 전용 PyTorch가 설치되고, 노트북은 오류 없이 CPU로 실행된다. NVIDIA GPU를 쓰려면 먼저 <https://pytorch.org/get-started/locally/>의 명령으로 같은 버전(`torch==2.15.0`, `torchvision==0.29.2`)의 CUDA 빌드를 설치한 뒤 아래 명령을 실행한다. 노트북 앞부분의 `GPU available: True` 출력으로 확인할 수 있다.

```bash
pip install -r requirements.txt
```

- ImageNet-1k 검증 세트 압축 파일을 `val_images.tar.gz`라는 이름으로 저장소 루트에 둔다. 파일명이 `_nXXXXXXXX.JPEG`처럼 synset ID로 끝나야 하고, 1,000개 클래스에 50장씩 있어야 한다. 첫 실행 때 `data/imagenet1k/val/`에 클래스별 폴더로 풀린다 (Colab에서는 `/content/imagenet1k/val`).

### 경량화와 벤치마크 평가 (Benchmark Evaluation)

| 단계 | 노트북 | 생성물 |
| --- | --- | --- |
| 경량화: Pruning | 5장 (Magnitude), 6장 (VBP), 7장 (DAPG) | `checkpoints/<모델명>_ratio0.xx.pt`, `dapg_kl_results.json` |
| 파인튜닝 | 9장 | `checkpoints/Dependency_Aware_Pruning_with_Grouping_FT_ratio0.xx.pt` |
| 벤치마크 평가 | 4~7장 (모델을 만든 직후 `record_metrics`로 평가), 8장 (비교 표와 그래프), 9장 (튜닝 전후 비교) | `model_metrics.json`, `model_image_results.pt`, `dapg_ft/accuracy.csv`, `dapg_ft/accuracy.png` |
| Jetson Nano 번들 | 10장 | `nano_bundle.zip` |

- 각 경량화 방법 당 대략 30~40 분이 소요된다. 하지만 현재 성능을 기록하는 record_metrics 함수에서 해당 단계를 뛰어넘고 저장된 결과를 불러오도록 설정되어있다. 만약 처음부터 실험을 원한다면 아래와 같이 record_metrics의 re_test 인자를 True로 변경한다..

```
record_metrics("Structured magnitude pruning", pruned_model, ratio, re_test=True)
```

- 벤치마크는 평가 이미지 20,000장의 Top-1·Top-5, 파라미터 수, `state_dict` 크기, latency(배치 크기 1, 10회 예열 후 50회 평균)를 측정한다.
- 7장은 6장의 통계를, 9장은 7장의 체크포인트를, 10장은 9장의 제거율 0.6 체크포인트를 사용하므로 순서대로 실행한다.
- 이미 평가한 모델은 `model_image_results.pt`에 저장된 결과를 다시 쓰고, 9장은 튜닝된 체크포인트가 있으면 재학습하지 않는다. 처음부터 다시 측정하려면 해당 파일을 지운다.

### Jetson Nano 추론 (Inference)

위 명령으로 만든 `nano_bundle.zip`을 Jetson Nano로 복사한 뒤 실행한다.

```bash
unzip nano_bundle.zip
cd nano_bundle
python3 -m pip install --user --no-deps timm  # timm이 없을 때만
python3 nano_infer.py --input samples/images \
  --checkpoint checkpoints/dapg_ft_ratio0.60.pt \
  --out-dir outputs --device cuda
```

- JetPack/Python과 호환되는 PyTorch, torchvision, timm, NumPy, Pillow가 필요하다.
- `--input`에는 `samples/images` 폴더(평가 이미지 100장)나 이미지 한 장의 경로를 준다.
- `--device`를 생략하면 CUDA를 쓸 수 있을 때 GPU를, 아니면 CPU를 선택한다. `--device cuda`를 주면 CUDA가 없을 때 오류를 낸다.
- `outputs/run.log`에 예측·Top-1 정확도·평균 시간이, `outputs/predictions.csv`에 이미지별 정답·예측·확률·시간이, `outputs/predictions/`에 정답과 예측을 표시한 이미지가 남는다.

## 2. 모델 파일 (Model Files)

따로 내려받아야 하는 모델 파일은 없다. 체크포인트는 저장소에 포함하지 않으며(파일당 약 200~330 MiB), 모두 위의 노트북 실행 명령으로 생성된다.

| 모델 파일 | 얻는 방법 |
| --- | --- |
| 사전학습 ViT-B/16 | 1장의 `timm.create_model("vit_base_patch16_224", pretrained=True)`가 Hugging Face Hub(`timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`)에서 자동으로 내려받는다 |
| `checkpoints/Baseline_ratio0.00.pt` | 4장 |
| `checkpoints/Structured_magnitude_pruning_ratio0.xx.pt` | 5장 |
| `checkpoints/Variance-based_pruning_ratio0.xx.pt` | 6장 |
| `checkpoints/Dependency_Aware_Pruning_with_Grouping_ratio0.xx.pt` | 7장 |
| `checkpoints/Dependency_Aware_Pruning_with_Grouping_FT_ratio0.xx.pt` | 9장 (7장의 체크포인트를 지식 증류로 튜닝) |
| `nano_bundle.zip` 안의 `checkpoints/dapg_ft_ratio0.60.pt` | 10장 (9장의 제거율 0.6 체크포인트를 복사) |

`xx`는 제거율 20, 40, 60이다. 체크포인트는 모두 PyTorch `state_dict`이고, 블록마다 MLP 은닉 크기가 다르므로 노트북의 `load_checkpoint`처럼 `fc1`·`fc2` 크기를 체크포인트에 맞춘 뒤 불러온다.

## 3. 모델 변환 (Model Conversion)

Jetson Nano 추론에 모델 변환은 필요 없다. Jetson Nano에서도 PyTorch로 추론하며, ONNX나 TensorRT로 바꾸지 않고 9장의 `state_dict` 체크포인트(`.pt`)를 그대로 쓴다.

변환 대신 10장의 셀이 실행에 필요한 파일을 `nano_bundle.zip`으로 묶는다.

1. `checkpoints/Dependency_Aware_Pruning_with_Grouping_FT_ratio0.60.pt`를 `nano_bundle/checkpoints/dapg_ft_ratio0.60.pt`로 복사한다. 이름만 바뀌고 내용은 같다.
2. 추론 스크립트 `nano_infer.py`, 전처리 설정·클래스 이름·샘플 정답이 담긴 `metadata.json`, 평가 이미지 100장(`samples/images`), 실행 명령을 적은 `JETSON_COMMANDS.txt`를 함께 넣는다.
3. 번들의 전처리 결과와 모델 출력이 노트북의 것과 일치하는지 확인한 뒤 압축한다.

`nano_infer.py`는 체크포인트에 저장된 `fc1`·`fc2` 가중치의 크기를 읽어 블록별 MLP 은닉 크기를 맞춘 뒤 가중치를 불러오므로, Pruning된 구조를 따로 내보낼 필요가 없다.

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

## 파인튜닝 (9장)

DAPG로 줄인 제거율 0.2, 0.4, 0.6 모델을 각각 지식 증류로 튜닝한다.

- Teacher는 원본 Baseline이고 가중치를 고정한다. Student는 DAPG 체크포인트다.
- 손실은 두 모델의 클래스 확률 분포 사이의 KL(student ‖ teacher)이다. 정답 라벨은 쓰지 않는다.
- 파인튜닝 이미지에 `RandomResizedCrop`과 `RandomHorizontalFlip`을 적용한다.
- AdamW(학습률 `1.5e-5`, weight decay `0.01`), 배치 32, 10 epoch, `CosineAnnealingLR`(`T_max=10`, `eta_min=1e-8`), 시드 42

튜닝 전후의 Top-1·Top-5는 `dapg_ft/accuracy.csv`와 `dapg_ft/accuracy.png`에 저장된다.



