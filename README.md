# DRC: Domain Recentering and Confidence-Weighted Prior Calibration for Vision-Language Models

 [논문 바로가기](https://arxiv.org/abs/2609.29358)  (ICASSP 2027 투고)

 ## 목차

- [팀원 소개](#팀원-소개)
- [연구 요약](#연구-요약)
- [방법](#방법)
- [결과](#결과)
- [실행 환경과 설치](#실행-환경과-설치)
- [데이터셋 준비](#데이터셋-준비)
- [빠른 실행 (EuroSAT)](#빠른-실행-eurosat)
- [전체 실행](#전체-실행)
- [하이퍼파라미터](#하이퍼파라미터)
- [오류 해결](#오류-해결)
- [저장소 구조](#저장소-구조)
- [참고](#참고)

 ## 팀원 소개

| Name | GitHub | Role |
| --- | --- | --- |
| 설영은 | [@0euun](https://github.com/0euun) | 전체 프로젝트 총괄, 데이터셋 수집 및 전처리, 도메인 재중심화 알고리즘 설계 |
| 신지민 | [@zziminally](https://github.com/zziminally) | 파이프라인 정립, 확신도 보정 알고리즘 설계, Ablation Study 수행 및 실험 결과 분석 |
| 윤희서 | [@HSYoon124](https://github.com/HSYoon124) | 베이스라인 선정, 실험 설계 및 성능 지표 측정, 선행 연구 조사 및 차별점 분석 |

- 지도교수: 황의원 교수님 | 이화여자대학교
- 트랙: 연구트랙

## 연구 요약

CLIP과 같은 비전-언어 모델은 제로샷 분류 성능이 우수하지만, 분포가 변하면 시각 임베딩과 텍스트 임베딩의 정렬이 어긋납니다. 본 논문에서는 라벨 없는 타겟 이미지만으로 별도의 학습 없이 CLIP을 적응시키는 도메인 재중심화 및 신뢰도 가중 보정(DRC)을 제안합니다. DRC는 GMM을 적용해 각 임베딩에서 성분 평균의 사후 확률 가중합을 뺀 뒤, 신뢰도 가중 예측으로 추정한 클래스 사전 확률의 로그값을 이용해 남은 클래스 편향을 줄입니다. DRC는 Cross-domain 데이터셋에서 비교 방법 중 평균 정확도가 가장 높고(CLIP 대비 ViT-B/16 4.13%p, ResNet-50 5.07%p 향상), ImageNet 분포 변화 환경에서도 CLIP보다 높은 성능을 유지합니다.

## 방법

| 단계 | 내용 | 코드 (`utils/final_evaluation.py`) |
| --- | --- | --- |
| 특징 추출 | 원본과 좌우 반전 이미지의 정규화 임베딩을 평균한 뒤 다시 정규화 | `_encode`, `scripts/cache_features.py` |
| 텍스트 프로토타입 | 데이터셋별 프롬프트 템플릿의 텍스트 임베딩을 클래스마다 평균 | `_text_proto` |
| Domain Recentering | PCA(최대 16차원) 후 대각 공분산 GMM(`n_init=5`, `seed=42`)을 적합하고, 사후확률로 가중평균한 성분 평균을 `beta`만큼 뺌 | `_fit_recenter` |
| Prior Calibration | `1 - 정규화 엔트로피`를 신뢰도로 써서 클래스 사전분포를 추정하고 `-log(prior)`를 logit에 더함 | `_confidence_prior` |

GMM과 사전분포를 추정하는 이미지는 다음과 같습니다. 추정에는 라벨을 쓰지 않습니다.

- val split이 있는 10개 데이터셋: val 이미지
- ImageNet 계열 5개: 해당 데이터셋의 평가 이미지

## 결과

논문에 보고한 Top-1 accuracy(%)입니다. CLIP은 zero-shot 기준선입니다.

### Cross-domain benchmark

| Backbone / Method | Aircraft | Caltech101 | Cars | DTD | EuroSAT | Flower102 | Food101 | Pets | SUN397 | UCF101 | 평균 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RN50 CLIP | 16.11 | 87.26 | 55.89 | 40.37 | 25.79 | 62.77 | 74.82 | 82.97 | 60.85 | 59.48 | 56.63 |
| RN50 DRC | 18.81 | 87.99 | 59.66 | 44.33 | 44.84 | 66.30 | 78.83 | 88.01 | 62.46 | 65.72 | 61.70 |
| ViT-B/16 CLIP | 23.22 | 93.55 | 66.11 | 45.04 | 50.42 | 66.99 | 82.86 | 86.92 | 65.63 | 65.16 | 64.59 |
| ViT-B/16 DRC | 27.39 | 92.17 | 68.82 | 47.46 | 61.73 | 71.78 | 86.80 | 91.11 | 67.52 | 72.43 | 68.72 |

### ImageNet 계열

| Backbone / Method | ImageNet | -A | -V2 | -R | -Sketch | 평균 |
| --- | --- | --- | --- | --- | --- | --- |
| RN50 CLIP | 59.81 | 23.24 | 52.91 | 60.72 | 35.48 | 46.43 |
| RN50 DRC | 62.12 | 23.77 | 55.44 | 61.39 | 39.94 | 48.53 |
| ViT-B/16 CLIP | 68.34 | 49.89 | 61.88 | 77.65 | 48.24 | 61.20 |
| ViT-B/16 DRC | 70.17 | 49.71 | 63.83 | 78.14 | 52.09 | 62.79 |

## 실행 환경과 설치

- Python 3.10 이상
- GPU: 특징 캐시 생성 스크립트는 NVIDIA RTX 3070(`cuda:0`)에서만 실행됩니다.

Linux / macOS 셸:

```bash
git clone https://github.com/chairwomans/chairwomans-test.git
cd chairwomans-test
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
export PYTHONPATH=.
```

Windows PowerShell:

```powershell
git clone https://github.com/chairwomans/chairwomans-test.git
cd chairwomans-test
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision
pip install -r requirements.txt
$env:PYTHONPATH = "."
```

`PYTHONPATH`는 `scripts/`의 파이썬 파일이 저장소의 `clip/`을 불러오는 데 필요합니다. 터미널을 새로 열면 다시 설정합니다.

설치 후 GPU 인식을 확인합니다. `True`가 나와야 합니다.

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

`False`이면 pytorch.org에서 CUDA 버전에 맞는 `torch`, `torchvision`을 다시 설치합니다.

## 데이터셋 준비

다운로드 링크는 DATASETS.md에 있습니다. 코드가 읽는 경로는 아래와 같습니다 (`data/` 기준).

| `--dataset` 값 | 이미지 폴더 | 함께 필요한 파일 |
| --- | --- | --- |
| `caltech101` | `caltech-101/101_ObjectCategories/` | `caltech-101/split_zhou_Caltech101.json` |
| `dtd` | `dtd/images/` | `dtd/split_zhou_DescribableTextures.json` |
| `eurosat` | `eurosat/2750/` | `eurosat/split_zhou_EuroSAT.json` |
| `fgvc_aircraft` | `fgvc_aircraft/images/` | `fgvc_aircraft/variants.txt`, `images_variant_{train,val,test}.txt` |
| `food101` | `food-101/images/` | `food-101/split_zhou_Food101.json` |
| `oxford_flowers` | `oxford_flowers/jpg/` | `oxford_flowers/split_zhou_OxfordFlowers.json` |
| `oxford_pets` | `oxford_pets/images/` | `oxford_pets/split_zhou_OxfordPets.json` |
| `stanford_cars` | `stanford_cars/` | `stanford_cars/split_zhou_StanfordCars.json` |
| `sun397` | `sun397/SUN397/` | `sun397/split_zhou_SUN397.json` |
| `ucf101` | `ucf101/UCF-101-midframes/` | `ucf101/split_zhou_UCF101.json` |
| `imagenet` | `imagenet/images/val/<wnid>/` | `imagenet/classnames.txt` |
| `imagenetv2` | `imagenetv2/imagenetv2-matched-frequency-format-val/<0~999>/` | `imagenetv2/classnames.txt` |
| `imagenet_a` | `imagenet-adversarial/imagenet-a/<wnid>/` | `imagenet-adversarial/classnames.txt` |
| `imagenet_r` | `imagenet-rendition/imagenet-r/<wnid>/` | `imagenet-rendition/classnames.txt` |
| `imagenet_sketch` | `imagenet-sketch/images/<wnid>/` | `imagenet-sketch/classnames.txt` |

ImageNet validation 이미지는 클래스(wnid)별 하위 폴더로 나눠 두어야 합니다.

## 빠른 실행 (EuroSAT)

모든 명령은 저장소 루트에서 실행합니다.

**1. 특징 캐시 생성** (평가 전에 반드시 필요)

```bash
python scripts/cache_features.py --data-root data --dataset eurosat --backbone ViT-B/16 --split test
python scripts/cache_features.py --data-root data --dataset eurosat --backbone ViT-B/16 --split val
```

생성되는 파일:

```
data/cache/ViT-B-16/eurosat/{raw.pt, avg.pt, metadata.json}       # test
data/cache/ViT-B-16/eurosat/val/{raw.pt, avg.pt, metadata.json}   # val
```

`raw.pt`는 원본 이미지 특징, `avg.pt`는 좌우 반전 평균 특징입니다.

**2. 평가**

```bash
python run_final_evaluation.py --data-root data --dataset-config configs/eurosat.yaml --backbone ViT-B/16
```

출력 형식 (수치는 논문 값):

```
==============================
dataset                  FINAL
EuroSAT                 61.73%
```

CLIP 가중치는 처음 실행할 때 자동으로 내려받습니다. 캐시 생성은 `data/cache/clip_models/`, 평가는 `~/.cache/clip/`에 저장합니다.

## 전체 실행

### 1. 15개 데이터셋 캐시 생성

Linux / macOS 셸:

```bash
BACKBONE=ViT-B/16
for d in caltech101 dtd eurosat fgvc_aircraft food101 oxford_flowers oxford_pets stanford_cars sun397 ucf101; do
  python scripts/cache_features.py --data-root data --dataset $d --backbone $BACKBONE --split test
  python scripts/cache_features.py --data-root data --dataset $d --backbone $BACKBONE --split val
done
for d in imagenet imagenet_a imagenet_r imagenetv2 imagenet_sketch; do
  python scripts/cache_features.py --data-root data --dataset $d --backbone $BACKBONE --split test
done
```

Windows PowerShell (`.venv`와 `data/`가 저장소 루트에 있어야 합니다. 이미 만든 캐시는 건너뜁니다):

```powershell
.\scripts\cache_all_features.ps1 -Backbone ViT-B/16 -Split test
.\scripts\cache_all_features.ps1 -Backbone ViT-B/16 -Split val
```

### 2. 15개 데이터셋 평가

```bash
bash scripts/run_benchmark.sh data ViT-B/16
```

데이터셋 하나만 돌릴 때는 `bash scripts/run_one.sh data configs/dtd.yaml ViT-B/16`을 씁니다.

`--backbone`은 `ViT-B/16`(기본값)과 `ViT-B/32`를 사용할 수 있습니다. 캐시와 평가의 백본이 같아야 합니다.

## 하이퍼파라미터

`configs/*.yaml`의 GMM 성분 수 `K`와 보정 강도 `beta`입니다. validation accuracy로 골랐고, ImageNet 계열 4종(-A, -V2, -R, -Sketch)은 ImageNet 값을 그대로 씁니다.

| 데이터셋 | K | beta |
| --- | --- | --- |
| Caltech101 | 적용 안 함 | 0 |
| DTD | 1 | 0.31 |
| EuroSAT | 1 | 0.53 |
| FGVC Aircraft | 6 | 0.26 |
| Food101 | 11 | 0.06 |
| Flowers102 | 5 | 0.03 |
| Oxford Pets | 4 | 0.11 |
| Stanford Cars | 8 | 0.09 |
| SUN397 | 23 | 0.26 |
| UCF101 | 2 | 0.05 |
| ImageNet 계열 5종 | 20 | 0.10 |

탐색 스크립트는 val split이 있는 데이터셋에서 ViT-B/16 캐시(`data/`)를 사용합니다.

```bash
python scripts/tune_hyperparameters.py --config configs/eurosat.yaml --clusters none,1,2,4 --betas 0.1,0.3,0.5 --output results/eurosat.json
```

## 오류 해결

| 오류 메시지 | 조치 |
| --- | --- |
| `ModuleNotFoundError: No module named 'clip'` | 저장소 루트에서 `PYTHONPATH=.`를 설정합니다 |
| `A CUDA GPU is required` | CUDA용 `torch`를 설치합니다 |
| `RTX 3070 GPU required` | RTX 3070 환경에서 캐시를 생성합니다 |
| `Required official split file is missing` | `split_zhou_*.json`의 위치를 확인합니다 |
| `The official test split is empty` | ImageNet 계열 이미지가 클래스별 하위 폴더에 있는지 확인합니다 |
| `Feature cache is required for the fitting split` | 메시지에 표시된 split의 캐시를 만듭니다 |
| `Cache already exists` | `--overwrite`를 붙입니다 |
| `Cache item count mismatch` | 데이터가 바뀐 경우이므로 `--overwrite`로 다시 만듭니다 |

## 저장소 구조

```
run_final_evaluation.py      평가 스크립트 (CLI)
utils/final_evaluation.py    DRC 파이프라인
utils/dataset_setup.py       데이터셋, config 로드
utils/templates.py           데이터셋별 프롬프트 템플릿
datasets/test_only.py        데이터셋 로더 (고정 split)
configs/                     데이터셋별 K, beta
scripts/cache_features.py    특징 캐시 생성
scripts/cache_*.ps1          일괄 캐시 생성 (Windows)
scripts/run_benchmark.sh     15개 데이터셋 평가
scripts/run_one.sh           데이터셋 1개 평가
scripts/tune_hyperparameters.py  K, beta 탐색
clip/                        CLIP 모델 코드
meeting-log.md               회의록
```

## 참고

`clip/`은 OpenAI CLIP, 데이터셋 split과 `DATASETS.md`는 CoOp을 따릅니다.
