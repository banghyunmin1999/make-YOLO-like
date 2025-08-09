# Diffusion 모델 구현

PyTorch를 사용한 간단한 Diffusion 모델입니다. MNIST 데이터셋으로 숫자 이미지를 생성하는 U-Net 기반 모델을 구현했습니다.

## 프로젝트 구조

```
📁 make-Diffusion-like/
├── data_generator.py    # MNIST 데이터로더
├── Forward_Process.py   # 디퓨전 스케줄러 (노이즈 추가)
├── U_Net.py            # U-Net 모델 구조
├── train.py            # 모델 학습 함수
├── see_result.py       # 이미지 생성 및 시각화
├── main.py             # 전체 실행 파일
├── README.md           # 프로젝트 설명서
└── data/               # MNIST 데이터 저장 폴더
```

## 주요 기능

- **Forward Process**: 원본 이미지에 점진적으로 노이즈 추가
- **U-Net 모델**: 노이즈가 추가된 이미지에서 노이즈를 예측
- **Reverse Process**: 순수 노이즈에서 시작해 점진적으로 이미지 생성
- **시각화**: 생성 과정과 결과를 시각적으로 확인

## 설치 및 실행

### 필요한 라이브러리

```bash
pip install torch torchvision numpy matplotlib tqdm
```

### 실행 방법

#### 1. 전체 과정 실행 (추천)
```bash
cd make-Diffusion-like
python main.py
```
학습 → 노이즈 레벨 비교 → 이미지 생성 → 시각화까지 모든 과정이 자동으로 실행됩니다.

#### 2. 개별 모듈 실행
```bash
# 데이터로더 테스트
python data_generator.py

# 디퓨전 스케줄러 테스트
python Forward_Process.py

# U-Net 모델 구조 확인
python U_Net.py

# 학습만 실행
python train.py

# 이미지 생성만 실행
python see_result.py
```

## 모델 구조

### DiffusionScheduler
- **타임스텝**: 200단계
- **베타 스케줄**: 선형 스케줄 (0.0001 → 0.02)
- **기능**: 이미지에 노이즈 추가/제거

### SimpleUNet
- **입력**: 28x28 흑백 이미지 (노이즈가 추가된)
- **출력**: 28x28 노이즈 예측

#### 네트워크 구조
1. **인코더 (Downsampling)**
   - Conv2d(1→64): 28x28 → 14x14
   - Conv2d(64→128): 14x14 → 7x7

2. **중간층**
   - Conv2d(128→256): 7x7 유지

3. **디코더 (Upsampling)**
   - ConvTranspose2d(256+128→128): 7x7 → 14x14
   - ConvTranspose2d(128+64→64): 14x14 → 28x28
   - Conv2d(64→1): 최종 노이즈 예측

## 학습 과정

### Forward Process (정방향)
1. 원본 이미지 x₀에서 시작
2. 각 타임스텝 t에서 가우시안 노이즈 추가
3. 최종적으로 순수 노이즈 xₜ 생성

### Training
1. 무작위 타임스텝 t 선택
2. 원본 이미지에 t만큼 노이즈 추가
3. U-Net이 추가된 노이즈 예측
4. 실제 노이즈와 예측 노이즈의 MSE 손실 계산

### Reverse Process (역방향)
1. 순수 노이즈에서 시작
2. 각 타임스텝에서 U-Net이 노이즈 예측
3. 예측된 노이즈를 제거하여 이미지 복원
4. 최종적으로 깨끗한 이미지 생성

## 학습 설정

```python
epochs = 20          # 학습 에포크 수
batch_size = 128     # 배치 크기
lr = 1e-3           # 학습률
timesteps = 200      # 디퓨전 타임스텝
```

## 함수 설명

### data_generator.py
```python
get_mnist_dataloader(batch_size=128, data_dir="./data")
```
- MNIST 데이터셋 로드 및 DataLoader 반환

### Forward_Process.py
```python
class DiffusionScheduler:
    add_noise(images, t)  # 이미지에 노이즈 추가
```

### train.py
```python
train_diffusion_model(epochs=50, batch_size=128, lr=1e-3, timesteps=200, device=None)
```
- 모델 학습 및 학습된 모델과 스케줄러 반환

### see_result.py
```python
sample_images(model, scheduler, n_samples=16, device="cpu")
```
- 학습된 모델로 이미지 생성

```python
visualize_generated_images(generated_images, nrow=4)
```
- 생성된 이미지들을 격자 형태로 시각화

```python
compare_noise_levels(scheduler, original_image, timesteps_to_show)
```
- 다양한 타임스텝에서의 노이즈 레벨 비교

## 결과 예시

학습 완료 후 다음과 같은 결과를 확인할 수 있습니다:

1. **학습 진행**: 에포크별 손실값 감소
2. **노이즈 레벨**: 타임스텝별 노이즈 추가 과정
3. **이미지 생성**: 순수 노이즈에서 MNIST 숫자로 변환
4. **시각화**: 16개 생성 이미지를 4x4 격자로 표시

## 커스터마이징

### 하이퍼파라미터 조정
`main.py`에서 학습 설정을 변경할 수 있습니다:

```python
trained_model, scheduler = train_diffusion_model(
    epochs=50,        # 에포크 수 증가
    batch_size=64,    # 배치 크기 조정
    lr=5e-4,         # 학습률 조정
    timesteps=1000,   # 타임스텝 증가
    device=device
)
```

### 모델 구조 변경
`U_Net.py`에서 네트워크 구조를 수정할 수 있습니다.

### 다른 데이터셋 사용
`data_generator.py`를 수정하여 CIFAR-10, CelebA 등 다른 데이터셋 사용 가능합니다.

## 참고 자료

- [Denoising Diffusion Probabilistic Models (DDPM)](https://arxiv.org/abs/2006.11239)
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)

## 라이선스

이 프로젝트는 교육 목적으로 만들어졌습니다.