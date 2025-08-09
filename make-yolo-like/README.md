# YOLO-like 객체 탐지 모델

PyTorch를 사용한 간단한 객체 탐지 모델입니다. 사각형이 그려진 이미지에서 사각형의 위치를 예측하는 CNN 모델을 구현했습니다.

## 프로젝트 구조

```
📁 make-YOLO-like/
├── data_generator.py  # 학습용 데이터 생성
├── model.py          # CNN 모델 정의
├── train.py          # 모델 학습 함수
├── see_result.py     # 결과 시각화 및 평가
├── main.py           # 전체 실행 파일
└── README.md         # 프로젝트 설명서
```

## 주요 기능

- **데이터 생성**: 무작위 위치에 사각형이 그려진 흑백 이미지 생성
- **모델 학습**: CNN 기반 객체 탐지 모델 학습
- **결과 시각화**: 예측 결과와 실제 정답을 시각적으로 비교
- **성능 평가**: MSE 손실을 통한 모델 성능 측정

## 설치 및 실행

### 필요한 라이브러리

```bash
pip install torch torchvision numpy pillow matplotlib
```

### 실행 방법

#### 1. 전체 과정 실행 (추천)
```bash
python main.py
```
학습 → 평가 → 시각화까지 모든 과정이 자동으로 실행됩니다.

#### 2. 개별 모듈 실행
```bash
# 데이터 생성 테스트
python data_generator.py

# 모델 구조 확인
python model.py

# 학습만 실행
python train.py

# 결과 시각화만 실행
python see_result.py
```

## 모델 구조

### SimpleObjectDetector
- **입력**: 100x100 흑백 이미지
- **출력**: [x_center, y_center, width, height] (0~1 사이 정규화된 값)

#### 네트워크 구조
1. **특징 추출기 (Backbone)**
   - Conv2d(1→16) + ReLU + MaxPool2d
   - Conv2d(16→32) + ReLU + MaxPool2d  
   - Conv2d(32→64) + ReLU + MaxPool2d

2. **좌표 예측기 (Head)**
   - Flatten
   - Linear(64×12×12 → 128) + ReLU
   - Linear(128 → 4) + Sigmoid

## 데이터 형식

### 입력 데이터
- **이미지**: 100x100 흑백 이미지 (0~1 정규화)
- **라벨**: YOLO 형식 [x_center, y_center, width, height]

### 학습 설정
- **데이터 개수**: 1,000개
- **배치 크기**: 32
- **에포크**: 20
- **손실 함수**: MSE Loss
- **옵티마이저**: Adam (lr=0.001)

## 함수 설명

### data_generator.py
```python
generate_data(num_samples, img_size)
```
- 지정된 개수만큼 사각형 이미지와 라벨 생성

### train.py
```python
train_model(num_samples=1000, img_size=100, num_epochs=20, batch_size=32, lr=0.001)
```
- 모델 학습 및 학습된 모델 반환

### see_result.py
```python
visualize_prediction(model, img_size=100, num_samples=1)
```
- 예측 결과를 시각적으로 표시

```python
evaluate_model(model, img_size=100, num_samples=100)
```
- 모델 성능을 수치로 평가

## 결과 예시

학습 완료 후 다음과 같은 결과를 확인할 수 있습니다:

- **학습 진행**: 에포크별 손실값 출력
- **성능 평가**: 테스트 데이터에 대한 평균 MSE 손실
- **시각화**: 예측 박스(빨간색)와 정답 박스(초록색) 비교

## 커스터마이징

### 하이퍼파라미터 조정
`main.py`에서 학습 설정을 변경할 수 있습니다:

```python
trained_model = train_model(
    num_samples=2000,  # 데이터 개수 증가
    img_size=128,      # 이미지 크기 변경
    num_epochs=50,     # 에포크 수 증가
    batch_size=64,     # 배치 크기 변경
    lr=0.0001         # 학습률 조정
)
```

### 모델 구조 변경
`model.py`에서 네트워크 구조를 수정할 수 있습니다.

## 라이선스

이 프로젝트는 교육 목적으로 만들어졌습니다.