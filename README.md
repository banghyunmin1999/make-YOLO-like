# 🚀 딥러닝 모델 구현 프로젝트

PyTorch를 사용한 교육용 딥러닝 모델 구현 프로젝트입니다. YOLO-like 객체 탐지와 Diffusion 이미지 생성 모델을 완전 모듈화하여 구현했습니다.

## 📁 프로젝트 구조

```
📁 딥러닝 모델 프로젝트/
├── make-yolo-like/          # YOLO-like 객체 탐지 모델
│   ├── data_generator.py    # 학습 데이터 생성
│   ├── model.py            # CNN 모델 정의
│   ├── train.py            # 학습 함수
│   ├── see_result.py       # 결과 시각화
│   ├── main.py             # 전체 파이프라인
│   └── README.md           # 상세 문서
├── make-Diffusion-like/     # Diffusion 이미지 생성 모델
│   ├── data_generator.py    # MNIST 데이터로더
│   ├── Forward_Process.py   # 디퓨전 스케줄러
│   ├── U_Net.py            # U-Net 모델
│   ├── train.py            # 학습 함수
│   ├── see_result.py       # 이미지 생성 및 시각화
│   ├── main.py             # 전체 파이프라인
│   ├── README.md           # 상세 문서
│   └── 교육 자료/
│       ├── channel_explanation.py      # 채널 개념 설명
│       ├── tensor_dimensions.py        # 텐서 차원 이해
│       ├── skip_connection_detailed.py # 스킵 커넥션 심화
│       ├── unet_flow_explanation.py    # U-Net 흐름 분석
│       └── middle_layer_explanation.py # 병목층 설계 원리
├── .gitignore              # Git 무시 파일
├── CHANGELOG.md            # 변경 이력
└── README.md               # 이 파일
```

## 🎯 주요 특징

### ✨ 완전 모듈화 설계
- 각 기능별로 독립적인 파일 분리
- `if __name__ == "__main__"` 패턴으로 개별 테스트 가능
- 재사용 가능한 함수 구조
- 명확한 의존성 관리

### 📚 교육 친화적
- 상세한 주석과 설명
- 단계별 학습 가능한 구조
- 딥러닝 개념 설명 파일 포함
- 초보자도 이해할 수 있는 친절한 문서

### 🛠️ 실무 지향적
- 산업 표준 코딩 스타일
- 에러 처리 및 예외 상황 대응
- GPU/CPU 자동 감지
- 확장성을 고려한 설계

## 🚀 빠른 시작

### 설치

```bash
# 필수 라이브러리 설치
pip install torch torchvision numpy matplotlib pillow tqdm
```

### 실행

```bash
# YOLO-like 객체 탐지 모델
cd make-yolo-like
python main.py

# Diffusion 이미지 생성 모델
cd make-Diffusion-like  
python main.py
```

## 📖 프로젝트 상세 정보

### 🎯 YOLO-like 객체 탐지 모델
- **목적**: 사각형 객체의 위치 예측
- **데이터**: 무작위 생성된 사각형 이미지
- **모델**: CNN 기반 회귀 모델
- **출력**: 바운딩 박스 좌표 (x, y, w, h)

### 🎨 Diffusion 이미지 생성 모델  
- **목적**: MNIST 숫자 이미지 생성
- **모델**: U-Net 기반 노이즈 예측
- **특징**: 스킵 커넥션으로 세부 정보 보존
- **출력**: 고품질 손글씨 숫자 이미지

## 🎓 학습 가이드

### 초급자 추천 순서
1. `tensor_dimensions.py` - 텐서 기초 개념
2. `channel_explanation.py` - 채널의 정체
3. `make-yolo-like/` - 간단한 CNN 모델부터
4. `skip_connection_detailed.py` - 스킵 커넥션 이해
5. `make-Diffusion-like/` - 복잡한 U-Net 모델

### 중급자 추천 활용법
- 각 모듈을 수정해서 실험
- 다른 데이터셋으로 확장
- 하이퍼파라미터 튜닝
- 새로운 아키텍처 구현

## 🔧 커스터마이징

### 하이퍼파라미터 조정
각 `main.py`에서 학습 설정을 쉽게 변경할 수 있습니다:

```python
# YOLO-like
trained_model = train_model(
    num_samples=2000,  # 데이터 개수
    img_size=128,      # 이미지 크기  
    num_epochs=50,     # 에포크 수
    batch_size=64,     # 배치 크기
    lr=0.0001         # 학습률
)

# Diffusion
trained_model, scheduler = train_diffusion_model(
    epochs=100,        # 에포크 수
    batch_size=256,    # 배치 크기
    lr=5e-4,          # 학습률
    timesteps=1000,    # 타임스텝
)
```

### 새로운 데이터셋 추가
`data_generator.py` 파일을 수정하여 다른 데이터셋을 사용할 수 있습니다.

## 📊 성능 및 결과

### YOLO-like 모델
- **학습 시간**: 약 2-3분 (CPU 기준)
- **최종 손실**: MSE < 0.01
- **정확도**: 바운딩 박스 IoU > 0.8

### Diffusion 모델  
- **학습 시간**: 약 10-15분 (CPU 기준)
- **생성 품질**: 인식 가능한 MNIST 숫자
- **다양성**: 다양한 스타일의 숫자 생성

## 🤝 기여 방법

1. 이슈 등록 또는 개선 제안
2. 포크 후 새로운 기능 구현
3. 풀 리퀘스트 제출
4. 코드 리뷰 및 피드백

## 📝 라이선스

이 프로젝트는 교육 목적으로 제작되었으며, 자유롭게 사용하고 수정할 수 있습니다.

## 📞 문의

- 버그 리포트: GitHub Issues
- 기능 제안: GitHub Discussions  
- 기타 문의: 프로젝트 관리자에게 연락

---

## 🏆 주요 성과

- ✅ 완전 모듈화된 딥러닝 프로젝트 구조
- ✅ 교육용 자료 및 상세한 문서화
- ✅ 실무에서 사용 가능한 코드 품질
- ✅ 확장 가능한 아키텍처 설계
- ✅ 초보자부터 중급자까지 학습 가능

**이 프로젝트로 딥러닝의 핵심 개념을 실습하면서 배워보세요! 🚀**