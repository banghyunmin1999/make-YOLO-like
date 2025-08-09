# --- 필요한 라이브러리 임포트 ---
import torch.nn as nn # 파이토치 신경망 모듈

# --- 모델 클래스 정의 ---
class SimpleObjectDetector(nn.Module):
    # 모델의 구조를 정의
    def __init__(self):
        # nn.Module의 __init__을 먼저 호출
        super(SimpleObjectDetector, self).__init__()
        
        # 1. 특징 추출기 (Backbone): 이미지의 특징을 뽑아내는 CNN 부분
        # nn.Sequential을 사용해 여러 레이어를 순차적으로 묶음
        self.extractor = nn.Sequential(
            # === 첫 번째 컨볼루션 레이어 ===
            # nn.Conv2d: 2D 이미지에 대한 컨볼루션 연산을 수행
            nn.Conv2d(
                # in_channels=1: 입력 데이터의 채널 수. 1은 흑백 이미지를 의미. (컬러는 3)
                in_channels=1, 
                # out_channels=16: 이 레이어에서 사용할 커널(필터)의 개수. 
                # 즉, 16 종류의 다른 특징(수직선, 수평선 등)을 추출하여 16개의 특징 맵(Feature Map)을 생성.
                out_channels=16, 
                # kernel_size=3: 이미지 위를 슬라이딩할 돋보기(커널)의 크기. 3은 3x3 크기를 의미.
                kernel_size=3, 
                # padding=1: 컨볼루션 연산 전, 이미지 가장자리에 1픽셀 두께의 테두리를 추가.
                # 이는 출력 특징 맵의 크기가 입력과 동일하게 유지되도록 도와줌.
                padding=1
            ),
            # ReLU 활성화 함수: 음수 값을 0으로 만들어 비선형성을 추가
            nn.ReLU(),
            # Max Pooling: 특징 맵의 크기를 절반으로 줄여(100x100 -> 50x50) 중요한 특징만 남김
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # === 두 번째 컨볼루션 레이어 ===
            # 이전 레이어의 출력 채널(16)이 현재 레이어의 입력 채널(16)이 됨
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # 50x50 -> 25x25
            
            # === 세 번째 컨볼루션 레이어 ===
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 25x25 -> 12x12
        )
        
        # 2. 좌표 예측기 (Head): 추출된 특징을 바탕으로 최종 좌표를 예측하는 부분
        self.predictor = nn.Sequential(
            # 3D 텐서(채널, 높이, 너비)를 1D 벡터로 펼침
            nn.Flatten(),
            # 1D 벡터를 입력받아 128개 노드로 출력하는 완전 연결 레이어
            # 입력 크기: 64(채널) * 12(높이) * 12(너비)
            nn.Linear(64 * 12 * 12, 128),
            nn.ReLU(),
            # 128개 노드를 입력받아 최종 4개 값(x, y, w, h)을 출력
            nn.Linear(128, 4), 
            # 출력값을 0~1 사이로 만들기 위해 Sigmoid 함수 적용
            nn.Sigmoid()
        )

    # 데이터가 모델을 통과하는 순서(흐름)를 정의
    def forward(self, x):
        # 이미지를 특징 추출기에 통과시켜 특징맵을 얻음
        features = self.extractor(x)
        # 특징맵을 예측기에 통과시켜 최종 예측 좌표를 얻음
        predictions = self.predictor(features)
        return predictions

# --- 모델 객체 생성 및 구조 확인 (직접 실행할 때만) ---
if __name__ == "__main__":
    # 위에서 정의한 클래스로 모델 객체 생성
    model = SimpleObjectDetector()
    # 모델의 전체 구조를 출력해서 확인
    print(model)