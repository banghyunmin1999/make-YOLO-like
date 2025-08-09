# --- 필요한 라이브러리 임포트 ---
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 다른 파일에서 필요한 것들 import
from data_generator import generate_data
from model import SimpleObjectDetector

def train_model(num_samples=1000, img_size=100, num_epochs=20, batch_size=32, lr=0.001):
    """
    모델을 학습시키는 함수
    Args:
        num_samples: 생성할 데이터 개수
        img_size: 이미지 크기
        num_epochs: 학습 에포크 수
        batch_size: 배치 크기
        lr: 학습률
    Returns:
        trained_model: 학습된 모델
    """
    print("데이터 생성 중...")
    # 데이터와 모델 생성
    train_images, train_labels = generate_data(num_samples, img_size)
    model = SimpleObjectDetector()
    
    print(f"이미지 텐서 모양: {train_images.shape}")
    print(f"라벨 텐서 모양: {train_labels.shape}")

    # --- 데이터로더 준비 ---
    dataset = TensorDataset(train_images, train_labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # --- 손실 함수와 옵티마이저 정의 ---
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # --- 학습 루프 ---
    print(f"\n학습 시작... ({num_epochs} 에포크)")
    for epoch in range(num_epochs):
        for batch_images, batch_labels in dataloader:
            outputs = model(batch_images)
            loss = criterion(outputs, batch_labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

    print("학습 완료!")
    return model

# 직접 실행할 때만 학습 실행
if __name__ == "__main__":
    trained_model = train_model()