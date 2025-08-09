import torch
import torch.nn as nn
from tqdm import tqdm

from data_generator import get_mnist_dataloader
from Forward_Process import DiffusionScheduler
from U_Net import SimpleUNet

def train_diffusion_model(epochs=50, batch_size=128, lr=1e-3, timesteps=200, device=None):
    """
    Diffusion 모델을 학습시키는 함수
    Args:
        epochs: 학습 에포크 수
        batch_size: 배치 크기
        lr: 학습률
        timesteps: 디퓨전 타임스텝 수
        device: 사용할 디바이스
    Returns:
        model: 학습된 모델
        scheduler: 디퓨전 스케줄러
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"디바이스: {device}")
    print(f"학습 설정: epochs={epochs}, batch_size={batch_size}, lr={lr}")
    
    # 데이터로더, 모델, 스케줄러 초기화
    dataloader = get_mnist_dataloader(batch_size=batch_size)
    model = SimpleUNet().to(device)
    scheduler = DiffusionScheduler(timesteps=timesteps, device=device)
    
    # 손실 함수와 옵티마이저
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    print(f"\n학습 시작... (총 {len(dataloader)} 배치)")
    
    # 학습 루프
    for epoch in range(epochs):
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        epoch_loss = 0
        
        for images, _ in progress_bar:
            images = images.to(device)
            
            # 1. 무작위 타임스텝 t 선택
            t = torch.randint(0, timesteps, (images.shape[0],), device=device)
            
            # 2. 정방향 과정: t에 맞춰 노이즈 추가
            noisy_images, real_noise = scheduler.add_noise(images, t)
            
            # 3. 모델의 예측: 노이즈 예측
            predicted_noise = model(noisy_images)
            
            # 4. 손실 계산 및 모델 업데이트
            loss = criterion(predicted_noise, real_noise)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} 완료 - 평균 손실: {avg_loss:.4f}")
    
    print("학습 완료!")
    return model, scheduler

# 직접 실행할 때만 학습 실행
if __name__ == "__main__":
    trained_model, scheduler = train_diffusion_model(
        epochs=10,  # 테스트용으로 적게 설정
        batch_size=64,
        lr=1e-3
    )