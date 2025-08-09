# --- Diffusion 모델 메인 실행 파일 ---
import torch
from train import train_diffusion_model
from see_result import sample_images, visualize_generated_images, compare_noise_levels
from data_generator import get_mnist_dataloader

def main():
    """
    Diffusion 모델의 전체 파이프라인을 실행하는 함수
    """
    print("=== Diffusion 모델 학습 및 이미지 생성 ===\n")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"사용 디바이스: {device}")
    
    # 1. 모델 학습
    print("\n1. 모델 학습 시작...")
    trained_model, scheduler = train_diffusion_model(
        epochs=20,        # 학습 에포크 수
        batch_size=128,   # 배치 크기
        lr=1e-3,         # 학습률
        timesteps=200,    # 디퓨전 타임스텝
        device=device
    )
    
    # 2. 노이즈 레벨 시각화
    print("\n2. 노이즈 레벨 비교...")
    dataloader = get_mnist_dataloader(batch_size=1)
    sample_image, _ = next(iter(dataloader))
    sample_image = sample_image.to(device)
    compare_noise_levels(scheduler, sample_image)
    
    # 3. 이미지 생성 및 시각화
    print("\n3. 이미지 생성 중...")
    generated_images = sample_images(
        model=trained_model,
        scheduler=scheduler,
        n_samples=16,
        device=device
    )
    
    print("\n4. 생성된 이미지 시각화...")
    visualize_generated_images(generated_images, nrow=4)
    
    print("\n=== 모든 과정이 완료되었습니다! ===")
    
    return trained_model, scheduler, generated_images

if __name__ == "__main__":
    model, scheduler, images = main()