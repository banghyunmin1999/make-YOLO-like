import torch
import torchvision
import matplotlib.pyplot as plt
from tqdm import tqdm

@torch.no_grad()
def sample_images(model, scheduler, n_samples=16, device="cpu"):
    """
    학습된 Diffusion 모델로 이미지를 생성하는 함수
    Args:
        model: 학습된 U-Net 모델
        scheduler: DiffusionScheduler 객체
        n_samples: 생성할 이미지 개수
        device: 사용할 디바이스
    Returns:
        generated_images: 생성된 이미지 텐서
    """
    model.eval()
    
    # 1. 완전한 랜덤 노이즈에서 시작
    x = torch.randn(n_samples, 1, 28, 28, device=device)
    
    print(f"{n_samples}개 이미지 생성 중...")
    
    # 2. 타임스텝을 거꾸로 (T-1, T-2, ..., 0) 진행하며 노이즈 제거
    for t in tqdm(range(scheduler.timesteps - 1, -1, -1)):
        # 현재 타임스텝에 해당하는 alpha, beta 값 가져오기
        alpha_t = scheduler.alphas[t]
        alpha_hat_t = scheduler.alpha_hats[t]
        beta_t = scheduler.betas[t]

        # 모델을 통해 노이즈 예측
        predicted_noise = model(x)
        
        # 예측된 노이즈를 이용해 x_{t-1} 계산 (노이즈 살짝 제거)
        term1 = (1 / torch.sqrt(alpha_t))
        term2 = (x - (beta_t / torch.sqrt(1 - alpha_hat_t)) * predicted_noise)
        
        # 마지막 스텝이 아닐 때만 약간의 노이즈 추가
        noise = torch.randn_like(x) if t > 0 else 0
        
        x = term1 * term2 + torch.sqrt(beta_t) * noise

    model.train()
    return x

def visualize_generated_images(generated_images, nrow=4, figsize=(10, 10)):
    """
    생성된 이미지들을 시각화하는 함수
    Args:
        generated_images: 생성된 이미지 텐서
        nrow: 한 행에 표시할 이미지 개수
        figsize: 그림 크기
    """
    grid = torchvision.utils.make_grid(generated_images, nrow=nrow, normalize=True)
    
    plt.figure(figsize=figsize)
    plt.imshow(grid.permute(1, 2, 0).cpu())
    plt.axis('off')
    plt.title(f'Generated Images ({generated_images.shape[0]} samples)')
    plt.show()

def compare_noise_levels(scheduler, original_image, timesteps_to_show=[0, 50, 100, 150, 199]):
    """
    다양한 타임스텝에서의 노이즈 레벨을 비교하는 함수
    Args:
        scheduler: DiffusionScheduler 객체
        original_image: 원본 이미지 (1, 1, 28, 28)
        timesteps_to_show: 보여줄 타임스텝들
    """
    fig, axes = plt.subplots(1, len(timesteps_to_show), figsize=(15, 3))
    
    for i, t in enumerate(timesteps_to_show):
        t_tensor = torch.tensor([t], device=scheduler.device)
        noisy_image, _ = scheduler.add_noise(original_image, t_tensor)
        
        axes[i].imshow(noisy_image.squeeze().cpu(), cmap='gray')
        axes[i].set_title(f't = {t}')
        axes[i].axis('off')
    
    plt.suptitle('Noise Levels at Different Timesteps')
    plt.tight_layout()
    plt.show()

# 직접 실행할 때만 테스트
if __name__ == "__main__":
    from U_Net import SimpleUNet
    from Forward_Process import DiffusionScheduler
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 테스트용 모델과 스케줄러 생성
    model = SimpleUNet().to(device)
    scheduler = DiffusionScheduler(device=device)
    
    print("주의: 이것은 학습되지 않은 모델의 결과입니다.")
    
    # 이미지 생성 테스트
    generated_images = sample_images(model, scheduler, n_samples=4, device=device)
    visualize_generated_images(generated_images, nrow=2)
    
    # 노이즈 레벨 비교 테스트
    test_image = torch.randn(1, 1, 28, 28, device=device)
    compare_noise_levels(scheduler, test_image)