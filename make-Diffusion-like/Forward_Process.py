import torch

class DiffusionScheduler:
    """
    Diffusion 모델의 노이즈 스케줄링을 관리하는 클래스
    """
    def __init__(self, timesteps=200, beta_start=0.0001, beta_end=0.02, device="cpu"):
        self.timesteps = timesteps
        self.device = device
        
        # 선형 스케줄 (Linear Schedule)
        # beta를 beta_start에서 beta_end까지 timesteps 단계에 걸쳐 점진적으로 증가시킴
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1. - self.betas
        # alpha_hat은 alpha들을 누적해서 곱한 값. t 시점의 노이즈 양을 한 번에 계산하기 위함
        self.alpha_hats = torch.cumprod(self.alphas, dim=0)
    
    def add_noise(self, images, t):
        """
        주어진 t에 맞춰 원본 이미지(x_0)에 노이즈를 추가합니다.
        Args:
            images: 원본 이미지 텐서
            t: 타임스텝 텐서
        Returns:
            noisy_images: 노이즈가 추가된 이미지
            noise: 추가된 노이즈
        """
        # t 시점에 해당하는 alpha_hat 값을 가져옴
        sqrt_alpha_hat = torch.sqrt(self.alpha_hats[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hats[t])[:, None, None, None]
        
        # 정규 분포에서 원본 이미지와 같은 크기의 노이즈를 샘플링
        noise = torch.randn_like(images, device=self.device)
        
        # 노이즈가 추가된 이미지 계산
        noisy_images = sqrt_alpha_hat * images + sqrt_one_minus_alpha_hat * noise
        return noisy_images, noise

# 직접 실행할 때만 테스트
if __name__ == "__main__":
    from data_generator import get_mnist_dataloader
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scheduler = DiffusionScheduler(device=device)
    dataloader = get_mnist_dataloader(batch_size=4)
    
    # 테스트: 50번째 타임스텝의 노이즈를 추가해보자
    images, _ = next(iter(dataloader))
    images = images.to(device)
    t = torch.randint(0, scheduler.timesteps, (images.shape[0],), device=device)
    
    noisy_images, noise = scheduler.add_noise(images, t)
    print(f"원본 이미지 shape: {images.shape}")
    print(f"노이즈 추가된 이미지 shape: {noisy_images.shape}")
    print(f"노이즈 shape: {noise.shape}")
    print(f"타임스텝: {t}")