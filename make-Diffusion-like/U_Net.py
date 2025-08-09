import torch
import torch.nn as nn

class SimpleUNet(nn.Module):
    """
    Diffusion 모델을 위한 간단한 U-Net 구조
    """
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()

        # --- 인코더 (이미지 압축) ---
        self.down1 = nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1) # 28x28 -> 14x14
        self.down2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1) # 14x14 -> 7x7
        
        # --- 중간 ---
        self.middle = nn.Conv2d(128, 256, kernel_size=3, padding=1)

        # --- 디코더 (이미지 복원) ---
        # ConvTranspose2d: 이미지 크기를 키우는 레이어
        self.up1 = nn.ConvTranspose2d(256 + 128, 128, kernel_size=4, stride=2, padding=1)
        self.up2 = nn.ConvTranspose2d(128 + 64, 64, kernel_size=4, stride=2, padding=1)
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)
        
        self.relu = nn.ReLU()

    def forward(self, x):
        # x_d1, x_d2는 스킵 커넥션(Skip Connection)을 위해 저장
        x_d1 = self.relu(self.down1(x))
        x_d2 = self.relu(self.down2(x_d1))
        
        x_m = self.relu(self.middle(x_d2))

        # 스킵 커넥션: 디코더의 입력에 인코더의 출력을 합쳐줌 (디테일 보존)
        x_u1 = self.relu(self.up1(torch.cat([x_m, x_d2], dim=1)))
        x_u2 = self.relu(self.up2(torch.cat([x_u1, x_d1], dim=1)))

        return self.out(x_u2)

# 직접 실행할 때만 테스트
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleUNet().to(device)
    
    print("U-Net 모델 구조:")
    print(model)
    
    # 테스트 입력으로 모델 동작 확인
    test_input = torch.randn(1, 1, 28, 28).to(device)
    output = model(test_input)
    print(f"\n입력 shape: {test_input.shape}")
    print(f"출력 shape: {output.shape}")