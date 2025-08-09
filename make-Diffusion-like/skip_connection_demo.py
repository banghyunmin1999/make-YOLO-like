# --- 스킵 커넥션 이해를 위한 데모 ---
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

def visualize_skip_connection():
    """
    스킵 커넥션의 동작 원리를 시각적으로 보여주는 함수
    """
    print("=== 스킵 커넥션(Skip Connection) 이해하기 ===\n")
    
    # 간단한 예시 데이터
    batch_size = 1
    channels = 1
    height, width = 28, 28
    
    # 입력 이미지 (28x28)
    input_image = torch.randn(batch_size, channels, height, width)
    print(f"1. 입력 이미지: {input_image.shape}")
    
    # === 인코더 (다운샘플링) ===
    # 첫 번째 다운샘플링: 28x28 -> 14x14
    down1 = nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1)
    x_d1 = torch.relu(down1(input_image))
    print(f"2. 첫 번째 다운샘플링 (x_d1): {x_d1.shape}")
    
    # 두 번째 다운샘플링: 14x14 -> 7x7
    down2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
    x_d2 = torch.relu(down2(x_d1))
    print(f"3. 두 번째 다운샘플링 (x_d2): {x_d2.shape}")
    
    # 중간층: 7x7 유지
    middle = nn.Conv2d(128, 256, kernel_size=3, padding=1)
    x_m = torch.relu(middle(x_d2))
    print(f"4. 중간층 (x_m): {x_m.shape}")
    
    # === 디코더 (업샘플링) ===
    print("\n--- 여기서 스킵 커넥션이 시작됩니다! ---")
    
    # 첫 번째 업샘플링에서 스킵 커넥션 사용
    print(f"5. x_m (중간층 출력): {x_m.shape}")
    print(f"   x_d2 (인코더에서 저장된 값): {x_d2.shape}")
    
    # 스킵 커넥션: x_m과 x_d2를 채널 방향으로 합치기
    skip_input1 = torch.cat([x_m, x_d2], dim=1)  # dim=1은 채널 차원
    print(f"6. 스킵 커넥션 결과: {skip_input1.shape}")
    print(f"   -> 채널이 {x_m.shape[1]} + {x_d2.shape[1]} = {skip_input1.shape[1]}개로 증가!")
    
    # 업샘플링: 7x7 -> 14x14
    up1 = nn.ConvTranspose2d(256 + 128, 128, kernel_size=4, stride=2, padding=1)
    x_u1 = torch.relu(up1(skip_input1))
    print(f"7. 첫 번째 업샘플링 (x_u1): {x_u1.shape}")
    
    # 두 번째 업샘플링에서도 스킵 커넥션 사용
    print(f"\n8. x_u1 (첫 번째 업샘플링 출력): {x_u1.shape}")
    print(f"   x_d1 (인코더에서 저장된 값): {x_d1.shape}")
    
    # 스킵 커넥션: x_u1과 x_d1을 합치기
    skip_input2 = torch.cat([x_u1, x_d1], dim=1)
    print(f"9. 스킵 커넥션 결과: {skip_input2.shape}")
    print(f"   -> 채널이 {x_u1.shape[1]} + {x_d1.shape[1]} = {skip_input2.shape[1]}개로 증가!")
    
    # 최종 업샘플링: 14x14 -> 28x28
    up2 = nn.ConvTranspose2d(128 + 64, 64, kernel_size=4, stride=2, padding=1)
    x_u2 = torch.relu(up2(skip_input2))
    print(f"10. 두 번째 업샘플링 (x_u2): {x_u2.shape}")
    
    # 최종 출력
    out = nn.Conv2d(64, 1, kernel_size=1)
    final_output = out(x_u2)
    print(f"11. 최종 출력: {final_output.shape}")
    
    print("\n=== 스킵 커넥션의 핵심 아이디어 ===")
    print("1. 인코더에서 압축하면서 '세부 정보'가 손실됨")
    print("2. 디코더에서 복원할 때 '세부 정보'가 필요함")
    print("3. 스킵 커넥션으로 인코더의 '세부 정보'를 디코더에 직접 전달!")
    print("4. 결과: 더 선명하고 정확한 이미지 복원 가능")

def compare_with_without_skip():
    """
    스킵 커넥션이 있을 때와 없을 때의 차이를 보여주는 함수
    """
    print("\n=== 스킵 커넥션 유무 비교 ===")
    
    # 스킵 커넥션 없는 일반적인 오토인코더
    class SimpleAutoEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            # 인코더
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 64, 4, 2, 1),   # 28->14
                nn.ReLU(),
                nn.Conv2d(64, 128, 4, 2, 1), # 14->7
                nn.ReLU(),
                nn.Conv2d(128, 256, 3, 1, 1), # 7->7
                nn.ReLU()
            )
            # 디코더 (스킵 커넥션 없음)
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(256, 128, 4, 2, 1), # 7->14
                nn.ReLU(),
                nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 14->28
                nn.ReLU(),
                nn.Conv2d(64, 1, 1)
            )
        
        def forward(self, x):
            encoded = self.encoder(x)
            decoded = self.decoder(encoded)
            return decoded
    
    # 스킵 커넥션 있는 U-Net (위에서 구현한 것)
    class UNetWithSkip(nn.Module):
        def __init__(self):
            super().__init__()
            self.down1 = nn.Conv2d(1, 64, 4, 2, 1)
            self.down2 = nn.Conv2d(64, 128, 4, 2, 1)
            self.middle = nn.Conv2d(128, 256, 3, 1, 1)
            self.up1 = nn.ConvTranspose2d(256 + 128, 128, 4, 2, 1)  # +128은 스킵 커넥션
            self.up2 = nn.ConvTranspose2d(128 + 64, 64, 4, 2, 1)    # +64는 스킵 커넥션
            self.out = nn.Conv2d(64, 1, 1)
            self.relu = nn.ReLU()
        
        def forward(self, x):
            # 인코더 (세부 정보 저장)
            x_d1 = self.relu(self.down1(x))      # 저장!
            x_d2 = self.relu(self.down2(x_d1))   # 저장!
            x_m = self.relu(self.middle(x_d2))
            
            # 디코더 (저장된 세부 정보 활용)
            x_u1 = self.relu(self.up1(torch.cat([x_m, x_d2], dim=1)))    # 세부 정보 활용!
            x_u2 = self.relu(self.up2(torch.cat([x_u1, x_d1], dim=1)))   # 세부 정보 활용!
            return self.out(x_u2)
    
    print("1. 일반 오토인코더: 인코더 -> 디코더 (세부 정보 손실)")
    print("2. U-Net: 인코더 -> 디코더 + 스킵 커넥션 (세부 정보 보존)")
    print("\n결과:")
    print("- 일반 오토인코더: 흐릿하고 디테일이 부족한 복원")
    print("- U-Net: 선명하고 디테일이 살아있는 복원")

def why_skip_connection_works():
    """
    스킵 커넥션이 왜 효과적인지 설명하는 함수
    """
    print("\n=== 스킵 커넥션이 효과적인 이유 ===")
    
    print("🔍 문제 상황:")
    print("1. 인코더에서 이미지를 압축하면 '세부 정보'가 사라짐")
    print("   - 28x28 -> 14x14 -> 7x7 (해상도 감소)")
    print("   - 작은 디테일, 경계선, 텍스처 등이 손실")
    
    print("\n💡 스킵 커넥션의 해결책:")
    print("1. 인코더의 중간 결과를 '저장'해둠")
    print("2. 디코더에서 복원할 때 저장된 정보를 '추가'로 활용")
    print("3. 결과: 손실된 세부 정보를 보완!")
    
    print("\n🎯 구체적인 동작:")
    print("- x_d1 (14x14): 중간 해상도의 특징 저장")
    print("- x_d2 (7x7): 낮은 해상도의 특징 저장")
    print("- 업샘플링할 때 이 정보들을 다시 활용")
    
    print("\n📈 효과:")
    print("1. 더 정확한 이미지 복원")
    print("2. 그래디언트 소실 문제 완화")
    print("3. 학습 안정성 향상")
    
    print("\n🏗️ 건축 비유:")
    print("- 일반 방법: 건물을 완전히 부수고 다시 짓기")
    print("- 스킵 커넥션: 기존 구조물 일부를 보존하면서 재건축")
    print("  -> 더 안정적이고 원래 모습에 가까운 복원!")

if __name__ == "__main__":
    visualize_skip_connection()
    compare_with_without_skip()
    why_skip_connection_works()