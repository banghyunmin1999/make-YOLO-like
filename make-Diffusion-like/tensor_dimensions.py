# --- 텐서 차원의 의미 완벽 이해하기 ---

def explain_tensor_dimensions():
    """
    (1, 1, 28, 28) 각 숫자의 의미를 명확히 설명
    """
    print("=== 텐서 차원 (1, 1, 28, 28) 완벽 분석 ===\n")
    
    print("🎯 PyTorch 이미지 텐서의 표준 형식:")
    print("(Batch, Channel, Height, Width)")
    print("(배치,  채널,   높이,   너비)")
    print()
    
    print("📊 (1, 1, 28, 28) 분석:")
    print("┌─────────┬─────────┬─────────┬─────────┐")
    print("│ 첫번째  │ 두번째  │ 세번째  │ 네번째  │")
    print("│   1     │   1     │   28    │   28    │")
    print("│ Batch   │Channel  │ Height  │ Width   │")
    print("│ 배치    │ 채널    │ 높이    │ 너비    │")
    print("└─────────┴─────────┴─────────┴─────────┘")
    print()
    
    print("🔍 각 차원의 의미:")
    print("1️⃣ 첫 번째 (1) - Batch Size (배치 크기)")
    print("   - 한 번에 처리할 이미지 개수")
    print("   - 1 = 이미지 1장만 처리")
    print("   - 32 = 이미지 32장을 동시에 처리")
    print()
    
    print("2️⃣ 두 번째 (1) - Channel (채널 수)")
    print("   - 이미지의 색상 정보")
    print("   - 1 = 흑백 이미지 (Grayscale)")
    print("   - 3 = 컬러 이미지 (RGB)")
    print()
    
    print("3️⃣ 세 번째 (28) - Height (높이)")
    print("   - 이미지의 세로 픽셀 수")
    print("   - 28 = 세로로 28개 픽셀")
    print()
    
    print("4️⃣ 네 번째 (28) - Width (너비)")
    print("   - 이미지의 가로 픽셀 수")
    print("   - 28 = 가로로 28개 픽셀")

def visual_examples():
    """
    시각적 예시로 이해하기
    """
    print("\n=== 시각적 예시 ===\n")
    
    print("📱 (1, 1, 28, 28) = MNIST 손글씨 1장")
    print("┌─────────────────────────────┐")
    print("│  ■□□■■■□□■■■□□■■■  │ ← 28픽셀")
    print("│  ■□□■□□■□□■□□■□□  │")
    print("│  ■□□■■■□□■■■□□■■  │")
    print("│  ■□□■□□■□□■□□■□■  │")
    print("│  ■■■■■■□□■■■□□■■  │")
    print("│  ...                     │")
    print("│  (총 28줄)                │")
    print("└─────────────────────────────┘")
    print("   ↑")
    print("  28픽셀")
    print()
    
    print("🎨 다른 예시들:")
    print("(1, 3, 224, 224) = 컬러 사진 1장 (ImageNet 표준)")
    print("  - 배치: 1장")
    print("  - 채널: 3개 (빨강, 초록, 파랑)")
    print("  - 크기: 224×224 픽셀")
    print()
    
    print("(32, 1, 28, 28) = MNIST 손글씨 32장 (미니배치)")
    print("  - 배치: 32장 동시 처리")
    print("  - 채널: 1개 (흑백)")
    print("  - 크기: 28×28 픽셀")

def dimension_changes():
    """
    레이어를 통과하면서 차원이 어떻게 변하는지
    """
    print("\n=== 레이어 통과 시 차원 변화 ===\n")
    
    print("🔄 U-Net에서의 차원 변화:")
    print()
    print("입력:")
    print("(1, 1, 28, 28)")
    print("↓ Conv2d(1, 64, kernel_size=4, stride=2, padding=1)")
    print("(1, 64, 14, 14)")
    print("  - 배치: 1 (그대로)")
    print("  - 채널: 1 → 64 (증가!)")
    print("  - 높이: 28 → 14 (절반)")
    print("  - 너비: 28 → 14 (절반)")
    print()
    
    print("↓ Conv2d(64, 128, kernel_size=4, stride=2, padding=1)")
    print("(1, 128, 7, 7)")
    print("  - 배치: 1 (그대로)")
    print("  - 채널: 64 → 128 (증가!)")
    print("  - 높이: 14 → 7 (절반)")
    print("  - 너비: 14 → 7 (절반)")
    print()
    
    print("↓ 스킵 커넥션: torch.cat([x_m, x_d2], dim=1)")
    print("(1, 256+128, 7, 7) = (1, 384, 7, 7)")
    print("  - 배치: 1 (그대로)")
    print("  - 채널: 256 + 128 = 384 (합쳐짐!)")
    print("  - 높이: 7 (그대로)")
    print("  - 너비: 7 (그대로)")

def memory_calculation():
    """
    메모리 사용량 계산하기
    """
    print("\n=== 메모리 사용량 계산 ===\n")
    
    print("💾 (1, 1, 28, 28) 텐서의 메모리:")
    print("1 × 1 × 28 × 28 = 784개 숫자")
    print("각 숫자가 4바이트(float32)라면:")
    print("784 × 4 = 3,136 바이트 = 약 3KB")
    print()
    
    print("💾 (1, 64, 14, 14) 텐서의 메모리:")
    print("1 × 64 × 14 × 14 = 12,544개 숫자")
    print("12,544 × 4 = 50,176 바이트 = 약 50KB")
    print()
    
    print("💾 (32, 3, 224, 224) 텐서의 메모리:")
    print("32 × 3 × 224 × 224 = 4,816,896개 숫자")
    print("4,816,896 × 4 = 19,267,584 바이트 = 약 19MB")
    print("→ 이래서 GPU 메모리가 중요해요!")

def indexing_examples():
    """
    텐서 인덱싱 예시
    """
    print("\n=== 텐서 인덱싱 예시 ===\n")
    
    print("📋 (1, 1, 28, 28) 텐서에서 데이터 접근:")
    print()
    print("tensor[0, 0, 0, 0]")
    print("  - 첫 번째 이미지의")
    print("  - 첫 번째 채널의")
    print("  - 첫 번째 행의")
    print("  - 첫 번째 열 픽셀값")
    print()
    
    print("tensor[0, 0, :, :]")
    print("  - 첫 번째 이미지의")
    print("  - 첫 번째 채널의")
    print("  - 모든 행과 열 (전체 이미지)")
    print()
    
    print("tensor[0, :, 14, 14]")
    print("  - 첫 번째 이미지의")
    print("  - 모든 채널의")
    print("  - 14행 14열 위치의 값들")

def common_mistakes():
    """
    자주 하는 실수들
    """
    print("\n=== 자주 하는 실수들 ===\n")
    
    print("❌ 실수 1: 차원 순서 헷갈리기")
    print("잘못: (Height, Width, Channel, Batch)")
    print("올바름: (Batch, Channel, Height, Width)")
    print()
    
    print("❌ 실수 2: 배치 차원 빼먹기")
    print("잘못: (1, 28, 28) - 배치 차원 없음")
    print("올바름: (1, 1, 28, 28) - 배치 차원 포함")
    print()
    
    print("❌ 실수 3: 채널 차원 혼동")
    print("흑백: (Batch, 1, H, W)")
    print("컬러: (Batch, 3, H, W)")
    print("특징맵: (Batch, 64, H, W)")
    print()
    
    print("✅ 기억하는 법:")
    print("'배채높너' - 배치, 채널, 높이, 너비")
    print("또는 'BCHW' - Batch, Channel, Height, Width")

if __name__ == "__main__":
    explain_tensor_dimensions()
    visual_examples()
    dimension_changes()
    memory_calculation()
    indexing_examples()
    common_mistakes()