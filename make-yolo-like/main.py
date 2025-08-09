# --- 메인 실행 파일 ---
from train import train_model
from see_result import visualize_prediction, evaluate_model

if __name__ == "__main__":
    print("=== YOLO-like 객체 탐지 모델 학습 및 평가 ===\n")
    
    # 1. 모델 학습
    print("1. 모델 학습 시작...")
    trained_model = train_model(
        num_samples=1000,  # 데이터 개수
        img_size=100,      # 이미지 크기
        num_epochs=20,     # 학습 에포크
        batch_size=32,     # 배치 크기
        lr=0.001          # 학습률
    )
    
    # 2. 모델 성능 평가
    print("\n2. 모델 성능 평가...")
    evaluate_model(trained_model, img_size=100, num_samples=100)
    
    # 3. 결과 시각화
    print("\n3. 예측 결과 시각화...")
    visualize_prediction(trained_model, img_size=100, num_samples=3)
    
    print("\n=== 모든 과정이 완료되었습니다! ===")