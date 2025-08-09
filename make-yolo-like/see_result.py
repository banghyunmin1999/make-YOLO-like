# --- 필요한 라이브러리 임포트 ---
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from data_generator import generate_data

def denormalize_box(box, img_size):
    """
    정규화된 좌표를 실제 픽셀 좌표로 변환하는 함수
    Args:
        box: [x_center, y_center, width, height] (0~1 사이 값)
        img_size: 이미지 크기
    Returns:
        (x, y, width, height): 픽셀 단위 좌표
    """
    x_center, y_center, w, h = box
    # 픽셀 단위로 변환
    x = (x_center - w / 2) * img_size
    y = (y_center - h / 2) * img_size
    width = w * img_size
    height = h * img_size
    return x, y, width, height

def visualize_prediction(model, img_size=100, num_samples=1):
    """
    학습된 모델의 예측 결과를 시각화하는 함수
    Args:
        model: 학습된 모델
        img_size: 이미지 크기
        num_samples: 시각화할 샘플 개수
    """
    print("테스트 결과 시각화 중...")
    
    # --- 테스트 데이터 준비 ---
    test_img_tensor, test_label_tensor = generate_data(num_samples, img_size)
    
    # --- 모델로 예측 수행 ---
    model.eval()
    with torch.no_grad():
        predicted_labels = model(test_img_tensor)
    
    # 각 샘플에 대해 시각화
    for i in range(num_samples):
        # 텐서를 numpy 배열로 변환
        test_img_numpy = test_img_tensor[i].squeeze().numpy()
        test_label = test_label_tensor[i].tolist()
        predicted_label = predicted_labels[i].tolist()
        
        # --- 결과 시각화 ---
        fig, ax = plt.subplots(1, figsize=(8, 8))
        ax.imshow(test_img_numpy, cmap='gray')
        
        # 1. 실제 정답 박스 그리기 (초록색)
        gt_x, gt_y, gt_w, gt_h = denormalize_box(test_label, img_size)
        gt_rect = patches.Rectangle((gt_x, gt_y), gt_w, gt_h, 
                                  linewidth=2, edgecolor='g', facecolor='none', 
                                  label='Ground Truth')
        ax.add_patch(gt_rect)
        
        # 2. 모델이 예측한 박스 그리기 (빨간색)
        pred_x, pred_y, pred_w, pred_h = denormalize_box(predicted_label, img_size)
        pred_rect = patches.Rectangle((pred_x, pred_y), pred_w, pred_h, 
                                    linewidth=2, edgecolor='r', facecolor='none', 
                                    label='Prediction')
        ax.add_patch(pred_rect)
        
        # 제목과 범례 설정
        ax.set_title(f'Test Sample {i+1}')
        ax.legend()
        plt.show()
        
        # 예측된 좌표와 실제 좌표를 숫자로도 비교
        print(f"샘플 {i+1}:")
        print(f"  예측 좌표: {predicted_label}")
        print(f"  실제 좌표: {test_label}")
        print()

def evaluate_model(model, img_size=100, num_samples=100):
    """
    모델의 성능을 평가하는 함수
    Args:
        model: 학습된 모델
        img_size: 이미지 크기
        num_samples: 평가할 샘플 개수
    Returns:
        average_loss: 평균 손실값
    """
    print(f"{num_samples}개 샘플로 모델 성능 평가 중...")
    
    # 테스트 데이터 생성
    test_images, test_labels = generate_data(num_samples, img_size)
    
    # 모델 평가
    model.eval()
    total_loss = 0
    with torch.no_grad():
        predictions = model(test_images)
        # MSE 손실 계산
        mse_loss = torch.nn.MSELoss()
        total_loss = mse_loss(predictions, test_labels).item()
    
    print(f"평균 MSE 손실: {total_loss:.4f}")
    return total_loss

# 직접 실행할 때만 테스트
if __name__ == "__main__":
    from model import SimpleObjectDetector
    
    # 간단한 테스트용 모델 생성 (실제로는 학습된 모델을 사용해야 함)
    test_model = SimpleObjectDetector()
    
    print("주의: 이것은 학습되지 않은 모델의 결과입니다.")
    visualize_prediction(test_model, num_samples=1)
    evaluate_model(test_model, num_samples=10)