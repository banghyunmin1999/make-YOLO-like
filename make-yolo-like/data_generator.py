# --- 필요한 라이브러리 임포트 ---
import torch  # 파이토치 기본 라이브러리
import numpy as np  # 수치 계산, 배열 관리를 위한 라이브러리
from PIL import Image, ImageDraw  # 이미지 생성 및 그리기를 위한 Pillow 라이브러리

# --- 데이터 생성 함수 정의 ---
def generate_data(num_samples, img_size):
    """
    사각형이 그려진 이미지와 좌표 라벨을 생성합니다.
    Args:
        num_samples (int): 생성할 샘플(이미지)의 개수
        img_size (int): 이미지의 높이 및 너비 (정사각형 가정)
    Returns:
        (torch.Tensor, torch.Tensor): 이미지 텐서와 라벨 텐서
    """
    # 생성된 이미지와 라벨을 저장할 빈 리스트 초기화
    images = []
    labels = []
    box_size = 20  # 모든 이미지에 그려질 사각형의 크기 (고정)

    # 지정된 샘플 개수만큼 반복
    for _ in range(num_samples):
        # 1. 검은색 배경의 흑백('L' 모드) 이미지 생성
        img = Image.new('L', (img_size, img_size), 0)
        # 이미지에 그림을 그릴 수 있도록 Draw 객체 생성
        draw = ImageDraw.Draw(img)

        # 2. 사각형이 이미지 경계를 넘어가지 않도록 무작위 위치 계산
        # 좌측 상단(left, top) 좌표를 무작위로 선택
        left = np.random.randint(0, img_size - box_size)
        top = np.random.randint(0, img_size - box_size)
        # 우측 하단(right, bottom) 좌표 계산
        right = left + box_size
        bottom = top + box_size

        # 3. 계산된 위치에 흰색(255) 사각형 그리기
        draw.rectangle((left, top, right, bottom), fill=255)

        # 4. YOLO 형식에 맞춰 정답(label) 계산 및 정규화 (0~1 사이 값으로 변환)
        # (중심 x좌표) / (이미지 너비)
        x_center = (left + right) / 2 / img_size
        # (중심 y좌표) / (이미지 높이)
        y_center = (top + bottom) / 2 / img_size
        # (상자 너비) / (이미지 너비)
        width = box_size / img_size
        # (상자 높이) / (이미지 높이)
        height = box_size / img_size
        
        # 5. 생성된 이미지와 라벨을 리스트에 추가
        # 이미지는 0~255 값을 0~1 사이로 정규화하여 float32 타입의 numpy 배열로 변환
        images.append(np.array(img, dtype=np.float32) / 255.0)
        # 라벨은 리스트 형태 그대로 추가
        labels.append([x_center, y_center, width, height])

    # 파이토치 모델이 입력으로 받을 수 있도록 리스트를 텐서로 변환
    # 이미지: [샘플 수, 높이, 너비] -> [샘플 수, 채널=1, 높이, 너비] 형태로 변환 (unsqueeze(1) 사용)
    images_tensor = torch.tensor(np.array(images)).unsqueeze(1)
    # 라벨: 리스트를 float32 타입의 텐서로 변환
    labels_tensor = torch.tensor(labels, dtype=torch.float32)

    return images_tensor, labels_tensor

# --- 함수 실행 및 결과 확인 (직접 실행할 때만) ---
if __name__ == "__main__":
    # 1000개의 학습 데이터와 라벨 생성 (이미지 크기는 100x100)
    train_images, train_labels = generate_data(1000, 100)
    # 생성된 데이터의 모양(shape)을 출력하여 확인
    print("이미지 텐서 모양:", train_images.shape)
    print("라벨 텐서 모양:", train_labels.shape)