import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms

def get_mnist_dataloader(batch_size=128, data_dir="./data"):
    """
    MNIST 데이터셋을 로드하고 DataLoader를 반환합니다.
    Args:
        batch_size: 배치 크기
        data_dir: 데이터 저장 경로
    Returns:
        DataLoader: MNIST 데이터로더
    """
    # 이미지를 -1 ~ 1 범위의 텐서로 변환
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)) 
    ])

    dataset = torchvision.datasets.MNIST(
        root=data_dir, 
        train=True, 
        download=True, 
        transform=transform
    )
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader

# 직접 실행할 때만 테스트
if __name__ == "__main__":
    dataloader = get_mnist_dataloader()
    print(f"데이터로더 생성 완료! 배치 수: {len(dataloader)}")
    
    # 첫 번째 배치 확인
    images, labels = next(iter(dataloader))
    print(f"이미지 shape: {images.shape}")
    print(f"라벨 shape: {labels.shape}")
    print(f"이미지 값 범위: {images.min():.2f} ~ {images.max():.2f}")