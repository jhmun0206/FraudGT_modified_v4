"""
TemporalDataset: A minimal base class for temporal datasets.

이 클래스는 원본 FraudGT 코드베이스와의 호환성을 위해 제공되는 **플레이스홀더(placeholder)** 입니다.
현재 Elliptic++ v4 실험에서는 직접 사용되지 않지만,
여러 인코더/로더 모듈에서 `from fraudGT.datasets.temporal_dataset import TemporalDataset`
형태로 임포트하고 `isinstance(dataset, TemporalDataset)` 체크를 수행하므로,
이 파일이 없으면 `ModuleNotFoundError` 가 발생합니다.
"""

from torch_geometric.data import InMemoryDataset


class TemporalDataset(InMemoryDataset):
    """
    Base class for temporal datasets.

    - 시간 축을 가진 그래프 데이터셋을 구분하기 위한 용도의 상위 클래스입니다.
    - 현재 레포에서는 실제로 상속해서 쓰는 구현은 없고,
      타입 체크(isinstance) 용도로만 사용됩니다.
    """

    def __init__(self, root=None, transform=None, pre_transform=None, pre_filter=None):
        super().__init__(root=root, transform=transform,
                         pre_transform=pre_transform, pre_filter=pre_filter)

    def download(self):
        """원본 FraudGT와의 인터페이스 유지를 위한 더미 메서드."""
        pass

    def process(self):
        """원본 FraudGT와의 인터페이스 유지를 위한 더미 메서드."""
        pass


