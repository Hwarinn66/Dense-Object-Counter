from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """xyxy pixel coordinates, half-open bounds, in the supplied image space."""
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0
    tile_id: int = -1
    seam_clipped: bool = False

    def to_dict(self):
        return asdict(self)


class BaseDetector(ABC):
    name = "base"
    supports_tiling = True
    group_count = 1  # valid class_id: 0 .. group_count-1 (kelompok hasil, bukan class model)

    @abstractmethod
    def detect(self, image: np.ndarray) -> list[Detection]:
        """One image -> instances. No camera, ROI, disk I/O, or counting state.

        Both adapters return the same structure. The counter assigns final IDs
        and renders annotated_image only AFTER global duplicate suppression.
        A future segmentation adapter can add masks without changing camera/API.
        """
