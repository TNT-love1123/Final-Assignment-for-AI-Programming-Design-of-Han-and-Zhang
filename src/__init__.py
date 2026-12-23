"""时尚图像服装检测与解析演示系统源码包。"""

from .cleaner import ImageCleaner
from .detector import FashionDetector, COCO_CLASSES, FASHION_LABEL_IDS
from .garment import (
    GarmentParser,
    GarmentResult,
    CLOTHES_CLASSES,
    CLOTHES_NAMES_CN,
    GARMENT_PRIORS,
)
from .segmenter import FashionSegmenter, VOC_CLASSES
from .outfit import analyze, archive_hard_case, export_report, garment_crops
from .visualize import (
    draw_detections,
    overlay_masks,
    overlay_clothes,
    describe_clothes,
    build_composite,
    build_overview_grid,
)

__all__ = [
    "ImageCleaner",
    "FashionDetector",
    "COCO_CLASSES",
    "FASHION_LABEL_IDS",
    "GarmentParser",
    "GarmentResult",
    "CLOTHES_CLASSES",
    "CLOTHES_NAMES_CN",
    "GARMENT_PRIORS",
    "FashionSegmenter",
    "VOC_CLASSES",
    "analyze",
    "export_report",
    "archive_hard_case",
    "garment_crops",
    "draw_detections",
    "overlay_masks",
    "overlay_clothes",
    "describe_clothes",
    "build_composite",
    "build_overview_grid",
]
