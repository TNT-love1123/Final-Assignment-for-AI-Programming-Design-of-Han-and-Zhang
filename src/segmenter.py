# -*- coding: utf-8 -*-
"""基于 DeepLabV3 (ResNet-50) 的服装语义分割（服装解析）模块。

模型权重由 torchvision 提供，在 COCO 上预训练、使用 VOC 21 类标签；
首次运行时自动下载并缓存。对应课程 PPT 第 3 章 3.2 节“服装解析”中的
DeepLabV3 语义分割示例。
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

# VOC 21 类标签（索引与模型输出通道一一对应）
VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

# VOC 数据集中“人”类别编号
PERSON_ID = 15

# ImageNet 标准化参数
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


class FashionSegmenter:
    """封装 DeepLabV3 分割模型，输入 PIL 图像，输出逐像素类别预测图。"""

    def __init__(self, image_size: int = 520, device: str | None = None):
        self.image_size = image_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = deeplabv3_resnet50(weights="COCO_WITH_VOC_LABELS_V1")
        self.model.to(self.device)
        self.model.eval()

        # 与课程 PPT 示例一致：缩放 → 张量化 → 标准化；
        # 这里保留完整画面（不做中心裁剪），避免裁掉服装区域。
        self.transform = Compose(
            [
                Resize(image_size),
                ToTensor(),
                Normalize(mean=_MEAN, std=_STD),
            ]
        )

    @torch.no_grad()
    def segment(self, image: Image.Image) -> np.ndarray:
        """对单张图像执行语义分割。

        参数:
            image: PIL RGB 图像。

        返回:
            与输入缩放后尺寸一致的 ``H x W`` 整数数组，
            每个像素值为 VOC 类别编号。
        """
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        output = self.model(tensor)["out"][0]
        prediction = output.argmax(0).cpu().numpy().astype(np.uint8)
        return prediction
