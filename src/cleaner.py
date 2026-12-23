# -*- coding: utf-8 -*-
"""演示图片的数据清洗模块。

在进入检测与分割之前，对输入图片执行统一的清洗与校验：

1. 强制解码打开图片，损坏或无法解码的图片予以剔除；
2. 统一转换为三通道 RGB，记录原始色彩模式，色彩模式异常的样本予以剔除；
3. 按文件字节 MD5 哈希去除内容重复的图片；
4. 统计分辨率、通道数与平均亮度，写入清洗报告（CSV）便于核查；
5. 等比缩放至长边不超过 ``max_long_side`` 像素，控制推理体积。

清洗报告字段：文件名、原始模式、宽度、高度、通道数、平均亮度、MD5、
是否保留、剔除原因。
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


class ImageCleaner:
    """对一批图片执行解码校验、格式统一、去重、统计与缩放。"""

    def __init__(self, max_long_side: int = 640):
        self.max_long_side = max_long_side

    def _decode(self, path: Path) -> tuple[Image.Image, str]:
        """强制解码图片，返回 PIL 图像与原始模式；失败时抛出异常。"""
        with Image.open(path) as img:
            img.load()  # 强制解码，损坏文件在此处报错
            mode = img.mode
            rgb = img.convert("RGB")
        return rgb, mode

    def _resize(self, rgb: np.ndarray) -> np.ndarray:
        """等比缩放至长边不超过 max_long_side，原图未超限时保持不变。"""
        h, w = rgb.shape[:2]
        long_side = max(h, w)
        if long_side <= self.max_long_side:
            return rgb
        scale = self.max_long_side / long_side
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def clean(self, image_paths: list[Path]) -> list[dict]:
        """清洗一批图片，返回每条记录的统计结果与清洗后数组。

        每条记录包含:
            - ``name``: 文件名；
            - ``path``: 原图片路径；
            - ``mode``: 原始色彩模式；
            - ``width`` / ``height``: 缩放后分辨率；
            - ``channels``: 通道数（固定 3）；
            - ``mean_brightness``: 平均亮度（0—255）；
            - ``md5``: 文件字节 MD5；
            - ``kept``: 是否保留；
            - ``reason``: 剔除原因（保留时为空）；
            - ``image_rgb``: 清洗缩放后的 RGB 数组（仅保留样本有效）。
        """
        records: list[dict] = []
        seen_md5: set[str] = set()

        for path in image_paths:
            record: dict = {
                "name": path.name,
                "path": str(path),
                "mode": "",
                "width": 0,
                "height": 0,
                "channels": 3,
                "mean_brightness": 0.0,
                "md5": "",
                "kept": False,
                "reason": "",
                "image_rgb": None,
            }
            try:
                # 1. 读取原始字节并计算 MD5
                raw = path.read_bytes()
                record["md5"] = hashlib.md5(raw).hexdigest()

                # 2. 强制解码 + 统一三通道 RGB
                pil_rgb, mode = self._decode(path)
                record["mode"] = mode

                # 3. MD5 去重：同批内内容重复的图片剔除
                if record["md5"] in seen_md5:
                    record["reason"] = "内容重复（MD5 重复）"
                    records.append(record)
                    continue
                seen_md5.add(record["md5"])

                rgb = np.asarray(pil_rgb, dtype=np.uint8)

                # 4. 统计平均亮度
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                record["mean_brightness"] = round(float(gray.mean()), 2)

                # 5. 等比缩放，控制推理体积，并记录缩放后分辨率
                resized = self._resize(rgb)
                rh, rw = resized.shape[:2]
                record["width"], record["height"] = rw, rh
                record["image_rgb"] = resized
                record["kept"] = True
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                record["reason"] = f"解码失败或文件损坏: {type(exc).__name__}"
            records.append(record)

        return records

    def save_report(self, records: list[dict], csv_path: Path) -> None:
        """将清洗统计结果写入 CSV 清洗报告。"""
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "文件名", "原始模式", "宽度", "高度", "通道数",
            "平均亮度", "MD5", "是否保留", "剔除原因",
        ]
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            for r in records:
                writer.writerow([
                    r["name"], r["mode"], r["width"], r["height"],
                    r["channels"], r["mean_brightness"], r["md5"],
                    "是" if r["kept"] else "否", r["reason"],
                ])

    @staticmethod
    def summarize(records: list[dict]) -> tuple[int, int]:
        """返回 (保留数量, 剔除数量)。"""
        kept = sum(1 for r in records if r["kept"])
        return kept, len(records) - kept
