# -*- coding: utf-8 -*-
"""检测框、分割掩码的可视化与结果拼图工具。"""

from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .garment import BODY_PART_IDS, CLOTHES_NAMES_CN, CLOTHES_PALETTE, GARMENT_IDS
from .segmenter import PERSON_ID, VOC_CLASSES

# 21 类 VOC 标签对应的可视化配色（BGR 顺序，便于 OpenCV 使用）
_PALETTE = np.array(
    [
        (128, 128, 128),  # 0  background 灰
        (255, 0, 0),      # 1  aeroplane 蓝
        (0, 255, 0),      # 2  bicycle 绿
        (255, 255, 0),    # 3  bird 青
        (0, 0, 255),      # 4  boat 红
        (255, 0, 255),    # 5  bottle 紫
        (0, 255, 255),    # 6  bus 黄
        (128, 0, 255),    # 7  car 紫蓝
        (255, 128, 0),    # 8  cat 橙
        (0, 128, 255),    # 9  chair 橙红
        (128, 255, 0),    # 10 cow 黄绿
        (255, 0, 128),    # 11 diningtable 玫红
        (0, 255, 128),    # 12 dog 青绿
        (128, 128, 0),    # 13 horse 橄榄
        (0, 128, 128),    # 14 motorbike 青灰
        (51, 153, 255),   # 15 person 橙蓝（重点高亮）
        (255, 204, 153),  # 16 pottedplant 浅橙
        (153, 255, 204),  # 17 sheep 浅绿
        (204, 153, 255),  # 18 sofa 浅紫
        (153, 204, 255),  # 19 train 浅蓝
        (255, 153, 204),  # 20 tvmonitor 粉
    ],
    dtype=np.uint8,
)

# 跨平台中文字体候选路径（Windows / Linux / macOS）
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
]

_font_cache: dict[int, ImageFont.FreeTypeFont] = {}


def _load_font(size: int) -> ImageFont.FreeTypeFont | None:
    """按尺寸缓存加载字体；找不到中文字体时返回 None。"""
    if size in _font_cache:
        return _font_cache[size]
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                _font_cache[size] = font
                return font
            except OSError:
                continue
    _font_cache[size] = None  # type: ignore[assignment]
    return None


def _text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    if font is None:
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def put_text(
    image_bgr: np.ndarray,
    text: str,
    origin: tuple[int, int],
    size: int = 20,
    color: tuple[int, int, int] = (255, 255, 255),
    bg_color: tuple[int, int, int] | None = (0, 0, 0),
) -> np.ndarray:
    """在图像上绘制文字（支持中文），可选背景色条以保证可读性。

    参数:
        image_bgr: OpenCV BGR 图像。
        text: 待绘制文字。
        origin: 文字左上角坐标 ``(x, y)``。
        size: 字体大小。
        color: 文字颜色（BGR）。
        bg_color: 文字背景条颜色；传 None 则不绘制背景。
    """
    pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _load_font(size)
    tw, th = _text_size(draw, text, font)

    x, y = origin
    if bg_color is not None:
        draw.rectangle(
            [x - 4, y - 3, x + tw + 4, y + th + 4],
            fill=bg_color[::-1],
        )
    if font is None:
        # 无中文字体时回退到 OpenCV 默认字体（英文/数字可正常显示）
        cv2.putText(
            image_bgr, text, (x, y + th),
            cv2.FONT_HERSHEY_SIMPLEX, size / 24, color, 1, cv2.LINE_AA,
        )
        return image_bgr
    draw.text((x, y), text, font=font, fill=color[::-1])
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_detections(image_rgb: np.ndarray, detections: list[dict]) -> np.ndarray:
    """在图像上绘制检测框与类别置信度标签。

    参数:
        image_rgb: ``H x W x 3`` RGB uint8 图像。
        detections: :meth:`FashionDetector.detect` 返回的检测列表。

    返回:
        绘制后的 RGB 图像（拷贝，不修改原图）。
    """
    canvas = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        label = det["label"]
        score = det["score"]
        text = f"{label} {score:.2f}"
        # 服装框用橙色（garment 模块内指定），人物/配件框用绿色
        color = tuple(int(c) for c in det.get("color", (0, 255, 0)))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        canvas = put_text(
            canvas, text, (x1, max(y1 - 26, 2)),
            size=16, color=(0, 0, 0), bg_color=color,
        )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def overlay_clothes(
    image_rgb: np.ndarray,
    label_map: np.ndarray,
    alpha_garment: float = 0.5,
    alpha_body: float = 0.18,
) -> np.ndarray:
    """将人体解析结果按类别配色叠加到原图上。

    服装类（上装/裤子/裙子/连衣裙/鞋/包等）高不透明度，
    头发/面部/四肢等人体部位低不透明度，避免整体糊成一片。

    参数:
        image_rgb: 原始 RGB 图像。
        label_map: ``H x W`` 的 18 类人体解析标签图（尺寸可不同，会自动缩放）。
        alpha_garment: 服装类掩码透明度。
        alpha_body: 人体部位掩码透明度。

    返回:
        叠加后的 RGB 图像。
    """
    h, w = image_rgb.shape[:2]
    mask = cv2.resize(label_map, (w, h), interpolation=cv2.INTER_NEAREST)

    color_map = CLOTHES_PALETTE[mask]  # H x W x 3 RGB
    overlay = image_rgb.astype(np.float32).copy()

    garment = np.isin(mask, list(GARMENT_IDS))
    body = np.isin(mask, list(BODY_PART_IDS))

    overlay[garment] = (
        alpha_garment * color_map[garment] + (1 - alpha_garment) * overlay[garment]
    )
    overlay[body] = (
        alpha_body * color_map[body] + (1 - alpha_body) * overlay[body]
    )

    out = overlay.astype(np.uint8)
    # 服装轮廓描边，便于观察解析精度
    for class_id in GARMENT_IDS:
        cls_mask = (mask == class_id).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            cls_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            cv2.drawContours(
                out, [c for c in contours if cv2.contourArea(c) > 300], -1,
                tuple(int(v) for v in CLOTHES_PALETTE[class_id]), 2,
            )
    return out


def describe_clothes(label_map: np.ndarray, image_rgb: np.ndarray) -> str:
    """概括解析结果：每类服装占画面比例与颜色，用于界面/终端输出。"""
    h, w = label_map.shape
    total = h * w
    parts: list[str] = []
    for class_id in sorted(GARMENT_IDS):
        ratio = float((label_map == class_id).mean())
        if ratio < 0.004:
            continue
        parts.append(f"{CLOTHES_NAMES_CN[class_id]}{ratio * 100:.1f}%")
    return "、".join(parts)


def overlay_masks(
    image_rgb: np.ndarray,
    pred_mask: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """将语义分割掩码按类别配色叠加到原图上。

    参数:
        image_rgb: 原始 RGB 图像。
        pred_mask: ``H x W`` 类别编号数组（尺寸可与原图不同，会自动缩放）。
        alpha: 掩码透明度，0 为完全透明，1 为完全覆盖。

    返回:
        叠加后的 RGB 图像。
    """
    h, w = image_rgb.shape[:2]
    mask_resized = cv2.resize(
        pred_mask, (w, h), interpolation=cv2.INTER_NEAREST
    )

    color_map = _PALETTE[mask_resized]  # H x W x 3 BGR
    overlay = image_rgb.copy()

    # 背景类不叠加颜色，保留原始画面
    fg = mask_resized != 0
    overlay[fg] = (
        alpha * color_map[fg][:, ::-1] + (1 - alpha) * overlay[fg]
    ).astype(np.uint8)

    # 人物轮廓用更明显的边框描边，突出服装穿着主体
    person_mask = (mask_resized == PERSON_ID).astype(np.uint8) * 255
    contours, _ = cv2.findContours(
        person_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, (51, 153, 255), 2)
    return overlay


def build_composite(
    original: np.ndarray,
    detection_img: np.ndarray,
    segmentation_img: np.ndarray,
    titles: tuple[str, str, str] = ("原图", "目标检测", "服装解析"),
) -> np.ndarray:
    """将原图、检测结果、解析结果拼成横向三联图。"""
    h, w = original.shape[:2]
    panels = []
    for img, title in zip((original, detection_img, segmentation_img), titles):
        panel = cv2.resize(img, (w, int(h * w / w)))
        panel_bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
        panel_bgr = put_text(
            panel_bgr, title, (10, 8), size=22,
            color=(255, 255, 255), bg_color=(0, 0, 0),
        )
        panels.append(cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB))
    return np.hstack(panels)


def build_overview_grid(
    images: list[np.ndarray],
    titles: list[str],
    cols: int = 2,
    cell_width: int = 480,
) -> np.ndarray:
    """将多张结果图拼成网格总览图，便于在论文与答辩 PPT 中集中展示。"""
    rows = int(np.ceil(len(images) / cols))
    panels = []
    for img, title in zip(images, titles):
        h, w = img.shape[:2]
        cell_h = int(h * cell_width / w)
        panel = cv2.resize(img, (cell_width, cell_h))
        panel_bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
        panel_bgr = put_text(
            panel_bgr, title, (10, 8), size=20,
            color=(255, 255, 255), bg_color=(0, 0, 0),
        )
        panels.append(cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB))

    # 补齐空白格（白色底板，避免黑底占位）
    while len(panels) < rows * cols:
        blank = np.zeros_like(panels[0])
        blank[:] = 255
        panels.append(blank)

    grid_rows = []
    for r in range(rows):
        row_panels = panels[r * cols:(r + 1) * cols]
        # 同一行统一为最大高度，避免宽高比不一致导致拼接失败
        row_h = max(p.shape[0] for p in row_panels)
        row_panels = [
            cv2.resize(p, (cell_width, row_h)) for p in row_panels
        ]
        grid_rows.append(np.hstack(row_panels))
    return np.vstack(grid_rows)
