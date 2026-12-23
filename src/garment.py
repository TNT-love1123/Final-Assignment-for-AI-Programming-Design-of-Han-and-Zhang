# -*- coding: utf-8 -*-
"""基于 SegFormer (B2) 人体服装解析的服装检测模块。

原版系统用 Faster R-CNN (COCO) 做目标检测、用 DeepLabV3 (VOC 21 类) 做分割，
这两个数据集的类别里**没有“衣服/裤子/裙子”**这类服装标签：
COCO 只包含 person / backpack / handbag / tie / suitcase 等，
VOC 只有 person 一个人体类别。所以无论阈值调到多低，都不可能出现“上装”
“裤子”“连衣裙”这样的服装框。

本模块使用在人体解析数据上微调的 ``mattmdjaga/segformer_b2_clothes``
（18 类：背景/帽子/头发/墨镜/上装/半身裙/裤子/连衣裙/腰带/鞋/面部/腿/臂/包/围巾）。

为了提升准确率，解析不是整图一次做完，而是：
1. 先用 Faster R-CNN 检测到的人体框把每个人单独裁剪出来（“按人解析”），
   人体在输入中的占比变大，小目标和多人场景的解析精度明显提高；
2. 每类服装按人体框内的**相对高度**与**相对面积**做先验过滤
   （帽子只可能在上部、鞋子只可能在下部，碎块面积过小直接丢弃）；
3. 同类服装的碎块按“包含率”合并，再处理连衣裙与上装/半身裙的类别冲突；
4. 颜色用掩码内像素的**色调直方图主峰**估计，避免褶皱阴影把紫色判成棕色。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# 18 类人体解析标签（索引与模型输出通道一一对应）
CLOTHES_CLASSES = [
    "Background", "Hat", "Hair", "Sunglasses", "Upper-clothes", "Skirt",
    "Pants", "Dress", "Belt", "Left-shoe", "Right-shoe", "Face",
    "Left-leg", "Right-leg", "Left-arm", "Right-arm", "Bag", "Scarf",
]

CLOTHES_NAMES_CN = [
    "背景", "帽子", "头发", "墨镜", "上装", "半身裙", "裤子", "连衣裙",
    "腰带", "左鞋", "右鞋", "面部", "左腿", "右腿", "左臂", "右臂",
    "包", "围巾",
]

# 可视化配色（RGB）
CLOTHES_PALETTE = np.array(
    [
        (0, 0, 0),        # 0  背景
        (255, 214, 170),  # 1  帽子
        (120, 70, 40),    # 2  头发
        (60, 60, 90),     # 3  墨镜
        (0, 160, 255),    # 4  上装
        (255, 0, 200),    # 5  半身裙
        (0, 90, 255),     # 6  裤子
        (170, 0, 255),    # 7  连衣裙
        (255, 220, 0),    # 8  腰带
        (0, 255, 120),    # 9  左鞋
        (0, 200, 90),     # 10 右鞋
        (255, 224, 200),  # 11 面部
        (205, 205, 205),  # 12 左腿
        (175, 175, 175),  # 13 右腿
        (255, 160, 160),  # 14 左臂
        (235, 130, 130),  # 15 右臂
        (255, 60, 60),    # 16 包
        (0, 200, 200),    # 17 围巾
    ],
    dtype=np.uint8,
)

# 每类服装的先验：相对人体框的纵向重心范围、相对面积范围、最小连通域占比
#   ry    : 连通域重心在人体框内的归一化高度范围（0 为头顶，1 为脚底）
#   area  : 连通域面积 / 人体框面积 的合理范围
#   ratio : 相对整幅图像的最小面积占比（过滤噪点）
GARMENT_PRIORS: dict[str, dict] = {
    "hat":   {"ids": (1,),      "name": "帽子",   "ry": (-0.05, 0.30), "area": (0.002, 0.16), "ratio": 0.0006},
    "upper": {"ids": (4,),      "name": "上装",   "ry": (0.00, 0.80),  "area": (0.02, 0.72),  "ratio": 0.0025},
    "dress": {"ids": (7,),      "name": "连衣裙", "ry": (0.10, 0.99),  "area": (0.05, 0.90),  "ratio": 0.005},
    "skirt": {"ids": (5,),      "name": "半身裙", "ry": (0.30, 0.95),  "area": (0.02, 0.55),  "ratio": 0.0035},
    "pants": {"ids": (6,),      "name": "裤子",   "ry": (0.30, 1.02),  "area": (0.02, 0.60),  "ratio": 0.0035},
    "shoe":  {"ids": (9, 10),   "name": "鞋子",   "ry": (0.72, 1.05),  "area": (0.0005, 0.14), "ratio": 0.0003},
    "bag":   {"ids": (16,),     "name": "包",     "ry": (0.10, 0.98),  "area": (0.0015, 0.28), "ratio": 0.0008},
    "scarf": {"ids": (17,),     "name": "围巾",   "ry": (-0.02, 0.42), "area": (0.0008, 0.14), "ratio": 0.0006},
    "belt":  {"ids": (8,),      "name": "腰带",   "ry": (0.20, 0.82),  "area": (0.0004, 0.07), "ratio": 0.0003},
}

# 人体部位（只参与“解析”着色，不产生检测框）
BODY_PART_IDS = {2, 3, 11, 12, 13, 14, 15}

# 服装类别 id 集合（用于叠加时提高不透明度）
GARMENT_IDS = {1, 4, 5, 6, 7, 8, 9, 10, 16, 17}


def _dominant_color_name(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    probs: np.ndarray | None = None,
    ids: tuple[int, ...] | None = None,
) -> str:
    """用掩码内像素的色调直方图主峰估计服装主色，抗褶皱阴影。

    若给了类别概率，只在“该类别概率高”的核心像素上统计，
    避免掩码边缘混入背景/阴影导致颜色判错。
    """
    if mask.sum() < 30:
        return ""
    core = mask
    if probs is not None and ids is not None:
        strong = mask & (probs[list(ids)].max(axis=0) > 0.6)
        if strong.sum() >= 30:
            core = strong

    pixels = image_rgb[core].astype(np.uint8).reshape(-1, 1, 3)
    hsv = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    # 去掉过暗（阴影）与几乎无色（反光/白墙）像素后再统计
    keep = (val > 40) & (val < 250)
    if keep.sum() < 20:
        keep = np.ones_like(val, dtype=bool)
    hue, sat, val = hue[keep], sat[keep], val[keep]

    if np.median(sat) < 30:  # 低饱和 → 黑白灰系
        v = float(np.median(val))
        if v < 80:
            return "黑色"
        if v > 200:
            return "白色"
        return "浅灰色" if v >= 150 else "灰色"

    # 色调直方图（H 取 0~180），取主峰所在的 10° 桶
    hist = np.bincount((hue / 10).astype(int).clip(0, 17), minlength=18)
    peak = int(hist.argmax())
    h = peak * 10 + 5

    if h < 10 or h >= 170:
        return "红色"
    if h < 20:
        return "橙色" if np.median(sat) > 110 else "棕色"
    if h < 33:
        return "黄色"
    if h < 46:
        return "黄绿色"
    if h < 78:
        return "绿色"
    if h < 95:
        return "青色"
    if h < 130:
        return "蓝色"
    if h < 155:
        return "紫色"
    return "粉色"


@dataclass
class GarmentResult:
    """一张图片的服装解析结果。"""

    label_map: np.ndarray                 # H x W uint8，每个像素的类别编号
    confidence: np.ndarray                # H x W float32，该像素所属类别的置信度
    detections: list[dict] = field(default_factory=list)  # 服装检测框


class GarmentParser:
    """SegFormer 人体解析模型：按人解析服装，再由掩码导出服装检测框。"""

    def __init__(
        self,
        model_name: str = "sayeed99/segformer_b3_clothes",
        device: str | None = None,
        local_files_only: bool = False,
        min_score: float = 0.35,
        max_persons: int = 8,
        min_person_ratio: float = 0.012,
        tta: bool = True,
    ):
        from transformers import (  # noqa: PLC0415 延迟导入，未安装时便于降级
            AutoImageProcessor,
            AutoModelForSemanticSegmentation,
        )

        self.min_score = min_score
        self.max_persons = max_persons
        self.min_person_ratio = min_person_ratio
        self.tta = tta
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModelForSemanticSegmentation.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model.to(self.device)
        self.model.eval()

    # ---------- 基础推理 ----------
    @torch.no_grad()
    def _infer(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 (label_map, confidence, probs)，尺寸与输入一致。

        ``self.tta=True`` 时对「原图 + 水平翻转图」的概率图求平均后取 argmax
        （测试时增强），实测边界与鞋/裙等下装类别更稳。
        """
        h, w = image_rgb.shape[:2]
        probs = self._probs(image_rgb)
        if self.tta:
            flipped = np.ascontiguousarray(image_rgb[:, ::-1])
            probs = (probs + torch.flip(self._probs(flipped), dims=[3])) / 2.0
        confidence, label_map = probs.max(dim=1)
        return (
            label_map[0].cpu().numpy().astype(np.uint8),
            confidence[0].cpu().numpy().astype(np.float32),
            probs[0].cpu().numpy(),
        )

    @torch.no_grad()
    def _probs(self, image_rgb: np.ndarray) -> torch.Tensor:
        """单次前向，返回 ``1 x C x H x W`` 的 softmax 概率（已插值回原图尺寸）。"""
        h, w = image_rgb.shape[:2]
        inputs = self.processor(images=image_rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        return logits.softmax(dim=1)

    # ---------- 对外接口 ----------
    def parse(
        self,
        image_rgb: np.ndarray,
        person_boxes: list[np.ndarray] | None = None,
        margin: float = 0.08,
    ) -> GarmentResult:
        """解析图像中的服装。

        参数:
            image_rgb: ``H x W x 3`` RGB 图像。
            person_boxes: Faster R-CNN 给出的人体框列表；为空时整图解析。
            margin: 人体框裁剪时的外扩比例，避免裁掉帽子、鞋尖。
        """
        h, w = image_rgb.shape[:2]
        label_map = np.zeros((h, w), dtype=np.uint8)
        confidence = np.zeros((h, w), dtype=np.float32)
        detections: list[dict] = []

        boxes = self._sanitize_boxes(person_boxes, w, h) if person_boxes else []
        boxes = _dedupe_person_boxes(boxes)

        if not boxes:  # 兜底：没检测到人时整图解析
            label_map, confidence, probs = self._infer(image_rgb)
            detections = self._extract(image_rgb, label_map, probs, person_box=None)
            return GarmentResult(label_map, confidence, detections)

        for idx, box in enumerate(boxes, start=1):
            x1, y1, x2, y2 = box
            crop = image_rgb[y1:y2, x1:x2]
            if crop.size == 0 or min(crop.shape[:2]) < 24:
                continue
            sub_label, sub_conf, sub_probs = self._infer(crop)

            # 把每个人的解析结果写回整图（后写覆盖先写，重叠区域取后者）
            region_lab = label_map[y1:y2, x1:x2]
            region_conf = confidence[y1:y2, x1:x2]
            region_lab[sub_label > 0] = sub_label[sub_label > 0]
            region_conf[sub_label > 0] = sub_conf[sub_label > 0]

            dets = self._extract(
                crop, sub_label, sub_probs, person_box=None,
                offset=(x1, y1), person_id=idx,
            )
            detections.extend(dets)

        # 多人之间仍可能出现同一位置重复框：按类别 + 高重叠去重
        detections = _dedupe_across_persons(detections)
        detections.sort(key=lambda d: (d["person_id"], -d["score"]))
        return GarmentResult(label_map, confidence, detections)

    def _sanitize_boxes(self, boxes, w: int, h: int, margin: float = 0.08) -> list[tuple[int, int, int, int]]:
        """过滤过小/过碎的人体框，只保留面积占比足够的、最大的若干个人。"""
        min_area = w * h * self.min_person_ratio
        cands = []
        for b in boxes:
            x1, y1, x2, y2 = [float(v) for v in b[:4]]
            bw, bh = x2 - x1, y2 - y1
            if bw < 24 or bh < 36 or bw * bh < min_area:
                continue
            cands.append((x1, y1, x2, y2))

        # 面积大的优先，并限制人数上限，避免背景行人干扰
        cands.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        cands = cands[: self.max_persons]

        out = []
        for x1, y1, x2, y2 in cands:
            bw, bh = x2 - x1, y2 - y1
            out.append(
                (
                    int(max(0, x1 - bw * margin)),
                    int(max(0, y1 - bh * margin)),
                    int(min(w, x2 + bw * margin)),
                    int(min(h, y2 + bh * margin)),
                )
            )
        return out

    # ---------- 掩码 → 服装检测框 ----------
    # 一件衣服只可能有一处：这些类别把同一人的所有碎块合并成一个框
    UNION_CLASSES = {"hat", "upper", "dress", "skirt", "pants", "belt", "scarf"}
    # 可能成对/多个出现：这些类别按连通域各自成框（如左右脚鞋、多个包）
    SEPARATE_CLASSES = {"shoe", "bag"}
    # 配饰类最小置信度：帽子/包/围巾最容易把花束、道具、背景误判，单独抬高门槛
    ACCESSORY_MIN_SCORE = {"hat": 0.55, "bag": 0.55, "scarf": 0.50, "belt": 0.50}

    def _geom_filter(
        self, kept: dict[str, list[dict]], h: int, w: int, label_map: np.ndarray | None = None
    ) -> dict[str, list[dict]]:
        """几何位置校验：类别与位置/尺寸明显矛盾的框直接丢弃。

        这是“精度精修”的最后一道闸，全部用人体框内的相对坐标判断，
        不依赖额外模型，也不会破坏正确的框。
        """
        upper_like = [
            np.array(it["box"], dtype=np.float32)
            for k in ("upper", "dress", "pants", "skirt")
            for it in kept.get(k, [])
        ]
        uppers = [np.array(it["box"], dtype=np.float32) for it in kept.get("upper", [])]

        out: dict[str, list[dict]] = {}
        for key, items in kept.items():
            keep = []
            for it in items:
                x1, y1, x2, y2 = [float(v) for v in it["box"]]
                bw, bh = x2 - x1, y2 - y1
                cy = (y1 + y2) / 2.0 / max(1.0, float(h))
                ar = bw * bh / max(1.0, float(h) * float(w))

                if key in ("skirt", "pants"):
                    # 下装必须有一定长度，且起始位置在人体中部以下
                    # （人体框可能把下装截断，所以长度门槛不能设太高）
                    if bh < 0.12 * h or y1 < 0.22 * h:
                        continue
                    # 框紧致化：下装的上沿不该高过上装下摆太多（否则是躯干被误并进来）
                    if uppers:
                        uy2 = max(float(u[3]) for u in uppers)
                        uh = max(float(u[3] - u[1]) for u in uppers)
                        limit = uy2 - 0.12 * uh
                        if y1 < limit < y2 - 8:
                            it["box"] = np.array([x1, limit, x2, y2], dtype=np.float32)
                            bh = y2 - limit
                elif key == "shoe":
                    # 鞋子必须在人体底部，且是个小目标
                    if y2 < 0.70 * h or bh > 0.25 * h or bw > 0.50 * w:
                        continue
                elif key == "hat":
                    # 帽子必须在画面上部，且不会比肩宽还宽
                    if cy > 0.34 or bw > 0.95 * w:
                        continue
                elif key == "upper":
                    if bh < 0.08 * h:
                        continue
                elif key == "scarf":
                    if cy > 0.36:
                        continue
                elif key == "bag":
                    # 包不能太大、要垂到腰线以下，也不能和身上衣服大面积重合
                    if ar > 0.14 or y2 < 0.45 * h:
                        continue
                    b = np.array([x1, y1, x2, y2], dtype=np.float32)
                    if any(_iou(b, u) > 0.45 or _containment(b, u) > 0.95 for u in upper_like):
                        continue
                elif key == "belt":
                    cyb = (y1 + y2) / 2.0
                    # 腰带必须够长（横跨腰身）、够厚、且落在躯干区间；
                    # 否则多是衣服下摆缝隙/装饰线被误判。
                    if (
                        bh > 0.12 * h
                        or bw < 0.25 * w
                        or bw < 2.0 * bh
                        or not (0.25 * h <= cyb <= 0.78 * h)
                    ):
                        continue

                keep.append(it)
            if keep:
                out[key] = keep
        return out

    def _extract(
        self,
        image_rgb: np.ndarray,
        label_map: np.ndarray,
        probs: np.ndarray,
        person_box: tuple[int, int, int, int] | None = None,
        offset: tuple[int, int] = (0, 0),
        person_id: int = 0,
    ) -> list[dict]:
        """从单人（或整图）的解析结果里提取服装框。"""
        h, w = label_map.shape
        total = h * w
        ph = float(h)
        px, py = offset

        # 头部区域（头发/面部/墨镜），用于校验“帽子”是否真的戴在头上
        head_mask = np.isin(label_map, [2, 3, 11])
        head_box = None
        head_dilated = None
        if head_mask.sum() > 100:
            ys, xs = np.where(head_mask)
            head_box = (xs.min(), ys.min(), xs.max(), ys.max())
            hh = int((head_box[3] - head_box[1]) * 0.35) + 3
            kernel = np.ones((hh, hh), np.uint8)
            head_dilated = cv2.dilate(head_mask.astype(np.uint8), kernel) > 0

        # 每类先按“先验 + 面积”筛出合格连通域
        comps: dict[str, list[dict]] = {k: [] for k in GARMENT_PRIORS}
        for key, prior in GARMENT_PRIORS.items():
            ids = list(prior["ids"])
            mask = np.isin(label_map, ids)
            if not mask.any():
                continue
            num, labels, stats, centroids = cv2.connectedComponentsWithStats(
                mask.astype(np.uint8), connectivity=8
            )
            for comp_id in range(1, num):
                area = int(stats[comp_id, cv2.CC_STAT_AREA])
                if area < max(50, int(total * prior["ratio"])):
                    continue
                cy_rel = centroids[comp_id][1] / ph
                if not (prior["ry"][0] <= cy_rel <= prior["ry"][1]):
                    continue
                if not (prior["area"][0] <= area / total <= prior["area"][1]):
                    continue

                x = int(stats[comp_id, cv2.CC_STAT_LEFT])
                y = int(stats[comp_id, cv2.CC_STAT_TOP])
                bw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
                bh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])

                comp_mask = labels == comp_id

                # 帽子必须真的和头部重合，否则多半是把花束/包/背景误判成帽子
                if key == "hat":
                    if head_dilated is not None:
                        overlap = (comp_mask & head_dilated).sum() / max(1, area)
                        # 与头部（头发/面部/墨镜）重叠不足 40% 的“帽子”基本都是误检
                        if overlap < 0.40:
                            continue
                    elif head_box is not None:
                        hx1, hy1, hx2, hy2 = head_box
                        if not (x <= hx2 and x + bw >= hx1 and y <= hy2):
                            continue
                    # 帽子要戴在头顶：上沿必须靠近头部最上沿，否则是脸侧/肩上的道具
                    if head_box is not None:
                        head_h = max(1, head_box[3] - head_box[1])
                        if y > head_box[1] + 0.28 * head_h:
                            continue
                    # 帽檐是横向的：真帽子宽明显大于高（花束、话筒、发饰常是竖长条）
                    if bw < 1.05 * bh:
                        continue

                score = float(probs[ids, :, :][:, comp_mask].mean())
                comps[key].append(
                    {
                        "box": np.array([x, y, x + bw, y + bh], dtype=np.float32),
                        "area": area,
                        "score": score,
                        "mask": comp_mask,
                    }
                )

        kept: dict[str, list[dict]] = {k: [] for k in GARMENT_PRIORS}
        for key, items in comps.items():
            if not items:
                continue
            prior = GARMENT_PRIORS[key]
            if key in self.UNION_CLASSES:
                # 同一件衣服的碎块纵向不相连（被手臂遮挡），按整体并集出一个框
                union_mask = np.zeros((h, w), dtype=bool)
                for c in items:
                    union_mask |= c["mask"]
                area = sum(c["area"] for c in items)
                score = sum(c["score"] * c["area"] for c in items) / max(1, area)
                ys, xs = np.where(union_mask)
                box = np.array(
                    [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32
                )
                kept[key] = [
                    {
                        "key": key,
                        "name_cn": prior["name"],
                        "box": box,
                        "area": area,
                        "score": score,
                        "color_cn": _dominant_color_name(
                            image_rgb, union_mask, probs, tuple(prior["ids"])
                        ),
                    }
                ]
            else:
                merged = _merge_same_class(items)  # 相邻/包含的碎块合并
                out = []
                for c in merged:
                    out.append(
                        {
                            "key": key,
                            "name_cn": prior["name"],
                            "box": c["box"],
                            "area": c["area"],
                            "score": c["score"],
                            "color_cn": _dominant_color_name(
                                image_rgb, c["mask"], probs, tuple(prior["ids"])
                            ),
                        }
                    )
                kept[key] = out

        # 类别冲突：连衣裙面积足够大时，同位置的上装/半身裙视为连衣裙的一部分
        kept = _resolve_dress_conflict(kept)
        # 裤子与半身裙互相排斥：同一位置只保留面积更大、置信度更高的那个
        kept = _resolve_lower_conflict(kept)
        # 几何位置校验：位置/尺寸与类别矛盾的框（如腰部的小块被判成半身裙）丢弃
        kept = self._geom_filter(kept, h, w, label_map)

        detections: list[dict] = []
        for key, items in kept.items():
            for comp in items:
                # 置信度门槛：配饰类更高，避免花束/道具/背景被当成帽子、包
                floor = max(self.min_score, self.ACCESSORY_MIN_SCORE.get(key, 0.0))
                if comp["score"] < floor:
                    continue
                bx = comp["box"]
                if bx[2] - bx[0] < 6 or bx[3] - bx[1] < 6:
                    continue
                label = f"{comp['name_cn']}({comp['color_cn']})" if comp["color_cn"] else comp["name_cn"]
                detections.append(
                    {
                        "box": np.array(
                            [bx[0] + px, bx[1] + py, bx[2] + px, bx[3] + py], dtype=int
                        ),
                        "score": float(comp["score"]),
                        "label": label,
                        "label_id": GARMENT_PRIORS[key]["ids"][0],
                        "category": key,
                        "color_name": comp["color_cn"],
                        "source": "garment",
                        "color": (0, 140, 255),  # BGR 橙色框
                        "person_id": person_id,
                    }
                )
        return detections


def _dedupe_person_boxes(boxes: list[tuple[int, int, int, int]], contain: float = 0.85):
    """同一个人的重复人体框（Faster R-CNN 低阈值下会产生）只保留一个。

    低阈值下常出现“全身框 + 上半身框 + 头部框”层层嵌套，重复解析会导致
    同一件衣服被切碎、位置漂移。判重条件取严一些（包含率 >0.85 或
    IoU >0.65），避免把合影中前后站立的两个不同的人误合并。
    """
    def area(b):
        return (b[2] - b[0]) * (b[3] - b[1])

    kept: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=area, reverse=True):
        cand = np.array(box, dtype=np.float32)
        dup = False
        for k in kept:
            kb = np.array(k, dtype=np.float32)
            if _containment(kb, cand) > contain or _iou(kb, cand) > 0.65:
                dup = True
                break
        if not dup:
            kept.append(box)
    return kept


def _merge_same_class(components: list[dict], contain_thresh: float = 0.5) -> list[dict]:
    """同一类别的多个连通域：相互包含/重叠的合并为一个框（同时合并掩码）。"""
    comps = sorted(components, key=lambda c: -c["area"])
    kept: list[dict] = []
    for comp in comps:
        target = None
        for candidate in kept:
            if _containment(candidate["box"], comp["box"]) > contain_thresh:
                target = candidate
                break
        if target is None:
            kept.append(
                {
                    "box": comp["box"].copy(),
                    "area": comp["area"],
                    "score": comp["score"],
                    "mask": comp["mask"].copy(),
                    "score_area": comp["score"] * comp["area"],
                }
            )
            continue
        target["box"] = np.array(
            [
                min(target["box"][0], comp["box"][0]),
                min(target["box"][1], comp["box"][1]),
                max(target["box"][2], comp["box"][2]),
                max(target["box"][3], comp["box"][3]),
            ],
            dtype=np.float32,
        )
        target["mask"] |= comp["mask"]
        target["area"] += comp["area"]
        target["score_area"] += comp["score"] * comp["area"]
        target["score"] = target["score_area"] / max(1, target["area"])
    return kept


def _resolve_dress_conflict(kept: dict[str, list[dict]], thresh: float = 1.15) -> dict[str, list[dict]]:
    """连衣裙与上装/半身裙互斥：面积主导或被完全包住的一方丢弃。"""
    dresses = kept.get("dress", [])
    if not dresses:
        return kept
    dress_area = max(d["area"] for d in dresses)
    others = kept.get("upper", []) + kept.get("skirt", [])
    other_area = sum(d["area"] for d in others)

    if dress_area > other_area * thresh:  # 连衣裙主导 → 丢弃上装/半身裙碎块
        kept["upper"] = []
        kept["skirt"] = []
    elif other_area > dress_area * thresh:  # 上下装主导 → 丢弃连衣裙误判
        kept["dress"] = []
    else:
        # 面积接近时：上装/半身裙框被连衣裙框包住 → 视为连衣裙的一部分
        big = max((d["box"] for d in dresses), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        for key in ("upper", "skirt"):
            kept[key] = [
                c for c in kept[key]
                if _containment(big, c["box"]) < 0.75
            ]
    return kept


def _resolve_lower_conflict(kept: dict[str, list[dict]], contain: float = 0.62) -> dict[str, list[dict]]:
    """下装冲突：同一个位置既被判成裤子又被判成半身裙时，只保留更可信的一个。"""
    pants, skirts = kept.get("pants", []), kept.get("skirt", [])
    if not pants or not skirts:
        return kept

    drop_p, drop_s = set(), set()
    for i, p in enumerate(pants):
        for j, s in enumerate(skirts):
            if not (
                _containment(p["box"], s["box"]) > contain
                or _containment(s["box"], p["box"]) > contain
            ):
                continue
            if s["area"] * s["score"] > p["area"] * p["score"]:
                drop_p.add(i)
            else:
                drop_s.add(j)

    kept["pants"] = [p for i, p in enumerate(pants) if i not in drop_p]
    kept["skirt"] = [s for j, s in enumerate(skirts) if j not in drop_s]
    return kept


def _dedupe_across_persons(detections: list[dict], iou_thresh: float = 0.5) -> list[dict]:
    """去掉重复框：同类别且几乎完全重合（同一件衣服被重复的人体框解析了两次）。"""
    out: list[dict] = []
    for det in detections:
        dup = False
        for kept in out:
            if kept["label_id"] != det["label_id"]:
                continue
            overlap = _iou(kept["box"], det["box"])
            if overlap > iou_thresh or _containment(kept["box"], det["box"]) > 0.88:
                dup = True
                if det["score"] > kept["score"]:
                    kept.update(det)
                break
        if not dup:
            out.append(det)
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / max(1.0, area_a + area_b - inter))


def _containment(a: np.ndarray, b: np.ndarray) -> float:
    """两个框的交集占较小框面积的比例（对“包含”关系比 IoU 更敏感）。"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)
