# -*- coding: utf-8 -*-
"""时尚图像服装检测与解析演示系统 —— 主程序入口。

功能:
    输入一张（或整个目录的）时尚图片，依次完成:
      0. 数据清洗：解码校验、三通道 RGB 统一、MD5 去重、统计报告、长边缩放；
      1. Faster R-CNN 目标检测（人物 / 背包 / 手提包 / 领带等服装相关目标）;
      2. SegFormer 人体服装解析（上装 / 裤子 / 半身裙 / 连衣裙 / 鞋 / 包等
         18 类逐像素标签，并由服装掩码导出服装检测框）;
      3. 检测框与解析掩码叠加可视化，保存结果图片。

用法示例:
    # 处理 examples 目录下全部图片，结果写入 results/
    python main.py --input examples --output results

    # 处理单张图片
    python main.py --input examples/fashion1.jpg --output results

    # 调整检测置信度阈值
    python main.py --input examples --output results --score-thresh 0.6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import (  # noqa: E402
    FashionDetector,
    FashionSegmenter,
    GarmentParser,
    ImageCleaner,
    analyze,
    archive_hard_case,
    build_composite,
    build_overview_grid,
    describe_clothes,
    draw_detections,
    export_report,
    overlay_clothes,
    overlay_masks,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="基于预训练模型的时尚图像服装检测与解析演示系统"
    )
    parser.add_argument(
        "--input", type=str, default="examples",
        help="输入图片路径或包含图片的目录（默认: examples）",
    )
    parser.add_argument(
        "--output", type=str, default="results",
        help="结果图片保存目录（默认: results）",
    )
    parser.add_argument(
        "--score-thresh", type=float, default=0.5,
        help="检测置信度阈值，低于该值的框被丢弃（默认: 0.5）",
    )
    parser.add_argument(
        "--image-size", type=int, default=520,
        help="分割模型输入缩放尺寸（默认: 520）",
    )
    parser.add_argument(
        "--max-side", type=int, default=640,
        help="清洗后图片长边上限（默认: 640）",
    )
    parser.add_argument(
        "--garment-model", type=str,
        default="sayeed99/segformer_b3_clothes",
        help="服装解析（人体解析）模型名或本地目录",
    )
    parser.add_argument(
        "--no-tta", action="store_true",
        help="关闭测试时增强（默认开启：原图+水平翻转概率平均，更准但耗时约 2 倍）",
    )
    parser.add_argument(
        "--no-garment", action="store_true",
        help="禁用服装解析模型，只跑原有的人体分割流程",
    )
    parser.add_argument(
        "--local-files-only", action="store_true",
        help="只从本地缓存加载服装解析模型，不联网下载",
    )
    return parser.parse_args()


def collect_images(input_path: Path) -> list[Path]:
    """收集输入路径下的所有图片文件。"""
    if input_path.is_file():
        return [input_path]
    images = sorted(
        p for p in input_path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
    )
    return images


def process_one(
    stem: str,
    image_rgb: np.ndarray,
    detector: FashionDetector,
    parser: "GarmentParser | None",
    segmenter: "FashionSegmenter | None",
    output_dir: Path,
) -> dict:
    """处理单张图片，保存三联对比图与最终叠加结果图。"""
    # 1. 人物 / 配件检测
    person_dets = detector.detect(image_rgb)
    person_boxes = [
        d["box"] for d in person_dets
        if d["label"] == "person" and d["score"] >= 0.5
    ]

    # 2. 按人解析服装 + 服装检测框
    if parser is not None:
        parsed = parser.parse(image_rgb, person_boxes=person_boxes)
        garment_dets = parsed.detections
        segmentation_img = overlay_clothes(image_rgb, parsed.label_map)
        summary = describe_clothes(parsed.label_map, image_rgb)
        compare_title = "服装解析"
    else:  # 回退：只有人体分割
        garment_dets = []
        pred_mask = segmenter.segment(Image.fromarray(image_rgb))
        segmentation_img = overlay_masks(image_rgb, pred_mask)
        summary = ""
        compare_title = "人体分割"

    detections = garment_dets + person_dets
    detection_img = draw_detections(image_rgb, detections)

    # 3. 最终结果：检测框 + 解析掩码同时叠加
    if parser is not None:
        final_img = overlay_clothes(detection_img, parsed.label_map)
    else:
        final_img = overlay_masks(detection_img, pred_mask)

    composite = build_composite(
        image_rgb, detection_img, segmentation_img,
        titles=("原图", "服装检测", compare_title),
    )

    composite_path = output_dir / f"{stem}_composite.jpg"
    final_path = output_dir / f"{stem}_result.jpg"

    # 保存时转回 BGR 供 OpenCV 写入
    cv2.imwrite(str(composite_path), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(final_path), cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR))

    labels = [f"{d['label']}({d['score']:.2f})" for d in garment_dets]

    # 4. 穿搭分析 + 报告导出 + 低置信度样本归档（创新模块）
    analysis = analyze(image_rgb, garment_dets, parsed.label_map if parser is not None else None)
    export_report(
        image_rgb, garment_dets, analysis,
        output_dir / "reports" / stem, stem, result_img=final_img,
    )
    archive_hard_case(
        image_rgb, garment_dets,
        parsed.label_map if parser is not None else None,
        output_dir / "hard_cases", stem,
    )

    return {
        "name": f"{stem}.jpg",
        "num_detections": len(detections),
        "num_garments": len(garment_dets),
        "labels": labels,
        "summary": summary,
        "analysis": analysis["summary"],
        "overall": analysis["overall"],
        "composite_path": composite_path,
        "final_path": final_path,
        "composite": composite,
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"输入路径不存在: {input_path}")

    images = collect_images(input_path)
    if not images:
        raise RuntimeError(f"在 {input_path} 中未找到图片文件")

    # 0. 数据清洗：解码校验、三通道统一、MD5 去重、统计报告、长边缩放
    cleaner = ImageCleaner(max_long_side=args.max_side)
    records = cleaner.clean(images)
    report_path = output_dir / "cleaning_report.csv"
    cleaner.save_report(records, report_path)
    kept, rejected = cleaner.summarize(records)
    print(f"[数据清洗] 共 {len(records)} 张，保留 {kept} 张，剔除 {rejected} 张")
    for r in records:
        if not r["kept"]:
            print(f"    剔除: {r['name']} —— {r['reason']}")
    print(f"[数据清洗] 清洗报告: {report_path.resolve()}")

    import torch  # noqa: PLC0415
    device_name = "CUDA" if torch.cuda.is_available() else "CPU"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[初始化] 设备: {device_name}")
    detector = FashionDetector(score_threshold=args.score_thresh, device=device)

    # 服装解析模型：COCO/VOC 没有服装类别，必须用人体解析模型才能检测到服装
    parser: GarmentParser | None = None
    segmenter: FashionSegmenter | None = None
    if not args.no_garment:
        try:
            print(f"[初始化] 服装解析模型: {args.garment_model}")
            parser = GarmentParser(
                model_name=args.garment_model,
                device=device,
                local_files_only=args.local_files_only,
                tta=not args.no_tta,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[警告] 服装解析模型加载失败，回退到人体分割：{exc}")
    if parser is None:
        segmenter = FashionSegmenter(image_size=args.image_size, device=device)

    results: list[dict] = []
    kept_records = [r for r in records if r["kept"]]
    for idx, record in enumerate(kept_records, start=1):
        stem = Path(record["name"]).stem
        print(f"[处理 {idx}/{len(kept_records)}] {record['name']}")
        info = process_one(
            stem, record["image_rgb"], detector, parser, segmenter, output_dir
        )
        results.append(info)
        print(f"    服装 {info['num_garments']} 件: "
              f"{', '.join(info['labels']) if info['labels'] else '无'}")
        if info["summary"]:
            print(f"    解析占比: {info['summary']}")
        print(f"    穿搭分析: 综合评分 {info['overall']}/100；报告 -> "
              f"{(output_dir / 'reports' / stem / 'report.html').name}")

    # 汇总总览图
    overview = build_overview_grid(
        [r["composite"] for r in results],
        [r["name"] for r in results],
        cols=3,
    )
    overview_path = output_dir / "overview.jpg"
    cv2.imwrite(str(overview_path), cv2.cvtColor(overview, cv2.COLOR_RGB2BGR))

    print("\n[完成] 结果保存目录:", output_dir.resolve())
    print("       清洗报告:   cleaning_report.csv")
    print("       三联对比图: *_composite.jpg")
    print("       最终叠加图: *_result.jpg")
    print("       总览拼图:   overview.jpg")


if __name__ == "__main__":
    main()
