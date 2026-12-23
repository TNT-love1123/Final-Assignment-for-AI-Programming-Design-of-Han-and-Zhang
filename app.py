# -*- coding: utf-8 -*-
"""时尚图像服装检测与解析演示系统 —— 图形界面（GUI）入口。

运行方式：
    python app.py          # 或双击 启动GUI.bat

界面提供“打开图片 / 运行演示 / 批量处理 examples”三个操作，
左侧展示原图、服装检测、服装解析三联对比图，右侧展示检测框与
解析掩码叠加的最终结果图，结果自动保存到 results 目录。

流程：Faster R-CNN 检测人物/配件 + SegFormer 人体解析模型解析服装并
由服装掩码导出服装检测框（上装 / 裤子 / 半身裙 / 连衣裙 / 鞋 / 包 …）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import (  # noqa: E402
    FashionDetector,
    FashionSegmenter,
    GarmentParser,
    ImageCleaner,
    analyze,
    archive_hard_case,
    describe_clothes,
    draw_detections,
    export_report,
    overlay_clothes,
    overlay_masks,
    build_composite,
)

APP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = APP_DIR / "results"
EXAMPLES_DIR = APP_DIR / "examples"


class FashionApp:
    """基于 Tkinter 的演示界面。"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("时尚图像服装检测与解析演示系统")
        self.root.geometry("1120x720")

        self.detector: FashionDetector | None = None
        self.segmenter: FashionSegmenter | None = None
        self.garment: GarmentParser | None = None
        self.cleaner = ImageCleaner(max_long_side=640)
        self.current_rgb: np.ndarray | None = None
        self.current_name: str | None = None
        self.current_records: list[dict] = []
        self.last_garment_dets: list[dict] = []
        self.last_label_map = None
        self.last_result_img = None
        self._img_refs: list[ImageTk.PhotoImage] = []

        # 顶部操作栏
        top = ttk.Frame(root, padding=(10, 8))
        top.pack(fill="x")
        ttk.Button(top, text="打开图片", command=self.open_image).pack(side="left", padx=4)
        ttk.Button(top, text="运行演示", command=self.run_demo).pack(side="left", padx=4)
        ttk.Button(top, text="批量处理 examples", command=self.run_batch).pack(side="left", padx=4)
        ttk.Button(top, text="穿搭分析 / 导出报告", command=self.run_analysis).pack(side="left", padx=4)
        ttk.Label(top, text="人物置信度：").pack(side="left", padx=(16, 2))
        self.thresh = tk.StringVar(value="0.5")
        ttk.Entry(top, textvariable=self.thresh, width=5).pack(side="left")
        ttk.Label(top, text="服装置信度：").pack(side="left", padx=(10, 2))
        self.gthresh = tk.StringVar(value="0.35")
        ttk.Entry(top, textvariable=self.gthresh, width=5).pack(side="left")
        self.status = ttk.Label(top, text="正在初始化模型…", foreground="gray")
        self.status.pack(side="right", padx=8)

        # 结果展示区
        body = ttk.Frame(root, padding=10)
        body.pack(fill="both", expand=True)
        self.composite_label = ttk.Label(body, relief="groove")
        self.composite_label.pack(side="left", padx=6)
        self.final_label = ttk.Label(body, relief="groove")
        self.final_label.pack(side="right", padx=6)

        # 模型在界面就绪后再加载，避免阻塞窗口绘制
        self.root.after(120, self.load_models)

    # ---------- 模型 ----------
    def load_models(self) -> None:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.detector = FashionDetector(score_threshold=0.5, device=device)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("检测模型加载失败", str(exc))
            self.status.config(text="检测模型加载失败")
            return

        # 服装解析模型（SegFormer 人体解析）：COCO/VOC 没有服装类别，
        # 必须用这个模型才能真正检测/解析出上装、裤子、连衣裙等服装。
        try:
            self.garment = GarmentParser(device=device)
            self.status.config(
                text=f"服装解析模型已加载（{device}），请选择图片"
            )
        except Exception as exc:  # noqa: BLE001
            # 未安装 transformers 或模型不可用时，回退到原 DeepLabV3 方案
            self.garment = None
            try:
                self.segmenter = FashionSegmenter(device=device)
                self.status.config(
                    text="服装解析模型不可用，已回退到人体分割模式"
                )
                messagebox.showwarning(
                    "服装解析模型不可用",
                    "未能加载 SegFormer 人体解析模型，将回退到原有的人体分割模式"
                    f"（只能框出人物，无法区分服装）。\n\n原因：{exc}",
                )
            except Exception as exc2:  # noqa: BLE001
                self.segmenter = None
                messagebox.showerror("分割模型加载失败", str(exc2))
                self.status.config(text="模型加载失败")

    # ---------- 图片读取 ----------
    def open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择时尚图片",
            initialdir=str(EXAMPLES_DIR if EXAMPLES_DIR.exists() else APP_DIR),
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if path:
            self.load_path(Path(path))

    def load_path(self, path: Path) -> None:
        # 数据清洗：解码校验、三通道 RGB、MD5 去重、统计、长边缩放
        records = self.cleaner.clean([path])
        self.current_records = records
        record = records[0]
        if not record["kept"]:
            messagebox.showerror("图片未通过清洗", f"{path.name}：{record['reason']}")
            return
        self.current_rgb = record["image_rgb"]
        self.current_name = path.name
        self.status.config(text=f"已打开：{path.name}（清洗通过）")

    # ---------- 推理与展示 ----------
    def run_demo(self) -> None:
        if self.current_rgb is None:
            messagebox.showinfo("提示", "请先选择图片")
            return
        if self.detector is None:
            messagebox.showinfo("提示", "模型尚未加载完成，请稍候")
            return
        if self.garment is None and self.segmenter is None:
            messagebox.showinfo("提示", "服装解析模型尚未加载完成，请稍候")
            return

        try:
            self.detector.score_threshold = float(self.thresh.get() or 0.5)
        except ValueError:
            self.detector.score_threshold = 0.5

        # 1. 人物 / 服装配件检测（Faster R-CNN，COCO）
        person_dets = self.detector.detect(self.current_rgb)
        # 只把足够可信的人体框交给服装解析，避免背景行人、重复框产生多余服装框
        person_boxes = [
            d["box"] for d in person_dets
            if d["label"] == "person" and d["score"] >= 0.5
        ]

        # 2. 按人解析服装 + 导出服装检测框（SegFormer 人体解析）
        compare_title = "服装解析"
        if self.garment is not None:
            try:
                self.garment.min_score = float(self.gthresh.get() or 0.35)
            except ValueError:
                self.garment.min_score = 0.35
            parsed = self.garment.parse(self.current_rgb, person_boxes=person_boxes)
            garment_dets = parsed.detections
            segmentation_img = overlay_clothes(self.current_rgb, parsed.label_map)
            summary = describe_clothes(parsed.label_map, self.current_rgb)
        else:
            garment_dets = []
            pred_mask = self.segmenter.segment(Image.fromarray(self.current_rgb))
            segmentation_img = overlay_masks(self.current_rgb, pred_mask)
            summary = ""
            compare_title = "人体分割"

        detections = garment_dets + person_dets
        detection_img = draw_detections(self.current_rgb, detections)
        final_img = (
            overlay_clothes(detection_img, parsed.label_map)
            if self.garment is not None
            else overlay_masks(detection_img, pred_mask)
        )
        composite = build_composite(
            self.current_rgb, detection_img, segmentation_img,
            titles=("原图", "服装检测", compare_title),
        )

        # 3. 保存结果与清洗报告
        RESULTS_DIR.mkdir(exist_ok=True)
        self.cleaner.save_report(self.current_records, RESULTS_DIR / "cleaning_report.csv")
        stem = Path(self.current_name).stem
        cv2.imwrite(
            str(RESULTS_DIR / f"{stem}_composite.jpg"),
            cv2.cvtColor(composite, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(RESULTS_DIR / f"{stem}_result.jpg"),
            cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR),
        )

        self.show_image(self.composite_label, composite, max_w=600)
        self.show_image(self.final_label, final_img, max_w=380)

        # 记住本次结果，供“穿搭分析 / 导出报告”使用
        self.last_garment_dets = garment_dets
        self.last_label_map = parsed.label_map if self.garment is not None else None
        self.last_result_img = final_img

        labels = "、".join(f"{d['label']}{d['score']:.2f}" for d in garment_dets)
        if not labels:
            labels = "未识别到服装类别"
        self.status.config(
            text=f"{self.current_name}：服装 {len(garment_dets)} 件（{labels}）；"
                 f"人物/配件 {len(person_dets)} 个。{summary}"
        )

    # ---------- 穿搭分析（创新模块） ----------
    def run_analysis(self) -> None:
        if self.current_rgb is None or not getattr(self, "last_garment_dets", None):
            messagebox.showinfo("提示", "请先点“运行演示”，拿到服装检测结果再分析")
            return

        result = analyze(self.current_rgb, self.last_garment_dets, self.last_label_map)
        stem = Path(self.current_name or "image").stem
        out_dir = RESULTS_DIR / "reports" / stem
        report = export_report(
            self.current_rgb, self.last_garment_dets, result, out_dir, stem,
            result_img=getattr(self, "last_result_img", None),
        )
        # 低置信度样本自动归档，供后续人工标注与微调
        archived = archive_hard_case(
            self.current_rgb, self.last_garment_dets, self.last_label_map,
            RESULTS_DIR / "hard_cases", stem,
        )

        win = tk.Toplevel(self.root)
        win.title("穿搭分析报告")
        win.geometry("680x430")
        text = tk.Text(win, wrap="word", font=("Microsoft YaHei", 10), padx=12, pady=10)
        text.pack(fill="both", expand=True)
        lines = [
            f"综合评分：{result['overall']}/100",
            f"配色：{result['harmony']['scheme']}（{result['harmony']['score']} 分）—— {result['harmony']['comment']}",
            f"版型：{result['proportion'].get('label') or '未判断'}",
            f"完整性：{result['structure']['completeness']}/100"
            + (f"，缺 {'、'.join(result['structure']['missing'])}" if result['structure']['missing'] else ""),
            f"风格：{'、'.join(result['style']) or '—'}",
            "",
            "服装清单：",
        ]
        for it in result["items"]:
            lines.append(f"  · {it['name']}｜{it['color'] or '-'}｜{it['hex']}｜置信度 {it['score']:.2f}")
        lines += ["", "分析摘要：", result["summary"], "",
                  f"报告已保存：{report}"]
        if archived:
            lines.append(f"低置信度样本已归档：{archived}")
        text.insert("1.0", "\n".join(lines))
        text.config(state="disabled")

        self.status.config(text=f"穿搭分析完成，报告：results/reports/{stem}/report.html")
        try:
            os.startfile(str(report))  # noqa: S606  Windows 下自动打开报告
        except Exception:  # noqa: BLE001
            pass

    def run_batch(self) -> None:
        if not EXAMPLES_DIR.exists():
            messagebox.showinfo("提示", "examples 目录不存在")
            return
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        images = sorted(p for p in EXAMPLES_DIR.rglob("*") if p.suffix.lower() in exts)
        if not images:
            messagebox.showinfo("提示", "examples 中没有图片")
            return
        all_records: list[dict] = []
        for idx, path in enumerate(images, start=1):
            self.load_path(path)
            if self.current_rgb is None:
                continue
            all_records.extend(self.current_records)
            self.run_demo()
            self.root.update_idletasks()
        self.cleaner.save_report(all_records, RESULTS_DIR / "cleaning_report.csv")
        kept, rejected = self.cleaner.summarize(all_records)
        self.status.config(
            text=f"批量完成：保留 {kept} 张，剔除 {rejected} 张，结果保存于 results/"
        )

    # ---------- 界面渲染 ----------
    def show_image(self, label: ttk.Label, rgb: np.ndarray, max_w: int) -> None:
        h, w = rgb.shape[:2]
        scale = min(1.0, max_w / w)
        nw, nh = int(w * scale), int(h * scale)
        pil = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil)
        label.configure(image=tk_img, text="")
        label.image = tk_img
        self._img_refs.append(tk_img)


def main() -> None:
    root = tk.Tk()
    FashionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
