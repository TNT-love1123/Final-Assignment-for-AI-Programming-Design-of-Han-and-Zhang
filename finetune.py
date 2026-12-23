# -*- coding: utf-8 -*-
"""在公开标注数据集上微调 SegFormer 人体解析模型（可选模块，需要 GPU）。

本项目默认直接用预训练权重（sayeed99/segformer_b3_clothes，18 类），
不训练也能跑。这个脚本用于“想再提精度”时在公开数据集上微调。

数据集目录结构（两种都支持）：
    <data-dir>/images/*.jpg|png     原图
    <data-dir>/masks/*.png          单通道 uint8 标签图，取值 0~17，255 = 忽略

标签顺序（与模型输出头一致，见 src/garment.py CLOTHES_CLASSES）：
    0 背景 1 帽子 2 头发 3 墨镜 4 上装 5 半身裙 6 裤子 7 连衣裙 8 腰带
    9 左鞋 10 右鞋 11 面部 12 左腿 13 右腿 14 左臂 15 右臂 16 包 17 围巾

快速开始（在 GPU 机器 / Colab 上）：
    python finetune.py --data-dir data/atr --epochs 8 --batch-size 4 \
        --out weights/segformer_b3_ft

训练完成后，直接给它用：
    python app.py                                     # 界面里会自动读默认模型
    python main.py --input examples --output results \
        --garment-model weights/segformer_b3_ft

注意：CPU 上单步要几十秒，仅适合 --limit-steps 冒烟测试，正经训练请用 GPU。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NUM_CLASSES = 18
IGNORE = 255


# ---------------------------------------------------------------- 数据集
class ParseDataset(Dataset):
    """images/ + masks/ 成对读取，带随机缩放、裁剪、翻转增强。"""

    def __init__(self, pairs, processor, train: bool = True, crop_size: int = 512):
        self.pairs = pairs
        self.processor = processor
        self.train = train
        self.crop_size = crop_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if mask.size != image.size:  # 标签图与原图尺寸不一致时按最近邻对齐
            mask = mask.resize(image.size, Image.NEAREST)

        if self.train:
            # 随机缩放
            scale = random.uniform(0.75, 1.35)
            w, h = image.size
            nw, nh = max(64, int(w * scale)), max(64, int(h * scale))
            image = image.resize((nw, nh), Image.BILINEAR)
            mask = mask.resize((nw, nh), Image.NEAREST)

            # 随机裁剪到 crop_size（不足则先补齐）
            cw = min(self.crop_size, nw)
            ch = min(self.crop_size, nh)
            x0 = random.randint(0, max(0, nw - cw))
            y0 = random.randint(0, max(0, nh - ch))
            image = image.crop((x0, y0, x0 + cw, y0 + ch))
            mask = mask.crop((x0, y0, x0 + cw, y0 + ch))

            if random.random() < 0.5:  # 水平翻转
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            # 验证时限制长边，保证显存占用稳定
            w, h = image.size
            m = max(w, h)
            if m > self.crop_size * 2:
                s = self.crop_size * 2 / m
                image = image.resize((int(w * s), int(h * s)), Image.BILINEAR)
                mask = mask.resize((int(w * s), int(h * s)), Image.NEAREST)

        # do_resize=False：尺寸由上面的裁剪控制，避免 processor 把图缩到 512
        # 而标签还是原尺寸，造成图文错位
        pixel_values = self.processor(
            images=image, return_tensors="pt", do_resize=False
        )["pixel_values"][0]
        label = torch.from_numpy(np.array(mask, dtype=np.uint8)).long()

        # 双保险：标签尺寸对不上图像时按最近邻对齐（标签不能双线性插值）
        h2, w2 = pixel_values.shape[-2:]
        if tuple(label.shape) != (h2, w2):
            label = F.interpolate(
                label[None, None].float(), size=(h2, w2), mode="nearest"
            )[0, 0].long()
        return pixel_values, label


def collate(batch, ignore_index: int = IGNORE):
    """把不同尺寸的样本对齐到同一次 batch 的最大尺寸（label 用 255 填充）。"""
    sizes = [b[0].shape[-2:] for b in batch]
    th = max(s[0] for s in sizes)
    tw = max(s[1] for s in sizes)
    th = (th + 31) // 32 * 32  # 保证能被 32 整除，SegFormer 有 4 次下采样
    tw = (tw + 31) // 32 * 32

    images, labels = [], []
    for img, lab in batch:
        c, h, w = img.shape
        pad_img = torch.zeros((c, th, tw), dtype=img.dtype)
        pad_img[:, :h, :w] = img
        images.append(pad_img)

        pad_lab = torch.full((th, tw), ignore_index, dtype=torch.long)
        pad_lab[: lab.shape[0], : lab.shape[1]] = lab
        labels.append(pad_lab)
    return torch.stack(images), torch.stack(labels)


# ---------------------------------------------------------------- 评估
@torch.no_grad()
def evaluate(model, loader, device, num_classes: int = NUM_CLASSES):
    model.eval()
    inter = np.zeros(num_classes, dtype=np.float64)
    union = np.zeros(num_classes, dtype=np.float64)
    for images, labels in loader:
        images = images.to(device)
        logits = model(pixel_values=images).logits
        logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
        pred = logits.argmax(1).cpu().numpy()
        gt = labels.numpy()
        valid = gt != IGNORE
        for c in range(num_classes):
            p = (pred == c) & valid
            g = (gt == c) & valid
            inter[c] += np.logical_and(p, g).sum()
            union[c] += np.logical_or(p, g).sum()
    iou = inter / np.maximum(union, 1)
    return float(np.nanmean(iou)), iou


# ---------------------------------------------------------------- 主流程
def build_pairs(data_dir: Path):
    img_dir, mask_dir = data_dir / "images", data_dir / "masks"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise SystemExit(f"目录结构不对：{data_dir} 下需要有 images/ 和 masks/")
    mask_index = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() in IMG_EXT}
    pairs = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() in IMG_EXT and p.stem in mask_index:
            pairs.append((p, mask_index[p.stem]))
    if not pairs:
        raise SystemExit("没有找到成对的 images/masks，请检查文件命名是否一致")
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="微调 SegFormer 人体解析模型")
    ap.add_argument("--data-dir", required=True, help="数据集根目录（含 images/ 与 masks/）")
    ap.add_argument("--base-model", default="sayeed99/segformer_b3_clothes")
    ap.add_argument("--out", default="weights/segformer_b3_ft", help="输出权重目录")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--crop-size", type=int, default=512)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit-steps", type=int, default=0, help=">0 时只跑这么多步，用于冒烟测试")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    data_dir = Path(args.data_dir)
    pairs = build_pairs(data_dir)
    random.seed(0)
    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_ratio)) if len(pairs) > 4 else 0
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]
    print(f"样本总数 {len(pairs)}：训练 {len(train_pairs)}，验证 {len(val_pairs)}")

    processor = AutoImageProcessor.from_pretrained(args.base_model)
    model = SegformerForSemanticSegmentation.from_pretrained(args.base_model)
    model.to(args.device)

    train_ds = ParseDataset(train_pairs, processor, train=True, crop_size=args.crop_size)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, collate_fn=collate, drop_last=False,
    )
    val_loader = None
    if val_pairs:
        val_ds = ParseDataset(val_pairs, processor, train=False, crop_size=args.crop_size)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = len(train_loader)
    total = max(1, steps_per_epoch * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    use_amp = args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_miou, step = -1.0, 0
    log = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        for images, labels in train_loader:
            images = images.to(args.device)
            labels = labels.to(args.device)
            with torch.amp.autocast("cuda", enabled=use_amp) if hasattr(torch, "amp") else torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(pixel_values=images).logits
                logits = F.interpolate(
                    logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
                )
                loss = F.cross_entropy(logits, labels, ignore_index=IGNORE)

            opt.zero_grad(set_to_none=True)
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()

            run_loss += float(loss.detach())
            step += 1
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step} loss {run_loss / 20:.4f}", flush=True)
                run_loss = 0.0
            if args.limit_steps and step >= args.limit_steps:
                break

        avg = run_loss / max(1, min(20, steps_per_epoch))
        miou = None
        if val_loader is not None:
            miou, per_cls = evaluate(model, val_loader, args.device)
            print(f"[epoch {epoch}] loss {avg:.4f}  val mIoU {miou:.4f}  用时 {time.time() - t0:.0f}s")
        else:
            print(f"[epoch {epoch}] loss {avg:.4f}  用时 {time.time() - t0:.0f}s")

        log.append({"epoch": epoch, "loss": avg, "miou": miou})
        if miou is None or miou >= best_miou:
            best_miou = miou if miou is not None else 0.0
            model.save_pretrained(out_dir)
            processor.save_pretrained(out_dir)
            print(f"  -> 已保存权重到 {out_dir}")
        if args.limit_steps and step >= args.limit_steps:
            print("达到 --limit-steps，提前结束（冒烟测试模式）")
            break

    (out_dir / "finetune_log.json").write_text(
        json.dumps({"base": args.base_model, "data": str(data_dir), "best_miou": best_miou, "log": log},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成。最佳验证 mIoU = {best_miou:.4f}，权重在 {out_dir}")


if __name__ == "__main__":
    main()
