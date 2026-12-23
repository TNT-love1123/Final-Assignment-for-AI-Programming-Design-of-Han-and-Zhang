# -*- coding: utf-8 -*-
"""从 Hugging Face 公开数据集里抽一小批「人体解析」样本，转成微调用的
images/ + masks/ 目录结构（本项目 18 类标签）。

默认数据集：mattmdjaga/human_parsing_dataset（ATR 系 18 类，17,706 张，
与 sayeed99/segformer_b3_clothes 的标签顺序完全一致，不需要重映射）。

用法：
    set HF_ENDPOINT=https://hf-mirror.com      # Windows PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
    python prepare_dataset.py --out data/atr --max-samples 800

参数：
    --dataset      数据集 id（默认 mattmdjaga/human_parsing_dataset）
    --out          输出目录，会生成 <out>/images 与 <out>/masks
    --max-samples  最多导出多少张（默认 800，够 2 个 epoch 快速微调）
    --shard        从第几个 parquet 分片开始读（默认 0）
    --val-samples  额外留作验证的张数（默认 80，写在 masks 里，finetune 自己按比例切）
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

NUM_CLASSES = 18


def load_shard_paths(dataset: str) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(dataset, repo_type="dataset")
    shards = sorted(f for f in files if f.endswith(".parquet"))
    if not shards:
        sys.exit(f"{dataset} 里没有 parquet 文件")
    return shards


def main() -> None:
    ap = argparse.ArgumentParser(description="导出人体解析训练样本")
    ap.add_argument("--dataset", default="mattmdjaga/human_parsing_dataset")
    ap.add_argument("--out", default="data/atr")
    ap.add_argument("--max-samples", type=int, default=800)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--val-samples", type=int, default=80)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out = Path(args.out)
    img_dir, mask_dir = out / "images", out / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    need = args.max_samples + args.val_samples
    shards = load_shard_paths(args.dataset)
    saved = 0
    histogram = np.zeros(NUM_CLASSES, dtype=np.int64)

    for shard in shards[args.shard:]:
        if saved >= need:
            break
        print(f"下载分片 {shard} ...", flush=True)
        path = hf_hub_download(args.dataset, shard, repo_type="dataset")
        table = pq.read_table(path)
        for row in table.to_pylist():
            if saved >= need:
                break
            try:
                image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                mask = Image.open(io.BytesIO(row["mask"]["bytes"])).convert("L")
            except Exception as exc:  # 个别样本解不开就跳过
                print(f"  跳过一张：{exc}")
                continue
            if mask.size != image.size:
                mask = mask.resize(image.size, Image.NEAREST)

            arr = np.array(mask)
            if arr.max() >= NUM_CLASSES:  # 标签超出 18 类，说明数据集不对齐
                print(f"  跳过：标签最大值为 {arr.max()}，与 18 类不对齐")
                continue

            stem = f"{saved:05d}"
            image.save(img_dir / f"{stem}.jpg", quality=92)
            mask.save(mask_dir / f"{stem}.png")
            histogram += np.bincount(arr.ravel(), minlength=NUM_CLASSES)
            saved += 1
            if saved % 100 == 0:
                print(f"  已导出 {saved} 张", flush=True)

    total_px = max(1, histogram.sum())
    print(f"\n完成：{saved} 张样本 -> {out}")
    print("各类像素占比（0~17）：")
    for i, cnt in enumerate(histogram):
        print(f"  {i:2d}: {cnt / total_px * 100:6.2f}%")
    print("\n下一步：python finetune.py --data-dir", args.out)
    print("注意：腰带(8)、围巾(17) 等类别占比极低，微调时更容易被忽略。")


if __name__ == "__main__":
    main()
