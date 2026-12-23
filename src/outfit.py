# -*- coding: utf-8 -*-
"""穿搭分析与报告导出（本项目的创新模块）。

在“服装检测 + 服装解析”的基础上再做一层可解释的时尚分析，全部基于
规则与颜色/几何统计，**不需要额外训练模型**：

1. 服装清单：类别、主色、置信度、占人体面积比；
2. 调色板：按服装颜色统计出这身搭配的主色卡（附 RGB 十六进制）；
3. 配色协调度：把主色映射到色相环，判断同色系 / 邻近色 / 三角配色 /
   互补撞色，给出 0~100 的分数与评语；
4. 版型与比例：用上装下沿、裙腰或裤腰的位置估计腰线高低，判断高腰/标准/低腰；
5. 风格标签：由服装组合与冷暖色系推出“一体式连衣裙”“极简通勤”“牛仔感”等标签；
6. 完整性评分：上装 / 下装 / 鞋 是否齐全，指出缺项；
7. 一键导出：单件服装裁剪图 + analysis.json + 自包含 report.html；
8. 主动学习：置信度偏低的样本自动归档到 hard_cases/，用于后续人工标注与微调。
"""

from __future__ import annotations

import base64
import html
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

CN_NAME = {
    "hat": "帽子", "scarf": "围巾", "upper": "上装", "dress": "连衣裙",
    "skirt": "半身裙", "pants": "裤子", "belt": "腰带", "shoe": "鞋子", "bag": "包",
}

# 中文颜色名 → 色相角（0~360）。黑白灰棕等无彩色/近无彩色返回 None
COLOR_HUE = {
    "红色": 0, "粉色": 340, "橙色": 30, "棕色": 25, "黄色": 55,
    "黄绿色": 85, "绿色": 120, "青色": 175, "蓝色": 220, "紫色": 280,
}

NEUTRAL_COLORS = {"黑色", "白色", "灰色", "浅灰色"}


def _hue(color: str) -> float | None:
    return COLOR_HUE.get(color)


def _hex_of(image_rgb: np.ndarray, box: np.ndarray, mask: np.ndarray | None = None) -> str:
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = max(x1 + 1, min(image_rgb.shape[1], x2)), max(y1 + 1, min(image_rgb.shape[0], y2))
    region = image_rgb[y1:y2, x1:x2]
    if mask is not None:
        sub = mask[y1:y2, x1:x2]
        if sub.sum() > 20:
            region = region[sub]
            if len(region) == 0:
                region = image_rgb[y1:y2, x1:x2]
    pixels = region.reshape(-1, 3)
    median = np.median(pixels, axis=0).astype(int)
    return "#{:02X}{:02X}{:02X}".format(*median)


# ---------- 配色协调度 ----------
def harmony(colors: list[str]) -> dict:
    """根据服装主色的色相分布，给出配色方案与协调度评分。"""
    hues = [h for h in (_hue(c) for c in colors) if h is not None]
    chromatic = [c for c in colors if c not in NEUTRAL_COLORS]

    if len(hues) <= 1:
        scheme = "基础色/单色系"
        score = 82 if hues else 76
        comment = "以黑、白、灰或单一主色为主，安全百搭，适合日常通勤。"
        return {"score": score, "scheme": scheme, "comment": comment}

    diffs = []
    for i in range(len(hues)):
        for j in range(i + 1, len(hues)):
            d = abs(hues[i] - hues[j])
            diffs.append(min(d, 360 - d))
    avg = sum(diffs) / len(diffs)

    if avg <= 25:
        scheme, score = "同色系搭配", 90
        comment = "色相接近，靠明度/材质区分层次，整体干净高级。"
    elif avg <= 65:
        scheme, score = "邻近色搭配", 86
        comment = "相邻色相过渡自然，观感柔和协调。"
    elif avg <= 140:
        scheme, score = "三角/对比配色", 88
        comment = "中等色相差，有对比又不冲突，造型较有活力。"
    else:
        scheme, score = "互补撞色", 84
        comment = "色相跨越较大，视觉冲击强，注意面积配比以免杂乱。"

    if len(chromatic) >= 3:
        score = max(60, score - 6)
        comment += " 主色达到三种以上，建议保留一个主色作为视觉重心。"
    return {"score": score, "scheme": scheme, "comment": comment}


# ---------- 主分析入口 ----------
def analyze(image_rgb: np.ndarray, detections: list[dict],
            label_map: np.ndarray | None = None) -> dict:
    """对一张图的服装检测结果做穿搭分析，返回可直接序列化为 JSON 的字典。"""
    h, w = image_rgb.shape[:2]
    items: list[dict] = []
    color_count: dict[str, int] = {}

    for det in detections:
        box = np.asarray(det["box"], dtype=int)
        cat = det.get("category", "")
        color = det.get("color_name") or ""
        mask = None
        if label_map is not None and cat:
            ids = {
                "hat": [1], "upper": [4], "dress": [7], "skirt": [5], "pants": [6],
                "shoe": [9, 10], "bag": [16], "scarf": [17], "belt": [8],
            }.get(cat)
            if ids:
                mask = np.isin(label_map, ids)
        items.append(
            {
                "category": cat,
                "name": CN_NAME.get(cat, det.get("label", "")),
                "color": color,
                "hex": _hex_of(image_rgb, box, mask),
                "score": round(float(det["score"]), 3),
                "box": [int(v) for v in box],
                "person_id": int(det.get("person_id", 0)),
            }
        )
        if color:
            color_count[color] = color_count.get(color, 0) + 1

    # 调色板：按出现次数排序
    total_color = sum(color_count.values()) or 1
    palette = [
        {"color": c, "count": n, "ratio": round(n / total_color, 3)}
        for c, n in sorted(color_count.items(), key=lambda kv: -kv[1])[:5]
    ]
    item_by_cat: dict[str, list[dict]] = {}
    for it in items:
        item_by_cat.setdefault(it["category"], []).append(it)

    # 结构完整性
    has_top = bool(item_by_cat.get("upper") or item_by_cat.get("dress"))
    has_bottom = bool(item_by_cat.get("pants") or item_by_cat.get("skirt") or item_by_cat.get("dress"))
    has_shoe = bool(item_by_cat.get("shoe"))
    missing = [n for n, ok in (("上装", has_top), ("下装", has_bottom), ("鞋", has_shoe)) if not ok]
    completeness = int(round(100 * (3 - len(missing)) / 3))
    completeness = min(100, completeness + (5 if item_by_cat.get("bag") else 0) - 3 * (len(missing) > 0))

    # 腰线与版型
    proportion = _proportion(items, image_rgb.shape)

    # 风格标签
    style = _style_tags(item_by_cat, palette)

    harm = harmony([p["color"] for p in palette])

    mean_score = round(float(np.mean([it["score"] for it in items])) if items else 0.0, 3)
    overall = int(round(harm["score"] * 0.4 + completeness * 0.35 + mean_score * 100 * 0.25))

    parts = []
    if items:
        worn = "、".join(f"{it['name']}({it['color']})" if it["color"] else it["name"] for it in items)
        parts.append(f"识别到 {len(items)} 件：{worn}。")
    else:
        parts.append("未识别到服装。")
    parts.append(f"配色为{harm['scheme']}（{harm['score']} 分）：{harm['comment']}")
    if proportion.get("label"):
        if proportion["label"].endswith("连衣裙"):
            if proportion["ratio"] >= 0.98:
                parts.append(f"裙摆几乎到脚踝，判为{proportion['label']}。")
            else:
                parts.append(f"裙长约占整身纵向跨度的 {proportion['ratio'] * 100:.0f}%，判为{proportion['label']}。")
        else:
            parts.append(f"腰线约在整身纵向跨度的 {proportion['ratio'] * 100:.0f}% 处，判为{proportion['label']}。")
    if style:
        parts.append("风格标签：" + "、".join(style) + "。")
    if missing:
        parts.append("缺少可识别的" + "、".join(missing) + "，可换一张更完整的全身照。")
    parts.append(f"综合评分 {overall}/100。")

    return {
        "items": items,
        "palette": palette,
        "harmony": harm,
        "structure": {
            "上装": has_top, "下装": has_bottom, "鞋": has_shoe,
            "missing": missing, "completeness": max(0, completeness),
        },
        "proportion": proportion,
        "style": style,
        "mean_score": mean_score,
        "overall": max(0, min(100, overall)),
        "summary": " ".join(parts),
    }


def _proportion(items: list[dict], shape) -> dict:
    """用上装/下装的位置估计腰线与版型（相对整身服装的纵向跨度）。"""
    h, w = shape[:2]
    tops = [np.array(it["box"]) for it in items if it["category"] in ("upper", "dress")]
    bottoms = [np.array(it["box"]) for it in items if it["category"] in ("skirt", "pants")]
    shoes = [np.array(it["box"]) for it in items if it["category"] == "shoe"]
    if not tops:
        return {"label": "", "ratio": 0.0}

    body_top = float(min(b[1] for b in tops))
    ends = [float(b[3]) for b in bottoms] or [float(b[3]) for b in tops]
    ends += [float(b[3]) for b in shoes]
    body_bottom = float(max(ends))
    if body_bottom - body_top < 20:
        return {"label": "", "ratio": 0.0}

    if bottoms:
        waist = min(float(b[1]) for b in bottoms)
        ratio = (waist - body_top) / (body_bottom - body_top)
        if ratio < 0.17:
            label = "高腰版型"
        elif ratio < 0.30:
            label = "标准腰线"
        else:
            label = "低腰/长上装"
        return {"label": label, "ratio": round(float(min(1.0, max(0.0, ratio))), 3)}

    # 连衣裙：用裙长占整身跨度的比例判断长款/短款
    dress = max(tops, key=lambda b: float(b[3]))
    ratio = (float(dress[3]) - body_top) / (body_bottom - body_top)
    label = "长款连衣裙" if ratio > 0.8 else ("及膝连衣裙" if ratio > 0.55 else "短款连衣裙")
    return {"label": label, "ratio": round(float(min(1.0, max(0.0, ratio))), 3)}


def _style_tags(item_by_cat: dict[str, list[dict]], palette: list[dict]) -> list[str]:
    tags: list[str] = []
    colors = {p["color"] for p in palette}
    if item_by_cat.get("dress"):
        tags.append("一体式连衣裙")
    if item_by_cat.get("upper") and (item_by_cat.get("pants") or item_by_cat.get("skirt")):
        tags.append("上下装组合")
    if any(it["color"] == "蓝色" for it in item_by_cat.get("pants", [])):
        tags.append("牛仔感")
    if colors and colors <= NEUTRAL_COLORS:
        tags.append("黑白灰极简")
    warm = cool = 0.0
    for p in palette:
        hue = COLOR_HUE.get(p["color"])
        if hue is None:
            continue
        if 70 <= hue < 330:
            cool += p["ratio"]
        else:
            warm += p["ratio"]
    if warm > 0 and cool > 0 and min(warm, cool) >= 0.15:
        tags.append("冷暖撞色")
    elif warm > cool:
        tags.append("暖色调")
    elif cool > warm:
        tags.append("冷色调")
    if item_by_cat.get("bag"):
        tags.append("带包造型")
    if item_by_cat.get("hat") or item_by_cat.get("scarf"):
        tags.append("配饰点缀")
    return tags[:5]


# ---------- 导出 ----------
def garment_crops(image_rgb: np.ndarray, detections: list[dict], margin: float = 0.08):
    """把每件服装单独裁出来（可用于扩充数据集 / 报告插图）。"""
    out = []
    h, w = image_rgb.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = [float(v) for v in det["box"]]
        bw, bh = x2 - x1, y2 - y1
        x1 = int(max(0, x1 - bw * margin)); y1 = int(max(0, y1 - bh * margin))
        x2 = int(min(w, x2 + bw * margin)); y2 = int(min(h, y2 + bh * margin))
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        out.append((det, image_rgb[y1:y2, x1:x2].copy()))
    return out


def export_report(
    image_rgb: np.ndarray,
    detections: list[dict],
    analysis: dict,
    out_dir: Path,
    stem: str,
    result_img: np.ndarray | None = None,
) -> Path:
    """导出「单件裁剪图 + analysis.json + report.html」，返回报告 HTML 路径。"""
    out_dir = Path(out_dir)
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)

    def b64(arr: np.ndarray) -> str:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

    crops = garment_crops(image_rgb, detections)
    crop_records = []
    for idx, (det, crop) in enumerate(crops, start=1):
        name = f"{idx:02d}_{det.get('category', 'item')}.jpg"
        cv2.imwrite(str(out_dir / "crops" / name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        crop_records.append({
            "file": name, "label": f"{det['label']}", "score": round(float(det["score"]), 3),
            "src": b64(crop),
        })

    data = {
        "stem": stem,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "analysis": analysis,
        "crops": [{k: v for k, v in c.items() if k != "src"} for c in crop_records],
    }
    (out_dir / "analysis.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # 自包含 HTML 报告
    rows = "".join(
        f"<tr><td>{html.escape(it['name'])}</td><td>{html.escape(it['color'] or '-')}</td>"
        f"<td><span style='display:inline-block;width:14px;height:14px;background:{it['hex']};"
        f"border:1px solid #ccc;vertical-align:-2px'></span> {it['hex']}</td>"
        f"<td>{it['score']:.2f}</td></tr>"
        for it in analysis["items"]
    ) or "<tr><td colspan='4'>未识别到服装</td></tr>"

    swatches = "".join(
        f"<span class='sw' style='background:{c['hex']}' title='{html.escape(c['color'])} {c['hex']}'></span>"
        for c in ({"hex": _hex_of(image_rgb, it["box"]) , "color": it["color"]} for it in analysis["items"])
    )
    crop_html = "".join(
        f"<figure><img src='{c['src']}'><figcaption>{html.escape(c['label'])}"
        f"<br>{c['score']:.2f}</figcaption></figure>"
        for c in crop_records
    )
    main_img = f"<img class='main' src='{b64(result_img if result_img is not None else image_rgb)}'>"

    html_text = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>穿搭解析报告 - {html.escape(stem)}</title>
<style>
 body{{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:28px;color:#222;background:#fafafa}}
 h1{{font-size:22px;margin:0 0 6px}} .meta{{color:#777;font-size:13px;margin-bottom:18px}}
 .wrap{{display:flex;gap:20px;flex-wrap:wrap;align-items:flex-start}}
 .main{{max-width:420px;border-radius:10px;box-shadow:0 2px 10px rgba(0,0,0,.12)}}
 .card{{background:#fff;border-radius:10px;padding:14px 18px;box-shadow:0 2px 10px rgba(0,0,0,.08);flex:1;min-width:280px}}
 table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{border-bottom:1px solid #eee;padding:7px 6px;text-align:left}}
 th{{background:#f5f5f5}} .score{{font-size:34px;font-weight:700;color:#0a7}}
 .sw{{display:inline-block;width:26px;height:26px;border-radius:6px;margin-right:6px;border:1px solid #ddd}}
 figure{{display:inline-block;margin:6px 10px 6px 0;text-align:center;font-size:12px;color:#555}}
 figure img{{height:120px;border-radius:6px;display:block}}
 .tag{{display:inline-block;background:#eef6ff;color:#1565c0;border-radius:12px;padding:2px 10px;margin:2px 4px 2px 0;font-size:13px}}
</style></head><body>
<h1>穿搭解析报告</h1>
<div class="meta">{html.escape(stem)} · 生成于 {data['created']}</div>
<div class="wrap">
  <div>{main_img}</div>
  <div class="card">
    <div class="score">{analysis['overall']}<span style="font-size:14px;color:#888">/100 综合评分</span></div>
    <p>{html.escape(analysis['summary'])}</p>
    <p>{swatches}</p>
    <p>{''.join(f"<span class='tag'>{html.escape(t)}</span>" for t in analysis['style'])}</p>
  </div>
  <div class="card">
    <h3 style="margin:4px 0 8px">服装清单</h3>
    <table><tr><th>类别</th><th>主色</th><th>取色</th><th>置信度</th></tr>{rows}</table>
    <h3 style="margin:14px 0 8px">配色与版型</h3>
    <p>配色方案：{html.escape(analysis['harmony']['scheme'])}（{analysis['harmony']['score']} 分）</p>
    <p>版型判断：{html.escape(analysis['proportion'].get('label') or '未判断')}</p>
    <p>完整性：{analysis['structure']['completeness']} 分{'，缺 ' + '、'.join(analysis['structure']['missing']) if analysis['structure']['missing'] else '，上装/下装/鞋齐全'}</p>
  </div>
</div>
<div class="card" style="margin-top:18px">
  <h3 style="margin:4px 0 8px">单件服装裁剪</h3>
  {crop_html or '<p style="color:#888">无可裁剪的服装框</p>'}
</div>
</body></html>"""
    report_path = out_dir / "report.html"
    report_path.write_text(html_text, encoding="utf-8")
    return report_path


def archive_hard_case(
    image_rgb: np.ndarray,
    detections: list[dict],
    label_map: np.ndarray | None,
    out_dir: Path,
    stem: str,
    thr: float = 0.45,
) -> Path | None:
    """主动学习：把存在低置信度服装框的图片归档，方便后续人工标注 / 微调。"""
    low = [d for d in detections if d["score"] < thr]
    if not low:
        return None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = out_dir / f"{stem}.jpg"
    cv2.imwrite(str(img_path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    meta = {
        "stem": stem,
        "low_confidence": [
            {"label": d["label"], "score": round(float(d["score"]), 3), "box": [int(v) for v in d["box"]]}
            for d in low
        ],
        "note": "低置信度样本，已自动归档；人工修正框后可加入微调数据集",
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return img_path
