# 基于预训练模型的时尚图像服装检测与解析演示系统

**课程：** 人工智能程序设计
**学院：** 计算机与人工智能学院
**成员一：** 张纯 / 2404300134（人工智能 12401）
**成员二：** 韩锦萍 / 2404300208（人工智能 12402）
**指导教师：** 杨凯

源代码仓库（公开）：https://github.com/TNT-love1123/Final-Assignment-for-AI-Programming-Design-of-Han-and-Zhang

---

## 一、项目简介

本项目对应课程教材第 3 章“基础时尚智能技术”中的**服装检测**与**服装解析**内容，
对时尚图片完成端到端演示：

1. **目标检测**：使用 Faster R-CNN（ResNet-50-FPN，COCO 预训练）定位人物及背包、
   手提包、领带、雨伞等时尚相关目标，输出边界框与置信度；
2. **服装解析**：使用 SegFormer-B3（`sayeed99/segformer_b3_clothes`）逐像素分类，
   分出上装、裤子、半身裙、连衣裙、鞋、包、帽子、围巾等 18 类区域；
3. **服装检测框导出**：把每类服装的掩码转成连通域并取外接矩形，得到真正贴在
   衣服上的“上装 / 裤子 / 连衣裙”检测框，同时给出主色（如“连衣裙(紫色)”）；
4. **穿搭分析（创新模块）**：输出服装清单、调色板、配色协调度、腰线位置、
   风格标签与综合评分，并导出自包含 HTML 报告；
5. **结果可视化**：检测框与解析掩码叠加到原图，生成三联对比图与总览拼图。

> 说明：COCO 与 VOC 数据集中**没有服装类别**（COCO 只有 person / backpack /
> handbag / tie 等，VOC 只有 person 一个人体类），因此只用 torchvision 的
> Faster R-CNN + DeepLabV3 时，无论阈值怎么调都不可能框出“衣服、裤子、裙子”。
> 本版本保留 Faster R-CNN 做人物/配件检测，另外引入 SegFormer-B3 人体解析模型
> 专门负责服装检测与解析。

## 二、系统流程

```
时尚图片
   │
   ├─► 数据清洗 ───────────► 解码校验 / RGB 统一 / MD5 去重 / 统计报告 / 长边缩放
   │
   ├─► Faster R-CNN 检测 ──► 人物 / 背包 / 手提包 / 领带 边界框（并按人去重）
   │
   ├─► SegFormer-B3 按人解析 ► 18 类逐像素标签
   │                          └─► 服装掩码 → 连通域 → 服装检测框 + 主色
   │
   ├─► 后处理 ─────────────► 先验过滤 / 碎块合并 / 类别冲突消解 / 几何校验
   │
   └─► 可视化与报告 ───────► 三联对比图 / 结果图 / 总览拼图 / 穿搭分析报告
```

## 三、目录结构

```
fashion-detector-parser/
├── app.py                   # 图形界面入口（Tkinter，1120×720）
├── main.py                  # 主程序入口（命令行调用，支持 --no-tta 等参数）
├── finetune.py              # 可选：SegFormer 微调脚本（需 GPU，默认不跑）
├── prepare_dataset.py       # 可选：从 Hugging Face 导出小额 ATR 数据集
├── requirements.txt         # Python 依赖清单
├── README.md                # 项目说明（本文件）
├── 启动GUI.bat              # Windows 一键启动图形界面
├── src/
│   ├── __init__.py
│   ├── cleaner.py            # 数据清洗：解码校验、RGB 统一、MD5 去重、统计报告、缩放
│   ├── detector.py           # Faster R-CNN 人物 / 配件检测 + 人体框去重
│   ├── garment.py            # SegFormer-B3 按人解析 + 服装框导出（核心改进）
│   ├── outfit.py             # 穿搭分析、HTML 报告导出、困难样本归档（创新模块）
│   ├── segmenter.py          # DeepLabV3 人体分割（服装模型不可用时的回退方案）
│   └── visualize.py          # 检测框 / 掩码绘制与拼图工具
├── examples/                # 测试图片 15 张（单人、多人合影、海报插画）
└── results/                 # 运行输出
    ├── cleaning_report.csv    # 数据清洗报告
    ├── *_composite.jpg       # 原图 / 检测 / 解析 三联对比图
    ├── *_result.jpg          # 检测框 + 掩码叠加的最终结果图
    ├── overview.jpg          # 全部样例的网格总览拼图
    ├── reports/<图片名>/      # 每张图的穿搭分析
    │   ├── analysis.json     # 结构化分析结果
    │   ├── crops/            # 单件服装裁剪图
    │   └── report.html       # 自包含报告（图片内嵌，双击即看）
    └── hard_cases/           # 低置信度样本，用于主动学习回流
```

## 四、运行环境

- Python 3.9 ~ 3.12
- 操作系统：Windows / macOS / Linux 均可
- 硬件：CPU 即可完成推理；有 NVIDIA GPU 并安装 CUDA 版 PyTorch 时会自动加速
- 主要依赖：torch、torchvision、opencv-python-headless、Pillow、numpy、matplotlib，
  以及解析模型所需的 transformers、safetensors、huggingface_hub

## 五、安装与运行步骤

### 1. 准备 Python 环境（建议使用虚拟环境）

Windows（PowerShell）：

```powershell
python -m venv venv
.\venv\Scripts\activate
```

macOS / Linux：

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 运行演示（方式一：图形界面，推荐用于答辩演示）

图形界面基于 Python 自带的 Tkinter，无需额外依赖：

```bash
python app.py
```

界面操作：
- **打开图片**：选择本地图片（也可直接选 `examples/` 中的样例）；
- **运行演示**：一键完成检测与解析，左侧显示三联对比图，右侧显示最终结果；
- **批量处理 examples**：依次处理样例目录下全部图片；
- **穿搭分析 / 导出报告**：弹出分析结果并自动用浏览器打开 `report.html`；
- 顶部可调整检测置信度阈值与服装置信度阈值。

### 4. 运行演示（方式二：命令行）

```bash
# 处理 examples 下全部图片
python main.py --input examples --output results

# 处理单张图片
python main.py --input examples/fashion1.jpg --output results

# 调整人物检测阈值（默认 0.5）与关闭测试时增强（TTA）
python main.py --input examples --output results --score-thresh 0.6 --no-tta
```

> 首次运行会自动下载预训练权重：Faster R-CNN 约 160 MB（torchvision 下载），
> SegFormer-B3 clothes 约 440 MB（Hugging Face 下载），之后缓存本地。
>
> 国内网络较慢时先设镜像：
>
> ```powershell
> $env:HF_ENDPOINT="https://hf-mirror.com"
> python app.py
> ```

### 5. 查看结果

- `fashionX_composite.jpg`：原图、服装检测、服装解析三联对比；
- `fashionX_result.jpg`：橙色框为服装框（括号内是自动识别的主色），
  绿色框为 Faster R-CNN 的人物/配件框；
- `overview.jpg`：全部样例的网格总览拼图；
- `reports/<图片名>/report.html`：逐图穿搭分析报告（双击打开，无需联网）。

## 六、关键实现说明

### 6.0 数据清洗（cleaner.py）

1. 强制解码打开图片，损坏或无法解码的样本剔除；
2. 统一转换为三通道 RGB，记录原始色彩模式，模式异常剔除；
3. 按文件字节 MD5 去除内容重复图片；
4. 统计分辨率、通道数、平均亮度，写入 CSV 清洗报告；
5. 等比缩放至长边不超过 640 像素，控制推理体积。

### 6.1 人物 / 配件检测（detector.py）

- 模型：`torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="COCO_V1")`；
- 保留置信度达标且属于时尚相关类别的结果：
  `person`、`backpack`、`umbrella`、`handbag`、`tie`、`suitcase`、`bottle`；
- **人体框去重**（`_dedupe_persons`）：低阈值下同一人会被重复检出
  “全身框 + 上半身框 + 头部框”，按面积从大到小保留，包含率 >0.85 或
  IoU >0.65 的视为同一人丢弃（阈值取严是为了不误合并合影中的两个人）。

### 6.2 服装解析与服装检测（garment.py，核心改进）

- 模型：`sayeed99/segformer_b3_clothes`（SegFormer-B3，18 类：背景 / 帽子 / 头发 /
  墨镜 / 上装 / 半身裙 / 裤子 / 连衣裙 / 腰带 / 左鞋 / 右鞋 / 面部 / 左腿 /
  右腿 / 左臂 / 右臂 / 包 / 围巾）；
- **按人解析**：先用人体框裁剪出每个人（置信度 ≥0.5、面积达标、最多 8 人），
  再单独送入解析模型。人体在输入中的占比从“半张画面”提升到“几乎满幅”，
  多人场景也不会把不同人的衣服合成一个框；
- **推理**：`AutoImageProcessor` → `logits` → 上采样 → `softmax` 取 `argmax`；
  默认开启**测试时增强（TTA）**：原图与水平翻转图各前向一次、概率图取平均，
  实测 ATR 验证集 mIoU 0.584 → 0.603（耗时约 2 倍，`--no-tta` 可关）；
- **先验过滤**：按“连通域重心在人体框内的相对高度 + 相对面积”双阈值筛选，
  如帽子只能在上部 30%、鞋子只能在下部 28%，且帽子须与头发/面部重叠 ≥40%；
- **碎块合并**：一件衣服常被手臂或包遮挡成多块，上装/连衣裙/半身裙/裤子/
  腰带/围巾按“同一人只可能有一件”取并集出框；鞋、包允许成对，按包含关系合并；
- **类别冲突消解**：连衣裙与上装/半身裙互斥；裤子与半身裙冲突时保留
  “面积×置信度”更大者；跨人重复框按类别 + IoU 再去除一次；
- **几何校验**（`_geom_filter`）：下装须够长且起始于人体中部以下；鞋须在底部
  且为小目标；帽子须在上部且不比肩宽过宽；包不能过大、须垂到腰线以下；
  腰带须为窄长条（宽 ≥ 人体宽 25%、宽高比 ≥ 2、中心在纵向 25%~78%）；
- **下装紧致化**：半身裙/裤子上沿高过上装下摆 12% 以上时裁到上装下摆，
  避免躯干被误并进裙子框；
- **置信度与主色**：框置信度取区域内该类概率均值，默认丢弃 <0.35 的框；
  颜色由掩码内高置信核心像素的色调直方图主峰估计。

### 6.3 可视化（visualize.py）

- `draw_detections`：绘制检测框与标签，支持每框自带颜色（服装橙、人物绿）；
- `overlay_clothes`：18 类解析结果配色叠加，服装类不透明度 0.5、人体部位 0.18；
- `overlay_masks`：DeepLabV3 回退模式下的掩码叠加；
- `describe_clothes`：统计各类服装占画面比例；
- `build_composite` / `build_overview_grid`：三联对比图与网格总览图。

### 6.4 穿搭分析、报告导出与主动学习（outfit.py，创新模块）

在“检测 + 解析”之上再加一层可解释的时尚分析，全部由规则与颜色/几何统计完成，
不需要额外训练模型：

1. **服装清单**：类别、主色名、十六进制取色、置信度、所属人物编号；
2. **调色板**：按占比排序输出主色卡；
3. **配色协调度（0~100）**：主色映射色相环，按色相差判定同色系 / 邻近色 /
   三角对比 / 互补撞色，并给出中文评语；
4. **版型与比例**：用上装、裙腰/裤腰、鞋的纵向位置估计腰线，输出高腰 / 标准 /
   低腰，连衣裙按裙长占比判短款 / 及膝 / 长款；
5. **风格标签**：如“一体式连衣裙”“上下装组合”“牛仔感”“黑白灰极简”
   “冷暖撞色”“带包造型”“配饰点缀”；
6. **完整性评分**：上装 / 下装 / 鞋是否齐全，缺项写入结论文本；
7. **一键导出**：`results/reports/<图片名>/` 下生成 `crops/`、`analysis.json`、
   `report.html`（自包含，图片内嵌 base64）；
8. **主动学习闭环**：任一服装框置信度低于 0.45 时自动把图与低分框信息归档到
   `results/hard_cases/`，人工修正后即可作为微调数据。

> 局限：多人合影目前按“整张图一套搭配”统计，若要逐人给报告，可按
> `person_id` 分组，分析结果中已保留该字段。

### 6.5 是否需要自己训练模型

**不需要。** 全部使用预训练权重，开箱即用：

| 环节 | 模型 | 数据来源 | 是否需要训练 |
| --- | --- | --- | --- |
| 人物 / 配件检测 | Faster R-CNN ResNet50-FPN | COCO 预训练 | 否 |
| 服装解析（服装框来源） | SegFormer-B3 clothes（18 类） | 人体解析数据预训练 | 否 |
| 回退分割 | DeepLabV3 ResNet50 | VOC 预训练 | 否 |
| 穿搭分析 / 配色 / 版型 / 评分 | 规则 + 颜色与几何统计 | 无需数据 | 否 |

如后续还要把精度再推进一步，`finetune.py` 已写好完整微调流程（数据按
`images/` + `masks/` 放置，单通道 0~17、255 为忽略）：

```bash
python prepare_dataset.py --out data/atr --max-samples 800   # 可选：小额数据导出
python finetune.py --data-dir data/atr --epochs 8 --batch-size 4 \
    --crop-size 512 --out weights/segformer_b3_ft
python main.py --input examples --output results --garment-model weights/segformer_b3_ft
```

脚本包含随机缩放/裁剪/翻转增强、忽略 255 标签、AdamW + 余弦退火、按验证集
mIoU 保存最优权重、CUDA 混精、日志落盘；已在 CPU 上用小样本跑通
“训练 → 评估 → 保存 → 回读”全流程。SegFormer-B3 约 47M 参数，完整训练需 GPU
（Colab T4 约 1.5~2 小时/8 epoch），本次提交版本不依赖微调结果。

## 七、演示结果

15 张样例（单人、多人合影、海报插画）共输出 **89 个服装框**：

| 样例 | 服装检测框（橙框，括号内为主色，数字为置信度） | 穿搭综合评分 |
| --- | --- | --- |
| fashion1.jpg | 连衣裙(紫色) 0.98、帽子(棕色) 0.88、鞋子(红色) 0.36 | 86（长款连衣裙、三角对比配色） |
| fashion2.jpg | 上装(红色) 0.74（半身照，缺下装与鞋） | 62 |
| fashion3.jpg | 半身裙(棕色) 0.92、上装(白色) 0.91、鞋子(棕色) 0.46 | 87（低腰/长上装、基础色） |
| fashion4.jpg | 上装(黑色) 0.96、裤子(黑色) 0.95 | 77（黑白灰极简） |
| fashion5.jpg | 连衣裙(蓝色) 0.90 | 78 |
| 多人合影（11 件） | 每人一套 上装 / 裤子 / 鞋子，不跨人串框 | 84 |
| 多人合影（21 件） | 5 人左右，上装 / 裤子 / 鞋子 | 84 |
| 多人合影（29 件） | 7 人左右，上装 / 裤子 / 鞋子 | 84 |

改造前后的对比：海报图原有 4 个框（含假帽子、假腰带），改造后只保留
上装(蓝色) 0.93、半身裙(蓝色) 0.83，全部样例总框数 91 → 89。

逐图报告见 `results/reports/<图片名>/report.html`，低置信度样本自动出现在
`results/hard_cases/`。

结果总览拼图（每格从左到右依次为原图、服装检测、服装解析）：

![检测与解析结果总览](results/overview.jpg)

## 八、不足与改进方向

1. 解析模型在全身正/侧面照上最稳定，半身特写、强遮挡、极小目标仍会漏检；
2. 多人紧密重叠时碎块合并可能跨人，可先用人体实例分割（如 Mask R-CNN 掩膜）
   分人再解析；
3. 主色只取高置信像素的色调直方图主峰，图案、渐变、强反光服装仍会偏差，
   可换成聚类主色或服装属性分类模型；
4. 穿搭分析按“一张图一套搭配”统计，多人合影需按 `person_id` 拆分评分；
5. 后续可接入关键点与属性预测（版型、风格、季节），形成完整时尚智能流程。

## 九、仓库与提交说明

- 公开仓库：https://github.com/TNT-love1123/Final-Assignment-for-AI-Programming-Design-of-Han-and-Zhang
- 仓库内只包含程序本体与运行结果（`examples/`、`results/`），
  课程论文与答辩 PPT 单独提交，不在仓库中。

如需把本地最新版本重新推送：

```bash
git init
git add .
git commit -m "基于预训练模型的时尚图像服装检测与解析演示系统"
git branch -M main
git remote add origin https://github.com/TNT-love1123/Final-Assignment-for-AI-Programming-Design-of-Han-and-Zhang.git
git push -u origin main --force
```
