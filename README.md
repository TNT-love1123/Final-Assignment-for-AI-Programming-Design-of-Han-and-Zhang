# 基于预训练模型的时尚图像服装检测与解析演示系统

**课程：** 人工智能程序设计
**学院：** 计算机与人工智能学院
**成员一：** 张纯 / 2404300134（人工智能 12401）
**成员二：** 韩锦萍 / 2404300208（人工智能 12402）
**指导教师：** 杨凯

源代码仓库（公开）：`<在此填写 GitHub 仓库地址，例如 https://github.com/your-name/fashion-detector-parser>`

---

## 一、项目简介

本项目对应课程教材第 3 章“基础时尚智能技术”中的**服装检测**与**服装解析**内容，
对时尚图片完成端到端演示：

1. **目标检测**：使用 Faster R-CNN（ResNet-50-FPN）定位图像中的人物及背包、
   手提包、领带、雨伞等时尚相关目标，输出边界框与置信度；
2. **服装解析**：使用在人体解析数据上微调的 SegFormer（B2）对图像逐像素分类，
   分出上装、裤子、半身裙、连衣裙、鞋、包、帽子、围巾等 18 类区域；
3. **服装检测框导出**：把每类服装的分割掩码转成连通域并取外接矩形，得到真正
   贴在衣服上的“上装 / 裤子 / 连衣裙”检测框，并自动给出主色（如“连衣裙(紫色)”）；
4. **结果叠加可视化**：将检测框与解析掩码叠加到原图上，生成三联对比图与最终
   结果图，便于直观评估检测与解析效果。

> 说明：COCO 与 VOC 数据集中**没有服装类别**（COCO 只有 person / backpack /
> handbag / tie 等，VOC 只有 person 一个人体类），因此只用 torchvision 的
> Faster R-CNN + DeepLabV3 时，无论阈值怎么调都不可能框出“衣服、裤子、裙子”。
> 本版本保留 Faster R-CNN 做人物/配件检测，另外新增 SegFormer 人体解析模型
> 专门负责服装检测与解析。

输入一张时尚图片，即可输出同时带有服装检测框和服装区域解析结果的图片。

## 二、系统流程

```
时尚图片
   │
   ├─► 数据清洗 ───────────► 解码校验 / RGB 统一 / MD5 去重 / 统计报告 / 长边缩放
   │
   ├─► Faster R-CNN 检测 ──► 人物 / 背包 / 手提包 / 领带 边界框
   │
   ├─► SegFormer 服装解析 ─► 18 类逐像素标签（上装 / 裤子 / 连衣裙 / 鞋 / 包 …）
   │                          └─► 服装掩码 → 连通域 → 服装检测框 + 主色
   │
   └─► 可视化叠加 ────────► 三联对比图 / 最终结果图 / 总览拼图
```

## 三、目录结构

```
fashion-detector-parser/
├── app.py                   # 图形界面入口（Tkinter，可选）
├── main.py                  # 主程序入口（命令行调用）
├── requirements.txt         # Python 依赖清单
├── README.md                 # 项目说明（本文件）
├── src/
│   ├── __init__.py
│   ├── cleaner.py            # 数据清洗：解码校验、RGB 统一、MD5 去重、统计报告、缩放
│   ├── detector.py           # Faster R-CNN 人物 / 配件检测器封装
│   ├── garment.py            # SegFormer 服装解析 + 服装检测框导出（本项目改进点）
│   ├── segmenter.py          # DeepLabV3 人体分割封装（服装模型不可用时的回退方案）
│   └── visualize.py          # 检测框 / 掩码绘制与拼图工具
├── examples/                # 测试图片（5 张不同风格时尚照片）
│   ├── fashion1.jpg
│   ├── fashion2.jpg
│   ├── fashion3.jpg
│   ├── fashion4.jpg
│   └── fashion5.jpg
└── results/                 # 输出结果图片（运行后生成）
    ├── cleaning_report.csv    # 数据清洗报告（分辨率 / 通道 / 亮度 / MD5 / 是否保留）
    ├── *_composite.jpg       # 原图 / 检测 / 解析 三联对比图
    ├── *_result.jpg          # 检测框 + 分割掩码叠加的最终结果图
    └── overview.jpg          # 全部样例的网格总览拼图
```

## 四、运行环境

- Python 3.9 ~ 3.12
- 操作系统：Windows / macOS / Linux 均可
- 硬件：CPU 即可完成推理；有 NVIDIA GPU 并安装 CUDA 版 PyTorch 时会自动使用 GPU 加速
- 主要依赖：torch、torchvision、opencv-python-headless、Pillow、numpy、matplotlib，
  以及服装解析模型所需的 transformers、safetensors、huggingface_hub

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

图形界面基于 Python 自带的 Tkinter，无需额外安装依赖：

```bash
python app.py
```

界面操作：
- **打开图片**：选择本地时尚图片（也可直接选 `examples/` 中的样例）；
- **运行演示**：一键完成目标检测与语义分割，左侧显示原图 / 检测 / 解析三联对比图，右侧显示检测框与掩码叠加的最终结果；
- **批量处理 examples**：依次处理样例目录下全部图片；
- 结果图自动保存到 `results/`，顶部可调整置信度阈值。

### 3. 运行演示（方式二：命令行）

处理 `examples/` 目录下全部图片，结果写入 `results/`：

```bash
python main.py --input examples --output results
```

处理单张图片：

```bash
python main.py --input examples/fashion1.jpg --output results
```

调整检测置信度阈值（默认 0.5，低于该值的检测框被丢弃）：

```bash
python main.py --input examples --output results --score-thresh 0.6
```

> 首次运行时，torchvision 会自动下载 Faster R-CNN 的预训练权重（约 160 MB），
> transformers 会从 Hugging Face 下载 SegFormer 人体解析模型
> （`mattmdjaga/segformer_b2_clothes`，约 110 MB），之后缓存在本地，不再重复下载。
>
> 国内网络访问 Hugging Face 较慢时，可先设置镜像再运行：
>
> ```powershell
> $env:HF_ENDPOINT="https://hf-mirror.com"
> python app.py
> ```

### 4. 查看结果

运行结束后，在 `results/` 目录中查看：

- `fashionX_composite.jpg`：原图、服装检测、服装解析三联对比；
- `fashionX_result.jpg`：检测框与解析掩码叠加的最终效果图；
- `fashionX_result.jpg` 中的橙色框为服装框（上装/裤子/连衣裙/鞋/包…，
  括号内是自动识别的主色），绿色框为 Faster R-CNN 的人物/配件框；
- `overview.jpg`：全部样例的网格总览拼图。

## 六、关键实现说明

### 6.0 数据清洗（cleaner.py）

在检测与分割之前，对输入图片执行统一清洗与校验：

1. 强制解码打开图片，损坏或无法解码的样本予以剔除；
2. 统一转换为三通道 RGB，记录原始色彩模式，色彩模式异常的样本剔除；
3. 按文件字节 MD5 哈希去除内容重复的图片；
4. 统计分辨率、通道数与平均亮度，写入 CSV 清洗报告便于核查；
5. 等比缩放至长边不超过 640 像素，控制推理体积。

清洗报告字段：文件名、原始模式、宽度、高度、通道数、平均亮度、MD5、是否保留、剔除原因。

### 6.1 人物 / 配件检测（detector.py）

- 模型：`torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="COCO_V1")`；
- 输入为 RGB 图像张量（像素值归一化到 [0, 1]），模型输出 `boxes / scores / labels`；
- 保留置信度不低于阈值、且属于时尚相关类别的检测结果：
  `person`、`backpack`、`umbrella`、`handbag`、`tie`、`suitcase`、`bottle`；
- 检测框以绿色矩形绘制，标签栏显示类别名与置信度。

> COCO 的 80 类里没有任何服装类别，所以这一层只能给出“人物/配件”框，
> 不能给出“衣服”框——这是原版本“检测不到服装”的根本原因。

### 6.2 服装解析与服装检测（garment.py，核心改进）

- 模型：`transformers` 加载 `sayeed99/segformer_b3_clothes`
  （SegFormer-B3，在人体解析数据上微调，18 类：背景 / 帽子 / 头发 / 墨镜 /
  上装 / 半身裙 / 裤子 / 连衣裙 / 腰带 / 左鞋 / 右鞋 / 面部 / 左腿 / 右腿 /
  左臂 / 右臂 / 包 / 围巾）；
- **按人解析**：先用 Faster R-CNN 的人体框（置信度 ≥ 0.5、面积占比达标、
  最多保留面积最大的 8 个人）裁剪出每个人，再单独送入解析模型。
  人体在模型输入中的占比从“半张画面”提升到“几乎满幅”，小目标和多人场景
  的解析精度明显提高，也避免了不同人的服装被合成一个框；
- **推理**：`AutoImageProcessor` 预处理 → `logits` → 双线性上采样回裁剪图尺寸 →
  `softmax` 取 `argmax`，得到逐像素标签图与置信度图；默认开启
  **测试时增强（TTA）**：原图与水平翻转图各前向一次，两张概率图取平均后再
  `argmax`，相当于免费集成两个视角，边界与鞋子/裙摆更稳（实测 ATR 验证集
  mIoU 0.584 → 0.603，耗时约 2 倍，命令行可用 `--no-tta` 关闭）；
- **先验过滤**：每类服装按“连通域重心在人体框内的相对高度 + 相对人体面积”
  双阈值筛选，例如帽子只能出现在上部 30%、鞋子只能出现在下部 28% 以内，
  面积过小的碎块直接丢弃；帽子还必须与头发/面部区域有 ≥40% 的像素重合；
- **碎块合并**：一件衣服常被手臂、包遮挡成多块，因此上装/连衣裙/半身裙/
  裤子/腰带/围巾按“同一人只可能有一件”的假设取所有合格碎块的并集出框；
  鞋、包允许成对或多件，按相互包含关系合并；
- **类别冲突消解**：连衣裙与上装/半身裙按面积与包含关系互斥；裤子与半身裙
  在同一位置冲突时保留“面积×置信度”更大的那个；跨人体框的重复服装框按
  类别 + IoU 再去除一次；
- **置信度与主色**：框置信度取区域内该类概率均值，默认丢弃 <0.35 的框（界面
  可调）；颜色用掩码内“高置信核心像素”的色调直方图主峰估计，
  输出如“连衣裙(紫色)”“上装(白色)”。
- **精度精修（第二轮，专门治“识别不准”）**：
  1. *人体框去重*（`detector._dedupe_persons` / `garment._dedupe_person_boxes`）：
     低阈值下 Faster R-CNN 会对同一个人给出“全身框 + 上半身框 + 头部框”三层
     嵌套，导致同一件衣服被解析多次、位置漂移。按面积从大到小保留，
     包含率 >0.85 或 IoU >0.65 的视为同一人丢弃（阈值取严是为了不误合并
     合影中前后站立的两个人）；
  2. *几何校验闸门*（`GarmentParser._geom_filter`）：下装必须够长且起始于
     人体中部以下；鞋子必须落在人体底部且是小目标；帽子必须在上部且不明显
     比肩宽更宽；包不能过大、必须垂到腰线以下、不能与身上衣服大面积重合；
     腰带必须是窄条。位置与类别矛盾的框直接丢弃；
  3. *下装框紧致化*：半身裙/裤子上沿若高过上装下摆 12% 以上，把上沿裁剪到
     上装下摆处，避免“躯干被误并进裙子框”；
  4. *配饰专用阈值*：帽子/包的置信度门槛提到 0.55、围巾/腰带 0.50
     （`ACCESSORY_MIN_SCORE`），帽子还要求与头部重合 ≥40%、
     上沿贴近头顶、且宽明显大于高——花束、话筒、发饰这类竖长道具因此被排除；
  5. *腰带专项校验（第三轮）*：腰带必须是“横跨腰身”的长条——宽度 ≥ 人体框
     宽 25%、宽高比 ≥ 2、中心落在人体纵向 25%~78% 区间，否则判为衣服下摆
     缝隙或装饰线丢弃（实测去掉 2 个海报假腰带，15 张图总框 91 → 89）。

### 6.3 可视化（visualize.py）

- `draw_detections`：绘制检测框与置信度标签，支持每个框自带颜色
  （服装框橙色、人物框绿色）；
- `overlay_clothes`：把 18 类解析结果按配色叠加，服装类不透明度 0.5、
  人体部位 0.18，并对每类服装轮廓描边；
- `overlay_masks`：DeepLabV3 回退模式下的掩码叠加；
- `describe_clothes`：统计各类服装占画面比例，用于界面与终端输出；
- `build_composite` / `build_overview_grid`：三联对比图与网格总览图。

### 6.4 穿搭分析、报告导出与主动学习（outfit.py，创新模块）

在“检测 + 解析”之上再加一层**可解释的时尚分析**，全部由规则与颜色/几何统计完成，
**不需要额外训练任何模型**，因此在一节课的时间预算内即可完整演示：

1. **服装清单**：类别、主色名、十六进制取色、置信度、所属人物编号；
2. **调色板**：按各件服装的占比排序，给出这身搭配的主色卡（色块 + 色名）；
3. **配色协调度（0~100）**：把主色映射到色相环，按色相差判定
   同色系 / 邻近色 / 三角对比 / 互补撞色，附中文评语，例如
   “三角/对比配色（88 分）：中等色相差，有对比又不冲突，造型较有活力”；
4. **版型与比例**：用上装、裙腰/裤腰、鞋的相对纵向位置估计腰线，
   输出高腰 / 标准腰线 / 低腰，连衣裙按裙长占比输出短款 / 及膝 / 长款；
5. **风格标签**：由服装组合与冷暖色系推出“一体式连衣裙”“上下装组合”
   “牛仔感”“黑白灰极简”“冷暖撞色”“带包造型”“配饰点缀”等标签；
6. **完整性评分**：上装 / 下装 / 鞋是否齐全，缺项直接写进结论文本；
7. **一键导出**：`results/reports/<图片名>/` 下生成
   - `crops/`：每件服装的单件裁剪图（可直接做数据集素材）
   - `analysis.json`：完整结构化分析结果
   - `report.html`：自包含报告（图片内嵌 base64，双击即可看，不需要联网或服务器）
8. **主动学习闭环**：任一服装框置信度低于 0.45 时，自动把该图与低分框信息
   归档到 `results/hard_cases/`，人工修正后即可作为微调数据，形成
   “预测 → 挑错 → 回流数据 → 再训练”的闭环。

界面上的「穿搭分析 / 导出报告」按钮调用同一套逻辑：点击后弹出结果窗并
自动用默认浏览器打开 `report.html`；命令行模式下每张图处理完也会自动导出，
终端打印“穿搭分析: 综合评分 X/100；报告 -> report.html”。

> 局限：多人物合影目前按“整张图一套搭配”统计，若要逐人给报告，可按
> `person_id` 分组成多套清单，分析函数已保留该字段，改动量很小。

### 6.5 是否需要自己训练模型

**不需要。** 本项目三个模型全部使用预训练权重，开箱即用：

| 环节 | 模型 | 数据来源 | 是否需要训练 |
| --- | --- | --- | --- |
| 人物 / 配件检测 | Faster R-CNN ResNet50-FPN | COCO 预训练 | 否 |
| 服装解析（服装框来源） | SegFormer-B3 clothes（18 类） | 服装解析数据集预训练 | 否 |
| 回退分割 | DeepLabV3 ResNet50 | VOC 预训练 | 否 |
| 穿搭分析 / 配色 / 版型 / 评分 | 规则 + 颜色与几何统计 | 无需数据 | 否 |

如果后续想把“识别得更准”再推进一步，可以按下面任一路径微调（需要 GPU，
单个模型约 1~3 小时，CPU 上不建议）：

1. 数据：LIP（20 类人体解析）、ModaNet、DeepFashion2 任选其一，
   按本项目 18 类标签重映射（背景/帽子/头发/墨镜/上装/半裙/裤子/连衣裙/
   腰带/左鞋/右鞋/面部/左腿/右腿/左臂/右臂/包/围巾），或直接用
   `results/hard_cases/` 里累积的低置信度样本做增量标注；
2. 结构：沿用 `sayeed99/segformer_b3_clothes` 的网络与 18 类输出头，只做微调；
3. 关键代码（示意，需在有 GPU 的环境运行）：

```python
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
import torch

model = SegformerForSemanticSegmentation.from_pretrained(
    "sayeed99/segformer_b3_clothes", num_labels=18, ignore_mismatched_sizes=True)
processor = SegformerImageProcessor.from_pretrained("sayeed99/segformer_b3_clothes")
opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
model.train().cuda()
# dataset 每次返回 (image, mask[0..17]) —— mask 用最近邻缩放，避免标签插值出错
for image, mask in loader:
    inputs = processor(images=image, return_tensors="pt").to("cuda")
    logits = model(**inputs).logits
    loss = torch.nn.functional.cross_entropy(
        torch.nn.functional.interpolate(logits, size=mask.shape[-2:], mode="bilinear"),
        mask.cuda(), ignore_index=255)
    loss.backward(); opt.step(); opt.zero_grad()
```

4. 训练完把权重存成 `./weights/segformer_b3_clothes_ft`，运行时
   `python main.py --garment-model ./weights/segformer_b3_clothes_ft` 即可切换，
   界面代码不用改。

#### 6.5.1 用公开标注数据集微调（已经写好脚本：`finetune.py`）

公开数据集确实可以直接用来训练/微调，常用的几个：

| 数据集 | 类别数 | 与本项目的对齐情况 | 获取方式 |
| --- | --- | --- | --- |
| **ATR / ATR-18** | 18 | ✅ **完全一致**（背景/帽子/头发/墨镜/上装/半裙/裤子/连衣裙/腰带/左右鞋/面部/左右腿/左右臂/包/围巾），当前权重就是这套 18 类，**不用改任何代码** | 官方邮件申请；Kaggle、Hugging Face 上有镜像 |
| CIHP | 20 | 需把「外套/袜子/手套」等合并到上装/鞋，做一次标签重映射 | 官方邮件申请 |
| LIP | 20 | 同上，需重映射 | 官方邮件申请，HF 有镜像 |
| ModaNet | 13 类服装框 + 掩码 | 是“服装检测”标注（COCO 格式），适合练检测头，不是人体解析 | 官网/GitHub 公开 |
| Fashionpedia | 46 类服装属性 + 分割 | 类别更细（袖型、领型等），需重映射 | 官网申请 |

`finetune.py` 的用法（数据按 `images/` + `masks/` 放好即可）：

```bash
# 结构：data/atr/images/*.jpg   data/atr/masks/*.png（单通道 0~17，255=忽略）
python finetune.py --data-dir data/atr --epochs 8 --batch-size 4 \
    --crop-size 512 --out weights/segformer_b3_ft

# 训练完直接用它跑整个系统（GUI 也会读这个目录）
python main.py --input examples --output results --garment-model weights/segformer_b3_ft
```

脚本做的事：随机缩放/裁剪/翻转增强、忽略 255 标签、AdamW + 余弦退火、
按验证集 mIoU 保存最优权重、混精（有 CUDA 时自动开）、
每轮打印 loss 与 mIoU，最后把训练日志写进 `finetune_log.json`。
`--limit-steps N` 可只跑 N 步做冒烟测试（本项目已在 CPU 上用 4 张图跑通并验证
本地权重能被 `GarmentParser` 正常加载）。

**硬件门槛（重要）**：SegFormer-B3 约 47M 参数，CPU 单步数十秒，训练不现实。
可用免费 GPU：Colab 免费 T4、Kaggle 每周 30 小时 T4/P100。以 ATR 约 1.7 万张图
为例，T4 上 1 个 epoch 约 10~15 分钟，8 个 epoch 约 1.5~2 小时。

**收益与风险**：在自己场景（手机穿搭照）上微调 ATR，通常能把边界贴合度、
半身像、遮挡情况改善 3~8 个 mIoU 点；但数据量少、类别极不均衡（腰带、围巾
样本很少）时容易过拟合，务必留出验证集并看 mIoU 是否真的涨。

#### 6.5.2 半小时速成版（小样本微调，`prepare_dataset.py` + `finetune.py`）

如果想在半小时内跑完一次“真正用公开标注数据训练”的全流程，走这条：
数据集不申请、不下载整包，直接从 Hugging Face 抽一个小批次
（`mattmdjaga/human_parsing_dataset`，ATR 系 18 类，与当前模型标签完全一致）。

| 步骤 | 做什么 | 用时 |
| --- | --- | --- |
| 1 | Colab 新建笔记本 → 运行时选 **T4 GPU** → 上传本项目 zip 并解压 | 5 分钟 |
| 2 | `pip install -r requirements.txt pyarrow`（国内加清华源） | 3 分钟 |
| 3 | `python prepare_dataset.py --out data/atr --max-samples 800`（下载 1 个分片约 376 MB，导出 800+80 张） | 5~8 分钟 |
| 4 | `python finetune.py --data-dir data/atr --epochs 2 --batch-size 4 --crop-size 384 --out weights/segformer_b3_ft` | 10~12 分钟 |
| 5 | 把 `weights/segformer_b3_ft` 下载回本地，`python main.py --input examples --output results --garment-model weights/segformer_b3_ft` 验证 | 3 分钟 |

预期收益：验证集 mIoU 提升 **1~3 个点**（800 张 × 2 epoch 只够“适配风格/域”，
想要明显提升仍需 6.5.1 的全量训练）。

检查脚本是否正常：先用 30 张做冒烟测试，几十秒即可跑完。

```bash
python prepare_dataset.py --out data/tiny --max-samples 20 --val-samples 8
python finetune.py --data-dir data/tiny --out /tmp/ft_test \
    --epochs 1 --batch-size 1 --crop-size 256 --limit-steps 2 --workers 0 --device cpu
```

本项目已用上述方式验证过：导出的标签分布正常（0~17 全覆盖），
原版权重在验证样本上 mIoU ≈ 0.61，`finetune.py` 训练/评估/保存/回读全流程可跑通。

结论：**答辩演示与提交版本用现在的预训练方案就够**；微调属于“如果老师追问
精度还能怎么提升”时的加分项，不是完成本次创新的必要条件。

## 七、演示结果

| 样例 | 服装检测框（橙框，括号内为主色，数字为置信度） | 穿搭分析综合评分 |
| --- | --- | --- |
| fashion1.jpg | 连衣裙(紫色) 0.93、帽子(棕色) 0.87 | 80（长款连衣裙、三角对比配色） |
| fashion2.jpg | 连衣裙(红色) 0.88 | 77 |
| fashion3.jpg | 上装(白色) 0.94、半身裙(棕色) 0.94、鞋子(棕色) 0.41 | 87（标准腰线、基础色搭配） |
| fashion4.jpg | 上装(黑色) 0.97、裤子(黑色) 0.96、包(黑色) 0.62 | 76 |
| fashion5.jpg | 连衣裙(蓝色) 0.95 | 79 |
| 多人合影（13 件） | 每人一套 上装 / 裤子 / 鞋子，不跨人串框 | 85 |
| 多人合影（28 件） | 6~7 人，上装 / 裤子 / 鞋子 / 包 | 85 |

每张图的详细穿搭报告见 `results/reports/<图片名>/report.html`，
低置信度样本会自动出现在 `results/hard_cases/`。

结果总览拼图如下（每格从左到右依次为原图、服装检测、服装解析）：

![检测与解析结果总览](results/overview.jpg)

更多结果图片见 `results/` 目录。

## 八、不足与改进方向

1. 人体解析模型在全身正/侧面照片上最稳定，半身特写、强遮挡、极小目标仍会漏检；
2. 多人场景下“同一个人身上的碎块合并”依赖框的包含率，人物重叠紧密时可能出现
   跨人合并，可改用人体实例分割（如 Mask R-CNN 人物掩膜）先分人再解析；
3. 主色识别只用“高置信像素的色调直方图主峰”，图案、渐变、强反光服装的
   颜色描述仍会偏差，可换成聚类主色或服装属性分类模型；
4. 穿搭分析目前按“一张图一套搭配”统计，多人合影需要按 `person_id` 拆成
   多套清单再逐人评分；
5. 后续可接入关键点检测与属性预测（版型、风格、季节），逐步形成完整的时尚
   智能分析流程。

## 九、上传到 GitHub 公开仓库的方法

1. 在 GitHub 网页端新建一个 Public 仓库（例如命名 `fashion-detector-parser`）；
2. 在本项目根目录执行：

```bash
git init
git add .
git commit -m "基于预训练模型的时尚图像服装检测与解析演示系统"
git branch -M main
git remote add origin https://github.com/<你的用户名>/fashion-detector-parser.git
git push -u origin main
```

3. 推送成功后，将仓库地址回填到本 README 顶部、课程论文与答辩 PPT 中。
