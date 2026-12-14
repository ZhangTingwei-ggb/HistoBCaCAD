# H&E 组织分割操作手册（CSWin-L＋UPerHead）

本机已配置好环境。**预测新切片可直接使用 [已训练的 best.pt](he_runs/same_data_v1/training/best.pt)，无需重新训练。** 这份权重用自动 mask 训练，只输出“其他”和“肿瘤候选区域”。DCIS／浸润癌三分类需要医生区域标注和单独训练的权重。

## 常用命令速查

先在终端进入项目根目录。下文所有命令均从此目录执行，示例中的 `/path/to/` 和 `/data/` 请替换为实际路径。

```bash
cd /media/linjiatai/086399513677BED71/zhang/model/HistoBCaCAD
```

| 目的 | 位置 |
|---|---|
| 首次安装、检查 GPU、下载作者权重 | [环境和权重](#setup) |
| 训练、验证、测试或运行完整流程 | [分阶段运行](#stages) |
| 新开一次训练，改轮数、学习率和显存 | [创建实验与训练参数](#train) |
| 用训练好的模型预测一张或多张 H&E 切片 | [整片推理](#infer) |
| 找权重、读指标、看分割图或导入 QuPath | [查看结果](#results) |
| 导入医生标注，训练 DCIS／浸润癌 | [三分类流程](#doctor) |
| 排查报错、检查安装 | [排错与测试](#troubleshoot) |

### 本机目录

| 路径 | 内容 |
|---|---|
| `segmentation_model/run_he.sh` | 统一入口 |
| `segmentation_model/he_pipeline/` | 数据校验、标注导入、训练、WSI 推理代码 |
| `segmentation_model/he_configs/` | smoke、同数据基线、三分类及标注 CSV 示例 |
| `segmentation_model/requirements_he.txt` | CSWin H&E 子项目依赖 |
| `checkpoints/bcaseg_latest.pth` | HistoBCaCAD 作者的公开二分类分割权重 |
| `segmentation_model/he_runs/smoke_binary_v1/` | 16／8／8 张 H&E smoke 完整训练与 WSI 输出 |
| `segmentation_model/he_runs/same_data_v1/` | 当前二分类基线，训练／验证／测试为 128／48／48 块，使用 [baseline_same_data.json](he_configs/baseline_same_data.json) |
| `/media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/train/he_tissue_smoke_v1/` | 224 张共用 H&E／自动二分类 mask 数据集，病例分组沿用 H&E 基线 |

程序把配置和命令行中的相对路径解析到仓库根目录。每个运行目录会保存实际使用的 `config.json`。改训练设置或换数据时用新的 `run_dir`，预测新切片时用新的 `--output-dir`。

<a id="setup"></a>
## 1. 环境和权重

本机 `.venv` 复用 `core` 环境中的 PyTorch 2.1.2+cu121 和 torchvision 0.16.2。`run_he.sh` 默认使用 `.venv/bin/python`，可用环境变量 `HE_PYTHON` 指定其他解释器。以下两条命令检查 CUDA 和依赖。

```bash
.venv/bin/python -c 'import torch, mmcv, timm, einops, rasterio, openslide; print("torch",torch.__version__,"CUDA",torch.version.cuda,"CUDA可用",torch.cuda.is_available(),"MMCV",mmcv.__version__)'
.venv/bin/python -m pip check
```

以下安装命令适用于新机器或全新虚拟环境。系统需要 OpenSlide 动态库，Debian／Ubuntu 常用包名为 `libopenslide0`。

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/python -m pip install -r segmentation_model/requirements_he.txt
.venv/bin/python -c 'import torch, mmcv; print(torch.__version__, mmcv.__version__, torch.cuda.is_available())'
```

本机已有作者分割权重。下列命令用于首次下载或再次核对大小和 SHA-256。下载目标固定为 `checkpoints/bcaseg_latest.pth`，约 2.49 GB。

```bash
PYTHONPATH=segmentation_model .venv/bin/python -m he_pipeline.download_weights
```

| 文件 | 用途 |
|---|---|
| `checkpoints/bcaseg_latest.pth` | 训练配置中的 `initial_checkpoint`，用于初始化二分类或迁移到三分类 |
| `segmentation_model/he_runs/same_data_v1/training/best.pt` | 本机已微调的二分类模型，可直接传给推理命令的 `--checkpoint` |

`--stage infer` 读取本项目保存的 `best.pt`，会校验模型结构、输入模态和类别。作者原始 `.pth` 的元数据格式不同，请用于训练初始化。迁移到其他机器时要另行复制所需的数据或 `best.pt`，并更新配置中的本机绝对路径。

<a id="stages"></a>
## 2. 运行完整流程或单个阶段

本机已完成 `baseline_same_data.json` 的 3 轮训练和 `2617951-1.svs` 整片推理。直接重复以下命令时，程序会复用已完成的阶段。**想从第一轮重新训练，按[第 4 节](#train)创建新配置。**

```bash
bash segmentation_model/run_he.sh \
  --config segmentation_model/he_configs/baseline_same_data.json
```

按需单独运行以下各阶段。训练轮数、学习率和批量大小在 JSON 里设置。

```bash
# 校验图像、mask、类别和分组
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/baseline_same_data.json --stage validate

# 训练、按验证集选取 best.pt、测试图块并生成对照图
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/baseline_same_data.json --stage train

# 使用该配置对应的 best.pt 和 demo_wsi 做整片推理
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/baseline_same_data.json --stage infer
```

`--stage validate` 只检查数据。测试图块的评价由 `train` 阶段完成，当前 CLI 没有单独的 `--stage test`。省略 `--stage` 时执行 `all`，依次运行 `train` 和 `infer`，最后生成 `summary.json`。单独运行 `train` 无需提供可访问的 `demo_wsi`。

## 3. 快速检查与训练进度

小样本配置 [smoke_binary.json](he_configs/smoke_binary.json) 训练时选用 16／8／8 块、512 px、2 轮。`validate` 会检查清单内全部 224 块，抽样只在训练阶段生效。需要验证实际训练时复制配置并改用新的 `run_dir`。省略 `--stage` 还会处理整张切片。

```bash
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/smoke_binary.json --stage validate
```

查看运行状态、已完成轮次的损失和验证指标。查询其他实验时替换目录名。

```bash
cat segmentation_model/he_runs/same_data_v1/status.json
cat segmentation_model/he_runs/same_data_v1/training/history.json
nvidia-smi
```

`status.json` 记录最近一次执行的阶段及状态。`all` 成功后还会生成 `summary.json`。遇到异常时查 `failure.json` 和终端日志。训练中断且还没有 `training/result.json` 时，重跑会从初始化权重重新开始。当前 `best.pt` 只保存模型和元数据，不含优化器状态。

<a id="train"></a>
## 4. 创建新训练实验与修改参数

### 用本机 224 块数据重新训练

下例创建 `my_binary_v1.json`，复用原有数据和作者权重，在新目录训练 3 轮。文件创建模式 `x` 会保留已有同名配置。再次新开实验时，请在下列命令里统一更换 `my_binary_v1`。

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

configs = Path('segmentation_model/he_configs')
config = json.loads((configs / 'baseline_same_data.json').read_text())
config['run_dir'] = 'segmentation_model/he_runs/my_binary_v1'
config['training'].update(epochs=3, batch=1, learning_rate=1e-5)
with (configs / 'my_binary_v1.json').open('x') as output:
    json.dump(config, output, indent=2)
PY

bash segmentation_model/run_he.sh --config segmentation_model/he_configs/my_binary_v1.json --stage train
```

新权重位于 `segmentation_model/he_runs/my_binary_v1/training/best.pt`。训练成功后可以继续运行 `--stage infer`。若要连同整片推理一起运行，把上面最后一行的 `--stage train` 换成 `--stage all`。

### 配置文件参考

使用其他数据集时可按下面的 JSON 调整路径和参数。这里的 20 轮仅演示如何改轮数。

```json
{
  "input_modality": "HE",
  "classes": ["other", "tumor_region"],
  "data": "/path/to/he_dataset",
  "run_dir": "segmentation_model/he_runs/my_binary_v1",
  "initial_checkpoint": "checkpoints/bcaseg_latest.pth",
  "seed": 20261214,
  "training": {
    "epochs": 20,
    "image_size": 512,
    "batch": 1,
    "workers": 0,
    "learning_rate": 0.00001,
    "memory_fraction": 0.55,
    "gradient_checkpointing": true,
    "train_limits": {"train": 0, "val": 0, "test": 0}
  },
  "demo_wsi": "/path/to/held_out_HE.svs",
  "inference": {
    "mpp": 1.0,
    "mask_mpp": 2.0,
    "tile_size": 512,
    "margin": 64,
    "memory_fraction": 0.4
  }
}
```

| 参数 | 用途及约束 |
|---|---|
| `input_modality` | 固定 `HE`。本入口不接收 IHC。 |
| `classes` | 二分类按 `other, tumor_region` 排列。三分类按 `other, DCIS, IBC` 排列，依次对应 mask 的 0／1／2。 |
| `data` | 含 `dataset.json`、`manifest.csv` 及 `images/{train,val,test}`、`masks/{train,val,test}` 的数据根目录。 |
| `run_dir` | 每个独立实验使用不同的输出目录。配置、类别或数据不可混在同一路径。 |
| `initial_checkpoint` | 训练初始权重。用作者的二分类权重初始化三分类时，仅重新初始化主头和辅助头的类别输出层。 |
| `seed` | 固定 Python、NumPy、PyTorch 的随机种子。 |
| `training.epochs` | 训练轮数。小样本配置为 2，当前基线为 3。可根据验证集表现调整。 |
| `training.image_size` | 输入图块边长，单位 px。建议为 32 的整数倍，当前使用 512。 |
| `training.batch` | 每批图块数。本机 RTX 4090 使用 1。 |
| `training.workers` | DataLoader 读取数据的子进程数。本机使用 `0`，即由主进程读取。 |
| `training.learning_rate` | AdamW 初始学习率。当前小样本作者权重微调示例为 `1e-5`。正式数据应通过验证集调整。 |
| `training.memory_fraction` | PyTorch 为本进程设置的显存占比上限，取值 `0 < 值 ≤ 1`。`0.55` 表示上限为设备总显存的 55%。 |
| `training.gradient_checkpointing` | 以反向重算换显存。当前大模型建议 `true`。 |
| `training.train_limits` | 分别限制 `train`、`val`、`test` 的图块数。`0` 表示使用该集合的全部图块。子集按病例和切片轮转抽取。 |
| `demo_wsi` | 若执行默认 `all`，训练完成后用于 WSI 推理的 H&E SVS/TIFF。单独训练阶段不读取 WSI。 |
| `inference.mpp` | 推理目标的 µm/px，必须参考原始 WSI 的 openslide MPP 和训练分辨率。 |
| `inference.mask_mpp` | 输出 mask 的像素尺寸，单位 µm/px。`2.0` 表示每个像素覆盖 2×2 µm。值越小，输出图像越大。 |
| `inference.tile_size` | 模型推理正方形图块边长 px，当前 512。 |
| `inference.margin` | 单侧裁掉的边缘像素，须满足 `0 ≤ margin < tile_size / 2`。512 的图块配 64 的边缘时，每块贡献中心 384×384 像素。 |
| `inference.memory_fraction` | 推理进程的显存占比上限，取值 `0 < 值 ≤ 1`，与训练分开设置。 |
| `training.cpu`、`inference.cpu` | 可选，默认 `false`。设为 `true` 可对相应阶段强制使用 CPU。CUDA 不可用时自动使用 CPU。 |
| `inference.checkpoint` | 可选，用于独立推理。命令行 `--checkpoint` 优先。常规 `all` 流程省略此字段，以便使用当次训练得到的 `best.pt`。 |

数据加载器按 `training.image_size` 缩放图像和 mask。估算训练时的像素尺寸可用 `原图块 MPP × 原边长 / image_size`。例如 1000 px、0.5 µm/px 的图块缩至 512 px 后约为 0.98 µm/px，与当前整片推理的 1.0 µm/px 接近。换数据时要一起核对这两个尺度。

<a id="infer"></a>
## 5. 单独做 WSI 推理

### 单张 H&E 切片

本机可直接用以下命令重新预测演示切片，输出写入 `segmentation_model/he_runs/2617951-1_infer_v1/wsi_demo/`。换切片时修改 `--wsi` 和 `--output-dir` 两处即可。独立推理只需要配置、已训练权重和原始切片。

```bash
bash segmentation_model/run_he.sh \
  --config segmentation_model/he_configs/baseline_same_data.json \
  --stage infer \
  --wsi "/media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/1.he/2617951-1.svs" \
  --checkpoint segmentation_model/he_runs/same_data_v1/training/best.pt \
  --output-dir segmentation_model/he_runs/2617951-1_infer_v1
```

`--wsi`、`--checkpoint`、`--output-dir` 仅供 `--stage infer` 使用。没有传入 `--checkpoint` 且配置未指定 `inference.checkpoint` 时，程序从**原配置**的 `run_dir/training/best.pt` 读取权重。即使传入新的 `--output-dir`，仍能找到原来的权重。

| CLI 选项 | 用途 |
|---|---|
| `--config` | 必填，指定包含类别、数据路径、训练和推理参数的 JSON 文件。 |
| `--stage all` | 默认阶段，训练后推理并汇总。 |
| `--stage validate` | 只校验数据。 |
| `--stage train` | 只训练、验证和测试图块。 |
| `--stage infer` | 只做整片推理，读取已训练的模型权重。 |
| `--wsi PATH` | OpenSlide 可读的 H&E WSI，例如 SVS 或金字塔 TIFF。默认使用 `demo_wsi`。 |
| `--checkpoint PATH` | 本项目训练的 `best.pt` 文件路径，类别顺序与配置一致。 |
| `--output-dir PATH` | 单次运行目录，结果在其 `wsi_demo/` 下。省略时使用 `run_dir`。换片或换权重请指定新目录。 |

程序从 OpenSlide 读取 `openslide.mpp-x` 和 `openslide.mpp-y`，缺少 Y 时沿用 X。两个值均须在 0.05 至 5 µm/px 范围内。`inference.mpp` 设置模型输入尺度，不会覆盖原图元数据。

### 批量预测一个目录中的 SVS

下面的 Bash 循环按文件顺序逐张推理。把 `slides` 改成存放 H&E 切片的目录。每张切片的结果单独保存，文件名可以包含空格。

```bash
slides="/path/to/HE"
for wsi in "$slides"/*.svs
do
  [ -f "$wsi" ] || continue
  name=$(basename "$wsi" .svs)
  bash segmentation_model/run_he.sh \
    --config segmentation_model/he_configs/baseline_same_data.json \
    --stage infer --wsi "$wsi" \
    --output-dir "segmentation_model/he_runs/batch_v1/$name" || break
done
```

相同参数下重跑会复用通过校验的切片。换权重、数据版本或参数时请将 `batch_v1` 改为新目录，避免复用同名结果。

<a id="results"></a>
## 6. 查看输出及解释指标

在本机查看已完成的 3 轮基线，直接打开 [测试指标](he_runs/same_data_v1/training/result.json)、[整片叠加图](he_runs/same_data_v1/wsi_demo/tissue_overlay.jpg) 或 [完整汇总](he_runs/same_data_v1/summary.json)。也可在终端查看。

```bash
cat segmentation_model/he_runs/same_data_v1/training/result.json
cat segmentation_model/he_runs/same_data_v1/wsi_demo/validation.json
xdg-open segmentation_model/he_runs/same_data_v1/wsi_demo/tissue_overlay.jpg
```

`same_data_v1` 在第 3 轮取得最佳验证 Dice **0.7698**。48 个测试图块的肿瘤区域 Dice **0.8506**、IoU **0.7400**，整体像素准确率 **96.51%**。整片 `2617951-1.svs` 的覆盖、坐标和面积检查已通过。测试分数来自图块，整片检查评价导出的一致性。

| 输出 | 含义 |
|---|---|
| `config.json`、`environment.json`、`status.json` | 本次实际配置、依赖版本、最近一次阶段状态。 |
| `data_validation.json`、`selected_samples.json` | 整个数据集的检查结果，以及本次训练实际选用的图块列表。 |
| `initialization.json`、`pretrained_validation.json` | 加载的权重信息和微调前的验证指标。 |
| `training/result.json` | 测试混淆矩阵，逐类 Dice、IoU、预测面积像素数及参考面积像素数。 |
| `training/history.json` | 每轮训练损失及 val 混淆矩阵/Dice。最佳 checkpoint 按验证前景 macro Dice 选择。 |
| `training/best.pt` | H&E 分割权重，含类别、作者初始化、训练标签来源。 |
| `patch_previews/*.jpg` | 从左到右为 H&E 原图、参考标签、模型预测。二分类红色为肿瘤候选区域。三分类红色为 DCIS，蓝色为浸润癌。参考图灰色为忽略区域。 |
| `wsi_demo/class_mask.png` | WSI 类别图。存储原始 ID，二分类为 0／1，三分类为 0／1／2。 |
| `wsi_demo/mask_geometry.json` | WSI 尺寸、mask 物理分辨率、类别及 level-0 MPP。 |
| `wsi_demo/tissue_regions.geojson` | 非背景组织多边形，包含 class_id/classification，坐标为 H&E level-0 像素。 |
| `wsi_demo/tissue_overlay.jpg` | 整片缩略图及预测区域的视觉叠加。 |
| `wsi_demo/report.json` | 逐类像素数、面积、模型 hash、空白图块数、WSI 推理用时。 |
| `wsi_demo/validation.json` | 图块覆盖恰好一次、mask class id 有效、GeoJSON 有效且边界内、mask 与 GeoJSON 面积一致。 |
| `summary.json` | `--stage all` 成功后生成的训练、测试、WSI 报告和空间检查汇总。 |

`class_mask.png` 中的 1 和 2 在普通看图软件里接近黑色。目视检查用 `tissue_overlay.jpg`。在 QuPath 中打开同一张原始 H&E 切片，使用对象导入功能载入 `tissue_regions.geojson`，按原始像素坐标检查轮廓。

**Dice／IoU 衡量预测和参考标签的重叠程度。**当前参考标签来自自动 mask，病例按命名前缀分组，真实患者归属尚待确认。评价 DCIS 和浸润癌需要各自的医生标注与独立测试病例。

<a id="doctor"></a>
## 7. 导入 QuPath 医生标注并训练三分类模型

### 类别和标注约定

| uint8 mask ID | 含义 | 是否参与 loss/metric |
|---:|---|---|
| `0` | 其他组织，`other` 或 `其他` | 是 |
| `1` | 导管原位癌，`DCIS` 或 `导管原位癌` | 是 |
| `2` | 浸润性乳腺癌，`IBC` 或 `浸润性癌` | 是 |
| `255` | 未审核、不确定或排除区域 | **否，作为 ignore_index** |

在 QuPath 里打开原始 H&E 切片，画区域并设置分类，导出 GeoJSON `FeatureCollection`。导入器读取 `properties.classification.name`，支持 `Polygon` 和 `MultiPolygon`，坐标使用原片 level-0 像素。

局部标注时另外画 `Reviewed` 或 `已审核区域` 多边形，表示该范围内的 DCIS 和浸润癌已全部标出。**只在已审核区域内把剩余像素当成 `other`。** 区域外保留 255。疑难区域可标 `Ignore` 或 `未确定`，这些区域会覆盖已有类别并设为 255。医生确认全片均已审核且所有病灶都已标出后，才可设 `fully_annotated=true` 并省略 `Reviewed`。

请由病理医生统一管腔、坏死、间质、微浸润和混合病灶的标注规则。导入器会检查类别名、轮廓有效性和切片边界。`other`、`DCIS` 和 `IBC` 之间有面积重叠，或其中任何一类超出审核范围时，导入会报错。

### 准备 WSI 清单

按 [切片清单模板](he_configs/doctor_slides.example.csv) 填写 UTF-8 CSV，以下示例假设清单保存在 `/data/doctor_slides.csv`。

```csv
slide_id,patient_id,split,wsi,annotations,fully_annotated
case001,P001,train,/data/case001_HE.svs,/data/case001.geojson,false
case002,P002,val,/data/case002_HE.svs,/data/case002.geojson,false
case003,P003,test,/data/case003_HE.svs,/data/case003.geojson,false
```

| 必填列 | 填写规则 |
|---|---|
| `slide_id` | 每张切片的唯一编号，不能包含路径分隔符。 |
| `patient_id` | 患者分组编号，同一患者的所有切片用同一个编号。 |
| `split` | `train`、`val` 或 `test`。同一患者只能分到一个集合。当前校验要求每个集合整体都包含 0、1、2 三类像素。 |
| `wsi`、`annotations` | 一一对应的 H&E 原片和 GeoJSON 路径。相对路径以 CSV 所在目录为基准。 |
| `fully_annotated` | 局部审核填 `false`，全片完整审核填 `true`。 |

### 切片和栅格化标注

```bash
PYTHONPATH=segmentation_model .venv/bin/python -m he_pipeline.import_annotations \
  --manifest /data/doctor_slides.csv \
  --output segmentation_model/he_data/doctor_v1 \
  --patch-size 512 \
  --mpp 1.0
```

导入器输出 RGB 图块、单通道类别 mask、`manifest.csv`、`dataset.json` 和 `validation.json`。全为 255 的图块会跳过。全片审核时，空白背景也可能作为 `other` 保存。

| 参数 | 说明 |
|---|---|
| `--manifest` | 必填，切片 CSV 路径。 |
| `--output` | 必填，新的数据目录。已存在的目录会被拒绝，包括空目录。 |
| `--patch-size` | 输出图块边长，默认 512 px，可设 32 到 4096 的整数。 |
| `--mpp` | 目标像素尺寸，默认 1.0 µm/px，范围 0.05 到 5。 |
| `--class-map` | 可选，指定完整的类别名称映射 JSON，替代默认映射。 |
| `--patient-identities-confirmed` | 已核实患者对应关系时追加此开关。它只记录核实状态，程序仍按 CSV 的 `patient_id` 分组。 |

如果 QuPath 使用了自定义类别名，将对应关系保存到 `/data/class_map.json`，导入时在上面的命令末尾加上 `--class-map /data/class_map.json`。列出文件中用到的所有类别名。

```json
{
  "My_DCIS": 1,
  "My_Invasive": 2,
  "My_Other": 0,
  "ReviewedArea": "reviewed",
  "Uncertain": 255
}
```

### 修改配置并训练 DCIS／IBC

```bash
cp -n segmentation_model/he_configs/doctor_multiclass.example.json \
   segmentation_model/he_configs/doctor_multiclass.json
```

编辑复制出的 JSON。将 `data` 指向导入的目录，将 `demo_wsi` 改成实际测试切片路径。模板的 `run_dir` 为 `segmentation_model/he_runs/doctor_multiclass_v1`，`initial_checkpoint` 为 `checkpoints/bcaseg_latest.pth`，`classes` 顺序固定为 `other, DCIS, IBC`。第一次运行前按需调整训练轮数和显存上限。

数据准备完成后逐步执行以下命令。

```bash
# train/val/test 病例分组及每类已标注像素检查
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/doctor_multiclass.json --stage validate

# 正式三分类训练及逐类医生参考测试
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/doctor_multiclass.json --stage train

# 整片三分类 mask 和分类 GeoJSON
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/doctor_multiclass.json --stage infer
```

要一次完成训练、测试和整片推理，可以直接运行下列命令。

```bash
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/doctor_multiclass.json --stage all
```

训练结束后，在 `segmentation_model/he_runs/doctor_multiclass_v1/training/result.json` 的 `test_metrics.by_class` 中分别查看 `DCIS` 和 `IBC` 的 Dice、IoU。预测另一张切片时，把第 5 节的 `--config` 换为 `doctor_multiclass.json` 的完整路径，并使用对应三分类的 `training/best.pt`。

## 8. 直接提供图块数据时的格式

如果已经有配对的 H&E 图块和 mask，可跳过 GeoJSON 导入，直接将 `data` 指向如下目录。

```text
doctor_v1/
├── dataset.json
├── manifest.csv
├── images/train/*.png       # RGB H&E
├── images/val/*.png
├── images/test/*.png
├── masks/train/*.png        # 单通道 uint8，像素值严格 0/1/2/255
├── masks/val/*.png
└── masks/test/*.png
```

以下为 `manifest.csv` 的表头和一行示例。`group_id` 保存患者分组编号，`image` 和 `mask` 相对于数据根目录。

```csv
sample_id,split,group_id,slide_id,image,mask,input_modality
case001_0001,train,P001,case001,images/train/case001_0001.png,masks/train/case001_0001.png,HE
```

医生标注数据的 `dataset.json` 可以使用下列格式。按实际标注来源和核实情况填写。

```json
{
  "input_modality": "HE",
  "classes": ["other", "DCIS", "IBC"],
  "ignore_index": 255,
  "label_source": "doctor_region_annotations_supplied",
  "patient_identity_confirmed": false
}
```

三分类校验要求 `label_source` 以 `doctor` 开头，且每个图块都有已标像素。它只能校验声明和数据格式，标注来源需由数据提供者确认。二分类数据使用 `classes` 为 `["other", "tumor_region"]`，前景值为 1，255 始终表示忽略。整理好后先运行相应配置的 `--stage validate`。

<a id="troubleshoot"></a>
## 9. 命令帮助和故障排除

以下命令显示当前版本接受的参数。

```bash
bash segmentation_model/run_he.sh --help
PYTHONPATH=segmentation_model .venv/bin/python -m he_pipeline.import_annotations --help
```

| 错误现象 | 处理 |
|---|---|
| 未知 mask 类别 | 核对 `dataset.json` 和单通道 uint8 mask 的 ID，核对 RGB 图像和 mask 尺寸。 |
| 某类别在 train／val／test 缺失 | 向缺少该类别的集合补充已标注的独立病例，按患者划分后重新导入。 |
| 患者跨集合 | 把同一患者的切片分到同一个集合，检查 CSV 的编号和 `split`。 |
| `CUDA out of memory` | 用 `nvidia-smi` 查空闲显存。先把 `training.batch` 设为 1、开启 `gradient_checkpointing`。若显存充足但进程上限过低，可适当提高该阶段的 `memory_fraction`。推理时也可减小 `tile_size` 并检查 `margin`。 |
| WSI 的 MPP 报错 | 核对原始 H&E 的 OpenSlide 元数据和物理分辨率。 |
| 复跑报已有配置不同 | 新训练用新的 `run_dir`，新切片推理用新的 `--output-dir`。 |
| `Expected an adapted H&E ... checkpoint` | 用本项目训练输出的 `best.pt`，同时检查 `classes` 和权重类别顺序。 |
| 未审核区域被标为其他 | 局部标注设 `fully_annotated=false` 并提供 `Reviewed` 外框。不确定区域标 `Ignore`。 |
| GeoJSON 和 mask 分类对不上 | 确认 import 类名映射，并按 `mask_geometry.json` 中 MPP 和原 WSI level-0 尺寸叠加查看。 |

## 10. 软件测试

```bash
PYTHONPATH=segmentation_model OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  .venv/bin/python -m unittest discover \
  -s segmentation_model/tests -p test_he_pipeline.py -v
```

本机 6 项测试已通过，覆盖三分类权重迁移、反向传播、忽略像素零梯度、模型重载、轮廓面积与 QuPath 标注导入。测试使用 `/tmp/opencode` 作为临时目录。迁移机器后若缺少作者权重或本机 H&E 数据，相关用例会显示 `skipped`。
