# H&E 组织分割与 DCIS／浸润癌适配

H&E 组织分割统一使用 **CSWin-L＋UPerHead＋辅助 FCNHead**。输入 H&E 图像，输出逐像素类别和整片区域轮廓。训练、换片推理、批量预测、参数说明和医生标注导入命令见 [H&E 操作手册](HE操作手册.md)。

## 已完成的验证

当前基线使用 `segmentation_model/he_runs/same_data_v1/training/best.pt`。两次运行都用自动 H&E mask 训练，只分“其他”和“肿瘤候选区域”。下表的指标反映预测与自动标签在图块上的一致性。

| 本机运行记录 | 训练／验证／测试图块 | 轮数 | 最佳验证 Dice | 测试 Dice | 测试 IoU |
|---|---:|---:|---:|---:|---:|
| [当前基线 same_data_v1](he_runs/same_data_v1/summary.json) | 128／48／48 | 3 | 0.7698 | 0.8506 | 0.7400 |
| [早期试跑 smoke_binary_v1](he_runs/smoke_binary_v1/summary.json) | 16／8／8 | 2 | 0.5073 | 0.8746 | 0.7772 |

- 公开权重 `bcaseg_latest.pth` 的 SHA-256 校验通过。完整二分类模型约 2.08 亿参数，成功加载全部 703 个张量。
- 当前基线第 3 轮验证 Dice 最高。`2617951-1.svs` 整片预测约 432 秒，遍历 2,352 个核心区，实际推理 1,168 块。输出 mask 分辨率为 2 µm/px，GeoJSON 含 276 个区域。覆盖、坐标、轮廓有效性和面积检查通过。
- 早期试跑预览可见块状误检。该次 GeoJSON 重新栅格化的检查结果保存在 `he_runs/smoke_binary_v1/independent_export_validation.json`。
- 6 项软件测试通过，覆盖三分类权重迁移、主头及辅助头反向传播、保存重载和真实 H&E 原片上的模拟标注导入。分型性能还需使用医生标注评价。

本机两次实验的输出分别在 `segmentation_model/he_runs/same_data_v1/` 和 `segmentation_model/he_runs/smoke_binary_v1/`，目录结构相同。

```text
config.json / environment.json / status.json
data_validation.json / initialization.json / selected_samples.json
training/best.pt / training/result.json / training/history.json
patch_previews/*.jpg
wsi_demo/class_mask.png
wsi_demo/mask_geometry.json
wsi_demo/tissue_regions.geojson
wsi_demo/tissue_overlay.jpg
wsi_demo/report.json / wsi_demo/validation.json
summary.json
```

`class_mask.png` 保存原始 ID，二分类为 0/1，三分类为 0/1/2，不能用乘 255 的方式转换三分类图。`mask_geometry.json` 记录像素尺寸及源 WSI 分辨率；GeoJSON 已换算到原始 H&E level-0 坐标，可以导入同一张切片查看。

## 当前机器直接运行

在仓库根目录执行基线配置。

```bash
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/baseline_same_data.json
```

默认依次校验数据、训练、测试、图块预览、整片推理，最后写 `summary.json`。已完成且配置一致的阶段可复用结果，不会重新训练。

按需选择单个阶段。

```bash
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/baseline_same_data.json --stage validate
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/baseline_same_data.json --stage train
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/baseline_same_data.json --stage infer
```

重训时按[手册第 4 节](HE操作手册.md#train)创建新的 `run_dir`。已训练模型换片推理见[手册第 5 节](HE操作手册.md#infer)。

## 重建环境和权重

本机 `.venv` 复用 `core` 环境中的 PyTorch 和系统库，新增依赖安装在本项目；已验证 Python 3.10、PyTorch 2.1.2+cu121、torchvision 0.16.2、MMCV 1.7.2。若迁移到新机器，可建立完全独立的环境：

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/python -m pip install -r segmentation_model/requirements_he.txt
PYTHONPATH=segmentation_model .venv/bin/python -m he_pipeline.download_weights
```

OpenSlide 还需系统 `libopenslide`（Ubuntu 为 `libopenslide0`）。作者权重约 2.49 GB，网址：<https://huggingface.co/yuxinwu/histobcacad>。

这条 CSWin/UPerHead 路径只需普通 `mmcv==1.7.2`；未使用依赖编译算子的 PointRend／CCNet 等头。
原 `requirements_pip.txt` 同时列出 MMCV 2.1 和 mmcv-full 1.3.14，并含作者本地路径，不能用于本入口。MMCV 2.x 移除了旧版 runner，不能混装。

已修改的兼容点：MMCV 1.x 版本范围、可选 PointHead 算子导入、UPerHead 原地求和、CSWin 梯度检查点。参数名称与形状保持作者二分类权重兼容。原 `run_wsi_infer.sh` 和其多尺度二值后处理属于旧入口，多类别请使用 `run_he.sh`。

## 医生标注的约定

目标为三类：

| ID | 类别 | 含义 |
|---|---|---|
| 0 | other | 已审核范围内，既不是 DCIS 也不是浸润癌 |
| 1 | DCIS | 导管原位癌区域 |
| 2 | IBC | 浸润性癌区域；此处 IBC 不表示炎性乳腺癌 |
| 255 | Ignore | 未标注、未确定、排除区域，不参与损失和评价 |

需要医生明确统一标注粒度：DCIS 是否包含整个受累导管、管腔和坏死；浸润癌是否包含癌巢之间的间质；混合病灶、小灶及微浸润如何处理。模型可以学习不同口径，但训练和验证需遵循同一规则。现有自动肿瘤 mask 无法提供这些分型边界。

建议使用 QuPath，在**原始 H&E** 上标注并导出 GeoJSON FeatureCollection，坐标为 level-0 像素。支持 Polygon／MultiPolygon 和孔洞。

分类名称可为 `DCIS`、`IBC`、`other`，或 `导管原位癌`、`浸润性癌`、`其他`。
局部标注时另外画 `Reviewed`／`已审核区域`，表示这个范围内所有 DCIS 和 IBC 均已标出；其中剩余部分才能作为 other。区域外保持 255。
对不确定处画 `Ignore`／`未确定`，会覆盖其他标签并保持 255。

只有确实完成全片穷尽标注时，才把 CSV 的 `fully_annotated` 设为 `true`；此时无需 Reviewed。未知类别、两种癌区域重叠、轮廓无效或越界会报错，需先在源标注中处理。

## 导入医生区域并训练

1. 复制 `he_configs/doctor_slides.example.csv`，填写 H&E 路径、GeoJSON 路径、真实 `patient_id` 和 train/val/test。相对 WSI／标注路径以 CSV 所在目录为基准。一个患者的所有切片、所有区域必须位于同一 split。
2. 在新目录生成 H&E 图块及三分类 mask：

```bash
PYTHONPATH=segmentation_model .venv/bin/python -m he_pipeline.import_annotations \
  --manifest /path/to/doctor_slides.csv \
  --output segmentation_model/he_data/doctor_v1 \
  --patch-size 512 --mpp 1.0
```

如已核实患者身份，可添加 `--patient-identities-confirmed`。如医生使用其他名称，提供 `--class-map /path/to/map.json`，内容为名称到 0/1/2/255 或 `"reviewed"` 的映射。不要用切片分类标签代替区域标注。

3. 复制修改 `he_configs/doctor_multiclass.example.json`，设置实际数据路径、输出目录和独立测试 H&E WSI，再运行：

```bash
bash segmentation_model/run_he.sh --config /path/to/doctor_multiclass.json
```

主 UPerHead 和辅助 FCNHead 的输出投影从二类扩为三类；作者特征网络和其余分割层迁移，四个分类投影张量重新初始化，不复制二分类“阳性”到任一种癌。
损失为主头 CE＋前景 Dice，再加 0.4×辅助头对应损失；所有项与 Dice／IoU 评价排除 255。训练选择依据验证集，测试集仅在选择结束后评价。

也可直接提供已配好的 H&E PNG 与单通道 uint8 mask；目录包含 `dataset.json` 与 `manifest.csv`。manifest 必需 `sample_id,split,group_id,slide_id,image,mask,input_modality`，image/mask 相对于数据目录；dataset.json 必需 HE 模态、上述 classes、ignore_index=255、以 doctor 开头的 label_source，以及患者身份核实状态。数据校验会检查图像/标签同尺寸、类别合法、各 split 有可评价的类别、病例不跨 split、相同图片不跨 split。

## 目前仍需补齐的条件

- **医生区域真值**：覆盖 DCIS、浸润癌、其他组织以及易混淆区域。当前没有，不能开始有意义的分型训练，也不能声称已经能区分两种癌。
- **标注口径与审核范围**：尤其是间质、管腔、坏死、微浸润及疑难处的归属。代码不能代替医生作这些判断。
- **患者对应关系**：当前自动数据仅按命名前缀分组，尚未核实真实患者关系；医生数据需独立患者验证集和测试集。
- **正式性能验证**：在真实医生真值上训练并逐类评价 Dice/IoU、病灶漏检及不同染色/扫描来源。单张整片流程通过不能保证泛化，当前块状误检需要改进。
- **权重来源信息**：公开权重能完整加载，但作者训练病例清单不在当前仓库中。若做严格独立外部评价，需要核实与本地病例无重合。

环境、代码、权重、训练与三分类导出已经可以在本机完成；医生标注、病理边界判断与患者身份信息需要由数据／病理团队提供。模型最终效果要用留出的医生数据确认。

## 软件回归检查

```bash
PYTHONPATH=segmentation_model OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  .venv/bin/python -m unittest discover -s segmentation_model/tests -p test_he_pipeline.py -v
```

检查完整三分类 CSWin-L 的迁移、两头反向传播、checkpoint 保存重载、255 零梯度、GeoJSON 各类别面积与孔洞、标签冲突／审核区规则及真实 WSI 标注导入。实际诊断性能需要另行用医生真值评价。
