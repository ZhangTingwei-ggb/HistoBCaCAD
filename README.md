# Foundation Model-powered Computer-aided Diagnosis System to Assist Multi-task Histopathological Diagnosis in Breast Cancer

This repository contains the codebase used for the HistoBCaCAD pipeline, including:
- Whole-slide tissue segmentation,
- Self-supervised foundation model finetuning,
- Multi-task patch-level finetuning/testing,
- ROI feature extraction and MIL-based ROI/WSI modeling.

**H&E tissue segmentation uses CSWin-L/UPerHead:** see [segmentation_model/HE操作手册.md](segmentation_model/HE操作手册.md) for commands and parameters covering environment setup, training, whole-slide inference, and doctor annotation import. The [technical overview](segmentation_model/HE_README.md) includes current validation details. Run the same-data baseline from the repository root:

```bash
bash segmentation_model/run_he.sh --config segmentation_model/he_configs/baseline_same_data.json
```

The binary baseline uses automatic masks; DCIS/invasive-carcinoma accuracy requires doctor region annotations.

---

## 1) Repository structure (what each module is for)

- `segmentation_model/`  
  WSI segmentation code and inference entrypoint.

- `ssl_finetune/`  
  Self-supervised learning (SSL) finetuning code (iBOT-based workflow).

- `d_swin_4_multi_task/`  
  Multi-task patch-level model training/testing, including LoRA finetuning and patch-level comparison/testing, feature extraction.

- `HistoSSLscaling/`  
  MIL training/testing notebooks/scripts for ROI-level and WSI-level prediction.

- `mil_models/`  
  Local storage location for ROI and WSI MIL model artifacts/checkpoints.

- `example_rois/`  
  Example ROI data for quick experimentation.

---


## 2) Input data directories and expected structure


> **Important:** Large training datasets are **not** included in this repository. You must point scripts to your local data paths.

### A. WSI segmentation input (for `segmentation_model/run_wsi_infer.sh`)

The segmentation runner expects:
- `wsi_dir`: directory containing whole-slide files (default extension used in script is `.svs`).
- `save_dir`: directory where per-scale segmentation outputs are written.
- `merge_dir`: directory for merged multi-resolution outputs.

Example layout:

```text
/path/to/wsi_dir/
  case_001.svs
  case_002.svs
  ...
```

### B. ROI image input (for quick inference demo)

`HistoSSLscaling/example_roi_inference.py` expects a directory of ROI image files (png/jpg/tif/etc.) via `--roi_dir`.
The script scans files directly under that folder.

Example layout:

```text
/path/to/roi_dir/
  roi_0001.png
  roi_0002.png
  roi_0003.tif
  ...
```

### C. ROI dataset layout used by legacy feature extraction workflow

The script `d_swin_4_multi_task/lora_feature_extraction.py` contains cohort-specific structure, may adjust accordingly to your data:

Example layout:

```text
/path/to/data_root/
  bjszhp/
    normal/
      xxx.png
    dcis1/
      yyy.png
  qduh/
    test/
      roi_a.png
      roi_b.png
  shsu/
    test/
      roi_c.png
```

Output feature files are saved as `.npy` under `save_root/<cohort>/test/...`.

### D. MIL model inputs

- Pretrained MIL checkpoints used by the quick ROI demo are expected under `mil_models/` (default: `mil_models/abmil_roi.pth`).
- ROI/WSI MIL notebooks in `HistoSSLscaling/` expect extracted feature directories prepared in previous steps.

---

## 3) Main entrypoints

Use the following scripts/notebooks as the primary entrypoints:

### A. Segmentation inference
- **Script:** `segmentation_model/run_wsi_infer.sh`
- **Purpose:** Run WSI inference for the segmentation model.

### B. SSL foundation model finetuning
- **Script:** `ssl_finetune/main_ibot.py`
- **Purpose:** Main training/finetuning entrypoint for SSL (iBOT) model adaptation.

### C. LoRA finetuning (multi-task patch model)
- **Script:** `d_swin_4_multi_task/train_lora_with_ft.py`
- **Purpose:** Train/fine-tune the patch multi-task model with LoRA.

### D. Patch-level testing/comparison
- **Script:** `d_swin_4_multi_task/test_compare.py`
- **Purpose:** Evaluate patch-level model performance and run comparison testing.

### E. ROI feature extraction
- **Notebook:** `d_swin_4_multi_task/lora_feature_extraction.py`
- **Purpose:** Extract ROI features used by downstream MIL models.

### F. ROI-level MIL training (legacy)
- **Notebook:** `HistoSSLscaling/mil_roi_model_on_the_fly_lora.ipynb`
- **Purpose:** Archived ROI-level MIL training/testing notebook with saved outputs.

### G. WSI-level MIL training/testing
- **Notebook:** `HistoSSLscaling/mil_wsi_model_on_the_fly_lora.ipynb`
- **Purpose:** Train and test WSI-level MIL models with saved outputs.
---

## 4) Model weights and checkpoints

- **ROI and WSI MIL models:** stored in this repository under `mil_models/`.
- **Patch model + segmentation model:** hosted on Hugging Face:  
  https://huggingface.co/yuxinwu/histobcacad/tree/main
- Some scripts may need pretrained Phikon model weight to initialize, [download here](https://drive.google.com/drive/folders/1wIrLw4KZa8oI3hZVykH1dyvXu08_WwmL?usp=drive_link).  

---

## 5) Environment setup

All the training and experiments were done in a workstation with Rocky Linux 9.4, 2 x GeForce RTX 4090, CUDA Version 12.2. 

This repository currently uses **two environment tracks**:

1. **Segmentation environment (inside `segmentation_model/`)**
2. **Non-segmentation environment (root-level, used by SSL / patch / ROI / WSI workflows)**

### 5.1 Segmentation model environment

Environment files for segmentation are in the subfolder with Python 3.8.18:
- Conda: `segmentation_model/environment_conda.yml`
- Pip: `segmentation_model/requirements.txt`

Recommended setup:

```bash
# from repo root
conda env create -f segmentation_model/environment_conda.yml
conda activate mmseg
pip install -r segmentation_model/requirements.txt
```

Then run segmentation inference via:

```bash
bash segmentation_model/run_wsi_infer.sh
```

### 5.2 Root environment for the rest of the pipeline

For SSL finetuning, LoRA/patch training/testing, ROI feature extraction, and ROI/WSI MIL notebooks, use root-level environment files, with Python 3.8.3:
- Conda: `environment_conda.yml`
- Pip: `requirements_pip.txt`

Recommended setup:

```bash
# from repo root
conda env create -f environment_conda.yml
conda activate histosslscaling
pip install -r requirements_pip.txt
```

> If your local environment name differs, keep using the environment name defined in your local conda file.

### 5.3 Original projects used in this work
To reproduce the environment, we kept most of the files from the original projects at the time we ran the experiments.
Some of the code or environments might be out of date. Please also check these original repos used in our project:  
[mmsegmentation](https://github.com/open-mmlab/mmsegmentation)  
[mmpretrain](https://github.com/open-mmlab/mmpretrain)  
[iBOT](https://github.com/bytedance/ibot)  
[HistoSSLscaling](https://github.com/owkin/HistoSSLscaling)


---
## 6) Quick ROI Inference Example
- **Script:** `HistoSSLscaling/example_roi_inference.py`
- **Purpose:** Run a standalone quick ROI inference demo (tile feature extraction + ABMIL inference) on `example_rois/` and print predictions.
- **Example command:**

```bash
python HistoSSLscaling/example_roi_inference.py --ibot_weights /path/to/ibot_vit_base_pancan.pth
```
with our feature extraction:
```bash
python HistoSSLscaling/example_roi_inference.py --encoder_ckpt /path/to/model-13_ft_lora.pth  --ibot_weights /home/yuxin/Downloads/ibot_vit_base_pancan.pth
```

## 7) Suggested end-to-end workflow

The recommended execution order is:

1. **Run segmentation on WSIs**  
   Use `segmentation_model/run_wsi_infer.sh` to generate segmentation outputs.

2. **SSL finetuning**  
   Use `ssl_finetune/main_ibot.py` to finetune foundation representations.

3. **Train patch multi-task model with LoRA**  
   Use `d_swin_4_multi_task/train_lora_with_ft.py`.

4. **Run patch-level testing/comparison**  
   Use `d_swin_4_multi_task/test_compare.py`.

5. **Extract ROI features**  
   Run `d_swin_4_multi_task/lora_feature_extraction.py`.

6. **Train ROI MIL model**
   Run `HistoSSLscaling/legacy/mil_roi_model_on_the_fly_lora.ipynb`.

7. **Train/test WSI MIL model**  
   Run `HistoSSLscaling/mil_wsi_model_on_the_fly_lora.ipynb`.

---

## 8) Citation / publication status

The study manuscript metadata and full abstract details can be updated here after publication.

## 天津 IHC 单图分割

从仓库根目录执行，先在相邻的 image_view 运行 `node scripts/doctor.mjs`。

```bash
export PYTHONPATH="$PWD/segmentation_model"
.venv/bin/python -m he_pipeline.import_mask_package --viewer ../../image_view/dist/doctor/doctor.html --output ../../dataset/20260924_gd_he_ihc/天津医生标注.zip
.venv/bin/python -m he_pipeline.import_mask_package --zip /path/to/回传.zip --output segmentation_model/ihc_data/tianjin
CFG=segmentation_model/he_configs/tianjin_ihc.json
.venv/bin/python -m he_pipeline.run --config "$CFG" --stage validate
.venv/bin/python -m he_pipeline.run --config "$CFG" --stage train
.venv/bin/python -m he_pipeline.run --config "$CFG" --stage infer --wsi /path/to/held_out_IHC.svs --output-dir segmentation_model/ihc_runs/slide_01
```

原 selection_manifest.csv 的字节摘要定义任务，行号定义 TJ 编号，请勿改动。group_prefix 作为分组代理，患者身份仍须核实。回传须为同任务完整快照（兼容 v3 全图包和 v4 精简包，后者仅癌类记录附 PNG）；癌类缺图、跳过、重复、元数据矛盾或非法像素会中止整理，输出目录必须是新路径。仅引用本地 ihc TIFF；整张排除其他及未标，详见 excluded.json 和 dataset.json。训练前确认完成度和边界质量，每个 split 需含背景 0、DCIS 1、浸润癌 IBC 2。模拟整理加 --simulated，仅配合独立 smoke_test 配置。

默认从作者二分类权重迁移，重置两个头的分类层，30 轮，以验证集前景平均 Dice 选 training/best.pt。1000×1000、0.5 µm/px 缩放至 512，推理 mpp=500/512。请仅传入具有正确 MPP 元数据且经人工确认的 IHC WSI，程序不能从染色自动确认模态。推理输出 wsi_demo/class_mask.png、tissue_regions.geojson（IHC level 0）、叠加图及面积校验。仅供研究，模拟结果不能用于临床。原 HE 配置和入口保留。
