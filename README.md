<div align="center">

<h1>UniPro</h1>
<h3>Unified Multi-Mode Medical Image Segmentation<br>from 2D Images to 3D Volumes via Propagation</h3>

<p>
  <a href="https://arxiv.org/abs/2610.06938"><img src="https://img.shields.io/badge/NeurIPS-2026-2563eb" alt="NeurIPS 2026"></a>
  <a href="https://arxiv.org/abs/2610.06938"><img src="https://img.shields.io/badge/arXiv-2610.06938-b31b1b" alt="arXiv paper"></a>
  <a href="#getting-started"><img src="https://img.shields.io/badge/Code-Available-16a34a" alt="Code available"></a>
</p>



<p><a href="https://arxiv.org/abs/2610.06938"><b>Paper</b></a> · <a href="https://arxiv.org/pdf/2610.06938"><b>PDF</b></a> · <a href="#citation"><b>Citation</b></a></p>

</div>

## Overview

**One model, four segmentation modes, across 2D images and 3D volumes.**

UniPro brings automatic prediction, reference-guided segmentation, interactive correction, and volumetric propagation into a shared framework. Its key idea is simple: **propagation is in-context segmentation over neighboring slices**. The same model can use an annotated example from another image or a previously segmented slice within a scan to guide its next prediction.

<p align="center">
  <img src="assets/unipro_overview.png" alt="UniPro architecture and two-stage training: a shared model supports semantic, in-context, interactive, and propagation-based segmentation." width="100%">
</p>

<p align="center"><em>UniPro's unified segmentation pipeline and two-stage training strategy.</em></p>

### Four ways to segment

| Mode | Guidance | Capability |
| :--- | :--- | :--- |
| **Semantic** | Target anatomical class | Automatically segment a known structure. |
| **In-context** | Reference images and masks | Segment a target using annotated examples. |
| **Interactive** | User clicks | Create or refine a segmentation through local corrections. |
| **Propagation** | Segmented neighboring slices | Extend an initial segmentation through a 3D scan. |

### Highlights

- **A shared model across modes and dimensions.** One slice-based framework supports native 2D images and 3D volumes while retaining local editability.
- **Two-stage training.** Joint training across semantic, in-context, and interactive tasks is followed by propagation adaptation with bidirectional and 3D consistency supervision.
- **Evaluation on 14 medical imaging datasets.** Experiments cover diverse modalities and anatomies, with fewer clicks and slices requiring correction in simulated interactive 3D editing.

## Getting started

### Environment

Use Python 3.10 with PyTorch 1.13.1 and torchvision 0.14.1. Install PyTorch for your CUDA environment first, then run `pip install -r requirements.txt`.

### Datasets

Please download the original datasets from their official websites and organize them as follows. 3D volumes are stored as `.nii.gz` and 2D images as `.png`; each mask uses the image name with a `_gt` suffix.

```
└── datasets
     ├── MM
     │   └── Data
     │       ├── train
     │       │   ├── image
     │       │   │   └── patient001.nii.gz
     │       │   └── annotations
     │       │       └── patient001_gt.nii.gz
     │       └── test
     │           ├── image
     │           ├── annotations
     │           └── one_shot_ref.json
     ├── ISIC
     │   └── Data
     │       ├── train
     │       │   ├── image
     │       │   │   └── ISIC_0000000.png
     │       │   └── annotations
     │       │       └── ISIC_0000000_gt.png
     │       └── test
     ...
```

The datasets used for training, their sampling weights, and the label-to-query mapping of each dataset are set in `unipro/config/data/datasets.yaml`.

### Training

The training configurations are under `unipro/config/train_config.yaml`. The model configurations are under `unipro/config/model`.

Stage 1 (unified multi-mode pretraining):

```bash
python train_stage1.py data.dataset_path=/path/to/datasets
```

Stage 2 (propagation-specific adaptation), initialized from the stage-1 checkpoint:

```bash
python train_stage2.py data.dataset_path=/path/to/datasets training.stage1_pretrained=/path/to/stage1/latest_moe_model.pth
```

Checkpoints are written to `exp/<run_id>_stage1` and `exp/<run_id>_stage2`. Both stages are run in sequence by `sh run_train.sh`.

### Evaluation

The testing configurations are under `unipro/config/eval_config.yaml`.

2D (slice-level) evaluation of semantic (`1`), in-context (`2`), and interactive (`3`) segmentation:

```bash
python test_2d.py --ckpt /path/to/checkpoint.pth --dataset-name MM --dataset-path /path/to/datasets --click-mode 1 --gpus 0,1
```

3D propagation from a 2D seed slice. `--init-mode` selects how the seed slice is segmented (`1` semantic, `2` in-context, `3` interactive):

```bash
python test_propagation.py --ckpt /path/to/checkpoint.pth --dataset-data-dir /path/to/datasets/MM/Data --data-name MM \
    --all-organs --init-mode 3 --init-iter-num 1 --gpus 0,1 --ignore-empty-gt
```

Both evaluations are run by `sh run_eval.sh /path/to/checkpoint.pth MM`.

In-context evaluation uses one reference. Place `one_shot_ref.json` in `<dataset>/Data/test/`, with one entry pointing to a separate annotated reference:

```json
{
  "reference001": {
    "image_path": "/path/to/datasets/MM/Data/train/image/reference001.nii.gz",
    "mask_path": "/path/to/datasets/MM/Data/train/annotations/reference001_gt.nii.gz",
    "ndim": 3
  }
}
```

Use `ndim: 2` for a two-dimensional image and mask pair.

### Model weights

The model weights will be released soon.

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@article{guo2026unipro,
  title={UniPro: Unified Multi-Mode Medical Image Segmentation from 2D Images to 3D Volumes via Propagation},
  author={Guo, Bangwei and Gao, Yunhe and Ye, Meng and Zhou, Yang and Gu, Difei and Zhang, Guoning and Axel, Leon and Metaxas, Dimitris},
  journal={arXiv preprint arXiv:2610.06938},
  year={2026}
}
```
