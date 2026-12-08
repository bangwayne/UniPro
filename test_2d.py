from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import SimpleITK as sitk
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from unipro.inference.resize_transform import SegmentationPreprocessor
from unipro.inference.stage1_inference_core import Stage1InferenceCore, dice_score
from unipro.data_mapper.stage1_test_dataset import Stage1TestDataset


def load_reference(cfg, dataset_name: str, mode: str, organ_label: int,
                   long_size: int = 512):
    ref_json = (Path(cfg.data.dataset_path) / dataset_name / "Data"
                / mode / "one_shot_ref.json")
    if not ref_json.exists():
        raise FileNotFoundError(f"Reference json not found: {ref_json}")
    with open(ref_json) as f:
        ref_data = json.load(f)
    ref_entry = next(iter(ref_data.values()))
    img_path = ref_entry["image_path"]
    mask_path = ref_entry["mask_path"]
    ndim = int(ref_entry["ndim"])

    if ndim == 2:
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ori_image = torch.from_numpy(img.transpose(2, 0, 1)).float()
        msk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE).astype(np.int64)
        ori_seg = torch.from_numpy(msk).long()
    else:
        img_arr = sitk.GetArrayFromImage(sitk.ReadImage(img_path)).astype(np.float32)
        msk_arr = sitk.GetArrayFromImage(sitk.ReadImage(mask_path)).astype(np.int64)
        valid = [i for i in range(msk_arr.shape[0])
                 if (msk_arr[i] == organ_label).any()]
        if not valid:
            raise RuntimeError(
                f"Reference {img_path} has no slice with label {organ_label}")
        slice_idx = valid[len(valid) // 2]
        gray = torch.from_numpy(img_arr[slice_idx]).float()
        ori_image = gray.unsqueeze(0).repeat(3, 1, 1)
        ori_seg = torch.from_numpy(msk_arr[slice_idx]).long()

    pre = SegmentationPreprocessor(long_size=long_size)
    image_p, sem_seg_p, _, _, _ = pre.resize_and_pad(ori_image, ori_seg)

    img_np = image_p.numpy().transpose(1, 2, 0).astype(np.uint8)
    img_np = img_np.astype(np.float32) / 255.0
    img_np = (img_np - 0.26) / 0.30
    image_t = torch.from_numpy(img_np.transpose(2, 0, 1)).float()

    mask_t = (sem_seg_p == organ_label).float().unsqueeze(0)

    return image_t.unsqueeze(0), mask_t.unsqueeze(0)


def slice_collate(batch: List[Dict]) -> List[Dict]:
    return batch


def load_cfg(config_dir: Path, config_name: str, overrides: Optional[List[str]] = None):
    overrides = overrides or []
    with initialize_config_dir(config_dir=str(config_dir), job_name="stage1_infer"):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg


def inference_worker(rank: int, world_size: int, cfg, args: argparse.Namespace):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(rank)

    dist.init_process_group(
        backend="nccl",
        init_method=os.environ.get("INIT_METHOD", "env://"),
        rank=rank,
        world_size=world_size,
    )

    OmegaConf.set_struct(cfg, False)
    cfg.testing.testing_click_mode = [str(m) for m in cfg.testing.testing_click_mode]

    model = Stage1InferenceCore(cfg).to(device)
    model.eval()
    model.load_checkpoint(args.ckpt, strict=False)

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Model loaded: {total_params:.1f}M parameters")

    dataset = Stage1TestDataset(
        cfg,
        dataset_name=args.dataset_name,
        mode=args.mode,
        images_dir_name=args.images_dir_name,
        masks_dir_name=args.masks_dir_name,
        long_size=int(cfg.model.setting.long_side_size),
    )

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=slice_collate,
    )

    if rank == 0:
        print(
            f"Dataset: {args.dataset_name} | {len(dataset)} (slice,organ) pairs | "
            f"this rank: {len(loader)} batches (bs={args.batch_size})"
        )
        pbar = tqdm(loader, desc=f"[Rank {rank}] Stage-1 inference", dynamic_ncols=True)
    else:
        pbar = loader

    slice_results: List[Dict] = []

    needs_ref = "2" in {str(m) for m in cfg.testing.testing_click_mode}
    ref_cache: Dict[int, tuple] = {}

    with torch.no_grad():
        for batch in pbar:
            if needs_ref:
                for item in batch:
                    olid = int(item["label_id"])
                    if olid not in ref_cache:
                        ref_cache[olid] = load_reference(
                            cfg, args.dataset_name, args.mode, olid,
                            long_size=int(cfg.model.setting.long_side_size),
                        )
                    item["ref_img"], item["ref_mask"] = ref_cache[olid]
            try:
                result_dict, _ = model.iter_inference(batch)
            except Exception as e:
                import traceback
                print(f"[Rank {rank}] Batch error: {e}")
                traceback.print_exc()
                continue

            last_key = max(result_dict.keys())
            for i, item in enumerate(batch):
                prob = result_dict[last_key][i]
                pred_np = (prob.squeeze(0).numpy() > args.threshold).astype(np.uint8)

                slice_results.append({
                    "image_path":  item["image_path"],
                    "slice_index": item["slice_index"],
                    "num_slices":  item["num_slices"],
                    "label_id":    item["label_id"],
                    "organ_name":  item["organ_name"],
                    "data_name":   item["data_name"],
                    "H_orig":      item["H_orig"],
                    "W_orig":      item["W_orig"],
                    "pred_slice":  pred_np,
                    "gt_slice":    item["gt_slice"],
                })

    all_ranks_slices = [None] * world_size
    dist.all_gather_object(all_ranks_slices, slice_results)

    if rank == 0:
        flat_slices: List[Dict] = [s for rank_s in all_ranks_slices for s in rank_s]

        vol_organ: Dict[tuple, List[Dict]] = defaultdict(list)
        for s in flat_slices:
            vol_organ[(s["image_path"], s["label_id"])].append(s)

        organ_dice_all: Dict[int, Dict] = {}

        vol_keys: Dict[str, Dict] = defaultdict(dict)

        for (img_path, label_id), slices in vol_organ.items():
            slices.sort(key=lambda x: x["slice_index"])

            preds = np.stack([s["pred_slice"] for s in slices])
            gts   = np.stack([s["gt_slice"]   for s in slices])

            d3 = dice_score(preds, gts)
            dice_2d_list = [dice_score(preds[k], gts[k]) for k in range(len(slices))]
            d2_mean = float(np.mean(dice_2d_list))

            organ_name = slices[0]["organ_name"]
            data_name  = slices[0]["data_name"]

            vol_keys[img_path][label_id] = (d2_mean, d3, organ_name, data_name)

            if label_id not in organ_dice_all:
                organ_dice_all[label_id] = {"name": organ_name, "dice_3d": [], "dice_2d": [], "dice_2d_flat": []}
            organ_dice_all[label_id]["dice_3d"].append(d3)
            organ_dice_all[label_id]["dice_2d"].append(d2_mean)
            organ_dice_all[label_id]["dice_2d_flat"].extend(dice_2d_list)

        for img_path, organ_map in sorted(vol_keys.items()):
            base = Path(img_path).name.replace(".nii.gz", "").replace(".nii", "")
            any_info = next(iter(organ_map.values()))
            data_name = any_info[3]
            print(f"\n{'='*80}")
            print(f"Volume: {base}  |  Dataset: {data_name}")
            vol_d3s = []
            for lid, (d2, d3, oname, _) in sorted(organ_map.items()):
                print(f"  [{lid}] {oname:25s}  Dice3D={d3:.4f}  Dice2D(NE)={d2:.4f}")
                vol_d3s.append(d3)
            print(f"  Mean Dice3D: {np.mean(vol_d3s):.4f}")
            print(f"{'='*80}")

        num_volumes = len(vol_keys)
        print("\n" + "=" * 110)
        print(f"FINAL RESULTS - {args.dataset_name}  ({world_size} GPUs, {num_volumes} volumes)")
        print("=" * 110)
        print(f"{'Organ':<30} {'Dice3D mean':>12} {'Dice3D std':>10} "
              f"{'Dice2D(MoM)mean':>16} {'Dice2D(MoM)std':>14} "
              f"{'Dice2D(Flat)mean':>17} {'Dice2D(Flat)std':>15}")
        print("-" * 110)
        global_3d, global_2d, global_2d_flat = [], [], []
        for label_id in sorted(organ_dice_all.keys()):
            info = organ_dice_all[label_id]
            d3v  = info["dice_3d"]
            d2v  = info["dice_2d"]
            d2fv = info["dice_2d_flat"]
            d3m  = float(np.mean(d3v));  d3s  = float(np.std(d3v))
            d2m  = float(np.mean(d2v));  d2s  = float(np.std(d2v))
            d2fm = float(np.mean(d2fv)); d2fs = float(np.std(d2fv))
            print(f"[{label_id}] {info['name']:<27} {d3m:>12.4f} {d3s:>10.4f} "
                  f"{d2m:>16.4f} {d2s:>14.4f} "
                  f"{d2fm:>17.4f} {d2fs:>15.4f}")
            global_3d.extend(d3v); global_2d.extend(d2v); global_2d_flat.extend(d2fv)
        print("-" * 110)
        if global_3d:
            print(f"  Overall Mean Dice 3D         (all organs, all vols): {np.mean(global_3d):.4f} ± {np.std(global_3d):.4f}")
        if global_2d:
            print(f"  Overall Mean Dice 2D MoM     (per-vol mean, then avg): {np.mean(global_2d):.4f} ± {np.std(global_2d):.4f}")
        if global_2d_flat:
            print(f"  Overall Mean Dice 2D Flat    (all slices): {np.mean(global_2d_flat):.4f} ± {np.std(global_2d_flat):.4f}")
        print("=" * 110)

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "config": {
                "checkpoint":    args.ckpt,
                "dataset_name":  args.dataset_name,
                "mode":          args.mode,
                "threshold":     args.threshold,
                "world_size":    world_size,
                "batch_size":    args.batch_size,
            },
            "statistics": {
                "num_volumes":                num_volumes,
                "mean_dice_3d":               float(np.mean(global_3d))      if global_3d      else 0.0,
                "std_dice_3d":                float(np.std(global_3d))       if global_3d      else 0.0,
                "mean_dice_2d_mom":           float(np.mean(global_2d))      if global_2d      else 0.0,
                "std_dice_2d_mom":            float(np.std(global_2d))       if global_2d      else 0.0,
                "mean_dice_2d_flat":          float(np.mean(global_2d_flat)) if global_2d_flat else 0.0,
                "std_dice_2d_flat":           float(np.std(global_2d_flat))  if global_2d_flat else 0.0,
            },
            "per_organ_statistics": {
                str(lid): {
                    "name":                   organ_dice_all[lid]["name"],
                    "mean_dice_3d":           float(np.mean(organ_dice_all[lid]["dice_3d"])),
                    "mean_dice_2d_mom":       float(np.mean(organ_dice_all[lid]["dice_2d"])),
                    "mean_dice_2d_flat":      float(np.mean(organ_dice_all[lid]["dice_2d_flat"])),
                }
                for lid in sorted(organ_dice_all.keys())
            },
        }
        summary_path = out_dir / f"stage1_summary_{args.dataset_name}.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSummary saved to {summary_path}")

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        description="UniPro multi-GPU 2D (slice-level) evaluation"
    )
    parser.add_argument("--config-dir",       type=str, default="unipro/config")
    parser.add_argument("--config-name",      type=str, default="eval_config.yaml")
    parser.add_argument("--ckpt",             type=str, required=True)
    parser.add_argument("--dataset-name",     type=str, required=True)
    parser.add_argument("--dataset-path",     type=str, default="")
    parser.add_argument("--mode",             type=str, default="test")
    parser.add_argument("--images-dir-name",  type=str, default="image")
    parser.add_argument("--masks-dir-name",   type=str, default="annotations")
    parser.add_argument("--threshold",        type=float, default=0.5)
    parser.add_argument("--gpus",             type=str, default="0")
    parser.add_argument("--batch-size",       type=int, default=8,
                        help="Slices per GPU per batch")
    parser.add_argument("--num-workers",      type=int, default=2)
    parser.add_argument("--out-dir",          type=str, default="./outputs/2d")
    parser.add_argument("--master-port",      type=str, default="29501")
    parser.add_argument("--click-mode",       type=str, default="1",
                        help="Inference mode: '1' semantic-query, '2' ICL/few-shot, '3' interactive click")
    parser.add_argument("--iter-num",         type=int, default=None,
                        help="Override testing.iter_num (number of clicks for mode 3)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    config_dir = (project_root / args.config_dir).resolve()

    overrides = [f"testing.testing_click_mode=[{args.click_mode}]"]
    if args.iter_num is not None:
        overrides.append(f"testing.iter_num={args.iter_num}")
    if args.dataset_path:
        overrides.append(f"data.dataset_path={args.dataset_path}")

    cfg = load_cfg(config_dir, args.config_name, overrides=overrides)
    OmegaConf.set_struct(cfg, False)

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    ngpus = len(gpu_ids)
    if ngpus == 0:
        raise ValueError("At least one GPU required (--gpus)")

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
    os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = args.master_port
    os.environ["INIT_METHOD"] = "env://"

    print(
        f"Spawning {ngpus} processes for Stage-1 inference "
        f"(dataset={args.dataset_name}, GPUs={gpu_ids}, batch_size={args.batch_size})"
    )
    mp.spawn(inference_worker, nprocs=ngpus, args=(ngpus, cfg, args))


if __name__ == "__main__":
    main()
    sys.exit(0)
