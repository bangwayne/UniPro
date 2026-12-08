from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any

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

from unipro.inference.propagation_core import PropagationInferenceCore
from unipro.inference.resize_transform import SegmentationPreprocessor
from unipro.data_mapper.propagation_test_data_utils import get_volume_test_loader


def load_cfg(config_dir: Path, config_name: str, overrides: Optional[List[str]] = None):
    overrides = overrides or []
    with initialize_config_dir(config_dir=str(config_dir), job_name="stage2_infer"):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg


def save_nifti(array: np.ndarray, reference_path: str, output_path: str):
    itk_img = sitk.GetImageFromArray(array)
    ref_itk = sitk.ReadImage(reference_path)
    itk_img.CopyInformation(ref_itk)
    sitk.WriteImage(itk_img, str(output_path))


def _unwrap(v):
    if isinstance(v, torch.Tensor):
        return v[0] if v.shape[0] == 1 else v
    if isinstance(v, (list, tuple)) and len(v) == 1:
        return v[0]
    return v


def load_reference(dataset_data_dir: str, mode: str, organ_label: int,
                   long_size: int = 512):
    ref_json = Path(dataset_data_dir) / mode / "one_shot_ref.json"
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


def inference_worker(
    rank: int,
    world_size: int,
    cfg: Any,
    args: argparse.Namespace,
    organ_ids: List[int],
):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(rank)

    dist.init_process_group(
        backend="nccl",
        init_method=os.environ.get("INIT_METHOD", "env://"),
        rank=rank,
        world_size=world_size,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    OmegaConf.set_struct(cfg, False)
    cfg.testing.testing_click_mode = [str(m) for m in cfg.testing.testing_click_mode]

    init_modes = None
    if args.init_mode:
        init_modes = [args.init_mode]
    init_iter_num = None if int(args.init_iter_num or 0) <= 0 else int(args.init_iter_num)
    if init_modes is None:
        try:
            test_modes = list(cfg.testing.testing_click_mode)
        except Exception:
            test_modes = []
        if test_modes in [["1"], ["1"]]:
            init_modes = ["3"]
            if init_iter_num is None:
                init_iter_num = int(cfg.testing.iter_num)

    model = PropagationInferenceCore(cfg, init_modes=init_modes, init_iter_num=init_iter_num).to(device)
    model.eval()
    model.load_checkpoint(args.ckpt, strict=False)

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Model loaded: {total_params:.1f}M parameters")
        print(f"  ignore_empty_gt = {args.ignore_empty_gt}")
        print(f"  ref_window      = {args.ref_window}")
        print(f"  threshold       = {args.threshold}")

    global_all_2d: List[float] = []
    global_all_3d: List[float] = []

    for organ_id in organ_ids:
        loader_full = get_volume_test_loader(
            dataset_data_dir=args.dataset_data_dir,
            mode=args.mode,
            images_dir_name=args.images_dir_name,
            masks_dir_name=args.masks_dir_name,
            mask_suffix=args.mask_suffix,
            organ_id=organ_id,
            data_name=args.data_name,
            list_file=args.list,
            image_path=args.image,
            mask_path=args.mask,
            batch_size=1,
            num_workers=args.num_workers,
            apply_slice_transform=True,
            long_size=int(cfg.model.setting.long_side_size),
        )
        dataset = loader_full.dataset
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(
            dataset,
            batch_size=1,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        if args.q_index is not None:
            q_index = int(args.q_index)
        else:
            data_cfg = cfg.data.data_config.get(args.data_name)
            if data_cfg is None:
                raise KeyError(f"data_name={args.data_name} not in cfg.data.data_config")
            query_mapping = data_cfg.get("query_mapping")
            if query_mapping is None or int(organ_id) not in query_mapping:
                raise KeyError(f"organ_id={organ_id} not in query_mapping for {args.data_name}")
            q_index = int(query_mapping[int(organ_id)][0])

        all_results: List[Dict] = []
        all_2d_dice: List[float] = []
        all_3d_dice: List[float] = []

        ref_img_t = ref_mask_t = None
        if str(args.init_mode) == "2":
            ref_img_t, ref_mask_t = load_reference(
                args.dataset_data_dir, args.mode, int(organ_id),
                long_size=int(cfg.model.setting.long_side_size),
            )
            if rank == 0:
                print(f"  Loaded one-shot reference for organ {organ_id}: "
                      f"img={tuple(ref_img_t.shape)}, mask={tuple(ref_mask_t.shape)}")

        if rank == 0:
            print(f"\n=== Organ {organ_id} (q_index={q_index}) | {len(dataset)} volumes ===")
            pbar = tqdm(loader, desc=f"Organ {organ_id} (rank {rank})", dynamic_ncols=True)
        else:
            pbar = loader

        with torch.no_grad():
            for batch_idx, batch in enumerate(pbar):
                sample = {k: _unwrap(v) for k, v in batch.items()}

                if "image_queues" not in sample or "mask_queues" not in sample:
                    continue
                image_queues = sample["image_queues"]
                mask_queues = sample["mask_queues"]
                size_infos = sample.get("size_infos")
                pad_infos = sample.get("pad_infos")
                if size_infos is None or pad_infos is None:
                    continue

                image_path = sample["image_path"]
                base_name = Path(image_path).stem.replace(".nii", "").replace(".gz", "")
                data_name = str(sample.get("data_name", args.data_name))

                if args.seed_random_rng is not None:
                    seed_int = (int(args.seed_random_rng) * 1_000_003 + (hash(base_name) & 0xFFFFFFFF)) & 0xFFFFFFFF
                    per_vol_rng = np.random.RandomState(seed_int)
                else:
                    per_vol_rng = None

                try:
                    result = model.propagate_from_queues(
                        image_queues=image_queues,
                        mask_queues=mask_queues,
                        organ_id=organ_id,
                        q_index=q_index,
                        ref_window=args.ref_window,
                        threshold=args.threshold,
                        ignore_empty_gt=args.ignore_empty_gt,
                        size_infos=size_infos,
                        pad_infos=pad_infos,
                        ref_img=ref_img_t,
                        ref_mask=ref_mask_t,
                        seed_quantile=args.seed_quantile,
                        seed_rng=per_vol_rng,
                    )
                except Exception as e:
                    import traceback
                    print(f"[Rank {rank}] Error on {base_name} organ {organ_id}: {e}")
                    traceback.print_exc()
                    continue

                if result.pred_restored is not None:
                    pred_vol = result.pred_restored
                else:
                    pred_vol = result.pred_padded.numpy()[:, 0, :, :].astype(np.uint8) if result.pred_padded.ndim == 4 \
                        else result.pred_padded.numpy().astype(np.uint8)
                pred_path = out_dir / f"{base_name}_organ{organ_id}_pred.nii.gz"
                save_nifti(pred_vol, image_path, str(pred_path))

                if args.save_prob and result.prob_restored is not None:
                    prob_path = out_dir / f"{base_name}_organ{organ_id}_prob.nii.gz"
                    save_nifti(result.prob_restored, image_path, str(prob_path))

                empty_label = "(non-empty slices only)" if args.ignore_empty_gt else "(all slices)"
                num_valid = sum(1 for d in result.dice_per_slice if not (isinstance(d, float) and np.isnan(d)))
                print(f"\n{'='*80}")
                print(f"[Rank {rank}] [{batch_idx+1}/{len(loader)}]: {base_name}")
                print(f"  Organ:           {organ_id}  |  q_index: {q_index}")
                print(f"  Data:            {data_name}")
                print(f"  Seed Slice:      {result.seed_slice}")
                print(f"  Slices total/valid: {len(result.dice_per_slice)}/{num_valid}  {empty_label}")
                print(f"  Dice 2D Avg:     {result.avg_dice_2d:.4f}  {empty_label}")
                print(f"  Dice 3D:         {result.dice_3d:.4f}  {empty_label}")
                print(f"  Pred saved to:   {pred_path}")
                print(f"{'='*80}\n")

                vol_entry = {
                    "volume": base_name,
                    "image_path": image_path,
                    "data_name": data_name,
                    "organ_id": organ_id,
                    "q_index": q_index,
                    "seed_slice": result.seed_slice,
                    "avg_dice_2d": float(result.avg_dice_2d),
                    "dice_3d": float(result.dice_3d),
                    "num_slices": len(result.dice_per_slice),
                    "num_valid_slices": num_valid,
                    "ignore_empty_gt": args.ignore_empty_gt,
                }
                all_results.append(vol_entry)
                all_2d_dice.append(result.avg_dice_2d)
                all_3d_dice.append(result.dice_3d)

        all_ranks_results = [None] * world_size
        dist.all_gather_object(all_ranks_results, all_results)
        all_ranks_2d = [None] * world_size
        dist.all_gather_object(all_ranks_2d, all_2d_dice)
        all_ranks_3d = [None] * world_size
        dist.all_gather_object(all_ranks_3d, all_3d_dice)

        if rank == 0:
            flat_results = [r for rr in all_ranks_results for r in rr]
            flat_2d = [v for rv in all_ranks_2d for v in rv]
            flat_3d = [v for rv in all_ranks_3d for v in rv]

            empty_label = "(non-empty slices only)" if args.ignore_empty_gt else "(all slices)"
            print("\n" + "=" * 80)
            print(f"ORGAN {organ_id} SUMMARY  {empty_label}  ({world_size} GPUs, {len(flat_results)} volumes)")
            print("=" * 80)
            if flat_2d:
                print(f"  Dice 2D - Mean: {np.mean(flat_2d):.4f} ± {np.std(flat_2d):.4f}  "
                      f"Best: {np.max(flat_2d):.4f}  Worst: {np.min(flat_2d):.4f}  Median: {np.median(flat_2d):.4f}")
                print(f"  Dice 3D - Mean: {np.mean(flat_3d):.4f} ± {np.std(flat_3d):.4f}  "
                      f"Best: {np.max(flat_3d):.4f}  Worst: {np.min(flat_3d):.4f}  Median: {np.median(flat_3d):.4f}")
            print("-" * 80)
            print(f"  {'Volume':<30} {'Dice2D':>8} {'Dice3D':>8}")
            print("-" * 80)
            for r in flat_results:
                print(f"  {r['volume']:<30} {r['avg_dice_2d']:>8.4f} {r['dice_3d']:>8.4f}")
            print("=" * 80)

            if args.save_summary and flat_results:
                summary = {
                    "config": {
                        "checkpoint": args.ckpt,
                        "data_name": args.data_name,
                        "organ_id": organ_id,
                        "q_index": q_index,
                        "ref_window": args.ref_window,
                        "threshold": args.threshold,
                        "ignore_empty_gt": args.ignore_empty_gt,
                        "seed_quantile": args.seed_quantile if args.seed_random_rng is None else None,
                        "seed_random_rng": args.seed_random_rng,
                        "world_size": world_size,
                    },
                    "statistics": {
                        "num_volumes": len(flat_results),
                        "mean_dice_2d": float(np.mean(flat_2d)) if flat_2d else 0.0,
                        "std_dice_2d": float(np.std(flat_2d)) if flat_2d else 0.0,
                        "mean_dice_3d": float(np.mean(flat_3d)) if flat_3d else 0.0,
                        "std_dice_3d": float(np.std(flat_3d)) if flat_3d else 0.0,
                    },
                    "per_volume": flat_results,
                }
                summary_path = out_dir / f"stage2_summary_organ{organ_id}.json"
                with open(summary_path, "w") as f:
                    json.dump(summary, f, indent=2)
                print(f"Summary saved to {summary_path}")

            global_all_2d.extend(flat_2d)
            global_all_3d.extend(flat_3d)
        else:
            global_all_2d.extend(all_2d_dice)
            global_all_3d.extend(all_3d_dice)

    if rank == 0 and len(organ_ids) > 1 and global_all_2d:
        empty_label = "(non-empty slices only)" if args.ignore_empty_gt else "(all slices)"
        print("\n" + "=" * 80)
        print(f"ALL ORGANS FINAL SUMMARY  {empty_label}  ({len(organ_ids)} organs, {world_size} GPUs)")
        print("=" * 80)
        print(f"  Dice 2D - Mean: {np.mean(global_all_2d):.4f} ± {np.std(global_all_2d):.4f}")
        print(f"  Dice 3D - Mean: {np.mean(global_all_3d):.4f} ± {np.std(global_all_3d):.4f}")
        print("=" * 80)

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="UniPro multi-GPU 3D propagation evaluation")
    parser.add_argument("--config-dir", type=str, default="unipro/config")
    parser.add_argument("--config-name", type=str, default="eval_config.yaml")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pth)")
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs")
    parser.add_argument("--dataset-data-dir", type=str, default="")
    parser.add_argument("--mode", type=str, default="test")
    parser.add_argument("--images-dir-name", type=str, default="image")
    parser.add_argument("--masks-dir-name", type=str, default="annotations")
    parser.add_argument("--mask-suffix", type=str, default="_gt.nii.gz")
    parser.add_argument("--list", type=str, default="")
    parser.add_argument("--image", type=str, default="")
    parser.add_argument("--mask", type=str, default="")
    parser.add_argument("--organ-id", type=int, default=None)
    parser.add_argument("--all-organs", action="store_true")
    parser.add_argument("--data-name", type=str, required=True)
    parser.add_argument("--q-index", type=int, default=None)
    parser.add_argument("--init-mode", type=str, default="")
    parser.add_argument("--init-iter-num", type=int, default=0)
    parser.add_argument("--ref-window", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--ignore-empty-gt",
        action="store_true",
        help="Only compute Dice on slices where the organ is present",
    )
    parser.add_argument("--out-dir", type=str, default="./outputs/propagation")
    parser.add_argument("--save-prob", action="store_true")
    parser.add_argument("--save-summary", action="store_true", default=True)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--master-port", type=str, default="29502")
    parser.add_argument(
        "--seed-quantile", type=float, default=0.5,
        help="Quantile of GT-positive slices used as the seed slice",
    )
    parser.add_argument(
        "--seed-random-rng", type=int, default=None,
        help="Random seed for picking a random GT-positive seed slice",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    config_dir = (project_root / args.config_dir).resolve()
    cfg = load_cfg(config_dir, args.config_name, overrides=[])
    OmegaConf.set_struct(cfg, False)

    if args.all_organs:
        if args.organ_id is not None:
            print("[Args] --all-organs set; ignoring --organ-id.")
        data_cfg = cfg.data.data_config.get(args.data_name)
        if data_cfg is None:
            raise KeyError(f"data_name={args.data_name} not in cfg.data.data_config")
        query_mapping = data_cfg.get("query_mapping")
        if not query_mapping:
            raise KeyError("query_mapping missing in data config")
        organ_ids = sorted(int(k) for k in query_mapping.keys())
    else:
        if args.organ_id is None:
            parser.error("--organ-id required unless --all-organs")
        organ_ids = [int(args.organ_id)]

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    ngpus = len(gpu_ids)
    if ngpus == 0:
        raise ValueError("At least one GPU required (--gpus)")

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
    os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = args.master_port
    os.environ["INIT_METHOD"] = "env://"

    print(f"Spawning {ngpus} processes for Stage-2 propagation inference (GPUs: {gpu_ids})")
    print(f"  Organs:          {organ_ids}")
    print(f"  ignore_empty_gt: {args.ignore_empty_gt}")
    mp.spawn(
        inference_worker,
        nprocs=ngpus,
        args=(ngpus, cfg, args, organ_ids),
    )


if __name__ == "__main__":
    main()
    sys.exit(0)
