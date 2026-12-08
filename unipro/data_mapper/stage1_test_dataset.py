from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset

from ..inference.resize_transform import SegmentationPreprocessor


class Stage1TestDataset(Dataset):

    def __init__(
        self,
        cfg,
        *,
        dataset_name: str,
        mode: str = "test",
        images_dir_name: str = "image",
        masks_dir_name: str = "annotations",
        long_size: int = 512,
    ):
        self.long_size = long_size
        self.resize_processor = SegmentationPreprocessor(long_size=long_size)

        data_cfg = cfg.data.data_config
        dataset_path = Path(cfg.data.dataset_path) / dataset_name / "Data"
        img_dir = dataset_path / mode / images_dir_name
        msk_dir = dataset_path / mode / masks_dir_name

        if not img_dir.exists():
            raise FileNotFoundError(f"Image dir not found: {img_dir}")
        if not msk_dir.exists():
            raise FileNotFoundError(f"Mask dir not found: {msk_dir}")

        ds_cfg = data_cfg[dataset_name]
        ndim = int(ds_cfg["ndim"])
        unique_labels = list(ds_cfg["unique_labels"])
        query_mapping = dict(ds_cfg["query_mapping"])

        self.metadata: List[Tuple] = []
        self._load_metadata(
            img_dir, msk_dir, ndim, unique_labels, query_mapping, dataset_name
        )

        if not self.metadata:
            raise RuntimeError(
                f"No valid (slice, organ) pairs found under {dataset_path} "
                f"(mode={mode}) for dataset {dataset_name}"
            )
        print(
            f"[Stage1TestDataset] {dataset_name}: {len(self.metadata)} "
            f"(slice, organ) pairs (non-empty GT only), ndim={ndim}"
        )

    def _load_metadata(self, img_dir, msk_dir, ndim, unique_labels,
                       query_mapping, dataset_name):
        slice_count = 0

        if ndim == 3:
            for img_path in sorted(img_dir.glob("*.nii*")):
                stem = img_path.name.replace(".nii.gz", "").replace(".nii", "")
                mask_path = msk_dir / f"{stem}_gt.nii.gz"
                if not mask_path.exists():
                    mask_path = msk_dir / img_path.name
                if not mask_path.exists():
                    continue

                array_mask = sitk.GetArrayFromImage(
                    sitk.ReadImage(str(mask_path))
                )
                num_slices, H_orig, W_orig = array_mask.shape

                for slice_index in range(num_slices):
                    slice_mask = array_mask[slice_index]
                    for label_id in unique_labels:
                        if (slice_mask == label_id).any():
                            q_index, organ_name = query_mapping[label_id]
                            self.metadata.append((
                                str(img_path),
                                str(mask_path),
                                slice_index,
                                num_slices,
                                H_orig,
                                W_orig,
                                unique_labels,
                                int(label_id),
                                int(q_index),
                                str(organ_name),
                                img_path.name,
                                dataset_name,
                                ndim,
                            ))
                            slice_count += 1

        elif ndim == 2:
            for img_path in sorted(img_dir.glob("*.png")):
                stem = img_path.stem
                mask_path = msk_dir / f"{stem}_gt.png"
                if not mask_path.exists():
                    mask_path = msk_dir / img_path.name
                if not mask_path.exists():
                    continue

                array_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                H_orig, W_orig = array_mask.shape

                for label_id in unique_labels:
                    if (array_mask == label_id).any():
                        q_index, organ_name = query_mapping[label_id]
                        self.metadata.append((
                            str(img_path),
                            str(mask_path),
                            0,
                            1,
                            H_orig,
                            W_orig,
                            unique_labels,
                            int(label_id),
                            int(q_index),
                            str(organ_name),
                            img_path.name,
                            dataset_name,
                            ndim,
                        ))
                        slice_count += 1
        else:
            raise ValueError(f"Unsupported ndim={ndim}")

        print(f"[Stage1TestDataset] loaded {slice_count} non-empty (slice, organ) pairs")

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Dict:
        (img_path, mask_path, slice_index, num_slices, H_orig, W_orig,
         unique_labels, label_id, q_index, organ_name,
         filename, data_name, ndim) = self.metadata[idx]

        if ndim == 3:
            img_arr = sitk.GetArrayFromImage(
                sitk.ReadImage(img_path)
            ).astype(np.float32)
            msk_arr = sitk.GetArrayFromImage(
                sitk.ReadImage(mask_path)
            ).astype(np.int64)

            gray = torch.from_numpy(img_arr[slice_index]).float()
            ori_image = gray.unsqueeze(0).repeat(3, 1, 1)
            ori_sem_seg = torch.from_numpy(msk_arr[slice_index]).long()
        else:
            img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
            ori_image = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float()
            msk_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE).astype(np.int64)
            ori_sem_seg = torch.from_numpy(msk_gray).long()

        image_p, sem_seg_p, size_info, pad_info, scale_factor = \
            self.resize_processor.resize_and_pad(ori_image, ori_sem_seg)

        img_np = image_p.numpy().transpose(1, 2, 0).astype(np.uint8)
        img_np = img_np.astype(np.float32) / 255.0
        img_np = (img_np - 0.26) / 0.30
        image_t = torch.from_numpy(img_np.transpose(2, 0, 1)).float()

        single_mask = (sem_seg_p == label_id).bool().unsqueeze(0)
        target = {
            "labels": torch.tensor(unique_labels).long(),
            "masks": single_mask,
        }

        gt_np = (ori_sem_seg.numpy() == label_id).astype(np.uint8)

        return {
            "image":        image_t,
            "sem_seg":      sem_seg_p,
            "q_index":      q_index,
            "target":       target,
            "size_info":    size_info,
            "pad_info":     pad_info,
            "scale_factor": scale_factor,
            "height":       H_orig,
            "width":        W_orig,
            "file_name":    filename,
            "image_path":   img_path,
            "mask_path":    mask_path,
            "slice_index":  slice_index,
            "num_slices":   num_slices,
            "label_id":     label_id,
            "organ_name":   organ_name,
            "data_name":    data_name,
            "H_orig":       H_orig,
            "W_orig":       W_orig,
            "gt_slice":     gt_np,
        }
