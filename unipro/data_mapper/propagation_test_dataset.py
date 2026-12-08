from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset

from ..inference.resize_transform import SegmentationPreprocessor


@dataclass
class VolumeItem:
    image_path: str
    mask_path: str
    organ_id: int
    data_name: str = "default"


class PropagationTestDataset(Dataset):

    def __init__(
        self,
        *,
        dataset_data_dir: str = "",
        mode: str = "test",
        images_dir_name: str = "image",
        masks_dir_name: str = "annotations",
        mask_suffix: str = "_gt.nii.gz",
        organ_id: int,
        data_name: str = "default",
        items: Optional[List[VolumeItem]] = None,
        filter_has_organ: bool = False,
        slice_transform=None,
        long_size: int = 512,
        transform=None,
    ):
        self.mode = mode
        self.images_dir_name = images_dir_name
        self.masks_dir_name = masks_dir_name
        self.mask_suffix = mask_suffix
        self.organ_id = int(organ_id)
        self.data_name = str(data_name)
        self.transform = transform
        self.slice_transform = slice_transform
        self.resize_processor = SegmentationPreprocessor(long_size=int(long_size)) if slice_transform is not None else None

        if items is not None:
            self.items = items
            return

        if not dataset_data_dir:
            raise ValueError("PropagationTestDataset requires dataset_data_dir or explicit items.")

        root = Path(dataset_data_dir)
        img_dir = root / mode / images_dir_name
        msk_dir = root / mode / masks_dir_name
        if not img_dir.exists():
            raise FileNotFoundError(f"Image dir not found: {img_dir}")
        if not msk_dir.exists():
            raise FileNotFoundError(f"Mask dir not found: {msk_dir}")

        items_out: List[VolumeItem] = []
        for img_path in sorted(img_dir.glob("*.nii*")):
            stem = img_path.name.replace(".nii.gz", "").replace(".nii", "")
            mask_path = msk_dir / f"{stem}{mask_suffix}"
            if not mask_path.exists():
                continue

            if filter_has_organ:
                try:
                    itk_mask = sitk.ReadImage(str(mask_path))
                    arr = sitk.GetArrayFromImage(itk_mask)
                    if not np.any(arr == self.organ_id):
                        continue
                except Exception:
                    continue

            items_out.append(
                VolumeItem(
                    image_path=str(img_path),
                    mask_path=str(mask_path),
                    organ_id=self.organ_id,
                    data_name=self.data_name,
                )
            )

        if not items_out:
            raise RuntimeError(f"No volumes found under {root} (mode={mode}) for organ_id={self.organ_id}.")
        self.items = items_out

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        img_itk = sitk.ReadImage(item.image_path)
        msk_itk = sitk.ReadImage(item.mask_path)

        img = sitk.GetArrayFromImage(img_itk).astype(np.float32)
        msk = sitk.GetArrayFromImage(msk_itk).astype(np.int64)

        sample = {
            "image": torch.from_numpy(img).float(),
            "mask": torch.from_numpy(msk).long(),
            "organ_id": int(item.organ_id),
            "data_name": str(item.data_name),
            "image_path": str(item.image_path),
            "mask_path": str(item.mask_path),
        }

        if self.slice_transform is not None and self.resize_processor is not None:
            imgs_t = []
            masks_t = []
            size_infos = []
            pad_infos = []
            scale_factors = []
            for z in range(img.shape[0]):
                gray = torch.from_numpy(img[z]).float()
                ori_img = gray.unsqueeze(0).repeat(3, 1, 1)
                ori_msk = torch.from_numpy(msk[z]).long()
                image_p, sem_seg_p, size_info, pad_info, scale_factor = self.resize_processor.resize_and_pad(
                    ori_img, ori_msk
                )
                transformed = self.slice_transform({"image": image_p, "sem_seg": sem_seg_p})
                imgs_t.append(transformed["image"])
                masks_t.append(transformed["sem_seg"])
                size_infos.append(size_info)
                pad_infos.append(pad_info)
                scale_factors.append(scale_factor)

            sample["image_slices"] = torch.stack(imgs_t, dim=0)
            sample["mask_slices"] = torch.stack(masks_t, dim=0)
            sample["size_infos"] = size_infos
            sample["pad_infos"] = pad_infos
            sample["scale_factors"] = scale_factors

            sample["image_queues"] = sample["image_slices"]
            sample["mask_queues"] = sample["mask_slices"]
            sample["slice_indices"] = list(range(sample["image_slices"].shape[0]))
            sample["queue_size"] = int(sample["image_slices"].shape[0])

        if self.transform is not None:
            sample = self.transform(sample)
        return sample


def parse_list_file(list_path: str) -> List[VolumeItem]:
    items: List[VolumeItem] = []
    p = Path(list_path)
    with p.open("r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                raise ValueError(f"Invalid line in {list_path}: {line}")
            image_path, mask_path, organ_id_s = parts[:3]
            data_name = parts[3] if len(parts) >= 4 else "default"
            items.append(VolumeItem(image_path=image_path, mask_path=mask_path, organ_id=int(organ_id_s), data_name=data_name))
    return items
