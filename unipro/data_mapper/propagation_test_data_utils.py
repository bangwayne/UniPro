from __future__ import annotations


import torch
from torch.utils.data import DataLoader

from .test_data_utils import AlbuTransformWrapper, build_test_image_transform
from .propagation_test_dataset import (
    PropagationTestDataset,
    VolumeItem,
    parse_list_file,
)


def get_volume_test_loader(
    *,
    dataset_data_dir: str = "",
    mode: str = "test",
    images_dir_name: str = "image",
    masks_dir_name: str = "annotations",
    mask_suffix: str = "_gt.nii.gz",
    organ_id: int,
    data_name: str,
    list_file: str = "",
    image_path: str = "",
    mask_path: str = "",
    batch_size: int = 1,
    num_workers: int = 0,
    apply_slice_transform: bool = True,
    long_size: int = 512,
):

    slice_transform = None
    if apply_slice_transform:
        slice_transform = AlbuTransformWrapper(build_test_image_transform())

    if dataset_data_dir:
        dataset = PropagationTestDataset(
            dataset_data_dir=dataset_data_dir,
            mode=mode,
            images_dir_name=images_dir_name,
            masks_dir_name=masks_dir_name,
            mask_suffix=mask_suffix,
            organ_id=organ_id,
            data_name=data_name,
            filter_has_organ=False,
            slice_transform=slice_transform,
            long_size=long_size,
        )
    elif list_file:
        items = parse_list_file(list_file)
        dataset = PropagationTestDataset(
            organ_id=organ_id,
            data_name=data_name,
            items=items,
            filter_has_organ=False,
            slice_transform=slice_transform,
            long_size=long_size,
        )
    else:
        if not image_path or not mask_path:
            raise ValueError("Provide dataset_data_dir OR list_file OR (image_path and mask_path).")
        items = [VolumeItem(image_path=image_path, mask_path=mask_path, organ_id=int(organ_id), data_name=data_name)]
        dataset = PropagationTestDataset(
            organ_id=organ_id,
            data_name=data_name,
            items=items,
            filter_has_organ=False,
            slice_transform=slice_transform,
            long_size=long_size,
        )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader
