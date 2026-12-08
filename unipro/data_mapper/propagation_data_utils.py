from __future__ import annotations

import warnings
warnings.filterwarnings(
    "ignore",
    message=".*could work incorrectly in ReplayMode.*",
    category=UserWarning,
)

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, WeightedRandomSampler

from albumentations import (
    Compose,
    GaussianBlur,
    GaussNoise,
    GridDistortion,
    HorizontalFlip,
    LongestMaxSize,
    Normalize,
    PadIfNeeded,
    RandomBrightnessContrast,
    ReplayCompose,
    ShiftScaleRotate,
)
from albumentations.pytorch import ToTensorV2

from .datasampler import WeightedDistributedSampler
from .propagation_dataloader import Propagation3DDataset, Propagation3DCollateFn


class AlbumentationsQueueTransform:

    def __init__(self, spatial_transform: ReplayCompose, appearance_transform: Compose):
        self.spatial_transform = spatial_transform
        self.appearance_transform = appearance_transform

    def __call__(self, sample):
        image = sample["image"].numpy().transpose(1, 2, 0).astype("uint8")
        mask = sample["sem_seg"].numpy().astype("uint8")
        augmented = self.spatial_transform(image=image, mask=mask)
        augmented = self.appearance_transform(image=augmented["image"], mask=augmented["mask"])
        sample["image"] = augmented["image"]
        sample["sem_seg"] = augmented["mask"].long()
        return sample

    def apply_to_queue(self, images, masks):
        transformed_images = []
        transformed_masks = []
        replay = None

        for image_tensor, mask_tensor in zip(images, masks):
            image = image_tensor.numpy().transpose(1, 2, 0).astype("uint8")
            mask = mask_tensor.numpy().astype("uint8")
            if replay is None:
                spatial_aug = self.spatial_transform(image=image, mask=mask)
                replay = spatial_aug["replay"]
            else:
                spatial_aug = ReplayCompose.replay(replay, image=image, mask=mask)

            appearance_aug = self.appearance_transform(
                image=spatial_aug["image"], mask=spatial_aug["mask"]
            )
            transformed_images.append(appearance_aug["image"])
            transformed_masks.append(appearance_aug["mask"].long())

        return transformed_images, transformed_masks


def build_train_transform(long_size: int = 512, final_size: int = 512):
    spatial_transform = ReplayCompose(
        [
            LongestMaxSize(max_size=long_size),
            PadIfNeeded(
                min_height=final_size,
                min_width=final_size,
                border_mode=0,
                value=0,
                mask_value=0,
            ),
            HorizontalFlip(p=0.5),
            ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.05,
                rotate_limit=45,
                p=0.3,
                border_mode=0,
                value=0,
                mask_value=0,
            ),
            GridDistortion(p=0.3, border_mode=0, value=0, mask_value=0),
        ]
    )
    appearance_transform = Compose(
        [
            RandomBrightnessContrast(p=0.4),
            GaussianBlur(p=0.3),
            GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            Normalize(
                mean=(0.26, 0.26, 0.26),
                std=(0.30, 0.30, 0.30),
                max_pixel_value=255.0,
            ),
            ToTensorV2(transpose_mask=True),
        ]
    )
    return AlbumentationsQueueTransform(spatial_transform, appearance_transform)


def build_eval_transform(final_size: int = 512):
    spatial_transform = ReplayCompose(
        [
            LongestMaxSize(max_size=final_size),
            PadIfNeeded(
                min_height=final_size,
                min_width=final_size,
                border_mode=0,
                value=0,
                mask_value=0,
            ),
        ]
    )
    appearance_transform = Compose(
        [
            Normalize(
                mean=(0.26, 0.26, 0.26),
                std=(0.30, 0.30, 0.30),
                max_pixel_value=255.0,
            ),
            ToTensorV2(transpose_mask=True),
        ]
    )
    return AlbumentationsQueueTransform(spatial_transform, appearance_transform)


def get_propagation_loader(
    cfg,
    *,
    mode: str = "train",
    propagation_stride: int | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    pin_memory: bool = True,
):
    propagation_stride = propagation_stride or getattr(cfg.training, "propagation_stride", 1)
    batch_size = batch_size or getattr(cfg.training, "stage2_batch_size", 1)
    num_workers = num_workers if num_workers is not None else getattr(cfg.training, "num_workers", 4)
    
    use_whole_volume = getattr(cfg.training, "use_whole_volume", False)

    if mode == "train":
        transform_wrapper = build_train_transform()
    else:
        transform_wrapper = build_eval_transform()

    dataset = Propagation3DDataset(
        cfg,
        mode=mode,
        transform=transform_wrapper,
        propagation_stride=propagation_stride,
        three_channel=True,
        use_whole_volume=use_whole_volume,
    )

    sampler = None
    if len(dataset.sample_weight_list) > 0:
        weights = torch.from_numpy(np.array(dataset.sample_weight_list))
        num_samples = int(len(dataset)) // 4
        if dist.is_available() and dist.is_initialized():
            sampler = WeightedDistributedSampler(dataset, weights, num_samples=num_samples)
        else:
            sampler = WeightedRandomSampler(weights.double(), num_samples=num_samples, replacement=True)

    debug_mode = bool(getattr(cfg.training, "debug_mode", False))
    dl_timeout = int(getattr(cfg.training, "dataloader_timeout", 300)) if debug_mode else 0

    collate_fn = Propagation3DCollateFn(pad_queues=True)
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None and mode == "train"),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        persistent_workers=(num_workers > 0),
        timeout=dl_timeout,
    )
    return train_loader


__all__ = [
    "AlbumentationsQueueTransform",
    "build_train_transform",
    "build_eval_transform",
    "get_propagation_loader",
]
