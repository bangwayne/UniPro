from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .inference import InferenceCore


@dataclass
class PropagationResult:
    seed_slice: int
    prob_padded: torch.Tensor
    pred_padded: torch.Tensor
    dice_per_slice: List[float]
    avg_dice_2d: float
    dice_3d: float
    pred_restored: Optional[np.ndarray] = None
    prob_restored: Optional[np.ndarray] = None


class PropagationInferenceCore(InferenceCore):

    def __init__(self, cfg, *, init_modes: Optional[List[str]] = None, init_iter_num: Optional[int] = None):
        super().__init__(cfg)
        self.init_modes = init_modes
        self.init_iter_num = int(init_iter_num) if init_iter_num is not None else int(self.iter_num)
        self.anchor_pinning = getattr(cfg.testing, "anchor_pinning", True)
        self.confidence_gate_queue = getattr(cfg.testing, "confidence_gate_queue", False)
        self.area_change_threshold = getattr(cfg.testing, "area_change_threshold", 0.15)

    @staticmethod
    def _dice(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> float:
        a = a.to(torch.float32)
        b = b.to(torch.float32)
        inter = (a * b).sum().item()
        denom = a.sum().item() + b.sum().item()
        if denom == 0:
            return 1.0
        return float((2.0 * inter + eps) / (denom + eps))

    @staticmethod
    def find_seed_slice(
        mask_queues: torch.Tensor,
        organ_id: int,
        *,
        quantile: float = 0.5,
        rng: Optional["np.random.RandomState"] = None,
    ) -> int:
        if mask_queues.ndim != 3:
            raise ValueError(f"mask_queues must be [D,H,W], got {tuple(mask_queues.shape)}")
        organ_id = int(organ_id)
        if organ_id == 0:
            present = (mask_queues > 0).flatten(1).any(dim=1)
        else:
            present = (mask_queues == organ_id).flatten(1).any(dim=1)
        idxs = torch.where(present)[0]
        n = idxs.numel()
        if n == 0:
            raise RuntimeError(f"Organ id {organ_id} not present in this volume (mask_queues).")
        if rng is not None:
            pick = int(rng.randint(0, n))
        else:
            q = float(quantile)
            if not (0.0 <= q <= 1.0):
                raise ValueError(f"quantile must be in [0,1], got {q}")
            pick = min(int(q * n), n - 1)
        return int(idxs[pick].item())

    @torch.no_grad()
    def _predict_in_context(
        self,
        *,
        query_img: torch.Tensor,
        ref_imgs: torch.Tensor,
        ref_masks: torch.Tensor,
        q_index: int,
        use_semantic_query: bool = False,
    ) -> torch.Tensor:
        query_tensor = query_img.unsqueeze(0)
        batched_inputs = [
            {"image": query_img, "ref_img": ref_imgs, "ref_mask": ref_masks, "q_index": int(q_index)}
        ]
        object_summaries, pixel_readout = self.process_ref_inputs(batched_inputs, query_tensor)
        fused = self.fuse_feature_dicts(pixel_readout)
        outputs = self.Transformer_Decoder(
            fused,
            click_mode="5" if use_semantic_query else "3",
            query_index=[int(q_index)],
            object_summarizer=object_summaries,
        )
        prob = self.single_inference([{"image": query_img}], outputs).sigmoid()
        return prob

    @torch.no_grad()
    def predict_slice(
        self,
        query_img: torch.Tensor,
        ref_imgs: torch.Tensor,
        ref_masks: torch.Tensor,
        q_index: int,
        use_semantic_query: bool = False,
    ) -> torch.Tensor:
        return self._predict_in_context(
            query_img=query_img[0],
            ref_imgs=ref_imgs[0],
            ref_masks=ref_masks[0],
            q_index=q_index,
            use_semantic_query=use_semantic_query,
        )

    @torch.no_grad()
    def predict_initial_mask(
        self,
        *,
        query_img: torch.Tensor,
        sem_seg: torch.Tensor,
        organ_id: int,
        q_index: int,
        ref_img: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, bool]:
        modes = self.init_modes if self.init_modes is not None else self.testing_click_mode
        if isinstance(modes, str):
            modes = [modes]
        use_semantic_query = ("2" not in modes) and ("1" in modes)

        if "2" in modes and ref_img is not None and ref_mask is not None:
            ref_imgs = ref_img.unsqueeze(0).to(self.device)
            ref_masks = ref_mask.unsqueeze(0).to(self.device)
            return self.predict_slice(query_img, ref_imgs, ref_masks, q_index), False

        if int(organ_id) == 0:
            target_mask = (sem_seg > 0)
        else:
            target_mask = (sem_seg == int(organ_id))

        seed_input: Dict = {
            "image": query_img[0],
            "q_index": int(q_index),
            "sem_seg": sem_seg.long(),
            "epoch": 0,
            "file_name": "seed",
            "width": int(query_img.shape[-1]),
            "height": int(query_img.shape[-2]),
            "target": {
                "labels": torch.tensor([int(organ_id)], device=self.device, dtype=torch.long),
                "masks": target_mask.unsqueeze(0).to(torch.bool),
            },
            "size_info": (int(query_img.shape[-2]), int(query_img.shape[-1])),
            "pad_info": (0, 0, 0, 0),
            "scale_factor": 1.0,
        }

        prev_mode = self.testing_click_mode
        prev_iter = self.iter_num
        self.testing_click_mode = list(modes)
        self.iter_num = int(self.init_iter_num)
        try:
            result_dict, _ = self.iter_inference([seed_input])
        finally:
            self.testing_click_mode = prev_mode
            self.iter_num = prev_iter

        last_iter = max(result_dict.keys())
        return result_dict[last_iter][0].to(self.device).unsqueeze(0), use_semantic_query

    def propagate_from_queues(
        self,
        *,
        image_queues: torch.Tensor,
        mask_queues: torch.Tensor,
        organ_id: int,
        q_index: int,
        ref_window: int = 4,
        threshold: float = 0.5,
        ignore_empty_gt: bool = False,
        size_infos: Optional[List[Tuple[int, int]]] = None,
        pad_infos: Optional[List[Tuple[int, int, int, int]]] = None,
        ref_img: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
        seed_quantile: float = 0.5,
        seed_rng: Optional["np.random.RandomState"] = None,
    ) -> PropagationResult:
        if image_queues.ndim != 4:
            raise ValueError(f"image_queues must be [D,3,H,W], got {tuple(image_queues.shape)}")
        if mask_queues.ndim != 3:
            raise ValueError(f"mask_queues must be [D,H,W], got {tuple(mask_queues.shape)}")
        if image_queues.shape[0] != mask_queues.shape[0]:
            raise ValueError("image_queues and mask_queues must have same D.")

        device = self.device
        image_queues = image_queues.to(device)
        mask_queues = mask_queues.to(device)

        d, _, h, w = image_queues.shape
        organ_id = int(organ_id)
        q_index = int(q_index)
        ref_window = max(1, int(ref_window))

        seed = self.find_seed_slice(mask_queues, organ_id, quantile=seed_quantile, rng=seed_rng)

        seed_img = image_queues[seed]
        seed_sem_raw = mask_queues[seed].long()

        seed_prob_1hw, use_semantic_query = self.predict_initial_mask(
            query_img=seed_img.unsqueeze(0),
            sem_seg=seed_sem_raw,
            organ_id=organ_id,
            q_index=q_index,
            ref_img=ref_img,
            ref_mask=ref_mask,
        )

        prob_vol = torch.zeros((d, 1, h, w), device=device, dtype=torch.float32)
        prob_vol[seed] = seed_prob_1hw.unsqueeze(0) if seed_prob_1hw.ndim == 2 else seed_prob_1hw

        f_refs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        f_refs.append((seed_img, (prob_vol[seed] > threshold).float()))
        for z in range(seed + 1, d):
            query_img = image_queues[z]
            if self.anchor_pinning and len(f_refs) > 1:
                anchor_ref = f_refs[0]
                recent_refs = f_refs[1:][-(ref_window - 1):]
                use_refs = [anchor_ref] + recent_refs
            else:
                use_refs = f_refs[-ref_window:]
            ref_imgs = torch.stack([x[0] for x in use_refs], dim=0)
            ref_masks = torch.stack([x[1] for x in use_refs], dim=0)

            prob = self._predict_in_context(
                query_img=query_img,
                ref_imgs=ref_imgs,
                ref_masks=ref_masks,
                q_index=q_index,
                use_semantic_query=use_semantic_query,
            )
            prob_vol[z] = prob[0]

            if self.confidence_gate_queue:
                cur_area  = (prob[0] > threshold).float().mean().item()
                prev_area = float(f_refs[-1][1].float().mean().item()) if f_refs else cur_area
                if abs(cur_area - prev_area) < self.area_change_threshold:
                    f_refs.append((query_img, (prob[0] > threshold).float()))
            else:
                f_refs.append((query_img, (prob[0] > threshold).float()))

        b_refs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        b_refs.append((seed_img, (prob_vol[seed] > threshold).float()))
        for z in range(seed - 1, -1, -1):
            query_img = image_queues[z]
            if self.anchor_pinning and len(b_refs) > 1:
                anchor_ref = b_refs[0]
                recent_refs = b_refs[1:][-(ref_window - 1):]
                use_refs = [anchor_ref] + recent_refs
            else:
                use_refs = b_refs[-ref_window:]
            ref_imgs = torch.stack([x[0] for x in use_refs], dim=0)
            ref_masks = torch.stack([x[1] for x in use_refs], dim=0)

            prob = self._predict_in_context(
                query_img=query_img,
                ref_imgs=ref_imgs,
                ref_masks=ref_masks,
                q_index=q_index,
                use_semantic_query=use_semantic_query,
            )
            prob_vol[z] = prob[0]

            if self.confidence_gate_queue:
                cur_area  = (prob[0] > threshold).float().mean().item()
                prev_area = float(b_refs[-1][1].float().mean().item()) if b_refs else cur_area
                if abs(cur_area - prev_area) < self.area_change_threshold:
                    b_refs.append((query_img, (prob[0] > threshold).float()))
            else:
                b_refs.append((query_img, (prob[0] > threshold).float()))

        pred_bin = (prob_vol[:, 0] > float(threshold)).to(torch.uint8)

        if organ_id == 0:
            gt_bin = (mask_queues > 0).to(torch.uint8)
        else:
            gt_bin = (mask_queues == organ_id).to(torch.uint8)

        dice_per_slice: List[float] = []
        valid_dice: List[float] = []
        for z in range(d):
            gt_pixels = gt_bin[z].sum().item()
            if ignore_empty_gt and gt_pixels == 0:
                dice_per_slice.append(float("nan"))
                continue
            dice_val = self._dice(pred_bin[z], gt_bin[z])
            dice_per_slice.append(dice_val)
            valid_dice.append(dice_val)
        avg_dice_2d = float(np.mean(valid_dice)) if valid_dice else 0.0
        if ignore_empty_gt:
            valid_slices = (gt_bin.view(d, -1).sum(dim=1) > 0)
            if valid_slices.any():
                pred_valid = pred_bin[valid_slices].flatten()
                gt_valid = gt_bin[valid_slices].flatten()
                dice_3d = self._dice(pred_valid, gt_valid)
            else:
                dice_3d = 0.0
        else:
            dice_3d = self._dice(pred_bin.flatten(), gt_bin.flatten())

        pred_restored = None
        prob_restored = None
        if size_infos is not None and pad_infos is not None:
            restored_pred_slices = []
            restored_prob_slices = []
            for z in range(d):
                prob_1hw = prob_vol[z].detach().cpu()
                restored_prob = self.size_preprocessor.unpad_and_resize(
                    prob_1hw, original_size=size_infos[z], pad=pad_infos[z]
                )[0].numpy().astype(np.float32)
                restored_pred = (restored_prob > float(threshold)).astype(np.uint8)
                restored_prob_slices.append(restored_prob)
                restored_pred_slices.append(restored_pred)
            prob_restored = np.stack(restored_prob_slices, axis=0)
            pred_restored = np.stack(restored_pred_slices, axis=0)

        return PropagationResult(
            seed_slice=seed,
            prob_padded=prob_vol.detach().cpu(),
            pred_padded=pred_bin.detach().cpu(),
            dice_per_slice=dice_per_slice,
            avg_dice_2d=avg_dice_2d,
            dice_3d=dice_3d,
            pred_restored=pred_restored,
            prob_restored=prob_restored,
        )
