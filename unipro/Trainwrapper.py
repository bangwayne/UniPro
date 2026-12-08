import logging
import torch
from typing import Dict
import random
from .UniPro_model import UniProModel
from .modeling.loss import dice_loss_3d, sigmoid_ce_loss_3d
from .utils.point_sampler import PointSampler
from .modeling.point_encoder.point_feature_map_encoder import get_batch_point_feature_map
import torch.nn.functional as F

log = logging.getLogger()


class UniProTrainWrapper(UniProModel):
    def __init__(self, cfg):
        super().__init__(cfg)

        self.iter_num = cfg.training.iter_num
        self.training_click_mode = cfg.training.training_click_mode
        self.sampling_probs = cfg.training.sampling_probs
        self.click_loss_weight = cfg.training.click_loss_weight
        self.num_ref = cfg.data.num_ref
        self.propagation_num_ref = getattr(cfg.training, "propagation_num_ref", 4)
        self.initial_propagation_loss_weight = getattr(
            cfg.training, "initial_loss_weight", 1.0
        )
        self.empty_loss_weight = float(getattr(cfg.training, "empty_loss_weight", 20.0))
        self.empty_loss_bce_weight = float(getattr(cfg.training, "empty_loss_bce_weight", 0.1))

        self.iter_num_mode1 = int(getattr(cfg.training, "iter_num_mode1", 1))
        self.iter_num_mode2 = int(getattr(cfg.training, "iter_num_mode2", 1))
        self.anchor_pinning = getattr(cfg.training, "anchor_pinning", True)
        self.stage2_aux_weight = float(getattr(cfg.training, "stage2_aux_weight", 0.2))
        self.stage2_init_weight = float(getattr(cfg.training, "stage2_init_weight", 0.2))
        self.stage2_prop_weight = float(getattr(cfg.training, "stage2_prop_weight", 1.0))
        self.stage2_enable_backward_prop = bool(getattr(cfg.training, "stage2_enable_backward_prop", False))
        self.stage2_backward_weight = float(getattr(cfg.training, "stage2_backward_weight", 0.7))
        self.stage2_backward_gt_anchor_weight = float(
            getattr(cfg.training, "stage2_backward_gt_anchor_weight", 5.0)
        )
        self.stage2_seed_switch_epoch = int(
            getattr(cfg.training, "stage2_seed_switch_epoch",
                    max(1, (int(getattr(cfg.training, "stage2_epochs", 150)) - 100) // 2 + 100))
        )


        if getattr(cfg.training, "stage2_freeze_backbone", False):
            for param in self.backbone.parameters():
                param.requires_grad = False
            log.info("[stage2] backbone frozen")

    def forward(self, batched_inputs):
        if isinstance(batched_inputs, dict):
            if batched_inputs.get("stage2_mode") == "mixed":
                return self.iter_stage2_mixed(
                    batched_inputs.get("aux_2d_batch"),
                    batched_inputs.get("propagation_batch"),
                    epoch=int(batched_inputs.get("epoch", 0)),
                )
        return self.iter_training(batched_inputs)

    def iter_training(
        self,
        batched_inputs,
        collect_predictions: bool = False,
        return_sampled_mode: bool = False,
        max_iters: int | None = None,
    ):
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = torch.stack(images, dim=0)
        height, width = images[0].shape[-2], images[0].shape[-1]
        mode = []
        sampled_element = random.choices(self.training_click_mode, weights=self.sampling_probs, k=1)[0]
        mode.append(sampled_element)
        query_index = [x["q_index"] for x in batched_inputs]
        Sampler = PointSampler()
        batch_data_with_point = Sampler.initial_test_points(batch_data=batched_inputs, device=self.device)

        epoch_num = batch_data_with_point[0]['epoch']
        total_iter_num = self.iter_num
        iter_num_m1 = min(self.iter_num_mode1, max_iters) if max_iters is not None else self.iter_num_mode1
        iter_num_m2 = min(self.iter_num_mode2, max_iters) if max_iters is not None else self.iter_num_mode2
        last_predictions = None
        if '1' in mode:
            backbone_features = self.backbone(images)
            fused_features = self.fuse_feature_dicts(backbone_features)
            losses_initialized_m1 = False
            for iter_m1 in range(iter_num_m1):
                if iter_m1 == 0:
                    outputs = self.Transformer_Decoder(
                        fused_features,
                        click_mode='0',
                        query_index=query_index,
                    )
                    if "target" in batched_inputs[0]:
                        gt_instances = [x["target"] for x in batched_inputs]
                        targets = self.prepare_targets(gt_instances, images)
                    else:
                        targets = None
                    iter_losses_m1 = self.criterion(outputs, targets)
                    losses = {key: iter_losses_m1[key].clone() for key in iter_losses_m1}
                    losses_initialized_m1 = True
                    processed_mask_results = self.single_inference(batched_inputs, outputs).sigmoid()
                    for bs_index in range(len(batch_data_with_point)):
                        batch_data_with_point[bs_index]['seg_result'] = processed_mask_results[bs_index]
                    last_predictions = processed_mask_results.detach()
                else:
                    batch_data_with_point = Sampler.get_next_points_component(
                        batch_data_with_point, device=self.device, click_index=iter_m1
                    )
                    outputs = self.run_click_transformer(
                        batch_data_with_point, backbone_features, click_mode="1",
                        query_index=query_index,
                    )
                    if "target" in batched_inputs[0]:
                        gt_instances = [x["target"] for x in batched_inputs]
                        targets = self.prepare_targets(gt_instances, images)
                    else:
                        targets = None
                    iter_losses_m1 = self.criterion(outputs, targets, cal_class_loss=False)
                    if not losses_initialized_m1:
                        losses = {key: torch.zeros_like(iter_losses_m1[key]) for key in iter_losses_m1}
                        losses_initialized_m1 = True
                    for key in iter_losses_m1:
                        losses[key] = losses[key] + iter_losses_m1[key] * self.click_loss_weight
                    processed_mask_results = self.single_inference(batched_inputs, outputs).sigmoid()
                    for bs_index in range(len(batch_data_with_point)):
                        batch_data_with_point[bs_index]['seg_result'] = processed_mask_results[bs_index]
                    last_predictions = processed_mask_results.detach()

        if '2' in mode:
            object_summaries, pixel_readout = self.process_ref_inputs(batched_inputs, images)
            fused_features = self.fuse_feature_dicts(pixel_readout)
            losses_initialized_m2 = False
            for iter_m2 in range(iter_num_m2):
                if iter_m2 == 0:
                    outputs = self.Transformer_Decoder(
                        fused_features,
                        click_mode='3',
                        query_index=query_index,
                        object_summarizer=object_summaries
                    )
                    if "target" in batched_inputs[0]:
                        gt_instances = [x["target"] for x in batched_inputs]
                        targets = self.prepare_targets(gt_instances, images)
                    else:
                        targets = None
                    iter_losses_m2 = self.criterion(outputs, targets)
                    losses = {key: iter_losses_m2[key].clone() for key in iter_losses_m2}
                    losses_initialized_m2 = True
                    processed_mask_results = self.single_inference(batched_inputs, outputs).sigmoid()
                    for bs_index in range(len(batch_data_with_point)):
                        batch_data_with_point[bs_index]['seg_result'] = processed_mask_results[bs_index]
                    last_predictions = processed_mask_results.detach()
                else:
                    batch_data_with_point = Sampler.get_next_points_component(
                        batch_data_with_point, device=self.device, click_index=iter_m2
                    )
                    outputs = self.run_click_transformer(
                        batch_data_with_point, pixel_readout, click_mode="4",
                        object_summarizer=object_summaries,
                        query_index=query_index,
                    )
                    if "target" in batched_inputs[0]:
                        gt_instances = [x["target"] for x in batched_inputs]
                        targets = self.prepare_targets(gt_instances, images)
                    else:
                        targets = None
                    iter_losses_m2 = self.criterion(outputs, targets, cal_class_loss=False)
                    if not losses_initialized_m2:
                        losses = {key: torch.zeros_like(iter_losses_m2[key]) for key in iter_losses_m2}
                        losses_initialized_m2 = True
                    for key in iter_losses_m2:
                        losses[key] = losses[key] + iter_losses_m2[key] * self.click_loss_weight
                    processed_mask_results = self.single_inference(batched_inputs, outputs).sigmoid()
                    for bs_index in range(len(batch_data_with_point)):
                        batch_data_with_point[bs_index]['seg_result'] = processed_mask_results[bs_index]
                    last_predictions = processed_mask_results.detach()

        if '3' in mode:
            features = self.backbone(images)
            query_index = [x["q_index"] for x in batched_inputs]

            losses_initialized = False
            for iter_num in range(total_iter_num):
                for data_dict in batch_data_with_point:
                    data_dict["click_index"] = iter_num

                if iter_num == 0:
                    for item in batch_data_with_point:
                        item["seg_result"] = torch.zeros(1, height, width, device=self.device)

                    batch_data_with_next_point = Sampler.get_next_points_component(
                        batch_data_with_point, device=self.device, click_index=iter_num + 1
                    )
                    outputs = self.run_click_transformer(batch_data_with_next_point, features, click_mode="2")
                    targets = (
                        self.prepare_targets([x["target"] for x in batched_inputs], images)
                        if "target" in batched_inputs[0]
                        else None
                    )
                    iter_losses = self.criterion(outputs, targets)
                    losses = {key: torch.zeros_like(iter_losses[key]) for key in iter_losses}
                    losses_initialized = True
                    for key in iter_losses:
                        losses[key] += iter_losses[key]

                    processed_mask_results = self.single_inference(batched_inputs, outputs).sigmoid()
                    for idx, data_dict in enumerate(batch_data_with_next_point):
                        data_dict["seg_result"] = processed_mask_results[idx]
                    last_predictions = processed_mask_results.detach()

                else:
                    outputs = self.run_click_transformer(batch_data_with_next_point, features, click_mode="2")
                    targets = (
                        self.prepare_targets([x["target"] for x in batched_inputs], images)
                        if "target" in batched_inputs[0]
                        else None
                    )
                    iter_losses = self.criterion(outputs, targets, cal_class_loss=False)
                    if not losses_initialized:
                        losses = {key: torch.zeros_like(iter_losses[key]) for key in iter_losses}
                        losses_initialized = True
                    for key in iter_losses:
                        losses[key] += iter_losses[key] * self.click_loss_weight

                    processed_mask_results = self.single_inference(batched_inputs, outputs).sigmoid()
                    for idx, data_dict in enumerate(batch_data_with_next_point):
                        data_dict["seg_result"] = processed_mask_results[idx]
                    last_predictions = processed_mask_results.detach()

                    if iter_num < total_iter_num - 1:
                        sampler_fn = (
                            Sampler.get_next_points
                            if self.point_sample_method == "min_dis"
                            else Sampler.get_next_points_component
                        )
                        batch_data_with_next_point = sampler_fn(
                            batch_data_with_next_point, device=self.device, click_index=iter_num + 2
                        )

        if collect_predictions:
            if last_predictions is None:
                last_predictions = torch.zeros(
                    len(batched_inputs), 1, height, width, device=self.device
                )
            predictions = (last_predictions > 0.5).float().detach()
            if return_sampled_mode:
                return losses, predictions, sampled_element
            return losses, predictions

        if return_sampled_mode:
            return losses, sampled_element

        return losses

    @staticmethod
    def _prefix_loss_dict(loss_dict: Dict[str, torch.Tensor], prefix: str, weight: float = 1.0):
        prefixed = {}
        for key, value in loss_dict.items():
            prefixed[f"{prefix}{key}"] = value * weight
        return prefixed

    def _compute_binary_anchor_masks(self, frame_masks: torch.Tensor, anchor_tensor: torch.Tensor):
        eq_mask = frame_masks == anchor_tensor[:, None, None]
        bg_mask = frame_masks > 0
        use_bg = anchor_tensor == 0
        gt_bool = torch.where(use_bg[:, None, None], bg_mask, eq_mask)
        return gt_bool.float().unsqueeze(1)

    def _build_seed_initial_batch(self, batched_sequences: Dict):
        image_queues = batched_sequences["image_queues"].to(self.device)
        mask_queues = batched_sequences["mask_queues"].to(self.device)
        target_queues = batched_sequences.get("target_queues")
        query_indices = batched_sequences.get("query_indices")
        anchor_organs = batched_sequences.get("anchor_organs")
        slice_indices_batch = batched_sequences.get("slice_indices")
        file_names = batched_sequences.get("file_names")
        data_names = batched_sequences.get("data_names")
        base_ref_imgs = batched_sequences.get("ref_imgs")
        base_ref_masks = batched_sequences.get("ref_masks")

        batch_size = image_queues.shape[0]
        initial_batch = []
        for b in range(batch_size):
            first_image = image_queues[b, 0]
            first_mask = mask_queues[b, 0]
            q_idx = int(query_indices[b]) if query_indices is not None else 0
            anchor_id = int(anchor_organs[b]) if anchor_organs is not None else 0

            if target_queues is not None and len(target_queues[b]) > 0:
                target_entry = target_queues[b][0]
                labels_tensor = target_entry["labels"].to(self.device).long().clone()
                masks_tensor = target_entry["masks"].to(self.device).bool().clone()
            else:
                labels_tensor = torch.tensor([anchor_id], dtype=torch.long, device=self.device)
                masks_tensor = self._compute_binary_anchor_masks(first_mask.unsqueeze(0), labels_tensor)[0].bool()

            sample = {
                "image": first_image,
                "sem_seg": first_mask.long(),
                "q_index": q_idx,
                "epoch": int(batched_sequences.get("epoch", 0)),
                "file_name": file_names[b] if file_names is not None else f"prop_seq_{b}",
                "data_name": data_names[b] if data_names is not None else "propagation",
                "slice_index": int(slice_indices_batch[b][0]) if slice_indices_batch is not None and len(slice_indices_batch[b]) > 0 else 0,
                "width": int(first_image.shape[-1]),
                "height": int(first_image.shape[-2]),
                "target": {
                    "labels": labels_tensor,
                    "masks": masks_tensor,
                },
            }

            if base_ref_imgs is not None and base_ref_imgs.numel() > 0:
                sample["ref_img"] = base_ref_imgs[b].to(self.device)
            else:
                sample["ref_img"] = first_image.unsqueeze(0)

            if base_ref_masks is not None and base_ref_masks.numel() > 0:
                sample["ref_mask"] = base_ref_masks[b].to(self.device)
            else:
                sample["ref_mask"] = masks_tensor.float().unsqueeze(1)

            initial_batch.append(sample)

        return initial_batch

    def _get_seed_gt_ratio(self, epoch: int) -> float:
        if int(epoch) < self.stage2_seed_switch_epoch:
            return 1.0
        return 0.0

    def _mix_seed_masks(self, gt_seed_masks: torch.Tensor, pred_seed_masks: torch.Tensor, epoch: int):
        gt_ratio = self._get_seed_gt_ratio(epoch)
        if gt_ratio >= 1.0:
            return gt_seed_masks.detach()
        if gt_ratio <= 0.0:
            return pred_seed_masks
        selector = torch.rand((gt_seed_masks.shape[0], 1, 1, 1), device=self.device) < gt_ratio
        selector = selector.float()
        mixed = selector * gt_seed_masks.detach() + (1.0 - selector) * pred_seed_masks
        return mixed

    def _get_last_valid_frame(self, mask_queues: torch.Tensor, anchor_tensor: torch.Tensor) -> torch.Tensor:
        batch_size = mask_queues.shape[0]
        last_valid = torch.zeros(batch_size, dtype=torch.long, device=mask_queues.device)
        for b in range(batch_size):
            anchor = int(anchor_tensor[b].item())
            for t in range(mask_queues.shape[1] - 1, -1, -1):
                frame = mask_queues[b, t]
                present = (frame > 0).any() if anchor == 0 else (frame == anchor).any()
                if present:
                    last_valid[b] = t
                    break
        return last_valid

    def iter_stage2_mixed(self, aux_2d_batch, propagation_batch, epoch: int = 0):
        total_losses = {}

        if aux_2d_batch:
            aux_losses = self.iter_training(aux_2d_batch)
            total_losses.update(
                self._prefix_loss_dict(aux_losses, "aux2d_", weight=self.stage2_aux_weight)
            )

        if propagation_batch is not None:
            propagation_batch = dict(propagation_batch)
            propagation_batch["epoch"] = epoch
            seed_init_losses, pred_seed_masks, seed_init_mode = self.iter_training(
                self._build_seed_initial_batch(propagation_batch),
                collect_predictions=True,
                return_sampled_mode=True,
                max_iters=1,
            )
            use_semantic_query = str(seed_init_mode) == "1"
            image_queues = propagation_batch["image_queues"].to(self.device)
            mask_queues = propagation_batch["mask_queues"].to(self.device)
            batch_size = image_queues.shape[0]
            if batch_size == 0:
                zero = torch.zeros([], device=self.device)
                seed_init_losses = {"loss_mask": zero, "loss_dice": zero}
                prop_losses = {"loss_mask": zero, "loss_dice": zero}
            else:
                anchor_tensor = (
                    torch.as_tensor(
                        propagation_batch.get("anchor_organs"),
                        device=self.device,
                        dtype=torch.long,
                    )
                    if propagation_batch.get("anchor_organs") is not None
                    else torch.zeros(batch_size, device=self.device, dtype=torch.long)
                )
                gt_seed_masks = self._compute_binary_anchor_masks(mask_queues[:, 0], anchor_tensor)
                pred_seed_masks = pred_seed_masks.to(self.device).float()
                seed_masks = self._mix_seed_masks(gt_seed_masks, pred_seed_masks, epoch)
                prop_losses, pred_fwd, visited_fwd = self.iter_propagation_from_seed_masks(
                    propagation_batch,
                    seed_masks,
                    return_predictions=True,
                    use_semantic_query=use_semantic_query,
                )

            total_losses.update(
                self._prefix_loss_dict(seed_init_losses, "seedinit_", weight=self.stage2_init_weight)
            )
            total_losses.update(
                self._prefix_loss_dict(prop_losses, "propfwd_", weight=self.stage2_prop_weight)
            )

            if (
                batch_size > 0
                and self.stage2_enable_backward_prop
            ):
                last_valid_t = self._get_last_valid_frame(mask_queues, anchor_tensor)
                seed_t = int(last_valid_t[0].item())
                if seed_t > 1:
                    backward_seed_masks = pred_fwd[:, seed_t].detach()
                    back_losses, pred_bwd, visited_bwd = self.iter_backward_propagation_from_end_masks(
                        propagation_batch,
                        backward_seed_masks,
                        last_valid_t=last_valid_t,
                        return_predictions=True,
                        use_semantic_query=use_semantic_query,
                    )
                    total_losses.update(
                        self._prefix_loss_dict(
                            back_losses, "propbwd_", weight=self.stage2_backward_weight
                        )
                    )

        if not total_losses:
            zero = torch.zeros([], device=self.device)
            return {"loss_mask": zero, "loss_dice": zero}
        return total_losses


    def _cache_backbone(self, image_queues: torch.Tensor):
        if image_queues.numel() == 0 or image_queues.shape[1] == 0:
            return None
        bsz, qlen = image_queues.shape[:2]
        frames_flat = image_queues.reshape(bsz * qlen, *image_queues.shape[2:])
        cached_flat = self.backbone(frames_flat)
        return {k: cached_flat[k].reshape(bsz, qlen, *cached_flat[k].shape[1:]) for k in cached_flat}

    def _gather_cached_features(self, cached_query_feats, t: int, ref_time_idx: torch.Tensor, batch_size: int):
        if cached_query_feats is None:
            return None, None
        cached_q = {k: cached_query_feats[k][:, t] for k in cached_query_feats}
        cached_k = {}
        for k in cached_query_feats:
            feat = cached_query_feats[k]
            cur_r = ref_time_idx.shape[1]
            idx = ref_time_idx[:, :, None, None, None].expand(
                batch_size, cur_r, feat.shape[2], feat.shape[3], feat.shape[4]
            )
            gathered = torch.gather(feat, dim=1, index=idx)
            cached_k[k] = gathered.reshape(batch_size * cur_r, *gathered.shape[2:])
        return cached_q, cached_k

    def _update_ref_window(
        self,
        ref_imgs_batch: torch.Tensor,
        ref_masks_batch: torch.Tensor,
        ref_time_idx: torch.Tensor,
        frame_imgs: torch.Tensor,
        pred_mask: torch.Tensor,
        t: int,
        batch_size: int,
        max_refs: int,
        anchor_ref_imgs: torch.Tensor,
        anchor_ref_masks: torch.Tensor,
    ):
        pred_bin = (pred_mask > 0.5).float().detach()
        ref_imgs_batch  = torch.cat([ref_imgs_batch,  frame_imgs.unsqueeze(1)], dim=1)
        ref_masks_batch = torch.cat([ref_masks_batch, pred_bin.unsqueeze(1)],   dim=1)
        ref_time_idx    = torch.cat(
            [ref_time_idx, torch.full((batch_size, 1), t, device=self.device, dtype=torch.long)], dim=1
        )
        if ref_imgs_batch.shape[1] > max_refs:
            if self.anchor_pinning and max_refs > 1:
                ref_imgs_batch  = torch.cat([anchor_ref_imgs,  ref_imgs_batch[:,  -(max_refs - 1):]], dim=1)
                ref_masks_batch = torch.cat([anchor_ref_masks, ref_masks_batch[:, -(max_refs - 1):]], dim=1)
                ref_time_idx    = torch.cat([ref_time_idx[:, :1], ref_time_idx[:, -(max_refs - 1):]], dim=1)
            else:
                ref_imgs_batch  = ref_imgs_batch[:,  -max_refs:]
                ref_masks_batch = ref_masks_batch[:, -max_refs:]
                ref_time_idx    = ref_time_idx[:,    -max_refs:]
        return ref_imgs_batch, ref_masks_batch, ref_time_idx


    def iter_propagation_from_seed_masks(
        self,
        batched_sequences: Dict,
        seed_masks: torch.Tensor,
        return_predictions: bool = False,
        use_semantic_query: bool = False,
    ):
        image_queues = batched_sequences["image_queues"].to(self.device)
        mask_queues = batched_sequences["mask_queues"].to(self.device)
        query_indices = batched_sequences.get("query_indices")
        anchor_organs = batched_sequences.get("anchor_organs")

        cached_query_feats = self._cache_backbone(image_queues)

        total_losses = {}
        empty_slice_count = 0
        batch_size = image_queues.shape[0]
        if batch_size == 0:
            zero = torch.zeros([], device=self.device)
            if return_predictions:
                empty_probs = torch.empty(0, 0, 1, 1, 1, device=self.device)
                empty_visited = torch.empty(0, 0, dtype=torch.bool, device=self.device)
                return {"loss_mask": zero, "loss_dice": zero}, empty_probs, empty_visited
            return {"loss_mask": zero, "loss_dice": zero}

        max_queue_len = image_queues.shape[1]
        max_refs = max(1, int(self.propagation_num_ref))
        anchor_tensor = (
            torch.as_tensor(anchor_organs, device=self.device, dtype=torch.long)
            if anchor_organs is not None
            else torch.zeros(batch_size, device=self.device, dtype=torch.long)
        )
        query_idx_list = (
            [int(x) for x in query_indices] if query_indices is not None else [0 for _ in range(batch_size)]
        )

        seed_masks = seed_masks.to(self.device).float().clamp(1e-6, 1.0 - 1e-6)
        ref_imgs_batch = image_queues[:, :1].detach()
        ref_masks_batch = seed_masks.unsqueeze(1).detach()
        anchor_ref_imgs = ref_imgs_batch[:, :1].clone()
        anchor_ref_masks = ref_masks_batch[:, :1].clone()
        ref_time_idx = torch.zeros((batch_size, 1), dtype=torch.long, device=self.device)

        pred_2d_list = [seed_masks]
        pred_probs_full = torch.zeros(
            (batch_size, max_queue_len, 1, *mask_queues.shape[-2:]),
            device=self.device,
            dtype=seed_masks.dtype,
        )
        pred_probs_full[:, 0] = seed_masks
        visited_mask = torch.zeros((batch_size, max_queue_len), device=self.device, dtype=torch.bool)
        visited_mask[:, 0] = True

        for t in range(1, max_queue_len):
            frame_imgs = image_queues[:, t]
            frame_masks = mask_queues[:, t]
            gt_masks = self._compute_binary_anchor_masks(frame_masks, anchor_tensor)

            cached_q, cached_k = self._gather_cached_features(cached_query_feats, t, ref_time_idx, batch_size)

            prev_pred_masks = ref_masks_batch[:, -1] if ref_masks_batch.shape[1] > 0 else None
            outputs, pred_mask = self._propagation_step_batch(
                frame_imgs,
                ref_imgs_batch,
                ref_masks_batch,
                query_idx_list,
                gt_masks=gt_masks,
                gt_labels=anchor_tensor,
                query_features=cached_q,
                key_features=cached_k,
                prev_pred_masks=prev_pred_masks,
                organ_id_tensor=anchor_tensor,
                use_semantic_query=use_semantic_query,
            )

            if torch.isnan(pred_mask).any():
                log.warning(f"[NaN guard] pred_mask contains NaN at step t={t}; replacing with zeros")
                pred_mask = torch.zeros_like(pred_mask)
                outputs["pred_masks"] = torch.nan_to_num(outputs["pred_masks"], nan=0.0)
                for _aux in outputs.get("aux_outputs", []):
                    _aux["pred_masks"] = torch.nan_to_num(_aux["pred_masks"], nan=0.0)

            loss_dict = self.criterion(outputs, self._targets_from_gt(anchor_tensor, gt_masks))

            empty_mask = gt_masks.sum(dim=(1, 2, 3)) == 0
            if empty_mask.any():
                empty_slice_count += int(empty_mask.sum().item())
                loss_dict["loss_empty"] = self._empty_slice_loss(
                    pred_mask, outputs, frame_imgs.shape[-2:], empty_mask
                )

            for key, value in loss_dict.items():
                total_losses[key] = total_losses.get(key, 0.0) + value

            pred_prob = pred_mask.clamp(1e-6, 1.0 - 1e-6)
            pred_2d_list.append(pred_prob)
            pred_probs_full[:, t] = pred_prob
            visited_mask[:, t] = True

            ref_imgs_batch, ref_masks_batch, ref_time_idx = self._update_ref_window(
                ref_imgs_batch, ref_masks_batch, ref_time_idx,
                frame_imgs, pred_mask, t, batch_size, max_refs,
                anchor_ref_imgs, anchor_ref_masks,
            )

        gt_3d = torch.where(
            (anchor_tensor == 0)[:, None, None, None, None].expand(
                batch_size, 1, max_queue_len, *mask_queues.shape[-2:]
            ),
            (mask_queues > 0).unsqueeze(1).float(),
            (mask_queues == anchor_tensor[:, None, None, None]).unsqueeze(1).float(),
        )

        if len(pred_2d_list) == max_queue_len:
            pred_3d_from_2d = torch.stack(pred_2d_list, dim=2).float().clamp(1e-6, 1.0 - 1e-6)
            pred_3d_logits_2d_stack = torch.logit(pred_3d_from_2d)
            if torch.isnan(pred_3d_logits_2d_stack).any() or torch.isinf(pred_3d_logits_2d_stack).any():
                nan_count = torch.isnan(pred_3d_logits_2d_stack).sum().item()
                inf_count = torch.isinf(pred_3d_logits_2d_stack).sum().item()
                log.warning(f"[NaN guard] pred_3d_logits_2d_stack NaN/Inf (NaN={nan_count}, Inf={inf_count}); skipping 3d_verify losses")
            else:
                loss_3d_dice = dice_loss_3d(pred_3d_logits_2d_stack, gt_3d)
                loss_3d_ce   = sigmoid_ce_loss_3d(pred_3d_logits_2d_stack, gt_3d)
                if torch.isnan(loss_3d_dice) or torch.isinf(loss_3d_dice):
                    log.warning("[NaN guard] loss_3d_verify_dice is NaN/Inf; skipping")
                else:
                    total_losses["loss_3d_verify_dice"] = self.loss_3d_weight * loss_3d_dice
                if torch.isnan(loss_3d_ce) or torch.isinf(loss_3d_ce):
                    log.warning("[NaN guard] loss_3d_verify_ce is NaN/Inf; skipping")
                else:
                    total_losses["loss_3d_verify_ce"] = self.loss_3d_weight * loss_3d_ce

        if not total_losses:
            zero = torch.zeros([], device=self.device)
            return {"loss_mask": zero, "loss_dice": zero}

        num_prop_slices = max(1, max_queue_len - 1)
        num_empty_slices = max(1, empty_slice_count)
        for key in total_losses:
            if key in ("loss_3d_verify_dice", "loss_3d_verify_ce"):
                continue
            if key == "loss_empty":
                total_losses[key] = total_losses[key] / num_empty_slices
            else:
                total_losses[key] = total_losses[key] / num_prop_slices
        if return_predictions:
            return total_losses, pred_probs_full.detach(), visited_mask.detach()
        return total_losses

    def iter_backward_propagation_from_end_masks(
        self,
        batched_sequences: Dict,
        end_seed_masks: torch.Tensor,
        last_valid_t: torch.Tensor,
        return_predictions: bool = False,
        use_semantic_query: bool = False,
    ):
        image_queues = batched_sequences["image_queues"].to(self.device)
        mask_queues = batched_sequences["mask_queues"].to(self.device)
        query_indices = batched_sequences.get("query_indices")
        anchor_organs = batched_sequences.get("anchor_organs")

        cached_query_feats = self._cache_backbone(image_queues)

        total_losses = {}
        empty_slice_count = 0
        batch_size = image_queues.shape[0]
        if batch_size == 0:
            zero = torch.zeros([], device=self.device)
            if return_predictions:
                empty_probs = torch.empty(0, 0, 1, 1, 1, device=self.device)
                empty_visited = torch.empty(0, 0, dtype=torch.bool, device=self.device)
                return {"loss_mask": zero, "loss_dice": zero}, empty_probs, empty_visited
            return {"loss_mask": zero, "loss_dice": zero}

        max_queue_len = image_queues.shape[1]
        max_refs = max(1, int(self.propagation_num_ref))
        anchor_tensor = (
            torch.as_tensor(anchor_organs, device=self.device, dtype=torch.long)
            if anchor_organs is not None
            else torch.zeros(batch_size, device=self.device, dtype=torch.long)
        )
        query_idx_list = (
            [int(x) for x in query_indices] if query_indices is not None else [0 for _ in range(batch_size)]
        )

        end_seed_masks = end_seed_masks.to(self.device).float().clamp(1e-6, 1.0 - 1e-6)

        seed_t = int(last_valid_t[0].item())

        ref_imgs_batch = image_queues[:, seed_t:seed_t + 1].detach()
        ref_masks_batch = end_seed_masks.unsqueeze(1).detach()
        anchor_ref_imgs = ref_imgs_batch[:, :1].clone()
        anchor_ref_masks = ref_masks_batch[:, :1].clone()
        ref_time_idx = torch.full((batch_size, 1), seed_t, dtype=torch.long, device=self.device)

        pred_probs_full = torch.zeros(
            (batch_size, max_queue_len, 1, *mask_queues.shape[-2:]),
            device=self.device,
            dtype=end_seed_masks.dtype,
        )
        for b in range(batch_size):
            pred_probs_full[b, int(last_valid_t[b].item())] = end_seed_masks[b]
        visited_mask = torch.zeros((batch_size, max_queue_len), device=self.device, dtype=torch.bool)
        for b in range(batch_size):
            visited_mask[b, int(last_valid_t[b].item())] = True

        seed_gt = self._compute_binary_anchor_masks(mask_queues[:, seed_t], anchor_tensor)
        p_seed = end_seed_masks.squeeze(1).float()
        g_seed = seed_gt.squeeze(1).float()
        num_dice = 2 * (p_seed * g_seed).sum(dim=(-2, -1))
        den_dice = p_seed.sum(dim=(-2, -1)) + g_seed.sum(dim=(-2, -1))
        total_losses["loss_dice"] = (1 - (num_dice + 1e-6) / (den_dice + 1e-6)).mean()
        with torch.cuda.amp.autocast(enabled=False):
            total_losses["loss_mask"] = F.binary_cross_entropy(p_seed, g_seed)

        anchor_loss_dict = {}

        for t in range(seed_t - 1, -1, -1):
            frame_imgs = image_queues[:, t]
            frame_masks = mask_queues[:, t]
            gt_masks = self._compute_binary_anchor_masks(frame_masks, anchor_tensor)

            cached_q, cached_k = self._gather_cached_features(cached_query_feats, t, ref_time_idx, batch_size)

            prev_pred_masks = ref_masks_batch[:, -1] if ref_masks_batch.shape[1] > 0 else None
            outputs, pred_mask = self._propagation_step_batch(
                frame_imgs,
                ref_imgs_batch,
                ref_masks_batch,
                query_idx_list,
                gt_masks=gt_masks,
                gt_labels=anchor_tensor,
                query_features=cached_q,
                key_features=cached_k,
                prev_pred_masks=prev_pred_masks,
                organ_id_tensor=anchor_tensor,
                use_semantic_query=use_semantic_query,
            )

            if torch.isnan(pred_mask).any():
                log.warning(f"[NaN guard] pred_mask contains NaN at step t={t}; replacing with zeros")
                pred_mask = torch.zeros_like(pred_mask)
                outputs["pred_masks"] = torch.nan_to_num(outputs["pred_masks"], nan=0.0)
                for _aux in outputs.get("aux_outputs", []):
                    _aux["pred_masks"] = torch.nan_to_num(_aux["pred_masks"], nan=0.0)

            loss_dict = self.criterion(outputs, self._targets_from_gt(anchor_tensor, gt_masks))

            empty_mask = gt_masks.sum(dim=(1, 2, 3)) == 0
            if empty_mask.any():
                empty_slice_count += int(empty_mask.sum().item())
                loss_dict["loss_empty"] = self._empty_slice_loss(
                    pred_mask, outputs, frame_imgs.shape[-2:], empty_mask
                )

            if t == 0:
                for key, value in loss_dict.items():
                    anchor_loss_dict[key] = value
            else:
                for key, value in loss_dict.items():
                    total_losses[key] = total_losses.get(key, 0.0) + value

            pred_prob = pred_mask.clamp(1e-6, 1.0 - 1e-6)
            pred_probs_full[:, t] = pred_prob
            visited_mask[:, t] = True

            ref_imgs_batch, ref_masks_batch, ref_time_idx = self._update_ref_window(
                ref_imgs_batch, ref_masks_batch, ref_time_idx,
                frame_imgs, pred_mask, t, batch_size, max_refs,
                anchor_ref_imgs, anchor_ref_masks,
            )


        if not total_losses:
            zero = torch.zeros([], device=self.device)
            if return_predictions:
                return {"loss_mask": zero, "loss_dice": zero}, pred_probs_full.detach(), visited_mask.detach()
            return {"loss_mask": zero, "loss_dice": zero}

        num_backward_slices = max(1, seed_t)
        num_empty_slices = max(1, empty_slice_count)
        for key in list(total_losses.keys()):
            if key == "loss_empty":
                total_losses[key] = total_losses[key] / num_empty_slices
            else:
                total_losses[key] = total_losses[key] / num_backward_slices

        for key, value in anchor_loss_dict.items():
            anchor_key = f"anchor_{key}"
            total_losses[anchor_key] = value * self.stage2_backward_gt_anchor_weight

        if return_predictions:
            return total_losses, pred_probs_full.detach(), visited_mask.detach()
        return total_losses

    def _targets_from_gt(self, gt_labels: torch.Tensor, gt_masks: torch.Tensor):
        targets = []
        for i in range(gt_labels.shape[0]):
            targets.append(
                {
                    "labels": torch.tensor([int(gt_labels[i].item())], device=self.device, dtype=torch.long),
                    "masks": gt_masks[i],
                }
            )
        return targets

    def _empty_slice_loss(self, pred_mask, outputs, frame_h_w, empty_mask):
        all_preds = [pred_mask]
        for aux in outputs.get("aux_outputs", []):
            aux_logit = aux["pred_masks"]
            if isinstance(aux_logit, tuple):
                aux_logit = aux_logit[0]
            aux_prob = F.interpolate(
                aux_logit, size=frame_h_w, mode="bilinear", align_corners=False
            ).sigmoid()
            all_preds.append(aux_prob)

        total = pred_mask.new_zeros(())
        for p in all_preds:
            ep = torch.nan_to_num(p[empty_mask].float(), nan=0.0).clamp(1e-6, 1.0 - 1e-6)
            area = ep.mean()
            with torch.cuda.amp.autocast(enabled=False):
                bce = F.binary_cross_entropy(ep, torch.zeros_like(ep), reduction="mean")
            total = total + area + self.empty_loss_bce_weight * bce
        return self.empty_loss_weight * total

    def _propagation_step_batch(
        self,
        frame_imgs: torch.Tensor,
        ref_imgs: torch.Tensor,
        ref_masks: torch.Tensor,
        query_idx_list,
        *,
        gt_masks: torch.Tensor,
        gt_labels: torch.Tensor,
        query_features=None,
        key_features=None,
        prev_pred_masks=None,
        organ_id_tensor=None,
        use_semantic_query: bool = False,
    ):
        object_summaries, pixel_readout = self.process_ref_tensors(
            frame_imgs,
            ref_imgs,
            ref_masks,
            query_features=query_features,
            key_features=key_features,
        )

        fused_features = self.fuse_feature_dicts(pixel_readout)
        outputs = self.Transformer_Decoder(
            fused_features,
            click_mode='5' if use_semantic_query else '3',
            query_index=query_idx_list,
            object_summarizer=object_summaries,
        )
        pred_logits = outputs["pred_masks"]
        pred_logits = F.interpolate(
            pred_logits, size=frame_imgs.shape[-2:], mode="bilinear", align_corners=False
        )
        pred_mask = pred_logits.sigmoid()

        return outputs, pred_mask

    def process_ref_tensors(self, query_images, ref_imgs, ref_masks, *, query_features=None, key_features=None):
        b, num_ref = ref_imgs.shape[:2]
        ref_img_flat = ref_imgs.reshape(-1, 3, *ref_imgs.shape[-2:])
        ref_mask_flat = ref_masks.reshape(-1, 1, *ref_masks.shape[-2:])

        if query_features is None:
            query_features = self.backbone(query_images)
        if key_features is None:
            key_features = self.backbone(ref_img_flat)

        ref_combine = torch.cat((ref_img_flat, ref_mask_flat), dim=1)
        value_features = self.mask_encoder(ref_combine)

        object_summaries = []
        pixel_readout = []
        ordered_keys = ["res5", "res4", "res3"]
        for key in ordered_keys:
            query_feat = query_features[key]
            key_feat = key_features[key]
            value_feat = value_features[key]

            object_summary = self.object_summarizer(ref_mask_flat, value_feat, num_ref)
            object_summaries.append(object_summary)

            if key == "res5":
                key_feat = key_feat.reshape(b, num_ref, *key_feat.shape[1:]).contiguous()
                value_feat = value_feat.reshape(b, num_ref, *value_feat.shape[1:]).contiguous()
                align_data = self.read_support(query_feat, key_feat, value_feat)
                pixel_readout.append(align_data)
            else:
                pixel_readout.append(query_feat)

        pixel_readout = dict(zip(ordered_keys, pixel_readout))
        return object_summaries, pixel_readout

    def run_click_transformer(self, current_batch_data, features, click_mode,
                              object_summarizer=None, query_index=None):
        point_feature_batch_data = get_batch_point_feature_map(current_batch_data).to(self.device)
        point_tuple_list = [x["points_list"] for x in current_batch_data]
        pos_point_tuple_list = [x["pos_point_list"] for x in current_batch_data]
        neg_point_tuple_list = [x["neg_point_list"] for x in current_batch_data]
        point_feature_map = self.point_feature_encoder(point_feature_batch_data.squeeze(1))
        fusion_feature = self.fuse_feature_dicts(features, point_feature_map)

        return self.Transformer_Decoder(
            fusion_feature,
            click_mode=click_mode,
            query_index=query_index,
            object_summarizer=object_summarizer,
            point_feature_mask=point_feature_batch_data,
            point_tuple_list=point_tuple_list,
            pos_point_tuple_list=pos_point_tuple_list,
            neg_point_tuple_list=neg_point_tuple_list,
        )

    def process_ref_inputs(self, batched_inputs, images, *, query_features=None, key_features=None):
        ref_img = [x['ref_img'].to(self.device) for x in batched_inputs]
        ref_mask = [x['ref_mask'].to(self.device) for x in batched_inputs]

        ref_img, ref_mask = torch.stack(ref_img, dim=0), torch.stack(ref_mask, dim=0)

        b, num_ref, c, h, w = ref_img.shape
        ref_img = ref_img.reshape(-1, 3, h, w)
        ref_mask = ref_mask.reshape(-1, 1, h, w)

        if query_features is None:
            query_features = self.backbone(images)
        if key_features is None:
            key_features = self.backbone(ref_img)
        ref_combine = torch.cat((ref_img, ref_mask), dim=1)
        value_features = self.mask_encoder(ref_combine)
        object_summaries = []
        pixel_readout = []
        ordered_keys = ["res5", "res4", "res3"]
        for key in ordered_keys:
            scale = self.feature_idx[key]
            query_feat = query_features[key]
            key_feat = key_features[key]
            value_feat = value_features[key]

            object_summary = self.object_summarizer(ref_mask, value_feat, num_ref)
            object_summaries.append(object_summary)
            if key == "res5":
                key_feat = key_feat.reshape(b, num_ref, *key_feat.shape[1:]).contiguous()
                value_feat = value_feat.reshape(b, num_ref, *value_feat.shape[1:]).contiguous()
                align_data = self.read_support(query_feat, key_feat, value_feat)
                pixel_readout.append(align_data)
            else:
                pixel_readout.append(query_feat)


        pixel_readout = dict(zip(ordered_keys, pixel_readout))
        return object_summaries, pixel_readout
