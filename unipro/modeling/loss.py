import torch
import torch.nn.functional as F
import torch.nn as nn


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float):
    inputs = inputs.sigmoid()
    Batch_size = inputs.shape[0]
    inputs = inputs.flatten(1)
    targets = targets.flatten(1)
    targets = targets.int().float()

    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / Batch_size


def sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float):
    Batch_size = inputs.shape[0]
    inputs = inputs.flatten(1)
    targets = targets.flatten(1)
    targets = targets.int().float()

    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    return loss.mean(1).sum() / Batch_size


def dice_loss_3d(inputs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6):
    if inputs.shape[-3:] != targets.shape[-3:]:
        inputs = F.interpolate(
            inputs, size=targets.shape[-3:], mode="trilinear", align_corners=False
        )
    inputs = inputs.sigmoid()
    b = inputs.shape[0]
    inputs = inputs.flatten(1)
    targets = targets.flatten(1).int().float()
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    return loss.sum() / max(1, b)


def sigmoid_ce_loss_3d(inputs: torch.Tensor, targets: torch.Tensor):
    if inputs.shape[-3:] != targets.shape[-3:]:
        inputs = F.interpolate(
            inputs, size=targets.shape[-3:], mode="trilinear", align_corners=False
        )
    b = inputs.shape[0]
    inputs = inputs.flatten(1)
    targets = targets.flatten(1).int().float()
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    return loss.mean(1).sum() / max(1, b)


class PointSampleLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, inputs_dict, targets_dict, cal_class_loss=False):
        pred_masks = inputs_dict['pred_masks']
        targets = torch.stack([t['masks'] for t in targets_dict])

        target_shape = targets.shape[2:]
        pred_masks_resized = F.interpolate(pred_masks, size=target_shape, mode='bilinear', align_corners=False)

        num_masks = float(pred_masks.shape[0] * 16)

        dice = dice_loss(pred_masks_resized, targets, num_masks)
        ce = sigmoid_ce_loss(pred_masks_resized, targets, num_masks)
        total_loss_dice = dice
        total_loss_ce = ce
        if "aux_outputs" in inputs_dict:
            for i, aux_output in enumerate(inputs_dict["aux_outputs"]):
                if isinstance(aux_output["pred_masks"], tuple):
                    aux_pred_masks = aux_output["pred_masks"][0]
                else:
                    aux_pred_masks = aux_output["pred_masks"]
                aux_pred_masks_resized = F.interpolate(aux_pred_masks, size=target_shape, mode='bilinear',
                                                       align_corners=False)
                aux_dice = dice_loss(aux_pred_masks_resized, targets, num_masks)
                aux_ce = sigmoid_ce_loss(aux_pred_masks_resized, targets, num_masks)
                total_loss_dice = total_loss_dice + aux_dice
                total_loss_ce = total_loss_ce + aux_ce

        return {"loss_dice": 5 * total_loss_dice, "loss_ce": 5 * total_loss_ce}
