import torch
from torch import nn
from torch.nn import functional as F
from .modeling.loss import PointSampleLoss

from .utils.memory_utils import get_affinity, readout
from .modeling.backbone.utnet import UTNet_Encoder
from .modeling.pixel_fuser.pixelfuser import PointFeatureEncoder
from .modeling.task_encoder.mask_encoder import MaskEncoder
from .modeling.task_encoder.object_summarier import ObjectSummarizer
from .modeling.transformer_decoder.transformer_decoder import MultiScaleMaskedTransformerDecoder
from .modeling.transformer_decoder.position_encoding import PositionEmbeddingSine


class UniProModel(nn.Module):

    def __init__(
            self,
            cfg,
            *,
            deep_supervision=True,
    ):
        super().__init__()
        model_cfg = cfg.model
        self.backbone = UTNet_Encoder(model_cfg)
        self.point_feature_encoder = PointFeatureEncoder(model_cfg)
        self.Transformer_Decoder = MultiScaleMaskedTransformerDecoder(model_cfg)

        self.criterion = PointSampleLoss()
        self.object_summarizer = ObjectSummarizer(model_cfg)
        self.mask_encoder = MaskEncoder(model_cfg)
        self.num_queries = model_cfg.model.task_encoder.num_queries
        self.size_divisibility = model_cfg.setting.size_divisibility
        self.feature_idx = model_cfg.model.object_summarizer.feature_idx
        self.transformer_in_features = model_cfg.model.sem_seg_head.in_features
        N_steps = model_cfg.model.sem_seg_head.conv_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)

        self.point_sample_method = model_cfg.setting.point_sample_method

        training_cfg = getattr(cfg, "training", None)
        self.loss_3d_weight = float(getattr(training_cfg, "loss_3d_weight", 10.0)) if training_cfg is not None else 1.0

    @property
    def device(self):
        return next(self.parameters()).device
    
    def fuse_feature_dicts(self, features_a, features_b=None):
        if features_b is None:
            fused = features_a
        else:
            fused = {}
            for key in features_a:
                if key in features_b:
                    fused[key] = features_a[key] + features_b[key]
                else:
                    fused[key] = features_a[key]
            for key in features_b:
                if key not in fused:
                    fused[key] = features_b[key]

        multi_scale_features = []
        for idx, f in enumerate(self.transformer_in_features[::-1]):
            x = fused[f].float()
            multi_scale_features.append(x + self.pe_layer(x))

        return multi_scale_features

    def single_inference(self, batched_inputs, outputs):
        with torch.no_grad():
            images = [x["image"].to(self.device) for x in batched_inputs]
            images = torch.stack(images, dim=0)

            mask_pred_results = outputs["pred_masks"]
            mask_pred_results = F.interpolate(
                mask_pred_results,
                size=(images.shape[-2], images.shape[-1]),
                mode="bilinear",
                align_corners=False,
            )
        return mask_pred_results

    def prepare_targets(self, targets, images):
        h_pad, w_pad = images.shape[-2:]
        new_targets = []
        for targets_per_image in targets:
            gt_masks = targets_per_image['masks'].to(self.device)
            padded_masks = torch.zeros((gt_masks.shape[0], h_pad, w_pad), dtype=gt_masks.dtype, device=gt_masks.device)
            padded_masks[:, : gt_masks.shape[1], : gt_masks.shape[2]] = gt_masks
            new_targets.append(
                {
                    "labels": targets_per_image['labels'].to(self.device),
                    "masks": padded_masks,
                }
            )
        return new_targets

    @staticmethod
    def read_support(query_key: torch.Tensor,
                     memory_key: torch.Tensor,
                     msk_value: torch.Tensor) -> torch.Tensor:
        affinity = get_affinity(memory_key.float(), query_key.float())
        msk_value = msk_value.float()
        pixel_readout = readout(affinity, msk_value)
        return pixel_readout

    def forward(self, *args, **kwargs):
        raise NotImplementedError
