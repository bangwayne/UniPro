# Copyright (c) Facebook, Inc. and its affiliates.
from torch import nn


class PointFeatureEncoder(nn.Module):
    def __init__(self, model_cfg):
        super(PointFeatureEncoder, self).__init__()
        in_channels = model_cfg.model.backbone.in_channels
        out_channels = getattr(model_cfg.model.backbone, "target_channels", 256)
        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.ReLU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.ReLU(),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.ReLU(),
        )
        self.down4 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.ReLU(),
        )


    def forward(self, x):
        h, w = x.shape[-2:]
        outputs = {}
        if h == 256:
            x = self.down1(x)
            outputs['res3'] = x
            x = self.down2(x)
            outputs['res4'] = x
            x = self.down3(x)
            outputs['res5'] = x
        elif h == 512:
            x = self.down1(x)
            x = self.down2(x)
            outputs['res3'] = x
            x = self.down3(x)
            outputs['res4'] = x
            x = self.down4(x)
            outputs['res5'] = x
        return outputs
