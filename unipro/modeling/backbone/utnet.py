import torch.nn as nn
from .unet_utils import down_block
from .conv_trans_utils import BasicBlock
from omegaconf import DictConfig


class UTNet_Encoder(nn.Module):

    def __init__(self, model_cfg: DictConfig):
        super().__init__()

        in_chan = model_cfg.model.backbone.in_channels
        base_chan = model_cfg.model.backbone.base_channels
        self._out_feature_strides = model_cfg.model.backbone.out_feature_strides
        self._out_feature_channels = model_cfg.model.backbone.out_feature_channels

        self.inc = [BasicBlock(in_chan, base_chan)]
        self.inc.append(BasicBlock(base_chan, base_chan))
        self.inc = nn.Sequential(*self.inc)

        self.down1 = down_block(base_chan, base_chan, (2, 2), num_block=2)
        self.down2 = down_block(base_chan, 2 * base_chan, (2, 2), num_block=2)
        self.down3 = down_block(2 * base_chan, 4 * base_chan, (2, 2), num_block=2)
        self.down4 = down_block(4 * base_chan, 8 * base_chan, (2, 2), num_block=2)

        self.target_channels = getattr(model_cfg.model.backbone, "target_channels", 256)
        self.feature_projs = nn.ModuleDict()
        for name, in_channels in self._out_feature_channels.items():
            if in_channels == self.target_channels:
                self.feature_projs[name] = nn.Identity()
            else:
                num_groups = min(32, self.target_channels)
                while self.target_channels % num_groups != 0 and num_groups > 1:
                    num_groups //= 2
                self.feature_projs[name] = nn.Sequential(
                    nn.Conv2d(in_channels, self.target_channels, kernel_size=1, bias=False),
                    nn.GroupNorm(num_groups, self.target_channels),
                    nn.ReLU(inplace=True),
                )
        self._out_feature_channels = {name: self.target_channels for name in self._out_feature_channels}

    def forward(self, x):
        h, w = x.size()[2:]
        output_dict = {}
        if h == 256:
            x1 = self.inc(x)
            x2 = self.down1(x1)
            output_dict['res3'] = self.feature_projs['res3'](x2)
            x3 = self.down2(x2)
            output_dict['res4'] = self.feature_projs['res4'](x3)
            x4 = self.down3(x3)
            output_dict['res5'] = self.feature_projs['res5'](x4)
        elif h == 512:
            x1 = self.inc(x)
            x2 = self.down1(x1)
            x3 = self.down2(x2)
            output_dict['res3'] = self.feature_projs['res3'](x3)
            x4 = self.down3(x3)
            output_dict['res4'] = self.feature_projs['res4'](x4)
            x5 = self.down4(x4)
            output_dict['res5'] = self.feature_projs['res5'](x5)

        return output_dict
