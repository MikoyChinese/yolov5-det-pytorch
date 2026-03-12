"""
Author: Mikoy Chinese
Email: mikoychinese@gmail.com
"""
from typing import Tuple
import torch
import torch.nn as nn

from nn.common import ConvBnSiLu, CSPLayerTwoConv, SPPF
    

class CSPDarknet(nn.Module):

    def __init__(self,
                 widen_factor: float = 1.0,
                 deepen_factor: float = 1.0,
                 ratio: float = 1.0,
                 base_channels: int = 64,
                 base_depth: int = 3) -> None:
        super().__init__()
        base_channels = int(base_channels * widen_factor)
        base_depth = max(round(base_depth * deepen_factor), 1) # int
        # B, 3, 640, 640 -> B, 64, 320, 320
        self.steam_layer = ConvBnSiLu(3, base_channels, kernel_size=3, stride=2, padding=1)

        # B, 64, 320, 320 -> B, 128, 160, 160 -> B, 128, 160, 160
        self.stage_layer1 = nn.Sequential(
            ConvBnSiLu(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            CSPLayerTwoConv(base_channels * 2, base_channels * 2, num_blocks=base_depth, shortcut=True)
        )

        # B, 128, 160, 160 -> B, 256, 80, 80 -> B, 256, 80, 80
        self.stage_layer2 = nn.Sequential(
            ConvBnSiLu(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1),
            CSPLayerTwoConv(base_channels * 4, base_channels * 4, num_blocks=base_depth * 2, shortcut=True)
        )

        # B, 256, 80, 80 -> B, 512, 40, 40 -> B, 512, 40, 40
        self.stage_layer3 = nn.Sequential(
            ConvBnSiLu(base_channels * 4, base_channels * 8, kernel_size=3, stride=2, padding=1),
            CSPLayerTwoConv(base_channels * 8, base_channels * 8, num_blocks=base_depth * 2, shortcut=True)
        )

        # B, 512, 40, 40 -> B, 512 * ration, 20, 20 -> B, 512 * ration, 20, 20 -> B, 512 * ration, 20, 20
        out_channels = int(base_channels * 8 * ratio)
        self.stage_layer4 = nn.Sequential(
            ConvBnSiLu(base_channels * 8, out_channels, kernel_size=3, stride=2, padding=1),
            CSPLayerTwoConv(out_channels, out_channels, num_blocks=base_depth, shortcut=True)
        )

    def forward(self, 
                x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.steam_layer(x)
        x = self.stage_layer1(x)

        feat1 = self.stage_layer2(x)
        feat2 = self.stage_layer3(feat1)
        feat3 = self.stage_layer4(feat2)

        return feat1, feat2, feat3


if __name__ == "__main__":
    net = CSPDarknet(widen_factor=0.50,
                     deepen_factor=0.33,
                     ratio=2.0)
    print(net)
    x = torch.rand(1, 3, 640, 640)
    feat1, feat2, feat3 = net(x)
    print(feat1.shape)
    print(feat2.shape)
    print(feat3.shape)
