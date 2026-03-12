"""
Author: Mikoy Chinese
Email: mikoychinese@gmail.com
"""
from typing import Union, List, Tuple
import torch
import torch.nn as nn

from nn.common import ConvBnSiLu, CSPLayerTwoConv


class YOLOFPN(nn.Module):
    """Feature pyramid network, https://arxiv.org/abs/1612.03144
    """

    def __init__(self,
                 widen_factor: float = 1.0,
                 deepen_factor: float = 1.0,
                 ratio: float = 1.0,
                 base_channels: int = 64,
                 base_depth: int = 3) -> None:
        super().__init__()
        base_channels = int(base_channels * widen_factor)
        base_depth = max(round(base_depth * deepen_factor), 1) # int

        # feat1, feat2, feat3: 256(64 * 4), 512(64 * 8), 512(64 * 8)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.topdown_layer2 = CSPLayerTwoConv(in_channels=int(base_channels * 8 * (1 + ratio)),
                                              out_channels=base_channels * 8,
                                              num_blocks=base_depth,
                                              shortcut=False)
        self.topdown_layer1 = CSPLayerTwoConv(in_channels=base_channels * (8 + 4),
                                              out_channels=base_channels * 4,
                                              num_blocks=base_depth,
                                              shortcut=False)

    def forward(self, 
                x: Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], 
                         List[torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # feat3
        feat1, feat2, feat3 = x
        feat2 = torch.cat([self.upsample(feat3), feat2], dim=1)
        # feat2
        feat2 = self.topdown_layer2(feat2)
        feat1 = torch.cat([self.upsample(feat2), feat1], dim=1)
        feat1 = self.topdown_layer1(feat1)
        return feat1, feat2, feat3


class YOLOPAN(nn.Module):
    """Path aggregation network, https://arxiv.org/abs/1803.01534
    """

    def __init__(self,
                 widen_factor: float = 1.0,
                 deepen_factor: float = 1.0,
                 ratio: float = 1.0,
                 base_channels: int = 64,
                 base_depth: int = 3) -> None:
        super().__init__()
        base_channels = int(base_channels * widen_factor)
        base_depth = max(round(base_depth * deepen_factor), 1) # int
        # feat1, feat2, feat3: 256(64 * 4), 512(64 * 8), 512(64 * 8)
        self.down_sample0 = ConvBnSiLu(in_channels=base_channels * 4,
                                       out_channels=base_channels * 4,
                                       kernel_size=3,
                                       stride=2,
                                       padding=1)
        self.bottomup_layer0 = CSPLayerTwoConv(in_channels=base_channels * (4 + 8),
                                               out_channels=base_channels * 8,
                                               num_blocks=base_depth,
                                               shortcut=False)
        self.down_sample1 = ConvBnSiLu(in_channels=base_channels * 8,
                                       out_channels=base_channels * 8,
                                       kernel_size=3,
                                       stride=2,
                                       padding=1)
        self.bottomup_layer1 = CSPLayerTwoConv(in_channels=int(base_channels * 8 * (1 + ratio)),
                                               out_channels=int(base_channels * 8 * ratio),
                                               num_blocks=base_depth,
                                               shortcut=False)
        

    def forward(self, 
                x: Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                         List[torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # feat1
        feat1, feat2, feat3 = x
        feat2 = torch.cat([self.down_sample0(feat1), feat2], dim=1)
        # feat2
        feat2 = self.bottomup_layer0(feat2)
        feat3 = torch.cat([self.down_sample1(feat2), feat3], dim=1)
        # feat3
        feat3 = self.bottomup_layer1(feat3)
        return feat1, feat2, feat3
    

class YOLOPAFPN(nn.Module):
    """
    """

    def __init__(self,
                 widen_factor: float = 1.0,
                 deepen_factor: float = 1.0,
                 ratio: float = 1.0,
                 base_channels: int = 64,
                 base_depth: int = 3):
        super().__init__()
        self.fpn = YOLOFPN(widen_factor,
                           deepen_factor,
                           ratio,
                           base_channels,
                           base_depth)
        self.pan = YOLOPAN(widen_factor,
                           deepen_factor,
                           ratio,
                           base_channels,
                           base_depth)

    def forward(self, x):
        feat1, feat2, feat3 = self.fpn(x)
        return self.pan((feat1, feat2, feat3))


if __name__ == "__main__":
    deepen_factor = 1.0
    widen_factor = 1.0
    ratio = 1.0

    fpn = YOLOFPN(widen_factor=widen_factor,
                  deepen_factor=deepen_factor,
                  ratio=ratio)
    
    pan = YOLOPAN(widen_factor=widen_factor,
                  deepen_factor=deepen_factor,
                  ratio=ratio)
    
    pafpn = YOLOPAFPN(widen_factor,
                      deepen_factor,
                      ratio)
    
    x = (torch.rand(1, 256, 80, 80), 
         torch.rand(1, 512, 40, 40), 
         torch.rand(1, 512, 20, 20))
    
    f1, f2, f3 = fpn(x)
    print(f1.shape, f2.shape, f3.shape)
    p1, p2, p3 = pan((f1, f2, f3))
    print(p1.shape, p2.shape, p3.shape)

    print(p1)

    feat1, feat2, feat3 = pafpn(x)
    print(feat1.shape, feat2.shape, feat3.shape)
    print(feat1)
