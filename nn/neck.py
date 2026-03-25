"""
Author: Mikoy Chinese
Email: mikoychinese@gmail.com
"""
from typing import Union, List, Tuple
import torch
import torch.nn as nn

from nn.common import ConvModule, CSPLayer


class YOLOFPN(nn.Module):
    """Top-down path in YOLOv5 PAFPN.

    Feature pyramid network, https://arxiv.org/abs/1612.03144

    The flow matches the figure:
    P5 -> reduce -> upsample + P4 -> CSP
       -> reduce -> upsample + P3 -> CSP

    This module returns the three boundary features that are consumed by
    the PAN bottom-up path:
    - P3 top-down output
    - P4 reduced feature
    - P5 reduced feature
    """

    def __init__(self,
                 widen_factor: float = 1.0,
                 deepen_factor: float = 1.0,
                 base_channels: int = 64,
                 base_depth: int = 3) -> None:
        super().__init__()
        base_channels = int(base_channels * widen_factor)
        base_depth = max(round(base_depth * deepen_factor), 1) # int

        # Backbone outputs: P3, P4, P5
        # Channels: 4C, 8C, 16C
        self.reduce_layer2 = ConvModule(in_channels=base_channels * 16,
                                        out_channels=base_channels * 8,
                                        kernel_size=1)
        self.upsample2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.topdown_layer2 = nn.Sequential(
            CSPLayer(in_channels=base_channels * 16,
                     out_channels=base_channels * 8,
                     num_blocks=base_depth,
                     shortcut=False),
            ConvModule(in_channels=base_channels * 8,
                       out_channels=base_channels * 4,
                       kernel_size=1)
        )
        self.upsample1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.topdown_layer1 = CSPLayer(in_channels=base_channels * 8,
                                       out_channels=base_channels * 4,
                                       num_blocks=base_depth,
                                       shortcut=False)

    def forward(self,
                x: Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], 
                         List[torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat1, feat2, feat3 = x

        # P5 -> reduce -> upsample -> concat with backbone P4 -> top-down P4 reduced
        p5_reduced = self.reduce_layer2(feat3)
        p4_topdown = torch.cat([self.upsample2(p5_reduced), feat2], dim=1)
        p4_reduced = self.topdown_layer2(p4_topdown)

        # Reduced P4 -> upsample -> concat with backbone P3 -> top-down P3
        p3_out = torch.cat([self.upsample1(p4_reduced), feat1], dim=1)
        p3_out = self.topdown_layer1(p3_out)

        return p3_out, p4_reduced, p5_reduced


class YOLOPAN(nn.Module):
    """Bottom-up path in YOLOv5 PAFPN.

    Path aggregation network, https://arxiv.org/abs/1803.01534

    The flow matches the figure:
    P3(td) -> downsample + P4(reduced) -> CSP
           -> downsample + P5(reduced) -> CSP
    """

    def __init__(self,
                 widen_factor: float = 1.0,
                 deepen_factor: float = 1.0,
                 base_channels: int = 64,
                 base_depth: int = 3) -> None:
        super().__init__()
        base_channels = int(base_channels * widen_factor)
        base_depth = max(round(base_depth * deepen_factor), 1) # int
        # Inputs from FPN boundary: P3(td), P4(reduced), P5(reduced)
        # Channels: 4C, 4C, 8C

        self.down_sample0 = ConvModule(in_channels=base_channels * 4,
                                       out_channels=base_channels * 4,
                                       kernel_size=3,
                                       stride=2,
                                       padding=1)
        self.bottomup_layer0 = CSPLayer(in_channels=base_channels * 8,
                                        out_channels=base_channels * 8,
                                        num_blocks=base_depth,
                                        shortcut=False)
        self.down_sample1 = ConvModule(in_channels=base_channels * 8,
                                       out_channels=base_channels * 8,
                                       kernel_size=3,
                                       stride=2,
                                       padding=1)
        self.bottomup_layer1 = CSPLayer(in_channels=base_channels * 16,
                                        out_channels=base_channels * 16,
                                        num_blocks=base_depth,
                                        shortcut=False)
        

    def forward(self,
                x: Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                         List[torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p3_out, p4_reduced, p5_reduced = x

        # P3(td) -> downsample -> concat with reduced P4 -> bottom-up P4
        p4_out = torch.cat([self.down_sample0(p3_out), p4_reduced], dim=1)
        p4_out = self.bottomup_layer0(p4_out)

        # Bottom-up P4 -> downsample -> concat with reduced P5 -> bottom-up P5
        p5_out = torch.cat([self.down_sample1(p4_out), p5_reduced], dim=1)
        p5_out = self.bottomup_layer1(p5_out)

        return p3_out, p4_out, p5_out
    

class YOLOPAFPN(nn.Module):
    """
    """

    def __init__(self,
                 widen_factor: float = 1.0,
                 deepen_factor: float = 1.0,
                 base_channels: int = 64,
                 base_depth: int = 3):
        super().__init__()
        self.fpn = YOLOFPN(widen_factor,
                           deepen_factor,
                           base_channels,
                           base_depth)
        self.pan = YOLOPAN(widen_factor,
                           deepen_factor,
                           base_channels,
                           base_depth)

    def forward(self, x):
        feat1, feat2, feat3 = self.fpn(x)
        return self.pan((feat1, feat2, feat3))


if __name__ == "__main__":
    deepen_factor = 1.0
    widen_factor = 1.0

    fpn = YOLOFPN(widen_factor=widen_factor,
                  deepen_factor=deepen_factor)
    
    pan = YOLOPAN(widen_factor=widen_factor,
                  deepen_factor=deepen_factor)
    
    pafpn = YOLOPAFPN(widen_factor,
                      deepen_factor)
    
    x = (torch.rand(1, 256, 80, 80), 
         torch.rand(1, 512, 40, 40), 
         torch.rand(1, 1024, 20, 20))
    
    f1, f2, f3 = fpn(x)
    print(f1.shape, f2.shape, f3.shape)
    p1, p2, p3 = pan((f1, f2, f3))
    print(p1.shape, p2.shape, p3.shape)

    print(p1)

    feat1, feat2, feat3 = pafpn(x)
    print(feat1.shape, feat2.shape, feat3.shape)
    print(feat1)
