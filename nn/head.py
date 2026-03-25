"""
Author: Mikoy Chinese
Email: mikoychinese@gmail.com
"""
from typing import Union, Tuple, List
import torch
import torch.nn as nn
from torch import Tensor

from nn.common import ConvModule


class YOLOv8Head(nn.Module):

    def __init__(self,
                 num_classes: int,
                 reg_max: int = 16,
                 widen_factor=1.0,
                 base_channels: int = 64) -> None:
        super().__init__()
        base_channels = int(base_channels * widen_factor)
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.in_channels = [base_channels * 4, 
                            base_channels * 8, 
                            base_channels * 16]
        
        reg_channels = max(16, self.in_channels[0] // 4, self.reg_max * 4)
        cls_channels = max(self.in_channels[0], self.num_classes)

        self.reg_convs = nn.ModuleList(
            nn.Sequential(ConvModule(x, reg_channels, kernel_size=3, stride=1, padding=1),
                          ConvModule(reg_channels, reg_channels, kernel_size=3, stride=1, padding=1),
                          nn.Conv2d(reg_channels, self.reg_max * 4, kernel_size=1),) for x in self.in_channels
        )

        self.cls_convs = nn.ModuleList(
            nn.Sequential(ConvModule(x, cls_channels, kernel_size=3, stride=1, padding=1),
                          ConvModule(cls_channels, cls_channels, kernel_size=3, stride=1, padding=1),
                          nn.Conv2d(cls_channels, self.num_classes, 1),) for x in self.in_channels
        )

        self.init_weights()

    def init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
        for reg_conv, cls_conv in zip(self.reg_convs, self.cls_convs):
            reg_conv[-1].bias.data[:] = 1.0
            cls_conv[-1].bias.data[:self.num_classes] = -4.605

    def forward(self, 
                x: Union[Tuple[Tensor, Tensor, Tensor], List[Tensor]]):
        outputs = []

        for idx, feat in enumerate(x):
            outputs.append(
                torch.cat([self.reg_convs[idx](feat), self.cls_convs[idx](feat)], dim=1)
            )

        # for idx, feat in enumerate(x):
        #     outputs.append(self.reg_convs[idx](feat))
        #     cls = torch.sigmoid(self.cls_convs[idx](feat))
        #     cls_sum = torch.clamp(cls.sum(1, keepdim=True), 0, 1)
        #     outputs.append(cls)
        #     outputs.append(cls_sum)

        return outputs


class YOLOv5Head(nn.Module):

    def __init__(self,
                 num_classes: int,
                 num_base_priors: int = 3,
                 widen_factor: float = 1.0,
                 base_channels: int = 64) -> None:
        super().__init__()
        base_channels = int(base_channels * widen_factor)
        self.num_classes = num_classes
        self.num_base_priors = num_base_priors
        self.num_out_attrib = self.num_classes + 5
        self.in_channels = [base_channels * 4,
                            base_channels * 8,
                            base_channels * 16]

        self.convs = nn.ModuleList(
            nn.Conv2d(in_channels,
                      self.num_base_priors * self.num_out_attrib,
                      kernel_size=1)
            for in_channels in self.in_channels
        )

        self.init_weights()

    def init_weights(self) -> None:
        for conv in self.convs:
            nn.init.normal_(conv.weight, std=0.01)
            nn.init.constant_(conv.bias, 0)

    def forward(self,
                x: Union[Tuple[Tensor, Tensor, Tensor], List[Tensor]]) -> List[Tensor]:
        outputs = []

        for idx, feat in enumerate(x):
            outputs.append(self.convs[idx](feat))

        return outputs


if __name__ == "__main__":
    deepen_factor = 1
    widen_factor = 1
    feat1 = torch.rand(1, 256, 80, 80)
    feat2 = torch.rand(1, 512, 40, 40)
    feat3 = torch.rand(1, 1024, 20, 20)

    feats = (feat1, feat2, feat3)

    head = YOLOv8Head(num_classes=80,
                      reg_max=16,
                      widen_factor=widen_factor,
                      base_channels=64)
    
    outputs = head(feats)
    for y in outputs:
        print(y.shape)

    head = YOLOv5Head(num_classes=80,
                      num_base_priors=3,
                      widen_factor=widen_factor,
                      base_channels=64)

    outputs = head(feats)
    for y in outputs:
        print(y.shape)
