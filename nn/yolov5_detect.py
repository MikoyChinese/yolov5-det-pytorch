"""
Author: Mikoy Chinese
Email: mikoychinese@gmail.com
"""
from typing import Dict, List

import torch
import torch.nn as nn

from nn.CSPDarknet import CSPDarknet
from nn.head import YOLOv5Head
from nn.neck import YOLOPAFPN


class YOLOv5Detect(nn.Module):

    scales: Dict[str, List[float]] = {
        'n': [0.33, 0.25],
        's': [0.33, 0.50],
        'm': [0.67, 0.75],
        'l': [1.0, 1.0],
        'x': [1.33, 1.25],
    }

    def __init__(self,
                 num_classes: int,
                 scale: str = 's') -> None:
        super().__init__()

        num_base_priors = 3
        base_channels = 64
        base_depth = 3

        if scale not in self.scales:
            raise ValueError(f"Unsupported scale '{scale}'. Available scales: {list(self.scales.keys())}.")

        deepen_factor, widen_factor = self.scales[scale]

        self.scale = scale
        self.num_classes = num_classes
        self.num_base_priors = num_base_priors
        self.base_channels = base_channels
        self.base_depth = base_depth
        self.deepen_factor = deepen_factor
        self.widen_factor = widen_factor

        self.backbone = CSPDarknet(widen_factor=widen_factor,
                                   deepen_factor=deepen_factor,
                                   base_channels=base_channels,
                                   base_depth=base_depth)
        self.neck = YOLOPAFPN(widen_factor=widen_factor,
                              deepen_factor=deepen_factor,
                              base_channels=base_channels,
                              base_depth=base_depth)
        self.head = YOLOv5Head(num_classes=num_classes,
                               num_base_priors=num_base_priors,
                               widen_factor=widen_factor,
                               base_channels=base_channels)

    def forward(self, x: torch.Tensor):
        feats = self.backbone(x)
        feats = self.neck(feats)
        return self.head(feats)


if __name__ == "__main__":
    for scale_name in YOLOv5Detect.scales:
        model = YOLOv5Detect(num_classes=80, scale=scale_name)
        print(scale_name, model.deepen_factor, model.widen_factor)

    x = torch.rand(1, 3, 640, 640)
    model = YOLOv5Detect(num_classes=80, scale='s')
    outputs = model(x)
    for y in outputs:
        print(y.shape)
