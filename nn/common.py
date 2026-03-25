"""
Author: Mikoy Chinese
Email: mikoychinese@gmail.com
"""
from typing import Union, Tuple, List
import torch
import torch.nn as nn


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 1 / (1 + torch.exp(-x))


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * sigmoid(x)


class SiLu(nn.Module):
    @staticmethod
    def forward(x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)
    

class ConvModule(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int,
                 stride: int = 1,
                 padding: int = 0,
                 bias: bool = False) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels,
                              out_channels,
                              kernel_size,
                              stride,
                              padding,
                              bias=bias)
        
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.03)
        self.act = SiLu()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))
    

class DarknetBottleneck(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, Tuple[int, int]] = (3, 3),
                 stride: int = 1,
                 padding: int = 0,
                 expansion: float = 0.5,
                 shortcut: bool = True) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvModule(in_channels, 
                                hidden_channels, 
                                kernel_size[0],
                                stride=stride,
                                padding=kernel_size[0] // 2)
        self.conv2 = ConvModule(hidden_channels,
                                out_channels,
                                kernel_size[1],
                                stride=stride,
                                padding=kernel_size[1] // 2)
        self.shortcut = shortcut
        if self.shortcut:
            assert in_channels == out_channels, "shortcut must needs in_channels == out_channels."

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.shortcut:
            return x + self.conv2(self.conv1(x))
        else:
            return self.conv2(self.conv1(x))
        

class CSPLayerTwoConv(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 num_blocks: int = 1,
                 shortcut: bool = True,
                 expansion: float = 0.5) -> None:
        super().__init__()
        self.hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvModule(in_channels,
                                self.hidden_channels * 2,
                                kernel_size=1,
                                padding=0)
        self.conv2 = ConvModule(self.hidden_channels * (2 + num_blocks),
                                out_channels,
                                kernel_size=1,
                                padding=0)
        self.blocks = nn.ModuleList(
            DarknetBottleneck(self.hidden_channels,
                              self.hidden_channels,
                              kernel_size=(3, 3),
                              expansion=1.0,
                              shortcut=shortcut) for _ in range(num_blocks)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        y = list(x.split((self.hidden_channels, self.hidden_channels), dim=1))
        # for block in self.blocks:
        #     y.append(block(y[-1]))
        y.extend(block(y[-1]) for block in self.blocks)  # List.extend is faster than List.append if input is a iterable.
        return self.conv2(torch.cat(y, dim=1))


class CSPLayer(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 num_blocks: int = 1,
                 shortcut: bool = True,
                 expansion: float = 0.5) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvModule(in_channels,
                                hidden_channels,
                                kernel_size=1,
                                padding=0)
        self.conv2 = ConvModule(in_channels,
                                hidden_channels,
                                kernel_size=1,
                                padding=0)
        self.conv3 = ConvModule(hidden_channels * 2,
                                out_channels,
                                kernel_size=1,
                                padding=0)
        self.blocks = nn.Sequential(*[
            DarknetBottleneck(hidden_channels,
                              hidden_channels,
                              kernel_size=(1, 3),
                              expansion=1.0,
                              shortcut=shortcut)
            for _ in range(num_blocks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.blocks(self.conv1(x))
        y2 = self.conv2(x)
        return self.conv3(torch.cat([y1, y2], dim=1))


class SPP(nn.Module):
    """Spatial Pyramid Pooling layer https://arxiv.org/abs/1406.4729
    """
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 k: Union[Tuple[int, int, int], List[int]] = (5, 9, 13)) -> None:
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = ConvModule(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = ConvModule(hidden_channels * (len(k) + 1), out_channels, kernel_size=1, stride=1, padding=0)
        self.blocks = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        y = [x]
        y.extend(block(x) for block in self.blocks)  # no return
        return self.conv2(torch.cat(y, dim=1))
    

class SPPF(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 k: int = 5) -> None:
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = ConvModule(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = ConvModule(hidden_channels * 4, out_channels, kernel_size=1, stride=1, padding=0)
        self.maxpool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        y = [x]
        y.extend(self.maxpool(y[-1]) for i in range(3))  # no return
        # y1 = self.maxpool(x)
        # y2 = self.maxpool(y1)
        # y3 = self.maxpool(y2)
        return self.conv2(torch.cat(y, dim=1))
    
