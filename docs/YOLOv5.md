Refer:

[YOLOv5 原理和实现全解析 — MMYOLO 0.6.0 文档](https://mmyolo.readthedocs.io/zh-cn/dev/recommended_topics/algorithm_descriptions/yolov5_description.html)

# 网络结构图
![](https://cdn.nlark.com/yuque/0/2026/png/35386199/1773654584920-9a51fa09-c952-4722-9a90-358619581c63.png)

通常来说，目标检测算法都可以分成数据增强、模型结构、loss 计算等组件，YOLOv5 也一样。

# 数据增强模块
YOLOv5 目标检测算法中使用的数据增强比较多，包括：

+ Mosaic
+ RandomAffine
+ 图像模糊
+ HSV颜色空间增强
+ 随机水平翻转

## Mosaic
![](https://cdn.nlark.com/yuque/0/2026/png/35386199/1773654985709-045085bf-59f3-4c0f-96c5-fbe3acd8536c.png)

Mosaic 属于混合类数据增强，因为它在运行时候需要 4 张图片拼接，变相的相当于增加了训练的 batch size。其运行过程简要概况为：

1. 随机生成拼接后 4 张图的交接中心点坐标，此时就相当于确定了 4 张拼接图片的交接点
2. 随机选出另外 3 张图片的索引以及读取对应的标注
3. 对每张图片采用保持宽高比的 resize 操作将其缩放到指定大小
4. 按照上下左右规则，计算每张图片在待输出图片中应该放置的位置，因为图片可能出界故还需要计算裁剪坐标
5. 利用裁剪坐标将缩放后的图片裁剪，然后贴到前面计算出的位置，其余位置全部补 114 像素值
6. 对每张图片的标注也进行相应处理

:::info
注意：由于拼接了 4 张图，所以输出图片面积会扩大 4 倍，从 640x640 变成 1280x1280，因此要想恢复为 640x640， 必须要再接一个 RandomAffine 随机仿射变换，否则图片面积就一直是扩大 4 倍的。

:::

## RandomAffine 随机仿射变换
1. 对图片进行随机几何仿射变换
2. 将 Mosaic 输出的扩大 4 倍的图片还原为 640x640 尺寸

:::info
随机仿射变换包括平移、旋转、缩放、错切等几何增强操作，同时由于 Mosaic 和 RandomAffine 属于比较强的增强操作，会引入较大噪声，因此需要对增强后的标注进行处理，过滤规则为：

1. 增强后的 gt bbox 宽高要大于 wh_thr
2. 增强后的 gt bbox 面积和增强前的 gt bbox 面积比要大于 ar_thr，防止增强太严重
3. 最大宽高比要小于 area_thr，防止宽高比改变太多

由于旋转后标注框会变大导致不准确，因此目标检测里面很少会使用旋转数据增强。

:::

## 图像模糊
```python
torchvision.transforms.GaussianBlur
```

## HSV色彩空间增强
```python
import torchvision.transforms.v2 as T


class RandomHSV(BaseTransform):

    def __init__(self,
                 h_gain: float = 0,
                 s_gain: float = 0,
                 v_gain: float = 0):
        super().__init__()
        self.h_gain = h_gain
        self.s_gain = s_gain
        self.v_gain = v_gain
        self.transform = T.ColorJitter(hue=self.h_gain,
                                       saturation=self.s_gain, 
                                       brightness=self.v_gain)

    def __call__(self, 
                 image: Image.Image, 
                 target: Dict):
        image = self.transform(image)
        return image, target
```

## 随机水平翻转
```python
import torchvision.transforms.v2 as T

class RandomFlip(BaseTransform):

    def __init__(self,
                 direction: str = "horizontal",
                 p=0.5):
        super().__init__()

        assert direction in ["horizontal", "vertical"]

        if direction == "horizontal":
            self.transform = T.RandomHorizontalFlip(p=p)
        else:
            self.transform = T.RandomVerticalFlip(p=p)

    def __call__(self, image, target):
        image, target = self.transform(image, target)
        return image, target
```

# 网络结构
YOLOv5 网络结构是标准的 `CSPDarknet` + `PAFPN` + `非解耦 Head`

YOLOv5 网络结构大小由 `deepen_factor` 和 `widen_factor` 两个参数决定。其中 `deepen_factor` 控制网络结构深度，即 `CSPLayer` 中 `DarknetBottleneck` 模块堆叠的数量；`widen_factor` 控制网络结构宽度，即模块输出特征图的通道数。以 YOLOv5-l 为例，其 `deepen_factor = widen_factor = 1.0` 。

本小节涉及的特征维度（shape）都为(B, C, H, W)。

## Backbone
`CSPDarknet` 包含1个stem_layer和4个stage_layer:

+ stem_layer是1个6x6 kernel的ConvModule
+ stage_layer 1-3均由1个`ConvModule`和1个`CSPLayer`组成。其中`ConvModule`为3x3的`Conv2d`+`BatchNorm`+`SiLU`组成，`CSPLayer`由3个`ConvModule`+ n个`DarknetBottleneck`组成。
+ stage_layer 4 在stage_layer的基础上增加了`SPPF`模块。
+ P5 模型会在 `Stage Layer` 2-4 之后分别输出一个特征图进入 `Neck` 结构。以 640x640 输入图片为例，其输出特征为 (B, 256, 80, 80)、(B, 512, 40, 40) 和 (B, 1024, 20, 20)，对应的 stride 分别为 8/16/32。

## Neck
采用PAFPN

## Head
YOLOv5 Head 结构和 YOLOv3 完全一样，为 非解耦 Head。Head 模块只包括 3 个不共享权重的卷积，用于将输入特征图进行变换而已。

前面的 PAFPN 依然是输出 3 个不同尺度的特征图，shape 为 (B,256,80,80)、 (B,512,40,40) 和 (B,1024,20,20)。 由于 YOLOv5 是非解耦输出，即分类和 bbox 检测等都是在同一个卷积的不同通道中完成。以 COCO 80 类为例：

+ P5 模型在输入为 640x640 分辨率情况下，其 Head 模块输出的 shape 分别为 (B, 3x(4+1+80),80,80), (B, 3x(4+1+80),40,40) 和 (B, 3x(4+1+80),20,20)。

其中 3 表示 3 个 anchor，4 表示 bbox 预测分支，1 表示 obj 预测分支，80 表示 COCO 数据集类别预测分支。



# Loss损失
YOLOv5 中总共包含 3 个 Loss，分别为：

+ Classes loss：使用的是 BCE loss
+ Objectness loss：使用的是 BCE loss
+ Location loss：使用的是 CIoU loss

三个loss按照一定比例汇总：

$ Loss = \lambda_{1}L_{cls} + \lambda_{2}L_{obj} + \lambda_{3}L_{loc} $

# 正负样本匹配策略
正负样本匹配策略的核心是确定预测特征图的所有位置中哪些位置应该是正样本，哪些是负样本，甚至有些是忽略样本。

YOLOV5 的匹配策略简单总结为：采用了 anchor 和 gt_bbox 的 shape 匹配度作为划分规则，同时引入跨邻域网格策略来增加正样本。 其主要包括如下两个核心步骤：

1. 对于任何一个输出层，抛弃了常用的基于 Max IoU 匹配的规则，而是直接采用 shape 规则匹配，也就是该 GT Bbox 和当前层的 Anchor 计算宽高比，如果宽高比例大于设定阈值，则说明该 GT Bbox 和 Anchor 匹配度不够，将该 GT Bbox 暂时丢掉，在该层预测中该 GT Bbox 对应的网格内的预测位置认为是负样本。
2. 对于剩下的 GT Bbox(也就是匹配上的 GT Bbox)，计算其落在哪个网格内，同时利用四舍五入规则，找出最近的两个网格，将这三个网格都认为是负责预测该 GT Bbox 的，可以粗略估计正样本数相比之前的 YOLO 系列，至少增加了三倍。

## Anchor设置
YOLOv5 是 Anchor-based 的目标检测算法，其 Anchor size 的获取方式与 YOLOv3 类似，也是使用聚类获得，其不同之处在于聚类使用的标准不再是基于 IoU 的，而是使用形状上的宽高比作为聚类准则(即 shape-match )。

# Bbox编解码过程
在 Anchor-based 算法中，预测框通常会基于 Anchor 进行变换，然后预测变换量，这对应 GT Bbox 编码过程，而在预测后需要进行 Pred Bbox 解码，还原为真实尺度的 Bbox，这对应 Pred Bbox 解码过程。

YOLOv3中，回归公式为：

$ b_{x} = \sigma(t_{x}) + c_{x} \\
b_{y} = \sigma(t_{y}) + c_{y} \\
b_{w} = a_{w} \cdot e^{t_{w}} \\
b_{h} = a_{h} \cdot e^{t_{h}} $

YOLOv5中，回归公式为：

$ b_{x} = (2 \cdot \sigma(t_{x}) - 0.5) + c_{x} \\
b_{y} = (2 \cdot \sigma(t_{y}) - 0.5) + c_{y} \\
b_{w} = a_{w} \cdot (2 \cdot \sigma(t_{w}))^{2} \\
b_{h} = a_{h} \cdot (2 \cdot \sigma(t_{h}))^{2} $

上述公式中，各符号代表含义为：

$ \sigma 代表Sigmoid公式 \\
b_{x},b_{y},b{w},b_{h}代表解码后的bbox的中心点坐标和宽高\\
c_{x},c_{y} 代表anchor在grid所处的坐标 \\
t_{x},t_{y},t{w},t_{h}代表网络预测后的输出量，对应中心点坐标和宽高 \\
a_{w}, a_{h} 代表anchor的宽度和高度 $



主要两者区别为：

1. 中心点坐标范围从YOLOv3的(0, 1)调整至YOLOv5的(-0.5, 1.5)
2. 宽高范围从YOLOv3的（0, 正无穷）调整至YOLOv5的(0, 4 * a_{w/h})