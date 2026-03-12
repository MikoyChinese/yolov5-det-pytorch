# Model Architecture
The model follows the standard YOLOv5 detection pipeline:
```
Input
 ↓
Backbone
 ↓
Neck
 ↓
Detect Head
 ↓
Predictions
```

## 1. Backbone

### 1.1 Purpose:

Extract hierarchical visual features.

### 1.2 Implementation:

CSPDarknet style backbone

### 1.3 Outputs:

```
P3
P4
P5
```

Each represents a different spatial scale.

### 1.4 Example shapes:

```
P3: [B, C3, H/8,  W/8]
P4: [B, C4, H/16, W/16]
P5: [B, C5, H/32, W/32]
```

## 2. Neck

Feature fusion module.

### 2.1 Architecture:

YOLOv5 PAFPN, components:

- FPN (top-down)
- PAN (bottom-up)

### 2.2 Responsibilities:

- fuse multi-scale features
- propagate semantic information

### 2.3 Outputs:

```
F3
F4
F5
```

These are consumed by the detection head.

## 3. Detect Head

Converts fused features into YOLO detection predictions.

### 3.1 Properties:

- anchor-based detection
- independent prediction per feature scale

### 3.2 Output tensor shape:

```
[B, A, Gy, Gx, 5 + Nc]

Where:

A  = number of anchors
Nc = number of classes
```

### 3.3 Prediction components:

```
x
y
w
h
objectness
class probabilities
```

### 3.4 Important rule:

Detect head must not compute loss.

## 4. Model Assembly

The full model wrapper combines:
```
Backbone
Neck
Detect Head
```

### 4.1 Main responsibilities:

- building forward pipeline
- managing anchors
- storing stride values
- switching between training and inference behavior

Planned file:

```
nn/yolov5_detect.py
```

Forward outputs:

Training mode:
```
raw predictions per scale
```

Inference mode:
```
decoded boxes
```