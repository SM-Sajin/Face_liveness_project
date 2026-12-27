# Layer tables

Written by `src/model.py`. Input: 3x112x112.

## reference: 36,129 trainable parameters

| Layer | Output | Parameters |
|---|---|---|
| Conv2d(3, 16, kernel_size=(3, 3), stride=(1, 1), padding=1) | 16x112x112 | 448 |
| ReLU() | 16x112x112 | 0 |
| MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False) | 16x56x56 | 0 |
| Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1), padding=1) | 32x56x56 | 4,640 |
| ReLU() | 32x56x56 | 0 |
| MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False) | 32x28x28 | 0 |
| Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=1) | 64x28x28 | 18,496 |
| ReLU() | 64x28x28 | 0 |
| MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False) | 64x14x14 | 0 |
| Flatten(start_dim=1, end_dim=-1) | 12544 | 0 |
| Linear(in_features=12544, out_features=1, bias=True) | 1 | 12,545 |

## deep: 583,009 trainable parameters

| Layer | Output | Parameters |
|---|---|---|
| Conv2d(3, 32, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False) | 32x112x112 | 864 |
| BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True) | 32x112x112 | 64 |
| ReLU() | 32x112x112 | 0 |
| Conv2d(32, 32, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False) | 32x112x112 | 9,216 |
| BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True) | 32x112x112 | 64 |
| ReLU() | 32x112x112 | 0 |
| MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False) | 32x56x56 | 0 |
| Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False) | 64x56x56 | 18,432 |
| BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True) | 64x56x56 | 128 |
| ReLU() | 64x56x56 | 0 |
| Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False) | 64x56x56 | 36,864 |
| BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True) | 64x56x56 | 128 |
| ReLU() | 64x56x56 | 0 |
| MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False) | 64x28x28 | 0 |
| Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False) | 128x28x28 | 73,728 |
| BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True) | 128x28x28 | 256 |
| ReLU() | 128x28x28 | 0 |
| Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False) | 128x28x28 | 147,456 |
| BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True) | 128x28x28 | 256 |
| ReLU() | 128x28x28 | 0 |
| MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False) | 128x14x14 | 0 |
| Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False) | 128x14x14 | 147,456 |
| BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True) | 128x14x14 | 256 |
| ReLU() | 128x14x14 | 0 |
| Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False) | 128x14x14 | 147,456 |
| BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True) | 128x14x14 | 256 |
| ReLU() | 128x14x14 | 0 |
| MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False) | 128x7x7 | 0 |
| AdaptiveAvgPool2d(output_size=1) | 128x1x1 | 0 |
| Flatten(start_dim=1, end_dim=-1) | 128 | 0 |
| Dropout(p=0.3, inplace=False) | 128 | 0 |
| Linear(in_features=128, out_features=1, bias=True) | 1 | 129 |
