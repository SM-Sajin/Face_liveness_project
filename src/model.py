"""Step 4: the two candidate networks.

Both take a 3x112x112 face crop scaled to [0, 1] and give one number (a logit). The live score is
s = sigmoid(logit). Only the candidate with the lower validation ACER is ever scored on test.

Run from the project root to print and save the layer tables:  .venv/Scripts/python src/model.py
"""
from pathlib import Path

import torch
from torch import nn


class ReferenceCNN(nn.Module):
    """The network in the project sheet: three convolutions, max pooling and a logistic output."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64 * 14 * 14, 1))

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


def block(inputs, outputs):
    layers = []
    for channels in (inputs, outputs):
        layers += [nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
                   nn.BatchNorm2d(outputs), nn.ReLU()]
    return layers + [nn.MaxPool2d(2)]


class DeepCNN(nn.Module):
    """A deeper network with the same input and output: four blocks of two 3x3 convolutions."""

    def __init__(self, widths=(32, 64, 128, 128), dropout=0.3):
        super().__init__()
        layers = []
        for inputs, outputs in zip((3, *widths), widths):
            layers += block(inputs, outputs)
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Dropout(dropout), nn.Linear(widths[-1], 1))

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


MODELS = {"reference": ReferenceCNN, "deep": DeepCNN}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def layer_table(model):
    """One (layer, output shape, trainable parameters) row per layer, read from a real forward pass."""
    rows, hooks = [], []
    for layer in (*model.features, *model.classifier):
        hooks.append(layer.register_forward_hook(lambda m, _, out: rows.append((
            str(m).replace(", padding=(1, 1)", ", padding=1"), "x".join(map(str, out.shape[1:])),
            count_parameters(m)))))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 112, 112))
    for hook in hooks:
        hook.remove()
    return rows


def main():
    text = ["# Layer tables", "", "Written by `src/model.py`. Input: 3x112x112."]
    for name, build in MODELS.items():
        model = build()
        rows = layer_table(model)
        assert sum(r[2] for r in rows) == count_parameters(model)
        text += ["", f"## {name}: {count_parameters(model):,} trainable parameters", "",
                 "| Layer | Output | Parameters |", "|---|---|---|"]
        text += [f"| {a} | {b} | {c:,} |" for a, b, c in rows]
    text = "\n".join(text) + "\n"
    (Path(__file__).resolve().parents[1] / "results" / "model_layers.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
