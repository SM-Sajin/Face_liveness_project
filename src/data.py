"""Step 4: load packed crops, build balanced training batches and augment them on the GPU."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PACKED = Path(__file__).resolve().parents[1] / "data" / "packed"
CASIA_SHARE = 0.20  # of each half of a batch, because CASIA is far smaller than CelebA-Spoof


def load_split(split):
    """Return the crops (read from disk on demand) and their table, in the same order."""
    images = np.load(PACKED / f"{split}.npy", mmap_mode="r")
    rows = pd.read_csv(PACKED / f"{split}.csv")
    assert len(images) == len(rows)
    return images, rows


def to_tensor(batch, device):
    """uint8 N x H x W x 3 to float N x 3 x H x W with values in [0, 1]."""
    return torch.from_numpy(np.array(batch)).to(device).permute(0, 3, 1, 2).float().div_(255)


class BalancedBatches:
    """Half live, half attack in every batch, with a fixed CASIA share in both halves.

    Only the corpus and the live/attack label decide what is drawn, never the attack type.
    One epoch passes once over the CelebA-Spoof live crops. Each group is reshuffled when used up.
    """

    def __init__(self, rows, batch_size=128, seed=425):
        self.rng = np.random.default_rng(seed)
        self.labels = rows.label.to_numpy(np.float32)
        casia = round(CASIA_SHARE * batch_size / 2)
        self.quota = {("casia", 1): casia, ("casia", 0): casia,
                      ("celeba_spoof", 1): batch_size // 2 - casia,
                      ("celeba_spoof", 0): batch_size // 2 - casia}
        self.groups = {k: np.flatnonzero((rows.dataset == k[0]) & (rows.label == k[1])) for k in self.quota}
        self.queues = {k: np.empty(0, dtype=np.int64) for k in self.quota}
        self.steps = len(self.groups["celeba_spoof", 1]) // self.quota["celeba_spoof", 1]

    def _draw(self, key):
        n = self.quota[key]
        if len(self.queues[key]) < n:
            self.queues[key] = np.concatenate([self.queues[key], self.rng.permutation(self.groups[key])])
        drawn, self.queues[key] = self.queues[key][:n], self.queues[key][n:]
        return drawn

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            index = np.sort(np.concatenate([self._draw(k) for k in self.quota]))
            yield index, self.labels[index]


def augment(x):
    """Random geometric and photometric changes, drawn for each image without using its label."""
    n, device = len(x), x.device

    def uniform(low, high, *shape):
        return torch.empty(shape or (n, 1, 1, 1), device=device).uniform_(low, high)

    def some(p):
        return torch.rand(n, 1, 1, 1, device=device) < p

    # Flip, rotate up to 10 degrees, zoom up to 10% and shift up to 4%.
    angle, scale = uniform(-10, 10, n) * torch.pi / 180, uniform(0.9, 1.1, n)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([torch.stack([cos * flip, -sin, uniform(-0.08, 0.08, n)], 1),
                         torch.stack([sin * flip, cos, uniform(-0.08, 0.08, n)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                      padding_mode="reflection", align_corners=False)

    # Lose detail: shrink and enlarge again, or blur. This weakens sharpness as a shortcut.
    size = int(torch.randint(40, 96, (1,)))
    small = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    x = torch.where(some(0.3), F.interpolate(small, size=x.shape[2:], mode="bilinear", align_corners=False), x)
    sigma = float(torch.empty(1).uniform_(0.5, 1.5))
    line = torch.exp(-torch.arange(-3, 4, device=device).float() ** 2 / (2 * sigma ** 2))
    kernel = (line[:, None] * line[None, :] / line.sum() ** 2).expand(3, 1, 7, 7)
    x = torch.where(some(0.3), F.conv2d(F.pad(x, (3, 3, 3, 3), mode="reflect"), kernel, groups=3), x)

    # Brightness, contrast, saturation, a slight colour cast and noise.
    x = x * uniform(0.7, 1.3)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * uniform(0.7, 1.3) + mean
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * uniform(0.6, 1.4)
    x = x * uniform(0.92, 1.08, n, 3, 1, 1)
    x = x + torch.randn_like(x) * uniform(0, 0.03) * some(0.3)
    return x.clamp_(0, 1)
