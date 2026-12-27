"""Step 4 checks: batches are balanced, the crops match their labels, and both networks can memorise
a tiny batch. Uses training data only.

Run from the project root:  .venv/Scripts/python src/check_step4.py
"""
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from data import BalancedBatches, augment, load_split, to_tensor
from model import MODELS, count_parameters
from pack_data import ROOT, read


def check_data(images, rows, batches):
    for i in np.random.default_rng(0).choice(len(rows), 200, replace=False):
        assert np.array_equal(images[i], read(rows.path[i])), f"row {i} does not match its crop"
    seen = []
    for step, (index, labels) in enumerate(batches):
        assert len(set(index)) == 128 and labels.sum() == 64
        assert (rows.label.to_numpy()[index] == labels).all()
        assert (rows.dataset.to_numpy()[index] == "casia").sum() == 26
        seen.append(index)
    seen = np.concatenate(seen)
    live = seen[(rows.label.to_numpy()[seen] == 1) & (rows.dataset.to_numpy()[seen] == "celeba_spoof")]
    assert len(set(live)) == len(live), "a CelebA-Spoof live crop was repeated within one epoch"
    drawn = rows.iloc[seen]
    print(f"data: {len(batches)} batches per epoch, all balanced and matching their files")
    print("  drawn in one epoch:", drawn.attack_type.value_counts().to_dict())


def check_augmentation(images, batches, device):
    index, labels = next(iter(batches))
    x = to_tensor(images[index], device)
    y = augment(x)
    assert y.shape == x.shape and 0 <= y.min() and y.max() <= 1 and torch.isfinite(y).all()
    order = np.argsort(-labels, kind="stable")
    pick = np.concatenate([order[:12], order[-12:]])  # 12 live, then 12 attacks
    top, bottom = ((t[pick].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8) for t in (x, y))
    sheet = np.vstack([np.hstack(part[k:k + 12]) for k in (0, 12) for part in (top, bottom)])
    out = ROOT / "data" / "augmentation_check.jpg"
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("augmentation: values stay in [0, 1]; before/after sheet in", out.relative_to(ROOT).as_posix())


def check_memorise(name, images, rows, device):
    torch.manual_seed(425)
    live, attack = (np.flatnonzero(rows.label == k)[:16] for k in (1, 0))
    index = np.sort(np.concatenate([live, attack]))
    x = to_tensor(images[index], device)
    y = torch.tensor(rows.label.to_numpy()[index], dtype=torch.float32, device=device)
    model = MODELS[name]().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = None
    for step in range(1, 301):
        optimiser.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        optimiser.step()
        first = first or loss.item()
    model.eval()
    with torch.no_grad():
        right = ((model(x) > 0) == (y > 0.5)).sum().item()
    assert right == 32 and loss.item() < 0.05, f"{name} cannot memorise 32 crops"
    print(f"{name} ({count_parameters(model):,} parameters): loss {first:.3f} -> {loss.item():.4f}, {right}/32 right")


def time_training(name, images, batches, device):
    model = MODELS[name]().to(device).train()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step, (index, labels) in enumerate(batches):
        if step == 10:
            torch.cuda.synchronize()
            start = time.time()
        if step == 50:
            break
        optimiser.zero_grad()
        x = augment(to_tensor(images[index], device))
        F.binary_cross_entropy_with_logits(model(x), torch.from_numpy(labels).to(device)).backward()
        optimiser.step()
    torch.cuda.synchronize()
    print(f"{name}: about {(time.time() - start) / 40 * len(batches) / 60:.1f} minutes per training epoch")


if __name__ == "__main__":
    gpu = torch.device("cuda")
    crops, table = load_split("train")
    loader = BalancedBatches(table)
    check_data(crops, table, loader)
    check_augmentation(crops, loader, gpu)
    for candidate in MODELS:
        check_memorise(candidate, crops, table, gpu)
    for candidate in MODELS:
        time_training(candidate, crops, loader, gpu)
