"""Step 5: train one candidate network and freeze its threshold on validation (Algorithm 2).

Run from the project root:  .venv/Scripts/python src/train.py reference
                            .venv/Scripts/python src/train.py deep

Never opens the test split. After every epoch it updates results/training/<name>/ (history, settings,
validation scores, figures) and saves its state, so running the same command again continues a
stopped run.

--extend N continues a finished run for N more epochs as a separate experiment. It works on copies in
results/training/<name>_<epochs>/, so the original run is not changed.
"""
import argparse
import csv
import ctypes
import json
import platform
import random
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

from data import CASIA_SHARE, BalancedBatches, augment, load_split, to_tensor
from metrics import best_threshold, error_rates, presentation_scores
from model import MODELS, count_parameters
from pack_data import ROOT
from plot_training import draw_model_figures

SEED, BATCH, LEARNING_RATE, PATIENCE, MAX_EPOCHS = 425, 128, 1e-3, 10, 40
LR_PATIENCE, LR_FACTOR = 3, 0.5


@torch.no_grad()
def score_crops(model, images, device, batch=256):
    """Live score of every crop, without augmentation."""
    model.eval()
    return np.concatenate([torch.sigmoid(model(to_tensor(images[i:i + batch], device))).cpu().numpy()
                           for i in range(0, len(images), batch)]).astype(np.float64)


def train_epoch(model, optimiser, images, batches, device, limit=None):
    model.train()
    total = right = seen = 0
    for step, (index, labels) in enumerate(batches):
        if step == limit:
            break
        x = augment(to_tensor(images[index], device))
        y = torch.from_numpy(labels).to(device)
        optimiser.zero_grad()
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        optimiser.step()
        total += loss.detach() * len(y)
        right += ((logits > 0) == (y > 0.5)).sum()
        seen += len(y)
    loss = (total / seen).item()
    if not np.isfinite(loss):
        raise RuntimeError("the training loss is not finite")
    return loss, (right / seen).item(), seen


def validate(model, images, rows, device):
    scores = score_crops(model, images, device)
    clipped = np.clip(scores, 1e-7, 1 - 1e-7)
    loss = -np.where(rows.label == 1, np.log(clipped), np.log(1 - clipped)).mean()
    table = presentation_scores(rows, scores)
    tau, _ = best_threshold(table)
    return table, tau, float(loss)


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--smoke", type=int, metavar="N", help="trial run: N batches, 3 epochs, separate folder")
    parser.add_argument("--extend", type=int, default=0, metavar="N", help="continue a finished run for N more epochs")
    args = parser.parse_args()
    max_epochs = 3 if args.smoke else MAX_EPOCHS + args.extend
    run = f"{args.model}_{max_epochs}" if args.extend else args.model
    out = (ROOT / "data" / "smoke" if args.smoke else ROOT / "results" / "training") / run
    weights = (ROOT / "data" / "smoke" if args.smoke else ROOT / "models") / f"{run}_best.pt"
    state_file = ROOT / "data" / ("smoke" if args.smoke else "training_state") / f"{run}.pt"
    for folder in (out, weights.parent, state_file.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if args.extend and not state_file.exists():
        original = ROOT / "results" / "training" / args.model
        assert json.loads((original / "summary.json").read_text(encoding="utf-8"))["status"] == "finished"
        shutil.copy2(original / "val_scores.csv", out)
        shutil.copy2(weights.with_name(f"{args.model}_best.pt"), weights)
        settings = json.loads((original / "settings.json").read_text(encoding="utf-8"))
        write_json(out / "settings.json", {**settings, "max_epochs": max_epochs, "continued_from": f"{args.model}, epoch {MAX_EPOCHS}",
                                           "continued": datetime.now().isoformat("T", "seconds")})
        shutil.copy2(state_file.with_name(f"{args.model}.pt"), state_file)
    if platform.system() == "Windows":  # keep the PC awake while this program runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    train_images, train_rows = load_split("train")
    val_images, val_rows = load_split("val")
    batches = BalancedBatches(train_rows, BATCH, SEED)
    model = MODELS[args.model]().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=LR_FACTOR, patience=LR_PATIENCE)
    history, best, start = [], {"ACER": np.inf, "epoch": 0}, 1

    if state_file.exists():
        state = torch.load(state_file, weights_only=False)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        batches.rng, batches.queues = state["rng"], state["queues"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        history, best, start = state["history"], state["best"], len(state["history"]) + 1
        print(f"continuing after epoch {start - 1}", flush=True)
    else:
        write_json(out / "settings.json", {
            "model": args.model, "parameters": count_parameters(model), "started": datetime.now().isoformat("T", "seconds"),
            "input": "3x112x112 RGB, values in [0, 1]", "loss": "binary cross-entropy",
            "optimiser": "Adam", "learning_rate": LEARNING_RATE,
            "learning_rate_rule": f"multiplied by {LR_FACTOR} after more than {LR_PATIENCE} epochs without a lower validation ACER",
            "batch_size": BATCH, "batches_per_epoch": len(batches), "live_share_of_batch": 0.5,
            "casia_share_of_batch": sum(v for k, v in batches.quota.items() if k[0] == "casia") / BATCH,
            "max_epochs": max_epochs, "early_stopping": f"{PATIENCE} epochs without a lower validation ACER",
            "threshold_rule": "lowest validation ACER on a grid from 0.001 to 0.999, step 0.001; middle value if tied",
            "video_score": "mean of its crop scores", "seed": SEED,
            "train_crops": len(train_rows), "train_presentations": int(train_rows.presentation_id.nunique()),
            "val_crops": len(val_rows), "val_presentations": int(val_rows.presentation_id.nunique()),
            "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "system": platform.platform()})

    stopped = "reached the epoch limit"
    for epoch in range(start, max_epochs + 1):
        if epoch - 1 - best["epoch"] >= PATIENCE:
            stopped = f"early stopping: no lower validation ACER for {PATIENCE} epochs"
            break
        began = time.time()
        rate = optimiser.param_groups[0]["lr"]
        torch.cuda.reset_peak_memory_stats()
        loss, accuracy, seen = train_epoch(model, optimiser, train_images, batches, device, args.smoke)
        trained = time.time()
        table, tau, val_loss = validate(model, val_images, val_rows, device)
        errors = error_rates(table, tau)
        corpora = {f"ACER_{name}": error_rates(part, tau)["ACER"] for name, part in table.groupby("dataset")}
        improved = errors["ACER"] < best["ACER"]
        history.append({
            "epoch": epoch, "learning_rate": rate, "train_loss": loss, "train_accuracy": accuracy,
            "val_loss": val_loss, "tau": tau, **{k: v for k, v in errors.items() if not k.startswith("n_")},
            **corpora, "best_so_far": improved, "train_seconds": trained - began,
            "val_seconds": time.time() - trained, "crops_per_second": seen / (trained - began),
            "gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9})
        schedule.step(errors["ACER"])
        if improved:
            best = {"epoch": epoch, "tau": tau, **errors, **corpora}
            torch.save({"model": args.model, "state_dict": model.state_dict(), "tau": tau, "epoch": epoch}, weights)
            table.round({"score": 6}).to_csv(out / "val_scores.csv", index=False)
        with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()} for r in history)
        temporary = state_file.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                    "schedule": schedule.state_dict(), "rng": batches.rng, "queues": batches.queues,
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                    "history": history, "best": best}, temporary)
        temporary.replace(state_file)
        summary = {"model": args.model, "status": "running", "epochs_run": epoch, "best_epoch": best["epoch"],
                   "best_validation": best,
                   "training_minutes": sum(r["train_seconds"] + r["val_seconds"] for r in history) / 60}
        write_json(out / "summary.json", summary)
        try:
            draw_model_figures(out)
        except OSError as error:  # for example a figure left open in another program
            print("figures not updated:", error, file=sys.stderr)
        print(f"{args.model} epoch {epoch:2}: loss {loss:.4f} | val ACER {errors['ACER']:.4f} "
              f"(BPCER {errors['BPCER']:.4f}, APCER {errors['APCER']:.4f}, 3D {errors['APCER_mask3d']:.4f}) "
              f"tau {tau:.3f} | {time.time() - began:.0f} s{' | best' if improved else ''}", flush=True)
    else:
        if len(history) - best["epoch"] >= PATIENCE:
            stopped = f"early stopping: no lower validation ACER for {PATIENCE} epochs"

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    write_json(out / "summary.json", {**summary, "status": "finished", "stopped_because": stopped,
                                      "finished": datetime.now().isoformat("T", "seconds")})
    print(f"{args.model} finished: {stopped}; best epoch {best['epoch']}, "
          f"validation ACER {best['ACER']:.4f}, tau {best['tau']:.3f}", flush=True)


if __name__ == "__main__":
    main()
