"""Step 5, last part: freeze the network and threshold, and write the training record for the report.

Run from the project root after both networks are trained:  .venv/Scripts/python src/select_model.py

The network with the lower validation ACER is frozen in results/frozen.json. The test split is not used.
"""
import hashlib
import json
import sys

import pandas as pd
import torch

from metrics import best_threshold, error_rates
from model import MODELS, count_parameters
from pack_data import ROOT
from plot_training import KINDS, TRAINING, draw_comparison

FROZEN = ROOT / "results" / "frozen.json"


def percent(value):
    return f"{100 * value:.2f}%"


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console cannot print τ otherwise
    summaries, settings = {}, {}
    for name in MODELS:
        folder = TRAINING / name
        summaries[name] = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        settings[name] = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        assert summaries[name]["status"] == "finished", f"{name} has not finished training"
        # The saved weights, threshold and scores must belong together.
        best = summaries[name]["best_validation"]
        saved = torch.load(ROOT / "models" / f"{name}_best.pt", weights_only=True)
        assert (saved["epoch"], saved["tau"]) == (best["epoch"], best["tau"])
        tau, acer = best_threshold(pd.read_csv(folder / "val_scores.csv"))
        assert abs(acer - best["ACER"]) < 1e-3 and abs(tau - best["tau"]) < 0.02
    draw_comparison([TRAINING / n for n in MODELS], TRAINING / "comparison.png")

    chosen = min(summaries, key=lambda n: summaries[n]["best_validation"]["ACER"])
    best = summaries[chosen]["best_validation"]
    weights = ROOT / "models" / f"{chosen}_best.pt"
    frozen = {"model": chosen, "parameters": count_parameters(MODELS[chosen]()), "epoch": best["epoch"],
              "tau": best["tau"], "validation_ACER": best["ACER"], "weights": f"models/{weights.name}",
              "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "rule": "lowest validation ACER over both networks, all epochs and all thresholds"}
    if FROZEN.exists():
        assert json.loads(FROZEN.read_text(encoding="utf-8")) == frozen, "a different model is already frozen"
    FROZEN.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")

    s = settings[chosen]
    text = ["# Training record", "", "Written by `src/select_model.py`. All errors here are on validation data, not test.", "",
            f"**Frozen: {chosen} CNN, epoch {best['epoch']}, τ = {best['tau']:.3f}.**", "",
            "## Result of each network", "",
            "| | " + " | ".join(f"{n.capitalize()} CNN" for n in MODELS) + " |", "|---|" + "---|" * len(MODELS)]

    def line(label, value):
        text.append(f"| {label} | " + " | ".join(str(value(n)) for n in MODELS) + " |")

    b = lambda n: summaries[n]["best_validation"]
    line("Parameters", lambda n: f"{settings[n]['parameters']:,}")
    line("Epochs run", lambda n: summaries[n]["epochs_run"])
    line("Best epoch", lambda n: summaries[n]["best_epoch"])
    line("Why it stopped", lambda n: summaries[n]["stopped_because"])
    line("Training time", lambda n: f"{summaries[n]['training_minutes']:.0f} min")
    line("Threshold τ", lambda n: f"{b(n)['tau']:.3f}")
    for key, label in [("ACER", "ACER"), ("BPCER", "BPCER (live rejected)"), ("APCER", "APCER (attacks accepted)"),
                       *[(f"APCER_{k}", f"APCER, {v.lower() if k != 'mask3d' else v}") for k, v in KINDS.items()],
                       ("ACER_celeba_spoof", "ACER, CelebA-Spoof only"), ("ACER_casia", "ACER, CASIA only")]:
        line(label, lambda n: percent(b(n)[key]))
    text += ["", f"Validation has {best['n_live']:,} live and {best['n_attack']:,} attack presentations "
             f"({best['n_mask3d']} 3D-mask). CASIA has only 12 live and 36 attack validation videos, so its figure is coarse.",
             "", "## Settings (the same for both networks)", "", "| Setting | Value |", "|---|---|"]
    skip = {"model", "parameters", "started"}
    text += [f"| {k.replace('_', ' ').capitalize()} | {v} |" for k, v in s.items() if k not in skip]
    for name in MODELS:
        history = pd.read_csv(TRAINING / name / "history.csv")
        text += ["", f"## {name.capitalize()} CNN, every epoch", "",
                 "| Epoch | Learning rate | Train loss | Train accuracy | Val loss | ACER | BPCER | APCER | APCER 3D | τ | Best so far |",
                 "|---|---|---|---|---|---|---|---|---|---|---|"]
        text += [f"| {r.epoch} | {r.learning_rate:g} | {r.train_loss:.4f} | {percent(r.train_accuracy)} | {r.val_loss:.4f} | "
                 f"{percent(r.ACER)} | {percent(r.BPCER)} | {percent(r.APCER)} | {percent(r.APCER_mask3d)} | {r.tau:.3f} | "
                 f"{'yes' if r.best_so_far else ''} |" for r in history.itertuples()]
    text += ["", "## Files", "",
             "- `comparison.png`: validation ACER of both networks by epoch.",
             "- In `reference/` and `deep/`: `loss.png`, `validation_error.png`, `error_curve.png`, "
             "`score_distribution.png`, `error_by_type.png`, `history.csv` (every epoch), `settings.json`, "
             "`summary.json` and `val_scores.csv` (score of every validation image or video at the best epoch).",
             "", "The training loss is measured on augmented images with dropout, and in balanced batches, so it is not "
             "directly comparable with the validation loss."]
    (TRAINING / "training_record.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text[:27]))
    print(f"\nfrozen: {frozen}")


if __name__ == "__main__":
    main()
