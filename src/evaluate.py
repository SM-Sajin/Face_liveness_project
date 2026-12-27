"""Step 6: score the frozen network on the test split and write everything the report needs (Algorithm 3).

Run from the project root:  .venv/Scripts/python src/evaluate.py

The first run opens the test split, scores it and writes results/metrics.json and results/test/.
Every later run only reprints the table from those files, so the test result cannot change.
--rehearse runs the same code on validation data and writes to data/rehearsal/ instead.
--extended deep_50 scores the network that was trained further with train.py --extend, after the main test
result was known. It is a secondary result and goes to results/extended/, never into results/metrics.json.

The frozen network and threshold come from results/frozen.json (or results/extended/frozen.json). Nothing is learned or chosen here.
The network is run ROUNDS times over the same crops: the errors must be the same each time, and the
time of each round is recorded.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data import load_split, to_tensor
from metrics import error_rates, presentation_scores
from model import MODELS, count_parameters
from pack_data import ROOT
from plot_training import BLUE, KINDS, MUTED, draw_error_by_type, draw_error_curve, draw_score_distribution, save

RESULTS = ROOT / "results"
ROUNDS, BATCH, RESAMPLES, SEED = 10, 256, 2000, 425
MASK_GROUPS = {"silicone": "Silicone mask", "textile": "Cloth mask", "paper": "Paper cut-out"}


def freeze_extended(run):
    """Freeze the longer-trained network by the same rule as the main one: its lowest validation ACER."""
    summary = json.loads((RESULTS / "training" / run / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "finished", f"{run} has not finished training"
    best, weights = summary["best_validation"], ROOT / "models" / f"{run}_best.pt"
    saved = torch.load(weights, weights_only=True)
    assert (saved["epoch"], saved["tau"]) == (best["epoch"], best["tau"])
    frozen = {"model": summary["model"], "run": run, "epochs_run": summary["epochs_run"],
              "parameters": count_parameters(MODELS[summary["model"]]()), "epoch": best["epoch"],
              "tau": best["tau"], "validation_ACER": best["ACER"], "weights": f"models/{weights.name}",
              "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "note": "secondary result: trained further after the main test result was known"}
    path = RESULTS / "extended" / "frozen.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == frozen, "a different extended model is already frozen"
    write_json(path, frozen)
    return path


def load_frozen(device, path):
    frozen = json.loads(path.read_text(encoding="utf-8"))
    weights = ROOT / frozen["weights"]
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == frozen["weights_sha256"], "the weights have changed"
    model = MODELS[frozen["model"]]().to(device).eval()
    model.load_state_dict(torch.load(weights, weights_only=True)["state_dict"])
    return model, frozen


@torch.no_grad()
def score_crops(model, images, device):
    return np.concatenate([torch.sigmoid(model(to_tensor(images[i:i + BATCH], device))).cpu().numpy()
                           for i in range(0, len(images), BATCH)]).astype(np.float64)


def intervals(table, tau):
    """95% intervals from redrawing whole people, because images of one person are not independent."""
    wrong = (table.score >= tau) != (table.label == 1)
    groups = {"BPCER": table.label == 1, "APCER": table.label == 0,
              **{f"APCER_{k}": table.attack_type == k for k in KINDS}}
    person = table.subject_id.astype("category").cat.codes.to_numpy()
    people = person.max() + 1
    weights = np.random.default_rng(SEED).multinomial(people, np.full(people, 1 / people), RESAMPLES)
    rates = {}
    for name, chosen in groups.items():
        errors = np.bincount(person, wrong & chosen, people)
        rates[name] = (weights @ errors) / (weights @ np.bincount(person, chosen, people))
    rates["ACER"] = (rates["BPCER"] + rates["APCER"]) / 2
    return {k: [float(x) for x in np.percentile(v, [2.5, 97.5])] for k, v in rates.items()}


def draw_mask_videos(rates, path):
    figure, axis = plt.subplots(figsize=(6.4, 2.1))
    values = [100 * rates[k]["APCER"] for k in MASK_GROUPS]
    axis.barh(range(3), values, height=0.55, color=BLUE)
    for i, value in enumerate(values):
        axis.annotate(f"{value:.1f}%", (value, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    axis.set_yticks(range(3), [f"{v} (n = {rates[k]['videos']})" for k, v in MASK_GROUPS.items()])
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.set(title="Mask videos from other sources: share accepted", xlabel="APCER (%)", xlim=(0, max(5, 1.15 * max(values))))
    save(figure, path)


def draw_faces(images, rows, chosen, title, path):
    """Up to eight crops with their scores. A video is shown by its middle listed frame."""
    figure, axes = plt.subplots(2, 4, figsize=(6.4, 3.9))
    for axis in axes.flat:
        axis.axis("off")
    for axis, item in zip(axes.flat, chosen.itertuples()):
        crops = rows.index[rows.presentation_id == item.presentation_id]
        crops = sorted(crops, key=lambda i: rows.path[i])
        axis.imshow(images[crops[len(crops) // 2]])
        axis.set_title(f"score {item.score:.3f}", fontsize=9, fontweight="normal", loc="center", color=MUTED)
    figure.suptitle(title, x=0.125, ha="left", fontsize=11, fontweight="bold")
    save(figure, path)


def pick_errors(table, tau, live):
    """The eight most wrong, one per person. If fewer than four are wrong, the nearest ones are added."""
    ranked = table.sort_values("score", ascending=live).drop_duplicates("subject_id")
    wrong = ranked[(ranked.score < tau) if live else (ranked.score >= tau)]
    return ranked.head(max(4, min(8, len(wrong)))), int(((table.score < tau) if live else (table.score >= tau)).sum())


def percent(value):
    return f"{100 * value:.2f}%"


def table_text(metrics):
    lines = ["| Measure | Result | 95% interval | Errors | Out of |", "|---|---|---|---|---|"]
    names = [("BPCER", "BPCER (live rejected)", "n_live"), ("APCER", "APCER (attacks accepted)", "n_attack"), ("ACER", "ACER", None),
             ("APCER3D", "APCER, 3D mask", "n_mask3d"), ("APCER_paper_mask", "APCER, paper mask", "n_paper_mask"),
             ("APCER_print", "APCER, print", "n_print"), ("APCER_replay", "APCER, replay", "n_replay")]
    for key, label, count in names:
        low, high = metrics["interval_95"][key]
        n = metrics[count] if count else None
        lines.append(f"| {label} | {percent(metrics[key])} | {percent(low)} to {percent(high)} | "
                     + (f"{round(metrics[key] * n):,} | {n:,} |" if n else "| |"))
    lines += ["", f"3D masks rejected: {percent(1 - metrics['APCER3D'])}. Model: {metrics['model']} CNN, epoch "
              f"{metrics['epoch']}, τ = {metrics['tau']:.3f} (chosen on validation)."]
    return "\n".join(lines)


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--rehearse", action="store_true", help="use validation data, write to data/rehearsal/")
    parser.add_argument("--extended", metavar="RUN", help="score a run made with train.py --extend, for example deep_50")
    args = parser.parse_args()
    rehearse, extended = args.rehearse, args.extended
    base = RESULTS / "extended" if extended else RESULTS
    split = "val" if rehearse else "test"
    word = "validation" if rehearse else "test"
    metrics_file = (ROOT / "data" / "rehearsal" if rehearse else base) / "metrics.json"
    out = metrics_file.parent / "test"
    faces = ROOT / "data" / ("rehearsal/examples" if rehearse else "test_examples_extended" if extended else "test_examples")  # not in Git: licensed photos
    if metrics_file.exists() and not rehearse:
        print(table_text(json.loads(metrics_file.read_text(encoding="utf-8"))))
        return
    for folder in (out, faces):
        folder.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    model, frozen = load_frozen(device, freeze_extended(extended) if extended else RESULTS / "frozen.json")
    tau, name = frozen["tau"], f"{frozen['model'].capitalize()} CNN"
    started = datetime.now().isoformat("T", "seconds")
    images, rows = load_split(split)
    images = np.array(images)  # keep in memory so the rounds time the network, not the disk
    repeats = pd.read_csv(RESULTS / "cross_split_repeats.csv")
    removed = set(repeats[repeats.split_a == split].person_a)

    # Algorithm 3, repeated. Only the first round is used for the results.
    rounds, first = [], None
    for number in range(1, ROUNDS + 1):
        torch.cuda.synchronize()
        began = time.perf_counter()
        scores = score_crops(model, images, device)
        seconds = time.perf_counter() - began
        everyone = presentation_scores(rows, scores)
        table = everyone[~everyone.subject_id.isin(removed)].reset_index(drop=True)
        errors = error_rates(table, tau)
        if first is None:
            first = (scores, everyone, table, errors)
            table.round({"score": 6}).to_csv(out / f"{split}_scores.csv", index=False)
        rounds.append({"round": number, **{k: v for k, v in errors.items() if not k.startswith("n_")},
                       "largest_score_change": float(np.abs(scores - first[0]).max()),
                       "seconds": seconds, "crops_per_second": len(scores) / seconds})
        print(f"round {number:2}/{ROUNDS}: ACER {percent(errors['ACER'])} | BPCER {percent(errors['BPCER'])} | "
              f"APCER {percent(errors['APCER'])} | 3D {percent(errors['APCER_mask3d'])} | {seconds:.1f} s", flush=True)
    rounds = pd.DataFrame(rounds)
    rounds.round(6).to_csv(out / "rounds.csv", index=False)
    scores, everyone, table, errors = first

    mask_images, mask_rows = load_split("cross_test")
    mask_table = presentation_scores(mask_rows, score_crops(model, mask_images, device))
    mask_table.round({"score": 6}).to_csv(out / "mask_video_scores.csv", index=False)
    masks = {k: {"videos": int(len(g)), "accepted": int((g.score >= tau).sum()), "APCER": float((g.score >= tau).mean()),
                 "mean_score": float(g.score.mean())} for k, g in mask_table.groupby("dataset")}

    ranges = intervals(table, tau)
    three_d = {"APCER3D": errors.pop("APCER_mask3d")}
    ranges["APCER3D"] = ranges.pop("APCER_mask3d")
    metrics = {**({"note": frozen["note"]} if extended else {}), "split": split, "model": frozen["model"], "epoch": frozen["epoch"], "tau": tau,
               "BPCER": errors.pop("BPCER"), "APCER": errors.pop("APCER"), "ACER": errors.pop("ACER"), **three_d, **errors,
               "interval_95": ranges,
               "by_dataset": {k: error_rates(g, tau) for k, g in table.groupby("dataset")},
               "with_removed_people": error_rates(everyone, tau),
               "removed_people": sorted(removed), "removed_presentations": len(everyone) - len(table),
               "mask_videos_from_other_sources": masks}
    write_json(metrics_file, metrics)

    draw_error_curve(table, tau, name, out / "error_curve.png", word)
    draw_score_distribution(table, tau, name, out / "score_distribution.png", word)
    draw_error_by_type(table, tau, name, out / "error_by_type.png", word)
    draw_mask_videos(masks, out / "mask_videos.png")

    listed = []
    main_masks = table[table.attack_type == "mask3d"]
    other_masks = mask_table[mask_table.attack_type == "mask3d"].assign(subject_id=lambda t: t.presentation_id)
    for file, part, live, source, title in (
            ("live_rejected", table[table.label == 1], True, (images, rows), "Live faces rejected"),
            ("mask3d_accepted", main_masks, False, (images, rows), "3D masks accepted"),
            ("mask_videos_accepted", other_masks, False, (mask_images, mask_rows), "Silicone and cloth masks accepted")):
        chosen, count = pick_errors(part, tau, live)
        if count < 4:
            title += f" ({count}) and nearest"
        draw_faces(*source, chosen, title, faces / f"{file}.png")
        listed.append(chosen.assign(example=file, wrong=(chosen.score < tau) == live))
    listed = pd.concat(listed).merge(pd.concat([rows, mask_rows]).groupby("presentation_id").path.min(), on="presentation_id")
    listed[["example", "presentation_id", "dataset", "attack_type", "score", "wrong", "path"]].round({"score": 6}).to_csv(
        out / "error_examples.csv", index=False)

    settings = {"started": started, "finished": datetime.now().isoformat("T", "seconds"), "split": split,
                "model": frozen["model"], "parameters": frozen["parameters"], "weights": frozen["weights"],
                "weights_sha256": frozen["weights_sha256"], "epoch": frozen["epoch"], "tau": tau,
                "decision": "accept as live if score >= tau", "video_score": "mean of its crop scores",
                "augmentation": "none", "rounds": ROUNDS, "batch_size": BATCH, "crops_per_round": len(rows),
                "presentations_scored": len(everyone), "presentations_reported": len(table),
                "people_reported": int(table.subject_id.nunique()),
                "interval": f"percentile bootstrap over people, {RESAMPLES} resamples, seed {SEED}",
                "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
                "torch": torch.__version__, "cuda": torch.version.cuda, "opencv": cv2.__version__, "system": platform.platform()}
    write_json(out / "settings.json", settings)

    validation = json.loads((RESULTS / "training" / (extended or frozen["model"]) / "summary.json").read_text(encoding="utf-8"))["best_validation"]
    timing = ("**Secondary result.** This network was trained further after the main test result was known, so the main result in "
              "`results/metrics.json` stays the primary one. Its best epoch and τ were chosen on validation only."
              if extended else "The network and τ were frozen before this split was opened.")
    text = [f"# {word.capitalize()} record{' (extended training)' if extended else ''}", "", f"Written by `src/evaluate.py`. {timing}", "",
            "## Main result", "", table_text(metrics), "",
            f"{len(removed)} people ({metrics['removed_presentations']} images) were left out because one of their photos is also in "
            f"another split; this was decided before the first test. With them the ACER is {percent(metrics['with_removed_people']['ACER'])}.",
            "", f"## Validation and {word}", "", f"| | Validation | {word.capitalize()} |", "|---|---|---|"]
    text += [f"| {label} | {percent(validation[old])} | {percent(metrics[new])} |" for label, old, new in (
        ("ACER", "ACER", "ACER"), ("BPCER", "BPCER", "BPCER"), ("APCER", "APCER", "APCER"), ("APCER, 3D mask", "APCER_mask3d", "APCER3D"),
        ("APCER, paper mask", "APCER_paper_mask", "APCER_paper_mask"), ("APCER, print", "APCER_print", "APCER_print"),
        ("APCER, replay", "APCER_replay", "APCER_replay"))]
    text += ["", "## By corpus", "", "| Corpus | Live | Attacks | BPCER | APCER | ACER |", "|---|---|---|---|---|---|"]
    text += [f"| {k} | {v['n_live']:,} | {v['n_attack']:,} | {percent(v['BPCER'])} | {percent(v['APCER'])} | {percent(v['ACER'])} |"
             for k, v in metrics["by_dataset"].items()]
    text += ["", "## Mask videos from other sources", "",
             "Never used in training. They have no live faces, so only APCER exists. The silicone masks appear to be worn by one "
             "performer and both cloth masks by one person, so these rates say little about other masks.", "",
             "| Type | Videos | Accepted | APCER | Mean live score |", "|---|---|---|---|---|"]
    text += [f"| {v} | {masks[k]['videos']} | {masks[k]['accepted']} | {percent(masks[k]['APCER'])} | {masks[k]['mean_score']:.3f} |"
             for k, v in MASK_GROUPS.items()]
    text += ["", f"## The {ROUNDS} rounds", "",
             "Testing does not train the network, so there are no epochs. Each round runs the same frozen network over the same crops. "
             f"Equal errors show that the result is repeatable. Largest change of any score: {rounds.largest_score_change.max():.1g}. "
             f"Average speed: {rounds.crops_per_second.mean():,.0f} crops per second.", "",
             "| Round | ACER | BPCER | APCER | APCER 3D | Seconds |", "|---|---|---|---|---|---|"]
    text += [f"| {r.round} | {percent(r.ACER)} | {percent(r.BPCER)} | {percent(r.APCER)} | {percent(r.APCER_mask3d)} | {r.seconds:.1f} |"
             for r in rounds.itertuples()]
    text += ["", "## Settings", "", "| Setting | Value |", "|---|---|"]
    text += [f"| {k.replace('_', ' ').capitalize()} | {v} |" for k, v in settings.items()]
    text += ["", "## Files", "",
             f"- `{metrics_file.name}` (one folder up): {'the numbers of this secondary result' if extended else 'every number quoted in the report'}.",
             "- `error_curve.png`, `score_distribution.png`, `error_by_type.png`, `mask_videos.png`: figures.",
             f"- `{split}_scores.csv`, `mask_video_scores.csv`: the score of every image or video.",
             "- `rounds.csv`: every round. `error_examples.csv`: which images are in the example figures.",
             f"- `{faces.relative_to(ROOT).as_posix()}/`: example faces. Kept out of Git, because the corpus terms forbid redistributing its images.",
             "", "The curve is descriptive. It was not used to choose τ."]
    (out / f"{split}_record.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n" + table_text(metrics))


if __name__ == "__main__":
    main()
