"""Step 6: repeat the test of the frozen network for more rounds, to show that the result is stable.

Run from the project root, after evaluate.py:  .venv/Scripts/python src/more_rounds.py 10

Adds the rounds to results/test/rounds.csv and test_record.md. It stops if any score or error rate differs from
the saved test result, and never changes results/metrics.json.
"""
import json
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

from data import load_split
from evaluate import RESULTS, load_frozen, percent, score_crops, write_json
from metrics import error_rates, presentation_scores

OUT = RESULTS / "test"


def main():
    extra = int(sys.argv[1])
    device = torch.device("cuda")
    model, frozen = load_frozen(device, RESULTS / "frozen.json")
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    saved = pd.read_csv(OUT / "test_scores.csv")
    rounds = pd.read_csv(OUT / "rounds.csv")
    images, rows = load_split("test")
    images = np.array(images)
    first = None
    for number in range(len(rounds) + 1, len(rounds) + extra + 1):
        torch.cuda.synchronize()
        began = time.perf_counter()
        scores = score_crops(model, images, device)
        seconds = time.perf_counter() - began
        first = scores if first is None else first
        table = presentation_scores(rows, scores)
        table = table[~table.subject_id.isin(metrics["removed_people"])].reset_index(drop=True)
        assert (table.presentation_id == saved.presentation_id).all()
        change = max(np.abs(table.score - saved.score).max(), np.abs(scores - first).max())
        errors = error_rates(table, frozen["tau"])
        assert change < 1e-6, f"round {number}: a score changed by {change}"  # saved scores have 6 decimals
        assert all(errors[a] == metrics[b] for a, b in (("ACER", "ACER"), ("BPCER", "BPCER"), ("APCER", "APCER"), ("APCER_mask3d", "APCER3D")))
        row = {"round": number, **{k: v for k, v in errors.items() if not k.startswith("n_")},
               "largest_score_change": float(np.abs(scores - first).max()), "seconds": seconds, "crops_per_second": len(scores) / seconds}
        rounds = pd.concat([rounds, pd.DataFrame([row])], ignore_index=True)
        print(f"round {number}: ACER {percent(errors['ACER'])} | BPCER {percent(errors['BPCER'])} | "
              f"APCER {percent(errors['APCER'])} | 3D {percent(errors['APCER_mask3d'])} | {seconds:.1f} s", flush=True)
    rounds.round(6).to_csv(OUT / "rounds.csv", index=False)

    settings = json.loads((OUT / "settings.json").read_text(encoding="utf-8"))
    write_json(OUT / "settings.json", {**settings, "rounds": len(rounds)})
    record = OUT / "test_record.md"
    text = record.read_text(encoding="utf-8")
    section = "\n".join([
        f"## The {len(rounds)} rounds", "",
        "Testing does not train the network, so there are no epochs. Each round runs the same frozen network over the same crops. "
        "Every round gave the same errors, and the same scores to at least 6 decimals, so the result is repeatable. "
        f"Average speed: {rounds.crops_per_second.mean():,.0f} crops per second.", "",
        "| Round | ACER | BPCER | APCER | APCER 3D | Seconds |", "|---|---|---|---|---|---|",
        *[f"| {r.round} | {percent(r.ACER)} | {percent(r.BPCER)} | {percent(r.APCER)} | {percent(r.APCER_mask3d)} | {r.seconds:.1f} |"
          for r in rounds.itertuples()], "", ""])
    text, found = re.subn(r"## The \d+ rounds\n.*?(?=## Settings\n)", lambda _: section, text, flags=re.S)
    assert found == 1
    record.write_text(re.sub(r"\| Rounds \| \d+ \|", f"| Rounds | {len(rounds)} |", text), encoding="utf-8")
    print(f"{len(rounds)} rounds in total, all with the same result")


if __name__ == "__main__":
    main()
