"""Compare SD3.5-Large and Turbo at equal denoising steps and at equal image counts."""

import csv
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
LARGE = "large_cfg1"
TURBO = "turbo_steps4"
STEPS_PER_IMAGE = {LARGE: 28, TURBO: 4}
PROMPT_COUNT = 800


def read_scores(filename, value_column, *, per_prompt=False):
    scores = {}
    with filename.open(newline="") as source:
        for row in csv.DictReader(source):
            model, metric, k = row["model"], row["metric"], int(row["k"])
            if model not in STEPS_PER_IMAGE or metric not in ("GM", "AM"):
                continue
            if per_prompt and k != 64:
                continue
            index = int(row["prompt_id"]) if per_prompt else k
            key = (model, metric, index)
            value = float(row[value_column])
            if key in scores or not math.isfinite(value):
                raise ValueError(f"Duplicate or nonfinite score in {filename}: {key}")
            scores[key] = value
    return scores


def matched_steps(curves):
    large_cap = max(k for model, metric, k in curves if model == LARGE and metric == "GM")
    turbo_cap = max(k for model, metric, k in curves if model == TURBO and metric == "GM")
    last_step = min(large_cap * STEPS_PER_IMAGE[LARGE], turbo_cap * STEPS_PER_IMAGE[TURBO])
    stride = math.lcm(*STEPS_PER_IMAGE.values())
    for steps in range(stride, last_step + 1, stride):
        large_k, turbo_k = steps // STEPS_PER_IMAGE[LARGE], steps // STEPS_PER_IMAGE[TURBO]
        gaps = [curves[TURBO, metric, turbo_k] - curves[LARGE, metric, large_k]
                for metric in ("GM", "AM")]
        yield steps, large_k, turbo_k, *gaps


def winner_changes(scores):
    expected_ids = set(range(PROMPT_COUNT))
    for arm in STEPS_PER_IMAGE:
        for metric in ("GM", "AM"):
            ids = {i for model, rule, i in scores if (model, rule) == (arm, metric)}
            if ids != expected_ids:
                raise ValueError(f"Incomplete or unexpected prompt IDs for {arm}, {metric}")

    changed = 0
    for i in range(PROMPT_COUNT):
        gm_gap = scores[TURBO, "GM", i] - scores[LARGE, "GM", i]
        am_gap = scores[TURBO, "AM", i] - scores[LARGE, "AM", i]
        if (gm_gap > 0 > am_gap) or (gm_gap < 0 < am_gap):
            changed += 1
    return changed


if __name__ == "__main__":
    curves = read_scores(HERE / "curves_dense.csv", "score_percent")
    prompts = read_scores(HERE / "per_prompt_summary.csv", "expected_max", per_prompt=True)
    print("steps,large_images,turbo_images,gm_gap_points,am_gap_points")
    for steps, large_k, turbo_k, gm, am in matched_steps(curves):
        print(f"{steps},{large_k},{turbo_k},{gm:+.2f},{am:+.2f}")
    flips = winner_changes(prompts)
    print(f"At k=64, GM and AM select different winners on {flips}/{PROMPT_COUNT} prompts "
          f"({100 * flips / PROMPT_COUNT:.2f}%).")
