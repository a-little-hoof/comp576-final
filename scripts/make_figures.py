"""Render report figures from documented summaries and audited score aggregates."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelsize": 8, "axes.titlesize": 9,
                     "legend.fontsize": 7, "pdf.fonttype": 42})
COLORS = ["#2166ac", "#d66b20", "#297d58", "#8655a3"]


def rows(path):
    with (ROOT / path).open() as file:
        return list(csv.DictReader(file))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008",
                               ec=color, fc=color + "12", lw=1.0))
    ax.text(x+w/2, y+h*0.72, title, ha="center", va="center", fontsize=8,
            weight="bold", color=color)
    ax.text(x+w/2, y+h*0.30, body, ha="center", va="center", fontsize=7.1,
            linespacing=1.35)


# Background: measurement targets, without invented data or generated examples.
fig, ax = plt.subplots(figsize=(3.4, 1.85))
ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
box(ax, .02, .55, .44, .37, "Model density", "Latent likelihood\nHigh model density?", COLORS[0])
box(ax, .54, .55, .44, .37, "Feature match", "FID + reference set\nSimilar image statistics?", COLORS[1])
box(ax, .02, .06, .44, .37, "Prompt alignment", "CLIP / atomic VQA\nSatisfies the condition?", COLORS[2])
box(ax, .54, .06, .44, .37, "Sampling success", "Pass@k / best-of-k\nUseful after k attempts?", COLORS[3])
save(fig, "measurement_targets")

# Methods: four explicit controls.
fig, ax = plt.subplots(figsize=(7.0, 1.55))
ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
panels = [
    ("A. Likelihood", "Same prompt + images", "Compare density and CLIP"),
    ("B. Reference choice", "Same generated images", "Change real reference"),
    ("C. Resampling", "Same real reference", "Redraw training subsets"),
    ("D. Sampling budget", "Same scored image pools", "Vary k and GM / AM")]
for i, (title, fixed, changed) in enumerate(panels):
    x = .008 + i*.25
    box(ax, x, .12, .228, .78, title, "Hold fixed:\n"+fixed+"\n\n"+changed, COLORS[i])
save(fig, "study_design")

# Results: values are source summaries, error bars are observed SD, not CIs.
fid = rows("analysis/reported/fid_reference.csv")
rr = rows("analysis/reported/real_real_resampling.csv")
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.20), gridspec_kw={"width_ratios": [1.15, 1]})
for i, row in enumerate(fid):
    values = [float(row[key]) for key in ["val_50k", "train_50k", "adm_virtual"]]
    ax.plot(range(3), values, marker=["o","s","^"][i], color=COLORS[i], label=row["input_space"], lw=1.4)
ax.set_xticks(range(3), ["Val-50k", "Train-50k", "ADM / VIRTUAL"])
ax.set(ylabel="FID (lower is better)", ylim=(2.5, 5.9), title="(a) Fixed generated images")
ax.legend(loc="upper left", ncol=3, frameon=False, handlelength=1.1, columnspacing=1)
ax.grid(axis="y", alpha=.2)
for i, row in enumerate(rr):
    value, sd = float(row["mean"]), float(row["std"])
    bx.errorbar(value, i, xerr=sd, fmt="o", color=COLORS[i], capsize=4, lw=1.4)
    bx.annotate(f"{value:.3f} ± {sd:.3f}", (value, i), xytext=(0, 11),
                textcoords="offset points", ha="center", fontsize=7)
bx.set_yticks(range(3), ["Val", "VIRTUAL", "JiT"])
bx.set(xlim=(.35, 2.65), ylim=(-.55, 2.55), xlabel="Real–real FID (mean ± SD)",
       title="(b) 100 training-subset draws")
bx.grid(axis="x", alpha=.2)
fig.tight_layout(w_pad=2)
save(fig, "fid_results")

# Results: exact subset-averaged maximum; uncertainty from paired prompt bootstrap.
curves = rows("analysis/sampling/curves_dense.csv")
gaps = rows("analysis/sampling/paired_gaps_bootstrap.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.28))
for ax, metric in zip(axes[:2], ["GM", "AM"]):
    for model, label, color, style in [("large_cfg1", "Large, CFG 1", COLORS[0], "-"),
                                     ("turbo_steps4", "Turbo, 4 steps", COLORS[1], "--")]:
        data = [r for r in curves if r["model"] == model and r["metric"] == metric and int(r["k"]) <= 64]
        ax.plot([int(r["k"]) for r in data], [float(r["score_percent"]) for r in data],
                label=label, color=color, ls=style, lw=1.5)
    ax.set_xscale("log", base=2); ax.set_xticks([1, 4, 16, 64], ["1","4","16","64"])
    ax.set(xlabel="Sample budget k", ylabel="Expected best score × 100",
           title=f"({'a' if metric=='GM' else 'b'}) {metric} aggregation")
    ax.grid(alpha=.2); ax.legend(frameon=False, loc="lower right", fontsize=6.3)
ax = axes[2]
for metric, color, marker in [("GM", COLORS[0], "o"), ("AM", COLORS[2], "s")]:
    data = [r for r in gaps if r["model_a"] == "turbo_steps4" and r["model_b"] == "large_cfg1" and r["metric"] == metric]
    x = np.array([int(r["k"]) for r in data])
    y = np.array([float(r["gap_percentage_points"]) for r in data])
    lo = np.array([float(r["ci95_lower_pp"]) for r in data]); hi = np.array([float(r["ci95_upper_pp"]) for r in data])
    ax.plot(x, y, color=color, marker=marker, ms=3, label=metric, lw=1.2)
    ax.fill_between(x, lo, hi, color=color, alpha=.14)
ax.axhline(0, color=".3", lw=.8)
ax.set_xscale("log", base=2); ax.set_xticks([1,4,16,64], ["1","4","16","64"])
ax.set(xlabel="Sample budget k", ylabel="Turbo − Large (points)", title="(c) Paired gap + 95% CI")
ax.legend(frameon=False, fontsize=7); ax.grid(alpha=.2)
fig.tight_layout(w_pad=1.1)
save(fig, "budget_results")
print("Rendered four PDF figures and PNG previews.")
