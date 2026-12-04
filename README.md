# Struggling Toward Generative Model Evaluation

Yifei Wang · Rice University · ELEC/COMP 576 final project

This project studies likelihood versus prompt alignment, FID reference sensitivity, real-image resampling, and conditional performance across sampling budgets. The sampling analysis covers 800 GenEval 2 prompts and 819,200 scored images.

## Report and code

- [Final report](main.pdf), [LaTeX source](main.tex), and [references](references.bib).
- `analysis/sampling/aggregate_sampling.py`: exact expected best-of-k scores and paired prompt bootstrap intervals.
- `analysis/sampling/`: derived curves, per-prompt summaries, and the evaluation protocol in `AUDIT.md`.
- `analysis/reported/`: likelihood, reference-sensitivity, and real–real resampling tables with source metadata.
- `scripts/make_figures.py`: regenerates all four report figures from the included tables.

The editable report is maintained in [Overleaf](https://www.overleaf.com/project/6af3839f8d6f88e4c6e4bd3b).

## Build the figures and PDF

Use Python 3.10 or newer and Tectonic (tested with version 0.15.0):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/make_figures.py
tectonic --keep-logs --reruns 2 main.tex
```

The figures can be rebuilt entirely from the included CSV files. The IEEEtran class and bibliography style are included unmodified; their original license notices remain in those files.

## Recompute sampling scores

Score-level aggregation takes the original per-image score files as input. Their directory layout and the evaluation conditions are described in [the analysis protocol](analysis/sampling/AUDIT.md).

```bash
python analysis/sampling/aggregate_sampling.py \
  --archive /path/to/diffusion-pass-k-results \
  --out analysis/sampling \
  --bootstrap-replicates 5000 --bootstrap-seed 20261201
python scripts/make_figures.py
```

Large has 256 samples per prompt; Turbo has 64. Comparisons between them use budgets up to 64. Confidence intervals resample paired prompts and are conditional on the evaluated image pools. The repository includes aggregate tables and analysis code; original images and per-image score archives are not bundled.
