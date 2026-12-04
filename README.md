# Struggling Toward Generative Model Evaluation

Yifei Wang · Rice University · ELEC/COMP 576 final project

This project studies likelihood versus prompt alignment, FID reference sensitivity, real-image resampling, and conditional performance across sampling budgets. The sampling analysis covers 800 GenEval 2 prompts and 819,200 scored images.

## Experiment code

| Study | Implementation |
|---|---|
| Sampling-budget experiment | [Image generator](experiments/sampling/scripts/sd35m_geneval2_bestofn_generate.py), [VQA scorer](experiments/sampling/scripts/sd35m_geneval2_bestofn_eval.py), and [run instructions](experiments/sampling/README.md) |
| FID reference comparison and real–real resampling | [Reference comparison](experiments/fid/evaluate_references.py), [resampling](experiments/fid/resample_real.py), and [setup](experiments/fid/README.md) |
| Exact best-of-k and uncertainty | [Subset aggregation and paired prompt bootstrap](analysis/sampling/aggregate_sampling.py) |
| Likelihood versus CLIP | [Numerical results](analysis/reported/likelihood_clip.csv); the original experiment implementation has not been located |

The sampling implementation was recovered from the research project's source on the cluster. The FID tools use the surviving ADM evaluator with portable reference-comparison and resampling drivers. Each experiment directory documents its source, dependencies, and commands. GPU generation and scoring are separate from the lightweight report build below.

## Report and results

- [Final report](main.pdf), [LaTeX source](main.tex), and [references](references.bib).
- `analysis/sampling/`: derived curves, per-prompt summaries, and the analysis protocol in `AUDIT.md`.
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

Large has 256 samples per prompt; Turbo has 64. Comparisons between them use budgets up to 64. Confidence intervals resample paired prompts and are conditional on the evaluated image pools. Original images, model weights, and per-image score archives are not bundled. Use the experiment commands above to generate and score new images, or provide the original score archive to reproduce the report aggregation.

## CPU checks

The checks use small synthetic inputs and mocked image-scoring outputs. Use each experiment's documented environment for its checks:

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s experiments/sampling/tests -v
python -m unittest discover -s experiments/fid/tests -v
```

These require NumPy, SciPy, Pillow, and tqdm; no GPU, model downloads, or ImageNet data are used. The model and TensorFlow feature-extraction paths require their separate experiment dependencies.
