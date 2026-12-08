# Rethinking How We Evaluate Image Generators

Yifei Wang · Rice University · ELEC/COMP 576 final project

This project studies likelihood versus prompt alignment, FID reference sensitivity, real-image resampling, and conditional performance across sampling budgets. I ran the likelihood–CLIP comparison, the FID reference comparison and the real–real FID resampling experiment during ELEC/COMP 576. I reran the GenEval 2 best-of-k analysis following [Wang et al.](https://arxiv.org/abs/2609.38853). The sampling analysis covers 800 GenEval 2 prompts and 819,200 scored images.

## Experiment code

| Study | Implementation |
|---|---|
| Sampling-budget experiment | [Image generator](experiments/sampling/scripts/sd35m_geneval2_bestofn_generate.py), [VQA scorer](experiments/sampling/scripts/sd35m_geneval2_bestofn_eval.py), and [run instructions](experiments/sampling/README.md) |
| FID reference comparison and real–real resampling | [Reference comparison](experiments/fid/evaluate_references.py), [resampling](experiments/fid/resample_real.py), and [setup](experiments/fid/README.md) |
| Exact best-of-k and uncertainty | [Subset aggregation and paired prompt bootstrap](analysis/sampling/aggregate_sampling.py) |
| Likelihood versus CLIP | [Numerical results](analysis/reported/likelihood_clip.csv); the original experiment implementation has not been located |

The sampling implementation was recovered from the research project's source on the cluster. The FID tools use the surviving ADM evaluator with portable reference-comparison and resampling drivers. Each experiment directory documents its source, dependencies, and commands. GPU generation and scoring are separate from the figure-generation workflow below.

## Results

- `analysis/sampling/`: derived curves, per-prompt summaries, and the analysis protocol in `AUDIT.md`.
- `analysis/reported/`: likelihood, reference-sensitivity, and real–real resampling tables with source metadata.
- `scripts/make_figures.py`: regenerates all four report figures from the included tables.

The editable report is maintained in Overleaf.

## Regenerate the figures

Use Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/make_figures.py
```

The figures can be rebuilt entirely from the included CSV files.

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

## Matching denoising steps and comparing score aggregation

Run `python analysis/sampling/compare_budgets.py` to reproduce the course comparison of 28-step SD3.5-Large (CFG 1.00) and 4-step Turbo. It reads `curves_dense.csv` for matched total denoising steps and `per_prompt_summary.csv` for the equal-image comparison at 64 images per model. The two gap columns are Turbo minus Large in expected best-of-k score points. A prompt changes winner when one model leads strictly under GM and the other leads strictly under AM.

## CPU checks

The checks use small synthetic inputs and mocked image-scoring outputs. Use each experiment's documented environment for its checks:

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s experiments/sampling/tests -v
python -m unittest discover -s experiments/fid/tests -v
```

These require NumPy, SciPy, Pillow, and tqdm; no GPU, model downloads, or ImageNet data are used. The model and TensorFlow feature-extraction paths require their separate experiment dependencies.
