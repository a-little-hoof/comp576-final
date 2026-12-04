# Sampling-budget analysis audit

This directory contains a new aggregation of recovered GenEval2 scores. It does
not contain new model inference or reproduce the original image scoring.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 python aggregate_sampling.py \
  --archive /path/to/diffusion-pass-k-results \
  --out /path/to/output \
  --bootstrap-replicates 5000 --bootstrap-seed 20261201
```

Dependency: NumPy. The archive argument must point to the recovered directory
containing `outputs/sd35l_geneval2_bestofn` and
`outputs/sd35lt_geneval2_bestofn`. The default is the local archive location;
the data are not bundled. Tested with Python and NumPy 2.4.6 in
`/scratch/yw251/conda/envs/dpgbench3/bin/python`.

## Verified inputs and original protocol

- All seven arms have the identical set of prompt IDs 0 through 799.
- SD3.5-Large, CFG 1, 3.5, and 7: each has 800 prompts x 256 scored images.
- SD3.5-Large-Turbo, 1, 2, 3, and 4 steps, CFG 0: each has 800 x 64 scores.
- These arms contain 819,200 image-level score records in total. They are
  existing archived records, not images generated for this reanalysis.
- Four score shards and four atom-score shards per arm were merged only after
  checking disjoint prompt IDs, complete coverage, and exact sample counts.
- Every saved GM was reconstructed from its corresponding atomic scores to
  absolute error below 1e-10. All values are finite. Small floating-point
  overshoots above 1 (less than 1e-6) are retained without clipping.
- The Turbo folder named `sd35lt_steps4_cfg0.0_n256_r1024` contains score and
  atom files byte-identical to the 64-sample folder (SHA-256 comparisons).
  The available evidence therefore supports Turbo only through k=64.

The archived README's experiments 15 and 16 document 1024x1024 generation,
28 steps for Large and a 1--4-step sweep for Turbo, deterministic per-sample
seeds `42 + prompt_index * 10000 + sample_index`, batch size 2, and maximum
sequence length 512. It describes bf16 generation with the fp16 checkpoint
variant (text encoders fp16; transformer fallback to the non-variant), L40S
generation initially and H200 resumption/extension. Missing shards and
zero-byte PNGs from interrupted generation were documented and repaired before
the 256-sample Large aggregate was produced. No reliable total compute time is
available for all seven arms.

The surviving scorer at
`/scratch/yw251/diffusion-pass-k/scripts/sd35m_geneval2_bestofn_eval.py`
loads `Qwen/Qwen3-VL-8B-Instruct`. It asks each GenEval2 atomic VQA question
with "Answer in one word.", evaluates the next-token softmax with greedy
generation, and sums the probabilities assigned to listed accepted answer-token
variants. For ordinary yes/no questions, the accepted variants are Yes/yes
with or without leading spaces. Count questions also include a numeric form.
For an image with m atomic scores a_j, GM = exp(mean(log(a_j))) and
AM = mean(a_j). These are raw saved atom scores; no additional threshold,
normalization, or probability transform is applied in this analysis.

## Estimator and uncertainty

For sorted scores s_(1) <= ... <= s_(n), expected best-of-k within the recovered
pool is sum from j=k to n of C(j-1,k-1)/C(n,k) * s_(j). We average this quantity
uniformly over the 800 prompts. It is not a category-balanced average.
GM and AM are each maximized separately, so their best images need not agree.
All integer budgets are saved in `curves_dense.csv`; powers of two are saved
in `curves_summary.csv`, together with the 800 per-prompt estimates in
`per_prompt_summary.csv`.

The same uniformly resampled prompt multiplicities are applied to both arms
of every comparison. `paired_gaps_bootstrap.csv` reports 5,000-replicate
percentile 95% pointwise paired-prompt bootstrap intervals, seed 20261201.
These intervals condition on the recovered sample pools. They do not quantify
generation-seed, training-seed, VQA-model, or simultaneous multiple-budget
uncertainty. Matching k means equal numbers of candidates, not equal runtime
or neural-function evaluations; Large and Turbo have different per-image cost.

The estimator was checked against exhaustive subset enumeration on small
continuous, tied, and binary score pools; the binary case also matched
1 - C(n-c,k)/C(n,k). Checks include n=1 and all-failure cases. Full-data
identities check k=1 against the sample mean, k=n against the sample maximum,
monotonicity, and coefficient sums.

## Findings suitable for the report

On the GM score (shown on a 0--100 scale), Turbo4 leads Large CFG1 at k=1,
19.7485 versus 16.2307; its gap is +3.5178 points, 95% CI [2.6665, 4.3788].
At k=64, Large leads 64.9982 versus 61.7968; Turbo's gap is -3.2014 points,
CI [-4.7748, -1.6575]. The descriptive crossing occurs at k=9, but the
intervals at k=8 and k=16 include zero. It is better to emphasize the clear
endpoint reversal than to present 9 as a statistically established threshold.

On AM, Turbo4 stays descriptively ahead through k=64. Its advantage decreases
from 8.4744 points at k=1 to 0.4533 at k=64; the latter CI is
[-0.0354, 0.9437]. Thus the conclusion depends on score aggregation, and the
small remaining AM advantage at k=64 is not conclusive under this bootstrap.

Large CFG3.5 exceeds CFG7 on GM at k=256 by 1.9531 points,
CI [0.8893, 3.0007]. Large CFG1 exceeds CFG7 by only 0.3838 points,
CI [-0.9359, 1.7718]; that particular high-budget reversal is not conclusive.

## Relationship to historical summaries and the user's blog

The user's blog section 5.2 correctly motivates inspecting sampling budgets,
but calls all panels "pass@k". GenEval's binary outcomes support pass@k;
continuous GenEval2 GM/AM and DPG scores instead support expected best-of-k.
The blog's statement that growing pass@k demonstrates broader varieties of
successful outputs is stronger than the statistic establishes: even repeated
copies of one successful mode can increase pass@k if per-draw success rises.
Use "benchmark success across sampling budgets" or "prompt-level success
coverage" and reserve within-prompt diversity claims for direct measurements.

Historical `*_results.txt` files and `notes/results.md` use maximum over the
first k samples in seed order. The exact subset average here is a different,
order-invariant estimator. For example, Turbo4 GM at k=1 changes from 20.7865
(first image) to 19.7485 (all-image average); Large CFG1 changes from 16.6499
to 16.2307. At k=n both estimators coincide. Do not mix historical prefix
numbers with the new curves, and do not use the old claimed Turbo k=256
extension when only its 64-sample raw pool survived.

SD3.5 GenEval and DPG historical tables/figures survive, but their original
raw source paths under `/scratch/yw251/Scale-RAE` are absent from this machine
and the recovered archive. They were not independently re-aggregated here.
The final report can discuss these as prior results with explicit provenance,
but should use the audited GenEval2 data as the numerical sampling evidence.

Original images are not in the archive, so the saved score values cannot be
checked against image content. The analysis does not establish human preference,
causal effects of a distillation objective, or all-model generalization.

## Output schemas and publishing

- `manifest.json`: raw shard paths, sizes, SHA-256 hashes, prompt/sample counts,
  numerical integrity checks, duplicate-folder audit, and bootstrap convention.
- `curves_dense.csv` / `curves_summary.csv`: model, metric, k, prompts,
  samples_per_prompt, mean_score (0--1), score_percent (0--100).
- `per_prompt_summary.csv`: model, metric, k, prompt_id, expected_max (0--1).
- `paired_gaps_bootstrap.csv`: model_a, model_b, metric, k, gap (a minus b) and
  pointwise interval endpoints, all in percentage points.
- `crossovers.json`: sign changes of mean differences, purely descriptive.

The script and derived summaries contain no credentials or raw images. The
script accepts an external archive path. Raw shard files have not been copied
to this output directory and should not be published as part of this report
without separate authorization. Provenance manifests disclose local source
paths but no secret material.
