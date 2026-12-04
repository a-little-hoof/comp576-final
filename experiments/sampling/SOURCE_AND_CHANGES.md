# Source and integration changes

The core sources were recovered from the author's `diffusion-pass-k` repository. The source snapshot is commit
`e8b6fd39cc5091a383b68011ae3a780817cde61d` in the verified local checkout
`/scratch/yw251/comp576/.runtime/final-report-github`.
`source_manifest.json` gives original source paths, Git blobs, SHA-256 hashes,
and integrated hashes. The source evaluator is also byte-identical to the
surviving evaluator in `/scratch/yw251/diffusion-pass-k/scripts/`.

Original entry points retained:

- `scripts/sd35m_geneval2_bestofn_generate.py`: StableDiffusion3Pipeline
  generation, model selection, per-image seeds, batching, prompt sharding.
- `scripts/sd35m_geneval2_bestofn_eval.py`: Qwen3-VL Soft-TIFA atomic scoring,
  image-level geometric means, per-shard JSON and per-prompt JSONL resume.

Integration changes:

1. Defer heavyweight imports until after argument parsing so `--help` needs
   only Python's standard library; model selection/scoring formulas are retained.
2. Reject corrupt existing generator images and save new images through a
   temporary file. Preserve the original image names and seed mapping.
3. Preflight every requested scoring image before loading the model. Reuse
   cached prompt records only when all requested image/atom scores are present,
   finite, nonnegative, within numerical probability tolerance, and consistent
   with their saved GM. Incomplete cached prompts are rescored.
4. Write completed shard JSON through temporary files. No incomplete prompt
   is appended as a successful resume record.
5. Reject the old `--aggregate_only` mode with an explicit pointer to the report's
   exact-subset analysis. Remove its now-unused prefix aggregation function and
   output-prefix argument; do not relabel prefix maxima as report estimates.
6. Add basic positive-count/shard argument checks, portable invocation examples,
   a minimal dependency snapshot, and mocked CPU tests.

The accepted answer variants, next-token probability summation, Qwen model ID,
SciPy geometric mean, per-image seed formula, resolution, and output schema are
unchanged. No generation/scoring jobs were executed during integration.
Full GPU inference remains untested in the newly packaged environment.

The benchmark and license are unchanged upstream resources. The original
Slurm wrappers were inspected to recover the seven configurations, but are not
included as runnable entry points because their hardcoded paths, accounts,
credentials lookup, and GPU scheduling assumptions are cluster-specific.

Dependency versions come from the surviving
`/scratch/yw251/diffusion-pass-k/scripts/dpgbench3_requirements.txt` snapshot.
They describe the recovered environment rather than proving the exact package
versions used for every historical image. CUDA/PyTorch installation is left
explicit in the README instead of copying all machine-specific CUDA packages.
