# SD3.5 generation and GenEval2 atomic scoring

This directory contains the actual image-generation and VQA-scoring pipeline
recovered from the original experiments. It is separate from
`analysis/sampling/aggregate_sampling.py`, which reaggregates existing scores.
The recovered code is adapted for portable command-line use and safer resume;
see [SOURCE_AND_CHANGES.md](SOURCE_AND_CHANGES.md) for provenance.

The generator creates PNGs using SD3.5-Large or Large-Turbo. The scorer loads
Qwen3-VL-8B-Instruct, asks every GenEval2 atomic question, and saves both the
atomic answer probabilities and their image-level geometric mean. No Slurm
submission script is required or included here.

## Environment

Use Python 3.11 and a CUDA GPU with enough memory for the chosen generator or
Qwen3-VL scorer. The original jobs used L40S/H200 hardware. Install a PyTorch
build compatible with your machine before installing the other requirements.
The surviving environment snapshot used PyTorch 2.13.0, torchvision 0.28.0,
and CUDA 13.0; for that same CUDA target:

```bash
python -m pip install torch==2.13.0 torchvision==0.28.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r experiments/sampling/requirements.txt
```

These versions come from the surviving `dpgbench3` environment, not a lockfile
captured at original generation time. Other CUDA platforms need their matching
PyTorch installation. The core scripts' `--help` works without third-party
packages. Actual generation/scoring requires the packages and model weights.
Arrange access to the Stability AI checkpoints through your normal Hugging Face
login/cache setup; no credentials are included. The scripts do not force
offline mode or hardcode a cache directory.

## Generate one condition

Run these commands from the repository root. This example generates the full
Large/CFG1 condition; full experiments are computationally expensive.

```bash
BENCHMARK=experiments/sampling/GenEval2-main/geneval2_data.jsonl
RUNS="$PWD/runs"
MODEL=stabilityai/stable-diffusion-3.5-large
CFG=1.0
STEPS=28
NSAMPLES=256
OUTPUT="$RUNS/outputs/sd35l_geneval2_bestofn/sd35l_cfg1.0_n256_r1024"

python experiments/sampling/scripts/sd35m_geneval2_bestofn_generate.py \
  --benchmark_data "$BENCHMARK" --outdir "$OUTPUT" --model "$MODEL" \
  --num_samples "$NSAMPLES" --cfg "$CFG" --steps "$STEPS" \
  --H 1024 --W 1024 --batch_size 2 --seed 42 \
  --max_sequence_length 512 --dtype bfloat16 \
  --shard_id 0 --num_shards 1
```

Despite its historical `sd35m` filename, the generator's `--model` argument
selects Large or Turbo. It writes
`<OUTPUT>/<prompt_index:04d>/sample_<sample_index:04d>.png`.
Each image uses seed `42 + prompt_index * 10000 + sample_index`.
The model loader retains the original `variant="fp16"` checkpoint request;
ensure that variant is available for the selected checkpoint/library revision.
Changing hardware, library versions, or batching can still change pixels.

To reproduce all seven report conditions, repeat the same command with the
settings below. Paths are relative to `runs/outputs/` and must match exactly
for the report aggregator. `Large` means
`stabilityai/stable-diffusion-3.5-large`; `Turbo` means
`stabilityai/stable-diffusion-3.5-large-turbo`.

| Model | CFG | Steps | NSAMPLES | Output directory |
|---|---:|---:|---:|---|
| Large | 1.0 | 28 | 256 | `sd35l_geneval2_bestofn/sd35l_cfg1.0_n256_r1024` |
| Large | 3.5 | 28 | 256 | `sd35l_geneval2_bestofn/sd35l_cfg3.5_n256_r1024` |
| Large | 7.0 | 28 | 256 | `sd35l_geneval2_bestofn/sd35l_cfg7.0_n256_r1024` |
| Turbo | 0.0 | 1 | 64 | `sd35lt_geneval2_bestofn/sd35lt_steps1_cfg0.0_n64_r1024` |
| Turbo | 0.0 | 2 | 64 | `sd35lt_geneval2_bestofn/sd35lt_steps2_cfg0.0_n64_r1024` |
| Turbo | 0.0 | 3 | 64 | `sd35lt_geneval2_bestofn/sd35lt_steps3_cfg0.0_n64_r1024` |
| Turbo | 0.0 | 4 | 64 | `sd35lt_geneval2_bestofn/sd35lt_steps4_cfg0.0_n64_r1024` |

Generation can be sharded by choosing different `--shard_id` values with a
shared `--num_shards`. A prompt belongs to the shard given by its index modulo
the number of shards. Do not run overlapping generation shards concurrently.
Keep separate output roots for distinct model/configuration/benchmark runs.

## Score the generated condition

Keep `BENCHMARK`, `OUTPUT`, and `NSAMPLES` set to the same condition. Complete
generation first. The report aggregator expects exactly four score shards per
condition, so run shard IDs 0 through 3 with `--num_shards 4`:

```bash
for SHARD in 0 1 2 3; do
  python experiments/sampling/scripts/sd35m_geneval2_bestofn_eval.py \
    --benchmark_data "$BENCHMARK" --image_root "$OUTPUT" \
    --n_list "$NSAMPLES" --shard_id "$SHARD" --num_shards 4
done
```

This loop executes directly and sequentially; it does not submit cluster jobs.
Each shard produces `scores_shard<S>of4.json` and `atoms_shard<S>of4.json` in
the condition directory. Using only the maximum budget in `--n_list` is enough
for scoring: the report aggregator later computes every supported budget.
The score JSON schema is `{prompt_index: [image_GM, ...]}`; the atomic JSON
schema is `{prompt_index: [[atom_score, ...], ...]}`.

The scorer checks that every requested image in its shard exists and is a
valid image before loading Qwen3-VL. It reuses only complete, finite resume
records with the requested sample count and expected atom counts. Short,
empty, or inconsistent records are rescored; they are never silently accepted
as completed prompts. Keep the benchmark and images unchanged when reusing
a resume file. A changed model/configuration requires a fresh output root.

Existing corrupt generation images cause an explicit error rather than being
silently skipped. Repair or remove those invalid files before resuming.
If an already scored image is repaired or regenerated, use a fresh output root
or clear that prompt's resume record and its completed score/atom shards before
rescoring; cached records do not hash image contents.
Completed images and final score shards are installed through temporary files
to avoid exposing partially written outputs. An interrupted trailing JSONL
resume line raises a parse error; inspect and repair that line before retrying.

## Compute the report's estimates

After scoring all seven conditions:

```bash
python analysis/sampling/aggregate_sampling.py --archive runs \
  --out analysis/sampling --bootstrap-replicates 5000 --bootstrap-seed 20261201
```

The historical `--aggregate_only` scorer mode is deliberately disabled. Its
first-k prefix maxima are different from the exact subset-average best-of-k
used in the report. The report aggregator applies the latter to saved scores,
uses paired prompt bootstraps, checks counts, and stops Turbo comparisons at
k=64. A newly generated run may differ numerically from the historical archive.
The legacy Turbo folder labelled `n256` is unnecessary for a fresh run.

## CPU verification

```bash
python -m unittest discover -s experiments/sampling/tests -v
```

Tests use tiny synthetic PNGs and mocked VQA outputs. They cover incomplete
image pools, corrupt existing images, short/complete resume records, invalid
atomic outputs, legacy-aggregation rejection, and help without third-party
packages. They do not load model weights or verify GPU inference compatibility.

## Attribution

GenEval2 is by Amita Kamath, Kai-Wei Chang, Ranjay Krishna, Luke Zettlemoyer,
Yushi Hu, and Marjan Ghazvininejad. The benchmark JSONL is copied unchanged
from the original project's vendored
[facebookresearch/GenEval2](https://github.com/facebookresearch/GenEval2).
Its [CC BY-NC 4.0 license](GenEval2-main/LICENSE) is retained. The atomic scorer
implements that project's Soft-TIFA question/answer-probability convention.
SD3.5 checkpoints are provided by Stability AI; the VQA checkpoint is provided
by Qwen. Their model terms are separate from this code and benchmark license.
