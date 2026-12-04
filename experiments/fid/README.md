# FID references and real-data resampling

These tools evaluate fixed generated samples against multiple references and
repeat FID across random real-image subsets. Feature extraction and FID use the
original OpenAI ADM evaluator recovered from the cluster. The command-line
drivers were added for this release; the original reference-sweep and resampling
scripts were not found. Matching the report's numerical results requires the
same sample batches, reference statistics, preprocessing, and subset selection.

## Recovered source and added code

- `adm/evaluator.py` is an unchanged local copy of OpenAI guided-diffusion's
  evaluator. Its SHA-256 is
  `c8f10ab1406c45d105d7f5b347e5be06c118bd2ddef1c54789c263ebae7f1ca7`.
  `adm/SOURCE.json` pins the upstream commit; `adm/LICENSE` preserves its MIT license.
- `adm/fid_statistics.py` copies the original `FIDStatistics` class verbatim with
  reduced imports. This allows cached-feature work using NumPy and SciPy alone.
  A test checks that its class AST matches the original evaluator.
- The four command-line scripts and `common.py` were added during packaging.
  They are not recovered historical experiment scripts.
- `SOURCE_INVENTORY.json` records local provenance and the scope of the search.

## Dependencies

Use Python 3.10 or 3.11 in an isolated environment:

```bash
python -m pip install -r experiments/fid/requirements.txt
# Also install these only when extracting features from images:
python -m pip install -r experiments/fid/requirements-extraction.txt
```

The CPU workflow was checked with NumPy 1.26.0 and SciPy 1.15.3. TensorFlow image
extraction was not run in this recovery task. All scripts expose `--help` without
third-party packages. The upstream `tensorflow-gpu` requirement is retained only
as historical provenance; the extraction requirements use the `tensorflow` package.

## Prepare reference statistics and cached features

Use the exact ADM Inception graph, available from the
[official OpenAI asset](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/classify_image_graph_def.pb).
The input NPZ must contain `arr_0` as uint8 RGB images in NHWC order. The scripts
add no crop, resize, normalization, or augmentation before the unchanged ADM graph.
ImageNet image packaging and the choice of training/validation rows must therefore
be performed and recorded separately. Do not substitute features from a different
Inception implementation without verifying compatibility.

```bash
python experiments/fid/extract_features.py \
  /data/imagenet_val50k.npz /data/val_adm_features.npy \
  --inception /data/classify_image_graph_def.pb
python experiments/fid/reference_statistics.py \
  /data/val_adm_features.npy /data/val_statistics.npz
```

Repeat for the chosen Train50k reference if needed. The
[official ADM VIRTUAL reference](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz)
already includes `mu` and `sigma`; use that file directly. A JiT reference is also
accepted if it contains compatible `mu` and `sigma`. No reference data, Inception
weights, model checkpoints, or generated images are included here.

Feature extraction streams images and writes an N-by-2048 float32 `.npy` file
(about 10.5 GB for 1.28 million training images), with graph/evaluator hashes in a
JSON sidecar. Statistics use the original mean and `np.cov(..., rowvar=False)`
recipe. Covariance computation still needs substantial RAM; schedule full
ImageNet runs on an appropriate compute node.

## B: evaluate a fixed generated batch across references

```bash
python experiments/fid/evaluate_references.py \
  --samples /data/rae_samples.npz \
  --inception /data/classify_image_graph_def.pb \
  --reference val=/data/val_statistics.npz \
  --reference train50k=/data/train50k_statistics.npz \
  --reference adm=/data/VIRTUAL_imagenet256_labeled.npz \
  --out rae_reference_comparison.json
```

Run the same command for the fixed PAE and VA-VAE sample files. This code consumes
sample batches and does not need model-specific configuration or checkpoints.
The exact historical configurations for those three sample batches were not
recovered. Each cohort's features are computed once and reused across references.
Use `--features /data/rae_adm_features.npy` instead of `--samples` to reuse a cache;
that mode needs no TensorFlow or graph file. Reference files must already contain
`mu` and `sigma`. JSON records the feature hash, reference hashes, counts, and FIDs.
With `--samples`, temporary features use the system temporary directory; set
`TMPDIR` to a scratch directory with room for the feature cache.

## C: repeat real-data subsets against fixed references

First cache the training pool's ADM features using `extract_features.py`. Then:

```bash
python experiments/fid/resample_real.py \
  --features /data/imagenet_train_adm_features.npy \
  --reference val=/data/val_statistics.npz \
  --reference adm=/data/VIRTUAL_imagenet256_labeled.npz \
  --reference jit=/data/jit_statistics.npz \
  --num-samples 50000 --trials 100 --seed 0 \
  --out real_real_resampling.json
```

Each trial draws rows uniformly **without replacement** using
`np.random.default_rng(seed + trial)`. Different trials may overlap, and every
reference sees the identical subset within a trial. This explicit seed convention
is new packaging code; the historical seed schedule is unknown. Output includes
every FID, seed, subset-index digest, and summary mean, population standard
deviation/variance (`ddof=0`), minimum, and maximum. Keep feature row order stable.
Record any overlap between sampled training rows and a training-derived reference.

## Validation

```bash
python -m unittest discover -s experiments/fid/tests -v
```

Tests cover a Gaussian pair with known FID, symmetry/self-distance, preservation of
the original FID implementation, subset uniqueness and repeatability, shared
subsets across references, and the feature-only command-line workflow. These are
synthetic CPU checks, not a rerun of the reported ImageNet experiments.
