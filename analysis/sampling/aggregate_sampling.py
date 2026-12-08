#!/usr/bin/env python3
"""Compute GenEval2 expected best-of-k from per-image score pools.

Requires NumPy. No model inference or image generation is performed.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


DEFAULT_ARCHIVE = "runs"
BUDGETS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_shards(folder, prefix, manifest):
    merged = {}
    files = sorted(folder.glob(prefix + "_shard*.json"))
    assert len(files) == 4, (folder, prefix, len(files))
    for path in files:
        data = json.loads(path.read_text())
        assert not (set(merged) & set(data)), path
        merged.update(data)
        manifest.append({"path": str(path), "bytes": path.stat().st_size,
                         "sha256": digest(path), "prompt_count": len(data)})
    assert set(merged) == {str(i) for i in range(800)}, folder
    return merged


def audit_optional_duplicate(original_folder, duplicate_folder):
    """Check historical n256 aliases when present; fresh runs need no alias."""
    duplicate_files = []
    if duplicate_folder.exists():
        for source in sorted(original_folder.glob("*_shard*.json")):
            if source.name.startswith(("scores_", "atoms_")):
                duplicate = duplicate_folder / source.name
                original_hash, duplicate_hash = digest(source), digest(duplicate)
                duplicate_files.append({"file": source.name,
                                        "sha256_n64": original_hash,
                                        "sha256_n256": duplicate_hash,
                                        "identical": original_hash == duplicate_hash})
        assert all(x["identical"] for x in duplicate_files)
    return duplicate_files


def expected_max_weights(n):
    """Column k-1 gives the probability that order statistic j is the maximum."""
    weights = np.zeros((n, n), dtype=np.float64)
    for k in range(1, n + 1):
        denominator = math.comb(n, k)
        for j in range(k, n + 1):
            weights[j - 1, k - 1] = math.comb(j - 1, k - 1) / denominator
    assert np.allclose(weights.sum(axis=0), 1.0, rtol=0, atol=1e-12)
    return weights


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(DEFAULT_ARCHIVE))
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261201)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model_folders = {
        "large_cfg1": "sd35l_geneval2_bestofn/sd35l_cfg1.0_n256_r1024",
        "large_cfg3.5": "sd35l_geneval2_bestofn/sd35l_cfg3.5_n256_r1024",
        "large_cfg7": "sd35l_geneval2_bestofn/sd35l_cfg7.0_n256_r1024",
        **{f"turbo_steps{s}": f"sd35lt_geneval2_bestofn/sd35lt_steps{s}_cfg0.0_n64_r1024"
           for s in range(1, 5)},
    }
    manifest = {"schema_version": 1, "archive_root": ".",
                "estimator": "exact uniform-without-replacement subset mean of maximum",
                "formula": "sum_{j=k}^n C(j-1,k-1)/C(n,k) * s_(j), then mean over prompts",
                "score_scale": "unit scale; CSV also includes percentage scale",
                "bootstrap": {"method": "paired prompt bootstrap, percentile 95% pointwise interval",
                              "replicates": args.bootstrap_replicates,
                              "seed": args.bootstrap_seed,
                              "limitations": "Conditions on supplied sample pools; no sample-level, scorer, or training-seed uncertainty; not simultaneous intervals."},
                "models": {}, "sources": []}
    scorer = Path("experiments/sampling/scripts/sd35m_geneval2_bestofn_eval.py")
    protocol_sources = [(args.archive / "README.md", "README.md"),
                        (Path(__file__).resolve().parents[2] / scorer, scorer.as_posix())]
    manifest["protocol_sources"] = [
        {"path": label, "sha256": digest(path), "bytes": path.stat().st_size}
        for path, label in protocol_sources if path.exists()
    ]
    curves = {}
    dense_rows, summary_rows, prompt_rows = [], [], []
    for model, relative in model_folders.items():
        folder = args.archive / "outputs" / relative
        gm_data = read_shards(folder, "scores", manifest["sources"])
        atom_data = read_shards(folder, "atoms", manifest["sources"])
        n = 256 if model.startswith("large") else 64
        assert all(len(gm_data[str(i)]) == n for i in range(800))
        assert all(len(atom_data[str(i)]) == n for i in range(800))
        gm = np.asarray([gm_data[str(i)] for i in range(800)], dtype=np.float64)
        am = np.asarray([[np.mean(a) for a in atom_data[str(i)]] for i in range(800)])
        gm_from_atoms = np.asarray([[np.exp(np.mean(np.log(a))) for a in atom_data[str(i)]]
                                   for i in range(800)])
        max_gm_error = float(np.max(np.abs(gm_from_atoms - gm)))
        assert max_gm_error < 1e-10, (model, max_gm_error)
        assert np.isfinite(gm).all() and np.isfinite(am).all()
        assert min(gm.min(), am.min()) >= 0
        assert max(gm.max(), am.max()) < 1.000001
        manifest["models"][model] = {"folder": str(folder.relative_to(args.archive)), "prompts": 800,
                                    "samples_per_prompt": n, "scored_images": 800 * n,
                                    "gm_reconstruction_max_abs_error": max_gm_error,
                                    "gm_range": [float(gm.min()), float(gm.max())],
                                    "am_range": [float(am.min()), float(am.max())]}
        weights = expected_max_weights(n)
        for metric, samples in [("GM", gm), ("AM", am)]:
            per_prompt = np.sort(samples, axis=1) @ weights
            assert np.allclose(per_prompt[:, 0], samples.mean(axis=1))
            assert np.allclose(per_prompt[:, -1], samples.max(axis=1))
            assert np.all(np.diff(per_prompt, axis=1) >= -1e-12)
            curves[model, metric] = per_prompt
            mean = per_prompt.mean(axis=0)
            for k in range(1, n + 1):
                row = {"model": model, "metric": metric, "k": k,
                       "prompts": 800, "samples_per_prompt": n,
                       "mean_score": float(mean[k - 1]),
                       "score_percent": float(100 * mean[k - 1])}
                dense_rows.append(row)
                if k in BUDGETS:
                    summary_rows.append(row)
                    prompt_rows.extend({"model": model, "metric": metric, "k": k,
                                        "prompt_id": i, "expected_max": float(v)}
                                       for i, v in enumerate(per_prompt[:, k - 1]))

    # Same resampled prompt multiplicities for both arms of every comparison.
    rng = np.random.default_rng(args.bootstrap_seed)
    counts = rng.multinomial(800, np.full(800, 1 / 800), size=args.bootstrap_replicates)
    comparisons = [("turbo_steps4", "large_cfg1"),
                   ("large_cfg1", "large_cfg7"),
                   ("large_cfg3.5", "large_cfg7"),
                   ("turbo_steps3", "turbo_steps4")]
    gap_rows, crossing_rows = [], []
    for model_a, model_b in comparisons:
        for metric in ["GM", "AM"]:
            n = min(curves[model_a, metric].shape[1], curves[model_b, metric].shape[1])
            differences = curves[model_a, metric][:, :n] - curves[model_b, metric][:, :n]
            means = differences.mean(axis=0)
            crossings = (np.flatnonzero(np.sign(means[1:]) != np.sign(means[:-1])) + 2).tolist()
            crossing_rows.append({"model_a": model_a, "model_b": model_b, "metric": metric,
                                  "max_common_k": n, "sign_change_k": crossings,
                                  "interpretation": "Descriptive crossings, not significance thresholds."})
            budgets = [k for k in BUDGETS if k <= n]
            boot = (counts @ differences[:, np.asarray(budgets) - 1]) / 800
            lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
            for j, k in enumerate(budgets):
                gap_rows.append({"model_a": model_a, "model_b": model_b, "metric": metric,
                                 "k": k, "gap_percentage_points": float(100 * means[k - 1]),
                                 "ci95_lower_pp": float(100 * lower[j]),
                                 "ci95_upper_pp": float(100 * upper[j])})

    # Historical archives may contain an n256-named alias of the n64 Turbo pool.
    turbo_root = args.archive / "outputs/sd35lt_geneval2_bestofn"
    duplicate_folder = turbo_root / "sd35lt_steps4_cfg0.0_n256_r1024"
    original_folder = turbo_root / "sd35lt_steps4_cfg0.0_n64_r1024"
    manifest["turbo_n256_duplicate_audit"] = audit_optional_duplicate(
        original_folder, duplicate_folder)
    manifest["notes"] = [
        "GM is geometric mean of saved atomic VQA answer-probability scores; AM is their arithmetic mean.",
        "The original scorer sums probabilities of listed accepted answer-token variants. No new scoring is performed.",
        "Tiny score overshoots above one (<1e-6) are retained to preserve original scores.",
        "Historical result text files use maximum over first k samples. They are not the estimator reported here.",
        "Turbo has 64 samples per prompt. Comparisons stop at k=64; historical n256 aliases are checked only if present.",
        "Equal k is a matched sample budget, not equal neural-function evaluations or wall-clock compute.",
        "This step verifies score aggregation; image generation and image-to-score evaluation are separate pipeline stages.",
    ]
    write_csv(args.out / "curves_dense.csv", dense_rows)
    write_csv(args.out / "curves_summary.csv", summary_rows)
    write_csv(args.out / "per_prompt_summary.csv", prompt_rows)
    write_csv(args.out / "paired_gaps_bootstrap.csv", gap_rows)
    (args.out / "crossovers.json").write_text(json.dumps(crossing_rows, indent=2) + "\n")
    for source in manifest["sources"]:
        source["path"] = str(Path(source["path"]).relative_to(args.archive))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"models": len(model_folders),
                      "unique_scored_images": sum(m["scored_images"] for m in manifest["models"].values()),
                      "output_directory": str(args.out), "crossovers": crossing_rows}, indent=2))


if __name__ == "__main__":
    main()
