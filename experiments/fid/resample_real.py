"""Added packaging driver: repeat real-data subset FID against fixed named references."""
import argparse
import hashlib


def subset_indices(population, count, seed):
    import numpy as np
    if not 2 <= count <= population:
        raise ValueError("Require 2 <= num_samples <= number of training feature rows.")
    return np.random.default_rng(seed).choice(population, size=count, replace=False)


def run(features, refs, count, trials, seed):
    import numpy as np
    from common import statistics
    if trials < 1 or seed < 0:
        raise ValueError("Require trials >= 1 and seed >= 0.")
    rows = []
    for trial in range(trials):
        indices = subset_indices(len(features), count, seed + trial)
        stat = statistics(features[indices])
        rows.append({
            "trial": trial, "seed": seed + trial,
            "indices_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
            "fid": {name: float(stat.frechet_distance(ref)) for name, (ref, _) in refs.items()},
        })
    summary = {}
    for name in refs:
        values = np.array([row["fid"][name] for row in rows])
        summary[name] = {
            "mean": float(values.mean()), "std": float(values.std(ddof=0)),
            "variance": float(values.var(ddof=0)),
            "min": float(values.min()), "max": float(values.max()),
        }
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, help="Training-set ADM pool_3 feature .npy")
    parser.add_argument("--reference", action="append", required=True, metavar="NAME=STATS.npz")
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from common import load_features, references, sha256, write_json
    features = load_features(args.features)
    refs = references(args.reference)
    rows, summary = run(features, refs, args.num_samples, args.trials, args.seed)
    write_json(args.out, {
        "features": args.features, "feature_sha256": sha256(args.features),
        "population": len(features), "feature_dimension": features.shape[1],
        "num_samples": args.num_samples, "trials": args.trials,
        "sampling": "Uniform rows without replacement per trial; default_rng(seed + trial).",
        "summary_ddof": 0, "references": {name: metadata for name, (_, metadata) in refs.items()},
        "results": rows, "summary": summary,
    })


if __name__ == "__main__":
    main()
