"""Added packaging entry point: compute ADM-compatible mu/sigma from feature rows."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", help="ADM pool_3 feature .npy from extract_features.py")
    parser.add_argument("output", help="Output reference-statistics .npz")
    args = parser.parse_args()
    import numpy as np
    from common import load_features, sha256, statistics, write_json
    features = load_features(args.features)
    stat = statistics(features)
    np.savez(args.output, mu=stat.mu, sigma=stat.sigma)
    write_json(str(args.output) + ".json", {
        "features": args.features, "feature_sha256": sha256(args.features),
        "count": len(features), "feature_dimension": features.shape[1],
        "covariance_ddof": 1,
    })


if __name__ == "__main__":
    main()
