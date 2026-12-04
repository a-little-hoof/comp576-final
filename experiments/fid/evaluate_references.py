"""Added packaging driver: score one fixed generated cohort against named references."""
import argparse
from pathlib import Path
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--samples", help="Generated NPZ: preprocessed uint8 NHWC RGB arr_0")
    source.add_argument("--features", help="Already cached ADM pool_3 .npy (no TensorFlow needed)")
    parser.add_argument("--reference", action="append", required=True, metavar="NAME=STATS.npz")
    parser.add_argument("--inception", help="ADM classify_image_graph_def.pb; required with --samples")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.samples and not args.inception:
        parser.error("--samples requires --inception")
    from common import extract_features, load_features, references, sha256, statistics, write_json
    refs = references(args.reference)
    with tempfile.TemporaryDirectory(prefix="adm-fid-") as temporary:
        feature_path = args.features or str(Path(temporary) / "generated.npy")
        if args.samples:
            extract_features(args.samples, feature_path, args.inception, args.batch_size, args.cpu)
        features = load_features(feature_path)
        stat = statistics(features)
        result = {
            "samples": args.samples, "features": args.features,
            "feature_sha256": sha256(feature_path),
            "count": len(features), "feature_dimension": features.shape[1],
            "references": {name: metadata for name, (_, metadata) in refs.items()},
            "fid": {name: float(stat.frechet_distance(ref)) for name, (ref, _) in refs.items()},
        }
        if args.samples:
            result["inception_sha256"] = sha256(args.inception)
        write_json(args.out, result)


if __name__ == "__main__":
    main()
