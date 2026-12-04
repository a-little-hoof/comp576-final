"""Added packaging entry point: cache the original ADM Inception pool_3 features."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", help="NPZ with preprocessed uint8 NHWC RGB images in arr_0")
    parser.add_argument("output", help="Output N-by-2048 float32 .npy feature cache")
    parser.add_argument("--inception", required=True, help="ADM classify_image_graph_def.pb")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    from common import extract_features
    extract_features(args.images, args.output, args.inception, args.batch_size, args.cpu)


if __name__ == "__main__":
    main()
