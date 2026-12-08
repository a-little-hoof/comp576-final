"""Packaging helpers; feature statistics and FID use the recovered ADM recipe."""
import hashlib
import json
from pathlib import Path

import numpy as np

from adm.fid_statistics import FIDStatistics


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_features(path):
    features = np.load(path, mmap_mode="r", allow_pickle=False)
    if features.ndim != 2 or len(features) < 2:
        raise ValueError("Features must be an N-by-D .npy array with N >= 2.")
    return features


def statistics(features):
    # Matches Evaluator.compute_statistics verbatim, including NumPy dtypes/ddof.
    return FIDStatistics(np.mean(features, axis=0), np.cov(features, rowvar=False))


def references(specifications):
    result = {}
    for specification in specifications:
        name, separator, path = specification.partition("=")
        if not separator or not name or not path or name in result:
            raise ValueError("References must have unique NAME=statistics.npz entries.")
        with np.load(path, allow_pickle=False) as data:
            stat = FIDStatistics(data["mu"], data["sigma"])
        result[name] = (stat, {"path": str(Path(path).resolve()), "sha256": sha256(path)})
    return result


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def extract_features(images, output, inception, batch_size=64, cpu=False):
    """Stream ADM pool_3 features without retaining spatial features or all images."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if not Path(inception).is_file():
        raise FileNotFoundError(inception)
    # TensorFlow is needed only for image feature extraction.
    import tensorflow.compat.v1 as tf
    from adm import evaluator as adm

    tf.disable_eager_execution()
    adm.INCEPTION_V3_PATH = str(Path(inception).resolve())
    config = tf.ConfigProto(allow_soft_placement=True, device_count={"GPU": 0} if cpu else {})
    config.gpu_options.allow_growth = True
    with tf.Session(graph=tf.Graph(), config=config) as session:
        evaluator = adm.Evaluator(session, batch_size=batch_size)
        with adm.open_npz_array(str(images), "arr_0") as reader:
            count = reader.remaining()
            if count < 2:
                raise ValueError("At least two input images are required.")
            features = np.lib.format.open_memmap(
                output, mode="w+", dtype=np.float32, shape=(count, 2048)
            )
            offset = 0
            for batch in reader.read_batches(batch_size):
                if batch.ndim != 4 or batch.shape[-1] != 3 or batch.dtype != np.uint8:
                    raise ValueError("arr_0 must contain uint8 NHWC RGB images, as in the ADM protocol.")
                values = session.run(
                    evaluator.pool_features,
                    {evaluator.image_input: batch.astype(np.float32)},
                ).reshape(len(batch), -1)
                features[offset:offset + len(batch)] = values
                offset += len(batch)
            features.flush()
    write_json(str(output) + ".json", {
        "images": str(Path(images).resolve()), "count": count,
        "feature_dimension": 2048, "inception_sha256": sha256(inception),
        "evaluator_sha256": sha256(Path(__file__).parent / "adm/evaluator.py"),
        "preprocessing": "Input uint8 NHWC RGB; unchanged ADM Inception graph; no added image transforms.",
    })
