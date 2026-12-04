"""CPU tests of the recovered FID math and added subset protocol; no image scoring."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adm.fid_statistics import FIDStatistics
from common import statistics
from resample_real import run, subset_indices


class FIDTests(unittest.TestCase):
    def test_recovered_class_is_unchanged(self):
        def class_ast(filename):
            tree = ast.parse((ROOT / "adm" / filename).read_text())
            return ast.dump(next(node for node in tree.body
                                 if isinstance(node, ast.ClassDef) and node.name == "FIDStatistics"))
        self.assertEqual(class_ast("evaluator.py"), class_ast("fid_statistics.py"))

    def test_known_diagonal_gaussians_and_symmetry(self):
        first = FIDStatistics(np.array([0., 0.]), np.diag([1., 4.]))
        second = FIDStatistics(np.array([1., 2.]), np.diag([9., 16.]))
        self.assertAlmostEqual(first.frechet_distance(first), 0.)
        # Squared mean shift 5 plus squared standard-deviation shifts 4 + 4.
        self.assertAlmostEqual(first.frechet_distance(second), 13.)
        self.assertAlmostEqual(first.frechet_distance(second), second.frechet_distance(first))

    def test_subset_seed_and_without_replacement(self):
        first = subset_indices(100, 20, 9)
        np.testing.assert_array_equal(first, subset_indices(100, 20, 9))
        self.assertFalse(np.array_equal(first, subset_indices(100, 20, 10)))
        self.assertEqual(len(np.unique(first)), 20)
        self.assertTrue(np.all((first >= 0) & (first < 100)))
        with self.assertRaises(ValueError):
            subset_indices(10, 11, 0)

    def test_references_share_each_subset_and_repeat_exactly(self):
        features = np.random.default_rng(4).normal(size=(30, 4))
        stat = statistics(features)
        refs = {"first": (stat, {}), "second": (stat, {})}
        rows, summary = run(features, refs, 12, 3, 10)
        self.assertEqual((rows, summary), run(features, refs, 12, 3, 10))
        self.assertEqual([row["seed"] for row in rows], [10, 11, 12])
        for row in rows:
            self.assertEqual(row["fid"]["first"], row["fid"]["second"])
        self.assertEqual(summary["first"], summary["second"])

    def test_feature_workflow_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            features = directory / "features.npy"
            stats = directory / "stats.npz"
            evaluation = directory / "evaluation.json"
            resampling = directory / "resampling.json"
            np.save(features, np.random.default_rng(7).normal(size=(24, 4)))

            def command(script, *args):
                subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], check=True)

            command("reference_statistics.py", features, stats)
            command("evaluate_references.py", "--features", features,
                    "--reference", f"self={stats}", "--out", evaluation)
            self.assertAlmostEqual(json.loads(evaluation.read_text())["fid"]["self"], 0.)
            command("resample_real.py", "--features", features,
                    "--reference", f"self={stats}", "--num-samples", 12,
                    "--trials", 2, "--out", resampling)
            self.assertEqual(len(json.loads(resampling.read_text())["results"]), 2)

    def test_help_without_site_packages(self):
        for script in ["extract_features.py", "reference_statistics.py",
                       "evaluate_references.py", "resample_real.py"]:
            subprocess.run([sys.executable, "-S", str(ROOT / script), "--help"],
                           check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    unittest.main()
