import importlib.util
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "analysis/sampling/aggregate_sampling.py"
spec = importlib.util.spec_from_file_location("aggregate_sampling", SOURCE)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class SamplingAggregationTests(unittest.TestCase):
    def test_subset_estimator_matches_enumeration_including_ties(self):
        for values in ([0., 0., 1., 1.], [.1, .4, .4, .9]):
            values = np.array(values)
            actual = np.sort(values) @ analysis.expected_max_weights(len(values))
            expected = [np.mean([max(s) for s in itertools.combinations(values, k)])
                        for k in range(1, len(values) + 1)]
            np.testing.assert_allclose(actual, expected)

    def test_fresh_run_does_not_require_historical_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "n64"
            original.mkdir()
            (original / "scores_shard0of4.json").write_text(json.dumps({"0": [.2]}))
            self.assertEqual(analysis.audit_optional_duplicate(original, root / "n256"), [])

    def test_existing_alias_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, duplicate = root / "n64", root / "n256"
            original.mkdir()
            duplicate.mkdir()
            name = "scores_shard0of4.json"
            (original / name).write_text('{"0": [0.2]}')
            (duplicate / name).write_text('{"0": [0.2]}')
            result = analysis.audit_optional_duplicate(original, duplicate)
            self.assertEqual(len(result), 1)
            self.assertTrue(result[0]["identical"])
            (duplicate / name).write_text('{"0": [0.3]}')
            with self.assertRaises(AssertionError):
                analysis.audit_optional_duplicate(original, duplicate)


if __name__ == "__main__":
    unittest.main()
