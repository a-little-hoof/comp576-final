"""CPU tests for resume/completeness behavior; no model downloads or inference."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def load_script(filename):
    spec = importlib.util.spec_from_file_location(filename[:-3], ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = load_script("sd35m_geneval2_bestofn_generate.py")
scorer = load_script("sd35m_geneval2_bestofn_eval.py")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.pdir = self.root / "0000"
        self.pdir.mkdir()
        self.args = SimpleNamespace(image_root=str(self.root), shard_id=0, num_shards=1)
        self.benchmark = [{"prompt": "a red square", "vqa_list": [["Is the square red?", "Yes"]]}]

    def tearDown(self):
        self.temp.cleanup()

    def image(self, i):
        Image.new("RGB", (2, 2), "red").save(self.pdir / f"sample_{i:04d}.png")

    def resume(self, gms, atoms):
        record = {"pid": "0", "sample_gms": gms, "sample_atoms": atoms}
        (self.root / "resume_shard0of1.jsonl").write_text(json.dumps(record) + "\n")

    def test_help_without_third_party_packages(self):
        for filename in ["sd35m_geneval2_bestofn_generate.py", "sd35m_geneval2_bestofn_eval.py"]:
            result = subprocess.run([sys.executable, "-S", str(ROOT / "scripts" / filename), "--help"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--benchmark_data", result.stdout)

    def test_missing_image_fails_before_model_loading(self):
        self.image(0)
        with patch.object(scorer, "load_vqa_model") as load:
            with self.assertRaisesRegex(ValueError, "sample_0001.png"):
                scorer.score_shard(self.args, [1, 2], 2, self.benchmark)
        load.assert_not_called()
        self.assertFalse((self.root / "resume_shard0of1.jsonl").exists())

    def test_corrupt_existing_image_is_not_skipped(self):
        self.image(0)
        (self.pdir / "sample_0001.png").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Invalid existing image"):
            generator.pending_samples(self.pdir, 2)
        with self.assertRaisesRegex(ValueError, "Missing or invalid image"):
            scorer.validate_image_pool(self.root, [0], 2)

    def test_generation_retains_valid_images_and_lists_missing_samples(self):
        self.image(1)
        self.assertEqual(generator.pending_samples(self.pdir, 3), [0, 2])

    def test_short_resume_record_is_rescored_to_full_requested_pool(self):
        self.image(0)
        self.image(1)
        self.resume([0.1], [[0.1]])
        with patch.object(scorer, "load_vqa_model", return_value=(object(), object())), \
             patch.object(scorer, "soft_tifa_score_list", side_effect=[[0.25], [1.0]]) as score:
            scorer.score_shard(self.args, [1, 2], 2, self.benchmark)
        self.assertEqual(score.call_count, 2)
        scores = json.loads((self.root / "scores_shard0of1.json").read_text())
        self.assertEqual(scores, {"0": [0.25, 1.0]})
        atoms = json.loads((self.root / "atoms_shard0of1.json").read_text())
        self.assertEqual(atoms, {"0": [[0.25], [1.0]]})

    def test_complete_resume_does_not_load_model(self):
        self.image(0)
        self.image(1)
        self.resume([0.25, 1.0], [[0.25], [1.0]])
        with patch.object(scorer, "load_vqa_model") as load:
            scorer.score_shard(self.args, [1, 2], 2, self.benchmark)
        load.assert_not_called()
        self.assertEqual(json.loads((self.root / "scores_shard0of1.json").read_text()),
                         {"0": [0.25, 1.0]})

    def test_invalid_atomic_record_cannot_enter_cache(self):
        self.image(0)
        with patch.object(scorer, "load_vqa_model", return_value=(object(), object())), \
             patch.object(scorer, "soft_tifa_score_list", return_value=[]):
            with self.assertRaisesRegex(ValueError, "Invalid or incomplete score record"):
                scorer.score_shard(self.args, [1], 1, self.benchmark)
        self.assertFalse((self.root / "resume_shard0of1.jsonl").exists())
        self.assertFalse((self.root / "scores_shard0of1.json").exists())

    def test_legacy_prefix_aggregation_fails_with_report_instruction(self):
        result = subprocess.run([sys.executable, "-S", str(ROOT / "scripts/sd35m_geneval2_bestofn_eval.py"),
                                 "--benchmark_data", "unused", "--image_root", "unused", "--aggregate_only"],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("analysis/sampling/aggregate_sampling.py", result.stderr)


if __name__ == "__main__":
    unittest.main()
