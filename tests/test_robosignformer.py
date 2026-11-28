import inspect
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pc_webcam_demo import open_video_source, parse_args  # noqa: E402
from robosignformer.pipeline import RoboSignFormerPipeline  # noqa: E402


class TestRoboSignFormerUnit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models_dir = str(REPO_ROOT / "models")
        cls.pipeline = RoboSignFormerPipeline(model_dir=cls.models_dir)

    @classmethod
    def tearDownClass(cls):
        cls.pipeline.close()

    def test_default_confidence_threshold_aligned(self):
        sig = inspect.signature(RoboSignFormerPipeline.__init__)
        self.assertAlmostEqual(sig.parameters["conf_threshold"].default, 0.55)
        demo_args = parse_args([])
        self.assertAlmostEqual(demo_args.conf_threshold, 0.55)

    def test_open_video_source_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            open_video_source("nonexistent_typo_video_12345.mp4")

    def test_mirror_seq80_is_exact_involution_and_preserves_zeros(self):
        rng = np.random.default_rng(42)
        seq = rng.uniform(0.1, 0.9, size=(32, 80, 3)).astype(np.float32)
        # Zero out face on first 10 frames and left hand on all frames
        seq[:10, 8:38, :] = 0.0
        seq[:, 38:59, :] = 0.0

        mir = RoboSignFormerPipeline._mirror_seq80(seq)
        # Left hand was zero -> after mirror, right hand (59:80) must be strictly zero
        self.assertTrue(np.all(mir[:, 59:80, :] == 0.0))
        # Missing face frames must remain strictly zero (not flipped to 1.0)
        self.assertTrue(np.all(mir[:10, 8:38, :] == 0.0))

        mir_back = RoboSignFormerPipeline._mirror_seq80(mir)
        np.testing.assert_allclose(seq, mir_back, atol=1e-6)

    def test_interpolate_group_repairs_short_gaps_only(self):
        seq_g = np.ones((16, 4, 3), dtype=np.float32)
        for t in range(16):
            seq_g[t] *= float(t + 1)
        # Create a 3-frame gap (t=2,3,4 -> repaired) and a 7-frame gap (t=7..13 -> kept zero)
        seq_g[2:5] = 0.0
        seq_g[7:14] = 0.0

        repaired = RoboSignFormerPipeline._interpolate_group(seq_g, max_gap=5, fill_edges=False)
        np.testing.assert_allclose(repaired[3], np.full((4, 3), 4.0, dtype=np.float32), atol=1e-5)
        self.assertTrue(np.all(repaired[7:14] == 0.0))

    def test_onnx_numerical_stability_under_zero_and_face_occluded_inputs(self):
        zero_frames = [np.zeros((80, 3), dtype=np.float32) for _ in range(32)]
        top3_zero = self.pipeline.predict_sequence(zero_frames)
        self.assertEqual(len(top3_zero), 3)
        for _, prob in top3_zero:
            self.assertTrue(np.isfinite(prob))
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)

        rng = np.random.default_rng(7)
        face_zero_frames = []
        for _ in range(32):
            pts = rng.uniform(0.2, 0.8, size=(80, 3)).astype(np.float32)
            pts[8:38, :] = 0.0  # Full facial occlusion (face_ok = 0)
            face_zero_frames.append(pts)
        top3_masked = self.pipeline.predict_sequence(face_zero_frames)
        self.assertTrue(all(np.isfinite(p) for _, p in top3_masked))

    def test_dual_mirror_tta_invariance_and_single_pass_toggle(self):
        rng = np.random.default_rng(99)
        seq = rng.uniform(0.2, 0.8, size=(32, 80, 3)).astype(np.float32)
        seq[:, 38:59, :] = 0.0  # One-handed right-hand sign
        mir = RoboSignFormerPipeline._mirror_seq80(seq)

        self.pipeline.mirror_tta = True
        pred_orig = self.pipeline.predict_sequence(list(seq))[0]
        pred_mir = self.pipeline.predict_sequence(list(mir))[0]
        self.assertEqual(pred_orig[0], pred_mir[0])
        self.assertAlmostEqual(pred_orig[1], pred_mir[1], places=5)

        self.pipeline.mirror_tta = False
        pred_single = self.pipeline.predict_sequence(list(seq))
        self.assertEqual(len(pred_single), 3)
        self.pipeline.mirror_tta = True


if __name__ == "__main__":
    unittest.main()
