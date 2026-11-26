"""Tests for saving and loading the trained network.

These tests need PyTorch, which lives in the ``ml`` pixi environment
rather than the default one. They are skipped when it is not installed,
so that the default environment can still run the whole suite.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch

    from train_cnn import build_model, load_model, predict, save_model

    HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on the environment
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class CheckpointTests(unittest.TestCase):
    """Tests for the checkpoint file of the network."""

    def setUp(self):
        torch.manual_seed(0)
        self.classes = ["Ag", "Au", "Cu"]
        self.n_features = 64
        self.pool = 8
        self.model = build_model(len(self.classes), self.n_features, pool=self.pool)
        self.model.set_normalisation(
            torch.rand(self.n_features), torch.rand(self.n_features) + 0.5
        )

    def test_the_file_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "cnn.pt"
            written = save_model(self.model, path, self.classes)
            self.assertTrue(written.is_file())
            self.assertGreater(written.stat().st_size, 0)

    def test_the_classes_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.pt"
            save_model(self.model, path, self.classes)
            _, classes = load_model(path)
            self.assertEqual(classes, self.classes)

    def test_the_predictions_are_the_same_after_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.pt"
            save_model(self.model, path, self.classes)
            loaded, classes = load_model(path)

            rng = np.random.default_rng(0)
            spectra = rng.uniform(0.5, 1.5, size=(4, self.n_features))
            first, first_probabilities = predict(self.model, spectra, self.classes)
            second, second_probabilities = predict(loaded, spectra, classes)

            self.assertEqual(first, second)
            np.testing.assert_allclose(
                first_probabilities, second_probabilities, atol=1.0e-6
            )

    def test_the_normalisation_survives(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.pt"
            save_model(self.model, path, self.classes)
            loaded, _ = load_model(path)
            self.assertTrue(torch.allclose(self.model.mean, loaded.mean))
            self.assertTrue(torch.allclose(self.model.scale, loaded.scale))

    def test_the_metadata_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.pt"
            save_model(self.model, path, self.classes, metadata={"accuracy": 0.95})
            checkpoint = torch.load(path, weights_only=False)
            self.assertEqual(checkpoint["metadata"]["accuracy"], 0.95)

    def test_the_pool_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.pt"
            save_model(self.model, path, self.classes)
            checkpoint = torch.load(path, weights_only=False)
            self.assertEqual(checkpoint["pool"], self.pool)

    def test_the_probabilities_sum_to_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.pt"
            save_model(self.model, path, self.classes)
            loaded, classes = load_model(path)
            rng = np.random.default_rng(1)
            spectra = rng.uniform(0.5, 1.5, size=(3, self.n_features))
            _, probabilities = predict(loaded, spectra, classes)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1.0e-5)


if __name__ == "__main__":
    unittest.main()
