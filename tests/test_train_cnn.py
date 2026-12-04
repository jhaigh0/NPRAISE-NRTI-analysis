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


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class MixtureDatasetTests(unittest.TestCase):
    """Tests for the training set of single elements and mixtures."""

    @classmethod
    def setUpClass(cls):
        from data_manipulation.synthesize import SyntheticGenerator
        from tests.test_synthesize import _make_dictionary

        cls._tmp = tempfile.TemporaryDirectory()
        path = Path(cls._tmp.name) / "dictionary.npz"
        _make_dictionary(path)
        cls.generator = SyntheticGenerator.from_dictionary(path)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_every_combination_gets_its_spectra(self):
        from train_cnn import build_mixture_dataset

        spectra, targets = build_mixture_dataset(
            self.generator, ["Ag", "Au"], n_samples=6, max_elements=2
        )
        # Ag, Au and Ag+Au, 6 spectra each
        self.assertEqual(spectra.shape[0], 18)
        self.assertEqual(targets.shape, (18, 2))
        self.assertTrue(np.all(np.isin(targets, [0.0, 1.0])))

    def test_only_the_elements_of_a_spectrum_can_be_labelled(self):
        from train_cnn import build_mixture_dataset

        _, targets = build_mixture_dataset(
            self.generator, ["Ag", "Au"], n_samples=6, max_elements=2
        )
        np.testing.assert_array_equal(targets[:6, 1], 0.0)
        np.testing.assert_array_equal(targets[6:12, 0], 0.0)

    def test_most_spectra_of_a_visible_range_are_labelled(self):
        from train_cnn import build_mixture_dataset

        _, targets = build_mixture_dataset(
            self.generator, ["Ag"], n_samples=40, max_elements=1
        )
        # the range starts where Ag is just visible with the most counts,
        # so some thin, low-count spectra are rightly not labelled
        self.assertGreater(targets.mean(), 0.5)
        self.assertLess(targets.mean(), 1.0)

    def test_the_settings_are_checked(self):
        from train_cnn import build_mixture_dataset

        with self.assertRaises(ValueError):
            build_mixture_dataset(self.generator, ["Ag"], max_elements=0)
        with self.assertRaises(ValueError):
            build_mixture_dataset(self.generator, ["Ag"], detect_sigma=0.0)

    def test_an_element_that_cannot_be_seen_raises(self):
        from train_cnn import build_mixture_dataset

        with self.assertRaises(ValueError):
            build_mixture_dataset(self.generator, ["Ag"], detect_sigma=1.0e9)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class MultilabelTests(unittest.TestCase):
    """Tests for the network that says yes or no to each element."""

    def setUp(self):
        torch.manual_seed(0)
        self.classes = ["Ag", "Au", "Cu"]
        self.model = build_model(len(self.classes), 64, pool=8, multilabel=True)

    def test_the_flag_survives_saving(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.pt"
            save_model(self.model, path, self.classes)
            loaded, _ = load_model(path)
        self.assertTrue(loaded.multilabel)

    def test_an_old_checkpoint_is_single_label(self):
        single = build_model(len(self.classes), 64, pool=8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.pt"
            save_model(single, path, self.classes)
            checkpoint = torch.load(path, weights_only=False)
            del checkpoint["multilabel"]
            torch.save(checkpoint, path)
            loaded, _ = load_model(path)
        self.assertFalse(loaded.multilabel)

    def test_the_prediction_lists_every_element_above_the_threshold(self):
        # make the last layer give fixed logits whatever the input
        last = self.model.head[-1]
        with torch.no_grad():
            last.weight.zero_()
            last.bias.copy_(torch.tensor([3.0, -3.0, 3.0]))
        spectra = np.ones((2, 64))
        predictions, probabilities = predict(self.model, spectra, self.classes)
        self.assertEqual(predictions, ["Ag+Cu", "Ag+Cu"])
        self.assertGreater(probabilities.sum(axis=1)[0], 1.5)

        with torch.no_grad():
            last.bias.fill_(-3.0)
        predictions, _ = predict(self.model, spectra, self.classes)
        self.assertEqual(predictions, ["none", "none"])

    def test_training_learns_a_mixture(self):
        # Three made-up elements with dips in different places; a mixture
        # has the dips of both.
        from train_cnn import train

        rng = np.random.default_rng(0)
        n_features = 64
        dips = np.ones((3, n_features))
        for k, centre in enumerate([10, 30, 50]):
            dips[k, centre - 2 : centre + 3] = 0.3

        def make(target, n):
            transmission = np.prod(
                np.where(np.asarray(target)[:, None] > 0, dips, 1.0), axis=0
            )
            return transmission * rng.normal(1.0, 0.02, size=(n, n_features))

        targets = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]]
        spectra = np.vstack([make(t, 40) for t in targets])
        labels = np.repeat(np.asarray(targets, dtype=float), 40, axis=0)
        test = np.vstack([make(t, 1) for t in targets[:3]])
        model, history = train(
            spectra,
            labels,
            test,
            np.asarray(self.classes),
            epochs=15,
            pool=8,
            verbose=False,
            classes=self.classes,
        )
        self.assertEqual(history[-1], 1.0)
        predictions, _ = predict(model, make([1, 0, 1], 3), self.classes)
        self.assertEqual(predictions, ["Ag+Cu"] * 3)

    def test_the_targets_need_their_classes(self):
        from train_cnn import train

        with self.assertRaises(ValueError):
            train(
                np.ones((4, 64)),
                np.ones((4, 3)),
                np.ones((1, 64)),
                np.asarray(["Ag"]),
                epochs=1,
                pool=8,
                verbose=False,
            )


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class ClassifySectionsTests(unittest.TestCase):
    """Tests for classifying the sections of a segmentation."""

    def test_open_beam_is_not_classified(self):
        from classify_sections import classify_sections

        torch.manual_seed(0)
        classes = ["Ag", "Au"]
        model = build_model(len(classes), 64, pool=8)
        rng = np.random.default_rng(0)
        spectra = rng.uniform(0.5, 1.0, size=(3, 64))
        spectra[1, 5] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "regions.npz"
            np.savez(
                path,
                spectra_samples=spectra,
                open_beam=np.array([False, False, True]),
                region_pixels=np.array([100, 50, 20]),
                mixture_of_region=np.array([[0, 0, 0], [0.8, 0, 0.2], [0, 0, 0]]),
            )
            records = classify_sections(path, model, classes)
        self.assertEqual([r["region"] for r in records], [0, 1, 2])
        self.assertIn(records[0]["element"], classes)
        self.assertIn(records[1]["element"], classes)
        self.assertNotIn("element", records[2])
        self.assertTrue(records[2]["open_beam"])
        self.assertEqual(records[1]["mix_of"], {0: 0.8, 2: 0.2})


if __name__ == "__main__":
    unittest.main()
