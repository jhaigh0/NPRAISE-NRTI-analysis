"""Tests for saving and loading the trained network.

These tests need PyTorch, which lives in the ``ml`` pixi environment
rather than the default one. They are skipped when it is not installed,
so that the default environment can still run the whole suite.
"""

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import torch

    from nrti_analysis.analysis.cnn import build_model, load_model, predict, save_model

    HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on the environment
    HAS_TORCH = False


def _header(path):
    """The header save_model writes into a .safetensors file."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        return json.loads(handle.metadata()["nrti_analysis"])


def _legacy(model, path, classes, drop=()):
    """Save a network as the PyTorch checkpoints written before safetensors."""
    checkpoint = {
        "classes": list(classes),
        "pool": int(model.pool.output_size),
        "n_features": int(model.mean.shape[-1]),
        "multilabel": bool(model.multilabel),
        "features": model.feature_kind,
        "metadata": {"accuracy": 0.9},
        "state_dict": model.state_dict(),
    }
    for key in drop:
        del checkpoint[key]
    torch.save(checkpoint, path)
    return path


class _Payload:
    """An object a pickle would rebuild (and could run code to do so)."""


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
            path = Path(tmp) / "nested" / "cnn.safetensors"
            written = save_model(self.model, path, self.classes)
            self.assertTrue(written.is_file())
            self.assertGreater(written.stat().st_size, 0)

    def test_the_classes_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.safetensors"
            save_model(self.model, path, self.classes)
            _, classes = load_model(path)
            self.assertEqual(classes, self.classes)

    def test_the_predictions_are_the_same_after_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.safetensors"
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
            path = Path(tmp) / "cnn.safetensors"
            save_model(self.model, path, self.classes)
            loaded, _ = load_model(path)
            self.assertTrue(torch.allclose(self.model.mean, loaded.mean))
            self.assertTrue(torch.allclose(self.model.scale, loaded.scale))

    def test_the_metadata_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.safetensors"
            save_model(self.model, path, self.classes, metadata={"accuracy": 0.95})
            self.assertEqual(_header(path)["metadata"]["accuracy"], 0.95)

    def test_the_instrument_is_kept(self):
        from nrti_analysis.analysis.cnn import instrument_warning

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.safetensors"
            save_model(self.model, path, self.classes)
            default, _ = load_model(path)
            save_model(self.model, path, self.classes, instrument="other")
            other, _ = load_model(path)
        self.assertEqual(default.instrument, "ngem")
        self.assertEqual(other.instrument, "other")
        self.assertIsNone(instrument_warning(default, "ngem"))
        self.assertIsNone(instrument_warning(default, None))
        self.assertIn("other", instrument_warning(other, "ngem"))

    def test_the_pool_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.safetensors"
            save_model(self.model, path, self.classes)
            self.assertEqual(_header(path)["pool"], self.pool)
            loaded, _ = load_model(path)
        self.assertEqual(loaded.pool.output_size, self.pool)

    def test_the_thresholds_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.safetensors"
            save_model(self.model, path, self.classes)
            plain, _ = load_model(path)
            save_model(self.model, path, self.classes, thresholds=[0.2, 0.5, 0.7])
            loaded, _ = load_model(path)
            with self.assertRaises(ValueError):
                save_model(self.model, path, self.classes, thresholds=[0.2, 0.5])
        self.assertIsNone(plain.thresholds)
        np.testing.assert_allclose(loaded.thresholds, [0.2, 0.5, 0.7])

    def test_a_file_from_a_newer_version_is_refused(self):
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.safetensors"
            save_model(self.model, path, self.classes)
            header = _header(path)
            header["format"] = 99
            save_file(
                load_file(str(path)), str(path), {"nrti_analysis": json.dumps(header)}
            )
            with self.assertRaises(ValueError):
                load_model(path)

    def test_an_old_checkpoint_gives_the_same_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, classes = load_model(
                _legacy(self.model, Path(tmp) / "cnn.pt", self.classes)
            )
        spectra = np.random.default_rng(0).uniform(0.5, 1.5, size=(4, self.n_features))
        np.testing.assert_allclose(
            predict(old, spectra, classes)[1],
            predict(self.model, spectra, self.classes)[1],
            atol=1.0e-6,
        )

    def test_a_shipped_network_is_loaded_by_name(self):
        from nrti_analysis.analysis import cnn

        with tempfile.TemporaryDirectory() as tmp:
            save_model(self.model, Path(tmp) / "default.safetensors", self.classes)
            with mock.patch.object(cnn, "MODELS_DIR", Path(tmp)):
                self.assertEqual(cnn.bundled_models(), ["default"])
                _, classes = load_model("default")
                with self.assertRaises(FileNotFoundError):
                    load_model("other")
        self.assertEqual(classes, self.classes)

    def test_the_default_is_the_network_shipped_for_the_instrument(self):
        from nrti_analysis.analysis import cnn

        with tempfile.TemporaryDirectory() as tmp:
            save_model(self.model, Path(tmp) / "default.safetensors", self.classes)
            other = list(reversed(self.classes))
            save_model(self.model, Path(tmp) / "lumacam.safetensors", other)
            with mock.patch.object(cnn, "MODELS_DIR", Path(tmp)):
                self.assertEqual(load_model("default", "lumacam")[1], other)
                self.assertEqual(load_model("default", "ngem")[1], self.classes)
                self.assertEqual(load_model("default")[1], self.classes)

    def test_a_missing_file_is_named_in_the_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "missing.safetensors"):
            load_model("missing.safetensors")

    def test_an_old_checkpoint_with_code_in_it_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _legacy(self.model, Path(tmp) / "cnn.pt", self.classes)
            checkpoint = torch.load(path, weights_only=True)
            checkpoint["metadata"]["payload"] = _Payload()
            torch.save(checkpoint, path)
            with self.assertRaises(pickle.UnpicklingError):
                load_model(path)

    def test_the_probabilities_sum_to_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.safetensors"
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
        from nrti_analysis.analysis.synthesize import SyntheticGenerator
        from tests.test_synthesize import _make_dictionary

        cls._tmp = tempfile.TemporaryDirectory()
        path = Path(cls._tmp.name) / "dictionary.npz"
        _make_dictionary(path)
        cls.generator = SyntheticGenerator.from_dictionary(path)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_the_templates_hold_each_element_s_dips(self):
        from nrti_analysis.analysis.training import element_templates

        templates = element_templates(self.generator, ["Ag", "Au"])
        self.assertEqual(templates.shape, (2, 2, self.generator.centres.size))
        for symbol, element in zip(["Ag", "Au"], templates):
            thick = self.generator.transmission([symbol], [1.0e-2])
            # the template peaks where the element's transmission dips
            self.assertEqual(np.argmax(element[1]), np.argmin(thick))
            # a thicker sample has deeper dips
            self.assertGreater(element[1].max(), element[0].max())

    def test_every_combination_gets_its_spectra(self):
        from nrti_analysis.analysis.training import build_mixture_dataset

        spectra, targets = build_mixture_dataset(
            self.generator, ["Ag", "Au"], n_samples=6, max_elements=2
        )
        # Ag, Au and Ag+Au, 6 spectra each
        self.assertEqual(spectra.shape[0], 18)
        self.assertEqual(targets.shape, (18, 2))
        self.assertTrue(np.all(np.isin(targets, [0.0, 1.0])))

    def test_only_the_elements_of_a_spectrum_can_be_labelled(self):
        from nrti_analysis.analysis.training import build_mixture_dataset

        _, targets = build_mixture_dataset(
            self.generator, ["Ag", "Au"], n_samples=6, max_elements=2
        )
        np.testing.assert_array_equal(targets[:6, 1], 0.0)
        np.testing.assert_array_equal(targets[6:12, 0], 0.0)

    def test_most_spectra_of_a_visible_range_are_labelled(self):
        from nrti_analysis.analysis.training import build_mixture_dataset

        _, targets = build_mixture_dataset(
            self.generator, ["Ag"], n_samples=40, max_elements=1
        )
        # the range starts where Ag is just visible with the most counts,
        # so some thin, low-count spectra are rightly not labelled
        self.assertGreater(targets.mean(), 0.5)
        self.assertLess(targets.mean(), 1.0)

    def test_the_settings_are_checked(self):
        from nrti_analysis.analysis.training import build_mixture_dataset

        with self.assertRaises(ValueError):
            build_mixture_dataset(self.generator, ["Ag"], max_elements=0)
        with self.assertRaises(ValueError):
            build_mixture_dataset(self.generator, ["Ag"], detect_sigma=0.0)

    def test_an_element_that_cannot_be_seen_raises(self):
        from nrti_analysis.analysis.training import build_mixture_dataset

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
            path = Path(tmp) / "cnn.safetensors"
            save_model(self.model, path, self.classes)
            loaded, _ = load_model(path)
        self.assertTrue(loaded.multilabel)

    def test_an_old_checkpoint_is_single_label(self):
        single = build_model(len(self.classes), 64, pool=8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.pt"
            _legacy(single, path, self.classes, drop=("multilabel",))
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

    def test_each_element_can_have_its_own_threshold(self):
        last = self.model.head[-1]
        with torch.no_grad():
            last.weight.zero_()
            last.bias.zero_()  # every probability is 0.5
        spectra = np.ones((1, 64))
        predictions, _ = predict(
            self.model, spectra, self.classes, threshold=[0.4, 0.6, 0.4]
        )
        self.assertEqual(predictions, ["Ag+Cu"])

    def test_training_learns_a_mixture(self):
        # Three made-up elements with dips in different places; a mixture
        # has the dips of both.
        from nrti_analysis.analysis.training import train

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
        from nrti_analysis.analysis.training import train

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
class EnsembleTests(unittest.TestCase):
    """Tests for averaging several networks."""

    def setUp(self):
        from nrti_analysis.analysis.cnn import Ensemble

        self.classes = ["Ag", "Au", "Cu"]
        self.members = []
        for seed in range(3):
            torch.manual_seed(seed)
            member = build_model(3, 64, pool=8, multilabel=True)
            member.set_normalisation(torch.rand(64), torch.rand(64) + 0.5)
            self.members.append(member)
        self.ensemble = Ensemble(self.members)
        self.spectra = np.random.default_rng(0).uniform(0.5, 1.0, size=(4, 64))

    def test_the_probabilities_are_the_mean_of_the_members(self):
        from nrti_analysis.analysis.cnn import member_probabilities

        each = member_probabilities(self.ensemble, self.spectra)
        self.assertEqual(each.shape, (3, 4, 3))
        _, mean = predict(self.ensemble, self.spectra, self.classes)
        np.testing.assert_allclose(mean, each.mean(axis=0), atol=1.0e-7)
        for member, probabilities in zip(self.members, each):
            _, alone = predict(member, self.spectra, self.classes)
            np.testing.assert_allclose(probabilities, alone, atol=1.0e-7)

    def test_the_ensemble_survives_saving(self):
        from nrti_analysis.analysis.cnn import Ensemble

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ensemble.safetensors"
            save_model(self.ensemble, path, self.classes)
            loaded, classes = load_model(path)
        self.assertIsInstance(loaded, Ensemble)
        self.assertEqual(len(loaded.members), 3)
        self.assertTrue(loaded.multilabel)
        self.assertEqual(classes, self.classes)
        _, before = predict(self.ensemble, self.spectra, self.classes)
        _, after = predict(loaded, self.spectra, classes)
        np.testing.assert_allclose(before, after, atol=1.0e-6)

    def test_a_single_network_has_no_spread(self):
        from nrti_analysis.analysis.cnn import member_probabilities

        each = member_probabilities(self.members[0], self.spectra)
        self.assertEqual(each.shape, (1, 4, 3))

    def test_the_members_must_match(self):
        from nrti_analysis.analysis.cnn import Ensemble

        with self.assertRaises(ValueError):
            Ensemble([])
        with self.assertRaises(ValueError):
            Ensemble([self.members[0], build_model(3, 64, pool=8)])


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class FeatureTests(unittest.TestCase):
    """Tests for what the network reads."""

    def test_the_depth_of_a_mixture_is_the_sum_of_its_parts(self):
        from nrti_analysis.analysis.cnn import _features

        rng = np.random.default_rng(0)
        a = np.exp(-rng.uniform(0.0, 1.0, 50))
        b = np.exp(-rng.uniform(0.0, 1.0, 50))
        depth = _features(np.vstack([a, b, 0.7 * a * b]), "depth")
        mixture = depth[2] - depth[0] - depth[1]
        # equal up to a constant, which is the level of each spectrum
        np.testing.assert_allclose(mixture, mixture[0], atol=1.0e-10)

    def test_a_black_bin_is_clipped(self):
        from nrti_analysis.analysis.cnn import _features

        spectra = np.array([[1.0, 1.0, 0.0, 1.0, 1.0]])
        self.assertTrue(np.all(np.isfinite(_features(spectra, "depth"))))

    def test_an_unknown_kind_raises(self):
        from nrti_analysis.analysis.cnn import _features

        with self.assertRaises(ValueError):
            _features(np.ones((1, 4)), "cross-section")
        with self.assertRaises(ValueError):
            build_model(2, 64, pool=8, features="cross-section")

    def test_the_kind_survives_saving_and_is_used(self):
        from nrti_analysis.analysis.cnn import _features

        model = build_model(2, 64, pool=8, features="depth")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.safetensors"
            save_model(model, path, ["Ag", "Au"])
            loaded, _ = load_model(path)
            legacy = _legacy(
                model, Path(tmp) / "old.pt", ["Ag", "Au"], drop=("features",)
            )
            old, _ = load_model(legacy)
        self.assertEqual(loaded.feature_kind, "depth")
        self.assertEqual(old.feature_kind, "ratio")

        spectra = np.random.default_rng(0).uniform(0.5, 1.0, size=(3, 64))
        _, p = predict(loaded, spectra, ["Ag", "Au"])
        with torch.no_grad():
            logits = loaded(
                torch.tensor(_features(spectra, "depth"), dtype=torch.float32)
            )
        np.testing.assert_allclose(p, torch.softmax(logits, dim=1).numpy(), atol=1.0e-6)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class ClassifySectionsTests(unittest.TestCase):
    """Tests for classifying the sections of a segmentation."""

    def test_open_beam_is_not_classified(self):
        from nrti_analysis.analysis.classify_sections import classify_sections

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
        self.assertIn(records[0]["cnn"]["element"], classes)
        self.assertIn(records[1]["cnn"]["element"], classes)
        self.assertNotIn("cnn", records[2])
        self.assertTrue(records[2]["open_beam"])
        self.assertEqual(records[1]["mix_of"], {0: 0.8, 2: 0.2})

    def test_the_thresholds_saved_with_the_network_are_used(self):
        from nrti_analysis.analysis.classify_sections import classify_sections

        torch.manual_seed(0)
        classes = ["Ag", "Au"]
        model = build_model(len(classes), 64, pool=8, multilabel=True)
        spectra = np.random.default_rng(0).uniform(0.5, 1.0, size=(2, 64))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "regions.npz"
            np.savez(
                path,
                spectra_samples=spectra,
                open_beam=np.array([False, False]),
                region_pixels=np.array([100, 50]),
            )
            saved = save_model(
                model, Path(tmp) / "cnn.safetensors", classes, thresholds=[1.0, 1.0]
            )
            loaded, _ = load_model(saved)
            strict = classify_sections(path, loaded, classes)
            given = classify_sections(path, loaded, classes, threshold=0.0)
        # nothing passes the saved thresholds of 1, everything passes 0
        self.assertEqual([r["cnn"]["element"] for r in strict], ["none", "none"])
        self.assertEqual([r["cnn"]["element"] for r in given], ["Ag+Au", "Ag+Au"])

    def test_tested_elements_are_reported_whatever_their_probability(self):
        from nrti_analysis.analysis.classify_sections import (
            classify_sections,
            describe_record,
        )

        torch.manual_seed(0)
        classes = ["Ag", "Au", "Cu", "Zn"]
        model = build_model(len(classes), 64, pool=8, multilabel=True)
        spectra = np.random.default_rng(0).uniform(0.5, 1.0, size=(1, 64))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "regions.npz"
            np.savez(
                path,
                spectra_samples=spectra,
                open_beam=np.array([False]),
                region_pixels=np.array([100]),
            )
            record = classify_sections(
                path,
                model,
                classes,
                top=1,
                threshold=[0.5, 0.5, 1.0, 0.0],
                test=["Cu", "Zn"],
            )[0]
            with self.assertRaisesRegex(ValueError, "does not know Fe"):
                classify_sections(path, model, classes, test=["Fe"])
        tested = record["cnn"]["tested"]
        self.assertEqual(list(tested), ["Cu", "Zn"])
        self.assertFalse(tested["Cu"]["seen"])
        self.assertTrue(tested["Zn"]["seen"])
        self.assertEqual(tested["Cu"]["threshold"], 1.0)
        line = describe_record(record)[1]
        self.assertIn("tested Cu", line)
        self.assertIn("(not seen)", line)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class CalibrationTests(unittest.TestCase):
    """Tests for the per-element thresholds."""

    def test_the_threshold_gives_the_false_positive_rate(self):
        from nrti_analysis.analysis.training import calibrate_thresholds

        rng = np.random.default_rng(0)
        targets = (rng.random((2000, 2)) < 0.3).astype(float)
        # element 0 stays low when absent, element 1 does not
        probabilities = np.where(targets == 1, 0.9, rng.random((2000, 2)) * [0.2, 0.8])
        thresholds = calibrate_thresholds(probabilities, targets, 0.05)
        for column in range(2):
            absent = probabilities[targets[:, column] == 0, column]
            self.assertAlmostEqual(
                float(np.mean(absent > thresholds[column])), 0.05, delta=0.01
            )
        self.assertLess(thresholds[0], thresholds[1])

    def test_the_present_spectra_do_not_count(self):
        from nrti_analysis.analysis.training import calibrate_thresholds

        probabilities = np.array([[0.1], [0.2], [0.99]])
        targets = np.array([[0], [0], [1]])
        self.assertLessEqual(calibrate_thresholds(probabilities, targets, 0.5)[0], 0.2)

    def test_the_inputs_are_checked(self):
        from nrti_analysis.analysis.training import calibrate_thresholds

        with self.assertRaises(ValueError):
            calibrate_thresholds(np.zeros((3, 2)), np.zeros((3, 1)))
        with self.assertRaises(ValueError):
            calibrate_thresholds(np.zeros((3, 1)), np.zeros((3, 1)), 0.0)
        with self.assertRaises(ValueError):
            calibrate_thresholds(np.zeros((3, 1)), np.ones((3, 1)))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class BinningTests(unittest.TestCase):
    """Tests that a network is only used on the binning it was trained on."""

    def setUp(self):
        torch.manual_seed(0)
        self.classes = ["Ag", "Au"]
        self.model = build_model(len(self.classes), 64, pool=8, multilabel=True)
        self.edges = np.logspace(3.0, 5.7, 65)

    def _saved(self, tmp, **kwargs):
        path = save_model(
            self.model, Path(tmp) / "cnn.safetensors", self.classes, **kwargs
        )
        return load_model(path)[0]

    def test_the_bins_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            loaded = self._saved(tmp, x_bins=self.edges)
        np.testing.assert_allclose(loaded.x_bins, self.edges)

    def test_a_network_saved_without_bins_has_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(self._saved(tmp).x_bins)

    def test_the_same_bins_are_accepted(self):
        from nrti_analysis.analysis.cnn import binning_error

        with tempfile.TemporaryDirectory() as tmp:
            loaded = self._saved(tmp, x_bins=self.edges)
        self.assertIsNone(binning_error(loaded, self.edges, 64))
        self.assertIsNone(binning_error(loaded, None, 64))

    def test_other_bins_are_refused(self):
        from nrti_analysis.analysis.cnn import binning_error

        with tempfile.TemporaryDirectory() as tmp:
            loaded = self._saved(tmp, x_bins=self.edges)
        self.assertIn("64 bins", binning_error(loaded, np.logspace(3, 5.7, 101), 100))
        self.assertIn("other energies", binning_error(loaded, self.edges * 1.01, 64))

    def test_sections_of_another_binning_are_not_classified(self):
        from nrti_analysis.analysis.classify_sections import classify_sections

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "regions.npz"
            np.savez(
                path,
                spectra_samples=np.ones((1, 100)),
                open_beam=np.array([False]),
                region_pixels=np.array([10]),
            )
            with self.assertRaisesRegex(ValueError, "64 bins"):
                classify_sections(path, self.model, self.classes)

    def _classify_on(self, model, edges):
        """The CNN's probabilities for a smooth spectrum binned on ``edges``."""
        from nrti_analysis.analysis.classify_sections import classify_sections

        log_e = 0.5 * np.log(edges[1:] * edges[:-1])
        spectrum = 0.8 + 0.1 * np.sin(2.0 * log_e)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "regions.npz"
            np.savez(
                path,
                spectra_samples=spectrum[None, :],
                open_beam=np.array([False]),
                region_pixels=np.array([10]),
                x_bins=edges,
            )
            records = classify_sections(path, model, self.classes, layers=False)
        return records[0]["cnn"]["probabilities"]

    def test_a_wider_run_of_the_same_step_is_cut_to_the_networks_bins(self):
        with tempfile.TemporaryDirectory() as tmp:
            loaded = self._saved(tmp, x_bins=self.edges)
        step = np.log(self.edges[1] / self.edges[0])
        wide = self.edges[0] * np.exp(step * np.arange(-10, 75))
        narrow = self._classify_on(loaded, self.edges)
        widened = self._classify_on(loaded, wide)
        for name in self.classes:
            self.assertAlmostEqual(widened[name], narrow[name], delta=0.01)

    def test_a_wider_run_of_another_step_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            loaded = self._saved(tmp, x_bins=self.edges)
        with self.assertRaisesRegex(ValueError, "bins"):
            self._classify_on(loaded, np.logspace(2.9, 5.8, 101))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TrainNetworkTests(unittest.TestCase):
    """Tests for training a network on a run's own bins."""

    @classmethod
    def setUpClass(cls):
        from nrti_analysis.analysis.training import train_network

        cls.edges = np.logspace(3.0, 5.7, 65)
        cls.network = train_network(
            cls.edges,
            ["Au", "Ag"],
            flux=np.full(64, 1000.0),
            per_element=4,
            ensemble=2,
            epochs=2,
            pool=8,
            false_positive_rate=0.1,
            verbose=False,
        )

    def test_the_classes_are_the_elements_in_order(self):
        self.assertEqual(self.network.classes, ["Ag", "Au"])

    def test_it_is_an_ensemble_with_thresholds(self):
        from nrti_analysis.analysis.cnn import Ensemble

        self.assertIsInstance(self.network.model, Ensemble)
        self.assertEqual(self.network.thresholds.shape, (2,))

    def test_the_network_survives_saving(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.network.save(Path(tmp) / "cnn.safetensors")
            loaded, classes = load_model(path)
            header = _header(path)
        self.assertEqual(classes, ["Ag", "Au"])
        np.testing.assert_allclose(loaded.x_bins, self.edges)
        np.testing.assert_allclose(loaded.thresholds, self.network.thresholds)
        self.assertEqual(loaded.instrument, self.network.instrument)
        self.assertEqual(header["metadata"]["elements"], ["Ag", "Au"])
        self.assertTrue(header["metadata"]["augment"])

    def test_the_settings_are_checked(self):
        from nrti_analysis.analysis.training import train_network

        with self.assertRaises(ValueError):
            train_network(self.edges, ["Ag"], ensemble=0)
        with self.assertRaises(ValueError):
            train_network(self.edges, [])

    def test_it_has_the_template_layout_with_its_templates(self):
        member = self.network.model.members[0]
        self.assertEqual(member.layout, "template")
        weights = member.weights.numpy()
        self.assertEqual(weights.shape, (2, 2, 32))
        np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=1.0e-5)

    def test_the_templates_survive_saving(self):
        spectra = np.random.default_rng(0).uniform(0.5, 1.0, size=(4, 64))
        _, before = predict(self.network.model, spectra, self.network.classes)
        with tempfile.TemporaryDirectory() as tmp:
            path = self.network.save(Path(tmp) / "cnn.safetensors")
            loaded, _ = load_model(path)
            header = _header(path)
        _, after = predict(loaded, spectra, self.network.classes)
        self.assertEqual(header["layout"], "template")
        self.assertEqual(header["template_kinds"], 2)
        np.testing.assert_allclose(after, before, atol=1.0e-6)

    def test_the_template_layout_needs_templates_of_the_right_shape(self):
        from nrti_analysis.analysis.training import train

        with self.assertRaisesRegex(ValueError, "templates"):
            build_model(2, 64, layout="template", templates=np.ones((3, 2, 64)))
        with self.assertRaisesRegex(ValueError, "templates"):
            train(
                np.ones((4, 64)),
                np.zeros((4, 2)),
                classes=["Ag", "Au"],
                layout="template",
                verbose=False,
            )

    def test_training_without_a_test_set_gives_the_loss(self):
        from nrti_analysis.analysis.training import train

        rng = np.random.default_rng(0)
        spectra = rng.uniform(0.5, 1.0, size=(20, 64))
        targets = (rng.random((20, 2)) < 0.5).astype(float)
        _, history = train(
            spectra, targets, epochs=3, pool=8, classes=["Ag", "Au"], verbose=False
        )
        self.assertEqual(len(history), 3)
        self.assertTrue(all(loss > 0 for loss in history))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TrainCommandTests(unittest.TestCase):
    """Tests for nrti-train-cnn."""

    def test_a_network_is_written_for_the_segmentation(self):
        from nrti_analysis.analysis.training import main

        edges = np.logspace(3.0, 5.7, 65)
        with tempfile.TemporaryDirectory() as tmp:
            segmentation = Path(tmp) / "regions.npz"
            np.savez(
                segmentation,
                spectra_samples=np.ones((1, 64)),
                open_beam=np.array([False]),
                region_pixels=np.array([10]),
                empty_counts=np.full((1, 64), 1000.0),
                x_bins=edges,
                instrument=np.array("ngem"),
            )
            output = Path(tmp) / "cnn.safetensors"
            with mock.patch("sys.stdout"):
                code = main(
                    [
                        "--segmentation", str(segmentation),
                        "--elements", "Au",
                        "--output", str(output),
                        "--per-element", "4",
                        "--ensemble", "1",
                        "--epochs", "1",
                    ]
                )  # fmt: skip
            self.assertEqual(code, 0)
            loaded, classes = load_model(output)
        self.assertEqual(classes, ["Au"])
        self.assertEqual(loaded.instrument, "ngem")
        np.testing.assert_allclose(loaded.x_bins, edges)

    def test_a_segmentation_without_bins_is_refused(self):
        from nrti_analysis.analysis.training import main

        with tempfile.TemporaryDirectory() as tmp:
            segmentation = Path(tmp) / "regions.npz"
            np.savez(
                segmentation,
                spectra_samples=np.ones((1, 64)),
                open_beam=np.array([False]),
                region_pixels=np.array([10]),
            )
            with mock.patch("sys.stderr"):
                code = main(
                    [
                        "--segmentation", str(segmentation),
                        "--elements", "Au",
                        "--output", str(Path(tmp) / "cnn.safetensors"),
                    ]
                )  # fmt: skip
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
