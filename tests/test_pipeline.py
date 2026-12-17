"""Tests for running the whole analysis from a script with NRTIAnalysis."""

import json
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import numpy as np

from nrti_analysis import AnalysisResult, NRTIAnalysis
from nrti_analysis.analysis.candidates import candidates_for
from nrti_analysis.analysis.element_search import SearchResult
from nrti_analysis.analysis.segmentation import (
    SegmentationConfig,
    load_sections,
)
from nrti_analysis.instrument import NGEM
from tests.test_segmentation import MATERIAL_A, MATERIAL_B, N_BINS, _scene

# energy edges in meV, so that the bins run from 1 to 500 eV like the real grid
X_BINS = np.geomspace(1000.0, 500000.0, N_BINS + 1)

# made-up ENDF templates on the scene's bins: A's and B's dips at a few depths
TEMPLATES = {
    f"{name}@{k:g}": transmission**k
    for name, transmission in (("Aa", MATERIAL_A / 0.95), ("Bb", MATERIAL_B / 0.93))
    for k in (0.3, 1.0, 3.0)
}


def _fake_templates(dictionary, candidates, **settings):
    return dict(TEMPLATES), None


class SettingsTests(unittest.TestCase):
    """The settings of NRTIAnalysis."""

    def test_every_segmentation_setting_is_a_setting_with_the_same_default(self):
        mine = {f.name: f.default for f in fields(NRTIAnalysis)}
        for f in fields(SegmentationConfig):
            self.assertIn(f.name, mine, f"NRTIAnalysis has no {f.name!r}")
            self.assertEqual(mine[f.name], f.default, f"the default of {f.name!r}")

    def test_the_segmentation_settings_are_passed_on(self):
        analysis = NRTIAnalysis(sample="s.nxs", empty="e.nxs", pool=5, merge_sigma=3.0)
        config = analysis.segmentation_config()
        self.assertEqual(config.pool, 5)
        self.assertEqual(config.merge_sigma, 3.0)

    def test_the_inputs_must_be_a_pair_of_runs_or_a_normalised_map(self):
        with self.assertRaises(ValueError):
            NRTIAnalysis(sample="s.nxs")
        with self.assertRaises(ValueError):
            NRTIAnalysis(sample="s.nxs", empty="e.nxs", normalised="n.nxs")
        with self.assertRaises(ValueError):
            NRTIAnalysis()
        NRTIAnalysis(normalised="n.nxs")

    def test_bad_settings_raise_at_once(self):
        with self.assertRaises(ValueError):
            NRTIAnalysis(sample="s.nxs", empty="e.nxs", pool=0)
        with self.assertRaises(ValueError):
            NRTIAnalysis(
                sample="s.nxs", empty="e.nxs", calibrate=True, flight_path=23.0
            )

    def test_the_settings_are_keywords(self):
        with self.assertRaises(TypeError):
            NRTIAnalysis("s.nxs", "e.nxs")

    def test_the_settings_are_plain_values(self):
        analysis = NRTIAnalysis(
            sample=np.zeros((4, 4, 3)),
            empty=Path("e.nxs"),
            fit_energy_range=(2.0, 300.0),
        )
        settings = json.loads(json.dumps(analysis.settings()))
        self.assertEqual(settings["sample"], "<array (4, 4, 3)>")
        self.assertEqual(settings["empty"], "e.nxs")
        self.assertEqual(settings["fit_energy_range"], [2.0, 300.0])


class RunTests(unittest.TestCase):
    """A run on the synthetic scene of test_segmentation: open beam, A and B."""

    @classmethod
    def setUpClass(cls):
        sample, empty, _, _ = _scene(np.random.default_rng(0), counts=200.0)
        cls.sample, cls.empty = sample, empty
        with mock.patch("nrti_analysis.pipeline.candidate_templates", _fake_templates):
            cls.result = NRTIAnalysis(
                sample=sample, empty=empty, x_bins=X_BINS, fit=True
            ).run()

    def _section_of(self, material):
        """The section whose spectrum is closest to a material's."""
        distances = [
            np.nanmean((s.transmission - material) ** 2)
            for s in self.result.segmentation.spectra
        ]
        return int(np.argmin(distances))

    def test_the_result_has_a_record_per_section(self):
        self.assertIsInstance(self.result, AnalysisResult)
        self.assertEqual(len(self.result.sections), 3)
        self.assertEqual(sum(s["open_beam"] for s in self.result.sections), 1)

    def test_the_fit_finds_each_material(self):
        for material, name in ((MATERIAL_A, "Aa"), (MATERIAL_B, "Bb")):
            record = self.result.sections[self._section_of(material)]
            self.assertIsInstance(record["fit"], SearchResult)
            self.assertEqual(record["fit"].elements, [name])

    def test_the_open_beam_is_not_fitted(self):
        for record in self.result.sections:
            if record["open_beam"]:
                self.assertNotIn("fit", record)

    def test_without_a_model_there_is_no_cnn_answer(self):
        self.assertTrue(all("cnn" not in s for s in self.result.sections))
        self.assertIsNone(self.result.cnn_classes)

    def test_the_energy_axis_is_left_alone(self):
        self.assertEqual(self.result.energy_scale, 1.0)
        self.assertIsNone(self.result.flight_path)

    def test_the_summary_names_the_sections_and_the_fit(self):
        text = self.result.summary()
        self.assertIn("open beam, not classified", text)
        self.assertIn("fit: Aa", text)
        self.assertIn("fit: Bb", text)

    def test_the_section_map_is_an_image(self):
        self.assertEqual(self.result.section_map.shape, self.sample.shape[:2])
        self.assertEqual(self.result.energies.shape, (N_BINS,))
        transmission, uncertainty = self.result.spectrum(0)
        self.assertEqual(transmission.shape, uncertainty.shape)

    def test_the_result_is_saved_for_the_command_line_tools(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "regions.npz"
            self.result.save(path)
            arrays = load_sections(path)
            self.result.save_json(Path(folder) / "result.json")
            saved = json.loads((Path(folder) / "result.json").read_text())
        np.testing.assert_allclose(arrays["x_bins"], X_BINS)
        self.assertEqual(len(arrays["spectra_samples"]), 3)
        self.assertEqual(len(saved["sections"]), 3)
        searched = [s for s in saved["sections"] if "fit" in s]
        self.assertEqual(len(searched), 2)
        self.assertIn("elements", searched[0]["fit"])

    def test_the_figure_is_returned_or_saved(self):
        figure = self.result.plot()
        self.assertGreater(len(figure.axes), 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "regions.png"
            self.assertIsNone(self.result.plot(path))
            self.assertTrue(path.exists())

    def test_the_repr_is_short(self):
        self.assertLess(len(repr(self.result)), 200)

    def test_arrays_are_from_the_default_instrument(self):
        self.assertEqual(self.result.instrument, "ngem")
        self.assertAlmostEqual(self.result.used_flight_path, 23.43)

    def test_the_instrument_and_flight_path_are_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "regions.npz"
            self.result.save(path)
            arrays = load_sections(path)
        self.assertEqual(str(arrays["instrument"]), "ngem")
        self.assertAlmostEqual(float(arrays["used_flight_path"]), 23.43)
        self.assertEqual(self.result.to_dict()["instrument"], "ngem")

    def test_a_given_flight_path_of_the_conversion_is_used(self):
        result = NRTIAnalysis(
            sample=self.sample,
            empty=self.empty,
            x_bins=X_BINS,
            used_flight_path=22.0,
            flight_path=21.0,
            pixel_map=False,
        ).segment()
        self.assertAlmostEqual(result.used_flight_path, 22.0)
        self.assertAlmostEqual(result.energy_scale, (22.0 / 21.0) ** 2)

    def test_an_unknown_instrument_is_refused_at_once(self):
        with self.assertRaises(ValueError):
            NRTIAnalysis(sample=self.sample, empty=self.empty, instrument="nothing")

    def test_a_known_flight_path_sets_the_energy_scale(self):
        result = NRTIAnalysis(
            sample=self.sample,
            empty=self.empty,
            x_bins=X_BINS,
            flight_path=23.0,
            used_flight_path=23.43,
            pixel_map=False,
        ).run()
        self.assertAlmostEqual(result.energy_scale, (23.43 / 23.0) ** 2)
        self.assertAlmostEqual(result.flight_path, 23.0)

    def test_the_calibration_finds_no_shift_in_an_unshifted_run(self):
        with mock.patch("nrti_analysis.pipeline.candidate_templates", _fake_templates):
            result = NRTIAnalysis(
                sample=self.sample,
                empty=self.empty,
                x_bins=X_BINS,
                calibrate=True,
                used_flight_path=23.0,
                flight_path_range=(22.8, 23.2),
                pixel_map=False,
                # the synthetic run's energies are exact: no time offset
                instrument=replace(NGEM, time_offset=0.0),
            ).run()
        self.assertIsNotNone(result.scale_estimate)
        self.assertAlmostEqual(result.energy_scale, 1.0, delta=0.002)
        self.assertIn("scale_estimate", result.to_dict())

    def test_the_fit_uses_the_instrument_it_is_given(self):
        wide = replace(NGEM, detector_width=0.02)
        seen = []

        def record(dictionary, candidates, **settings):
            seen.append(settings["instrument"])
            return _fake_templates(dictionary, candidates)

        with mock.patch("nrti_analysis.pipeline.candidate_templates", record):
            NRTIAnalysis(
                sample=self.sample,
                empty=self.empty,
                x_bins=X_BINS,
                fit=True,
                pixel_map=False,
                instrument=wide,
            ).run()
        self.assertTrue(seen)
        self.assertTrue(all(instrument == wide for instrument in seen))

    def test_the_runs_own_frame_width_replaces_the_instruments(self):
        result = AnalysisResult(
            segmentation=None, x_bins=X_BINS, sections=[], instrument="ngem"
        )
        analysis = NRTIAnalysis(sample=self.sample, empty=self.empty)
        self.assertEqual(analysis._instrument(result), NGEM)
        framed = replace(result, time_bin=0.5e-6)
        self.assertEqual(analysis._instrument(framed), replace(NGEM, time_bin=0.5e-6))

    def test_the_steps_one_at_a_time_give_what_run_gives(self):
        analysis = NRTIAnalysis(sample=self.sample, empty=self.empty, x_bins=X_BINS)
        with mock.patch("nrti_analysis.pipeline.candidate_templates", _fake_templates):
            segmented = analysis.segment()
            fitted = analysis.classify_fit(segmented)
        self.assertTrue(all("fit" not in s for s in segmented.sections))
        self.assertIs(fitted.segmentation, segmented.segmentation)
        self.assertEqual(
            [s["fit"].elements for s in fitted.sections if "fit" in s],
            [s["fit"].elements for s in self.result.sections if "fit" in s],
        )

    def test_a_step_is_rerun_with_other_settings_without_segmenting_again(self):
        analysis = NRTIAnalysis(sample=self.sample, empty=self.empty, x_bins=X_BINS)
        strict = analysis.with_settings(fit_sigma=1e6)
        with (
            mock.patch("nrti_analysis.pipeline.candidate_templates", _fake_templates),
            mock.patch("nrti_analysis.pipeline.segment") as segment,
        ):
            searched = strict.classify_fit(self.result)
        segment.assert_not_called()
        for record in searched.sections:
            if "fit" in record:
                self.assertEqual(record["fit"].elements, [])
        # the result it was given is left as it was
        self.assertTrue(
            any(s.get("fit").elements for s in self.result.sections if "fit" in s)
        )

    def test_one_section_is_refitted_and_the_others_keep_their_fit(self):
        section = self._section_of(MATERIAL_B)
        other = self._section_of(MATERIAL_A)
        analysis = NRTIAnalysis(
            sample=self.sample,
            empty=self.empty,
            x_bins=X_BINS,
            fit_sections=[section],
            fit_known=["Aa"],
        )
        with mock.patch("nrti_analysis.pipeline.candidate_templates", _fake_templates):
            refitted = analysis.classify_fit(self.result)
            with self.assertRaisesRegex(ValueError, "no section 9"):
                analysis.with_settings(fit_sections=[9]).classify_fit(self.result)
        self.assertEqual(refitted.sections[section]["fit"].known, ["Aa"])
        self.assertIs(refitted.sections[other], self.result.sections[other])

    def test_the_templates_are_built_once_and_shared_by_copies(self):
        analysis = NRTIAnalysis(
            sample=self.sample,
            empty=self.empty,
            x_bins=X_BINS,
            calibrate=True,
            fit=True,
            used_flight_path=23.0,
            flight_path_range=(22.8, 23.2),
            pixel_map=False,
        )
        built = mock.Mock(side_effect=_fake_templates)
        with mock.patch("nrti_analysis.pipeline.candidate_templates", built):
            analysis.run()
            analysis.with_settings(fit_sigma=3.0).classify_fit(analysis.segment())
        built.assert_called_once()

    def test_the_fit_does_not_use_the_cnn(self):
        # the network is never loaded (the file does not exist), and its
        # classes are not added to the fit's candidates
        analysis = NRTIAnalysis(
            sample=self.sample, empty=self.empty, x_bins=X_BINS, cnn_model="none.pt"
        )
        built = mock.Mock(side_effect=_fake_templates)
        with mock.patch("nrti_analysis.pipeline.candidate_templates", built):
            fitted = analysis.classify_fit(self.result)
        self.assertEqual(built.call_args.args[1], candidates_for(X_BINS))
        self.assertTrue(any("fit" in s for s in fitted.sections))

    def test_the_cnn_needs_a_model(self):
        with self.assertRaises(ValueError):
            NRTIAnalysis(sample=self.sample, empty=self.empty).classify_cnn(self.result)

    def test_runs_as_arrays_need_their_energy_bins(self):
        with self.assertRaises(ValueError):
            NRTIAnalysis(sample=self.sample, empty=self.empty, pixel_map=False).run()


try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on the environment
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class ModelTests(unittest.TestCase):
    """The CNN is run on the sections when a model is given."""

    def test_each_section_with_dips_gets_an_element(self):
        from nrti_analysis.analysis.cnn import build_model, save_model

        sample, empty, _, _ = _scene(np.random.default_rng(1), counts=200.0)
        model = build_model(2, N_BINS, pool=8)
        with tempfile.TemporaryDirectory() as folder:
            path = save_model(model, Path(folder) / "cnn.safetensors", ["Aa", "Bb"])
            result = NRTIAnalysis(
                sample=sample,
                empty=empty,
                x_bins=X_BINS,
                cnn_model=path,
                pixel_map=False,
            ).run()
        self.assertEqual(result.cnn_classes, ["Aa", "Bb"])
        for record in result.sections:
            if record["open_beam"]:
                self.assertNotIn("cnn", record)
            else:
                self.assertIn(record["cnn"]["element"], ("Aa", "Bb"))
                self.assertIn(record["cnn"]["element"], result.summary())

    def test_the_two_methods_keep_each_others_answers(self):
        from nrti_analysis.analysis.cnn import build_model, save_model

        sample, empty, _, _ = _scene(np.random.default_rng(1), counts=200.0)
        model = build_model(2, N_BINS, pool=8)
        with tempfile.TemporaryDirectory() as folder:
            path = save_model(model, Path(folder) / "cnn.safetensors", ["Aa", "Bb"])
            analysis = NRTIAnalysis(
                sample=sample,
                empty=empty,
                x_bins=X_BINS,
                cnn_model=path,
                pixel_map=False,
            )
            with mock.patch(
                "nrti_analysis.pipeline.candidate_templates", _fake_templates
            ):
                searched = analysis.classify_fit(analysis.segment())
            both = analysis.classify_cnn(searched)
        for record in both.sections:
            if not record["open_beam"]:
                self.assertIn("cnn", record)
                self.assertIn("fit", record)


if __name__ == "__main__":
    unittest.main()
