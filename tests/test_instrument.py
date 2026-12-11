"""Tests for the instrument presets and what is read from a run's workspace."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.energy_calibration import (
    DEFAULT_USED_FLIGHT_PATH,
    used_flight_path_of,
)
from nrti_analysis.instrument import (
    DEFAULT,
    NGEM,
    Instrument,
    get_instrument,
)


class PresetTests(unittest.TestCase):
    def test_an_instrument_is_found_by_its_name_in_any_case(self):
        self.assertIs(get_instrument("ngem"), NGEM)
        self.assertIs(get_instrument("NGEM"), NGEM)
        self.assertIs(get_instrument(NGEM), NGEM)
        self.assertIs(get_instrument(None), DEFAULT)

    def test_an_unknown_instrument_is_refused(self):
        with self.assertRaises(ValueError):
            get_instrument("nothing")

    def test_the_flight_path_is_the_sum_of_the_two_distances(self):
        self.assertAlmostEqual(NGEM.flight_path, 23.43)
        self.assertAlmostEqual(DEFAULT_USED_FLIGHT_PATH, DEFAULT.flight_path)

    def test_the_shipped_flux_exists(self):
        self.assertTrue(NGEM.flux.exists())

    def test_an_instrument_of_ones_own_can_be_given(self):
        other = Instrument(
            name="other",
            mantid_name="OTHER",
            source_distance=20.0,
            detector_distance=1.0,
            time_bin=1e-6,
            moderator_pulse=1e-7,
            detector_width=0.01,
            detector_bank="bank",
            flux=NGEM.flux,
        )
        self.assertIs(get_instrument(other), other)
        self.assertEqual(other.flight_path, 21.0)


class SavedFlightPathTests(unittest.TestCase):
    def _saved(self, **arrays):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "regions.npz"
        np.savez(
            path,
            spectra_samples=np.ones((1, 3)),
            open_beam=np.array([False]),
            region_pixels=np.array([10]),
            **arrays,
        )
        return path

    def test_the_saved_flight_path_is_used(self):
        path = self._saved(used_flight_path=np.array(22.5), instrument=np.array("ngem"))
        self.assertAlmostEqual(used_flight_path_of(path), 22.5)

    def test_without_one_the_instruments_is_used(self):
        self.assertAlmostEqual(
            used_flight_path_of(self._saved(instrument=np.array("ngem"))),
            NGEM.flight_path,
        )

    def test_an_older_segmentation_uses_the_default(self):
        self.assertAlmostEqual(
            used_flight_path_of(self._saved()), DEFAULT_USED_FLIGHT_PATH
        )


class WorkspaceTests(unittest.TestCase):
    """What is read from a Mantid workspace."""

    @staticmethod
    def _ngem(unit):
        from mantid.simpleapi import CreateWorkspace, LoadInstrument

        n = 128 * 128
        ws = CreateWorkspace(
            DataX=np.tile([1.0, 2.0, 3.0], n),
            DataY=np.ones(2 * n),
            NSpec=n,
            UnitX=unit,
            OutputWorkspace=f"instrument_{unit}",
        )
        LoadInstrument(Workspace=ws, InstrumentName="NGEM", RewriteSpectraMap=True)
        return ws

    def test_the_instrument_and_flight_path_of_a_run_in_energy(self):
        from nrti_analysis.analysis.segmentation import workspace_geometry

        ws = self._ngem("Energy")
        geometry = workspace_geometry(ws)
        self.assertIs(geometry.instrument, NGEM)
        info = ws.spectrumInfo()
        middle = len(info) // 2
        self.assertAlmostEqual(
            geometry.flight_path, info.l1() + info.l2(middle), delta=0.01
        )

    def test_a_run_in_time_of_flight_has_no_flight_path(self):
        from nrti_analysis.analysis.segmentation import workspace_geometry

        geometry = workspace_geometry(self._ngem("TOF"))
        self.assertIs(geometry.instrument, NGEM)
        self.assertIsNone(geometry.flight_path)

    def test_a_run_loaded_from_a_file_says_where_it_was_measured(self):
        from mantid.simpleapi import SaveNexusProcessed

        from nrti_analysis.analysis.segmentation import _load_counts

        ws = self._ngem("Energy")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.nxs"
            SaveNexusProcessed(InputWorkspace=ws, Filename=str(path))
            run = _load_counts(path, None)
        self.assertEqual(run.shape, (128, 128))
        self.assertIs(run.geometry.instrument, NGEM)
        self.assertIsNotNone(run.geometry.flight_path)

    def test_a_workspace_without_the_detector_bank_keeps_its_order(self):
        from mantid.simpleapi import CreateWorkspace

        from nrti_analysis.analysis.segmentation import (
            workspace_counts,
            workspace_geometry,
        )

        ws = CreateWorkspace(
            DataX=np.tile([1.0, 2.0], 4),
            DataY=np.arange(4.0),
            NSpec=4,
            UnitX="Energy",
            OutputWorkspace="instrument_bare",
        )
        counts, shape, _ = workspace_counts(ws)
        self.assertIsNone(shape)
        np.testing.assert_allclose(counts[:, 0], np.arange(4.0))
        self.assertIsNone(workspace_geometry(ws).instrument)


if __name__ == "__main__":
    unittest.main()
