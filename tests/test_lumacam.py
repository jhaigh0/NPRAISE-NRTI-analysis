"""Tests for reading LumaCam runs."""

import struct
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.energy_calibration import run_instrument
from nrti_analysis.analysis.segmentation import (
    LoadedRun,
    RunGeometry,
    _load_counts,
    run_exposure,
)
from nrti_analysis.instrument import LUMACAM, NGEM, get_instrument
from nrti_analysis.loading.lumacam import (
    MAX_ENERGY,
    default_grid,
    energy_grid,
    frame_energies,
    frame_width,
    is_lumacam_run,
    load_lumacam,
    read_proton_charge,
    read_run_list,
    read_tiff_stack,
    read_triggers,
    rebin_frames,
)


def write_tiff(path: Path, stack: np.ndarray, big_endian: bool = False) -> None:
    """Write (rows, cols, pages) as an uncompressed multi-page TIFF, one strip per page."""
    end = ">" if big_endian else "<"
    rows, cols, pages = stack.shape
    data = stack.astype(np.dtype(np.uint32).newbyteorder(end))
    out = bytearray(b"MM" if big_endian else b"II")
    out += struct.pack(end + "HI", 42, 8)
    size = rows * cols * 4
    for page in range(pages):
        ifd_at = len(out)
        image_at = ifd_at + 2 + 9 * 12 + 4
        entries = [
            (256, 4, 1, cols),
            (257, 4, 1, rows),
            (258, 3, 1, 32),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, image_at),
            (277, 3, 1, 1),
            (279, 4, 1, size),
            (339, 3, 1, 1),
        ]
        out += struct.pack(end + "H", len(entries))
        for tag, kind, count, value in entries:
            if kind == 3:
                out += struct.pack(end + "HHIHH", tag, kind, count, value, 0)
            else:
                out += struct.pack(end + "HHII", tag, kind, count, value)
        last = page == pages - 1
        out += struct.pack(end + "I", 0 if last else image_at + size)
        out += np.ascontiguousarray(data[:, :, page]).tobytes()
    path.write_bytes(bytes(out))


def write_run_list(path: Path, rows, first_column: str = "C") -> None:
    """Write rows of (run, title, uAh) as the ISIS journal's .xlsx gives them."""
    titles = [title for _, title, _ in rows]
    columns = [chr(ord(first_column) + i) for i in range(3)]
    cells = "".join(
        f'<row r="{r}">'
        f'<c r="{columns[0]}{r}"><v>{run}</v></c>'
        f'<c r="{columns[1]}{r}" t="s"><v>{r - 2}</v></c>'
        f'<c r="{columns[2]}{r}"><v>{charge}</v></c>'
        "</row>"
        for r, (run, _, charge) in enumerate(rows, start=2)
    )
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    with zipfile.ZipFile(path, "w") as book:
        book.writestr(
            "xl/sharedStrings.xml",
            f'<sst xmlns="{main}">'
            + "".join(f"<si><t>{title}</t></si>" for title in titles)
            + "</sst>",
        )
        book.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{main}"><sheetData>{cells}</sheetData></worksheet>',
        )


def make_run(directory: Path, stack: np.ndarray, triggers: int | None = 100) -> Path:
    (directory / "final").mkdir(parents=True)
    write_tiff(directory / "final" / "image", stack)
    if triggers is not None:
        (directory / "log.txt").write_text(
            "info: reconstructing\n"
            f"info:    2026-09-21 17:39:55: External Triggers: {triggers} for image\n"
        )
    return directory


class TiffTests(unittest.TestCase):
    def test_a_stack_is_read_page_by_page_in_either_byte_order(self):
        stack = np.arange(3 * 4 * 5, dtype=np.uint32).reshape(3, 4, 5)
        with tempfile.TemporaryDirectory() as folder:
            for big in (False, True):
                path = Path(folder) / f"stack{big}.tif"
                write_tiff(path, stack, big_endian=big)
                np.testing.assert_array_equal(read_tiff_stack(path), stack)

    def test_a_file_that_is_not_a_tiff_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "image"
            path.write_bytes(b"not a tiff at all")
            with self.assertRaises(ValueError):
                read_tiff_stack(path)


class LogTests(unittest.TestCase):
    def test_the_triggers_are_read_from_the_log(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder) / "1", np.ones((2, 2, 3)), triggers=17222)
            self.assertEqual(read_triggers(run), 17222)
            self.assertEqual(read_triggers(run / "final" / "image"), 17222)

    def test_the_run_list_gives_each_runs_proton_charge(self):
        rows = [
            (28888, "Lumacam_Empty_1", 20.1557),
            (28891, "Lumacam_Ta_Foil_1", 20.0863),
        ]
        with tempfile.TemporaryDirectory() as folder:
            for column in ("B", "C"):  # the columns start where they like
                path = Path(folder) / f"list{column}.xlsx"
                write_run_list(path, rows, column)
                self.assertEqual(
                    read_run_list(path), {"28888": 20.1557, "28891": 20.0863}
                )

    def test_a_runs_beam_is_its_proton_charge_when_a_run_list_has_it(self):
        stack = np.ones((2, 2, 2000), dtype=np.uint32)
        with tempfile.TemporaryDirectory() as folder:
            listed = make_run(Path(folder) / "28891", stack, triggers=24024)
            unlisted = make_run(Path(folder) / "28892", stack, triggers=25456)
            write_run_list(
                Path(folder) / "Lumacam_26_4.xlsx", [(28891, "Ta_Foil_1", 20.0863)]
            )
            self.assertEqual(read_proton_charge(listed), 20.0863)
            self.assertEqual(read_proton_charge(listed / "final" / "image"), 20.0863)
            self.assertIsNone(read_proton_charge(unlisted))
            run = load_lumacam(listed)
            other = load_lumacam(unlisted)
        self.assertEqual((run.frames, run.beam_unit), (20.0863, "uAh"))
        self.assertEqual((other.frames, other.beam_unit), (25456, "triggers"))
        # a pair whose beams are in different units has no exposure to give
        with self.assertRaises(ValueError):
            run_exposure(run, other)

    def test_the_exposure_is_the_ratio_of_the_beams(self):
        def run(beam, unit="uAh"):
            return LoadedRun(np.ones(1), None, None, beam, RunGeometry(), unit)

        self.assertAlmostEqual(run_exposure(run(30.0), run(20.0)), 1.5)
        self.assertEqual(run_exposure(run(None), run(20.0)), 1.0)

    def test_a_run_without_a_log_has_no_triggers(self):
        with tempfile.TemporaryDirectory() as folder:
            run = make_run(Path(folder) / "1", np.ones((2, 2, 3)), triggers=None)
            self.assertIsNone(read_triggers(run))


class EnergyTests(unittest.TestCase):
    def test_the_gold_resonance_falls_where_it_is_measured(self):
        # Au's 4.906 eV dip is centred on frame 764 of a LumaCam run
        edges = frame_energies(2000, LUMACAM)
        centre = np.sqrt(edges[764] * edges[765])
        self.assertAlmostEqual(centre, 4.906, delta=0.01)

    def test_edges_before_time_zero_have_no_energy(self):
        early = replace(LUMACAM, time_offset=-1.0e-6)
        edges = frame_energies(10, early, width=1.0e-6)
        self.assertTrue(np.all(np.isnan(edges[:2])))
        self.assertTrue(np.all(np.diff(edges[2:]) < 0))

    def test_the_time_offset_moves_the_frames(self):
        late = replace(LUMACAM, time_offset=LUMACAM.time_offset + 1.0e-6)
        # one frame later is the same as one more microsecond of offset
        np.testing.assert_allclose(
            frame_energies(10, late, width=1.0e-6),
            frame_energies(11, LUMACAM, width=1.0e-6)[1:],
        )

    def test_the_frames_span_the_frame_range_however_many_there_are(self):
        self.assertAlmostEqual(frame_width(2000, LUMACAM), 1.0e-6)
        self.assertAlmostEqual(frame_width(4000, LUMACAM), 0.5e-6)
        # an instrument without a frame range keeps its time bin
        self.assertEqual(frame_width(4000, NGEM), NGEM.time_bin)
        # so a dip falls at the same time in twice as many frames
        np.testing.assert_allclose(
            frame_energies(4000, LUMACAM)[::2], frame_energies(2000, LUMACAM)
        )

    def test_a_grid_of_1_to_500_ev_is_the_ngem_grid(self):
        edges = energy_grid((1.0, 500.0))
        self.assertEqual(edges.size, 1247)
        self.assertEqual(edges[0], 1000.0)
        self.assertEqual(edges[-1], 500000.0)
        np.testing.assert_allclose(edges[1:-1] / edges[:-2], 1.005)

    def test_the_default_grid_spans_the_frames_up_to_the_top(self):
        edges = default_grid(2000, LUMACAM)
        self.assertAlmostEqual(edges[0], 1000.0 * frame_energies(2000, LUMACAM)[-1])
        self.assertEqual(edges[-1], 1000.0 * MAX_ENERGY)
        np.testing.assert_allclose(edges[1:-1] / edges[:-2], 1.005)

    def test_a_wide_last_bin_is_kept_as_its_own(self):
        edges = energy_grid((1.0, 1.0 * 1.005**3 * 1.004), 0.005)
        self.assertEqual(edges.size, 5)

    def test_rebinning_keeps_the_counts_of_frames_inside_the_grid(self):
        x_bins = energy_grid((1.0, 100.0))
        edges = frame_energies(1000, LUMACAM)
        inside = (np.fmin(edges[:-1], edges[1:]) >= 1.0) & (
            np.fmax(edges[:-1], edges[1:]) <= 100.0
        )
        shares = rebin_frames(edges, x_bins).toarray()
        np.testing.assert_allclose(shares[inside].sum(axis=1), 1.0)
        self.assertTrue(np.all(shares[~inside].sum(axis=1) < 1.0 + 1e-12))


class LoadTests(unittest.TestCase):
    def test_a_run_is_loaded_as_counts_on_the_energy_grid(self):
        rng = np.random.default_rng(0)
        stack = rng.poisson(5.0, (4, 3, 2000)).astype(np.uint32)
        with tempfile.TemporaryDirectory() as folder:
            path = make_run(Path(folder) / "27376", stack)
            self.assertTrue(is_lumacam_run(path))
            self.assertTrue(is_lumacam_run(path / "final" / "image"))
            run = load_lumacam(path)
        bins = default_grid(2000, LUMACAM).size - 1
        self.assertEqual(run.counts.shape, (4, 3, bins))
        self.assertEqual(run.shape, (4, 3))
        self.assertEqual(run.frames, 100)
        self.assertIs(run.geometry.instrument, LUMACAM)
        self.assertAlmostEqual(run.geometry.flight_path, LUMACAM.flight_path)
        self.assertAlmostEqual(run.geometry.time_bin, 1.0e-6)
        # every count of a frame wholly below the top of the grid is kept
        edges = frame_energies(2000, LUMACAM)
        inside = np.fmax(edges[:-1], edges[1:]) <= MAX_ENERGY
        self.assertGreaterEqual(run.counts.sum(), stack[:, :, inside].sum() - 1e-3)
        self.assertLessEqual(run.counts.sum(), stack.sum())
        # the frames are shared out over the bins as the rebinning matrix says
        shares = rebin_frames(edges, run.x_bins)
        expected = (stack.reshape(12, 2000).astype(float) @ shares).reshape(4, 3, -1)
        np.testing.assert_allclose(run.counts, expected, rtol=1e-5)

    def test_a_run_with_more_frames_has_narrower_ones(self):
        stack = np.ones((2, 2, 4000), dtype=np.uint32)
        with tempfile.TemporaryDirectory() as folder:
            run = load_lumacam(make_run(Path(folder) / "1", stack))
            given = load_lumacam(Path(folder) / "1", width=1.0e-6)
        self.assertAlmostEqual(run.geometry.time_bin, 0.5e-6)
        np.testing.assert_allclose(run.x_bins, default_grid(2000, LUMACAM))
        self.assertAlmostEqual(given.geometry.time_bin, 1.0e-6)

    def test_the_empty_run_is_put_on_the_sample_runs_bins(self):
        with tempfile.TemporaryDirectory() as folder:
            sample = make_run(
                Path(folder) / "1", np.ones((2, 2, 3000), dtype=np.uint32)
            )
            empty = make_run(Path(folder) / "2", np.ones((2, 2, 2000), dtype=np.uint32))
            first = _load_counts(sample, None)
            second = _load_counts(empty, None, first.x_bins)
        np.testing.assert_array_equal(second.x_bins, first.x_bins)
        self.assertEqual(second.counts.shape, first.counts.shape)
        self.assertAlmostEqual(second.geometry.time_bin, 1.0e-6)

    def test_runs_are_recognised_where_counts_are_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = make_run(Path(folder) / "1", np.ones((2, 2, 2000), dtype=np.uint32))
            self.assertFalse(is_lumacam_run(Path(folder)))
            run = _load_counts(path, None)
        self.assertEqual(run.counts.shape, (2, 2, default_grid(2000, LUMACAM).size - 1))
        self.assertIs(run.geometry.instrument, LUMACAM)

    def test_a_saved_run_keeps_its_frame_width(self):
        saved = {
            "spectra_samples": np.ones((1, 3)),
            "open_beam": np.array([False]),
            "region_pixels": np.array([4]),
            "instrument": np.array("lumacam"),
            "time_bin": np.array(0.5e-6),
        }
        self.assertEqual(run_instrument(saved), replace(LUMACAM, time_bin=0.5e-6))
        del saved["time_bin"]
        self.assertIs(run_instrument(saved), LUMACAM)


class PresetTests(unittest.TestCase):
    def test_the_preset_is_found_by_name_and_ships_its_flux(self):
        self.assertIs(get_instrument("lumacam"), LUMACAM)
        self.assertTrue(LUMACAM.flux.exists())
        with np.load(LUMACAM.flux) as data:
            np.testing.assert_allclose(data["x_bins"], default_grid(2000, LUMACAM))
            self.assertTrue(np.all(data["counts"] > 0))


if __name__ == "__main__":
    unittest.main()
