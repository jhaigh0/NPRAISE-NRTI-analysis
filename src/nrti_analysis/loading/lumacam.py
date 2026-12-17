"""Read LumaCam runs.

A LumaCam run is a directory holding ``final/image``, a multi-page TIFF with
one image of counts per time-of-flight frame, and ``log.txt``, the log of
the event reconstruction, whose last line gives the number of beam pulses
recorded ("External Triggers"). Neither says how wide the frames are, nor
how many there are or how large the images: the frames span the
instrument's ``frame_range``, so their width is that over their number
(:func:`frame_width`), unless it is given. The frames are converted to
energy with that width and the instrument's time offset and flight path,
and their counts are shared out over a log grid of energy bins in
proportion to the overlap, as Mantid's ``Rebin`` does for the nGEM runs.
The default grid has the nGEM runs' step and runs from the lowest energy
the frames reach to :data:`MAX_ENERGY`.

The beam pulses in the log do not always follow the beam the run had, so
a run's proton charge is read instead from the cycle's run list (the
``.xlsx`` the ISIS journal gives) when one is kept beside the run folders.

Example::

    run = load_lumacam("example-data/LumaCam/27376")
    run.counts.shape  # (257, 257, bins)
"""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse

from nrti_analysis.instrument import Instrument, get_instrument

__all__ = [
    "LOG_STEP",
    "MAX_ENERGY",
    "default_grid",
    "energy_grid",
    "frame_energies",
    "frame_width",
    "is_lumacam_run",
    "load_lumacam",
    "read_proton_charge",
    "read_run_list",
    "read_tiff_stack",
    "read_triggers",
    "rebin_frames",
]

#: The top of the default grid, in eV.
MAX_ENERGY = 1100.0

#: The width of a bin of the default grid, as a fraction of its energy.
LOG_STEP = 0.005

# Half the neutron mass over the electron charge: E [eV] = this * (L [m] / t [us])^2.
_ENERGY_CONSTANT = 0.5 * 1.67492750056e-27 * 1.0e12 / 1.602176634e-19

_DTYPES = {
    (1, 8): "u1",
    (1, 16): "u2",
    (1, 32): "u4",
    (1, 64): "u8",
    (2, 8): "i1",
    (2, 16): "i2",
    (2, 32): "i4",
    (2, 64): "i8",
    (3, 32): "f4",
    (3, 64): "f8",
}  # (SampleFormat, BitsPerSample)
_FIELD = {1: "B", 3: "H", 4: "I", 16: "Q"}  # TIFF field types for integers
_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 11: 4, 12: 8, 16: 8}


def is_lumacam_run(path: str | Path) -> bool:
    """Whether a path is a LumaCam run: its directory, or its image file."""
    path = Path(path)
    if path.is_dir():
        return (path / "final" / "image").is_file()
    return path.is_file() and (
        path.suffix.lower() in (".tif", ".tiff") or path.name == "image"
    )


def _image_path(path: Path) -> Path:
    return path / "final" / "image" if path.is_dir() else path


def _log_path(path: Path) -> Path:
    if path.is_dir():
        return path / "log.txt"
    # <run>/final/image -> <run>/log.txt
    return path.parent.parent / "log.txt"


def _tiff_pages(path: Path) -> tuple[list[dict], np.dtype, int, int]:
    """The tags of each page of an uncompressed multi-page TIFF, its type and size.

    Raises:
        ValueError: If the file is not a TIFF, is compressed, or its pages
            differ in size or type.
    """
    with open(path, "rb") as file:
        order = file.read(2)
        if order not in (b"II", b"MM"):
            raise ValueError(f"'{path}' is not a TIFF file.")
        end = "<" if order == b"II" else ">"
        if struct.unpack(end + "H", file.read(2))[0] != 42:
            raise ValueError(f"'{path}' is not a classic TIFF file.")
        offset = struct.unpack(end + "I", file.read(4))[0]
        pages = []
        while offset:
            file.seek(offset)
            (count,) = struct.unpack(end + "H", file.read(2))
            entries = file.read(12 * count + 4)
            tags = {}
            for i in range(count):
                tag, kind, n, value = struct.unpack_from(end + "HHI4s", entries, 12 * i)
                if kind not in _FIELD:
                    continue
                size = _SIZE[kind] * n
                if size > 4:
                    here = file.tell()
                    file.seek(struct.unpack(end + "I", value)[0])
                    value = file.read(size)
                    file.seek(here)
                tags[tag] = struct.unpack_from(end + _FIELD[kind] * n, value)
            pages.append(tags)
            (offset,) = struct.unpack_from(end + "I", entries, 12 * count)
    if not pages:
        raise ValueError(f"'{path}' holds no images.")

    def layout(tags):
        return (
            tags[256][0],  # width
            tags[257][0],  # height
            tags.get(258, (1,))[0],  # bits per sample
            tags.get(339, (1,))[0],  # sample format
            tags.get(259, (1,))[0],  # compression
            tags.get(277, (1,))[0],  # samples per pixel
        )

    width, height, bits, sample_format, compression, samples = layout(pages[0])
    if compression != 1 or samples != 1:
        raise ValueError(f"'{path}' is compressed or has several samples per pixel.")
    if any(layout(tags) != layout(pages[0]) for tags in pages):
        raise ValueError(f"The pages of '{path}' differ in size or type.")
    dtype = np.dtype(_DTYPES[(sample_format, bits)]).newbyteorder(end)
    return pages, dtype, height, width


def _read_page(raw, tags: dict, dtype: np.dtype, height: int, width: int):
    """One page of a TIFF, from the memory map of its file."""
    data = b"".join(
        raw[start : start + length].tobytes()
        for start, length in zip(tags[273], tags[279])
    )
    if len(data) != width * height * dtype.itemsize:
        raise ValueError("A page of the TIFF has the wrong size.")
    return np.frombuffer(data, dtype=dtype).reshape(height, width)


def read_tiff_stack(path: str | Path) -> np.ndarray:
    """The images of an uncompressed multi-page TIFF, as (rows, cols, pages).

    Raises:
        ValueError: If the file is not a TIFF, is compressed, or its pages
            differ in size or type.
    """
    path = Path(path)
    pages, dtype, height, width = _tiff_pages(path)
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    stack = np.empty((height, width, len(pages)), dtype=dtype.newbyteorder("="))
    for index, tags in enumerate(pages):
        stack[:, :, index] = _read_page(raw, tags, dtype, height, width)
    return stack


def read_triggers(path: str | Path) -> int | None:
    """The number of beam pulses a run recorded, from its log, or None."""
    log = _log_path(Path(path)) if not str(path).endswith(".txt") else Path(path)
    if not log.is_file():
        return None
    triggers = None
    with open(log, errors="replace") as file:
        for line in file:
            if "External Triggers:" in line:
                triggers = int(line.split("External Triggers:")[1].split()[0])
    return triggers


def read_run_list(path: str | Path) -> dict[str, float]:
    """The proton charge of each run in a run list, in uAh.

    A run list is the ``.xlsx`` the ISIS journal gives for a cycle: a row per
    run of its number, title, proton charge (uAh), duration, start, end and
    cycle, without a header, wherever its columns start.
    """
    path = Path(path)
    return dict(_run_list(path, path.stat().st_mtime))


@lru_cache(maxsize=8)
def _run_list(path: Path, modified: float) -> tuple[tuple[str, float], ...]:
    main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as book:
        names = book.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(book.read("xl/sharedStrings.xml"))
            shared = [
                "".join(t.text or "" for t in item.iter(main + "t"))
                for item in root.iter(main + "si")
            ]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    charges = {}
    for row in sheet.iter(main + "row"):
        values = []
        for cell in row.iter(main + "c"):
            kind, value = cell.get("t"), cell.find(main + "v")
            if kind == "inlineStr":
                values.append("".join(t.text or "" for t in cell.iter(main + "t")))
            elif value is None or value.text is None:
                values.append("")
            elif kind == "s":
                values.append(shared[int(value.text)])
            else:
                values.append(value.text)
        values = [value.strip() for value in values if value.strip()]
        # the run number, its title, then its proton charge
        if len(values) >= 3 and values[0].isdigit():
            try:
                charges[values[0]] = float(values[2])
            except ValueError:
                continue
    return tuple(charges.items())


def read_proton_charge(path: str | Path) -> float | None:
    """A run's proton charge in uAh, from a run list beside its folder, or None.

    The run lists are the ``.xlsx`` files in the folder that holds the run's
    folder (see :func:`read_run_list`); the run is found by the name of its
    folder.
    """
    path = Path(path)
    run = path if path.is_dir() else path.parent.parent
    for candidate in sorted(run.parent.glob("*.xlsx")):
        try:
            charge = read_run_list(candidate).get(run.name)
        except (OSError, KeyError, ValueError, zipfile.BadZipFile, ET.ParseError):
            continue
        if charge is not None and charge > 0.0:
            return charge
    return None


def frame_width(n_frames: int, instrument: Instrument) -> float:
    """The width of a run's time frames, in seconds.

    The instrument's ``frame_range`` over the number of frames, or its
    ``time_bin`` when it has no ``frame_range``.
    """
    if instrument.frame_range > 0.0:
        return instrument.frame_range / n_frames
    return instrument.time_bin


def frame_energies(
    n_frames: int,
    instrument: Instrument,
    flight_path: float | None = None,
    width: float | None = None,
) -> np.ndarray:
    """The energy at each edge of the time frames, in eV.

    Frame ``i`` spans ``time_offset + i * width`` to one ``width`` later.
    Edges at or before time zero are NaN.

    Args:
        n_frames: The number of frames.
        instrument: The instrument, for its time offset (and frame width).
        flight_path: The flight path in metres; the instrument's by default.
        width: The width of a frame in seconds; by default
            :func:`frame_width`.

    Returns:
        ``n_frames + 1`` energies, falling with time.
    """
    length = instrument.flight_path if flight_path is None else flight_path
    if width is None:
        width = frame_width(n_frames, instrument)
    times = (instrument.time_offset + np.arange(n_frames + 1) * width) * 1e6
    with np.errstate(divide="ignore"):
        energies = _ENERGY_CONSTANT * (length / times) ** 2
    energies[times <= 0.0] = np.nan
    return energies


def energy_grid(
    energy_range: tuple[float, float], log_step: float = LOG_STEP
) -> np.ndarray:
    """Bin edges in meV, each ``1 + log_step`` times the last, as Mantid makes them.

    The last bin ends at the top of the range. As in Mantid's ``Rebin``, a
    last bin less than a quarter of a step wide is merged into the one
    before it.

    Args:
        energy_range: The lowest and highest edges, in eV.
        log_step: The width of a bin, as a fraction of its energy.
    """
    low, high = 1000.0 * energy_range[0], 1000.0 * energy_range[1]
    n = int(np.floor(np.log(high / low) / np.log1p(log_step)))
    edges = low * (1.0 + log_step) ** np.arange(n + 1)
    remainder = high / edges[-1] - 1.0
    if remainder < 0.25 * log_step:
        edges[-1] = high
    else:
        edges = np.append(edges, high)
    return edges


def default_grid(
    n_frames: int,
    instrument: Instrument,
    flight_path: float | None = None,
    width: float | None = None,
) -> np.ndarray:
    """The default bin edges of a run, in meV.

    The grid starts at the end of the last frame, so that every bin is
    covered by frames, and stops at :data:`MAX_ENERGY`.

    Args:
        n_frames: The number of frames.
        instrument: The instrument, for its time offset (and frame width).
        flight_path: The flight path in metres; the instrument's by default.
        width: The width of a frame in seconds; by default
            :func:`frame_width`.
    """
    lowest = float(frame_energies(n_frames, instrument, flight_path, width)[-1])
    return energy_grid((lowest, MAX_ENERGY))


def rebin_frames(frame_edges: np.ndarray, x_bins: np.ndarray) -> sparse.csr_matrix:
    """The share of each frame's counts that falls in each energy bin.

    Counts are taken as spread evenly in energy across a frame, as Mantid's
    ``Rebin`` does.

    Args:
        frame_edges: The energy at each frame edge, in eV (any order; NaN
            for edges before time zero).
        x_bins: The energy bin edges in meV, rising.

    Returns:
        A (frames, bins) matrix: counts per frame times it gives counts per bin.
    """
    edges = np.asarray(frame_edges, dtype=float) * 1000.0
    low = np.fmin(edges[:-1], edges[1:])
    high = np.fmax(edges[:-1], edges[1:])
    rows, cols, shares = [], [], []
    for frame in np.flatnonzero(np.isfinite(low) & np.isfinite(high) & (high > low)):
        first = max(int(np.searchsorted(x_bins, low[frame], side="right")) - 1, 0)
        last = min(
            int(np.searchsorted(x_bins, high[frame], side="left")), len(x_bins) - 1
        )
        for bin_ in range(first, last):
            overlap = min(high[frame], x_bins[bin_ + 1]) - max(low[frame], x_bins[bin_])
            if overlap > 0.0:
                rows.append(frame)
                cols.append(bin_)
                shares.append(overlap / (high[frame] - low[frame]))
    return sparse.csr_matrix(
        (shares, (rows, cols)), shape=(len(edges) - 1, len(x_bins) - 1)
    )


def load_lumacam(
    path: str | Path,
    instrument: str | Instrument | None = "lumacam",
    flight_path: float | None = None,
    x_bins: np.ndarray | None = None,
    width: float | None = None,
):
    """Load a LumaCam run as counts in energy bins.

    The frames are read one at a time, and only those that reach the bins.
    The beam the run had is its proton charge when a run list beside its
    folder gives it (:func:`read_proton_charge`), and the beam pulses its
    log records otherwise; the pulses the camera counts do not always
    follow the beam.

    Args:
        path: The run's directory, or its image file.
        instrument: The instrument, for the frame timing and geometry.
        flight_path: The flight path in metres, if not the instrument's.
        x_bins: The energy bin edges in meV; by default :func:`default_grid`.
        width: The width of a frame in seconds; by default
            :func:`frame_width`.

    Returns:
        A :class:`~nrti_analysis.analysis.segmentation.LoadedRun`: counts
        (rows, cols, bins), the detector shape, the bin edges, the beam it
        had (None if neither a run list nor the log gives it), the
        instrument, flight path and frame width, and the beam's unit.
    """
    from nrti_analysis.analysis.segmentation import LoadedRun, RunGeometry

    path = Path(path)
    instrument = get_instrument(instrument)
    length = instrument.flight_path if flight_path is None else float(flight_path)
    image = _image_path(path)
    pages, dtype, rows, cols = _tiff_pages(image)
    n_frames = len(pages)
    if width is None:
        width = frame_width(n_frames, instrument)
    if x_bins is None:
        x_bins = default_grid(n_frames, instrument, length, width)
    x_bins = np.asarray(x_bins, dtype=float)
    shares = rebin_frames(frame_energies(n_frames, instrument, length, width), x_bins)
    raw = np.memmap(image, dtype=np.uint8, mode="r")
    counts = np.zeros((len(x_bins) - 1, rows * cols), dtype=np.float32)
    for frame in np.flatnonzero(np.diff(shares.indptr)):
        page = _read_page(raw, pages[frame], dtype, rows, cols).ravel()
        page = page.astype(np.float32)
        start, stop = shares.indptr[frame], shares.indptr[frame + 1]
        for bin_, share in zip(shares.indices[start:stop], shares.data[start:stop]):
            counts[bin_] += np.float32(share) * page
    beam, unit = read_proton_charge(path), "uAh"
    if beam is None:
        beam, unit = read_triggers(path), "triggers"
    return LoadedRun(
        np.ascontiguousarray(counts.T).reshape(rows, cols, -1),
        (rows, cols),
        x_bins,
        beam,
        RunGeometry(instrument, length, instrument.time_offset, width),
        unit,
    )
