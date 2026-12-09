"""A cache of broadened templates.

Broadening the templates is one of the expensive parts of a fit. The
templates are evaluated on a fine grid — 60 times finer than the
measurement grid — so that the narrow resonances are resolved, and each
of them is then smoothed with a Gaussian whose width follows the
resolution of the instrument. The smoothing of a 74 760-point template
with a wide kernel is not cheap, and it is repeated for every candidate
element and for every broadening option that is tried.

The result of that work depends on only a few things: the template
itself, the measurement grid, the refinement of the fine grid, and the
broadening option. None of those change within a fit, so the result can
be kept and reused. The cache is keyed on all of them, so a different
measurement or a different broadening gives a different entry.

**What is cached is the sampled design matrix, not the fine grid.** The
fine grid holds 74 760 points for each template, which is 35.9 MB for
sixty candidates. The sampled matrix holds one value per measurement
bin per template, which is 1246 × 60 = 0.6 MB. The fine grid is only
needed in the intermediate step, so caching the sampled matrix keeps the
cache small and keeps the whole thing in memory comfortably.

The cache is written to disk as one ``.npz`` file per key, so that a
second run of the same fit does not have to redo the work at all.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from nrti_analysis.paths import cache_dir as user_cache_dir

__all__ = [
    "BroadeningKey",
    "cache_path_for",
    "clear_cache",
    "default_cache_dir",
    "load_cached_matrix",
    "store_cached_matrix",
]


def default_cache_dir() -> Path:
    """Return the directory the cache is written to by default.

    The cache is in the user's cache folder (:mod:`nrti_analysis.paths`),
    so that it is shared by every script that uses it and survives between
    runs.
    """
    return user_cache_dir("broadened")


class BroadeningKey:
    """The identity of one set of broadened templates.

    A key is made of the measurement grid, the refinement of the fine
    grid, and the broadening option. The template matrix itself is
    hashed separately, because the same broadening of two different
    sets of templates gives two different results.

    Attributes:
        measurement_energies: The energies of the measurement grid, in eV.
        refinement: How many times finer the evaluation grid is.
        relative_width: The constant relative width, for a constant
            broadening.
        detector_sigma: The relative width of the detector, for a
            resolution that follows the geometry.
        resolution_factor: The factor by which the known resolution is
            multiplied, for a resolution that follows the geometry.
    """

    def __init__(
        self,
        measurement_energies: np.ndarray,
        refinement: int,
        relative_width: float = 0.0,
        detector_sigma: float = 0.0,
        resolution_factor: float = 0.0,
        flight_path: float = 0.0,
        time_bin: float = 0.0,
        rebin_width: float = 0.0,
        moderator_pulse: float = 0.0,
        temperature: float = 0.0,
        doppler: bool = False,
    ) -> None:
        self.measurement_energies = np.asarray(measurement_energies, dtype=float)
        self.refinement = int(refinement)
        self.relative_width = float(relative_width)
        self.detector_sigma = float(detector_sigma)
        self.resolution_factor = float(resolution_factor)
        self.flight_path = float(flight_path)
        self.time_bin = float(time_bin)
        self.rebin_width = float(rebin_width)
        self.moderator_pulse = float(moderator_pulse)
        self.temperature = float(temperature)
        self.doppler = bool(doppler)

    def digest(self, template_digest: str) -> str:
        """Return the cache key for these options and a set of templates.

        Parameters
        ----------
        template_digest : str
            A digest of the templates that are being broadened.

        Returns:
            The key, as a hexadecimal string.
        """
        digest = hashlib.sha256()
        digest.update(template_digest.encode())
        digest.update(json.dumps(self._options()).encode())
        digest.update(self.measurement_energies.tobytes())
        return digest.hexdigest()[:24]

    def _options(self) -> dict[str, object]:
        """Return the options that distinguish one key from another."""
        return {
            "refinement": self.refinement,
            "relative_width": self.relative_width,
            "detector_sigma": self.detector_sigma,
            "resolution_factor": self.resolution_factor,
            "flight_path": self.flight_path,
            "time_bin": self.time_bin,
            "rebin_width": self.rebin_width,
            "moderator_pulse": self.moderator_pulse,
            "temperature": self.temperature,
            "doppler": self.doppler,
        }

    def describe(self) -> str:
        """Return a short description of the broadening option."""
        if self.resolution_factor > 0.0:
            return (
                f"resolution factor {self.resolution_factor:g}, "
                f"detector {self.detector_sigma:g}"
            )
        return f"constant width {self.relative_width:g}"


def cache_path_for(key: str, cache_dir: str | Path | None = None) -> Path:
    """Return the path of the cache file for a key.

    Parameters
    ----------
    key : str
        The cache key.
    cache_dir : str or pathlib.Path, optional
        Where the cache is written. Defaults to :func:`default_cache_dir`.

    Returns:
        The path of the cache file.
    """
    if cache_dir is None:
        cache_dir = default_cache_dir()
    return Path(cache_dir) / f"{key}.npz"


def load_cached_matrix(
    path: str | Path,
) -> np.ndarray | None:
    """Read a cached matrix from disk.

    Parameters
    ----------
    path : str or pathlib.Path
        The path of the cache file.

    Returns:
        The cached matrix, or ``None`` if the file is missing or cannot
        be read. A damaged cache is not an error: it just means the
        work has to be done again.
    """
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with np.load(path) as data:
            return np.asarray(data["matrix"], dtype=float)
    except (OSError, KeyError, ValueError):
        return None


def store_cached_matrix(
    path: str | Path,
    matrix: np.ndarray,
) -> bool:
    """Write a matrix to the cache.

    The file is not compressed. The matrix is a few hundred kilobytes,
    so compressing it saves little, and the compression costs more time
    than the broadening it saves: writing the cache of a sixty-element
    fit took 6.7 s with compression and almost nothing without it.

    Parameters
    ----------
    path : str or pathlib.Path
        The path of the cache file.
    matrix : numpy.ndarray
        The matrix to store.

    Returns:
        Whether the write succeeded. A cache that cannot be written is
        not an error: the fit simply does not get to reuse it.
    """
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, matrix=np.asarray(matrix, dtype=float))
    except OSError:
        return False
    return True


def clear_cache(cache_dir: str | Path | None = None) -> int:
    """Remove every entry from the cache.

    Parameters
    ----------
    cache_dir : str or pathlib.Path, optional
        The cache directory. Defaults to :func:`default_cache_dir`.

    Returns:
        The number of files that were removed.
    """
    if cache_dir is None:
        cache_dir = default_cache_dir()
    directory = Path(cache_dir)
    if not directory.is_dir():
        return 0
    removed = 0
    for path in directory.glob("*.npz"):
        try:
            path.unlink()
        except OSError:
            continue
        removed += 1
    return removed
