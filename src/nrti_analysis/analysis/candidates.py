"""Choose the candidate elements for a run from its energy range.

An element is a candidate when some sample of it, at most
:data:`MAX_DENSITY` atoms per barn thick, would give the run's spectrum a
shape that is clearly not flat. This is the test
:meth:`~nrti_analysis.analysis.synthesize.SyntheticGenerator.visible_density_range`
makes. A dip inside the range counts, and so does the wing of a strong
resonance outside it, which is how Ti, Cr and Ni are seen between 1 and
500 eV although their resonances are at a few keV.

Working out the ENDF cross-sections over a wide range takes minutes, so they
are worked out once, by ``scripts/build_visibility_table.py``, and shipped
as a table (:data:`TABLE_PATH`) of every element's cross-section as the
instrument sees it, on 0.5 % bins from 0.1 eV to 20 keV. Looking a range up
in it takes about a second.

The elements in the table are those with a natural abundance, less the
noble gases (which are not found in solid samples) and the elements with no
stable isotope other than Th and U (see :func:`solid_elements`).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = [
    "MAX_DENSITY",
    "TABLE_PATH",
    "TABLE_RANGE",
    "TABLE_WIDTH",
    "candidates_for",
    "solid_elements",
    "visible_elements",
]

# The table of cross-sections and the grid it is on: bins 0.5 % wide (the
# width of the analysis grid the original candidate list was chosen on),
# from 0.1 eV to 20 keV.
TABLE_PATH = Path(__file__).with_name("visible_cross_sections.npz")
TABLE_RANGE = (0.1, 20000.0)
TABLE_WIDTH = 0.005

# The test for whether an element can be seen, as in
# SyntheticGenerator.visible_density_range: the thickest sample, in atoms
# per barn, the least median transmission it may have, and the significance
# of its shape, with the most counts per bin of the synthetic spectra.
MAX_DENSITY = 0.3
MIN_TRANSMISSION = 0.05
SIGMA = 5.0
COUNTS = 30000.0
OPEN_BEAM_RATIO = 1.0

# The elements left out of the table: the noble gases, which are not in
# solid samples, and the elements that have no stable isotope, apart from
# Th and U, which are found in nature.
NOBLE_GASES = ("He", "Ne", "Ar", "Kr", "Xe", "Rn")
LAST_STABLE = 83  # Bi
UNSTABLE_BELOW_BI = ("Tc", "Pm")
NATURAL_ACTINIDES = ("Th", "U")


def solid_elements() -> list[str]:
    """The elements the table covers, in order of atomic number.

    Returns:
        Every element up to Bi except the noble gases, Tc and Pm, followed
        by Th and U. An element with no natural isotope in the abundance
        table is left out by the table's builder, not here.
    """
    import periodictable

    symbols = [
        element.symbol
        for element in periodictable.elements
        if 1 <= element.number <= LAST_STABLE
        and element.symbol not in NOBLE_GASES
        and element.symbol not in UNSTABLE_BELOW_BI
    ]
    return symbols + list(NATURAL_ACTINIDES)


@lru_cache(maxsize=2)
def _table(path: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    with np.load(path) as data:
        symbols = [str(s) for s in data["symbols"]]
        edges = np.asarray(data["edges"], dtype=float)
        cross_section = np.asarray(data["cross_section"], dtype=float)
    return symbols, edges, cross_section


def visible_elements(
    low: float,
    high: float,
    *,
    max_density: float = MAX_DENSITY,
    sigma: float = SIGMA,
    counts: float = COUNTS,
    table: str | Path = TABLE_PATH,
    flux: str | Path | None = None,
) -> list[str]:
    """The elements that could be seen in a run covering ``low`` to ``high`` eV.

    Args:
        low: The lowest energy of the run, in eV.
        high: The highest energy of the run, in eV.
        max_density: The thickest sample considered, in atoms per barn.
        sigma: The significance the shape of the thinnest visible sample
            must reach.
        counts: The counts per bin at the median of the flux, before the
            sample absorbs anything.
        table: The table of cross-sections.
        flux: The empty-beam run that gives the shape of the flux, as in
            :func:`~nrti_analysis.analysis.synthesize.load_flux`. The
            shipped one is used by default.

    Returns:
        The elements, in order of atomic number.

    Raises:
        ValueError: If the range is empty or outside the table.
    """
    from nrti_analysis.analysis.synthesize import DEFAULT_FLUX_PATH, load_flux

    if not 0.0 < low < high:
        raise ValueError("The energy range must be positive and increasing.")
    symbols, edges, cross_section = _table(str(table))
    centres = np.sqrt(edges[1:] * edges[:-1])
    keep = (centres >= low) & (centres <= high)
    if np.count_nonzero(keep) < 3:
        raise ValueError(
            f"The range {low:g} to {high:g} eV is outside the table of "
            f"cross-sections ({edges[0]:g} to {edges[-1]:g} eV)."
        )
    sections = cross_section[:, keep]
    shape = load_flux(DEFAULT_FLUX_PATH if flux is None else flux, centres[keep])

    densities = np.logspace(-9.0, np.log10(max_density), 101)
    found = []
    for symbol, section in zip(symbols, sections, strict=True):
        transmission = np.exp(-densities[:, None] * section[None, :])
        if _visible(transmission, densities, shape, counts, sigma, max_density):
            found.append(symbol)
    return found


def candidates_for(x_bins: np.ndarray, *, table: str | Path = TABLE_PATH) -> list[str]:
    """The candidate elements of a run, from the energies its bins cover.

    The part of the run outside the table is left out of the test.

    Args:
        x_bins: The edges of the run's energy bins, in meV.
        table: The table of cross-sections.

    Returns:
        The elements that could be seen in the run, in order of atomic
        number.
    """
    edges = np.asarray(x_bins, dtype=float) / 1000.0
    centres = np.sqrt(edges[1:] * edges[:-1])
    _, table_edges, _ = _table(str(table))
    low = max(float(centres.min()), float(table_edges[0]))
    high = min(float(centres.max()), float(table_edges[-1]))
    return visible_elements(low, high, table=table)


def _visible(transmission, densities, flux, counts, sigma, max_density) -> bool:
    """Whether a sample of some density is seen, as visible_density_range decides."""
    variance = (1.0 / np.clip(transmission, 1.0e-6, None) + 1.0 / OPEN_BEAM_RATIO) / (
        counts * np.clip(flux, 1.0e-12, None)[None, :]
    )
    weight = 1.0 / variance
    log_t = np.log(np.clip(transmission, 1.0e-12, None))
    mean = np.sum(weight * log_t, axis=1, keepdims=True) / np.sum(
        weight, axis=1, keepdims=True
    )
    significance = np.sqrt(np.sum(weight * (log_t - mean) ** 2, axis=1))
    open_enough = np.median(transmission, axis=1) >= MIN_TRANSMISSION
    usable = (significance >= sigma) & open_enough
    if not usable.any():
        return False
    first = float(densities[np.argmax(usable)])
    last = min(float(densities[open_enough][-1]), first * 1.0e4, max_density)
    return last > first
