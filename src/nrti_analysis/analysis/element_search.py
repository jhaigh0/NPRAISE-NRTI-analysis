r"""Find which elements a spectrum contains by a greedy fit of ENDF templates.

Every element that could be seen in the run's energy range is tried (see
:func:`~nrti_analysis.analysis.candidates.candidates_for`), so the search
can find elements that were not expected.

The spectrum is fitted in log transmission, where the absorption of the
elements of a sample adds:

.. math::

    \ln T(E) = b(E) + \sum_j k_j \ln T_j(E), \qquad k_j \ge 0

- The baseline :math:`b(E)` (a level, :math:`\ln E`, :math:`(\ln E)^2`,
  :math:`(\ln E)^3` and :math:`E^{-1/2}`) takes up everything without
  resonances: the level of the run, scattering, :math:`1/v` absorption and
  slow trends.
- :math:`T_j` is the ENDF transmission of an element at one of a few
  thicknesses, broadened like the measurement. Thin and thick templates
  differ in shape (black dips saturate), so the thickness closest in shape
  is used.
- :math:`k_j` scales the template's optical depth.

Each bin is weighted by :math:`T / \sigma_T`, the inverse of the error of
:math:`\ln T`.

The search is forward selection: starting from the baseline alone, it
adds whichever element lowers :math:`\chi^2` most (refitting those
already chosen), and stops when the best one left lowers it by less than
:math:`\sigma^2` times the reduced :math:`\chi^2` (at least 1). Scaling by
the reduced :math:`\chi^2` keeps a spectrum that the templates cannot
match exactly from collecting spurious elements.

Elements (or isotopes) that are known to be in the sample can be given as
``known``. They are put in the fit first, whatever their significance, and
the search then looks for anything else. The significance of each element
in the final fit, known or found, is how much :math:`\chi^2` rises when it
is taken out, so a known element the spectrum does not show stands out.

Elements suspected to be in the sample can be given as ``test``. Each is
added on its own to the final fit, and its significance is given whether
or not the search would have chosen it, so an idea can be ruled out as
well as confirmed. With ``search=False`` only the known and tested
elements are fitted.

Where a section covers the sample only in part, a share :math:`a` of the
beam passes beside it, and the measured transmission is
:math:`(1 - a) T + a`: the dips of a thick sample have flat bottoms at
:math:`a` instead of going black. With ``floor``, the search fits that
floor when the spectrum shows one (see :func:`search_elements`).

An element is flagged ``tentative`` when it was added while the fit was
still poor (reduced :math:`\chi^2` above ``mismatch_chi2``) and lowers
:math:`\chi^2` by less than ``tentative_fraction`` of the first element's
improvement. These are usually the leftovers of a stronger element's
imperfect fit.

Limitations:

- An element with few dips in range can be mistaken for another.
- The greedy order matters when two elements share a dip: the first one
  chosen takes it.
- The amounts :math:`k_j` are rough; use this search to say which
  elements, not their relative amounts.

The spectrum must be on the true energy axis (see
:mod:`nrti_analysis.analysis.energy_calibration`). From the command line,
the search is ``nrti-classify --fit``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize_scalar

from nrti_analysis.analysis.energy_calibration import (
    GridTemplates,
    describe_calibration,
    estimate_scale,
    flight_path,
    rescale,
    time_offset_of,
    trial_scales,
    used_flight_path_of,
)

# The energy range searched, in eV, or None for the whole of the run.
DEFAULT_ENERGY_RANGE = None

# Bins darker than this are left out: ln T of a black dip is only noise.
DEFAULT_MIN_TRANSMISSION = 0.003

# The significance an element must add, in sigma: chi-squared must fall
# by sigma**2 (scaled by the reduced chi-squared when that is above 1).
DEFAULT_SIGMA = 5.0

# The most elements the search adds.
DEFAULT_MAX_ELEMENTS = 6

# An element added while the reduced chi-squared is above this, and that
# improves the fit by less than DEFAULT_TENTATIVE_FRACTION of the first
# element's improvement, is flagged tentative.
DEFAULT_MISMATCH_CHI2 = 3.0
DEFAULT_TENTATIVE_FRACTION = 0.05

# Whether the search fits a floor, the share of the beam that misses the
# sample.
DEFAULT_FLOOR = True

# A floor shows as flat-bottomed dips: it is only fitted when the bins within
# 3 sigma of the darkest span at least this much in ln E. A pointed dip
# leaves too little to tell a floor from a template that misses its depth.
FLOOR_MIN_WIDTH = 0.025

# The share of the bins that must be left once the bottom is left out.
FLOOR_MIN_KEPT = 0.8

# The number of floors the search is run at.
FLOOR_TRIALS = 5


@dataclass
class SearchStep:
    """One element added by the search.

    Attributes:
        element: The element's symbol.
        template: The key of the template (element and thickness) chosen.
        delta_chi2: How much the element lowered the chi-squared.
        amount: The fitted ``k``, the template's optical depth multiplier,
            in the final fit.
        reduced_chi2_before: The reduced chi-squared before it was added.
        tentative: Whether it is probably the leftover of a poor fit of a
            stronger element rather than a real one.
        known: Whether it was given as known, rather than found.
        significance: How much the chi-squared of the final fit rises
            when it is taken out, in sigma (scaled like the threshold).
    """

    element: str
    template: str
    delta_chi2: float
    amount: float
    reduced_chi2_before: float
    tentative: bool = False
    known: bool = False
    significance: float = float("nan")


@dataclass
class TestedElement:
    """An element tested against the final fit.

    Attributes:
        element: The element's (or isotope's) name.
        template: The key of the template (element and thickness) that
            fits best.
        significance: How much it lowers the chi-squared of the final fit,
            in sigma (scaled like the threshold); for an element already in
            the fit, how much the chi-squared rises without it.
        amount: Its fitted ``k``.
        in_fit: Whether it was already in the fit, known or found.
    """

    element: str
    template: str
    significance: float
    amount: float
    in_fit: bool = False


@dataclass
class SearchResult:
    """The outcome of a search.

    Attributes:
        steps: The elements added, in the order they were found.
        reduced_chi2_start: The reduced chi-squared of the baseline alone.
        reduced_chi2_end: The reduced chi-squared of the final fit.
        n_bins: How many bins were fitted.
        chi2_end: The chi-squared of the final fit.
        floor: The share of the beam that reaches the detector without
            passing through the sample (see :func:`search_elements`), 0
            when none was fitted.
        sigma: The significance an element had to add.
        tested: The elements tested against the final fit.
        searched: Whether the search for other elements was run.
    """

    steps: list[SearchStep] = field(default_factory=list)
    reduced_chi2_start: float = float("nan")
    reduced_chi2_end: float = float("nan")
    n_bins: int = 0
    chi2_end: float = float("nan")
    floor: float = 0.0
    sigma: float = DEFAULT_SIGMA
    tested: list[TestedElement] = field(default_factory=list)
    searched: bool = True

    @property
    def elements(self) -> list[str]:
        """The elements in the fit, known or found, without the tentative ones."""
        return [s.element for s in self.steps if not s.tentative]

    @property
    def known(self) -> list[str]:
        """The elements given as known."""
        return [s.element for s in self.steps if s.known]

    @property
    def not_seen(self) -> list[str]:
        """The known elements less significant in the fit than ``sigma``."""
        return [
            s.element for s in self.steps if s.known and s.significance < self.sigma
        ]

    @property
    def found(self) -> list[str]:
        """The elements found by the search, without the tentative ones."""
        return [s.element for s in self.steps if not (s.known or s.tentative)]

    @property
    def seen(self) -> list[str]:
        """The tested elements at least as significant as ``sigma``."""
        return [t.element for t in self.tested if t.significance >= self.sigma]

    @property
    def tentative(self) -> list[str]:
        """The tentative elements."""
        return [s.element for s in self.steps if s.tentative]

    def floor_text(self) -> str:
        """The floor for a summary, e.g. ``', floor 0.08'``, or nothing."""
        return f", floor {self.floor:.3f}" if self.floor > 0 else ""

    def summary(self) -> str:
        """The elements with their chi-squared improvements, e.g. ``Hf(8930) Zr(120)``.

        Known elements come first and tested ones last, with their
        significance, e.g. ``known Au(41σ) Cu(2σ, not seen); Hf(8930);
        tested Zn(7σ)``.
        """

        def significance(name: str, value: float) -> str:
            return f"{name}({value:.0f}σ{', not seen' if value < self.sigma else ''})"

        parts = []
        if self.known:
            known = [
                significance(s.element, s.significance) for s in self.steps if s.known
            ]
            parts.append("known " + " ".join(known))
        if self.searched:
            found = " ".join(
                f"{s.element}({s.delta_chi2:.0f}){'?' if s.tentative else ''}"
                for s in self.steps
                if not s.known
            )
            parts.append(found or ("nothing else" if self.known else "none"))
        if self.tested:
            tested = [significance(t.element, t.significance) for t in self.tested]
            parts.append("tested " + " ".join(tested))
        return "; ".join(parts) or "none"

    def to_dict(self) -> dict:
        """The result as plain values, for JSON."""
        return {
            "elements": self.elements,
            "known": self.known,
            "not_seen": self.not_seen,
            "seen": self.seen,
            "tentative": self.tentative,
            "steps": [
                {
                    k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in asdict(s).items()
                }
                for s in self.steps
            ],
            "reduced_chi2_start": round(self.reduced_chi2_start, 3),
            "reduced_chi2_end": round(self.reduced_chi2_end, 3),
            "n_bins": self.n_bins,
            "chi2_end": round(self.chi2_end, 2),
            "floor": round(self.floor, 4),
            "tested": [
                {
                    k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in asdict(t).items()
                }
                for t in self.tested
            ],
            "searched": self.searched,
        }


# The number of terms of the baseline.
BASELINE_TERMS = 5


def baseline_columns(centres: np.ndarray) -> np.ndarray:
    """The smooth terms of the model, one column each, at the given energies (eV)."""
    log_e = np.log(np.asarray(centres, dtype=float))
    return np.column_stack(
        [np.ones_like(log_e), log_e, log_e**2, log_e**3, 1.0 / np.sqrt(np.exp(log_e))]
    )


class WeightedProblem(NamedTuple):
    """A spectrum set up for the fit in log transmission.

    Attributes:
        used: Which bins are fitted.
        weight: The weight of each fitted bin, the inverse of the error of
            its ``ln T``.
        target: The weighted ``ln T`` of the fitted bins.
        base: The weighted baseline columns.
    """

    used: np.ndarray
    weight: np.ndarray
    target: np.ndarray
    base: np.ndarray

    def column(self, transmission: np.ndarray) -> np.ndarray:
        """The weighted ``ln T`` of a template, on the fitted bins."""
        values = np.asarray(transmission, dtype=float)[self.used]
        return np.log(np.clip(values, 1e-6, None)) * self.weight


def weighted_problem(
    transmission: np.ndarray,
    uncertainty: np.ndarray,
    centres: np.ndarray,
    energy_range: tuple[float, float] | None = DEFAULT_ENERGY_RANGE,
    min_transmission: float = DEFAULT_MIN_TRANSMISSION,
) -> WeightedProblem:
    """Choose the bins of a spectrum to fit, and weight them.

    A bin is fitted when its transmission and error are finite, the error is
    positive, the transmission is above ``min_transmission``, and it is in
    ``energy_range`` (any energy when None).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        used = (
            np.isfinite(transmission)
            & np.isfinite(uncertainty)
            & (uncertainty > 0)
            & (transmission > min_transmission)
        )
        if energy_range is not None:
            used &= (centres >= energy_range[0]) & (centres <= energy_range[1])
    weight = transmission[used] / uncertainty[used]
    target = np.log(transmission[used]) * weight
    base = baseline_columns(centres[used]) * weight[:, None]
    return WeightedProblem(used, weight, target, base)


def search_elements(
    transmission: np.ndarray,
    uncertainty: np.ndarray,
    centres: np.ndarray,
    templates: Mapping[str, np.ndarray],
    *,
    energy_range: tuple[float, float] | None = DEFAULT_ENERGY_RANGE,
    min_transmission: float = DEFAULT_MIN_TRANSMISSION,
    sigma: float = DEFAULT_SIGMA,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    mismatch_chi2: float = DEFAULT_MISMATCH_CHI2,
    tentative_fraction: float = DEFAULT_TENTATIVE_FRACTION,
    floor: bool = DEFAULT_FLOOR,
    known: Sequence[str] = (),
    test: Sequence[str] = (),
    search: bool = True,
) -> SearchResult:
    """Find the elements of one spectrum by forward selection of templates.

    Args:
        transmission: The spectrum, on the true energy axis. Its level
            does not matter.
        uncertainty: The standard error of each bin.
        centres: The bin centres, in eV.
        templates: Transmissions on the same bins, keyed ``'Symbol@...'``
            (as :func:`~nrti_analysis.analysis.energy_calibration.element_templates`
            gives); the symbol is the part before ``@``. Several keys of
            one element are alternative thicknesses, and at most one of
            them is used.
        energy_range: The energies fitted, in eV, or None for every bin.
        min_transmission: Bins below this are left out.
        sigma: The significance an element must add.
        max_elements: The most elements to add.
        mismatch_chi2: The reduced chi-squared above which the fit counts
            as poor, for the tentative flag.
        tentative_fraction: The share of the first element's improvement
            below which an element added to a poor fit is tentative.
        floor: Whether to fit a floor: a share of the beam that misses the
            sample, as where a section only partly covers it, so that its
            dips cannot fall below that share. It is kept only when it
            lowers the chi-squared as much as an element must.
        known: Elements or isotopes (``'Ag-109'``) known to be in the
            sample. They are fitted first, whatever their significance,
            and are not counted in ``max_elements``. Their elements are
            left out of the search.
        test: Elements or isotopes to test: each is added on its own to
            the final fit, and its significance is given.
        search: Whether to search for elements other than the known ones.

    Returns:
        The elements, known then found, with the fit's quality.

    Raises:
        ValueError: If the shapes do not match, there are no templates,
            a known or tested element has none, or too few bins are usable.
    """
    transmission = np.asarray(transmission, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    centres = np.asarray(centres, dtype=float)
    if (
        not (transmission.shape == uncertainty.shape == centres.shape)
        or transmission.ndim != 1
    ):
        raise ValueError(
            "The transmission, uncertainty and centres must be 1D and the same length, "
            f"but they are {transmission.shape}, {uncertainty.shape} and {centres.shape}."
        )
    if not templates:
        raise ValueError("There are no templates to search.")
    keys = list(templates)
    for key in keys:
        if np.shape(templates[key]) != centres.shape:
            raise ValueError(
                f"The template {key!r} has {np.shape(templates[key])} bins, "
                f"but the spectrum has {centres.shape}."
            )
    options = {
        "energy_range": energy_range,
        "min_transmission": min_transmission,
        "sigma": sigma,
        "max_elements": max_elements,
        "mismatch_chi2": mismatch_chi2,
        "tentative_fraction": tentative_fraction,
        "floor": False,  # the searches it runs with each floor
        "known": tuple(known),
        "test": tuple(test),
        "search": search,
    }
    if floor:
        return _search_with_floor(
            transmission, uncertainty, centres, templates, **options
        )
    symbols = np.array([key.split("@")[0] for key in keys])
    missing = [name for name in [*known, *test] if name not in set(symbols)]
    if missing:
        raise ValueError(
            f"There are no templates of the known or tested {', '.join(missing)}: "
            "nothing in the energy range could show it."
        )

    problem = weighted_problem(
        transmission, uncertainty, centres, energy_range, min_transmission
    )
    used, _, target, base = problem
    if used.sum() <= base.shape[1] + len(known) + max_elements + 1:
        raise ValueError(f"Only {int(used.sum())} bins are usable, too few to search.")
    optical = np.vstack([problem.column(templates[k]) for k in keys])
    n_bins = int(used.sum())

    def fit(columns: np.ndarray) -> tuple[float, np.ndarray]:
        coefficients, *_ = np.linalg.lstsq(columns, target, rcond=None)
        residual = target - columns @ coefficients
        return float(residual @ residual), coefficients

    chi2, _ = fit(base)
    result = SearchResult(
        reduced_chi2_start=chi2 / (n_bins - base.shape[1]),
        n_bins=n_bins,
        sigma=sigma,
        searched=search,
    )
    chosen: list[int] = []
    first_gain = None
    # the known elements first, the one that fits best each time
    waiting = list(dict.fromkeys(known))
    while waiting:
        current = np.column_stack([base] + [optical[i] for i in chosen])
        trial_chi2, j = min(
            (fit(np.column_stack([current, optical[j]]))[0], j)
            for j in range(len(keys))
            if symbols[j] in waiting
        )
        n_parameters = base.shape[1] + len(chosen) + 1
        gain = chi2 - trial_chi2
        first_gain = gain if first_gain is None else first_gain
        result.steps.append(
            SearchStep(
                element=str(symbols[j]),
                template=keys[j],
                delta_chi2=gain,
                amount=float("nan"),
                reduced_chi2_before=chi2 / (n_bins - n_parameters + 1),
                known=True,
            )
        )
        waiting.remove(symbols[j])
        chosen.append(j)
        chi2 = trial_chi2
    # an isotope known leaves its element out of the search too
    excluded = {_element(name) for name in known}
    for _ in range(max_elements if search else 0):
        taken = {symbols[i] for i in chosen} | excluded
        current = (
            np.column_stack([base] + [optical[i] for i in chosen]) if chosen else base
        )
        best = None
        for j in range(len(keys)):
            if symbols[j] in taken or _element(symbols[j]) in excluded:
                continue
            trial_chi2, coefficients = fit(np.column_stack([current, optical[j]]))
            if coefficients[-1] <= 0:
                continue
            if best is None or trial_chi2 < best[0]:
                best = (trial_chi2, j)
        if best is None:
            break
        n_parameters = base.shape[1] + len(chosen) + 1
        reduced = best[0] / (n_bins - n_parameters)
        gain = chi2 - best[0]
        if gain < sigma**2 * max(1.0, reduced):
            break
        before = chi2 / (n_bins - n_parameters + 1)
        if first_gain is None:
            first_gain = gain
        tentative = before > mismatch_chi2 and gain < tentative_fraction * first_gain
        result.steps.append(
            SearchStep(
                element=str(symbols[best[1]]),
                template=keys[best[1]],
                delta_chi2=gain,
                amount=float("nan"),
                reduced_chi2_before=before,
                tentative=bool(tentative),
            )
        )
        chosen.append(best[1])
        chi2 = best[0]

    result.reduced_chi2_end = chi2 / (n_bins - base.shape[1] - len(chosen))
    result.chi2_end = chi2
    if chosen:
        columns = [optical[i] for i in chosen]
        _, coefficients = fit(np.column_stack([base] + columns))
        scale = max(1.0, result.reduced_chi2_end)
        for index, (step, k) in enumerate(
            zip(result.steps, coefficients[base.shape[1] :])
        ):
            step.amount = float(k)
            others = columns[:index] + columns[index + 1 :]
            without, _ = fit(np.column_stack([base] + others))
            step.significance = float(np.sqrt(max(without - chi2, 0.0) / scale))
    result.tested = _test_elements(
        dict.fromkeys(test), result, symbols, keys, optical, base, chosen, fit
    )
    return result


def _test_elements(names, result, symbols, keys, optical, base, chosen, fit):
    """Add each name on its own to the final fit, and say how much it adds."""
    scale = max(1.0, result.reduced_chi2_end)
    in_fit = {step.element: step for step in result.steps}
    current = np.column_stack([base] + [optical[i] for i in chosen])
    tested = []
    for name in names:
        if name in in_fit:
            step = in_fit[name]
            tested.append(
                TestedElement(name, step.template, step.significance, step.amount, True)
            )
            continue
        trials = []
        for j in np.flatnonzero(symbols == name):
            trial_chi2, coefficients = fit(np.column_stack([current, optical[j]]))
            trials.append((trial_chi2, j, float(coefficients[-1])))
        trial_chi2, j, amount = min(trials)
        gain = result.chi2_end - trial_chi2 if amount > 0 else 0.0
        tested.append(
            TestedElement(name, keys[j], float(np.sqrt(max(gain, 0.0) / scale)), amount)
        )
    return tested


def _element(name: str) -> str:
    """The element of an element or isotope name: ``'Ag-109'`` gives ``'Ag'``."""
    return str(name).split("-")[0]


def _search_with_floor(
    transmission: np.ndarray,
    uncertainty: np.ndarray,
    centres: np.ndarray,
    templates: Mapping[str, np.ndarray],
    **options,
) -> SearchResult:
    """Search a spectrum with a floor, and keep it if it is significant.

    The measured transmission is ``(1 - a) T + a``, where ``a`` of the beam
    misses the sample; up to the level, which the baseline takes up, the
    floor is then a constant ``a`` taken off the spectrum. It shows as
    flat-bottomed dips, so it is only tried when the bins within 3 sigma of
    the darkest span ``FLOOR_MIN_WIDTH`` in ln E. The floor is at most
    3 sigma above the darkest bin, and the bins within 3 sigma of that are
    left out: with the floor taken off they are noise about zero, and say
    nothing of the sample but where the floor is. The same bins are then
    fitted whatever the floor, and the fit without one is compared on them
    too.

    The search is run at ``FLOOR_TRIALS`` floors up to the highest, and the
    floor of the best is refined for its elements.
    """
    min_transmission = options["min_transmission"]
    plain = search_elements(transmission, uncertainty, centres, templates, **options)
    if not plain.steps:
        return plain
    used = weighted_problem(
        transmission,
        uncertainty,
        centres,
        options["energy_range"],
        min_transmission,
    ).used
    darkest = np.min(transmission[used])
    bottom = used & (transmission < darkest + 3 * uncertainty)
    width = np.sum(np.gradient(np.log(centres))[bottom])
    if width < FLOOR_MIN_WIDTH:
        return plain
    # the noise puts the darkest bin below the floor, which can be up to
    # 3 sigma above it; the bins left are 3 sigma clear of that
    highest = float(darkest + 3 * np.median(uncertainty[bottom]))
    kept = (
        used
        & (transmission - 3 * uncertainty > highest)
        & (transmission - highest > min_transmission)
    )
    if kept.sum() < FLOOR_MIN_KEPT * used.sum():
        # the noise is as deep as the dips: no flat bottom to see
        return plain
    # the same bins whatever the floor
    uncertainty = np.where(kept, uncertainty, np.nan)

    without = search_elements(transmission, uncertainty, centres, templates, **options)
    # the elements chosen depend on the floor (a thinner template suits a
    # deeper floor), so the search is run at a few floors, and the floor is
    # then refined for the elements of the best
    trials = [(without, 0.0)] + [
        (
            search_elements(
                transmission - level, uncertainty, centres, templates, **options
            ),
            level,
        )
        for level in highest * np.linspace(0.2, 1.0, FLOOR_TRIALS)
    ]
    found, level = min(trials, key=lambda trial: trial[0].chi2_end)
    if found.steps:
        chosen = [templates[s.template] for s in found.steps]
        refined = _best_floor(
            transmission, uncertainty, centres, chosen, highest, options
        )
        again = search_elements(
            transmission - refined, uncertainty, centres, templates, **options
        )
        if again.chi2_end < found.chi2_end:
            found, level = again, refined
    n_parameters = BASELINE_TERMS + len(found.steps) + 1
    found.reduced_chi2_end = found.chi2_end / (found.n_bins - n_parameters)
    threshold = options["sigma"] ** 2 * max(1.0, found.reduced_chi2_end)
    if without.chi2_end - found.chi2_end < threshold:
        return plain
    found.floor = level
    found.reduced_chi2_start = without.reduced_chi2_start
    return found


def _best_floor(transmission, uncertainty, centres, chosen, highest, options):
    """The floor, up to ``highest``, that best fits some templates."""

    def chi2(level: float) -> float:
        problem = weighted_problem(
            transmission - level,
            uncertainty,
            centres,
            options["energy_range"],
            options["min_transmission"],
        )
        design = np.column_stack([problem.base, *map(problem.column, chosen)])
        fitted, *_ = np.linalg.lstsq(design, problem.target, rcond=None)
        residual = problem.target - design @ fitted
        return float(residual @ residual)

    grid = np.linspace(0.0, highest, 25)
    values = [chi2(level) for level in grid]
    best = int(np.argmin(values))
    low, high = grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]
    if high > low:
        refined = minimize_scalar(chi2, bounds=(low, high), method="bounded")
        if refined.fun < values[best]:
            return float(refined.x)
    return float(grid[best])


def search_sections(
    path: str | Path | Mapping[str, np.ndarray],
    templates: Mapping[str, np.ndarray],
    *,
    energy_scale: float = 1.0,
    time_offset: float = 0.0,
    skip_open_beam: bool = True,
    sections: Sequence[int] | None = None,
    **options,
) -> list[dict]:
    """Search each section of a saved segmentation.

    Args:
        path: The ``.npz`` file written by ``save_segmentation``, or the
            arrays of ``segmentation_arrays``.
        templates: The candidate transmissions, on the segmentation's bins.
        energy_scale: The recorded energy divided by the true one.
        time_offset: The true time of flight minus the one the energies
            were converted with, in seconds.
        skip_open_beam: Whether to leave out sections flagged open beam.
        sections: The numbers of the sections to search, or None for all.
        **options: Passed to :func:`search_elements`.

    Returns:
        One record per section: its region number, pixels, whether it is
        open beam, and (unless skipped) the fit (``"fit"``, a
        :class:`SearchResult`), or ``"fit_error"`` if it failed.

    Raises:
        ValueError: If a section asked for does not exist.
    """
    from nrti_analysis.analysis.segmentation import load_sections

    data = load_sections(path)
    for required in ("spectra_uncertainties", "x_bins"):
        if required not in data:
            raise KeyError(f"The segmentation has no {required!r}.")
    spectra = np.asarray(data["spectra_samples"], dtype=float)
    errors = np.asarray(data["spectra_uncertainties"], dtype=float)
    open_beam = np.asarray(data["open_beam"], dtype=bool)
    pixels = np.asarray(data["region_pixels"], dtype=int)
    edges = np.asarray(data["x_bins"], dtype=float)
    centres = segmentation_centres(edges)
    wanted = set(range(len(spectra)) if sections is None else sections)
    unknown = sorted(wanted - set(range(len(spectra))))
    if unknown:
        raise ValueError(
            f"There is no section {', '.join(map(str, unknown))}; the sections "
            f"are 0 to {len(spectra) - 1}."
        )
    if energy_scale != 1.0 or time_offset != 0.0:
        used = used_flight_path_of(data)
        # rescale works in meV
        spectra = rescale(spectra, 1000.0 * centres, energy_scale, time_offset, used)
        errors = rescale(errors, 1000.0 * centres, energy_scale, time_offset, used)
    records = []
    for region, (spectrum, error) in enumerate(zip(spectra, errors)):
        record = {
            "region": region,
            "pixels": int(pixels[region]),
            "open_beam": bool(open_beam[region]),
        }
        if region in wanted and not (skip_open_beam and open_beam[region]):
            try:
                record["fit"] = search_elements(
                    spectrum, error, centres, templates, **options
                )
            except ValueError as exc:
                record["fit_error"] = str(exc)
        records.append(record)
    return records


def segmentation_centres(edges: np.ndarray) -> np.ndarray:
    """The bin centres in eV of a segmentation's ``x_bins`` (which are in meV)."""
    edges = np.asarray(edges, dtype=float)
    return np.sqrt(edges[1:] * edges[:-1]) / 1000.0


def main(argv: Sequence[str] | None = None) -> int:
    """Search the sections of one or more segmentations for their elements."""
    parser = argparse.ArgumentParser(
        description="Find the elements of each section of a segmentation by a greedy "
        "fit of ENDF templates of every candidate element.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--segmentation", required=True, nargs="+", type=Path)
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=None,
        help="The elements to try (default: every element that could be seen in "
        "the run's energy range).",
    )
    parser.add_argument(
        "--flight-path",
        type=float,
        nargs="+",
        default=None,
        help="The true flight path of each run in metres (one for all, or one per file). "
        "Without it, each run's scale is found from its own dips.",
    )
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Use the energy axis as recorded (ignored with --flight-path).",
    )
    parser.add_argument(
        "--time-offset",
        action="store_true",
        help="Fit a time offset with the energy scale.",
    )
    parser.add_argument(
        "--used-flight-path",
        type=float,
        default=None,
        help="The flight path the runs were converted to energy with, in metres "
        "(default: the one saved with each segmentation).",
    )
    parser.add_argument(
        "--known",
        nargs="+",
        default=[],
        metavar="ELEMENT",
        help="Elements or isotopes (Ag-109) known to be in the sample: they are "
        "fitted first, and the search looks for others.",
    )
    parser.add_argument(
        "--test",
        nargs="+",
        default=[],
        metavar="ELEMENT",
        help="Elements or isotopes to test: each is added on its own to the fit, "
        "and its significance is given.",
    )
    parser.add_argument(
        "--search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Search for elements other than the known ones.",
    )
    parser.add_argument(
        "--sections",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="Search only these sections (default: all).",
    )
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--max-elements", type=int, default=DEFAULT_MAX_ELEMENTS)
    parser.add_argument(
        "--floor",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_FLOOR,
        help="Fit a floor, the share of the beam that misses the sample.",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="A JSON file of the results."
    )
    args = parser.parse_args(argv)
    if args.flight_path is not None and len(args.flight_path) not in (
        1,
        len(args.segmentation),
    ):
        parser.error("give one --flight-path, or one per segmentation file")

    templates_of = GridTemplates(args.candidates, extra=args.known + args.test)

    results = {}
    for index, path in enumerate(args.segmentation):
        scale, offset = 1.0, 0.0
        try:
            used = args.used_flight_path or used_flight_path_of(path)
            offset = time_offset_of(path)
            templates, _generator = templates_of.of_segmentation(path)
            if args.flight_path is not None:
                length = args.flight_path[0 if len(args.flight_path) == 1 else index]
                scale = (used / length) ** 2
            elif not args.no_calibrate:
                with np.load(path) as data:
                    estimate = estimate_scale(
                        np.asarray(data["spectra_samples"], dtype=float),
                        np.asarray(data["spectra_uncertainties"], dtype=float),
                        1000.0 * segmentation_centres(data["x_bins"]),
                        templates,
                        scales=trial_scales(used),
                        used_flight_path=used,
                        skip=np.asarray(data["open_beam"], dtype=bool),
                        fit_time_offset=args.time_offset,
                        time_offset=offset,
                    )
                scale, offset = estimate.scale, estimate.time_offset
            records = search_sections(
                path,
                templates,
                energy_scale=scale,
                time_offset=offset,
                sigma=args.sigma,
                max_elements=args.max_elements,
                floor=args.floor,
                known=args.known,
                test=args.test,
                search=args.search,
                sections=args.sections,
            )
        except (OSError, KeyError, ValueError) as exc:
            print(f"Error: {path}: {exc}", file=sys.stderr)
            return 1
        print(f"\n{path.name}: {describe_calibration(scale, offset, used)}")
        for record in records:
            head = f"  section {record['region']} ({record['pixels']} px)"
            if "fit" in record:
                found = record["fit"]
                print(
                    f"{head}: {found.summary()}   [reduced chi2 "
                    f"{found.reduced_chi2_start:.1f} -> {found.reduced_chi2_end:.1f}"
                    f"{found.floor_text()}]"
                )
                record["fit"] = found.to_dict()
            elif "fit_error" in record:
                print(f"{head}: {record['fit_error']}")
            else:
                print(f"{head}: open beam")
        results[str(path)] = {
            "energy_scale": round(scale, 5),
            "flight_path": round(flight_path(scale, used), 4),
            "time_offset": offset,
            "sections": records,
        }
    print(
        "\n(? = tentative: probably the leftover of a stronger element's imperfect fit)"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
