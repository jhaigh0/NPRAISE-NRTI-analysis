r"""Check whether the elements a fit found have their natural isotopes.

The isotopes of an element have their resonances at different energies, so a
spectrum can say not only which elements a sample holds but in what isotopic
proportions. The fit uses each element's natural composition. To check it,
the search is run again with the isotopes of the elements it found added to
the candidates, each isotope at the thicknesses of its element, so that an
isotope can be chosen on its own, next to or instead of its element.

When the composition is not natural, the first fit is often padded out with
other elements whose dips patch the mismatch, and the second search drops
them. So the second search is compared with the better of the first fit and
itself with the element's isotopes swapped back for the element. The
composition is **not natural** only when the isotopes both

- lowers :math:`\chi^2` by more than :math:`\sigma^2` times the reduced
  :math:`\chi^2` (at least 1), the rule the fit uses to add an element; and
- at least halves it: the isotopes explain more of the spectrum than is left
  unexplained.

The second test keeps a template that does not match the measured dips
exactly from being taken for an enrichment. When only the first holds, the
result is **unclear**; when the second search chooses none of the element's
isotopes, or neither holds, the composition is consistent with **natural**.

The atoms of each isotope add up over the templates of the element and of
its isotopes that the second search chose, the element's split in its
natural proportions. Their shares are as rough as the fit's amounts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from nrti_analysis.analysis.element_search import (
    DEFAULT_ENERGY_RANGE,
    DEFAULT_MIN_TRANSMISSION,
    DEFAULT_SIGMA,
    SearchResult,
    search_elements,
    segmentation_centres,
    weighted_problem,
)
from nrti_analysis.analysis.energy_calibration import rescale, used_flight_path_of
from nrti_analysis.endf_data.templates import (
    element_isotopes,
    isotope_name,
    isotopic_abundances,
)

__all__ = [
    "MIN_IMPROVEMENT",
    "IsotopeCheck",
    "IsotopeTemplates",
    "check_isotopes",
    "check_sections",
    "isotopes_of",
    "natural_isotopes",
]

# The share of the natural composition's chi-squared that fitting the
# isotopes must remove for the composition to count as not natural.
MIN_IMPROVEMENT = 0.5

NATURAL = "natural"
NOT_NATURAL = "not natural"
UNCLEAR = "unclear"


@dataclass
class IsotopeCheck:
    """The isotopic composition of one element of one section.

    Attributes:
        element: The element's symbol.
        isotopes: Its isotopes with resonances in the run's range.
        fractions: The share of the atoms of each, among those isotopes.
        natural: The natural share of each, among those isotopes.
        not_measured: The element's other isotopes, which have no
            resonances in range.
        chi2_natural: The chi-squared with the element natural: the second
            search's fit with the element's isotopes swapped back for it,
            or the first fit if that is lower.
        chi2_isotopes: The chi-squared of the search with the isotopes.
        threshold: How much the isotopes had to lower the chi-squared to be
            significant.
        not_needed: The elements of the fit that the search with the
            isotopes left out.
        refit: The search with the isotopes.
    """

    element: str
    isotopes: list[str]
    fractions: list[float]
    natural: list[float]
    not_measured: list[str] = field(default_factory=list)
    chi2_natural: float = 0.0
    chi2_isotopes: float = 0.0
    threshold: float = 0.0
    not_needed: list[str] = field(default_factory=list)
    refit: SearchResult | None = None

    @property
    def delta_chi2(self) -> float:
        """How much fitting the isotopes lowered the chi-squared."""
        return max(self.chi2_natural - self.chi2_isotopes, 0.0)

    @property
    def verdict(self) -> str:
        """``'natural'``, ``'not natural'`` or ``'unclear'``."""
        if self.delta_chi2 < self.threshold:
            return NATURAL
        if self.delta_chi2 >= MIN_IMPROVEMENT * self.chi2_natural:
            return NOT_NATURAL
        return UNCLEAR

    @property
    def is_natural(self) -> bool:
        """Whether the composition is consistent with the natural one."""
        return self.verdict == NATURAL

    def summary(self) -> str:
        """The check as one line of text."""
        head = f"isotopes of {self.element}:"
        if self.verdict == NATURAL:
            return f"{head} natural"
        if self.verdict == UNCLEAR:
            return (
                f"{head} unclear: fitting them lowers χ² from "
                f"{self.chi2_natural:.0f} to {self.chi2_isotopes:.0f}, too little "
                "to tell an enrichment from a poor fit"
            )
        shares = ", ".join(
            f"{name} {_percent(f)}" for name, f in zip(self.isotopes, self.fractions)
        )
        line = (
            f"{head} {shares} (natural "
            f"{', '.join(_percent(f) for f in self.natural)}): not natural "
            f"(χ² {self.chi2_natural:.0f} -> {self.chi2_isotopes:.0f})"
        )
        if self.not_needed:
            line += f"; with them, {', '.join(self.not_needed)} not needed"
        return line

    def to_dict(self) -> dict:
        """The check as plain values, for JSON."""
        return {
            "verdict": self.verdict,
            "isotopes": self.isotopes,
            "fractions": [round(f, 4) for f in self.fractions],
            "natural": [round(f, 4) for f in self.natural],
            "not_measured": self.not_measured,
            "chi2_natural": round(self.chi2_natural, 2),
            "chi2_isotopes": round(self.chi2_isotopes, 2),
            "threshold": round(self.threshold, 2),
            "not_needed": self.not_needed,
            "refit": None if self.refit is None else self.refit.to_dict(),
        }


def _percent(share: float) -> str:
    return (
        f"{100 * share:.1f} %" if share < 0.1 or share > 0.9 else f"{100 * share:.0f} %"
    )


def natural_isotopes(element: str) -> dict[str, float]:
    """The naturally occurring isotopes of an element and their abundances.

    Returns:
        The isotopes by name, e.g. ``'Ag-107'``, with their share of the
        element's atoms, in order of mass.
    """
    masses = element_isotopes(element)
    abundances = isotopic_abundances(element, masses)
    total = sum(abundances.values())
    return {isotope_name(element, m): abundances[m] / total for m in masses}


def check_isotopes(
    transmission: np.ndarray,
    uncertainty: np.ndarray,
    centres: np.ndarray,
    result: SearchResult,
    templates: Mapping[str, np.ndarray],
    isotope_transmission: Callable[[Sequence[str], Sequence[float]], np.ndarray],
    seen: Callable[[str], bool],
    *,
    sigma: float = DEFAULT_SIGMA,
    **options,
) -> dict[str, IsotopeCheck]:
    """Check the isotopes of each element a fit of one spectrum found.

    Args:
        transmission: The spectrum, on the true energy axis.
        uncertainty: Its standard error.
        centres: The bin centres, in eV.
        result: The fit of the spectrum
            (:func:`~nrti_analysis.analysis.element_search.search_elements`).
        templates: The templates the fit used, keyed ``'Symbol@density'``.
        isotope_transmission: The transmission, on the same bins, of some
            isotopes (by name) together, each at a density in atoms per
            barn.
        seen: Whether an isotope has resonances in the run's range at all.
        sigma: As in the fit.
        **options: The fit's other options, passed to
            :func:`~nrti_analysis.analysis.element_search.search_elements`.

    Returns:
        A check for each element found (not the tentative ones) with at
        least two isotopes with resonances in range, by symbol.
    """
    checked = {}
    added = {}
    for step in result.steps:
        # an isotope given as known is already a choice of isotopes
        if (
            step.tentative
            or step.amount <= 0
            or _element_of(step.element) != step.element
        ):
            continue
        natural = natural_isotopes(step.element)
        measured = [name for name in natural if seen(name)]
        if len(measured) < 2:
            continue
        checked[step.element] = (natural, measured)
        for key in templates:
            symbol, _, density = key.partition("@")
            if symbol == step.element:
                for name in measured:
                    added[f"{name}@{density}"] = isotope_transmission(
                        [name], [float(density)]
                    )
    if not checked:
        return {}

    candidates = {**templates, **added}
    refit = search_elements(
        transmission, uncertainty, centres, candidates, sigma=sigma, **options
    )
    problem = weighted_problem(
        np.asarray(transmission, dtype=float) - refit.floor,
        np.asarray(uncertainty, dtype=float),
        np.asarray(centres, dtype=float),
        options.get("energy_range", DEFAULT_ENERGY_RANGE),
        options.get("min_transmission", DEFAULT_MIN_TRANSMISSION),
    )
    threshold = sigma**2 * max(1.0, refit.reduced_chi2_end)
    kept = {_element_of(s.element) for s in refit.steps}
    not_needed = [
        e for e in dict.fromkeys(s.element for s in result.steps) if e not in kept
    ]

    checks = {}
    for element, (natural, measured) in checked.items():
        atoms = _atoms(refit, element, natural)
        picked = any(s.element in natural for s in refit.steps)
        # what the element's own isotopes add: the second fit with them
        # swapped back for the element, or the first fit if that is better
        chi2_natural = result.chi2_end
        if picked:
            swapped = [
                templates[f"{element}@{s.template.split('@')[-1]}"]
                if s.element in natural
                else candidates[s.template]
                for s in refit.steps
            ]
            chi2_natural = min(chi2_natural, _chi2(problem, swapped))
        total = sum(atoms[name] for name in measured)
        natural_total = sum(natural[name] for name in measured)
        checks[element] = IsotopeCheck(
            element=element,
            isotopes=measured,
            fractions=[
                atoms[name] / total if total > 0 else natural[name] / natural_total
                for name in measured
            ],
            natural=[natural[name] / natural_total for name in measured],
            not_measured=[name for name in natural if name not in measured],
            chi2_natural=float(chi2_natural),
            chi2_isotopes=float(refit.chi2_end if picked else chi2_natural),
            threshold=float(threshold),
            not_needed=not_needed if picked else [],
            refit=refit,
        )
    return checks


def _chi2(problem, transmissions: Sequence[np.ndarray]) -> float:
    """The chi-squared of the baseline and some templates, fitted as the search does."""
    design = np.column_stack(
        [problem.base, *(problem.column(t) for t in transmissions)]
    )
    fitted, *_ = np.linalg.lstsq(design, problem.target, rcond=None)
    residual = problem.target - design @ fitted
    return float(residual @ residual)


def _element_of(symbol: str) -> str:
    """The element of a template's symbol, an element or an isotope."""
    return symbol.split("-")[0]


def _atoms(
    refit: SearchResult, element: str, natural: Mapping[str, float]
) -> dict[str, float]:
    """The atoms per barn of each isotope of an element in a fit.

    A template of the element counts for each isotope in its natural share.
    """
    atoms = dict.fromkeys(natural, 0.0)
    for step in refit.steps:
        amount = max(step.amount, 0.0) * float(step.template.split("@")[-1])
        if step.element == element:
            for name, share in natural.items():
                atoms[name] += share * amount
        elif step.element in atoms:
            atoms[step.element] += amount
    return atoms


def check_sections(
    source,
    records: Sequence[dict],
    templates: Mapping[str, np.ndarray],
    isotope_transmission: Callable[[Sequence[str], Sequence[float]], np.ndarray],
    seen: Callable[[str], bool],
    *,
    energy_scale: float = 1.0,
    time_offset: float = 0.0,
    **options,
) -> list[dict]:
    """Check the isotopes of the elements found in each section.

    Args:
        source: The segmentation (``.npz`` file or arrays) the fit was run on.
        records: The fit's records, one per section
            (:func:`~nrti_analysis.analysis.element_search.search_sections`).
        templates: The templates the fit used.
        isotope_transmission: As in :func:`check_isotopes`.
        seen: As in :func:`check_isotopes`.
        energy_scale: The recorded energy divided by the true one.
        time_offset: The true time of flight minus the one the energies
            were converted with, in seconds.
        **options: Passed to :func:`check_isotopes`.

    Returns:
        The records, each with the checks of its elements under
        ``"isotopes"`` (by element) when it has any.
    """
    from nrti_analysis.analysis.segmentation import load_sections

    data = load_sections(source)
    spectra = np.asarray(data["spectra_samples"], dtype=float)
    errors = np.asarray(data["spectra_uncertainties"], dtype=float)
    centres = segmentation_centres(data["x_bins"])
    if energy_scale != 1.0 or time_offset != 0.0:
        used = used_flight_path_of(data)
        # rescale works in meV
        spectra = rescale(spectra, 1000.0 * centres, energy_scale, time_offset, used)
        errors = rescale(errors, 1000.0 * centres, energy_scale, time_offset, used)
    checked = []
    for record in records:
        record = dict(record)
        found = record.get("fit")
        if isinstance(found, SearchResult) and found.elements:
            region = record["region"]
            checks = check_isotopes(
                spectra[region],
                errors[region],
                centres,
                found,
                templates,
                isotope_transmission,
                seen,
                **options,
            )
            if checks:
                record["isotopes"] = checks
        checked.append(record)
    return checked


def isotopes_of(elements: Sequence[str]) -> list[str]:
    """The isotopes of some elements that can be checked, by name.

    These are the naturally occurring isotopes of each element that has more
    than one. Isotope names among the elements are passed over.
    """
    names = []
    for element in dict.fromkeys(elements):
        if _element_of(element) != element:
            continue
        natural = natural_isotopes(element)
        if len(natural) > 1:
            names.extend(natural)
    return names


class IsotopeTemplates:
    """The isotopes of some elements, on a run's energy bins.

    Args:
        x_bins: The edges of the run's energy bins, in meV.
        elements: The elements whose isotopes are wanted.
        instrument: The instrument whose resolution the templates have.
        flight_path: The flight path the run was converted with, in metres.
    """

    def __init__(
        self,
        x_bins: np.ndarray,
        elements: Sequence[str],
        *,
        instrument=None,
        flight_path: float | None = None,
    ):
        from nrti_analysis.analysis.synthesize import SyntheticGenerator
        from nrti_analysis.instrument import get_instrument

        self.names = isotopes_of(elements)
        self._seen: dict[str, bool] = {}
        self.generator = None
        if self.names:
            instrument = get_instrument(instrument)
            self.generator = SyntheticGenerator.from_grid(
                x_bins,
                self.names,
                instrument=instrument,
                flight_path=flight_path,
                flux=instrument.flux,
            )

    def transmission(self, names: Sequence[str], densities: Sequence[float]):
        """The transmission of some isotopes together, at densities in atoms/barn."""
        return self.generator.transmission(list(names), list(densities))

    def seen(self, name: str) -> bool:
        """Whether an isotope has resonances that could be seen in the run's range."""
        if name not in self._seen:
            self._seen[name] = (
                name in self.names
                and self.generator.visible_density_range(name) is not None
            )
        return self._seen[name]


def plain_checks(checks: Mapping[str, IsotopeCheck]) -> dict:
    """A section's isotope checks as plain values, for JSON."""
    return {element: check.to_dict() for element, check in checks.items()}
