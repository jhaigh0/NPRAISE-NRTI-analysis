r"""Check whether the elements a fit found have their natural isotopes.

The isotopes of an element have their resonances at different energies, so a
spectrum can say not only which elements a sample holds but in what isotopic
proportions. For each element the fit found, the section is fitted twice,
with the other elements found held in the model:

- **A**, the natural composition: :math:`k \ln T(N)`, the transmission of
  the isotopes together in their natural proportions;
- **B**, the isotopes apart: :math:`\sum_i k_i \ln T_i(N_i)`, with every
  :math:`k_i \ge 0`.

Both start at the element's amount from the fit, with each isotope at its
natural share :math:`N_i = a_i N`, so :math:`k_i = 1` for every isotope is
the natural composition. Deep dips saturate, so in both models the templates
are remade once at the fitted amounts, and the two then differ only in the
isotopes' proportions. The atoms per barn of isotope :math:`i` are
:math:`k_i N_i`, and their shares are the isotopic composition.

Only the isotopes this spectrum can measure are fitted apart: those whose
dips, if they made up the whole element, would stand :math:`\sigma` above
the noise. The others are kept together in their natural proportions, so B
still holds A, and get no share.

The composition is **not natural** only when B both

- lowers :math:`\chi^2` by more than :math:`\sigma^2` times the reduced
  :math:`\chi^2` (at least 1), the rule the fit uses to add an element; and
- at least halves it: the isotopes explain more of the spectrum than is left
  unexplained.

The second test keeps a template that does not match the measured dips
exactly from being taken for an enrichment. When only the first holds, the
result is **unclear**; otherwise the composition is consistent with
**natural**.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import lsq_linear

from nrti_analysis.analysis.element_search import (
    DEFAULT_ENERGY_RANGE,
    DEFAULT_MIN_TRANSMISSION,
    DEFAULT_SIGMA,
    SearchResult,
    WeightedProblem,
    segmentation_centres,
    weighted_problem,
)
from nrti_analysis.analysis.energy_calibration import rescale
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
# isotopes apart must remove for the composition to count as not natural.
MIN_IMPROVEMENT = 0.5

NATURAL = "natural"
NOT_NATURAL = "not natural"
UNCLEAR = "unclear"


@dataclass
class IsotopeCheck:
    """The isotopic composition of one element of one section.

    Attributes:
        element: The element's symbol.
        isotopes: The isotopes this spectrum can measure.
        fractions: The share of the atoms of each, among those measured.
        errors: The one-sigma uncertainty of each share, NaN when the fit
            cannot say.
        natural: The natural share of each, among those measured.
        not_measured: The element's other isotopes, whose dips are too weak
            in this range to measure.
        chi2_natural: The chi-squared with the natural composition.
        chi2_isotopes: The chi-squared with the measured isotopes apart.
        threshold: How much the isotopes had to lower the chi-squared to be
            significant.
    """

    element: str
    isotopes: list[str]
    fractions: list[float]
    errors: list[float]
    natural: list[float]
    not_measured: list[str] = field(default_factory=list)
    chi2_natural: float = 0.0
    chi2_isotopes: float = 0.0
    threshold: float = 0.0

    @property
    def delta_chi2(self) -> float:
        """How much fitting the isotopes apart lowered the chi-squared."""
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
                f"{head} unclear: fitting them apart lowers χ² from "
                f"{self.chi2_natural:.0f} to {self.chi2_isotopes:.0f}, too little "
                "to tell an enrichment from a poor fit"
            )
        line = (
            f"{head} {self._shares()} (natural "
            f"{', '.join(_percent(f) for f in self.natural)}): not natural "
            f"(χ² {self.chi2_natural:.0f} -> {self.chi2_isotopes:.0f})"
        )
        if self.not_measured:
            line += f"; too weak to measure: {', '.join(self.not_measured)}"
        return line

    def _shares(self) -> str:
        return ", ".join(
            f"{name} {_percent(f)}"
            + (f" ± {_percent(e)}" if np.isfinite(e) and e < 0.5 else " ± —")
            for name, f, e in zip(self.isotopes, self.fractions, self.errors)
        )

    def to_dict(self) -> dict:
        """The check as plain values, for JSON."""
        return {
            "verdict": self.verdict,
            "isotopes": self.isotopes,
            "fractions": [round(f, 4) for f in self.fractions],
            "errors": [round(e, 4) if np.isfinite(e) else None for e in self.errors],
            "natural": [round(f, 4) for f in self.natural],
            "not_measured": self.not_measured,
            "chi2_natural": round(self.chi2_natural, 2),
            "chi2_isotopes": round(self.chi2_isotopes, 2),
            "threshold": round(self.threshold, 2),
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
    energy_range: tuple[float, float] | None = DEFAULT_ENERGY_RANGE,
    min_transmission: float = DEFAULT_MIN_TRANSMISSION,
    sigma: float = DEFAULT_SIGMA,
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
        energy_range: As in the fit.
        min_transmission: As in the fit.
        sigma: The significance an isotope's dips must have to be measured,
            and the isotopes together to count as not natural.

    Returns:
        A check for each element found (not the tentative ones) with at
        least two isotopes this spectrum can measure, by symbol.
    """
    problem = weighted_problem(
        np.asarray(transmission, dtype=float),
        np.asarray(uncertainty, dtype=float),
        np.asarray(centres, dtype=float),
        energy_range,
        min_transmission,
    )
    steps = list(result.steps)
    columns = {s.template: problem.column(templates[s.template]) for s in steps}
    checks = {}
    for step in steps:
        if step.tentative or step.amount <= 0:
            continue
        natural = natural_isotopes(step.element)
        if sum(seen(name) for name in natural) < 2:
            continue
        others = [columns[s.template] for s in steps if s is not step]
        check = _check_element(
            problem,
            step.element,
            others,
            float(step.template.split("@")[-1]) * step.amount,
            natural,
            seen,
            isotope_transmission,
            sigma,
        )
        if check is not None:
            checks[step.element] = check
    return checks


def _check_element(
    problem: WeightedProblem,
    element: str,
    others: Sequence[np.ndarray],
    amount: float,
    natural: Mapping[str, float],
    seen: Callable[[str], bool],
    isotope_transmission: Callable[[Sequence[str], Sequence[float]], np.ndarray],
    sigma: float,
) -> IsotopeCheck | None:
    """Fit one element's isotopes together and apart, and compare."""
    names = list(natural)
    shares = np.array([natural[name] for name in names])

    # A: the natural composition, remade once at its fitted amount
    for refit in range(2):
        natural_column = problem.column(isotope_transmission(names, shares * amount))
        chi2_natural, k = _bounded_fit(problem, [natural_column, *others])
        if refit == 0 and k[0] > 0:
            amount *= k[0]

    # the isotopes this spectrum can measure: those whose dips, were they
    # the whole element, would stand sigma above the noise
    measured = [
        name
        for name in names
        if seen(name)
        and _significance(problem, isotope_transmission([name], [amount])) >= sigma
    ]
    if len(measured) < 2:
        return None
    rest = [name for name in names if name not in measured and natural[name] > 0]

    # B: the measured isotopes apart, each remade once at its fitted amount;
    # the rest together in their natural proportions, so that B holds A
    densities = np.array([natural[name] * amount for name in measured])
    rest_amount = amount
    for refit in range(2):
        columns = [
            problem.column(isotope_transmission([name], [density]))
            for name, density in zip(measured, densities)
        ]
        if rest:
            columns.append(
                problem.column(
                    isotope_transmission(
                        rest, [natural[name] * rest_amount for name in rest]
                    )
                )
            )
        chi2, k = _bounded_fit(problem, [*columns, *others])
        scales = k[: len(measured)]
        if refit == 0:
            densities = np.where(scales > 0, scales * densities, densities)
            if rest and k[len(measured)] > 0:
                rest_amount *= k[len(measured)]
    atoms = scales * densities
    total = atoms.sum()
    if total <= 0:
        return None

    n_parameters = problem.base.shape[1] + len(columns) + len(others)
    reduced = chi2 / max(problem.target.size - n_parameters, 1)
    errors = _share_errors(problem, [*columns, *others], densities, atoms, reduced)
    natural_total = sum(natural[name] for name in measured)
    return IsotopeCheck(
        element=element,
        isotopes=measured,
        fractions=[float(a / total) for a in atoms],
        errors=[float(e) for e in errors],
        natural=[natural[name] / natural_total for name in measured],
        not_measured=[name for name in names if name not in measured],
        chi2_natural=float(chi2_natural),
        chi2_isotopes=float(chi2),
        threshold=float(sigma**2 * max(1.0, reduced)),
    )


def _significance(problem: WeightedProblem, transmission: np.ndarray) -> float:
    """How many sigma a template's shape stands above the noise, beyond the baseline."""
    column = problem.column(transmission)
    fitted, *_ = np.linalg.lstsq(problem.base, column, rcond=None)
    return float(np.linalg.norm(column - problem.base @ fitted))


def _bounded_fit(
    problem: WeightedProblem, columns: Sequence[np.ndarray]
) -> tuple[float, np.ndarray]:
    """Fit the baseline freely and the templates with non-negative amounts.

    Returns:
        The chi-squared, and the amounts of the templates.
    """
    n_base = problem.base.shape[1]
    design = np.column_stack([problem.base, *columns])
    lower = np.r_[np.full(n_base, -np.inf), np.zeros(len(columns))]
    fitted = lsq_linear(design, problem.target, bounds=(lower, np.inf))
    residual = problem.target - design @ fitted.x
    return float(residual @ residual), fitted.x[n_base:]


def _share_errors(
    problem: WeightedProblem,
    columns: Sequence[np.ndarray],
    densities: np.ndarray,
    atoms: np.ndarray,
    reduced: float,
) -> np.ndarray:
    """The uncertainties of the isotopes' shares, from the fit's covariance.

    The atoms of isotope ``i`` are its fitted ``k_i`` times the density its
    template was made at, so their covariance is that of the ``k_i`` scaled
    by the densities. They are NaN when the fit cannot pin the shares down.
    """
    n_base = problem.base.shape[1]
    n_isotopes = densities.size
    design = np.column_stack([problem.base, *columns])
    normal = design.T @ design
    if np.linalg.cond(normal) > 1e12:
        return np.full(n_isotopes, np.nan)
    covariance = np.linalg.inv(normal) * max(1.0, reduced)
    block = covariance[n_base : n_base + n_isotopes, n_base : n_base + n_isotopes]
    atoms_covariance = block * np.outer(densities, densities)
    total = atoms.sum()
    gradient = (np.eye(n_isotopes) * total - atoms[:, None]) / total**2
    variance = np.einsum("ij,jk,ik->i", gradient, atoms_covariance, gradient)
    return np.sqrt(np.clip(variance, 0.0, None))


def check_sections(
    source,
    records: Sequence[dict],
    templates: Mapping[str, np.ndarray],
    isotope_transmission: Callable[[Sequence[str], Sequence[float]], np.ndarray],
    seen: Callable[[str], bool],
    *,
    energy_scale: float = 1.0,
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
    if energy_scale != 1.0:
        spectra = rescale(spectra, centres, energy_scale)
        errors = rescale(errors, centres, energy_scale)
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
    than one.
    """
    names = []
    for element in dict.fromkeys(elements):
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
