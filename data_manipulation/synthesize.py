"""Generate synthetic neutron spectra from the ENDF cross-sections.

The measured spectra are expensive: every sample needs a run on the
instrument, and there are only a handful of standards. A classifier
trained on them would see a few dozen examples per element, which is
not enough to train a network and not enough to cover the compositions
that matter.

This module generates spectra from theory instead. The cross-section of
an element comes from the ENDF database, reconstructed from the resolved
resonance parameters and broadened with the resolution of the
instrument. The spectrum of a sample is then the transmission law

.. math::

    T(E) = \\exp\\left(-\\sum_i c_i \\sigma_i(E)\\right)

with the counts of the sample and the background added on top, and
Poisson noise applied to the result.

Two things make the synthetic spectra look like the measured ones
rather than like the cross-sections:

* the **transmission law** is applied, so the resonances appear as dips
  in the same way as they do in the data, and
* the **brightness** of each spectrum is set from the measured data, so
  the synthetic spectra sit at the same level as the real ones.

The generator is deliberately close to the fitting code in
:mod:`data_manipulation.fit_endf`, so that a spectrum generated here
and a spectrum fitted there are described by the same physics.

Example::

    from data_manipulation.synthesize import (
        SyntheticGenerator,
        SynthesisConfig,
    )

    generator = SyntheticGenerator.from_dictionary("dictionary.npz")
    spectra = generator.generate("Ag", n_samples=100, seed=0)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from data_manipulation.dictionary import Dictionary
from data_manipulation.fit_endf import (
    DEFAULT_DETECTOR_WIDTH,
    DEFAULT_FLIGHT_PATH,
    DEFAULT_MODERATOR_PULSE,
    DEFAULT_REBIN_WIDTH,
    DEFAULT_SAMPLE_TEMPERATURE,
    DEFAULT_TIME_BIN,
    _broaden_with_sigmas,
    _doppler_resolution,
    _flight_resolution,
    _rebin_resolution,
)
from endf_database_util.templates import (
    TemplateSet,
    build_fine_templates,
)

__all__ = [
    "SynthesisConfig",
    "SynthesisResult",
    "SyntheticGenerator",
    "main",
]

# The range of the areal density of the synthetic samples, in atoms per
# barn. The lower end is a sample so thin that the dips are barely
# visible and the upper end is one so thick that they saturate. The
# range is set from the densities that the measured standards need,
# which run from about 5e-6 for the thinnest to about 8.5e-3 for the
# thickest.
DEFAULT_DENSITY_RANGE = (5.0e-6, 1.0e-2)

# The range of the number of counts per bin of the synthetic spectra.
# The measured standards have between about 380 and 70000 counts per
# bin, and the noise depends on this number, so it is varied rather
# than fixed.
DEFAULT_COUNT_RANGE = (300.0, 30000.0)

# The range of the brightness of the synthetic spectra, as a multiplier
# on the brightness of the measured spectrum of the same element. The
# brightness is a nuisance parameter of the measurement, so it is
# varied to stop the classifier from relying on it.
DEFAULT_BRIGHTNESS_RANGE = (0.7, 1.4)

# The width, in bins, of the running median used to smooth the
# correction that is applied to the ENDF cross-section. The correction
# is the difference between the optical depth of the measured spectrum
# and the optical depth of the best fit ENDF model, and it is smoothed
# because the difference is noisy where the model is small.
DEFAULT_CORRECTION_WINDOW = 61


@dataclass
class SynthesisConfig:
    """How the synthetic spectra are made.

    Attributes:
        density_range: The range of the areal density of the sample, in
            atoms per barn, drawn log-uniformly for each spectrum.
        count_range: The range of the number of counts per bin, drawn
            log-uniformly for each spectrum.
        brightness_range: The range of the brightness of the spectrum,
            as a multiplier on the brightness of the measured spectrum
            of the same element.
        detector_width: The relative Gaussian width of the detector.
        flight_path: The distance from the moderator to the detector, in
            metres.
        time_bin: The width of a time-of-flight bin, in seconds.
        rebin_width: The relative width of the analysis grid.
        moderator_pulse: The width of the initial neutron pulse, in
            seconds.
        temperature: The temperature of the sample, in kelvin, for the
            Doppler broadening.
        refinement: How many times finer than the measurement grid the
            cross-sections are evaluated.
        doppler: Whether to apply the Doppler broadening of the sample.
        correction_window: The width, in bins, of the running median
            used to smooth the correction that is applied to the ENDF
            cross-section. The correction is the difference between the
            optical depth of the measured spectrum of an element and
            the optical depth of the best fit ENDF model of it, so it
            makes up for the gaps in the ENDF data. It is ``None`` when
            the cross-sections are used as they are.

            .. warning::
               The correction is derived from the measured spectrum of
               the element, so the synthetic spectra of that element
               carry the shape of its own measurement. It is a
               calibration tool for generating data for mixtures and
               for elements that are not measured, and it must not be
               used to score how well a classifier identifies the
               measured standard it was derived from.
    """

    density_range: tuple[float, float] = DEFAULT_DENSITY_RANGE
    count_range: tuple[float, float] = DEFAULT_COUNT_RANGE
    brightness_range: tuple[float, float] = DEFAULT_BRIGHTNESS_RANGE
    detector_width: float = DEFAULT_DETECTOR_WIDTH
    flight_path: float = DEFAULT_FLIGHT_PATH
    time_bin: float = DEFAULT_TIME_BIN
    rebin_width: float = DEFAULT_REBIN_WIDTH
    moderator_pulse: float = DEFAULT_MODERATOR_PULSE
    temperature: float = DEFAULT_SAMPLE_TEMPERATURE
    refinement: int = 60
    doppler: bool = True
    correction_window: int | None = None

    def validate(self) -> None:
        """Check that the configuration is usable.

        Raises:
            ValueError: If any of the ranges is empty or out of order.
        """
        for name in ("density_range", "count_range", "brightness_range"):
            low, high = getattr(self, name)
            if low <= 0.0 or high <= 0.0:
                raise ValueError(
                    f"The {name} must be positive, but it is ({low}, {high})."
                )
            if high < low:
                raise ValueError(
                    f"The {name} must be increasing, but it is ({low}, {high})."
                )
        if self.detector_width < 0.0:
            raise ValueError(
                "The detector width cannot be negative, but it is "
                f"{self.detector_width}."
            )
        if self.refinement < 1:
            raise ValueError(
                f"The refinement must be at least one, but it is {self.refinement}."
            )
        if self.correction_window is not None and self.correction_window < 1:
            raise ValueError(
                "The correction window must be at least one, but it is "
                f"{self.correction_window}."
            )


@dataclass
class SynthesisResult:
    """A set of synthetic spectra and what was used to make them.

    Attributes:
        spectra: The synthetic spectra, one row per spectrum.
        x_bins: The bin edges shared by every spectrum.
        symbol: The element the spectra are of.
        densities: The areal density of each spectrum, in atoms per barn.
        counts: The number of counts per bin of each spectrum.
        brightness: The brightness of each spectrum.
    """

    spectra: np.ndarray
    x_bins: np.ndarray
    symbol: str
    densities: np.ndarray = field(default_factory=lambda: np.zeros(0))
    counts: np.ndarray = field(default_factory=lambda: np.zeros(0))
    brightness: np.ndarray = field(default_factory=lambda: np.zeros(0))


class SyntheticGenerator:
    """Generate synthetic spectra of elements from the ENDF cross-sections.

    The generator needs two things: the cross-section of each element,
    which comes from the ENDF database, and the brightness of each
    element, which comes from the measured data. The brightness is the
    level the measured spectrum of that element sits at, and it is what
    makes the synthetic spectra comparable with the measured ones.

    Attributes:
        config: How the spectra are made.
        templates: The cross-sections of the elements, on the fine grid.
        brightness: The brightness of each element, from the measured
            data.
        centres: The centre of each measurement bin, in eV.
        edges: The edges of the measurement bins, in meV.
        measured: The measured spectrum of each element, from the
            dictionary. It is used to make the correction that makes up
            for the gaps in the ENDF data.
    """

    def __init__(
        self,
        config: SynthesisConfig,
        templates: TemplateSet,
        brightness: dict[str, float],
        centres: np.ndarray,
        edges: np.ndarray,
        measured: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.config = config
        self.templates = templates
        self.brightness = brightness
        self.centres = np.asarray(centres, dtype=float)
        self.edges = np.asarray(edges, dtype=float)
        self.measured = measured or {}

    @classmethod
    def from_dictionary(
        cls,
        path: str | Path,
        *,
        config: SynthesisConfig | None = None,
        symbols: Sequence[str] | None = None,
    ) -> SyntheticGenerator:
        """Build a generator from a dictionary of measured spectra.

        The dictionary gives the brightness of each element, and the
        energy grid the spectra are made on.

        Args:
            path: The dictionary ``.npz`` file.
            config: How the spectra are made. The default is used when
                it is not given.
            symbols: The elements to make templates for. The default is
                every element in the dictionary that is not a background.

        Returns:
            The generator.

        Raises:
            ValueError: If the dictionary holds no element to work from.
        """
        dictionary = Dictionary.load(path)
        config = config or SynthesisConfig()
        config.validate()

        edges = np.asarray(dictionary.x_bins, dtype=float)
        centres = np.sqrt(edges[:-1] * edges[1:]) / 1000.0

        brightness: dict[str, float] = {}
        measured: dict[str, np.ndarray] = {}
        wanted: list[str] = []
        for entry in dictionary.entries:
            if entry.is_background:
                continue
            symbol = _entry_symbol(entry)
            if symbol is None:
                continue
            profile = np.asarray(entry.profile, dtype=float)
            brightness[symbol] = float(np.median(profile))
            measured[symbol] = profile
            wanted.append(symbol)

        if symbols is not None:
            wanted = [symbol for symbol in symbols if symbol in brightness]
        if not wanted:
            raise ValueError(
                f"The dictionary '{path}' holds no element to generate spectra for."
            )

        templates = build_fine_templates(wanted, centres, refinement=config.refinement)
        return cls(config, templates, brightness, centres, edges, measured)

    def cross_section(self, symbol: str) -> np.ndarray:
        """The broadened cross-section of an element on the measurement grid.

        The cross-section is reconstructed from the resolved resonance
        parameters of the ENDF evaluation and broadened with the
        resolution of the instrument, so that it has the same width as
        the features in the measured spectra.

        Args:
            symbol: The element symbol, e.g. ``'Ag'``, or the name of an
                isotope, e.g. ``'Ag-107'``.

        Returns:
            The cross-section in barns, one value per measurement bin.

        Raises:
            ValueError: If the element is not in the template set.
        """
        template = self._template(symbol)
        fine = np.asarray(self.templates.energies, dtype=float)
        raw = np.asarray(template.cross_section, dtype=float)
        log_step = float(np.log(fine[1] / fine[0]))

        sigma = self._resolution(fine, symbol)
        broadened = _broaden_with_sigmas(raw, sigma, log_step)
        model = np.interp(self.centres, fine, broadened)

        corrected = self._correct(symbol, model)
        if corrected is not None:
            model = corrected
        return model

    def _template(self, symbol: str):
        """The template of an element or of an isotope.

        Args:
            symbol: The element symbol, e.g. ``'Ag'``, or the name of an
                isotope, e.g. ``'Ag-107'``.

        Returns:
            The template.

        Raises:
            ValueError: If the entry is not in the template set.
        """
        isotopes = getattr(self.templates, "isotope_templates", {})
        if symbol in isotopes:
            return isotopes[symbol]
        if symbol in self.templates:
            return self.templates[symbol]
        available = sorted(self.templates.symbols) + sorted(isotopes)
        raise ValueError(
            f"The templates do not contain '{symbol}'. The available "
            f"entries are {', '.join(available)}."
        )

    def _correct(self, symbol: str, model: np.ndarray) -> np.ndarray | None:
        """The cross-section corrected for the gaps in the ENDF data.

        The ENDF evaluation of an element does not always describe the
        features that the instrument sees. Copper, for instance, has no
        resolved resonance below 500 eV in the evaluation, but the
        measured spectrum clearly has dips. The correction carries the
        missing features over into the synthetic spectra.

        The correction is made in the optical depth, because that is
        the space the transmission law is linear in. The optical depth
        of the measured spectrum is compared with the optical depth of
        the best fit ENDF model, and the difference is smoothed with a
        running median and added back onto the model. The result is
        divided by the density again, so that the corrected
        cross-section still scales with the density of the sample.

        Args:
            symbol: The element symbol.
            model: The ENDF model of the element on the measurement grid.

        Returns:
            The corrected cross-section, one value per measurement bin,
            or ``None`` when no correction is wanted.
        """
        window = self.config.correction_window
        if window is None:
            return None
        measured = self.measured.get(symbol)
        if measured is None or measured.shape != model.shape:
            return None

        density = _best_fit_density(measured, model)
        if density is None or density <= 0.0:
            return None

        fit = _fit_transmission(measured, model)
        if fit is None:
            return None
        density, level = fit
        if level <= 0.0:
            return None

        # the optical depth of the measurement and of the model
        with np.errstate(divide="ignore", invalid="ignore"):
            measured_depth = -np.log(np.clip(measured, 1.0e-12, None) / level)
        model_depth = density * model

        # the difference between them, smoothed
        difference = measured_depth - model_depth
        difference = _running_median(difference, window)
        if not np.all(np.isfinite(difference)):
            return None

        # the corrected optical depth, and the cross-section it implies
        corrected_depth = model_depth + difference
        return np.clip(corrected_depth / density, 0.0, None)

    def _resolution(self, energies: np.ndarray, symbol: str) -> np.ndarray:
        """The total relative width of the resolution at each energy."""
        config = self.config
        tof = _flight_resolution(
            energies,
            config.flight_path,
            config.time_bin,
            config.moderator_pulse,
        )
        rebin = _rebin_resolution(config.rebin_width)
        sigma = np.sqrt(config.detector_width**2 + tof**2 + rebin**2)
        if config.doppler:
            mass = self._mass(symbol)
            if mass > 0.0:
                doppler = _doppler_resolution(energies, mass, config.temperature)
                sigma = np.sqrt(sigma**2 + doppler**2)
        return sigma

    def _mass(self, symbol: str) -> float:
        """The mass of an element or of an isotope, in atomic mass units.

        Args:
            symbol: The element symbol, e.g. ``'Ag'``, or the name of an
                isotope, e.g. ``'Ag-107'``.

        Returns:
            The mass, or zero when it is not known.
        """
        if "-" in symbol:
            try:
                return float(symbol.rsplit("-", 1)[1])
            except ValueError:
                return 0.0
        return _atomic_mass(symbol)

    def generate(
        self,
        symbol: str,
        *,
        n_samples: int = 100,
        seed: int | None = None,
        density: float | None = None,
    ) -> SynthesisResult:
        """Generate synthetic spectra of one element.

        Each spectrum has its own areal density, brightness and number
        of counts, drawn from the ranges of the configuration, so that
        the set covers the range of samples the instrument can measure.

        Args:
            symbol: The element symbol, e.g. ``'Ag'``.
            n_samples: How many spectra to generate.
            seed: The seed of the random number generator, so that the
                result can be reproduced.
            density: The areal density of every spectrum, in atoms per
                barn. It is drawn from the configuration when it is not
                given.

        Returns:
            The generated spectra and the parameters they were made with.

        Raises:
            ValueError: If the element is not known, or if the number of
                samples is not positive.
        """
        if n_samples <= 0:
            raise ValueError(
                f"The number of samples must be positive, but it is {n_samples}."
            )
        if symbol not in self.brightness:
            raise ValueError(
                f"There is no measured spectrum of '{symbol}', so its "
                "brightness is unknown. The known elements are "
                f"{', '.join(sorted(self.brightness))}."
            )

        rng = np.random.default_rng(seed)
        config = self.config
        cross_section = self.cross_section(symbol)
        base_brightness = self.brightness[symbol]

        low, high = config.density_range
        if density is None:
            densities = np.exp(rng.uniform(np.log(low), np.log(high), size=n_samples))
        else:
            densities = np.full(n_samples, float(density))

        low, high = config.count_range
        counts = np.exp(rng.uniform(np.log(low), np.log(high), size=n_samples))

        low, high = config.brightness_range
        brightness = rng.uniform(low, high, size=n_samples)

        spectra = np.empty((n_samples, self.centres.size), dtype=float)
        for index in range(n_samples):
            transmission = np.exp(-densities[index] * cross_section)
            expected = base_brightness * brightness[index] * transmission
            observed = rng.poisson(expected * counts[index])
            spectra[index] = observed / counts[index]

        return SynthesisResult(
            spectra=spectra,
            x_bins=self.edges,
            symbol=symbol,
            densities=densities,
            counts=counts,
            brightness=brightness,
        )

    def generate_mixture(
        self,
        symbols: Sequence[str],
        fractions: Sequence[float],
        *,
        n_samples: int = 100,
        seed: int | None = None,
    ) -> SynthesisResult:
        """Generate synthetic spectra of a mixture of elements.

        The mixture is linear in the cross-sections, so the spectrum of
        a mixture of elements with the given fractions is the
        transmission law applied to the weighted sum of their
        cross-sections.

        Args:
            symbols: The elements of the mixture.
            fractions: The share of each element. They are normalised to
                sum to one.
            n_samples: How many spectra to generate.
            seed: The seed of the random number generator.

        Returns:
            The generated spectra and the parameters they were made with.

        Raises:
            ValueError: If the two lists are not the same length, or if
                a fraction is not positive.
        """
        if len(symbols) != len(fractions):
            raise ValueError(
                f"There are {len(symbols)} symbols but {len(fractions)} fractions."
            )
        if not symbols:
            raise ValueError("A mixture needs at least one element.")
        weights = np.asarray(fractions, dtype=float)
        if np.any(weights <= 0.0):
            raise ValueError("Every fraction of a mixture must be positive.")
        weights = weights / weights.sum()

        rng = np.random.default_rng(seed)
        config = self.config

        combined = np.zeros_like(self.centres)
        for symbol, weight in zip(symbols, weights):
            combined += weight * self.cross_section(symbol)

        low, high = config.density_range
        densities = np.exp(rng.uniform(np.log(low), np.log(high), size=n_samples))
        low, high = config.count_range
        counts = np.exp(rng.uniform(np.log(low), np.log(high), size=n_samples))
        low, high = config.brightness_range
        brightness = rng.uniform(low, high, size=n_samples)

        # the brightness of a mixture is the weighted mean of the
        # brightnesses of its parts
        base = sum(
            weight * self.brightness[symbol] for symbol, weight in zip(symbols, weights)
        )

        spectra = np.empty((n_samples, self.centres.size), dtype=float)
        for index in range(n_samples):
            transmission = np.exp(-densities[index] * combined)
            expected = base * brightness[index] * transmission
            observed = rng.poisson(expected * counts[index])
            spectra[index] = observed / counts[index]

        return SynthesisResult(
            spectra=spectra,
            x_bins=self.edges,
            symbol="+".join(symbols),
            densities=densities,
            counts=counts,
            brightness=brightness,
        )


def _running_median(values: np.ndarray, window: int) -> np.ndarray:
    """The running median of a series, with the edges reflected.

    Args:
        values: The series.
        window: The width of the window, in bins.

    Returns:
        The running median, the same length as the series.
    """
    from scipy.ndimage import median_filter

    size = int(window) | 1
    return median_filter(values, size=size, mode="reflect")


def _fit_transmission(
    measured: np.ndarray, model: np.ndarray
) -> tuple[float, float] | None:
    """The areal density and brightness that best fit a measured spectrum.

    The measured spectrum is the transmission law

    .. math::

        T(E) = B \\exp(-N \\sigma(E))

    and both the brightness ``B`` and the areal density ``N`` are
    fitted. The brightness cannot be taken as the median of the
    measured spectrum, because the dips pull the median down, and
    using it would bias the density low.

    Args:
        measured: The measured spectrum.
        model: The cross-section on the measurement grid.

    Returns:
        The density in atoms per barn and the brightness, or ``None``
        if the fit cannot be made.
    """
    from scipy.optimize import minimize

    if not np.all(np.isfinite(measured)) or np.any(measured <= 0.0):
        return None

    def residual(parameters: np.ndarray) -> float:
        density = np.exp(parameters[0])
        level = np.exp(parameters[1])
        fitted = level * np.exp(-density * model)
        return float(np.sqrt(np.mean((measured - fitted) ** 2)))

    start = np.array([np.log(1.0e-4), np.log(max(np.median(measured), 1.0e-6))])
    try:
        result = minimize(
            residual,
            start,
            method="Nelder-Mead",
            options={"xatol": 1.0e-8, "fatol": 1.0e-12, "maxiter": 2000},
        )
    except (ValueError, FloatingPointError):
        return None
    if not result.success:
        return None

    density = float(np.exp(result.x[0]))
    level = float(np.exp(result.x[1]))
    if not np.isfinite(density) or not np.isfinite(level):
        return None
    return density, level


def _best_fit_density(measured: np.ndarray, model: np.ndarray) -> float | None:
    """The areal density that best fits a measured spectrum.

    Args:
        measured: The measured spectrum.
        model: The cross-section on the measurement grid.

    Returns:
        The density in atoms per barn, or ``None`` if it cannot be
        found.
    """
    fit = _fit_transmission(measured, model)
    if fit is None:
        return None
    return fit[0]


def _entry_symbol(entry) -> str | None:
    """The element symbol of a dictionary entry, if it has one."""
    for isotope in entry.isotopes:
        name = str(isotope)
        if "-" in name:
            return name.split("-")[0]
        return name
    return None


def _atomic_mass(symbol: str) -> float:
    """The standard atomic weight of an element, or zero if it is unknown."""
    try:
        import periodictable

        return float(getattr(periodictable, symbol).mass)
    except (AttributeError, KeyError):
        return 0.0


def _save(
    path: Path,
    result: SynthesisResult,
    metadata: dict | None = None,
) -> None:
    """Write a set of synthetic spectra to a ``.npz`` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "spectra_samples": result.spectra,
        "x_bins": result.x_bins,
        "symbol": result.symbol,
        "densities": result.densities,
        "counts": result.counts,
        "brightness": result.brightness,
    }
    if metadata:
        for key, value in metadata.items():
            payload[key] = np.asarray(value)
    np.savez_compressed(path, **payload)


def main(argv: Sequence[str] | None = None) -> int:
    """Generate synthetic spectra from a dictionary of measured spectra.

    Returns:
        ``0`` on success, non-zero on failure.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic neutron spectra from the ENDF "
            "cross-sections, using a dictionary of measured spectra for "
            "the brightness of each element."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dictionary",
        required=True,
        type=Path,
        help="Path to the dictionary .npz file of measured spectra.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory the generated .npz files are written to.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help=(
            "The elements to generate spectra for. The default is every "
            "element in the dictionary that is not a background."
        ),
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=100,
        help="How many spectra to generate for each element.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="The seed of the random number generator.",
    )
    parser.add_argument(
        "--detector-width",
        type=float,
        default=DEFAULT_DETECTOR_WIDTH,
        help="The relative Gaussian width of the detector.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_SAMPLE_TEMPERATURE,
        help="The temperature of the sample in kelvin, for the Doppler broadening.",
    )
    parser.add_argument(
        "--no-doppler",
        action="store_true",
        help="Do not apply the Doppler broadening of the sample.",
    )
    parser.add_argument(
        "--correction-window",
        type=int,
        default=DEFAULT_CORRECTION_WINDOW,
        help=(
            "The width in bins of the running median used to smooth the "
            "correction applied to the ENDF cross-section. Use zero to "
            "use the ENDF cross-sections as they are."
        ),
    )
    parser.add_argument(
        "--density-min",
        type=float,
        default=DEFAULT_DENSITY_RANGE[0],
        help="The lowest areal density of the samples, in atoms per barn.",
    )
    parser.add_argument(
        "--density-max",
        type=float,
        default=DEFAULT_DENSITY_RANGE[1],
        help="The highest areal density of the samples, in atoms per barn.",
    )
    parser.add_argument(
        "--counts-min",
        type=float,
        default=DEFAULT_COUNT_RANGE[0],
        help="The lowest number of counts per bin.",
    )
    parser.add_argument(
        "--counts-max",
        type=float,
        default=DEFAULT_COUNT_RANGE[1],
        help="The highest number of counts per bin.",
    )
    args = parser.parse_args(argv)

    config = SynthesisConfig(
        density_range=(args.density_min, args.density_max),
        count_range=(args.counts_min, args.counts_max),
        detector_width=args.detector_width,
        temperature=args.temperature,
        doppler=not args.no_doppler,
        correction_window=(
            args.correction_window if args.correction_window > 0 else None
        ),
    )
    try:
        config.validate()
        generator = SyntheticGenerator.from_dictionary(
            args.dictionary, config=config, symbols=args.symbols
        )
    except (OSError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, symbol in enumerate(sorted(generator.brightness)):
        result = generator.generate(
            symbol, n_samples=args.n_samples, seed=args.seed + index
        )
        path = args.output_dir / f"{symbol}_synthetic_n{args.n_samples}.npz"
        _save(path, result, {"isotopes": np.asarray([symbol])})
        print(f"wrote {path}  ({result.spectra.shape[0]} spectra)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
