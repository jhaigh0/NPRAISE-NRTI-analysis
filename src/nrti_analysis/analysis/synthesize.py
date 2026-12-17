"""Generate synthetic neutron spectra from the ENDF cross-sections.

The measured spectra are expensive: every sample needs a run on the
instrument, and there are only a handful of standards. A classifier
trained on them would see a few dozen examples per element, which is
not enough to train a network and not enough to cover the compositions
that matter.

This module generates spectra from theory instead. The physics is the
forward model of :mod:`nrti_analysis.analysis.forward_model`:

.. math::

    T(E) = R \\otimes \\exp\\left(-\\sum_i N_i \\tilde\\sigma_i(E)\\right)

where :math:`\\tilde\\sigma_i` is the cross-section of element ``i``,
reconstructed from the resolved resonance parameters of the ENDF
evaluation and Doppler-broadened for the temperature of the sample, and
:math:`R` is the resolution of the instrument. The resolution is
applied to the transmission and not to the cross-section, because that
is what the instrument does; the two only agree for thin samples.

The noise follows the way the transmission is measured. The sample run
and the empty-beam run are each a Poisson count, and both follow the
shape of the neutron flux, which falls by a factor of about twenty from
1 eV to 500 eV. The transmission is their ratio, so the noise is large
where the flux is low and both runs contribute to it.

Three nuisance parameters are drawn for each spectrum, so that a
classifier cannot rely on them:

* the **count level**, which sets the noise,
* the **brightness**, an overall scale on the transmission that stands
  for the uncertainty in the normalisation of the run, and
* the **background**, a fraction of the signal that is not removed by
  the background subtraction and appears as a floor under the dips.

Example::

    from nrti_analysis.analysis.synthesize import (
        SyntheticGenerator,
        SynthesisConfig,
    )

    generator = SyntheticGenerator.from_dictionary("dictionary.npz")
    spectra = generator.generate("Ag", n_samples=100, seed=0)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.dictionary import Dictionary
from nrti_analysis.analysis.fit_endf import (
    DEFAULT_FLIGHT_PATH,
    DEFAULT_REBIN_WIDTH,
    DEFAULT_SAMPLE_TEMPERATURE,
    _broaden_with_sigmas,
)
from nrti_analysis.analysis.forward_model import (
    FORWARD_DETECTOR_WIDTH,
    FORWARD_MODERATOR_PULSE,
    FORWARD_TIME_BIN,
    doppler_broaden,
    instrument_resolution,
    log_step,
    resolve_transmission,
)
from nrti_analysis.endf_data.templates import (
    TemplateSet,
    build_fine_templates,
)
from nrti_analysis.instrument import Instrument, get_instrument

__all__ = [
    "DEFAULT_FLUX_PATH",
    "SynthesisConfig",
    "SynthesisResult",
    "SyntheticGenerator",
    "load_flux",
    "main",
]

# The range of the areal density of the synthetic samples, in atoms per
# barn. The lower end is a sample so thin that the dips are barely
# visible and the upper end is one so thick that they saturate. The
# range is set from the densities that the measured standards need,
# which run from about 5e-6 for the thinnest to about 8.5e-3 for the
# thickest.
DEFAULT_DENSITY_RANGE = (5.0e-6, 1.0e-2)

# The range of the number of counts per bin of the sample run, at the
# median of the flux and before the sample absorbs anything. The
# measured standards have between about 380 and 70000 counts per bin,
# and the noise depends on this number, so it is varied rather than
# fixed.
DEFAULT_COUNT_RANGE = (300.0, 30000.0)

# The range of the brightness of the synthetic spectra, as a multiplier
# on the brightness of the measured spectrum of the same element. The
# brightness is a nuisance parameter of the measurement, so it is
# varied to stop the classifier from relying on it.
DEFAULT_BRIGHTNESS_RANGE = (0.7, 1.4)

# The range of the background, as a fraction of the signal that is left
# under the dips. The default is no background, which is what a perfect
# background subtraction gives.
DEFAULT_BACKGROUND_RANGE = (0.0, 0.0)

# How many counts the empty-beam run has for each count of the sample
# run, before the sample absorbs anything. The noise of the empty-beam
# run is part of the noise of the transmission.
DEFAULT_OPEN_BEAM_RATIO = 1.0

# The effects of a real measurement that the model leaves out, which
# are off by default. An energy scale off by a fraction, a resolution
# wider or narrower than the one measured, and a slow wave in the
# baseline (the Fe standard has one of about 0.5 %) are each drawn per
# spectrum when they are switched on, so a classifier trained on the
# spectra cannot rely on the model being exact.
DEFAULT_ENERGY_SHIFT = 0.0
DEFAULT_WIDTH_RANGE = (1.0, 1.0)
DEFAULT_WAVE_AMPLITUDE = 0.0
DEFAULT_WAVE_CYCLES = (0.5, 3.0)

# The shape of the neutron flux on the analysis grid, from the
# empty-beam run 26225 summed over every pixel.
DEFAULT_FLUX_PATH = Path(__file__).with_name("open_beam_flux.npz")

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
        count_range: The range of the number of counts per bin of the
            sample run, at the median of the flux and before the sample
            absorbs anything, drawn log-uniformly for each spectrum.
        brightness_range: The range of the brightness of the spectrum,
            as a multiplier on the brightness of the measured spectrum
            of the same element.
        background_range: The range of the background, as a fraction
            of the signal that is left under the dips, drawn uniformly
            for each spectrum.
        open_beam_ratio: How many counts the empty-beam run has for
            each count of the sample run. ``None`` treats the empty-beam
            run as exact, so that only the sample run is noisy.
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
            cross-sections are evaluated, or None (the default) for the
            fixed fine grid of
            :func:`~nrti_analysis.endf_data.templates.fine_grid`.
        doppler: Whether to apply the Doppler broadening of the sample.
        energy_shift: The largest error of the energy scale, as a
            fraction. Each spectrum is shifted by a fraction drawn
            uniformly from plus to minus this.
        width_range: The range of a factor on the width of the
            instrument resolution, drawn log-uniformly for each
            spectrum.
        wave_amplitude: The largest amplitude of a slow wave in the
            baseline, as a fraction of the signal. Each spectrum gets
            ``1 + a sin(...)`` with ``a`` drawn uniformly up to this, a
            random phase, and ``wave_cycles`` cycles over the log of the
            energy range.
        wave_cycles: The range of the number of cycles of the wave.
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
    background_range: tuple[float, float] = DEFAULT_BACKGROUND_RANGE
    open_beam_ratio: float | None = DEFAULT_OPEN_BEAM_RATIO
    detector_width: float = FORWARD_DETECTOR_WIDTH
    flight_path: float = DEFAULT_FLIGHT_PATH
    time_bin: float = FORWARD_TIME_BIN
    rebin_width: float = DEFAULT_REBIN_WIDTH
    moderator_pulse: float = FORWARD_MODERATOR_PULSE
    temperature: float = DEFAULT_SAMPLE_TEMPERATURE
    refinement: int | None = None
    doppler: bool = True
    correction_window: int | None = None
    energy_shift: float = DEFAULT_ENERGY_SHIFT
    width_range: tuple[float, float] = DEFAULT_WIDTH_RANGE
    wave_amplitude: float = DEFAULT_WAVE_AMPLITUDE
    wave_cycles: tuple[float, float] = DEFAULT_WAVE_CYCLES

    @classmethod
    def for_instrument(
        cls,
        instrument: str | Instrument | None = None,
        *,
        flight_path: float | None = None,
        **changes,
    ) -> SynthesisConfig:
        """A configuration with an instrument's resolution.

        Args:
            instrument: The instrument, by default
                :data:`nrti_analysis.instrument.DEFAULT`.
            flight_path: The flight path the run's energies were converted
                with, in metres. By default the instrument's.
            **changes: Any other settings.

        Returns:
            The configuration.
        """
        instrument = get_instrument(instrument)
        settings = {
            "detector_width": instrument.detector_width,
            "flight_path": flight_path or instrument.flight_path,
            "time_bin": instrument.time_bin,
            "moderator_pulse": instrument.moderator_pulse,
        }
        settings.update(changes)
        return cls(**settings)

    @property
    def augmented(self) -> bool:
        """Whether any of the effects of a real measurement is switched on."""
        return (
            self.energy_shift > 0.0
            or tuple(self.width_range) != (1.0, 1.0)
            or self.wave_amplitude > 0.0
        )

    def validate(self) -> None:
        """Check that the configuration is usable.

        Raises:
            ValueError: If any of the ranges is empty or out of order.
        """
        for name in (
            "density_range",
            "count_range",
            "brightness_range",
            "width_range",
            "wave_cycles",
        ):
            low, high = getattr(self, name)
            if low <= 0.0 or high <= 0.0:
                raise ValueError(
                    f"The {name} must be positive, but it is ({low}, {high})."
                )
            if high < low:
                raise ValueError(
                    f"The {name} must be increasing, but it is ({low}, {high})."
                )
        low, high = self.background_range
        if not 0.0 <= low <= high < 1.0:
            raise ValueError(
                "The background_range must be increasing and within [0, 1), "
                f"but it is ({low}, {high})."
            )
        if self.open_beam_ratio is not None and self.open_beam_ratio <= 0.0:
            raise ValueError(
                "The open-beam ratio must be positive, but it is "
                f"{self.open_beam_ratio}."
            )
        if self.detector_width < 0.0:
            raise ValueError(
                "The detector width cannot be negative, but it is "
                f"{self.detector_width}."
            )
        if not 0.0 <= self.energy_shift < 0.5:
            raise ValueError(
                f"The energy shift must be in [0, 0.5), but it is {self.energy_shift}."
            )
        if not 0.0 <= self.wave_amplitude < 1.0:
            raise ValueError(
                "The wave amplitude must be in [0, 1), but it is "
                f"{self.wave_amplitude}."
            )
        if self.refinement is not None and self.refinement < 1:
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
        counts: The number of counts per bin of each spectrum, at the
            median of the flux.
        brightness: The brightness of each spectrum.
        background: The background of each spectrum, as a fraction of
            the signal.
        transmission: The transmission of each spectrum as the instrument
            sees it, before the background and the noise.
    """

    spectra: np.ndarray
    x_bins: np.ndarray
    symbol: str
    densities: np.ndarray = field(default_factory=lambda: np.zeros(0))
    counts: np.ndarray = field(default_factory=lambda: np.zeros(0))
    brightness: np.ndarray = field(default_factory=lambda: np.zeros(0))
    background: np.ndarray = field(default_factory=lambda: np.zeros(0))
    transmission: np.ndarray | None = None


def load_flux(path: str | Path | np.ndarray, centres: np.ndarray) -> np.ndarray:
    """The shape of the neutron flux on a measurement grid.

    Args:
        path: A ``.npz`` file with the bin edges in meV as ``x_bins``
            and the counts of an empty-beam run in each bin as
            ``counts``; or the counts of an empty-beam run on the
            measurement grid itself, one per centre.
        centres: The centres of the measurement bins, in eV.

    Returns:
        The flux at each centre, scaled so that its median is one.

    Raises:
        ValueError: If it holds no usable flux.
    """
    if not isinstance(path, (str, Path)):
        return _flux_shape(np.asarray(path, dtype=float), np.asarray(centres))
    with np.load(path) as data:
        edges = np.asarray(data["x_bins"], dtype=float)
        counts = np.asarray(data["counts"], dtype=float)
    source = np.sqrt(edges[:-1] * edges[1:]) / 1000.0
    if source.size != counts.size or np.any(counts <= 0.0):
        raise ValueError(f"The flux in '{path}' is not usable.")
    # The bins of the source are a fixed fraction wide, so the counts
    # per bin are interpolated in log energy and corrected for any
    # difference in the width of the bins.
    source_width = float(np.median(np.diff(np.log(edges))))
    target = np.asarray(centres, dtype=float)
    target_width = float(np.median(np.diff(np.log(target)))) if target.size > 1 else 0.0
    flux = np.exp(np.interp(np.log(target), np.log(source), np.log(counts)))
    if target_width > 0.0:
        flux *= target_width / source_width
    return flux / np.median(flux)


def _flux_shape(counts: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """The shape of a flux given as counts on the measurement grid itself."""
    if counts.shape != centres.shape:
        raise ValueError(
            f"The flux has {counts.size} values, not one per bin ({centres.size})."
        )
    positive = counts > 0.0
    if positive.sum() < 2:
        raise ValueError("The flux has too few positive bins.")
    # empty bins are given the flux of their neighbours
    log_e = np.log(centres)
    flux = np.exp(np.interp(log_e, log_e[positive], np.log(counts[positive])))
    return flux / np.median(flux)


class SyntheticGenerator:
    """Generate synthetic spectra of elements from the ENDF cross-sections.

    The generator needs the cross-section of each element, which comes
    from the ENDF database, the brightness of each element, which comes
    from the measured data, and the shape of the neutron flux, which
    comes from an empty-beam run. The brightness is the level the
    measured spectrum of that element sits at, and it is what makes the
    synthetic spectra comparable with the measured ones.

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
        flux: The shape of the neutron flux at each measurement bin,
            with a median of one.
    """

    def __init__(
        self,
        config: SynthesisConfig,
        templates: TemplateSet,
        brightness: dict[str, float],
        centres: np.ndarray,
        edges: np.ndarray,
        measured: dict[str, np.ndarray] | None = None,
        flux: np.ndarray | None = None,
    ) -> None:
        self.config = config
        self.templates = templates
        self.brightness = brightness
        self.centres = np.asarray(centres, dtype=float)
        self.edges = np.asarray(edges, dtype=float)
        self.measured = measured or {}
        self.flux = (
            np.ones_like(self.centres)
            if flux is None
            else np.asarray(flux, dtype=float)
        )
        if self.flux.shape != self.centres.shape:
            raise ValueError(
                f"The flux has {self.flux.size} values but the grid has "
                f"{self.centres.size} bins."
            )
        self._fine_cache: dict[str, np.ndarray] = {}
        self._correction_cache: dict[str, np.ndarray | None] = {}
        self._fine_resolution: np.ndarray | None = None

    @classmethod
    def from_dictionary(
        cls,
        path: str | Path,
        *,
        config: SynthesisConfig | None = None,
        symbols: Sequence[str] | None = None,
        flux: str | Path | None = DEFAULT_FLUX_PATH,
        unmeasured: Sequence[str] = (),
        exclude: Sequence[str] = (),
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
            unmeasured: Elements with no measured standard to add, made
                from the ENDF cross-sections alone. Their brightness is the
                median of the measured elements' (only the noise depends
                on it, since a classifier divides the level out), and they
                get no correction for the gaps in the ENDF data.
            exclude: Names of dictionary entries to leave out, e.g.
                ``'Fe/Fe_7f'``. They give no brightness, no correction and
                no template, so a measurement kept only for testing cannot
                leak into the synthetic data.
            flux: The ``.npz`` file of the empty-beam run that gives the
                shape of the flux, see :func:`load_flux`. ``None`` makes
                the flux flat, so that every bin has the same number of
                counts.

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
        excluded = set(exclude)
        for entry in dictionary.entries:
            if entry.is_background or entry.name in excluded:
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
        extra = [symbol for symbol in unmeasured if symbol not in brightness]
        if extra:
            typical = float(np.median(list(brightness.values()))) if brightness else 1.0
            for symbol in extra:
                brightness[symbol] = typical
            wanted += extra
        if not wanted:
            raise ValueError(
                f"The dictionary '{path}' holds no element to generate spectra for."
            )

        templates = build_fine_templates(wanted, centres, refinement=config.refinement)
        shape = None if flux is None else load_flux(flux, centres)
        return cls(config, templates, brightness, centres, edges, measured, shape)

    @classmethod
    def from_grid(
        cls,
        edges: np.ndarray,
        symbols: Sequence[str],
        *,
        config: SynthesisConfig | None = None,
        flux: str | Path | np.ndarray | None = DEFAULT_FLUX_PATH,
        instrument: str | Instrument | None = None,
        flight_path: float | None = None,
    ) -> SyntheticGenerator:
        """Build a generator on a measurement's own energy bins, from ENDF alone.

        Unlike :meth:`from_dictionary`, nothing measured is used: the
        templates are the ENDF cross-sections with the Doppler broadening
        and the instrument resolution. The width of the bins is part of the
        resolution, so unless ``config`` is given, its ``rebin_width`` is
        the median relative width of the bins.

        Args:
            edges: The edges of the measurement bins, in meV.
            symbols: The elements to make templates for.
            config: How the spectra are made. By default the resolution of
                ``instrument`` (:meth:`SynthesisConfig.for_instrument`).
            flux: The empty-beam run that gives the shape of the flux: a file
                as in :meth:`from_dictionary`, or its counts in each bin
                (see :func:`load_flux`).
            instrument: The instrument, when ``config`` is not given.
            flight_path: The flight path the measurement's energies were
                converted with, when ``config`` is not given.

        Returns:
            The generator. Every element has a brightness of 1, which only
            matters for making noisy spectra.
        """
        edges = np.asarray(edges, dtype=float)
        if edges.ndim != 1 or edges.size < 3 or np.any(np.diff(edges) <= 0.0):
            raise ValueError("The bin edges must be increasing, with at least 2 bins.")
        if config is None:
            config = SynthesisConfig.for_instrument(
                instrument,
                flight_path=flight_path,
                rebin_width=float(np.median(np.diff(np.log(edges)))),
            )
        config.validate()
        centres = np.sqrt(edges[:-1] * edges[1:]) / 1000.0
        symbols = list(dict.fromkeys(symbols))
        if not symbols:
            raise ValueError("No elements to make templates for.")
        templates = build_fine_templates(symbols, centres, refinement=config.refinement)
        shape = None if flux is None else load_flux(flux, centres)
        brightness = dict.fromkeys(symbols, 1.0)
        return cls(config, templates, brightness, centres, edges, {}, shape)

    # ------------------------------------------------------------------
    # the physics

    @property
    def fine_energies(self) -> np.ndarray:
        """The energies of the fine grid the physics is done on, in eV."""
        return np.asarray(self.templates.energies, dtype=float)

    def resolution(self) -> np.ndarray:
        """The relative width of the instrument resolution on the fine grid.

        It does not include the Doppler broadening, which is applied to
        the cross-section.
        """
        if self._fine_resolution is None:
            config = self.config
            self._fine_resolution = instrument_resolution(
                self.fine_energies,
                detector_width=config.detector_width,
                flight_path=config.flight_path,
                time_bin=config.time_bin,
                moderator_pulse=config.moderator_pulse,
                rebin_width=config.rebin_width,
            )
        return self._fine_resolution

    def fine_cross_section(self, symbol: str) -> np.ndarray:
        """The Doppler-broadened cross-section of an element on the fine grid.

        Args:
            symbol: The element symbol, e.g. ``'Ag'``, or the name of an
                isotope, e.g. ``'Ag-107'``.

        Returns:
            The cross-section in barns, one value per point of the fine
            grid.

        Raises:
            ValueError: If the element is not in the template set.
        """
        cached = self._fine_cache.get(symbol)
        if cached is not None:
            return cached
        raw = np.asarray(self._template(symbol).cross_section, dtype=float)
        if self.config.doppler:
            raw = doppler_broaden(
                raw, self.fine_energies, self._mass(symbol), self.config.temperature
            )
        self._fine_cache[symbol] = raw
        return raw

    def cross_section(self, symbol: str) -> np.ndarray:
        """The cross-section of an element as the instrument sees it.

        This is the Doppler-broadened cross-section smoothed with the
        resolution of the instrument, on the measurement grid. It is the
        exact description of a thin sample, for which
        :math:`T \\approx 1 - N\\sigma`, but it must not be put into the
        transmission law for a thick one: use :meth:`transmission` for
        that.

        Args:
            symbol: The element symbol, e.g. ``'Ag'``, or the name of an
                isotope, e.g. ``'Ag-107'``.

        Returns:
            The cross-section in barns, one value per measurement bin.

        Raises:
            ValueError: If the element is not in the template set.
        """
        fine = self.fine_cross_section(symbol)
        smoothed = _broaden_with_sigmas(
            fine, self.resolution(), log_step(self.fine_energies)
        )
        return np.interp(self.centres, self.fine_energies, smoothed)

    def transmission(
        self,
        symbols: Sequence[str],
        densities: Sequence[float] | np.ndarray,
        *,
        width_scale: float = 1.0,
    ) -> np.ndarray:
        """The transmission of a sample, as the instrument measures it.

        Args:
            symbols: The elements in the sample.
            densities: The areal density of each element, in atoms per
                barn. A two-dimensional array gives one sample per row.
            width_scale: A factor on the width of the instrument
                resolution.

        Returns:
            The transmission on the measurement grid, one row per sample
            when the densities are two-dimensional.

        Raises:
            ValueError: If the number of densities does not match the
                number of elements.
        """
        densities = np.asarray(densities, dtype=float)
        single = densities.ndim == 1
        densities = np.atleast_2d(densities)
        if densities.shape[1] != len(symbols):
            raise ValueError(
                f"There are {len(symbols)} elements but {densities.shape[1]} "
                "densities per sample."
            )
        sections = np.stack([self.fine_cross_section(s) for s in symbols])
        depth = densities @ sections
        result = resolve_transmission(
            np.exp(-depth),
            self.fine_energies,
            self.resolution() * width_scale,
            self.centres,
        )
        # the correction for the gaps in the ENDF data, in optical depth
        extra = np.zeros_like(result)
        corrected = False
        for column, symbol in enumerate(symbols):
            correction = self._correction(symbol)
            if correction is not None:
                extra += densities[:, column : column + 1] * correction[None, :]
                corrected = True
        if corrected:
            # the correction is empirical and can be negative, so it is
            # not allowed to make a sample transmit more than nothing
            result = np.minimum(result * np.exp(-extra), 1.0)
        return result[0] if single else result

    def significance(
        self,
        transmission: np.ndarray,
        counts: float | np.ndarray,
        total: np.ndarray | None = None,
    ) -> np.ndarray:
        """How far the shape of a transmission is from flat, in noise units.

        The level is removed first, as the classifier removes it, so a
        flat absorption counts for nothing. What is left is compared with
        the noise of a measurement with ``counts`` counts per bin (at the
        median of the flux), with the empty-beam noise included:

        .. math::

            z = \\sqrt{\\sum_E (\\ln T(E) - c)^2 / \\mathrm{var}(\\ln T(E))}

        where ``c`` is the weighted mean of :math:`\\ln T`. It is the
        significance of the whole shape, so broad features count as well
        as sharp dips.

        Args:
            transmission: The transmission whose shape is wanted, one
                spectrum or one row per spectrum.
            counts: The counts per bin of each spectrum.
            total: The transmission of the whole sample, which sets the
                noise. It is ``transmission`` when not given; give it
                when ``transmission`` is one element of a mixture.

        Returns:
            The significance of each spectrum, or a float for one.
        """
        single = np.ndim(transmission) == 1
        transmission = np.atleast_2d(np.asarray(transmission, dtype=float))
        total = transmission if total is None else np.atleast_2d(total)
        counts = np.atleast_1d(np.asarray(counts, dtype=float))[:, None]
        ratio = self.config.open_beam_ratio
        flux = np.clip(self.flux, 1.0e-12, None)[None, :]
        variance = (
            1.0 / np.clip(total, 1.0e-6, None) + (1.0 / ratio if ratio else 0.0)
        ) / (counts * flux)
        weight = 1.0 / variance
        shape = np.log(np.clip(transmission, 1.0e-12, None))
        shape = shape - np.sum(weight * shape, axis=1, keepdims=True) / np.sum(
            weight, axis=1, keepdims=True
        )
        result = np.sqrt(np.sum(weight * shape**2, axis=1))
        return float(result[0]) if single else result

    def visible_density_range(
        self,
        symbol: str,
        *,
        sigma: float = 5.0,
        min_transmission: float = 0.05,
        max_span: float = 1.0e4,
        max_density: float = 0.3,
    ) -> tuple[float, float] | None:
        """The areal densities at which an element can be seen at all.

        The low end is the thinnest sample whose shape is ``sigma`` from
        flat with the most counts of the configuration. The high end is
        the thickest sample that still lets ``min_transmission`` of the
        beam through (the median over the spectrum), at most
        ``max_span`` times the low end and at most ``max_density``. A
        strong absorber such as Au is seen at 1e-6 atoms per barn, but Fe
        needs about 0.16, so one range for every element leaves the weak
        absorbers invisible.

        ``max_density`` is needed because the modelled cross-sections
        leave out much of the smooth scattering, so the transmission
        limit alone would allow tens of centimetres of iron. 0.3 atoms
        per barn is about 3.5 cm of Fe or 5 cm of Ag.

        Args:
            symbol: The element.
            sigma: The significance the thinnest sample must reach.
            min_transmission: The median transmission of the thickest
                sample.
            max_span: The largest ratio of the high end to the low end.
            max_density: The thickest sample, in atoms per barn.

        Returns:
            The low and high ends in atoms per barn, or ``None`` when the
            element cannot be seen before the sample is too thick.
        """
        densities = np.logspace(-9.0, np.log10(max_density), 101)
        transmission = self.transmission([symbol], densities[:, None])
        counts = self.config.count_range[1]
        visible = self.significance(transmission, counts) >= sigma
        open_enough = np.median(transmission, axis=1) >= min_transmission
        usable = visible & open_enough
        if not usable.any():
            return None
        low = float(densities[np.argmax(usable)])
        high = float(densities[open_enough][-1])
        high = min(high, low * max_span, max_density)
        if high <= low:
            return None
        return low, high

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

    def _correction(self, symbol: str) -> np.ndarray | None:
        """The correction for the gaps in the ENDF data of an element.

        The ENDF evaluation of an element does not always describe the
        features that the instrument sees. The correction carries the
        missing features over into the synthetic spectra.

        The correction is made in the optical depth. The measured
        spectrum is fitted with the forward model, the optical depth of
        the measurement is compared with the optical depth of the best
        fit, and the difference is smoothed with a running median. It is
        divided by the fitted density, so that it scales with the
        density of the sample, and it is applied on top of the resolved
        transmission.

        Args:
            symbol: The element symbol.

        Returns:
            The correction to the optical depth per unit areal density,
            one value per measurement bin, or ``None`` when no
            correction is wanted.
        """
        window = self.config.correction_window
        if window is None:
            return None
        if symbol in self._correction_cache:
            return self._correction_cache[symbol]
        self._correction_cache[symbol] = None
        correction = self._make_correction(symbol, window)
        self._correction_cache[symbol] = correction
        return correction

    def _make_correction(self, symbol: str, window: int) -> np.ndarray | None:
        """Work out the correction of :meth:`_correction`."""
        measured = self.measured.get(symbol)
        if measured is None or measured.shape != self.centres.shape:
            return None

        fit = _fit_transmission(
            measured, lambda density: self.transmission([symbol], [density])
        )
        if fit is None:
            return None
        density, level = fit
        if density <= 2.0 * _FIT_DENSITY_RANGE[0] or level <= 0.0:
            # the element is not seen in the measurement, so there is
            # nothing to carry over, and a correction per unit of a
            # vanishing density would be meaningless
            return None

        model = self.transmission([symbol], [density])
        with np.errstate(divide="ignore", invalid="ignore"):
            measured_depth = -np.log(np.clip(measured, 1.0e-12, None) / level)
            model_depth = -np.log(np.clip(model, 1.0e-12, None))
        difference = _running_median(measured_depth - model_depth, window)
        if not np.all(np.isfinite(difference)):
            return None
        # the correction cannot make the total optical depth negative
        difference = np.maximum(difference, -model_depth)
        return difference / density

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

    # ------------------------------------------------------------------
    # the measurement

    def _draw(
        self, rng: np.random.Generator, n_samples: int, density: float | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Draw the density and the nuisance parameters of each spectrum."""
        config = self.config
        low, high = config.density_range
        if density is None:
            densities = np.exp(rng.uniform(np.log(low), np.log(high), size=n_samples))
        else:
            densities = np.full(n_samples, float(density))
        low, high = config.count_range
        counts = np.exp(rng.uniform(np.log(low), np.log(high), size=n_samples))
        low, high = config.brightness_range
        brightness = rng.uniform(low, high, size=n_samples)
        low, high = config.background_range
        background = rng.uniform(low, high, size=n_samples)
        return densities, counts, brightness, background

    def _measure(
        self,
        transmission: np.ndarray,
        level: np.ndarray,
        counts: np.ndarray,
        background: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Turn true transmissions into measured, noisy ones.

        Args:
            transmission: The resolved transmission of each sample, one
                row per sample.
            level: The overall scale of each sample, the brightness of
                the element times the brightness of the spectrum.
            counts: The number of counts per bin of the sample run of
                each sample, at the median of the flux.
            background: The background of each sample, as a fraction of
                the signal.
            rng: The random number generator.

        Returns:
            The measured spectra, one row per sample.
        """
        signal = background[:, None] + (1.0 - background[:, None]) * transmission
        expected = level[:, None] * signal
        open_beam = counts[:, None] * self.flux[None, :]
        sample_counts = rng.poisson(np.clip(expected, 0.0, None) * open_beam)
        ratio = self.config.open_beam_ratio
        if ratio is None:
            empty = open_beam
        else:
            # the empty-beam run is a Poisson count too, and the
            # transmission is the ratio of the two runs
            empty = rng.poisson(ratio * open_beam) / ratio
        return sample_counts / np.maximum(empty, 1.0 / (ratio or 1.0))

    def _augment(
        self,
        symbols: Sequence[str],
        parts: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """The transmissions with the effects of a real measurement added.

        Each spectrum gets its own resolution width, energy shift and
        baseline wave, drawn from the configuration.

        Args:
            symbols: The elements in the sample.
            parts: The areal density of each element, one row per
                spectrum.
            rng: The random number generator.

        Returns:
            The transmissions, one row per spectrum.
        """
        config = self.config
        low, high = config.width_range
        log_energy = np.log(self.centres)
        position = (log_energy - log_energy[0]) / (log_energy[-1] - log_energy[0])
        rows = []
        for row in parts:
            scale = float(np.exp(rng.uniform(np.log(low), np.log(high))))
            transmission = self.transmission(symbols, row, width_scale=scale)
            shift = rng.uniform(-config.energy_shift, config.energy_shift)
            if shift != 0.0:
                # the measured E is (1 + shift) times the true one
                transmission = np.interp(
                    log_energy - np.log1p(shift), log_energy, transmission
                )
            if config.wave_amplitude > 0.0:
                amplitude = rng.uniform(0.0, config.wave_amplitude)
                cycles = rng.uniform(*config.wave_cycles)
                phase = rng.uniform(0.0, 2.0 * np.pi)
                transmission = transmission * (
                    1.0 + amplitude * np.sin(2.0 * np.pi * cycles * position + phase)
                )
            rows.append(transmission)
        return np.vstack(rows)

    def generate(
        self,
        symbol: str,
        *,
        n_samples: int = 100,
        seed: int | None = None,
        density: float | None = None,
    ) -> SynthesisResult:
        """Generate synthetic spectra of one element.

        Each spectrum has its own areal density, brightness, background
        and number of counts, drawn from the ranges of the
        configuration, so that the set covers the range of samples the
        instrument can measure.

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
        return self.generate_mixture(
            [symbol], [1.0], n_samples=n_samples, seed=seed, density=density
        )

    def generate_mixture(
        self,
        symbols: Sequence[str],
        fractions: Sequence[float],
        *,
        n_samples: int = 100,
        seed: int | None = None,
        density: float | None = None,
    ) -> SynthesisResult:
        """Generate synthetic spectra of a mixture of elements.

        The mixture is linear in the optical depth: an element with a
        share ``f`` of a sample of total areal density ``N`` contributes
        ``f N`` atoms per barn. That holds for any arrangement of the
        elements along the beam, because the transmissions of layers
        multiply.

        Args:
            symbols: The elements of the mixture.
            fractions: The share of each element. They are normalised to
                sum to one.
            n_samples: How many spectra to generate.
            seed: The seed of the random number generator.
            density: The total areal density of every spectrum, in atoms
                per barn. It is drawn from the configuration when it is
                not given.

        Returns:
            The generated spectra and the parameters they were made with.

        Raises:
            ValueError: If the two lists are not the same length, if a
                fraction is not positive, if an element is not known, or
                if the number of samples is not positive.
        """
        if len(symbols) != len(fractions):
            raise ValueError(
                f"There are {len(symbols)} symbols but {len(fractions)} fractions."
            )
        if not symbols:
            raise ValueError("A mixture needs at least one element.")
        if n_samples <= 0:
            raise ValueError(
                f"The number of samples must be positive, but it is {n_samples}."
            )
        weights = np.asarray(fractions, dtype=float)
        if np.any(weights <= 0.0):
            raise ValueError("Every fraction of a mixture must be positive.")
        weights = weights / weights.sum()
        for symbol in symbols:
            if symbol not in self.brightness:
                raise ValueError(
                    f"There is no measured spectrum of '{symbol}', so its "
                    "brightness is unknown. The known elements are "
                    f"{', '.join(sorted(self.brightness))}."
                )

        rng = np.random.default_rng(seed)
        densities, counts, brightness, background = self._draw(rng, n_samples, density)
        parts = densities[:, None] * weights[None, :]
        if self.config.augmented:
            transmission = self._augment(list(symbols), parts, rng)
        else:
            transmission = self.transmission(list(symbols), parts)

        # the brightness of a mixture is the weighted mean of the
        # brightnesses of its parts
        base = sum(
            weight * self.brightness[symbol] for symbol, weight in zip(symbols, weights)
        )
        spectra = self._measure(
            transmission, base * brightness, counts, background, rng
        )

        return SynthesisResult(
            spectra=spectra,
            x_bins=self.edges,
            symbol="+".join(symbols),
            densities=densities,
            counts=counts,
            brightness=brightness,
            background=background,
            transmission=transmission,
        )

    def generate_parts(
        self,
        symbols: Sequence[str],
        parts: np.ndarray,
        *,
        seed: int | None = None,
    ) -> SynthesisResult:
        """Generate one spectrum per row of areal densities.

        Unlike :meth:`generate_mixture`, every spectrum has its own areal
        density of each element. The count level, brightness and
        background are drawn per spectrum as there.

        Args:
            symbols: The elements, possibly none (a sample without
                resonances).
            parts: The areal density of each element, in atoms per barn,
                one row per spectrum and one column per element.
            seed: The seed of the random number generator.

        Returns:
            The generated spectra and the parameters they were made with.

        Raises:
            ValueError: If ``parts`` does not have one column per element,
                or an element is not known.
        """
        symbols = list(symbols)
        parts = np.asarray(parts, dtype=float)
        if parts.ndim == 1:
            parts = parts[None, :]
        if parts.ndim != 2 or parts.shape[1] != len(symbols):
            raise ValueError(
                f"The densities have shape {parts.shape}, not one column per element "
                f"({len(symbols)})."
            )
        if np.any(parts < 0.0):
            raise ValueError("The areal densities cannot be negative.")
        for symbol in symbols:
            if symbol not in self.brightness:
                raise ValueError(f"'{symbol}' is not one of the generator's elements.")
        rng = np.random.default_rng(seed)
        _, counts, brightness, background = self._draw(rng, parts.shape[0], 1.0)
        if not symbols:
            transmission = np.ones((parts.shape[0], self.centres.size))
            base = np.full(
                parts.shape[0], float(np.median(list(self.brightness.values())))
            )
        else:
            if self.config.augmented:
                transmission = self._augment(symbols, parts, rng)
            else:
                transmission = np.atleast_2d(self.transmission(symbols, parts))
            own = np.asarray([self.brightness[s] for s in symbols])
            total = parts.sum(axis=1)
            base = np.where(
                total > 0.0,
                parts @ own / np.where(total > 0.0, total, 1.0),
                float(np.median(own)),
            )
        spectra = self._measure(
            transmission, base * brightness, counts, background, rng
        )
        return SynthesisResult(
            spectra=spectra,
            x_bins=self.edges,
            symbol="+".join(symbols),
            densities=parts.sum(axis=1),
            counts=counts,
            brightness=brightness,
            background=background,
            transmission=transmission,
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


# The areal densities, in atoms per barn, that _fit_transmission searches.
_FIT_DENSITY_RANGE = (1.0e-9, 1.0)


def _fit_transmission(
    measured: np.ndarray,
    model: np.ndarray | Callable[[float], np.ndarray],
) -> tuple[float, float] | None:
    """The areal density and brightness that best fit a measured spectrum.

    The measured spectrum is

    .. math::

        T(E) = B \\, T_N(E)

    where :math:`T_N` is the transmission of a sample of areal density
    ``N``, and both the brightness ``B`` and the areal density ``N`` are
    fitted. The brightness cannot be taken as the median of the
    measured spectrum, because the dips pull the median down, and
    using it would bias the density low.

    For a given density the best brightness is a linear least-squares
    solution, so only the density is searched.

    Args:
        measured: The measured spectrum.
        model: Either a function that gives the transmission
            :math:`T_N` for a density ``N``, or a cross-section on the
            measurement grid, for which :math:`T_N = \\exp(-N\\sigma)`.

    Returns:
        The density in atoms per barn and the brightness, or ``None``
        if the fit cannot be made.
    """
    from scipy.optimize import minimize_scalar

    if not np.all(np.isfinite(measured)) or np.any(measured <= 0.0):
        return None
    if callable(model):
        transmission = model
    else:
        section = np.asarray(model, dtype=float)

        def transmission(density: float) -> np.ndarray:
            return np.exp(-density * section)

    def solve(log_density: float) -> tuple[float, float]:
        fitted = transmission(float(np.exp(log_density)))
        norm = float(np.dot(fitted, fitted))
        level = float(np.dot(fitted, measured)) / norm if norm > 0.0 else 0.0
        return float(np.mean((measured - level * fitted) ** 2)), level

    # A coarse scan finds the right basin, and a bounded search refines it.
    grid = np.linspace(*np.log(_FIT_DENSITY_RANGE), 46)
    scores = [solve(value)[0] for value in grid]
    best = int(np.argmin(scores))
    low = grid[max(best - 1, 0)]
    high = grid[min(best + 1, grid.size - 1)]
    try:
        result = minimize_scalar(
            lambda value: solve(value)[0],
            bounds=(low, high),
            method="bounded",
            options={"xatol": 1.0e-6},
        )
    except (ValueError, FloatingPointError):
        return None
    if not result.success:
        return None

    density = float(np.exp(result.x))
    level = solve(result.x)[1]
    if not np.isfinite(density) or not np.isfinite(level) or level <= 0.0:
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
        "background": result.background,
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
        default=FORWARD_DETECTOR_WIDTH,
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
    parser.add_argument(
        "--background-max",
        type=float,
        default=DEFAULT_BACKGROUND_RANGE[1],
        help=(
            "The largest background, as a fraction of the signal. The "
            "background of each spectrum is drawn between zero and this."
        ),
    )
    parser.add_argument(
        "--open-beam-ratio",
        type=float,
        default=DEFAULT_OPEN_BEAM_RATIO,
        help=(
            "How many counts the empty-beam run has for each count of the "
            "sample run. Use zero to treat the empty-beam run as exact."
        ),
    )
    parser.add_argument(
        "--flux",
        type=Path,
        default=DEFAULT_FLUX_PATH,
        help="The .npz file of the empty-beam run that gives the shape of the flux.",
    )
    parser.add_argument(
        "--flat-flux",
        action="store_true",
        help="Give every bin the same number of counts, instead of using --flux.",
    )
    args = parser.parse_args(argv)

    config = SynthesisConfig(
        density_range=(args.density_min, args.density_max),
        count_range=(args.counts_min, args.counts_max),
        background_range=(0.0, args.background_max),
        open_beam_ratio=args.open_beam_ratio if args.open_beam_ratio > 0 else None,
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
            args.dictionary,
            config=config,
            symbols=args.symbols,
            flux=None if args.flat_flux else args.flux,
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
