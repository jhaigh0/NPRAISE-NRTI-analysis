"""Run the whole analysis of an imaging run from a script.

:class:`NRTIAnalysis` takes every setting at once, and :meth:`NRTIAnalysis.run`
segments the image into sections, optionally corrects the energy axis,
and identifies the elements of each section. There are two ways of
identifying them, which do the same job independently and can be used on
their own or together:

- the **CNN** (``cnn_model=``): a network trained on simulated ENDF spectra;
- the **fit** (``fit=True``): a greedy fit of the ENDF cross-section
  templates of every candidate element, adding the element that improves
  the fit most until none improves it significantly.

It does what the command-line tools do (``nrti-segment`` then
``nrti-classify``) without writing files in between::

    from nrti_analysis import NRTIAnalysis

    result = NRTIAnalysis(
        sample="sample.nxs",
        empty="empty.nxs",
        fit=True,             # identify the elements by the fit
        calibrate=True,       # find the true flight path first
    ).run()

    print(result.summary())
    result.plot()             # the regions, the section map and the spectra
    result.save("regions.npz")

The steps can also be run one at a time, e.g. to segment once and then try
each method with different settings. Each step returns a new result and
leaves the one it was given as it was::

    analysis = NRTIAnalysis(sample="sample.nxs", empty="empty.nxs", cnn_model="cnn.safetensors")
    sections = analysis.segment()
    sections = analysis.calibrate_energy(sections)   # optional
    by_cnn = analysis.classify_cnn(sections)
    by_fit = analysis.classify_fit(sections)

A step uses the settings of the ``NRTIAnalysis`` it is called on, so it can
be re-run with other settings on a copy:
``analysis.with_settings(fit_sigma=3.0).classify_fit(sections)``.

The sample and empty runs can be files, Mantid workspaces, or the names of
workspaces in Mantid (e.g. in Workbench). A run that is already divided by
its empty run is given as ``normalised=`` instead.

The CNN needs PyTorch and safetensors. Calibration and the fit use the ENDF
database (downloaded on first use), with templates made on the run's own
energy bins.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from nrti_analysis.analysis.candidates import candidates_for
from nrti_analysis.analysis.classify_sections import (
    classify_sections,
    describe_record,
    section_records,
)
from nrti_analysis.analysis.element_search import (
    DEFAULT_ENERGY_RANGE,
    DEFAULT_FLOOR,
    DEFAULT_MAX_ELEMENTS,
    DEFAULT_MIN_TRANSMISSION,
    DEFAULT_MISMATCH_CHI2,
    DEFAULT_SIGMA,
    DEFAULT_TENTATIVE_FRACTION,
    SearchResult,
    search_sections,
)
from nrti_analysis.analysis.energy_calibration import (
    ScaleEstimate,
    candidate_templates,
    describe_calibration,
    segmentation_scale,
)
from nrti_analysis.analysis.isotopes import (
    IsotopeTemplates,
    check_sections,
    plain_checks,
)
from nrti_analysis.analysis.segmentation import (
    LoadedRun,
    RunGeometry,
    Segmentation,
    SegmentationConfig,
    _load_counts,
    describe_segmentation,
    load_normalised,
    normalised_workspace,
    plot_segmentation,
    save_segmentation,
    segment,
    segment_normalised,
    segmentation_arrays,
    segmentation_figure,
    workspace_run,
)
from nrti_analysis.instrument import Instrument, get_instrument

__all__ = ["AnalysisResult", "NRTIAnalysis"]


@dataclass(kw_only=True)
class NRTIAnalysis:
    """Every setting of an analysis, and :meth:`run` to carry it out.

    All settings are keywords, and only the inputs are required.

    **Inputs** (give ``sample`` and ``empty``, or ``normalised``)

    Attributes:
        sample: The sample run: a file (``.nxs``, or ``.npz`` with
            ``sample_key``), a LumaCam run directory, a Mantid workspace or
            its name, or an array of counts (pixels, bins) or
            (rows, cols, bins).
        empty: The empty (open-beam) run, given the same way.
        normalised: A run already divided by its empty run, with its
            uncertainties: a file, or a workspace or its name.
        sample_key: When ``sample`` is a ``.npz`` file (which holds several
            named arrays), the name of the array with the sample counts.
            An array named ``x`` or ``x_bins`` in the same file is used as
            the energy bin edges (meV). Not needed for any other kind of
            input.
        empty_key: The same as ``sample_key``, for the empty run.
        x_bins: The energy bin edges (meV), when the runs are arrays.
        shape: The detector rows and columns, when it cannot be read from
            the run. A square detector is assumed otherwise.
        exposure: The sample run's exposure relative to the empty run's.
            By default the ratio of their good frames, or 1 if they are
            not logged.
        l2: The sample-detector distance (m) used to convert a
            ``normalised`` map from time of flight to energy. By default the
            instrument's.
        instrument: The instrument the runs are from: a name (see
            :data:`nrti_analysis.instrument.INSTRUMENTS`) or an
            :class:`~nrti_analysis.instrument.Instrument`. By default the one
            the run's file names, or :data:`nrti_analysis.instrument.DEFAULT`
            for arrays.

    **Segmentation** (see
    :class:`~nrti_analysis.analysis.segmentation.SegmentationConfig`, whose
    settings these are and which describes each)

    Attributes:
        energy_binning, pool, smoothing, max_clusters, majority_size,
        erosion, min_region_pixels, merge_sigma, open_beam_sigma,
        find_boundaries, boundary_sigma, boundary_width, merge_thickness,
        merge_background, penumbra_fraction, pixel_scale, max_background,
        pixel_map, section_threshold, min_pixel_separation, mix_penalty,
        random_state: As in ``SegmentationConfig``.

    **Energy axis** (the CNN and the templates use the true ENDF energies)

    Attributes:
        calibrate: Find the run's true flight path (and time offset) from
            where its dips fall, and move the spectra to the true energy
            axis.
        fit_time_offset: Whether ``calibrate`` fits a time offset with the
            flight path.
        flight_path: The true flight path (m), when it is known. Not with
            ``calibrate``.
        used_flight_path: The flight path (m) the run was converted to
            energy with. By default the one the run's file holds, or the
            instrument's.
        flight_path_range: The plausible true flight paths (m) searched
            by ``calibrate``. By default any that moves the energies by up
            to 6 %.
        candidates: The elements whose templates are used. By default
            every element that could be seen in the run's energy range,
            looked up in a table shipped with the package (and, for
            ``calibrate``, the CNN's classes).

    **CNN** (runs in :meth:`run` when ``cnn_model`` is given)

    Attributes:
        cnn_model: The trained network (a ``.safetensors`` file, or an
            older ``.pt``), or ``"default"`` for the network shipped with
            the package for the run's instrument.
        cnn_threshold: The probability above which a multi-label network calls
            an element present: one value, one per class, or a ``.npy`` file
            of per-class thresholds. By default the thresholds saved with
            the network, or 0.5.
        cnn_top: How many of the most likely elements to report.
        cnn_test: Elements whose probability is reported whatever it is,
            and whether it is above the threshold.
        cnn_layers: Whether to classify the layer on top of a section that is
            another section with something on top.
        cnn_layer_sigma: The depth of dip, in sigma, such a layer must have.

    **Fit** (runs in :meth:`run` when ``fit`` is True)

    Attributes:
        fit: Whether to find the elements of each section by a
            greedy fit of the ENDF templates.
        fit_sigma: The significance, in sigma, an element must add.
        fit_max_elements: The most elements the fit adds to a section.
        fit_energy_range: The energies fitted, in eV. By default the
            whole of the run.
        fit_min_transmission: Bins darker than this are left out of the fit.
        fit_mismatch_chi2: The reduced chi-squared above which a fit counts as
            poor, for the tentative flag.
        fit_tentative_fraction: The share of the first element's improvement
            below which an element added to a poor fit is tentative.
        fit_floor: Whether to fit a floor, the share of the beam that misses
            the sample, as where a section only partly covers it.
        fit_isotopes: Whether to check, for each element the fit finds,
            whether its isotopes are in their natural proportions (see
            :mod:`nrti_analysis.analysis.isotopes`).
        fit_known: Elements or isotopes (``"Ag-109"``) known to be in the
            sample. The fit puts them in first and then looks for others,
            and gives the significance of each.
        fit_test: Elements or isotopes to test: each is added on its own
            to the fit of each section, and its significance is given
            whether or not the fit would have chosen it.
        fit_search: Whether the fit searches for elements other than the
            known ones.
        fit_sections: The numbers of the sections to fit, or None for all.
            The others keep the fit they had, so single sections can be
            refitted with their own known or tested elements.

    **Other**

    Attributes:
        verbose: Whether :meth:`run` prints what it is doing.
    """

    # inputs
    sample: Any = None
    empty: Any = None
    normalised: Any = None
    sample_key: str | None = None
    empty_key: str | None = None
    x_bins: np.ndarray | None = None
    shape: tuple[int, int] | None = None
    exposure: float | None = None
    l2: float | None = None
    instrument: str | Instrument | None = None

    # segmentation: the settings of SegmentationConfig, with its defaults
    # (tests/test_pipeline.py checks that the two stay the same)
    energy_binning: int = 5
    pool: int = 3
    smoothing: float = 1.0
    max_clusters: int = 8
    majority_size: int = 3
    erosion: int = 1
    min_region_pixels: int = 20
    merge_sigma: float = 5.0
    open_beam_sigma: float = 5.0
    find_boundaries: bool = True
    boundary_sigma: float = 5.0
    boundary_width: float = 3.0
    merge_thickness: bool = True
    merge_background: bool = True
    penumbra_fraction: float = 0.2
    pixel_scale: bool = False
    max_background: float = 0.15
    pixel_map: bool = True
    section_threshold: float = 0.75
    min_pixel_separation: float = 10.0
    mix_penalty: float = 9.0
    random_state: int = 0

    # energy axis
    calibrate: bool = False
    fit_time_offset: bool = False
    flight_path: float | None = None
    used_flight_path: float | None = None
    flight_path_range: tuple[float, float] | None = None
    candidates: Sequence[str] | None = None

    # CNN
    cnn_model: str | Path | None = None
    cnn_threshold: float | Sequence[float] | str | Path | None = None
    cnn_top: int = 3
    cnn_test: Sequence[str] = ()
    cnn_layers: bool = True
    cnn_layer_sigma: float = 5.0

    # fit
    fit: bool = False
    fit_sigma: float = DEFAULT_SIGMA
    fit_max_elements: int = DEFAULT_MAX_ELEMENTS
    fit_energy_range: tuple[float, float] | None = DEFAULT_ENERGY_RANGE
    fit_min_transmission: float = DEFAULT_MIN_TRANSMISSION
    fit_mismatch_chi2: float = DEFAULT_MISMATCH_CHI2
    fit_tentative_fraction: float = DEFAULT_TENTATIVE_FRACTION
    fit_floor: bool = DEFAULT_FLOOR
    fit_isotopes: bool = False
    fit_known: Sequence[str] = ()
    fit_test: Sequence[str] = ()
    fit_search: bool = True
    fit_sections: Sequence[int] | None = None

    verbose: bool = False

    def __post_init__(self):
        has_runs = self.sample is not None or self.empty is not None
        if self.normalised is not None and has_runs:
            raise ValueError("Give either sample and empty, or normalised, not both.")
        if self.normalised is None and (self.sample is None or self.empty is None):
            raise ValueError("Give both sample and empty, or normalised.")
        if self.calibrate and self.flight_path is not None:
            raise ValueError("Give calibrate or flight_path, not both.")
        if self.flight_path is not None and self.flight_path <= 0:
            raise ValueError("flight_path must be positive.")
        if self.instrument is not None:
            get_instrument(self.instrument)
        if self.used_flight_path is not None and self.used_flight_path <= 0:
            raise ValueError("used_flight_path must be positive.")
        if self.cnn_top < 1 or self.fit_max_elements < 1:
            raise ValueError("cnn_top and fit_max_elements must be at least 1.")
        # checks the segmentation settings now rather than part-way through run()
        self.segmentation_config()
        # the loaded network and the built templates, shared by the steps
        self._cache: dict = {}

    def with_settings(self, **changes) -> NRTIAnalysis:
        """A copy with some settings changed, to re-run a step with them.

        The copy shares the loaded network and the built ENDF templates, so
        it does not load or build them again.

        Raises:
            TypeError: If a setting does not exist.
            ValueError: If the new settings are not valid.
        """
        copy = replace(self, **changes)
        copy._cache = self._cache
        return copy

    def segmentation_config(self) -> SegmentationConfig:
        """The segmentation settings, as the ``SegmentationConfig`` they make."""
        return SegmentationConfig(
            **{f.name: getattr(self, f.name) for f in fields(SegmentationConfig)}
        )

    def settings(self) -> dict:
        """Every setting as plain values; inputs that are not files are named by type."""

        def plain(value):
            if value is None or isinstance(value, (bool, int, float, str)):
                return value
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, Instrument):
                return value.name
            if isinstance(value, (tuple, list)) and all(
                isinstance(v, (bool, int, float, str)) for v in value
            ):
                return list(value)
            if isinstance(value, np.ndarray):
                return f"<array {value.shape}>"
            return f"<{type(value).__name__}>"

        return {f.name: plain(getattr(self, f.name)) for f in fields(self)}

    def run(self) -> AnalysisResult:
        """Segment the run and identify its sections.

        Runs :meth:`segment`, then :meth:`calibrate_energy` (with
        ``calibrate``), :meth:`classify_cnn` (with a ``cnn_model``) and
        :meth:`classify_fit` (with ``fit``).

        Returns:
            The result: the segmentation, and a record per section.

        Raises:
            ValueError, KeyError, OSError: If an input cannot be read or does
                not fit the others (e.g. runs as arrays without ``x_bins``).
        """
        result = self.segment()
        if self.calibrate:
            result = self.calibrate_energy(result)
        if self.cnn_model is not None:
            result = self.classify_cnn(result)
        if self.fit:
            result = self.classify_fit(result)
        return result

    def segment(self) -> AnalysisResult:
        """Segment the run into sections, without identifying them.

        The energy scale is set from ``flight_path`` when it is given, and is
        1 otherwise.

        Returns:
            The segmentation, with a record per section that says only its
            pixels, whether it is open beam, and what it is a mix of.
        """
        self._say("segmenting")
        exposure = None
        if self.normalised is not None:
            source = _workspace(self.normalised)
            read = normalised_workspace if _is_workspace(source) else load_normalised
            run = read(source, self.l2, self.instrument)
            x_bins, geometry = run.x_bins, run.geometry
            segmentation = segment_normalised(
                run.transmission,
                run.uncertainty,
                self.shape or run.shape,
                self.segmentation_config(),
            )
        else:
            sample = _counts(self.sample, self.sample_key)
            empty = _counts(self.empty, self.empty_key, sample.x_bins)
            x_bins, geometry = sample.x_bins, sample.geometry
            exposure = self.exposure
            if exposure is None:
                exposure = (
                    sample.frames / empty.frames
                    if sample.frames and empty.frames
                    else 1.0
                )
            self._say(
                f"exposure of the sample run relative to the empty run: {exposure:.4f}"
            )
            segmentation = segment(
                sample.counts,
                empty.counts,
                self.shape or sample.shape,
                self.segmentation_config(),
                exposure,
            )
        instrument = (
            get_instrument(self.instrument)
            if self.instrument is not None
            else geometry.instrument or get_instrument()
        )
        used = self.used_flight_path or geometry.flight_path or instrument.flight_path
        if self.x_bins is not None:
            x_bins = np.asarray(self.x_bins, dtype=float)
        if x_bins is None:
            raise ValueError("The runs have no energy bins; give x_bins.")
        x_bins = np.asarray(x_bins, dtype=float)
        self._say(f"{segmentation.n_regions} sections")

        scale = 1.0
        if self.flight_path is not None:
            scale = (used / self.flight_path) ** 2
        return AnalysisResult(
            segmentation=segmentation,
            x_bins=x_bins,
            sections=section_records(segmentation_arrays(segmentation, x_bins)),
            exposure=exposure,
            energy_scale=scale,
            flight_path=self.flight_path,
            instrument=instrument.name,
            used_flight_path=used,
            time_offset=instrument.time_offset - geometry.time_offset,
            time_bin=geometry.time_bin,
            settings=self.settings(),
        )

    def calibrate_energy(self, result: AnalysisResult) -> AnalysisResult:
        """Find the run's true flight path (and time offset) from where its dips fall.

        The CNN's and the fit's answers depend on the energy axis, so the
        returned result has none: run :meth:`classify_cnn` or
        :meth:`classify_fit` on it afterwards.

        Args:
            result: The result of :meth:`segment` (or of any later step).

        Returns:
            A copy of ``result`` with the energy scale, the flight path, the
            time offset and the scale estimate set.
        """
        templates = self._templates(result, with_cnn_classes=True)
        self._say("finding the energy scale")
        used = result.used_flight_path or self._instrument(result).flight_path
        estimate = segmentation_scale(
            result.arrays(),
            templates,
            flight_path_range=self.flight_path_range,
            used_flight_path=used,
            fit_time_offset=self.fit_time_offset,
            time_offset=result.time_offset,
        )
        return replace(
            result,
            sections=section_records(result.arrays()),
            energy_scale=estimate.scale,
            flight_path=float(used / np.sqrt(estimate.scale)),
            time_offset=estimate.time_offset,
            scale_estimate=estimate,
            cnn_classes=None,
            settings=self.settings(),
        )

    def classify_cnn(self, result: AnalysisResult) -> AnalysisResult:
        """Identify the elements of each section with the CNN in ``cnn_model``.

        Args:
            result: The result of :meth:`segment` (or of any later step).

        Returns:
            A copy of ``result`` whose records have the CNN's answers. Any
            answers of the fit in ``result`` are kept.

        Raises:
            ValueError: If no ``cnn_model`` is set.
        """
        model, classes = self._model(result.instrument)
        from nrti_analysis.analysis.cnn import instrument_warning

        warning = instrument_warning(model, result.instrument)
        if warning is not None:
            warnings.warn(warning, stacklevel=2)
        self._say("classifying with the CNN")
        sections = classify_sections(
            result.arrays(),
            model,
            classes,
            top=self.cnn_top,
            threshold=self._threshold(),
            layers=self.cnn_layers,
            layer_sigma=self.cnn_layer_sigma,
            energy_scale=result.energy_scale,
            time_offset=result.time_offset,
            test=tuple(self.cnn_test),
        )
        for new, old in zip(sections, result.sections, strict=True):
            for key in ("fit", "fit_error", "isotopes"):
                if key in old:
                    new[key] = old[key]
        return replace(
            result, sections=sections, cnn_classes=classes, settings=self.settings()
        )

    def classify_fit(self, result: AnalysisResult) -> AnalysisResult:
        """Identify the elements of each section by a greedy fit of the ENDF templates.

        Starting from a smooth baseline, the fit adds the candidate element
        that improves it most, until no element improves it significantly
        (see :mod:`nrti_analysis.analysis.element_search`).

        Args:
            result: The result of :meth:`segment` (or of any later step).

        Returns:
            A copy of ``result`` whose records have the fit's answer
            (``"fit"``, or ``"fit_error"`` if it failed). Any answers of the
            CNN in ``result`` are kept, and with ``fit_sections`` so are
            the fits of the other sections.

        Raises:
            ValueError: If a section in ``fit_sections`` does not exist.
        """
        templates = self._templates(result, with_cnn_classes=False)
        self._say("fitting the sections")
        found = search_sections(
            result.arrays(),
            templates,
            energy_scale=result.energy_scale,
            time_offset=result.time_offset,
            energy_range=(
                None if self.fit_energy_range is None else tuple(self.fit_energy_range)
            ),
            min_transmission=self.fit_min_transmission,
            sigma=self.fit_sigma,
            max_elements=self.fit_max_elements,
            mismatch_chi2=self.fit_mismatch_chi2,
            tentative_fraction=self.fit_tentative_fraction,
            floor=self.fit_floor,
            known=tuple(self.fit_known),
            test=tuple(self.fit_test),
            search=self.fit_search,
            sections=None if self.fit_sections is None else list(self.fit_sections),
        )
        if self.fit_isotopes:
            found = self._check_isotopes(result, found, templates)
        sections = []
        for region, (old, new) in enumerate(zip(result.sections, found, strict=True)):
            if self.fit_sections is not None and region not in self.fit_sections:
                sections.append(old)
                continue
            keys = ("fit", "fit_error", "isotopes")
            record = {k: v for k, v in old.items() if k not in keys}
            for key in keys:
                if key in new:
                    record[key] = new[key]
            sections.append(record)
        return replace(result, sections=sections, settings=self.settings())

    def _check_isotopes(
        self, result: AnalysisResult, found: list[dict], templates: dict
    ) -> list[dict]:
        """Add the isotope checks of the elements the fit found to its records."""
        elements = sorted(
            {
                e
                for r in found
                if isinstance(r.get("fit"), SearchResult)
                for e in r["fit"].elements
            }
        )
        isotopes = self._isotope_templates(result, elements)
        if isotopes.generator is None:
            return found
        self._say("checking the isotopes")
        return check_sections(
            result.arrays(),
            found,
            templates,
            isotopes.transmission,
            isotopes.seen,
            energy_scale=result.energy_scale,
            time_offset=result.time_offset,
            energy_range=(
                None if self.fit_energy_range is None else tuple(self.fit_energy_range)
            ),
            min_transmission=self.fit_min_transmission,
            sigma=self.fit_sigma,
            max_elements=self.fit_max_elements,
            mismatch_chi2=self.fit_mismatch_chi2,
            tentative_fraction=self.fit_tentative_fraction,
            floor=self.fit_floor,
        )

    def _isotope_templates(
        self, result: AnalysisResult, elements: Sequence[str]
    ) -> IsotopeTemplates:
        """The isotopes of some elements on a run's bins, built once."""
        instrument = self._instrument(result)
        flight_path = result.used_flight_path or instrument.flight_path
        edges = np.ascontiguousarray(result.x_bins, dtype=float)
        key = (
            "isotopes",
            edges.tobytes(),
            instrument,
            round(flight_path, 4),
            tuple(elements),
        )
        if key not in self._cache:
            self._cache[key] = IsotopeTemplates(
                edges, elements, instrument=instrument, flight_path=flight_path
            )
        return self._cache[key]

    def _instrument(self, result: AnalysisResult) -> Instrument:
        """The instrument of a run: the one given to the analysis, or the run's.

        Its ``time_bin`` is the run's frame width when the run's file set one.
        """
        instrument = get_instrument(
            self.instrument if self.instrument is not None else result.instrument
        )
        if result.time_bin is not None:
            instrument = replace(instrument, time_bin=result.time_bin)
        return instrument

    def _say(self, *args) -> None:
        if self.verbose:
            print(*args)

    def _model(self, instrument: str | None):
        """The network in ``cnn_model`` for an instrument and its classes, loaded once."""
        if self.cnn_model is None:
            raise ValueError("No CNN is set; give cnn_model=.")
        key = ("cnn_model", str(self.cnn_model), instrument)
        if key not in self._cache:
            from nrti_analysis.analysis.cnn import load_model

            self._cache[key] = load_model(self.cnn_model, instrument)
        return self._cache[key]

    def _templates(self, result: AnalysisResult, *, with_cnn_classes: bool) -> dict:
        """The ENDF templates of the candidate elements of a run, built once.

        The candidates are the elements that could be seen with the run's own
        flux (its empty run), and the templates have the resolution of its
        instrument and flight path. The calibration adds the CNN's classes to
        the candidates, so that a class without a resonance in range is not
        lined up with another element's dips; the fit uses the candidates
        alone, so that it does not depend on the CNN.
        """
        edges = np.ascontiguousarray(result.x_bins, dtype=float)
        instrument = self._instrument(result)
        flight_path = result.used_flight_path or instrument.flight_path
        if self.candidates is not None:
            candidates = list(self.candidates)
        else:
            candidates = candidates_for(edges, flux=result.flux)
            if with_cnn_classes and self.cnn_model is not None:
                classes = self._model(result.instrument)[1]
                candidates = list(dict.fromkeys(candidates + list(classes)))
        candidates = list(
            dict.fromkeys(candidates + list(self.fit_known) + list(self.fit_test))
        )
        key = (
            "templates",
            edges.tobytes(),
            instrument,
            round(flight_path, 4),
            tuple(candidates),
        )
        if key not in self._cache:
            self._say(f"building the ENDF templates of {len(candidates)} elements")
            self._cache[key], _ = candidate_templates(
                edges,
                candidates,
                instrument=instrument,
                flight_path=flight_path,
            )
        return self._cache[key]

    def _threshold(self):
        """The threshold, read from its file when it is one (None: the network's)."""
        if isinstance(self.cnn_threshold, (str, Path)):
            return np.load(self.cnn_threshold)
        return self.cnn_threshold


@dataclass
class AnalysisResult:
    """What :meth:`NRTIAnalysis.run` found.

    Attributes:
        segmentation: The regions, their spectra and the section map (see
            :class:`~nrti_analysis.analysis.segmentation.Segmentation`).
        x_bins: The energy bin edges of the spectra, in meV, as recorded
            (before any energy scale is applied).
        sections: One record per section (region), with ``region``,
            ``pixels``, ``open_beam``, ``mix_of`` when it looks like a mix
            of others, and the answers of the two methods: ``cnn`` (a dict
            of ``element``, ``probabilities``, ``spread`` and ``layer``) and
            ``fit`` (a
            :class:`~nrti_analysis.analysis.element_search.SearchResult`),
            or ``fit_error`` if the fit failed.
        exposure: The sample run's exposure relative to the empty run's,
            or None for a normalised run.
        energy_scale: The recorded energy over the true one (1 when
            neither ``calibrate`` nor ``flight_path`` was given).
        flight_path: The true flight path that gives it, in metres.
        time_offset: The true time of flight minus the one the energies
            were converted with, in seconds (0 unless calibrated).
        scale_estimate: The calibration's details, when it was run.
        cnn_classes: The CNN's classes, when it was run.
        instrument: The name of the instrument the run is from.
        used_flight_path: The flight path the run's energies were converted
            with, in metres.
        time_bin: The width of the run's time frames, in seconds, when its
            file set it (it replaces the instrument's).
        settings: The settings of the analysis.
    """

    segmentation: Segmentation
    x_bins: np.ndarray
    sections: list[dict]
    exposure: float | None = None
    energy_scale: float = 1.0
    flight_path: float | None = None
    time_offset: float = 0.0
    scale_estimate: ScaleEstimate | None = None
    cnn_classes: list[str] | None = None
    instrument: str | None = None
    used_flight_path: float | None = None
    time_bin: float | None = None
    settings: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        def name(record):
            if record["open_beam"]:
                return "open beam"
            found = []
            if "element" in record.get("cnn", {}):
                found.append(f"cnn {record['cnn']['element']}")
            if isinstance(record.get("fit"), SearchResult):
                found.append(f"fit {'+'.join(record['fit'].elements) or 'none'}")
            return ", ".join(found) or "?"

        found = [name(s) for s in self.sections]
        return f"<AnalysisResult: {len(self.sections)} sections {found}>"

    def arrays(self) -> dict[str, np.ndarray]:
        """The segmentation as the arrays saved by :meth:`save`."""
        return segmentation_arrays(
            self.segmentation,
            self.x_bins,
            instrument=self.instrument,
            used_flight_path=self.used_flight_path,
            time_offset=self.time_offset,
            time_bin=self.time_bin,
        )

    @property
    def section_map(self) -> np.ndarray:
        """Each pixel labelled with its section (-2 mixed or boundary, -1 outside the beam).

        At full resolution when the pixels were mapped; the region labels
        otherwise.
        """
        if self.segmentation.section_labels is not None:
            return self.segmentation.section_labels
        return self.segmentation.labels

    @property
    def flux(self) -> np.ndarray:
        """The counts of the empty run in each bin, summed over the sections."""
        return np.asarray(
            [s.empty for s in self.segmentation.spectra], dtype=float
        ).sum(axis=0)

    @property
    def energies(self) -> np.ndarray:
        """The bin centres of the spectra, in eV, as recorded."""
        return np.sqrt(self.x_bins[1:] * self.x_bins[:-1]) / 1000.0

    def spectrum(self, section: int) -> tuple[np.ndarray, np.ndarray]:
        """The transmission of a section and its uncertainty, on :attr:`energies`."""
        found = self.segmentation.spectra[section]
        return found.transmission, found.uncertainty

    def summary(self) -> str:
        """What was found, as text: the segmentation, then each section."""
        lines = describe_segmentation(self.segmentation)
        if self.energy_scale != 1.0 or self.time_offset != 0.0:
            used = self.used_flight_path or get_instrument(self.instrument).flight_path
            lines.append(
                describe_calibration(self.energy_scale, self.time_offset, used)
            )
        lines.append("")
        for record in self.sections:
            lines.extend(describe_record(record))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """The result as plain values, for JSON (without the images and spectra)."""
        sections = []
        for record in self.sections:
            record = dict(record)
            if isinstance(record.get("fit"), SearchResult):
                record["fit"] = record["fit"].to_dict()
            if "isotopes" in record:
                record["isotopes"] = plain_checks(record["isotopes"])
            sections.append(record)
        result = {
            "settings": self.settings,
            "exposure": self.exposure,
            "instrument": self.instrument,
            "used_flight_path": None
            if self.used_flight_path is None
            else round(self.used_flight_path, 4),
            "energy_scale": round(self.energy_scale, 5),
            "flight_path": None
            if self.flight_path is None
            else round(self.flight_path, 4),
            "time_offset": self.time_offset,
            "sections": sections,
        }
        if self.scale_estimate is not None:
            estimate = asdict(self.scale_estimate)
            estimate.pop("scales")
            estimate.pop("profile")
            result["scale_estimate"] = estimate
        return result

    def save(self, path: str | Path) -> None:
        """Save the segmentation as a ``.npz``, readable by ``nrti-classify``."""
        save_segmentation(
            path,
            self.segmentation,
            self.x_bins,
            instrument=self.instrument,
            used_flight_path=self.used_flight_path,
        )

    def save_json(self, path: str | Path) -> None:
        """Save :meth:`to_dict` as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    def plot(self, path: str | Path | None = None):
        """Draw the regions, the section map, the spectra and the share maps.

        Args:
            path: Where to save the figure. When it is not given, the figure
                is returned to be shown (``plt.show()``) or saved by hand.

        Returns:
            The figure, or None when it was saved to ``path``.
        """
        if path is not None:
            plot_segmentation(path, self.segmentation, self.x_bins)
            return None
        return segmentation_figure(self.segmentation, self.x_bins)


def _is_workspace(value) -> bool:
    return hasattr(value, "extractY") and hasattr(value, "getInstrument")


def _workspace(value):
    """A workspace for the name of one in Mantid, or the value unchanged.

    A string that names an existing file is a file, even if a workspace
    has the same name.
    """
    if isinstance(value, str) and not Path(value).exists():
        try:
            from mantid.api import AnalysisDataService
        except ImportError:
            return value
        if AnalysisDataService.doesExist(value):
            return AnalysisDataService.retrieve(value)
    return value


def _counts(value, key: str | None, x_bins: np.ndarray | None = None) -> LoadedRun:
    """The counts of a run, and what its file or workspace says about them.

    A LumaCam run is put on ``x_bins`` when they are given.
    """
    value = _workspace(value)
    if _is_workspace(value):
        return workspace_run(value)
    if isinstance(value, (str, Path)):
        return _load_counts(Path(value), key, x_bins)
    return LoadedRun(np.asarray(value, dtype=float), None, None, None, RunGeometry())
