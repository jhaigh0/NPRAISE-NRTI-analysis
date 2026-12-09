"""Run the whole analysis of an imaging run from a script.

:class:`NRTIAnalysis` takes every setting at once, and :meth:`NRTIAnalysis.run`
segments the image into sections, optionally puts the energy axis right,
and identifies each section with the CNN and/or the ENDF element search. It
does what the command-line tools do (``python -m
nrti_analysis.analysis.segmentation`` then ``nrti-classify``) without
writing files in between::

    from nrti_analysis import NRTIAnalysis

    result = NRTIAnalysis(
        sample="sample.nxs",
        empty="empty.nxs",
        search=True,          # the ENDF element search
        calibrate=True,       # find the true flight path first
    ).run()

    print(result.summary())
    result.plot()             # the regions, the section map and the spectra
    result.save("regions.npz")

The sample and empty runs can be files, Mantid workspaces, or the names of
workspaces in Mantid (e.g. in Workbench). A run that is already divided by
its empty run is given as ``normalised=`` instead.

Only the segmentation is always run. The CNN runs when a ``model`` is
given (it needs PyTorch, in the ``ml`` pixi environment), and the search
when ``search=True``. Calibration and the search need the dictionary that
the ENDF templates are built from, and the local ENDF database.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from nrti_analysis.analysis.classify_sections import (
    classify_sections,
    describe_record,
    section_records,
)
from nrti_analysis.analysis.element_search import (
    DEFAULT_ENERGY_RANGE,
    DEFAULT_MAX_ELEMENTS,
    DEFAULT_MIN_TRANSMISSION,
    DEFAULT_MISMATCH_CHI2,
    DEFAULT_SIGMA,
    DEFAULT_TENTATIVE_FRACTION,
    SearchResult,
    search_sections,
)
from nrti_analysis.analysis.energy_calibration import (
    ALL_CANDIDATES,
    DEFAULT_FLIGHT_PATH_RANGE,
    DEFAULT_USED_FLIGHT_PATH,
    ScaleEstimate,
    candidate_templates,
    segmentation_scale,
)
from nrti_analysis.analysis.segmentation import (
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
    workspace_counts,
    workspace_frames,
)

__all__ = ["AnalysisResult", "NRTIAnalysis"]


@dataclass(kw_only=True)
class NRTIAnalysis:
    """Every setting of an analysis, and :meth:`run` to carry it out.

    All settings are keywords. Only the inputs are required; the defaults
    of the rest suit the nGEM.

    **Inputs** (give ``sample`` and ``empty``, or ``normalised``)

    Attributes:
        sample: The sample run: a file (``.nxs``, or ``.npz`` with
            ``sample_key``), a Mantid workspace or its name, or an array of
            counts (pixels, bins) or (rows, cols, bins).
        empty: The empty (open-beam) run, given the same way.
        normalised: A run already divided by its empty run, with its
            uncertainties: a file, or a workspace or its name.
        sample_key: The array to use from a sample ``.npz``.
        empty_key: The array to use from an empty ``.npz``.
        x_bins: The energy bin edges (meV), when the runs are arrays.
        shape: The detector rows and columns, when it cannot be read from
            the run. A square detector is assumed otherwise.
        exposure: The sample run's exposure relative to the empty run's.
            By default the ratio of their good frames, or 1 if they are
            not logged.
        l2: The sample-detector distance (m) used to convert a
            ``normalised`` map from time of flight to energy.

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
        calibrate: Find the run's true flight path from where its dips
            fall, and move the spectra to the true energy axis.
        flight_path: The true flight path (m), when it is known (e.g.
            from the nGEM position log). Not with ``calibrate``.
        used_flight_path: The flight path (m) the run was converted to
            energy with.
        flight_path_range: The plausible true flight paths (m) searched
            by ``calibrate``.
        dictionary: The dictionary the ENDF templates are built from
            (for ``calibrate`` and ``search``).
        candidates: The elements whose templates are used. By default
            every element with a resonance between 1 and 500 eV, plus the
            CNN's classes.

    **CNN** (runs when ``model`` is given)

    Attributes:
        model: The trained network (``.pt``) from ``scripts/train_cnn.py``.
        threshold: The probability above which a multi-label network calls
            an element present: one value, one per class, or the ``.npy``
            file of per-class thresholds saved with the network.
        top: How many of the most likely elements to report.
        layers: Whether to classify the layer on top of a section that is
            another section with something on top.
        layer_sigma: The depth of dip, in sigma, such a layer must have.

    **ENDF element search** (runs when ``search`` is True)

    Attributes:
        search: Whether to search each section for its elements by a
            greedy fit of the ENDF templates.
        search_sigma: The significance, in sigma, an element must add.
        max_elements: The most elements the search adds to a section.
        energy_range: The energies fitted, in eV.
        min_transmission: Bins darker than this are left out of the fit.
        mismatch_chi2: The reduced chi-squared above which a fit counts as
            poor, for the tentative flag.
        tentative_fraction: The share of the first element's improvement
            below which an element added to a poor fit is tentative.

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
    l2: float = 0.63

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
    flight_path: float | None = None
    used_flight_path: float = DEFAULT_USED_FLIGHT_PATH
    flight_path_range: tuple[float, float] = DEFAULT_FLIGHT_PATH_RANGE
    dictionary: str | Path = "dictionary_all_elements.npz"
    candidates: Sequence[str] | None = None

    # CNN
    model: str | Path | None = None
    threshold: float | Sequence[float] | str | Path = 0.5
    top: int = 3
    layers: bool = True
    layer_sigma: float = 5.0

    # ENDF element search
    search: bool = False
    search_sigma: float = DEFAULT_SIGMA
    max_elements: int = DEFAULT_MAX_ELEMENTS
    energy_range: tuple[float, float] = DEFAULT_ENERGY_RANGE
    min_transmission: float = DEFAULT_MIN_TRANSMISSION
    mismatch_chi2: float = DEFAULT_MISMATCH_CHI2
    tentative_fraction: float = DEFAULT_TENTATIVE_FRACTION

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
        if self.top < 1 or self.max_elements < 1:
            raise ValueError("top and max_elements must be at least 1.")
        # checks the segmentation settings now rather than part-way through run()
        self.segmentation_config()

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

        Returns:
            The result: the segmentation, and a record per section.

        Raises:
            ValueError, KeyError, OSError: If an input cannot be read or does
                not fit the others (e.g. runs as arrays without ``x_bins``).
        """
        say = print if self.verbose else (lambda *args, **kwargs: None)

        say("segmenting")
        exposure = None
        if self.normalised is not None:
            source = _workspace(self.normalised)
            if _is_workspace(source):
                transmission, uncertainty, shape, x_bins = normalised_workspace(
                    source, self.l2
                )
            else:
                transmission, uncertainty, shape, x_bins = load_normalised(
                    source, self.l2
                )
            segmentation = segment_normalised(
                transmission,
                uncertainty,
                self.shape or shape,
                self.segmentation_config(),
            )
        else:
            sample, shape, x_bins, sample_frames = _counts(self.sample, self.sample_key)
            empty, _, _, empty_frames = _counts(self.empty, self.empty_key)
            exposure = self.exposure
            if exposure is None:
                exposure = (
                    sample_frames / empty_frames
                    if sample_frames and empty_frames
                    else 1.0
                )
            say(f"exposure of the sample run relative to the empty run: {exposure:.4f}")
            segmentation = segment(
                sample, empty, self.shape or shape, self.segmentation_config(), exposure
            )
        if self.x_bins is not None:
            x_bins = np.asarray(self.x_bins, dtype=float)
        if x_bins is None:
            raise ValueError("The runs have no energy bins; give x_bins.")
        arrays = segmentation_arrays(segmentation, x_bins)
        say(f"{segmentation.n_regions} sections")

        model = classes = None
        if self.model is not None:
            from nrti_analysis.analysis.cnn import load_model

            model, classes = load_model(self.model)

        templates = None
        if self.calibrate or self.search:
            if self.candidates is not None:
                candidates = list(self.candidates)
            else:
                # every element with resonances in range, not just the
                # network's classes (see energy_calibration)
                candidates = list(dict.fromkeys(ALL_CANDIDATES + list(classes or [])))
            say(f"building the ENDF templates of {len(candidates)} elements")
            templates, _ = candidate_templates(self.dictionary, candidates)

        scale, estimate = 1.0, None
        if self.flight_path is not None:
            scale = (self.used_flight_path / self.flight_path) ** 2
        elif self.calibrate:
            say("finding the energy scale")
            estimate = segmentation_scale(
                arrays,
                templates,
                flight_path_range=self.flight_path_range,
                used_flight_path=self.used_flight_path,
            )
            scale = estimate.scale

        if model is not None:
            say("classifying with the CNN")
            sections = classify_sections(
                arrays,
                model,
                classes,
                top=self.top,
                threshold=self._threshold(),
                layers=self.layers,
                layer_sigma=self.layer_sigma,
                energy_scale=scale,
            )
        else:
            sections = section_records(arrays)

        if self.search:
            say("searching the sections for their elements")
            found = search_sections(
                arrays,
                templates,
                energy_scale=scale,
                energy_range=tuple(self.energy_range),
                min_transmission=self.min_transmission,
                sigma=self.search_sigma,
                max_elements=self.max_elements,
                mismatch_chi2=self.mismatch_chi2,
                tentative_fraction=self.tentative_fraction,
            )
            for record in found:
                section = sections[record["region"]]
                if "search" in record:
                    section["search"] = record["search"]
                elif "error" in record:
                    section["search_error"] = record["error"]

        return AnalysisResult(
            segmentation=segmentation,
            x_bins=np.asarray(x_bins, dtype=float),
            sections=sections,
            exposure=exposure,
            energy_scale=scale,
            flight_path=(
                None if scale == 1.0 else float(self.used_flight_path / np.sqrt(scale))
            ),
            scale_estimate=estimate,
            classes=classes,
            settings=self.settings(),
        )

    def _threshold(self):
        """The threshold, read from its file when it is one."""
        if isinstance(self.threshold, (str, Path)):
            return np.load(self.threshold)
        return self.threshold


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
            of others, and from the CNN ``element``, ``probabilities``,
            ``spread`` and ``layer``, and from the search ``search`` (a
            :class:`~nrti_analysis.analysis.element_search.SearchResult`).
        exposure: The sample run's exposure relative to the empty run's,
            or None for a normalised run.
        energy_scale: The recorded energy over the true one (1 when
            neither ``calibrate`` nor ``flight_path`` was given).
        flight_path: The true flight path that gives it, in metres.
        scale_estimate: The calibration's details, when it was run.
        classes: The CNN's classes, when it was run.
        settings: The settings of the analysis.
    """

    segmentation: Segmentation
    x_bins: np.ndarray
    sections: list[dict]
    exposure: float | None = None
    energy_scale: float = 1.0
    flight_path: float | None = None
    scale_estimate: ScaleEstimate | None = None
    classes: list[str] | None = None
    settings: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        def name(record):
            if record["open_beam"]:
                return "open beam"
            if "element" in record:
                return record["element"]
            if isinstance(record.get("search"), SearchResult):
                return "+".join(record["search"].elements) or "none"
            return "?"

        found = [name(s) for s in self.sections]
        return f"<AnalysisResult: {len(self.sections)} sections {found}>"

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
        if self.energy_scale != 1.0:
            lines.append(
                f"energies divided by {self.energy_scale:.4f} "
                f"(flight path {self.flight_path:.3f} m)"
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
            if isinstance(record.get("search"), SearchResult):
                record["search"] = record["search"].to_dict()
            sections.append(record)
        result = {
            "settings": self.settings,
            "exposure": self.exposure,
            "energy_scale": round(self.energy_scale, 5),
            "flight_path": None
            if self.flight_path is None
            else round(self.flight_path, 4),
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
        save_segmentation(path, self.segmentation, self.x_bins)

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


def _counts(value, key: str | None):
    """The counts of a run, its detector shape, bin edges and good frames.

    The shape, edges and frames are None when the run does not hold them.
    """
    value = _workspace(value)
    if _is_workspace(value):
        counts, shape, x_bins = workspace_counts(value)
        return counts, shape, x_bins, workspace_frames(value)
    if isinstance(value, (str, Path)):
        return _load_counts(Path(value), key)
    return np.asarray(value, dtype=float), None, None, None
