"""Train a CNN for a run's energy bins and instrument.

The network is trained on synthetic spectra made from the ENDF
cross-sections on the run's own energy bins, with its instrument's
resolution and its flux (:meth:`SyntheticGenerator.from_grid
<nrti_analysis.analysis.synthesize.SyntheticGenerator.from_grid>`). There
are ``per_element`` spectra per element; each holds each element with the
same chance, ``mean_elements`` of them on average and at most
``max_elements`` (:func:`build_sampled_dataset`), each at an areal density
drawn log-uniformly over the range in which it is visible. An element is
labelled present only when its own absorption is ``detect_sigma`` from flat
at the spectrum's counts, so an output means "detectably present". Each
output is a yes/no for one element (a sigmoid), so a spectrum can be called
several elements or ``none``.

With ``augment``, each spectrum also gets an energy-scale error, a resolution
width, a flat background and a slow baseline wave drawn from
:data:`AUGMENTATION`, which the measured spectra have and the model leaves
out.

By default the network has the template layout (see
:func:`~nrti_analysis.analysis.cnn.build_model`), with its elements'
templates (:func:`element_templates`) saved in it. An ensemble of several
networks, each trained on its own synthetic spectra from its own starting
weights, averages their probabilities. A threshold per element is set on
held-out synthetic spectra (:func:`calibrate_thresholds`) so that it is
called falsely in ``false_positive_rate`` of the spectra without it, and
saved with the network.

Needs PyTorch and safetensors.

Example::

    from nrti_analysis import NRTIAnalysis
    from nrti_analysis.analysis.training import train_network

    sections = NRTIAnalysis(sample="sample.nxs", empty="empty.nxs").segment()
    network = train_network(
        sections.x_bins,
        ["Au", "In", "Ag", "Gd", "Ta"],
        flux=sections.flux,
        instrument=sections.instrument,
        flight_path=sections.used_flight_path,
    )
    network.save("cnn.safetensors")

or from the command line, with a saved segmentation::

    nrti-train-cnn --segmentation regions.npz --elements Au In Ag Gd Ta \\
        --output cnn.safetensors
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.cnn import (
    FEATURES,
    LAYOUTS,
    MIN_RELATIVE_TRANSMISSION,
    Ensemble,
    _features,
    build_model,
    member_probabilities,
    save_model,
)
from nrti_analysis.analysis.synthesize import SynthesisConfig, SyntheticGenerator
from nrti_analysis.instrument import Instrument, get_instrument

__all__ = [
    "AUGMENTATION",
    "TRAINING_COUNT_RANGE",
    "TrainedNetwork",
    "build_dataset",
    "build_mixture_dataset",
    "build_sampled_dataset",
    "calibrate_thresholds",
    "element_templates",
    "main",
    "train",
    "train_network",
]

# The measurement effects added with augment: an energy scale off by up to
# 0.5 %, a resolution 0.8 to 1.25 times the instrument's, a flat background
# of up to 5 % and a slow baseline wave of up to 1 %.
AUGMENTATION = {
    "energy_shift": 0.005,
    "width_range": (0.8, 1.25),
    "background_range": (0.0, 0.05),
    "wave_amplitude": 0.01,
}

# The counts per bin of the synthetic sample runs, at the median of the flux.
# The sections of a segmentation sum many pixels, so the range reaches far
# above the counts of a single small sample; its top also sets the faintest
# density an element is trained at.
TRAINING_COUNT_RANGE = (300.0, 300000.0)

# The seed offset of the held-out spectra the thresholds are set on, so that
# no network is trained on them.
_HELD_OUT_SEED = 10**6


@dataclass
class TrainedNetwork:
    """A trained network and what is saved with it.

    Attributes:
        model: The network, or an :class:`~nrti_analysis.analysis.cnn.Ensemble`.
        classes: The element of each output.
        instrument: The name of the instrument it was trained for.
        x_bins: The energy bin edges it was trained on, in meV.
        thresholds: The per-element thresholds, or None (0.5 is then used).
        metadata: The training settings.
    """

    model: object
    classes: list[str]
    instrument: str
    x_bins: np.ndarray
    thresholds: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        """Save the network to a ``.safetensors`` file (see :func:`~nrti_analysis.analysis.cnn.save_model`)."""
        return save_model(
            self.model,
            path,
            self.classes,
            metadata=self.metadata,
            thresholds=self.thresholds,
            instrument=self.instrument,
            x_bins=self.x_bins,
        )


def train_network(
    x_bins: np.ndarray,
    elements: Sequence[str],
    *,
    flux: str | Path | np.ndarray | None = None,
    instrument: str | Instrument | None = None,
    flight_path: float | None = None,
    per_element: int = 275,
    mean_elements: float = 2.0,
    max_elements: int = 4,
    ensemble: int = 3,
    epochs: int = 10,
    layout: str = "template",
    balance: bool = True,
    augment: bool = True,
    count_range: tuple[float, float] = TRAINING_COUNT_RANGE,
    detect_sigma: float = 5.0,
    max_density: float = 0.3,
    features: str = "ratio",
    pool: int = 64,
    seed: int = 0,
    false_positive_rate: float | None = 0.02,
    verbose: bool = True,
) -> TrainedNetwork:
    """Train a network to find ``elements`` in spectra binned like ``x_bins``.

    Args:
        x_bins: The energy bin edges of the runs to classify, in meV.
        elements: The elements to train on.
        flux: The shape of the neutron flux: the empty run's counts in each
            bin, or a file (see
            :func:`~nrti_analysis.analysis.synthesize.load_flux`). By default
            the instrument's.
        instrument: The instrument, for its resolution. By default
            :data:`nrti_analysis.instrument.DEFAULT`.
        flight_path: The flight path the runs' energies were converted with,
            in metres. By default the instrument's.
        per_element: The training spectra per network, per element.
        mean_elements: The mean number of elements in a training spectrum
            (at most half the elements).
        max_elements: The most elements in one training spectrum.
        ensemble: How many networks to train and average.
        epochs: The passes through the training set.
        layout: The layout of the networks (see
            :func:`~nrti_analysis.analysis.cnn.build_model`).
        balance: Whether to weight each element's spectra with it by how
            rare they are (see :func:`train`).
        augment: Whether to add the measurement effects of
            :data:`AUGMENTATION`.
        count_range: The counts per bin of the synthetic sample runs.
        detect_sigma: The significance at which an element of a training
            spectrum is labelled present.
        max_density: The thickest sample of any element, in atoms per barn.
        features: What the network reads (see
            :data:`~nrti_analysis.analysis.cnn.FEATURES`).
        pool: How many bins the pooling leaves (not with the template
            layout).
        seed: The seed of the random number generators.
        false_positive_rate: A threshold is set per element so that it is
            called in this share of the held-out synthetic spectra without
            it. None leaves the thresholds out (0.5 is then used).
        verbose: Whether to print the progress.

    Returns:
        The trained network.

    Raises:
        ValueError: If a setting is out of range, or an element cannot be
            seen below ``max_density``.
        ImportError: If PyTorch is not installed.
    """
    import torch  # noqa: F401 - checked before the spectra are made

    if ensemble < 1:
        raise ValueError(f"ensemble must be at least 1, but it is {ensemble}.")
    if per_element < 1:
        raise ValueError(f"per_element must be at least 1, but it is {per_element}.")
    if layout not in LAYOUTS:
        raise ValueError(f"The layout must be one of {LAYOUTS}, not '{layout}'.")
    classes = sorted(dict.fromkeys(elements))
    if not classes:
        raise ValueError("No elements to train on.")
    edges = np.asarray(x_bins, dtype=float)
    instrument = get_instrument(instrument)
    settings = dict(AUGMENTATION) if augment else {}
    config = SynthesisConfig.for_instrument(
        instrument,
        flight_path=flight_path,
        rebin_width=float(np.median(np.diff(np.log(edges)))),
        count_range=tuple(count_range),
        **settings,
    )
    generator = SyntheticGenerator.from_grid(
        edges, classes, config=config, flux=instrument.flux if flux is None else flux
    )
    # an element in every spectrum could not be learnt to be absent
    mean = min(mean_elements, len(classes) / 2.0)
    templates = None
    if layout == "template":
        templates = element_templates(
            generator, classes, detect_sigma=detect_sigma, max_density=max_density
        )

    def dataset(data_seed: int):
        return build_sampled_dataset(
            generator,
            classes,
            per_element * len(classes),
            mean_elements=mean,
            max_elements=max_elements,
            detect_sigma=detect_sigma,
            max_density=max_density,
            seed=data_seed,
        )

    members = []
    for member in range(ensemble):
        member_seed = 1000 * seed + member
        spectra, targets = dataset(member_seed)
        if verbose:
            print(
                f"network {member + 1} of {ensemble}: {spectra.shape[0]} "
                f"training spectra of {len(classes)} elements",
                flush=True,
            )
        network, _ = train(
            spectra,
            targets,
            epochs=epochs,
            seed=member_seed,
            pool=pool,
            classes=classes,
            features=features,
            balance=balance,
            layout=layout,
            templates=templates,
            verbose=verbose,
        )
        members.append(network)
    model = members[0] if ensemble == 1 else Ensemble(members)

    thresholds = None
    if false_positive_rate is not None:
        spectra, targets = dataset(_HELD_OUT_SEED + seed)
        probabilities = member_probabilities(model, spectra).mean(axis=0)
        thresholds = calibrate_thresholds(probabilities, targets, false_positive_rate)
        if verbose:
            print(
                "thresholds: "
                + ", ".join(f"{c} {t:.2f}" for c, t in zip(classes, thresholds))
            )

    metadata = {
        "elements": classes,
        "per_element": per_element,
        "mean_elements": mean,
        "max_elements": max_elements,
        "ensemble": ensemble,
        "epochs": epochs,
        "layout": layout,
        "balance": balance,
        "augment": augment,
        "count_range": list(count_range),
        "detect_sigma": detect_sigma,
        "max_density": max_density,
        "features": features,
        "pool": pool,
        "seed": seed,
        "flight_path": config.flight_path,
        "false_positive_rate": false_positive_rate,
    }
    return TrainedNetwork(model, classes, instrument.name, edges, thresholds, metadata)


def _smooth_basis(centres: np.ndarray) -> np.ndarray:
    """Smooth terms over the bins: 1, u, u^2, u^3 in u ~ ln E, and E^-1/2."""
    log_e = np.log(centres)
    u = (log_e - log_e.mean()) / max(np.ptp(log_e) / 2.0, 1.0e-12)
    slow = 1.0 / np.sqrt(centres)
    slow = (slow - slow.mean()) / max(slow.std(), 1.0e-12)
    return np.stack([np.ones_like(u), u, u**2, u**3, slow], axis=1)


def _without_baseline(
    depth: np.ndarray, basis: np.ndarray, iterations: int = 4, k: float = 1.5
) -> np.ndarray:
    """Each row of optical depth less a smooth baseline fitted below its dips.

    The baseline is refitted to the bins whose residual is within ``k``
    robust standard deviations above it, so the dips do not pull it up.
    """
    out = np.empty_like(depth)
    for row, values in enumerate(depth):
        kept = np.ones(values.size, dtype=bool)
        for _ in range(iterations):
            coefficients, *_ = np.linalg.lstsq(basis[kept], values[kept], rcond=None)
            residual = values - basis @ coefficients
            spread = 1.4826 * np.median(np.abs(residual - np.median(residual)))
            kept = residual < k * spread + 1.0e-6
            if kept.sum() < basis.shape[1]:
                break
        out[row] = residual
    return out


def element_templates(
    generator: SyntheticGenerator,
    symbols: Sequence[str],
    *,
    detect_sigma: float = 5.0,
    max_density: float = 0.3,
    fractions: Sequence[float] = (0.25, 0.75),
) -> np.ndarray:
    """Where each element's dips are, for the template network.

    Each template is the optical depth of the element alone, as the
    generator's instrument sees it, less a smooth baseline, so that only
    its dips are left. Each element gets one template per fraction of the
    way through its visible density range (in log density), so that a thin
    and a thick sample, whose dips differ in shape, are both described.

    Args:
        generator: The generator of the network's bins and instrument.
        symbols: The elements, in the order of the network's outputs.
        detect_sigma: The significance at which an element counts as seen.
        max_density: The thickest sample of any element, in atoms per barn.
        fractions: Where in each element's visible range (0 to 1) its
            templates are taken.

    Returns:
        The templates, of shape (elements, fractions, bins).

    Raises:
        ValueError: If an element cannot be seen at any density.
    """
    labeller = _Labeller.of(generator, symbols, detect_sigma, max_density)
    basis = _smooth_basis(generator.centres)
    templates = []
    for symbol in symbols:
        low, high = labeller.ranges[symbol]
        densities = np.exp([low + f * (high - low) for f in fractions])
        transmission = np.atleast_2d(
            generator.transmission([symbol], densities[:, None])
        )
        ratio = transmission / np.median(transmission, axis=1, keepdims=True)
        depth = -np.log(np.clip(ratio, MIN_RELATIVE_TRANSMISSION, None))
        templates.append(_without_baseline(depth, basis))
    return np.stack(templates)


def build_dataset(
    generator: SyntheticGenerator,
    symbols: Sequence[str],
    *,
    n_samples: int = 50,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """A synthetic training set of one element per spectrum.

    Args:
        generator: The generator the spectra come from.
        symbols: The elements to generate spectra for.
        n_samples: How many spectra to generate for each element.
        seed: The seed of the random number generator. Each element gets its
            own (``seed`` plus its index).

    Returns:
        The spectra and the label of each one.
    """
    spectra: list[np.ndarray] = []
    labels: list[str] = []
    for index, symbol in enumerate(symbols):
        result = generator.generate(symbol, n_samples=n_samples, seed=seed + index)
        spectra.append(result.spectra)
        labels.extend([symbol] * result.spectra.shape[0])
    return np.vstack(spectra), np.asarray(labels)


class _Labeller:
    """Draws visible densities and labels what a spectrum detectably holds.

    Each element's own transmission is read from a table over its visible
    density range, interpolated in log density, so a spectrum needs only
    its own transmission to be resolved.
    """

    TABLE_SIZE = 48

    @classmethod
    def of(cls, generator, symbols, detect_sigma, max_density):
        """The labeller of a generator, made once per setting."""
        cache = generator.__dict__.setdefault("_labellers", {})
        key = (tuple(symbols), float(detect_sigma), float(max_density))
        if key not in cache:
            cache[key] = cls(generator, symbols, detect_sigma, max_density)
        return cache[key]

    def __init__(self, generator, symbols, detect_sigma, max_density):
        if detect_sigma <= 0.0:
            raise ValueError(
                f"detect_sigma must be positive, but it is {detect_sigma}."
            )
        self.generator = generator
        self.symbols = list(symbols)
        self.detect_sigma = detect_sigma
        self.ranges = {}
        self.tables = {}
        for symbol in self.symbols:
            found = generator.visible_density_range(
                symbol, sigma=detect_sigma, max_density=max_density
            )
            if found is None:
                raise ValueError(
                    f"'{symbol}' cannot be seen at {detect_sigma} sigma below "
                    f"{max_density} atoms per barn, so it cannot be trained on."
                )
            low, high = np.log(found)
            grid = np.linspace(low, high, self.TABLE_SIZE)
            table = generator.transmission([symbol], np.exp(grid)[:, None])
            self.ranges[symbol] = (low, high)
            self.tables[symbol] = (grid, np.log(np.clip(table, 1.0e-300, None)))

    def draw(self, rng, names):
        """Areal densities of ``names``, each log-uniform over its visible range."""
        return np.exp([rng.uniform(*self.ranges[name]) for name in names])

    def own(self, symbol, density):
        """The transmission of ``density`` of ``symbol`` alone."""
        grid, table = self.tables[symbol]
        position = np.clip(
            np.interp(np.log(density), grid, np.arange(grid.size)), 0, None
        )
        below = min(int(position), grid.size - 2)
        weight = position - below
        return np.exp((1.0 - weight) * table[below] + weight * table[below + 1])

    def spectrum(self, rng, names):
        """One spectrum of ``names`` (possibly none) and its 0/1 targets.

        The targets are one per element of ``symbols``, in that order.
        """
        densities = self.draw(rng, names)
        result = self.generator.generate_parts(
            names, densities[None, :], seed=int(rng.integers(2**31))
        )
        target = np.zeros(len(self.symbols))
        for name, density in zip(names, densities):
            z = self.generator.significance(
                self.own(name, density), result.counts[0], result.transmission[0]
            )
            target[self.symbols.index(name)] = float(z >= self.detect_sigma)
        return result.spectra[0], target


def build_mixture_dataset(
    generator: SyntheticGenerator,
    symbols: Sequence[str],
    *,
    n_samples: int = 50,
    max_elements: int = 2,
    detect_sigma: float = 5.0,
    max_density: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """A synthetic training set of every combination of the elements.

    Every combination of up to ``max_elements`` elements gets ``n_samples``
    spectra. Each element of a spectrum draws its areal density
    log-uniformly over the range in which it is visible
    (:meth:`~nrti_analysis.analysis.synthesize.SyntheticGenerator.visible_density_range`).
    An element is labelled present only when its own part of the spectrum
    is ``detect_sigma`` from flat at that spectrum's counts
    (:meth:`~nrti_analysis.analysis.synthesize.SyntheticGenerator.significance`);
    a spectrum in which none is has no label.

    Args:
        generator: The generator the spectra come from.
        symbols: The elements to generate spectra for.
        n_samples: How many spectra to generate for each combination.
        max_elements: The most elements in one spectrum.
        detect_sigma: The significance at which an element counts as present.
        max_density: The thickest sample of any element, in atoms per barn.
        seed: The seed of the random number generator.

    Returns:
        The spectra, and one row per spectrum of 0/1 targets, one column per
        element of ``symbols``.

    Raises:
        ValueError: If ``max_elements`` is below 1, ``detect_sigma`` is not
            positive, or an element cannot be seen at any density.
    """
    if max_elements < 1:
        raise ValueError(f"max_elements must be at least 1, but it is {max_elements}.")
    labeller = _Labeller.of(generator, symbols, detect_sigma, max_density)
    rng = np.random.default_rng(seed)
    rows = [
        labeller.spectrum(rng, [symbols[i] for i in combination])
        for size in range(1, min(max_elements, len(symbols)) + 1)
        for combination in itertools.combinations(range(len(symbols)), size)
        for _ in range(n_samples)
    ]
    return np.vstack([r[0] for r in rows]), np.vstack([r[1] for r in rows])


def build_sampled_dataset(
    generator: SyntheticGenerator,
    symbols: Sequence[str],
    n_spectra: int,
    *,
    mean_elements: float = 2.0,
    max_elements: int = 4,
    others: Sequence[str] = (),
    mean_others: float = 0.5,
    detect_sigma: float = 5.0,
    max_density: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """A synthetic training set in which each element is drawn independently.

    Each spectrum holds each element with probability ``mean_elements``
    divided by the number of elements, so the size of the set can grow in
    proportion to the number of elements rather than with the number of
    combinations. A spectrum drawing more than ``max_elements`` keeps a
    random ``max_elements`` of them; one drawing none has no resonances.
    Densities and labels are as in :func:`build_mixture_dataset`.

    Elements in ``others`` are added in the same way, ``mean_others`` per
    spectrum on average, but never labelled, so that the network learns
    not to take their resonances for those of the elements it reports.

    Args:
        generator: The generator the spectra come from.
        symbols: The elements to generate spectra for.
        n_spectra: How many spectra to generate.
        mean_elements: The mean number of elements drawn per spectrum.
        max_elements: The most elements of ``symbols`` in one spectrum.
        others: Elements that are drawn but never labelled. The generator
            needs their templates.
        mean_others: The mean number of ``others`` drawn per spectrum.
        detect_sigma: The significance at which an element counts as present.
        max_density: The thickest sample of any element, in atoms per barn.
        seed: The seed of the random number generator.

    Returns:
        The spectra, and one row per spectrum of 0/1 targets, one column per
        element of ``symbols``.

    Raises:
        ValueError: If a setting is out of range, or an element cannot be
            seen at any density.
    """
    if max_elements < 1:
        raise ValueError(f"max_elements must be at least 1, but it is {max_elements}.")
    if not 0.0 < mean_elements <= len(symbols):
        raise ValueError(
            f"mean_elements must be in (0, {len(symbols)}], but it is {mean_elements}."
        )
    symbols = list(symbols)
    others = [o for o in others if o not in symbols]
    labeller = _Labeller.of(generator, symbols + others, detect_sigma, max_density)
    rng = np.random.default_rng(seed)
    chance = mean_elements / len(symbols)
    other_chance = mean_others / len(others) if others else 0.0
    rows = []
    for _ in range(n_spectra):
        drawn = np.flatnonzero(rng.random(len(symbols)) < chance)
        if drawn.size > max_elements:
            drawn = np.sort(rng.choice(drawn, max_elements, replace=False))
        names = [symbols[i] for i in drawn]
        if others:
            names += [
                others[i]
                for i in np.flatnonzero(rng.random(len(others)) < other_chance)
            ]
        rows.append(labeller.spectrum(rng, names))
    targets = np.vstack([r[1] for r in rows])[:, : len(symbols)]
    return np.vstack([r[0] for r in rows]), targets


def train(
    train_spectra: np.ndarray,
    train_labels: np.ndarray,
    test_spectra: np.ndarray | None = None,
    test_labels: np.ndarray | None = None,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    seed: int = 0,
    learning_rate: float = 1.0e-3,
    weight_decay: float = 1.0e-2,
    pool: int = 64,
    verbose: bool = True,
    classes: Sequence[str] | None = None,
    threshold: float = 0.5,
    features: str = "ratio",
    balance: bool = False,
    layout: str = "full",
    templates: np.ndarray | None = None,
) -> tuple[object, list[float]]:
    """Train one network.

    With a 1D array of labels the network picks one element per spectrum
    (softmax and cross-entropy). With a 2D array of 0/1 targets, one column
    per element of ``classes``, it says yes or no to each element (sigmoid
    and binary cross-entropy). On the test set, a spectrum of the
    multi-label network counts as right only when its element is the only
    one above ``threshold``.

    Args:
        train_spectra: The training spectra.
        train_labels: The label of each training spectrum, or a 0/1 row of
            targets per spectrum.
        test_spectra: Spectra to score after each epoch, if any.
        test_labels: The element of each test spectrum.
        epochs: The passes through the training set.
        batch_size: The spectra per optimiser step.
        seed: The seed of the random number generators.
        learning_rate: The learning rate of the optimiser (Adam).
        weight_decay: The weight decay of the optimiser.
        pool: How many bins the pooling leaves.
        verbose: Whether to print the progress every 10 epochs.
        classes: The element of each column of 2D targets.
        threshold: The probability above which the multi-label network calls
            an element present, on the test set.
        features: What the network reads (see
            :data:`~nrti_analysis.analysis.cnn.FEATURES`).
        balance: For 2D targets, whether to weight each element's positive
            spectra by its ratio of negatives to positives, so that a rare
            element is not pushed towards absent.
        layout: The layout of the network (see
            :func:`~nrti_analysis.analysis.cnn.build_model`).
        templates: For the ``'template'`` layout, each class's templates
            (:func:`element_templates`).

    Returns:
        The trained network, and after each epoch the accuracy on the test
        set, or the mean training loss when there is none.

    Raises:
        ValueError: If the targets are 2D but ``classes`` does not match
            their columns, or the template layout has no templates.
    """
    if layout == "template" and templates is None:
        raise ValueError("The template layout needs the templates of the classes.")
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    train_labels = np.asarray(train_labels)
    multilabel = train_labels.ndim == 2
    if multilabel:
        if classes is None or len(classes) != train_labels.shape[1]:
            raise ValueError("The multi-label targets need one class per column.")
        classes = list(classes)
    else:
        classes = sorted(set(train_labels))
    index = {name: position for position, name in enumerate(classes)}

    x_train = torch.tensor(_features(train_spectra, features), dtype=torch.float32)
    if multilabel:
        y_train = torch.tensor(train_labels, dtype=torch.float32)
    else:
        y_train = torch.tensor(
            [index[label] for label in train_labels], dtype=torch.long
        )
    tested = test_spectra is not None
    if tested:
        x_test = torch.tensor(_features(test_spectra, features), dtype=torch.float32)
        y_test = torch.tensor([index[label] for label in test_labels], dtype=torch.long)
        if multilabel:
            # a test spectrum holds its own element and nothing else
            test_targets = nn.functional.one_hot(y_test, len(classes)).bool()

    model = build_model(
        len(classes),
        x_train.shape[1],
        pool=pool,
        multilabel=multilabel,
        features=features,
        layout=layout,
        templates=templates,
    )
    # the features are standardised inside the network
    model.set_normalisation(x_train.mean(dim=0), x_train.std(dim=0) + 1.0e-8)
    optimiser = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    if multilabel:
        weight = None
        if balance:
            positives = y_train.sum(dim=0).clamp(min=1.0)
            weight = ((len(y_train) - positives) / positives).clamp(min=1.0)
        loss_function = nn.BCEWithLogitsLoss(pos_weight=weight)
    else:
        loss_function = nn.CrossEntropyLoss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    history: list[float] = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch_x, batch_y in loader:
            optimiser.zero_grad()
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimiser.step()
            losses.append(float(loss.detach()))
        model.eval()
        if tested:
            with torch.no_grad():
                outputs = model(x_test)
                if multilabel:
                    present = torch.sigmoid(outputs) > threshold
                    right = (present == test_targets).all(dim=1)
                else:
                    right = outputs.argmax(dim=1) == y_test
            history.append(float(right.float().mean()))
        else:
            history.append(float(np.mean(losses)))
        if verbose and (epoch + 1) % 10 == 0:
            name = "accuracy" if tested else "loss"
            print(f"  epoch {epoch + 1:3d}: {name} {history[-1]:.3f}")
    return model, history


def calibrate_thresholds(
    probabilities: np.ndarray,
    targets: np.ndarray,
    false_positive_rate: float = 0.02,
) -> np.ndarray:
    """One threshold per element, set by its false-positive rate.

    For each element, the threshold is the ``1 - false_positive_rate``
    quantile of its outputs on the spectra in which it is not present, so
    every element is called falsely at the same rate.

    Args:
        probabilities: The outputs, one row per spectrum and one column per
            element.
        targets: The 0/1 labels, of the same shape.
        false_positive_rate: The share of the spectra without an element in
            which it may be called.

    Returns:
        One threshold per element.

    Raises:
        ValueError: If the shapes differ, the rate is not in (0, 1), or an
            element is present in every spectrum.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets)
    if probabilities.ndim != 2 or probabilities.shape != targets.shape:
        raise ValueError(
            f"The probabilities {probabilities.shape} and the targets "
            f"{targets.shape} must have the same 2D shape."
        )
    if not 0.0 < false_positive_rate < 1.0:
        raise ValueError(
            f"false_positive_rate must be in (0, 1), but it is {false_positive_rate}."
        )
    thresholds = np.empty(probabilities.shape[1])
    for column in range(probabilities.shape[1]):
        absent = probabilities[targets[:, column] == 0, column]
        if absent.size == 0:
            raise ValueError(f"Element {column} is present in every spectrum.")
        thresholds[column] = np.quantile(absent, 1.0 - false_positive_rate)
    return thresholds


def main(argv: Sequence[str] | None = None) -> int:
    """Train a network for the energy bins and instrument of a segmentation."""
    from nrti_analysis.analysis.energy_calibration import (
        instrument_name_of,
        run_flux,
        used_flight_path_of,
    )
    from nrti_analysis.analysis.segmentation import load_sections

    parser = argparse.ArgumentParser(
        description="Train a CNN on synthetic ENDF spectra with the energy bins, "
        "instrument and flux of a saved segmentation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--segmentation",
        required=True,
        type=Path,
        help="A segmentation .npz file from nrti-segment, binned like the runs "
        "to classify.",
    )
    parser.add_argument(
        "--elements", required=True, nargs="+", help="The elements to train on."
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="The .safetensors file to write."
    )
    parser.add_argument(
        "--per-element",
        type=int,
        default=275,
        help="Training spectra per network, per element.",
    )
    parser.add_argument(
        "--mean-elements",
        type=float,
        default=2.0,
        help="The mean number of elements in a training spectrum.",
    )
    parser.add_argument(
        "--max-elements",
        type=int,
        default=4,
        help="The most elements in one training spectrum.",
    )
    parser.add_argument(
        "--ensemble", type=int, default=3, help="Networks to train and average."
    )
    parser.add_argument("--epochs", type=int, default=10, help="Passes per network.")
    parser.add_argument(
        "--layout", choices=LAYOUTS, default="template", help="The network's layout."
    )
    parser.add_argument(
        "--balance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Weight each element's spectra with it by how rare they are.",
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add an energy shift, a resolution width, a background and a "
        "baseline wave to each spectrum.",
    )
    parser.add_argument(
        "--count-range",
        type=float,
        nargs=2,
        default=TRAINING_COUNT_RANGE,
        metavar=("LOW", "HIGH"),
        help="The counts per bin of the synthetic sample runs.",
    )
    parser.add_argument(
        "--detect-sigma",
        type=float,
        default=5.0,
        help="An element is labelled present at this significance.",
    )
    parser.add_argument(
        "--max-density",
        type=float,
        default=0.3,
        help="The thickest sample of any element, in atoms per barn.",
    )
    parser.add_argument(
        "--features", choices=FEATURES, default="ratio", help="What the network reads."
    )
    parser.add_argument(
        "--false-positive-rate",
        type=float,
        default=0.02,
        help="Set and save a threshold per element at this false-positive rate "
        "on held-out synthetic spectra.",
    )
    parser.add_argument("--seed", type=int, default=0, help="The random seed.")
    args = parser.parse_args(argv)

    try:
        data = load_sections(args.segmentation)
        if "x_bins" not in data:
            raise KeyError("The segmentation has no 'x_bins'.")
        network = train_network(
            data["x_bins"],
            args.elements,
            flux=run_flux(data),
            instrument=instrument_name_of(data),
            flight_path=used_flight_path_of(data),
            per_element=args.per_element,
            mean_elements=args.mean_elements,
            max_elements=args.max_elements,
            ensemble=args.ensemble,
            epochs=args.epochs,
            layout=args.layout,
            balance=args.balance,
            augment=args.augment,
            count_range=tuple(args.count_range),
            detect_sigma=args.detect_sigma,
            max_density=args.max_density,
            features=args.features,
            seed=args.seed,
            false_positive_rate=args.false_positive_rate,
        )
    except (OSError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(
            f"Error: training needs PyTorch and safetensors ({exc}).", file=sys.stderr
        )
        return 2
    print(f"wrote {network.save(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
