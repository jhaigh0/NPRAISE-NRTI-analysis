"""Train a CNN for a run's energy bins and instrument.

The network is trained on synthetic spectra made from the ENDF
cross-sections on the run's own energy bins, with its instrument's
resolution and its flux (:meth:`SyntheticGenerator.from_grid
<nrti_analysis.analysis.synthesize.SyntheticGenerator.from_grid>`). Every
combination of up to ``max_elements`` of the chosen elements gets
``n_samples`` spectra, each element at an areal density drawn
log-uniformly over the range in which it is visible. An element is labelled
present only when its own absorption is ``detect_sigma`` from flat at the
spectrum's counts, so an output means "detectably present". Each output is
a yes/no for one element (a sigmoid), so a spectrum can be called several
elements or ``none``.

With ``augment``, each spectrum also gets an energy-scale error, a resolution
width, a flat background and a slow baseline wave drawn from
:data:`AUGMENTATION`, which the measured spectra have and the model leaves
out.

An ensemble of several networks, each trained on its own synthetic spectra
from its own starting weights, averages their probabilities. With
``false_positive_rate``, a threshold per element is set on held-out
synthetic spectra (:func:`calibrate_thresholds`) and saved with the
network.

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
    "calibrate_thresholds",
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
    max_elements: int = 2,
    n_samples: int = 50,
    ensemble: int = 5,
    epochs: int = 30,
    augment: bool = True,
    count_range: tuple[float, float] = TRAINING_COUNT_RANGE,
    detect_sigma: float = 5.0,
    max_density: float = 0.3,
    features: str = "ratio",
    pool: int = 64,
    seed: int = 0,
    false_positive_rate: float | None = None,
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
        max_elements: The most elements in one training spectrum.
        n_samples: The spectra per combination of elements.
        ensemble: How many networks to train and average.
        epochs: The passes through the training set.
        augment: Whether to add the measurement effects of
            :data:`AUGMENTATION`.
        count_range: The counts per bin of the synthetic sample runs.
        detect_sigma: The significance at which an element of a training
            spectrum is labelled present.
        max_density: The thickest sample of any element, in atoms per barn.
        features: What the network reads (see
            :data:`~nrti_analysis.analysis.cnn.FEATURES`).
        pool: How many bins the pooling leaves.
        seed: The seed of the random number generators.
        false_positive_rate: When given, a threshold is set per element so
            that it is called in this share of the held-out synthetic spectra
            without it.
        verbose: Whether to print the progress.

    Returns:
        The trained network.

    Raises:
        ValueError: If a setting is out of range, or an element cannot be
            seen below ``max_density``.
        ImportError: If PyTorch is not installed.
    """
    import torch  # noqa: F401 - checked before the templates are built

    if ensemble < 1:
        raise ValueError(f"ensemble must be at least 1, but it is {ensemble}.")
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

    def dataset(data_seed: int):
        return build_mixture_dataset(
            generator,
            classes,
            n_samples=n_samples,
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
                f"training spectra of {len(classes)} elements"
            )
        network, _ = train(
            spectra,
            targets,
            epochs=epochs,
            seed=member_seed,
            pool=pool,
            classes=classes,
            features=features,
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
        "max_elements": max_elements,
        "n_samples": n_samples,
        "ensemble": ensemble,
        "epochs": epochs,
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
    """A synthetic training set of single elements and mixtures.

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
    if detect_sigma <= 0.0:
        raise ValueError(f"detect_sigma must be positive, but it is {detect_sigma}.")

    ranges = {}
    for symbol in symbols:
        found = generator.visible_density_range(
            symbol, sigma=detect_sigma, max_density=max_density
        )
        if found is None:
            raise ValueError(
                f"'{symbol}' cannot be seen at {detect_sigma} sigma below "
                f"{max_density} atoms per barn, so it cannot be trained on."
            )
        ranges[symbol] = np.log(found)

    rng = np.random.default_rng(seed)
    spectra: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for size in range(1, min(max_elements, len(symbols)) + 1):
        for combination in itertools.combinations(range(len(symbols)), size):
            names = [symbols[i] for i in combination]
            for _ in range(n_samples):
                densities = np.exp([rng.uniform(*ranges[name]) for name in names])
                result = generator.generate_mixture(
                    names,
                    densities,
                    n_samples=1,
                    seed=int(rng.integers(2**31)),
                    density=float(densities.sum()),
                )
                total = generator.transmission(names, densities)
                target = np.zeros(len(symbols))
                for index, name, density in zip(combination, names, densities):
                    own = generator.transmission([name], [density])
                    z = generator.significance(own, result.counts[0], total)
                    target[index] = float(z >= detect_sigma)
                spectra.append(result.spectra)
                targets.append(target)
    return np.vstack(spectra), np.vstack(targets)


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

    Returns:
        The trained network, and after each epoch the accuracy on the test
        set, or the mean training loss when there is none.

    Raises:
        ValueError: If the targets are 2D but ``classes`` does not match
            their columns.
    """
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
    )
    # the features are standardised inside the network
    model.set_normalisation(x_train.mean(dim=0), x_train.std(dim=0) + 1.0e-8)
    optimiser = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    loss_function = nn.BCEWithLogitsLoss() if multilabel else nn.CrossEntropyLoss()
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
        "--max-elements",
        type=int,
        default=2,
        help="The most elements in one training spectrum.",
    )
    parser.add_argument(
        "--n-samples", type=int, default=50, help="Spectra per combination."
    )
    parser.add_argument(
        "--ensemble", type=int, default=5, help="Networks to train and average."
    )
    parser.add_argument("--epochs", type=int, default=30, help="Passes per network.")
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
        default=None,
        help="Set and save a threshold per element at this false-positive rate "
        "on held-out synthetic spectra (default: none, 0.5 is used).",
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
            max_elements=args.max_elements,
            n_samples=args.n_samples,
            ensemble=args.ensemble,
            epochs=args.epochs,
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
