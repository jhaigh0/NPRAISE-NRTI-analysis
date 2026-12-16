"""The 1D CNN that identifies the elements of a neutron spectrum.

This module holds what is needed to use a trained network: building it,
saving and loading it (as ``.safetensors`` files), and predicting with it.
Networks are trained by :mod:`nrti_analysis.analysis.training`.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from nrti_analysis.instrument import get_instrument

__all__ = [
    "FEATURES",
    "Ensemble",
    "binning_error",
    "build_model",
    "bundled_models",
    "instrument_warning",
    "load_model",
    "member_probabilities",
    "predict",
    "save_model",
]


# The version of the file layout written by save_model; a file of a later
# version is refused by load_model rather than misread.
MODEL_FORMAT = 1

# The networks shipped with the package, loaded by name (``load_model("default")``).
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# The kinds of features a network can be trained on, see _features.
FEATURES = ("ratio", "depth")

# The layouts of the network, see build_model.
LAYOUTS = ("full", "halved", "template")

# The smallest transmission, relative to the level of the spectrum, that
# the optical depth is taken of. Black resonances and empty bins would
# otherwise give an infinite or noise-dominated depth.
MIN_RELATIVE_TRANSMISSION = 1.0e-3


def _features(spectra: np.ndarray, kind: str = "ratio") -> np.ndarray:
    """The features of the spectra.

    The level of each spectrum is removed, so that the network cannot
    use the brightness of the sample to identify it. Two kinds are
    available:

    - ``'ratio'``: the transmission divided by its median. A dip in the
      measurement is a dip in the features.
    - ``'depth'``: the optical depth relative to the median,
      ``-ln(T / median(T))``. The optical depths of the elements of a
      mixture add (the transmissions multiply), so a mixture is the sum
      of its parts, which suits convolutions and linear models better
      than a product. The transmission is clipped at
      ``MIN_RELATIVE_TRANSMISSION`` of the level first.

    Args:
        spectra: The spectra, one row per spectrum.
        kind: One of :data:`FEATURES`.

    Returns:
        The features, the same shape as the input.

    Raises:
        ValueError: If ``kind`` is not known.
    """
    ratio = spectra / np.median(spectra, axis=1, keepdims=True)
    if kind == "ratio":
        return ratio
    if kind == "depth":
        return -np.log(np.clip(ratio, MIN_RELATIVE_TRANSMISSION, None))
    raise ValueError(f"The features must be one of {FEATURES}, not '{kind}'.")


def build_model(
    n_classes: int,
    n_features: int,
    pool: int = 64,
    multilabel: bool = False,
    features: str = "ratio",
    layout: str = "full",
    templates: np.ndarray | None = None,
    template_kinds: int = 2,
):
    """Build the network.

    With the ``'full'`` and ``'halved'`` layouts, the network is three
    convolutional blocks followed by an average pooling and a linear layer
    with one output per element. The pooling keeps the network from
    depending on exactly where in the spectrum a resonance sits, which is
    the main nuisance parameter of the measurement. A larger pool keeps
    more of the positional information, at the cost of more parameters in
    the head.

    With the ``'template'`` layout, the convolutional blocks are followed
    by a pooling per element: the features are averaged under that
    element's dips, weighted by its template (its own optical depth, see
    :func:`~nrti_analysis.analysis.training.element_templates`). One small
    head, shared by every element, turns those averages and the average
    over the whole spectrum into the element's output. The network is told
    where each element's dips are rather than learning it, so it needs
    fewer weights and learns from every element at once.

    Args:
        n_classes: How many elements there are.
        n_features: How many bins each spectrum has.
        pool: How many bins the pooling leaves.
        multilabel: Whether each output is an independent yes/no for
            its element (a sigmoid) rather than one of a set of
            exclusive classes (a softmax). The layers are the same; the
            flag decides how the outputs are trained and read.
        features: The kind of features the network reads, see
            :func:`_features`. It is kept with the network, so that a
            saved network is always given the features it was trained on.
        layout: ``'full'`` keeps every bin through the three blocks;
            ``'halved'`` halves the bins after each of the first two (by a
            max pooling), which takes about half the time; ``'template'``
            pools per element (see above).
        templates: For the ``'template'`` layout, each element's templates
            on the network's bins: an array of shape (``n_classes``,
            kinds, ``n_features``). Left out, they are zeros, to be loaded
            with the weights.
        template_kinds: The templates per element when ``templates`` is
            left out.

    Returns:
        The network, ready to be trained.

    Raises:
        ValueError: If a setting is not known, or the templates do not
            match the classes and bins.
    """
    import torch
    from torch import nn

    class Block(nn.Module):
        """A convolution, a normalisation and an activation, with an optional skip."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            dilation: int = 1,
            residual: bool = False,
        ):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    7,
                    padding=3 * dilation,
                    dilation=dilation,
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
            )
            self.skip = None
            if residual:
                self.skip = (
                    nn.Identity()
                    if in_channels == out_channels
                    else nn.Conv1d(in_channels, out_channels, 1)
                )

        def forward(self, x):
            y = self.layers(x)
            return y if self.skip is None else y + self.skip(x)

    class Standardised(nn.Module):
        """A network whose features are standardised inside it.

        The standardisation is part of the network, so that the same
        normalisation is used when the network is trained and when it is
        used to predict.
        """

        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.zeros(1, n_features))
            self.register_buffer("scale", torch.ones(1, n_features))

        def set_normalisation(self, mean, scale):
            """Set the mean and the scale of the features.

            Args:
                mean: The mean of each feature.
                scale: The standard deviation of each feature.
            """
            self.mean.copy_(mean.reshape(1, -1))
            self.scale.copy_(scale.reshape(1, -1))

        def standardise(self, x):
            return ((x - self.mean) / self.scale).unsqueeze(1)

    class SpectrumCNN(Standardised):
        """A 1D CNN for neutron spectra."""

        def __init__(self):
            super().__init__()
            halve = layout == "halved"
            self.features = nn.Sequential(
                Block(1, 32),
                *([nn.MaxPool1d(2)] if halve else []),
                Block(32, 64),
                *([nn.MaxPool1d(2)] if halve else []),
                Block(64, 128),
            )
            self.pool = nn.AdaptiveAvgPool1d(pool)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * pool, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, n_classes),
            )

        def forward(self, x):
            return self.head(self.pool(self.features(self.standardise(x))))

    class TemplateCNN(Standardised):
        """A 1D CNN that pools its features under each element's dips."""

        CHANNELS = 64

        def __init__(self, kinds: int):
            super().__init__()
            c = self.CHANNELS
            # the dilations widen what each feature sees without more bins lost
            self.features = nn.Sequential(
                Block(1, 32),
                nn.MaxPool1d(2),
                Block(32, c, residual=True),
                Block(c, c, dilation=2, residual=True),
                Block(c, c, dilation=4, residual=True),
            )
            self.register_buffer(
                "weights", torch.zeros(n_classes, kinds, n_features // 2)
            )
            self.head = nn.Sequential(
                nn.Linear(c * (kinds + 1), 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 1),
            )
            self.bias = nn.Parameter(torch.zeros(n_classes))

        def set_templates(self, templates):
            """Set the templates the features are pooled with.

            Args:
                templates: Each element's templates on the network's bins,
                    of shape (classes, kinds, bins); only their positive
                    part is used.
            """
            t = torch.as_tensor(np.asarray(templates), dtype=torch.float32)
            # to the bins left after the first pooling, then to weights summing to 1
            t = nn.functional.avg_pool1d(t, 2).clamp(min=0.0)
            self.weights.copy_(t / t.sum(dim=-1, keepdim=True).clamp(min=1.0e-8))

        def forward(self, x):
            h = self.features(self.standardise(x))
            under = torch.einsum("bcn,jkn->bjkc", h, self.weights)
            batch, classes = under.shape[:2]
            overall = h.mean(dim=-1)[:, None, :].expand(batch, classes, -1)
            z = torch.cat([under.reshape(batch, classes, -1), overall], dim=-1)
            return self.head(z).squeeze(-1) + self.bias

    if layout not in LAYOUTS:
        raise ValueError(f"The layout must be one of {LAYOUTS}, not '{layout}'.")
    if layout == "template":
        if templates is not None:
            shape = np.shape(templates)
            if len(shape) != 3 or shape[0] != n_classes or shape[2] != n_features:
                raise ValueError(
                    f"The templates have shape {shape}, not ({n_classes}, kinds, "
                    f"{n_features})."
                )
            template_kinds = shape[1]
        model = TemplateCNN(template_kinds)
        if templates is not None:
            model.set_templates(templates)
    else:
        model = SpectrumCNN()
    model.layout = layout
    model.pool_size = int(pool)
    model.multilabel = bool(multilabel)
    if features not in FEATURES:
        raise ValueError(f"The features must be one of {FEATURES}, not '{features}'.")
    model.feature_kind = features
    return model


def save_model(
    model,
    path: str | Path,
    classes: Sequence[str],
    *,
    metadata: dict | None = None,
    thresholds: Sequence[float] | None = None,
    instrument: str | None = None,
    x_bins: np.ndarray | None = None,
) -> Path:
    """Save a trained network to a ``.safetensors`` file.

    The file holds the weights of the network (of each member of an
    ensemble), and in its header the names of the classes it was trained
    on, the settings needed to rebuild it, and ``metadata``. The
    standardisation of the features is part of the network, so it is
    saved with the weights and does not need to be recomputed.

    The safetensors format holds only arrays and text, so loading a file
    cannot run code, unlike a pickled PyTorch checkpoint.

    Args:
        model: The trained network, or an :class:`Ensemble`.
        path: Where to write the file (by convention ``*.safetensors``).
        classes: The names of the classes, in the order the network
            outputs them.
        metadata: Anything else worth keeping, such as the accuracy. It
            must be JSON-serialisable.
        thresholds: The per-class thresholds of a multi-label network,
            calibrated when it was trained, used when no threshold is given
            to classify with.
        instrument: The name of the instrument whose resolution and binning
            the network was trained for. By default
            :data:`nrti_analysis.instrument.DEFAULT`.
        x_bins: The energy bin edges the network was trained on, in meV.

    Returns:
        The path that was written.
    """
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    members = model.members if isinstance(model, Ensemble) else [model]
    first = members[0]
    header = {
        "format": MODEL_FORMAT,
        "classes": [str(name) for name in classes],
        "pool": int(first.pool_size),
        "layout": first.layout,
        "n_features": int(first.mean.shape[-1]),
        "multilabel": bool(getattr(first, "multilabel", False)),
        "features": getattr(first, "feature_kind", "ratio"),
        "members": len(members),
        "ensemble": isinstance(model, Ensemble),
        "instrument": instrument or get_instrument().name,
        "metadata": dict(metadata or {}),
    }
    if first.layout == "template":
        header["template_kinds"] = int(first.weights.shape[1])
    if thresholds is not None:
        values = [float(t) for t in np.ravel(thresholds)]
        if len(values) != len(classes):
            raise ValueError(
                f"There are {len(values)} thresholds for {len(classes)} classes."
            )
        header["thresholds"] = values
    if x_bins is not None:
        header["x_bins"] = [float(x) for x in np.ravel(x_bins)]
    tensors = {
        f"member{i}.{name}": tensor.detach().cpu().contiguous()
        for i, member in enumerate(members)
        for name, tensor in member.state_dict().items()
    }
    save_file(tensors, str(path), metadata={"nrti_analysis": json.dumps(header)})
    return path


class Ensemble:
    """Several networks of the same kind whose probabilities are averaged.

    Networks trained with different seeds, on different synthetic data,
    disagree most where they are extrapolating, which is exactly where the
    measured spectra differ from the synthetic ones. The average is
    steadier than any one of them, and the spread between them
    (:func:`member_probabilities`) says how far to trust it.

    Attributes:
        members: The networks.
        multilabel: Whether they say yes or no to each element.
        feature_kind: The kind of features they read.
    """

    def __init__(self, members: Sequence):
        members = list(members)
        if not members:
            raise ValueError("An ensemble needs at least one network.")
        kinds = {
            (
                bool(getattr(m, "multilabel", False)),
                getattr(m, "feature_kind", "ratio"),
                int(m.mean.shape[-1]),
            )
            for m in members
        }
        if len(kinds) != 1:
            raise ValueError(
                "The networks of an ensemble must have the same outputs, "
                "features and number of bins."
            )
        self.members = members
        self.multilabel = bool(getattr(members[0], "multilabel", False))
        self.feature_kind = getattr(members[0], "feature_kind", "ratio")

    def eval(self):
        """Put every member into evaluation mode."""
        for member in self.members:
            member.eval()
        return self


def load_model(path: str | Path, instrument: str | None = None):
    """Load a network or an ensemble that was saved by :func:`save_model`.

    Networks saved before the safetensors format (PyTorch ``.pt``
    checkpoints) are still read, but only their plain data: a checkpoint
    holding anything else is refused rather than unpickled.

    Args:
        path: The file to read, or the name of a network shipped with the
            package (e.g. ``"default"``, see :func:`bundled_models`).
        instrument: The name of the instrument the network is for. With it,
            ``"default"`` loads the shipped network named after the
            instrument, when there is one.

    Returns:
        The network (or :class:`Ensemble`), ready to predict, and the
        names of its classes. The network's ``thresholds`` are the
        per-class thresholds saved with it, or None, its ``instrument``
        the name of the instrument it was trained for (the default
        instrument for a network saved without one), and its ``x_bins`` the
        energy bin edges it was trained on, or None when they were not
        saved.

    Raises:
        FileNotFoundError: If there is no such file or shipped network.
    """
    path = _resolve(path, instrument)
    # a PyTorch checkpoint is a zip; a .safetensors file is not
    legacy = zipfile.is_zipfile(path)
    header, states = _read_legacy(path) if legacy else _read_safetensors(path)

    def build(state_dict):
        model = build_model(
            len(header["classes"]),
            header["n_features"],
            pool=header["pool"],
            multilabel=header.get("multilabel", False),
            # networks saved before the choice existed were trained on ratios
            features=header.get("features", "ratio"),
            layout=header.get("layout", "full"),
            template_kinds=header.get("template_kinds", 2),
        )
        model.load_state_dict(state_dict)
        model.eval()
        return model

    members = [build(state) for state in states]
    model = Ensemble(members) if header.get("ensemble") else members[0]
    thresholds = header.get("thresholds")
    model.thresholds = None if thresholds is None else np.asarray(thresholds, float)
    model.instrument = header.get("instrument", get_instrument().name)
    edges = header.get("x_bins")
    model.x_bins = None if edges is None else np.asarray(edges, dtype=float)
    return model, list(header["classes"])


def instrument_warning(model, instrument: str | None) -> str | None:
    """A warning when a run is not from the instrument a network was trained for.

    Args:
        model: A network from :func:`load_model`.
        instrument: The name of the run's instrument, or None if unknown.

    Returns:
        The warning, or None when the two agree or either is unknown.
    """
    trained = getattr(model, "instrument", None)
    if instrument is None or trained is None or instrument == trained:
        return None
    return (
        f"The network was trained for the {trained} instrument, but the run is "
        f"from {instrument}: its resolution differs, so the network's answers "
        "may be wrong."
    )


def binning_error(model, x_bins: np.ndarray | None, n_bins: int) -> str | None:
    """Why a network cannot read spectra of a binning, or None if it can.

    Args:
        model: A network from :func:`load_model`.
        x_bins: The spectra's energy bin edges, in meV, or None if unknown.
        n_bins: The number of bins of the spectra.

    Returns:
        The reason, or None when the bins agree with those the network was
        trained on (or those are not known).
    """
    members = model.members if isinstance(model, Ensemble) else [model]
    expected = int(members[0].mean.shape[-1])
    trained = getattr(model, "x_bins", None)
    if n_bins != expected:
        return (
            f"The network reads spectra of {expected} bins, but these have "
            f"{n_bins}. Train a network for this binning (nrti-train-cnn)."
        )
    if (
        trained is not None
        and x_bins is not None
        and not np.allclose(np.asarray(x_bins, dtype=float), trained, rtol=1.0e-6)
    ):
        return (
            "The spectra have the network's number of bins, but at other "
            "energies. Train a network for this binning (nrti-train-cnn)."
        )
    return None


def bundled_models() -> list[str]:
    """The names of the networks shipped with the package."""
    return sorted(p.stem for p in MODELS_DIR.glob("*.safetensors"))


def _resolve(path: str | Path, instrument: str | None = None) -> Path:
    """A model file, or the shipped network a bare name (no folder, no suffix) names.

    ``"default"`` names the network shipped for ``instrument`` when there is
    one, and ``default.safetensors`` otherwise.
    """
    candidate = Path(path)
    if candidate.exists():
        return candidate
    if candidate.suffix or len(candidate.parts) > 1:
        raise FileNotFoundError(f"No model file {str(path)!r}.")
    if candidate.name == "default" and instrument is not None:
        own = MODELS_DIR / f"{instrument.lower()}.safetensors"
        if own.is_file():
            return own
    bundled = MODELS_DIR / f"{candidate.name}.safetensors"
    if bundled.is_file():
        return bundled
    shipped = ", ".join(bundled_models()) or "none in this version"
    raise FileNotFoundError(
        f"No model file {str(path)!r}, and no network of that name is shipped "
        f"with the package (shipped: {shipped})."
    )


def _read_safetensors(path: Path) -> tuple[dict, list[dict]]:
    """The header and the members' weights of a ``.safetensors`` model."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        stored = (handle.metadata() or {}).get("nrti_analysis")
        if stored is None:
            raise ValueError(f"{path} is not a network saved by nrti_analysis.")
        header = json.loads(stored)
        if header.get("format", 0) > MODEL_FORMAT:
            raise ValueError(
                f"{path} was saved by a newer nrti_analysis (format "
                f"{header['format']}); update the package to read it."
            )
        states = [{} for _ in range(header["members"])]
        for key in handle.keys():  # noqa: SIM118 - a safe_open handle, not a dict
            member, name = key.split(".", 1)
            states[int(member.removeprefix("member"))][name] = handle.get_tensor(key)
    return header, states


def _read_legacy(path: Path) -> tuple[dict, list[dict]]:
    """The header and the members' weights of an old PyTorch checkpoint."""
    import torch

    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if "members" in checkpoint:
        states = list(checkpoint["members"])
        checkpoint["ensemble"] = True
    else:
        states = [checkpoint["state_dict"]]
    return checkpoint, states


def member_probabilities(model, spectra: np.ndarray) -> np.ndarray:
    """The probabilities each network of a model gives.

    Args:
        model: A network or an :class:`Ensemble`.
        spectra: The spectra, one row per spectrum.

    Returns:
        An array of shape (networks, spectra, classes). A single network
        is an ensemble of one.
    """
    import torch

    members = model.members if isinstance(model, Ensemble) else [model]
    x = torch.tensor(
        _features(spectra, getattr(members[0], "feature_kind", "ratio")),
        dtype=torch.float32,
    )
    result = []
    with torch.no_grad():
        for member in members:
            member.eval()
            logits = member(x)
            if getattr(member, "multilabel", False):
                result.append(torch.sigmoid(logits).numpy())
            else:
                result.append(torch.softmax(logits, dim=1).numpy())
    return np.stack(result)


def predict(
    model,
    spectra: np.ndarray,
    classes: Sequence[str],
    threshold: float | Sequence[float] = 0.5,
):
    """Predict the element of each spectrum.

    For a multi-label network each probability is that element's own
    yes/no, so they do not sum to one. The prediction is then every
    element above ``threshold``, joined with ``+`` (e.g. ``'Gd+Ta'``),
    or ``'none'`` when no element is. For an :class:`Ensemble` the
    probabilities are the mean over its networks.

    Args:
        model: The trained network, or an ensemble.
        spectra: The spectra, one row per spectrum.
        classes: The names of the classes, in the order the network
            outputs them.
        threshold: The probability above which a multi-label network
            calls an element present: one value for every element, or
            one per class (such as the thresholds saved with the network).

    Returns:
        The predicted label of each spectrum and the probability of
        each class.
    """
    probabilities = member_probabilities(model, spectra).mean(axis=0)
    if getattr(model, "multilabel", False):
        limits = np.broadcast_to(np.asarray(threshold, dtype=float), (len(classes),))
        predictions = [
            "+".join(classes[i] for i in np.flatnonzero(row > limits)) or "none"
            for row in probabilities
        ]
    else:
        predictions = [classes[int(index)] for index in probabilities.argmax(axis=1)]
    return predictions, probabilities
