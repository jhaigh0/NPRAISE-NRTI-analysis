"""Convert a network saved as a PyTorch ``.pt`` checkpoint to ``.safetensors``.

Networks are now saved as ``.safetensors`` files (see
:func:`nrti_analysis.analysis.cnn.save_model`), which cannot run code when
they are loaded. This rewrites an older checkpoint in that format, with the
per-class thresholds of a multi-label network stored in it when given::

    pixi run -e ml python scripts/convert_model.py cnn.pt cnn.safetensors \\
        --thresholds thresholds.npy
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.cnn import load_model, member_probabilities, save_model


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="The .pt checkpoint.")
    parser.add_argument(
        "destination", type=Path, help="The .safetensors file to write."
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=None,
        help="A .npy file of per-class thresholds to store with the network.",
    )
    args = parser.parse_args(argv)

    import torch

    model, classes = load_model(args.source)
    metadata = torch.load(args.source, weights_only=True).get("metadata", {})
    thresholds = None if args.thresholds is None else np.load(args.thresholds)
    save_model(
        model, args.destination, classes, metadata=metadata, thresholds=thresholds
    )

    # check that the new file gives the same probabilities as the old one
    converted, _ = load_model(args.destination)
    first = model.members[0] if hasattr(model, "members") else model
    spectra = np.random.default_rng(0).uniform(0.5, 1.0, size=(8, first.mean.shape[-1]))
    difference = np.abs(
        member_probabilities(model, spectra) - member_probabilities(converted, spectra)
    ).max()
    if difference > 1e-6:
        print(f"Error: the probabilities differ by {difference:.2e}", file=sys.stderr)
        return 1
    print(f"wrote {args.destination} ({len(classes)} classes: {', '.join(classes)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
