"""Build the LumaCam flux shape from an open-beam run.

    python scripts/build_lumacam_flux.py ../example-data/LumaCam/27377

writes src/nrti_analysis/analysis/lumacam_flux.npz: the run's counts summed
over the detector on the default energy grid (``x_bins`` in meV, ``counts``).
"""

import argparse
from pathlib import Path

import numpy as np

from nrti_analysis.loading.lumacam import load_lumacam

OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "nrti_analysis"
    / "analysis"
    / "lumacam_flux.npz"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="The open-beam run's directory.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = load_lumacam(args.run)
    counts = run.counts.reshape(-1, run.counts.shape[-1]).sum(axis=0, dtype=np.float64)
    np.savez(args.output, x_bins=run.x_bins, counts=counts)
    print(f"wrote {args.output}: {counts.size} bins, {counts.sum():.4g} counts")


if __name__ == "__main__":
    main()
