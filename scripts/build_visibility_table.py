"""Build the table of cross-sections that the candidate elements are chosen from.

The table holds the total cross-section of every element that could be in a
solid sample, as the instrument sees it (Doppler-broadened and smoothed with
the instrument resolution), on a grid of 0.5 % bins from 0.1 eV to 20 keV.
:func:`nrti_analysis.analysis.candidates.visible_elements` looks up a run's
energy range in it to find the elements that could be seen there, which
takes about a second instead of the minutes a full ENDF evaluation takes.

The elements are those with a natural abundance, except the noble gases (which
are not in solid samples) and the elements with no stable isotope (except Th
and U, which are found in nature).

Run it again when the ENDF library or the instrument model changes::

    pixi run python -u scripts/build_visibility_table.py

The first run evaluates the cross-sections, which takes about a quarter of an
hour; they are cached, so a rerun is quick.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from nrti_analysis.analysis.candidates import (
    TABLE_PATH,
    TABLE_RANGE,
    TABLE_WIDTH,
    solid_elements,
)
from nrti_analysis.analysis.synthesize import SynthesisConfig, SyntheticGenerator
from nrti_analysis.endf_data.templates import element_isotopes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(TABLE_PATH), help="Where to write it.")
    args = parser.parse_args(argv)

    symbols = [s for s in solid_elements() if element_isotopes(s)]
    low, high = TABLE_RANGE
    n_bins = int(np.ceil(np.log(high / low) / TABLE_WIDTH))
    edges_ev = low * np.exp(np.arange(n_bins + 1) * TABLE_WIDTH)

    start = time.time()
    print(f"evaluating {len(symbols)} elements on {n_bins} bins", flush=True)
    generator = SyntheticGenerator.from_grid(
        edges_ev * 1000.0,
        symbols,
        config=SynthesisConfig(rebin_width=TABLE_WIDTH),
        flux=None,
    )
    print(f"  templates ready after {time.time() - start:.0f} s", flush=True)

    table = np.empty((len(symbols), n_bins), dtype=np.float32)
    for row, symbol in enumerate(symbols):
        table[row] = generator.cross_section(symbol)
        generator._fine_cache.clear()
    np.savez_compressed(
        args.output, symbols=np.array(symbols), edges=edges_ev, cross_section=table
    )
    print(f"wrote {args.output} after {time.time() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
