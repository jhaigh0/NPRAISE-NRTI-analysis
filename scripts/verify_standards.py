"""Check the free-amplitude fit against the known compositions.

This is a script rather than a test, because it needs the measured
standards and the local ENDF database, and it takes a few minutes to
run. It writes its results to a JSON file.

The check is quantitative: the metadata says how much of each element
there is, so the fit has to give that back. The free-amplitude model
is what makes this possible, because the measured profile is divided by
its median and the model has to be put on the same scale.

Run it with:

    python scripts/verify_standards.py
"""

import json
import os
import sys
import time

import numpy as np

from nrti_analysis.analysis.fit_endf import (
    DEFAULT_BROADENINGS,
    DEFAULT_DETECTOR_WIDTHS,
    DEFAULT_SAMPLE_TEMPERATURE,
    _load_workspaces,
    fit_region,
)
from nrti_analysis.analysis.sample_metadata import load_metadata
from nrti_analysis.endf_data.templates import build_fine_templates

# Where the measured standards live.
BASE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "NPRAISE - standards",
    "NPRAISE - standards",
    "Normalised nGEM data",
    "2Dmaps",
)

# The standards to check, and the elements that are known to be in them.
STANDARDS = [
    ("Havar/Havar_5foils", "Havar", ["Co", "Cr", "Ni", "Fe", "W", "Mo", "Mn"]),
    ("Brass/Brass_1f", "Brass", ["Cu", "Zn"]),
    ("SrTiO/SrTiO", "SrTiO", ["Sr", "Ti"]),
]

# The file each standard is loaded from.
FILES = {
    "Havar/Havar_5foils": "Havar/Havar_5foils_div_Empty_normMonitor_selection.nxs",
    "Brass/Brass_1f": "Brass/Brass_1f_div_Empty_normMonitorn_selection.nxs",
    "SrTiO/SrTiO": "SrTiO/SrTiO_normMonitor_selection.nxs",
}


def main() -> int:
    metadata = load_metadata("configs/standards_metadata.yaml")

    paths = [f"{os.path.join(BASE, FILES[name])}={name}" for name, _, _ in STANDARDS]
    names, profiles, x_bins = _load_workspaces(paths, [0.63])
    centres = np.sqrt(x_bins[:-1] * x_bins[1:]) / 1000.0

    # The resolution of the instrument was measured from the gold
    # standard, so it is used as it is. Pass --search-resolution to fit
    # it instead, which is only useful for checking that the measured
    # value is the right one.
    search_options: dict = {}
    if "--search-resolution" in sys.argv:
        search_options = {
            "broadenings": DEFAULT_BROADENINGS,
            "resolution_factors": (0.0, 1.0, 2.0),
            "detector_widths": DEFAULT_DETECTOR_WIDTHS,
        }
        print("searching over the resolution", flush=True)

    # The Doppler broadening of the sample is on by default. Pass
    # --no-doppler to turn it off, which is only useful for checking
    # what it does.
    doppler_options: dict = {}
    if "--no-doppler" in sys.argv:
        doppler_options = {"doppler": False}
        print("not applying the Doppler broadening", flush=True)

    results = {}
    for name, folder, elements in STANDARDS:
        profile = profiles[names.index(name)]
        info = metadata[name]
        expected = info.element_areal_densities()

        print(f"\n=== {name} ===", flush=True)
        print(
            "expected N.t:", {k: round(v, 6) for k, v in expected.items()}, flush=True
        )

        # The templates are built once per standard, on the measurement
        # grid, so that the fit is fast.
        t0 = time.time()
        templates = build_fine_templates(elements, centres, refinement=60)
        print(f"templates built in {time.time() - t0:.1f} s", flush=True)

        # The free fit: every element is fitted on its own. The
        # resolution of the instrument is the measured one, so it is not
        # fitted.
        t0 = time.time()
        free = fit_region(
            profile,
            elements,
            templates=templates,
            floor=info.floor,
            temperature=(
                info.temperature
                if info.temperature is not None
                else DEFAULT_SAMPLE_TEMPERATURE
            ),
            **doppler_options,
            **search_options,
        )
        free_ad = dict(zip(free.symbols, np.asarray(free.areal_densities)))
        print(
            f"free fit: rms={free.rms_residual:.5f} amp={free.amplitude:.5f} "
            f"({time.time() - t0:.1f} s)",
            flush=True,
        )
        for symbol in elements:
            print(
                f"    {symbol}: fitted {free_ad.get(symbol, 0.0):.6f} "
                f"expected {expected.get(symbol, 0.0):.6f}",
                flush=True,
            )

        # The constrained fit: the composition is held fixed and only the
        # amount of material is fitted. This is the quantitative check,
        # because the answer is then a single number that can be
        # compared with the metadata.
        t0 = time.time()
        fixed = fit_region(
            profile,
            elements,
            templates=templates,
            floor=info.floor,
            fixed_composition=info.composition,
            temperature=(
                info.temperature
                if info.temperature is not None
                else DEFAULT_SAMPLE_TEMPERATURE
            ),
            **doppler_options,
            **search_options,
        )
        fixed_ad = dict(zip(fixed.symbols, np.asarray(fixed.areal_densities)))
        print(
            f"fixed composition: rms={fixed.rms_residual:.5f} "
            f"({time.time() - t0:.1f} s)",
            flush=True,
        )
        for symbol in elements:
            print(
                f"    {symbol}: fitted {fixed_ad.get(symbol, 0.0):.6f} "
                f"expected {expected.get(symbol, 0.0):.6f}",
                flush=True,
            )

        results[name] = {
            "expected": expected,
            "free": {
                "rms": float(free.rms_residual),
                "amplitude": float(free.amplitude),
                "areal_densities": {k: float(v) for k, v in free_ad.items()},
            },
            "fixed_composition": {
                "rms": float(fixed.rms_residual),
                "amplitude": float(fixed.amplitude),
                "areal_densities": {k: float(v) for k, v in fixed_ad.items()},
            },
        }
        with open("verify_standards.json", "w") as handle:
            json.dump(results, handle, indent=2)

    print("\nwrote verify_standards.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
