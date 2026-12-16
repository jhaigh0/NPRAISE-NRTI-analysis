"""Calibrate the energy resolution of LumaCam from its gold run (27376, empty 27377).

The method of calibrate_resolution.py (fits of the Au
60.29 eV resonance, the resolution applied to the transmission), but on the
frames' own energies, so there is no analysis-grid term.

LumaCam has too few counts per pixel at 60 eV to fit pixels one by one, so
pixels are summed in BLOCK x BLOCK blocks, and blocks of similar thickness
(by the depth of their 4.9 eV dip) into GROUPS groups. Fewer groups mix
thicknesses and widen the dips: 5 groups give 0.83 %, 10 to 40 give 0.53 to
0.60 %.

    python scripts/calibrate_lumacam_resolution.py [BLOCK [GROUPS]]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_resolution import FINE_MARGIN, build_table, fit_pixels

from nrti_analysis.analysis.fit_endf import DEFAULT_SAMPLE_TEMPERATURE
from nrti_analysis.analysis.forward_model import (
    doppler_broaden,
    instrument_resolution,
)
from nrti_analysis.endf_data.templates import build_fine_templates
from nrti_analysis.instrument import LUMACAM
from nrti_analysis.loading.lumacam import (
    _ENERGY_CONSTANT,
    read_tiff_stack,
)

DATA = Path(__file__).resolve().parents[2] / "example-data" / "LumaCam"
BLOCK = int(sys.argv[1]) if len(sys.argv) > 1 else 4
# the gold run's calibration with the 1 us preset: L 23.420 m, +0.08 us on top
LENGTH = 23.420
OFFSET = LUMACAM.time_offset + 0.08e-6
BIN = LUMACAM.time_bin
PULSE = LUMACAM.moderator_pulse
PROBE = (60.2914, 55.0, 66.0)


def frames(run):
    stack = read_tiff_stack(DATA / run / "final" / "image").astype(
        float
    )  # rows, cols, frames
    r, c, n = stack.shape
    r2, c2 = r // BLOCK * BLOCK, c // BLOCK * BLOCK
    stack = (
        stack[:r2, :c2]
        .reshape(r2 // BLOCK, BLOCK, c2 // BLOCK, BLOCK, n)
        .sum(axis=(1, 3))
    )
    return stack.reshape(-1, n)


gold = frames("27376")
empty = frames("27377")
n = gold.shape[1]
mid_times = (OFFSET + (np.arange(n) + 0.5) * BIN) * 1e6
centres = _ENERGY_CONSTANT * (LENGTH / mid_times) ** 2  # eV, falling
order = np.argsort(centres)
centres, gold, empty = centres[order], gold[:, order], empty[:, order]
print(f"{BLOCK}x{BLOCK} blocks: {gold.shape[0]}")

# pixels through the gold, from the 4.9 eV dip (as calibrate_resolution.select_pixels)
with np.errstate(invalid="ignore", divide="ignore"):
    ratio = gold / empty
lo, hi, ref = np.searchsorted(centres, [4.80, 5.10, 6.0])
with np.errstate(invalid="ignore"):
    depth = 1 - np.nanmin(ratio[:, lo:hi], axis=1) / np.nanmedian(
        ratio[:, ref : ref + 20], axis=1
    )
depth = np.nan_to_num(depth)
w_lo, w_hi = np.searchsorted(centres, [PROBE[1], PROBE[2]])
window = slice(w_lo, w_hi)
good = (empty[:, window] > 20).all(axis=1) & (gold[:, window] > 5).all(axis=1)
selected = good & (depth > 0.15) & (depth < 0.95)
print(
    f"through the gold: {selected.sum()}, probe window {w_hi - w_lo} frames "
    f"({centres[w_lo]:.2f}-{centres[w_hi - 1]:.2f} eV)"
)
print(
    f"median counts per frame in the window: gold {np.median(gold[selected][:, window]):.0f}, "
    f"empty {np.median(empty[selected][:, window]):.0f}"
)

GROUPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
s, e = gold[selected], empty[selected]
if GROUPS:
    # sum blocks of similar thickness (by their 4.9 eV dip) so each group has many counts
    edges = np.quantile(depth[selected], np.linspace(0, 1, GROUPS + 1))
    group = np.clip(
        np.searchsorted(edges, depth[selected], side="right") - 1, 0, GROUPS - 1
    )
    s = np.vstack([s[group == g].sum(axis=0) for g in range(GROUPS)])
    e = np.vstack([e[group == g].sum(axis=0) for g in range(GROUPS)])
    print(
        f"{GROUPS} groups by 4.9 eV depth, {np.median(s[:, window]):.0f} counts per frame in the window"
    )
transmissions = s / e
uncertainties = transmissions * np.sqrt(1 / np.maximum(s, 1) + 1 / np.maximum(e, 1))

templates = build_fine_templates(["Au"], centres, refinement=60)
all_e = np.asarray(templates.energies, float)
raw = np.asarray(templates["Au"].cross_section, float)
scale = float(raw.max())
keep = (all_e >= PROBE[1] * (1 - FINE_MARGIN)) & (all_e <= PROBE[2] * (1 + FINE_MARGIN))
fine = all_e[keep]
cross = doppler_broaden(raw, all_e, 197.0, DEFAULT_SAMPLE_TEMPERATURE)[keep]


def chi2(widths):
    table = build_table(fine, cross, scale, centres, widths)
    chi, density, _ = fit_pixels(
        table[:, window], transmissions[:, window], uncertainties[:, window]
    )
    dof = chi.size * (w_hi - w_lo) - 2 * chi.size
    return float(chi.sum()), float(chi.sum() / dof), float(np.median(density))


print("\n total width%  chi2/dof")
totals = []
for width in np.arange(0.002, 0.0205, 0.00025):
    c, r, d = chi2(np.full(fine.size, width))
    totals.append((c, width, r))
    if abs(round(width / 0.002) * 0.002 - width) < 1e-9:
        print(f"  {100 * width:6.2f}   {r:7.3f}  chi2 {c:9.1f}  N {d:.4f}")
c_best, total, r_best = min(totals)

print("\n detector%  chi2/dof   (1 us frames, 400 ns pulse, L 23.42 m)")
dets = []
for det in np.arange(0.0, 0.0201, 0.00025):
    widths = instrument_resolution(
        fine,
        detector_width=det,
        flight_path=LENGTH,
        time_bin=BIN,
        moderator_pulse=PULSE,
        rebin_width=0.0,
    )
    c, r, d = chi2(widths)
    dets.append((c, det, r))
    if abs(round(det / 0.002) * 0.002 - det) < 1e-9:
        print(f"  {100 * det:6.2f}   {r:7.3f}  chi2 {c:9.1f}  N {d:.4f}")
c_det, det_best, r_det = min(dets)
# a 1-sigma range from chi2 rising by the reduced chi2 (errors scaled by it)
inside = [d for c, d, _ in dets if c <= c_det + r_det]
known = instrument_resolution(
    np.array([PROBE[0]]),
    detector_width=0.0,
    flight_path=LENGTH,
    time_bin=BIN,
    moderator_pulse=PULSE,
    rebin_width=0.0,
)[0]
print(
    f"\nbest total width {100 * total:.3f} % (chi2/dof {r_best:.3f}); "
    f"time terms at 60.3 eV {100 * known:.3f} %"
)
print(
    f"best detector width {100 * det_best:.3f} % (chi2/dof {r_det:.3f}), "
    f"range {100 * min(inside):.3f}-{100 * max(inside):.3f} %; nGEM 0.775 %"
)
