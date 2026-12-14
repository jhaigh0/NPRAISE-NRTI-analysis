# Searching for the elements of a section (open set)

`src/nrti_analysis/analysis/element_search.py` finds the elements of a spectrum
without a list of expected ones. It tries every element that could be
seen in the run's energy range, so it can find an element that no
network was trained on.

```bash
pixi run python -m nrti_analysis.analysis.element_search --segmentation regions.npz --output search.json
pixi run nrti-classify --calibrate --fit --segmentation regions.npz
```

The command line finds each run's energy scale first (as `--calibrate`
does; `--flight-path` or `--no-calibrate` to override). In
`nrti-classify` and `NRTIAnalysis` this is "the fit" (`--fit`,
`fit=True`); with `--cnn-model` as well, both answers are printed for
each section, as a second opinion.

**The model.** Each section is fitted in log transmission, where the
absorption of the elements of a sample adds:

    ln T(E) = baseline(E) + sum_j k_j ln T_j(E)

- The baseline (a level, `ln E`, `(ln E)^2`, `(ln E)^3` and `E^-1/2`)
  takes up everything without resonances: the level of the run (also
  a wrong exposure), scattering, 1/v absorption and slow trends. With
  only a level and a slope, Bi and Cd (no dips in range) were picked
  just to bend the background.
- `T_j` is an element's ENDF transmission at one of four thicknesses,
  broadened like the measurement. The thickness closest in shape is
  used, because a dip that saturates at T = 0 widens rather than
  deepens with thickness.
- `k_j` scales the optical depth and must be positive.
- Each bin is weighted by `T/σ` (the error of `ln T`), and bins below
  T = 0.003 are left out.

**The search is greedy (forward selection).** Starting from the baseline
alone, it adds whichever element lowers χ² most, refitting those already
chosen with it. It stops when the best one left lowers χ² by less than
25 (5σ) times the reduced χ² (at least 1). The scaling matters for strong
spectra: when even the best model leaves a reduced χ² of 40 (the ENDF
dips never match the measured ones exactly), the errors are effectively
understated by √40. Without the scaling, every strong spectrum collected
four or five spurious elements.

The output lists the elements in the order they were found, with how
much each lowered χ²: `Hf(8930) Zr(120)` means Hf alone lowered it by
8930, and Zr then lowered it by a further 120.

**Tentative elements (`?`).** An element added while the reduced χ² is
still above 3 that lowers χ² by less than 5 % of the first element's
improvement is flagged tentative. These are mostly the leftovers of a
strong element's imperfect fit: Rh, Dy and Os after In (Rh's 1.26 eV
dip is next to In's 1.46 eV one), and Gd in the Au sections.

**Results**, with each run's fitted flight path:

| run | section | search | CNN (10 elements, 0.5) |
| --- | --- | --- | --- |
| Gd-Ta | Gd section | Ta, Gd | Gd+Ta |
| HgS | powder | Hg | Hg |
| gold | holder | Mn | Mn |
| In-Au | In sections | In, Rh? Dy? Os? Tm? | In |
| EG1M, EG4S3 (new) | samples | Mn | Mn |
| meteorite + Zr (new) | Zr pieces | **Hf, Zr** | none (no Hf or Zr class) |
| W cylinder, Ta and Gd shapes (new) | background | Mo | none |
| | right block, curved band | Ta (+ Tm, Au) | Ta |

On the alloy selections (the `*_selection.nxs` spectra of the
normalised 2D maps), the search finds all 20 expected elements (Cu+Zn
in the five brass spectra, Cu+Sn in bronze, Sn+Sb in SnPbSb, Co+W+Mn+Mo
in Havar, Nb), with 6 weak extras. A CNN trained with 16 elements (Sn,
Sb, Co, W, Sr and Mo added from ENDF) finds 17 of them at its
calibrated thresholds and 6 at 0.5. On the normalised maps, the search
finds Cu+Sn in the bronze and the Sn letters, Sn+Sb in SnPbSb, and Sr
in the SrTiO strip.

On the new runs, nothing in the W run has the W resonances (no dip at
18.8 or 7.6 eV), and the background has Mo dips at 44.7 and 71 eV. In
the meteorite run, the pieces without dips (T ≈ 0.96) fit an iron-nickel
meteorite, since Fe and Ni have no resonances in range.

**Limitations.**

- Elements without resonances between 1 and 500 eV (Fe, Ni, O, Si) go
  into the baseline and cannot be found.
- An element with few dips can be mistaken for another: the Cu standard
  (about one dip below 500 eV) comes out as Ba.
- When the main element is very strong and its fit is poor, extras
  above 5 % of its improvement are not flagged (Tm and Au after Ta in
  the W run, about 20 % of Ta's improvement). A better resolution model
  would remove them at the source.
- The greedy order matters when two elements share a dip: the first
  one chosen takes it.
- The amounts `k_j` are rough. Use the search to say which elements,
  not how much (for that, see `fit_endf.py`).
