# How `fit_endf` works

A summary of [`src/nrti_analysis/analysis/fit_endf.py`](../src/nrti_analysis/analysis/fit_endf.py):
what it fits, how, and why it is built the way it is.

---

## 1. What it does

`fit_endf` fits a **measured transmission spectrum** against **cross-sections
reconstructed from the local ENDF database**, and reports how much of each
element is in the sample.

It is the theoretical counterpart of `fit_abundances.py`. That module fits a
measured spectrum against a dictionary of *other measured spectra*. This one
fits it against *physics*, so it needs no dictionary at all.

| | `fit_abundances.py` | `fit_endf.py` |
| --- | --- | --- |
| Reference | measured spectra | ENDF cross-sections |
| Needs a dictionary | yes | no |
| Gives | which spectrum matches | which elements, and how much |
| Limited by | the dictionary contents | the energy range |

### The physics

A sample of areal density `N` (atoms per barn) with thickness `t` attenuates
the beam:

```
T(E) = exp(-N t σ(E))
```

The measured profile is the ratio of a sample run to an empty-beam run, so
the neutron flux and the detector response **cancel**:

```
sample(E) = flux(E) · detector(E) · exp(-N t σ(E))
empty(E)  = flux(E) · detector(E)
```

so the ratio is directly comparable with `exp(-N t σ(E))`. Nothing about the
flux has to be known.

---

## 2. The model

The fitted model is

```
T(E) = floor + (1 - floor) · a · exp(-Σᵢ cᵢ σᵢ(E))
```

with four parts, each of which exists for a reason.

### The optical thickness `Σᵢ cᵢ σᵢ(E)`

The sum over elements of the areal density `cᵢ` times the cross-section
`σᵢ(E)` in barns. `cᵢ` is in barns⁻¹, so `cᵢ σᵢ` is dimensionless.

### The floor

A deep dip does not reach zero transmission. It is limited by the background
and the detector, so it flattens out at some level above zero. The floor
models that, and without it the fit compensates for the clipped dip by
putting *more* material in the sample than there really is.

The floor is **estimated**, not assumed: `_estimate_floor` takes the smallest
transmission in the profile, but only reports it when the bottom of the dip is
genuinely flat (a run of neighbouring bins all at the minimum). A sharp
unsaturated dip is therefore not mistaken for a saturated one. It can be
overridden with `floor=` or `--floor`.

### The amplitude `a`

This is the subtle one, and it has a history.

The pipeline divides the measured profile by its **median**, so that the
transmission is one where the sample does not absorb. A model without an
amplitude has its continuum *below* one. The fit then has to shrink the
optical thickness to push the model continuum up to the data continuum, and
that shrinks **every** component, including the resonances.

The effect was large and systematic: **every fitted areal density came out
far too small**, and it was a pure scale error rather than noise. The size of
the error grows with how much material there is, because the error comes from
the continuum being pinned at one. Measured on the real copper template, the
no-amplitude model recovers:

| True N·t | Fitted | Bias (fitted/true) |
| --- | --- | --- |
| 0.0002 | 0.000067 | 0.33 (3× too small) |
| 0.005 | 0.001435 | 0.29 |
| 0.05 | 0.005301 | 0.11 (9× too small) |
| 0.3 | 0.004646 | 0.016 (65× too small) |

On the real Cu-Bronze data the fitted model reached a dip of 0.65 % where the
data showed 12.4 % — it never reached the bottom of the measured dip.

The amplitude absorbs that difference instead. It is the **first fitted
parameter**, prepended to the coefficient vector by `_with_amplitude`.

Two things follow from it that are easy to get wrong:

- **A global brightness factor carries no information.** Because the profile
  is divided by its median, multiplying the whole profile by 1.05 is divided
  straight back out. The amplitude is unchanged, and so are the abundances.
  The amplitude corrects the *model*; it does not absorb a mis-measured
  empty beam.
- **The amplitude and the amount of material are exactly degenerate** — see
  §5.

### The coefficients `cᵢ`

Non-negative by construction (the optimiser is given bounds), and scaled to
unit maximum during the fit for conditioning. The scale factors are kept so
the coefficients can be turned back into areal densities.

---

## 3. The pipeline

`fit_region(profile, symbols, ...)` runs these steps:

### Step 1 — Build or take the templates

If no templates are given, they are built from the ENDF database, on a grid
**60× finer** than the measurement grid.

This matters more than it looks. The measurement grid has a step of about
0.5 %, which is 1.15 eV at 230 eV, and that undersamples the narrow
resonances. Measured on the real grid, natural copper peaks at **80.8 barns**
on the fine grid but only **51.0 barns** when it is evaluated on the
measurement grid, and the niobium resonance at 378 eV loses a factor of
2.3 (2147 barns down to 924).

Templates are cached on disk in the user's cache folder (`nrti_analysis.paths.cache_dir`),
keyed by element, isotopes and energy grid.

### Step 2 — Convert the profile to a transmission

`_transmission` divides by the median and clips empty bins to a small
positive value so the arrays stay the same length.

### Step 3 — Estimate the floor and find the saturated bins

If `unsaturated_only` is set, bins within `_UNSATURATED_THRESHOLD` (3×) of the
floor are dropped. A bin at the floor carries no information about the
amount of material, and a bin just above it carries very little, because the
noise there is large. The wings still carry the amplitude information.

### Step 4 — Decide which elements to fit

Elements whose cross-section is zero over the range carry no information at
all. Elements whose cross-section is nearly **flat** over the range carry
almost none — see §5. Both are dropped and reported in `result.excluded`.

### Step 5 — Broaden the templates, then sample back

The resolution of the instrument has been **measured**, from the gold
foil standard, so it does not have to be guessed. The model is

````text
σ_total(E) = √( σ_detector² + σ_tof(E)² + σ_pulse(E)² + σ_rebin² + σ_doppler(E)² )
````

| Term | Source | Size |
| --- | --- | --- |
| `σ_tof(E)` | the 1 µs time-of-flight bins | 0.265 % at 60 eV, growing as √E |
| `σ_pulse(E)` | the ~400 ns initial neutron pulse | 0.367 % at 60 eV, growing as √E |
| `σ_doppler(E)` | the thermal motion of the sample nuclei | 0.207 % at 60 eV, shrinking as 1/√E |
| `σ_rebin` | the 0.5 % analysis grid | 0.144 %, constant |
| `σ_detector` | the detector itself | **0.674 %**, measured, constant |

giving a total relative resolution of **0.850 % at 60 eV**, which is the
quantity measured directly as a single Gaussian.

The flight path is the distance from the moderator to the detector, which is
**23.43 m** — the 22.8 m the conversion moves the source to, plus the 0.63 m
of the sample-to-detector distance the data were converted at. The paper
that describes this instrument measures the same path as 23.44 m, from the
positions of the main resonances of gold and tantalum foils; the difference
is 0.04 %, which is far below the width of the analysis grid.

Three details matter and two of them were wrong before:

- **A time-of-flight bin is a box, not a Gaussian.** The relative width of the
  bin is `2Δt/t`, but the Gaussian of the same standard deviation is
  narrower by `√12`. Treating the bin as a Gaussian therefore made the
  resolution 3.46 times too wide.
- **The analysis grid is a broadening term of its own.** The data are binned
  onto a grid whose bins are 0.5 % wide in log energy, and binning averages
  the spectrum over that width.
- **The neutrons arrive with a spread of times.** The neutrons leave the
  spallation target moderated in a small water moderator, and they reach the
  detector spread over about 400 ns. That is a time uncertainty like the
  time-of-flight binning, so it gives a resolution that grows as √E and it
  is added in quadrature with the binning.
- **The sample nuclei are moving.** The Doppler broadening of the resonance
  is `√(2 k_B T m_n / (m_t E))`, so it is the one term that *shrinks* as the
  energy rises. It is applied **per element**, using the mass of the
  isotope being fitted, or the atomic mass for an element. The templates
  built from the ENDF resolved resonance parameters are at 0 K, so without
  this term the model is sharper than the sample really is.

The Doppler term needs the temperature of the sample. It is taken from the
`temperature` field of the sample metadata, in kelvin, and falls back to
`DEFAULT_SAMPLE_TEMPERATURE` (293.6 K, i.e. 20 °C) when the metadata does
not give one. It can be overridden on the command line with
`--temperature`, and switched off entirely with `--no-doppler`.

The measurement was made by `scripts/calibrate_resolution.py`, from the `Gold_Id`
run and the empty-beam run before it. The probe is the 60.2914 eV
resonance of gold-197, because it is both strong and sharp; the 4.900 eV
resonance, which is far stronger, is useless, because it is 2.8 % wide
intrinsically and saturates.

There is only **one** usable probe in this data, and that is a property
of the sample rather than of the method: the 4.900 eV resonance
saturates, the 58.0780 eV one overlaps the 60.2914 eV one, and the
451.1114 eV one has only seventeen counts per pixel and is lost in the
noise. One probe measures the **total** width at that energy, but it
cannot separate a constant term from a different coefficient of √E.
The split is therefore taken from the geometry of the instrument: the
width of the time-of-flight bin is known from the acquisition and is
held fixed, and the detector takes what is left.

The detector's resolution does not depend on the energy, so the one number
describes the whole range. **Only one broadening option is tried**, which
is why the fit is quick.

> [!NOTE]
> The paper that describes this instrument quotes the resolution of the
> *beamline* as `ΔE/E = 4·10⁻⁴·√E`, from 4·10⁻⁴ at 1 eV to 4·10⁻² at
> 10 keV. That estimate, taken from Schillebeeckx *et al.* (JRC, 2014),
> corresponds to a time uncertainty of about 340 ns — very close to the
> 400 ns moderator pulse on its own. It does **not** include the
> detector's own resolution or the analysis grid, so it is not directly
> comparable with the total measured here: it is smaller at low energy,
> where the constant terms dominate, and comparable at high energy, where
> the √E terms dominate.

> [!IMPORTANT]
> A search over the resolution is available (`--search-resolution`), but it
> is **not a measurement of the resolution**. The three standards prefer
> resolutions that differ by a factor of 2.3, which no fixed instrument can
> have, because the search absorbs whatever the model does not explain
> into the width. The measured value is the one to use.

Broadening happens on the fine grid; the result is then interpolated back
onto the measurement grid.

### Step 5b — The cache of the broadened templates

The broadened templates depend on only a few things: the templates
themselves, the measurement grid, the refinement of the fine grid, the
broadening option, the geometry of the instrument and the sample
temperature. None of those change within a fit, so the result can be kept
and reused (`src/nrti_analysis/analysis/broadening_cache.py`).

**What is cached is the sampled design matrix, not the fine grid.** The
fine grid holds 74 760 points for each template, which is 35.9 MB for
sixty candidates. The sampled matrix holds one value per measurement bin
per template, which is 1246 × 60 = 0.6 MB, and all fourteen broadening
options together come to 7.7 MB. The fine grid is only needed in the
intermediate step, so caching the sampled matrix keeps the cache small.

The key is a digest of all of those inputs, so a different measurement, a
different broadening or a different geometry gives a different entry and
never reuses the wrong templates. The files are written uncompressed:
compressing them cost 6.7 s on a sixty-element fit and saved only 7 MB.

The cache is on by default. It is turned off with `--no-cache`, and its
location is set with `--cache-dir`.

The gain is modest, because the FFT broadening is already fast: on the
Havar standard with sixty candidates, broadening the templates takes
0.5 s of a 20 s fit. The cache is worth having because a second run of
the same fit skips that work entirely, and because a fit over many
regions on one grid reuses the same templates for every region.

The smoothing is done with a **Fourier transform** rather than with the
direct convolution of SciPy (`_gaussian_smooth`). The kernel is four times
the width in bins, and on the fine grid the widths reach 330 bins, so the
direct convolution is O(74760 × 2641) and dominates the cost of the whole
fit. The transform does the same convolution in O(N log N). The result is
the same to 1.5e-14 — the edge of the array is replicated, which is what
SciPy's `"nearest"` mode does.

The blocks of the energy-dependent broadening are found with an array
operation rather than a loop over the points (`_resolution_blocks`). The
fine grid has tens of thousands of points, and the loop over them was
another 19 s of the fit.

Together these took the 60-element fit of the Havar sample from **69 s to
15 s**, with a bit-identical answer.

### Step 6 — Fit

For each start point, a non-negative least squares fit is run, and the best
result wins.

There is normally only **one** broadening option, because the resolution
has been measured. A search over several of them is available, but it is
much slower and it does not measure the resolution — see §5.

---

## 4. The optimisation

The solver is `scipy.optimize.least_squares` with method `trf`, bounds
`(0, inf)`, and `xtol = ftol = 1e-14`.

### The analytic Jacobian

The Jacobian is supplied analytically rather than numerically:

```
∂T/∂cⱼ = -(1 - floor) · a · exp(-A c) · A[:, j]
∂T/∂a =  (1 - floor) · exp(-A c)
```

This is not a micro-optimisation. With a numerical Jacobian, each iteration
costs `N+1` model evaluations, so a fit with hundreds of candidates was
taking **hours**. With the analytic one the same fit is a matter of seconds.
(The speed-up is largest for the largest candidate sets, because the cost of
a numerical Jacobian grows with the number of parameters.)

### Start points

The exponential model has local minima, so the fit is started from several
points:

| Route | Starts |
| --- | --- |
| Free | all-zeros, a scaled all-ones, and one per element (if ≤ 32 elements) |
| `fixed_composition` | 0.1, 1, 10, 100, 1000 |
| `fixed_amount` | equal split, zeros, ones, and one per element (if ≤ 32) |

The **all-ones start is the one that used to hang things.** Templates are
scaled to unit maximum, so a coefficient of 1 for every column makes the
total optical thickness the sum of all the columns. With 349 candidates that
is ~349, `exp(-349)` underflows to zero, the gradient vanishes, and the
trust-region solver stalls for thousands of SVD iterations.

`_scaled_start` fixes it by scaling the start so the total optical thickness
is of order one — the physical scale of a few-percent-opaque sample.

`_MAX_STARTS = 32` caps the per-element starts, which would otherwise cost
one full fit per element.

### The simplex parameterisation

When the amount of material is fixed by metadata (`fixed_amount`), the fit
determines only the *proportions*. Those are parameterised by **stick
breaking**: `n-1` parameters in the unit cube, mapped to `n` weights that sum
to one by taking a fraction of what is left at each step.

This keeps every weight positive without the constraint of a sum, which would
make the fit ill-conditioned. `_stick_jacobian` provides the chain rule
through it (verified against a numerical Jacobian to 5e-10).

---

## 5. The degeneracy, and the exclusion that fixes it

**The amplitude and the amount of material are not independent.** Adding a
constant `c` to the optical thickness while multiplying the amplitude by
`exp(c)` leaves the model *exactly* unchanged:

```
a · exp(c) · exp(-(τ + c)) = a · exp(-τ)
```

So the total amount of material is **not determined by the fit at all**.

For an element whose cross-section is nearly constant over the measured
range, this means the fit can give it an arbitrarily large abundance and let
the amplitude absorb the difference. **On the Havar standard it did exactly
that**: iron was given 0.69 atoms per barn, **thirty times the total amount
of material in the sample**, with the amplitude running away to 1.69.

The median-normalisation model has the *same* degeneracy — the median of
`exp(-(τ+c))` is `exp(-c)` times the median of `exp(-τ)`, so dividing by it
cancels `c` again. And the plain model has no degeneracy but is biased low,
by a factor that grows with the optical depth. So none of the three is right
on its own.

Bounding the amplitude does not fix it either: the fit simply slides to the
bound and the runaway continues.

### The fix: exclude what the spectrum cannot see

The measure of how flat an element is the **depth of its feature**: the range
of its broadened cross-section over the measurement grid, divided by its
mean.

| Element | Depth | | Element | Depth |
| --- | --- | --- | --- | --- |
| Pb | 0.001 | | V | 1.20 |
| Fe | 0.036 | | Cu | 2.36 |
| Ti | 0.068 | | Ce | 2.88 |
| Cr | 0.144 | | Cl | 4.84 |
| Ni | 0.192 | | Zn | 17.2 |
| | | | Co | 70.7 |

Elements below `_MIN_FEATURE_DEPTH = 0.5` are dropped from the **free** fit
and reported in `result.excluded`. The threshold sits in a wide gap, so it
is not a delicate choice.

On Havar this brings the amplitude back from 1.69 to **1.073**, and Co, W,
Mo and Mn all come back close to their true areal densities.

The exclusion applies **only to the free fit**. When `fixed_composition` or
`fixed_amount` is given, the elements are constrained by the metadata rather
than by the spectrum, so they all stay in — and with the composition held
fixed, Cr, Ni and Fe come back as 0.005275, 0.003037 and 0.004678 against
0.004821, 0.002776 and 0.004276 expected.

`amplitude_bounds` is available as an additional guard, but it is a blunt
instrument; the exclusion is the real fix.

---

## 6. The four fit routes

`fit_region` supports four routes, which differ in what is held fixed.

### Free (the default)

Every element's areal density is fitted. Answers *"what is in this sample?"*
It is the only route that can be run without knowing anything in advance.

### `fixed_composition`

The composition is known (mass fractions); only the overall amount of
material is fitted. This is the **reliable** way to get an areal density out
of a **saturated dip**, because the shape of the dip is then fixed and only
its amplitude is fitted — the saturated bottom cannot bias the answer.

### `fixed_amount`

The amount of material is known from the metadata (thickness and
composition); only the *proportions* are fitted, on the simplex. This is more
robust than a free fit for a saturated dip, because the depth is fixed by the
metadata and the proportions are determined by the *shape* of the dip.

### `separate_continuum`

Each cross-section is split into its narrow resonances and its smooth
continuum, and the two are fitted with separate coefficients. The wings of a
resonance look exactly like a continuum, so when the two are fitted together
the amplitude of the resonance trades off against the continuum.

> **Warning.** This split is *not* the answer for the Havar sample. It is
> unbiased on synthetic data, but on the real data it is 32 % off, because
> the measured band is about four times broader than the ENDF cobalt
> resonance. The split model has a genuine degeneracy that the free fit
> exploits. It also reports a huge Pb areal density in every sample, because
> Pb's "resonance part" is essentially flat and its coefficient is
> unconstrained. **Do not trust the split fit's resonance areal densities
> for elements whose resonance part is flat.**

---

## 7. What comes out

`ENDFfitResult` carries more than the abundances, because there are several
different ways to express a composition and they are not the same thing.

| Field | Meaning |
| --- | --- |
| `symbols`, `areal_densities` | the fitted elements and their N·t |
| `fractions` | shares of the **modelled optical thickness** |
| `mass_fractions` | shares by mass — the usual way to quote a composition |
| `atomic_fractions` | shares by number of atoms |
| `residual`, `rms_residual` | measured minus modelled transmission |
| `broadening`, `resolution_factor` | the resolution that fitted best |
| `detector_broadening` | the fitted width of the detector's own resolution |
| `amplitude` | the fitted overall scale factor |
| `floor`, `saturated` | the saturation level, and whether it was hit |
| `excluded` | elements left out because the spectrum cannot see them |
| `correlations` | correlation of the profile with each template |
| `unsaturated_bins` | how many bins the fit actually used |

> **Note.** `fractions` are shares of the *optical thickness*, not of the
> areal density. Elements have very different cross-section magnitudes, so an
> element with a small cross-section needs a large areal density to make the
> same dip. Use `mass_fractions` or `areal_densities` for a real composition.

---

## 8. Command line

````bash
python -m nrti_analysis.analysis.fit_endf \
    --workspace "path/to/Havar_5foils_div_Empty_normMonitor_selection.nxs=Havar/Havar_5foils" \
    --elements Co Cr Ni W Mo Mn Fe \
    --output endf_fits.csv
````

The name after `=` is the region name, used to look the metadata up.

| Option | Purpose |
| --- | --- |
| `--workspace` | a raw selection workspace to fit (repeatable) |
| `--dictionary` | a dictionary `.npz` instead of workspaces |
| `--l2` | the sample-detector distance to convert at (default 0.63) |
| `--elements` / `--isotopes` | what to fit against |
| `--discover` / `--discover-isotopes` | fit everything that *could* be present |
| `--min-energy` / `--max-energy` | the range used by `--discover` |
| `--region` / `--exclude-background` | which regions to fit |
| `--floor` | override the estimated saturation floor |
| `--unsaturated-only` | leave the saturated bins out |
| `--composition` | a YAML file of known compositions |
| `--metadata` | a YAML or Excel file of sample metadata |
| `--fixed-amount` | pin the amount of material, fit only the proportions |
| `--separate-continuum` | fit resonances and continuum separately |
| `--continuum-width` | the width that separates them |
| `--refinement` | how much finer than the measurement grid to evaluate |
| `--no-normalise` | do not normalise the data, and do not fit an amplitude |
| `--no-cache` | do not cache the broadened templates |
| `--cache-dir` | where to cache them |
| `--search-resolution` | fit the resolution instead of using the measured value |
| `--temperature` | the sample temperature in kelvin, for the Doppler broadening |
| `--no-doppler` | do not apply the Doppler broadening |
| `--output` | write a CSV instead of printing to stdout |

The CSV has one row per region, with `fraction_<symbol>`,
`areal_density_<symbol>` and `correlation_<symbol>` columns for each fitted
element.

### Discovery mode

`--discover` does not need a list of elements. It scans the database for the
nuclides that have a resonance in the measured energy range and a natural
abundance. Over 1–500 eV that is **60 elements, 191 isotopes, 12 045
resonances**. The scan is cached on disk.

---

## 9. Checking it against a standard

`scripts/verify_standards.py` fits the measured standards and compares the answer
with `configs/standards_metadata.yaml`, which says what should be in each
sample.

````bash
python scripts/verify_standards.py
````

This check is what found the degeneracy in §5, and it is worth running after
any change to the model.

---

## 10. Known limitations

- **The total amount of material is not determined by a free fit**, because of
  the degeneracy in §5. Use `fixed_composition` or `fixed_amount` when the
  amount matters.
- **There are no uncertainties.** There are no standard errors on the areal
  densities or the fractions, so a user cannot distinguish a 3 % detection
  from noise. A detection significance threshold is needed, and would also
  suppress the spurious Pb detections.
- **The 60-candidate discovery fit is still slow.** It is now about 15 s for
  the fit itself, but building the templates for 60 elements takes several
  minutes the first time, and the templates are cached afterwards. The
  remaining costs are the SVD in the trust-region solver (about 7 s) and
  the FFTs in the broadening (about 6 s).
- **The energy range bounds what can be found.** An element with no resonance
  in range leaves no trace, so it cannot be found and need not be fitted for.
  Having a resonance is necessary but *not* sufficient: it must also survive
  the instrument's resolution and not be blended with a neighbour's
  resonance.
- **The resolution is measured, not modelled from first principles.** The
  total relative resolution of 0.850 % at 60 eV was calibrated from a gold
  foil run (`scripts/calibrate_resolution.py`), which splits it into 0.265 % from
  the time-of-flight binning, 0.367 % from the moderator pulse, 0.207 %
  from the Doppler broadening of the sample, 0.144 %
  from the analysis grid and 0.674 %
  from the detector. The detector term is assumed constant with energy,
  because there was no data to measure it at more than one energy. The
  calibration used the 60.2914 eV gold resonance: the strong 4.8997 eV
  resonance is 2.78 % wide intrinsically and saturates, so it cannot
  resolve the instrument.
- **Fitting the resolution instead of measuring it does not work.** A
  search over the width finds a different answer for every sample: the
  three standards prefer resolutions that differ by a factor of 2.3, which
  no fixed instrument can have. The search absorbs whatever the model does
  not explain into the width. On synthetic data made at a known
  resolution, the search recovers the abundances to 1–2 % but a fixed
  measured resolution recovers them exactly.
