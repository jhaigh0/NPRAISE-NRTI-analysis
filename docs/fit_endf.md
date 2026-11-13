# How `fit_endf` works

A summary of [`data_manipulation/fit_endf.py`](../data_manipulation/fit_endf.py):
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

Templates are cached on disk under `endf_database_util/.cache/templates/`,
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

Two broadening models are tried:

- **Constant width** in log energy: `DEFAULT_BROADENINGS = (0, 0.002, 0.005,
  0.01, 0.02, 0.03)`.
- **Energy-dependent width** from the flight-path resolution:
  `DEFAULT_RESOLUTION_FACTORS = (0, 1, 2)`.

The second is the physically correct one. The time of flight is `t = L/v`, so
the relative resolution is `ΔE/E = 2Δt/t`, which grows as the square root of
the energy: 0.00125 at 1 eV, 0.0189 at 230 eV, 0.0274 at 480 eV. A constant
broadening cannot reproduce that, and using one widens the sharp low-energy
resonances too much, which biases the fitted amount of material.

Broadening happens on the fine grid; the result is then interpolated back
onto the measurement grid.

### Step 6 — Fit

For each (broadening, resolution) combination, and for each start point, a
non-negative least squares fit is run. The best result over all of them wins.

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
python -m data_manipulation.fit_endf \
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

`verify_standards.py` fits the measured standards and compares the answer
with `configs/standards_metadata.yaml`, which says what should be in each
sample.

````bash
python verify_standards.py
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
- **The 60-candidate discovery fit is slow** (> 2600 s CPU for Havar, of which
  ~500 s is building the templates). This is a known open problem.
- **The energy range bounds what can be found.** An element with no resonance
  in range leaves no trace, so it cannot be found and need not be fitted for.
  Having a resonance is necessary but *not* sufficient: it must also survive
  the instrument's resolution and not be blended with a neighbour's
  resonance.
