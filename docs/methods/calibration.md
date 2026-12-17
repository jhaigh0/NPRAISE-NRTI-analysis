# Energy calibration and candidates

## The energy scale

A run is converted from time of flight to energy with an assumed flight
path. If that is wrong, every energy is off by the same factor $s$ (see the
[overview](../overview.md#finding-the-energy-scale)), and a shift of a few
per cent is enough to move one element's dips onto another's. Both the CNN
and the fit compare the dips with where they should be, so the energy scale
matters as much as the method.

If the times of flight are also off, by a time offset $\delta$ (the true
time is the recorded one plus $\delta$), a dip at the true energy $E$ is
recorded at

$$
E_\text{rec} = \frac{s E}{(1 - \delta v / L_\text{true})^2},
\qquad v = \sqrt{2E/m_n} .
$$

The offset moves fast neutrons' dips more than slow ones': 1 µs moves a
5 eV dip by 0.3 % and a 300 eV dip by 2 % on a 23 m flight path.

Each instrument has a known offset, its `time_offset`: 0.75 µs for nGEM
and 1 µs for LumaCam. The LumaCam loader converts the frames with it; for
runs converted by Mantid, the pipeline applies it with the energy scale.
A saved segmentation holds the offset still to apply, so `nrti-classify`
applies it too. A fitted offset (below) replaces it.

{meth}`~nrti_analysis.NRTIAnalysis.calibrate_energy` (`calibrate=True`, or
`nrti-classify --calibrate`) finds $s$ from the run's own dips:

1. Each section's spectrum is moved onto the energy axis of each trial
   scale and fitted in $\ln T$ by $c + b \ln E + k \ln T_j$, for the ENDF
   transmission $T_j$ of each candidate element at a few thicknesses. The
   best $\chi^2$ of each trial makes a profile.
2. The sections share one energy axis, so their profiles are summed, and
   each section uses whichever candidate fits it best; the elements need
   not be known.
3. The minimum of the summed profile is the scale, and the scatter between
   the sections' own scales is its error.

The trial scales run from 0.94 to 1.06, a flight path wrong by up to 3 %
either way. Give `flight_path_range=` (`--flight-path-range`) to search a
range of flight paths in metres instead. The flight path the run was
converted with is read from its file (or given as `used_flight_path=`),
and the true one follows from the scale. The result is in
{attr}`~nrti_analysis.AnalysisResult.flight_path` and
{attr}`~nrti_analysis.AnalysisResult.energy_scale`, and in the summary:

```text
energies divided by 1.0378 (flight path 23.000 m)
```

With `fit_time_offset=True` (`--time-offset`), $\delta$ is found first, and
the scale is then found at that offset:

1. The element that fits each section best is found from its whole
   spectrum, as above.
2. The section's spectrum is split into six bands of about equal width in
   $\ln E$. The edges between bands are moved to where the element's
   template lets most through, so that no dip is cut in two.
3. Each band's own scale is found as in step 1, with that element only.
4. Bands whose dips improve the fit by less than 25 in $\chi^2$ are left
   out. The rest give a scale at the energy of their dips, and the scale
   and offset of the formula above are fitted to them.

Each band is fitted on its own, so a dip the templates fit poorly moves
only its own band's scale, and only with its section's element, so it
cannot line up with another element's nearby dip. The offset is left at 0
when the dips span less than a factor of two in energy, and is kept within
3 µs either way. It is in
{attr}`~nrti_analysis.AnalysisResult.time_offset` (in seconds) and in the
summary, as `times of flight +0.47 us`. Its error, from the fit to the
bands' scales, is the scale estimate's `time_offset_error`, and each
section's bands are in its `local_scales`.

When the true flight path is already known, give it as `flight_path=`
(`--flight-path`) instead.

Calibrate first: {meth}`~nrti_analysis.NRTIAnalysis.calibrate_energy`
changes the energy axis, so it clears the answers of the CNN and the fit.

## Candidate elements

The calibration and the fit only try the elements that could be seen in the
run's energy range. An element is a candidate when a sample of it up to 0.3
atoms per barn thick would give the spectrum a shape clearly ($5\sigma$)
not flat, with the run's own flux (its empty run). That counts the wings
of strong resonances outside the range as well as dips inside it, so an
element can be a candidate without a dip in the range.

The test is looked up in a table shipped with the package: every element's
cross-section as the instrument sees it, from 0.1 eV to 20 keV. Looking up a
range takes about a second. The table leaves out the noble gases and the
elements with no stable isotope, except Th and U.

To try a list of your own instead, give `candidates=`:

```python
NRTIAnalysis(sample="sample.nxs", empty="empty.nxs", fit=True,
             candidates=["Ag", "Au", "Cu", "In"])
```

See {mod}`~nrti_analysis.analysis.candidates` for the functions.

## Templates on the run's own bins

The calibration and the fit compare each section with the ENDF transmission
of each candidate, Doppler-broadened and smoothed with the instrument
resolution, on the run's own energy bins, so any binning works. The
cross-sections are worked out once on a fixed fine grid, which takes a few
minutes the first time ever, and are cached. After that, only the
resolution is applied for each new binning.
