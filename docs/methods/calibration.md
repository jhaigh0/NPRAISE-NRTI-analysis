# Energy calibration and candidates

## The energy scale

A run is converted from time of flight to energy with an assumed flight
path. If that is wrong, every energy is off by the same factor $s$ (see the
[overview](../overview.md#finding-the-energy-scale)), and a shift of a few
per cent is enough to move one element's dips onto another's. Both the CNN
and the fit compare the dips with where they should be, so the energy scale
matters as much as the method.

{meth}`~nrti_analysis.NRTIAnalysis.calibrate_energy` (`calibrate=True`, or
`nrti-classify --calibrate`) finds $s$ from the run's own dips:

1. Each section's spectrum is moved onto the energy axis of a trial scale.
2. At that scale it is fitted in $\ln T$ by
   $c + b \ln E + k \ln T_j$, for the ENDF transmission $T_j$ of every
   candidate element at a few thicknesses.
3. The best $\chi^2$ at each scale makes a profile. The sections share one
   energy axis, so their profiles are summed, and each section uses
   whichever candidate fits it best; the elements need not be known.
4. The minimum of the summed profile is the scale, and the scatter between
   the sections is its error.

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
