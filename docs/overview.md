# How the analysis works

The analysis of a run has up to four steps. Each is a method of
{class}`~nrti_analysis.NRTIAnalysis` that returns a new
{class}`~nrti_analysis.AnalysisResult`, so a step can be rerun with other
settings without repeating the ones before it. {meth}`~nrti_analysis.NRTIAnalysis.run`
chains them.

```mermaid
flowchart TD
    runs["Sample and empty runs<br/>(or a normalised map)"] --> segment
    segment["<b>segment()</b><br/>split the image into sections<br/>with distinct spectra"] --> calibrate
    calibrate["<b>calibrate_energy()</b> (optional)<br/>find the run's true flight path<br/>from where its dips fall"] --> cnn & fit
    endf[("ENDF/B-VIII.0 database<br/>(downloaded on first use)")] -. "pre-computed<br/>before release" .-> table
    table[("Candidate lookup table<br/>(shipped with the package)")] -. "elements that could be<br/>seen in the run's range" .-> candidates
    candidates["Candidate elements"] --> calibrate
    candidates --> fit
    endf -. "templates of the candidates<br/>on the run's own bins" .-> calibrate
    endf -.-> fit
    cnn["<b>classify_cnn()</b><br/>a trained network"] --> result
    fit["<b>classify_fit()</b><br/>a greedy fit of ENDF templates"] --> result
    result["AnalysisResult<br/>the elements of each section"]
```

The CNN and the fit are two independent ways of doing the same job: either
or both can be run.

Both data sources come from ENDF, at two levels of detail:

- The **candidate lookup table** is a small summary (0.6 MB) shipped with the
  package: every element's cross-section as the instrument sees it, on
  coarse bins from 0.1 eV to 20 keV. It is pre-computed from the ENDF
  database before each release. Looking up a run's energy
  range in it takes about a second, and narrows the 78 elements it covers
  to those that could be seen in the run (see
  {mod}`~nrti_analysis.analysis.candidates`).
- The **ENDF/B-VIII.0 database** holds the full resonance parameters of every
  isotope (1.2 GB, downloaded once). The exact transmission of each
  candidate is worked out from it on the run's own energy bins, for the
  calibration and the fit. This is the slow step, which is why it is only
  done for the candidates.

## Segmenting the image

A pixel holds only tens of counts per energy bin, too few to identify
anything on its own, so {meth}`~nrti_analysis.NRTIAnalysis.segment` first
finds the sections of the image whose spectra really differ and sums the
counts over each:

1. The beam footprint is found from the empty run, and the pixels outside
   it are set aside.
2. Each pixel's spectrum is compared with the whole beam's, scaled by its
   counting noise so that pure noise has unit variance.
3. The directions in which the pixels differ by more than noise can (the
   eigenvalues above the Marchenko–Pastur edge) are found from the data,
   and every pixel is reduced to its scores along them.
4. The pixels are clustered on those scores, and regions whose summed
   spectra are statistically the same, or the same material at another
   thickness, are merged.
5. Each section's counts are summed into a transmission spectrum with its
   uncertainty. The section without resonance dips is marked as open beam.

See [Segmentation](methods/segmentation.md) for the details.

## Finding the energy scale

A run is converted from time of flight $t$ to energy with an assumed flight
path $L$:

$$
E = \frac{m_n L^2}{2 t^2}
$$

If the flight path used is wrong, every energy is off by the same factor

$$
s = \left(\frac{L_\text{used}}{L_\text{true}}\right)^2 .
$$

{meth}`~nrti_analysis.NRTIAnalysis.calibrate_energy` finds $s$ by sliding
each section's spectrum along the energy axis and fitting it with the ENDF
transmission of each candidate element at every trial scale; the dips line
up best at the true one. It can also fit a time offset in the recorded
times, which moves the fast neutrons' dips most. See
[Energy calibration and candidates](methods/calibration.md).

## The CNN

{meth}`~nrti_analysis.NRTIAnalysis.classify_cnn` gives each section's
spectrum to a one-dimensional convolutional network. Its convolutional
blocks describe the spectrum around each bin, and for each element it
averages that description under the element's dips, which it is given
from ENDF. One small head, shared by every element, turns those averages
into the element's probability. Each spectrum is divided by its median
first, so only its shape is used.

- **Trained on simulated spectra.** The networks are trained on spectra
  made from the ENDF cross-sections, with random thicknesses, counting
  noise and mixtures. A network therefore only knows the elements it was
  trained on. Training is done by the developers; the package uses the
  networks they supply.
- **A yes or no per element.** Each output is an independent probability,
  and an element is reported when it is above that element's threshold
  (saved with the network), so a section can be `Gd+Ta`, or `none`.
- **Several networks.** A model can be an ensemble of networks trained with
  different seeds. Their probabilities are averaged, and the spread
  between them shows how far to trust the answer.
- **Layers.** A section that is another section with something on top is
  divided by that section, and what is left, the layer, is classified on
  its own.

The network reads the spectrum on the energy bins it was trained on, so a
run must be binned the same way, and it was trained on true energies, so
the spectra are moved onto the calibrated energy axis first. See
[The CNN](methods/cnn.md).

## The fit

Each section is fitted in log transmission, where the absorption of the
elements of a sample adds:

$$
\ln T(E) = b(E) + \sum_j k_j \ln T_j(E), \qquad k_j \ge 0
$$

$T_j$ is the ENDF transmission of element $j$, Doppler-broadened and
smoothed with the instrument resolution on the run's own energy bins, and
$b(E)$ is a smooth baseline (a level, $\ln E$, $(\ln E)^2$, $(\ln E)^3$ and
$E^{-1/2}$) that takes up everything without resonances. The fit is greedy:
starting from the baseline alone, it adds whichever element lowers $\chi^2$
most, and stops when the best one left lowers it by less than $\sigma^2$
times the reduced $\chi^2$ (at least 1), with $\sigma = 5$ by default.

Unlike the CNN, the fit needs no training and tries every candidate
element, so it can find an element nobody expected, and it works on any
binning. It is slower, and two elements that share a dip can be confused.
Optionally, it then checks whether each element it finds has its natural
isotopic composition. See [The fit](methods/fit.md).
