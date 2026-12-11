# The fit

{meth}`~nrti_analysis.NRTIAnalysis.classify_fit` (`fit=True`, or
`nrti-classify --fit`) finds the elements of each section by fitting it
with the ENDF transmissions of the candidate elements. It needs no training
and tries every candidate, so it can find elements nobody expected.

## The model

Each section is fitted in log transmission, where the absorption of the
elements of a sample adds:

$$
\ln T(E) = b(E) + \sum_j k_j \ln T_j(E), \qquad k_j \ge 0
$$

- The baseline $b(E)$ (a level, $\ln E$, $(\ln E)^2$, $(\ln E)^3$ and
  $E^{-1/2}$) takes up everything without resonances: the level of the
  run, scattering, $1/v$ absorption and slow trends.
- $T_j$ is an element's ENDF transmission at one of a few thicknesses,
  broadened like the measurement. Thin and thick templates differ in shape,
  because black dips saturate, so the thickness closest in shape is used.
- $k_j$ scales the template's optical depth.
- Each bin is weighted by $T/\sigma_T$, the inverse of the error of
  $\ln T$. Bins darker than `fit_min_transmission` (0.003) are left out,
  since $\ln T$ of a black dip is only noise.

## The search

The search is greedy (forward selection). Starting from the baseline alone,
it adds whichever element lowers $\chi^2$ most, refitting those already
chosen with it. It stops when the best one left lowers $\chi^2$ by less
than $\sigma^2$ times the reduced $\chi^2$ (at least 1), with $\sigma$ =
`fit_sigma` (5), or after `fit_max_elements` (6).

Scaling by the reduced $\chi^2$ matters for strong spectra. The ENDF dips
never match the measured ones exactly, so even the best model of a strong
spectrum leaves a reduced $\chi^2$ well above 1, and without the scaling
every such spectrum would collect spurious elements.

## Reading the output

The summary lists the elements in the order they were found, with how much
each lowered $\chi^2$:

```text
fit: Ta(14571) Gd(698) (reduced chi2 13.4 -> 1.0)
```

Ta alone lowered $\chi^2$ by 14571, and Gd then lowered it by a further 698.
The reduced $\chi^2$ falls from that of the baseline alone to that of the
final fit; near 1 means the fit explains the spectrum to within the noise.

An element marked `?` is **tentative**: it was added while the reduced
$\chi^2$ was still above 3, and lowered $\chi^2$ by less than
`fit_tentative_fraction` (5 %) of the first element's improvement. These
are usually the leftovers of a stronger element's imperfect fit.

In Python, `section["fit"]` is a
{class}`~nrti_analysis.analysis.element_search.SearchResult`, with the
elements in `.elements`, the tentative ones in `.tentative`, and every step
in `.steps`.

## Isotopes

The isotopes of an element have their resonances at different energies, so
a sample that is not of natural composition, such as enriched or separated
material, can be told from a natural one. With `fit_isotopes=True` (or
`nrti-classify --fit --isotopes`), the fit of each section is checked by
searching it again with the isotopes of the elements it found added to the
candidates. Each isotope is a template of its own, at the thicknesses of
its element, so the search can choose an isotope next to its element or
instead of it.

When a sample is not natural, the fit with natural elements is often
padded out with other elements whose dips make up for the mismatch. The
second search drops them. So each element's isotopes are judged against
the better of the first fit and the second with them swapped back for the
element:

| Verdict | When |
| --- | --- |
| natural | the search chose none of the element's isotopes, or lowered $\chi^2$ by less than $\sigma^2$ times the reduced $\chi^2$ (at least 1) |
| not natural | it lowered $\chi^2$ by more than that, *and* by at least half |
| unclear | it lowered $\chi^2$ by more than that, but by less than half |

The second condition is there because the ENDF dips never match the
measured ones exactly. Extra templates always absorb some of that
mismatch, so on a strong spectrum a significant but modest improvement is
as likely to be a poor fit as an enrichment. An enriched sample changes
the dips so much that the fit improves several times over.

```text
fit: Ag(1016353) Au(78157) Cs(88823) Ta(21540)? Dy(8337)? Tm(5610)? (reduced chi2 1105.9 -> 123.6)
isotopes of Ag: Ag-107 0.0 %, Ag-109 100.0 % (natural 52 %, 48 %): not natural (χ² 152552 -> 71067); with them, Dy not needed
```

The shares are atomic fractions among the isotopes with resonances in
range, given only when the verdict is *not natural*. They add up the
isotope templates chosen and the element's own, split in its natural
proportions, and are as rough as the fit's amounts. The elements after
"with them" are those of the fit that the second search did without. In
Python, each section gains `section["isotopes"]`, a dict of
{class}`~nrti_analysis.analysis.isotopes.IsotopeCheck` by element, with
the second search in `.refit`.

The check is built to avoid false alarms rather than to catch every
enriched sample:

- Only the isotopes of elements the fit found are tried. A sample of
  almost one isotope that the fit does not find as its element is not
  checked.
- Isotopes whose resonances overlap, or fall outside the fitted range,
  cannot be told apart.

## Limitations

- An element with few dips in range can be mistaken for another.
- When the main element is very strong and its fit is poor, extras above
  5 % of its improvement are not flagged as tentative.
- The greedy order matters when two elements share a dip: the first one
  chosen takes it.
- The amounts $k_j$ are rough. Use the fit to say which elements are
  there, not how much.

## The fit and the CNN

| | The fit | The CNN |
| --- | --- | --- |
| Elements it can find | every candidate in the run's range | only those it was trained on |
| Binning | any | the binning it was trained on |
| Needs | the ENDF database | a trained network, PyTorch |
| Speed | seconds per run once the templates are made | under a second |
| Weakness | elements that share a dip can be confused | weak absorbers are less certain on measured data than on simulated |

Running both gives a second opinion on each section.
