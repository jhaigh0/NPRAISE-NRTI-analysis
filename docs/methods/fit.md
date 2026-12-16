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
  because a strong dip saturates at zero transmission and widens rather
  than deepens, so the thickness closest in shape is used.
- $k_j$ scales the template's optical depth.
- Each bin is weighted by $T/\sigma_T$, the inverse of the error of
  $\ln T$. Bins darker than `fit_min_transmission` (0.003) are left out,
  since $\ln T$ near zero transmission is only noise.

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

## The floor

Where a section covers the sample only in part, some of the beam passes
beside it, and the measured transmission is

$$
T_\text{measured} = (1 - a)\,T + a
$$

so no dip can fall below the floor $a$. A thick sample's strongest dips
then have flat bottoms at $a$ rather than falling to zero. The model above
cannot make a flat bottom, and without a floor the fit chooses the wrong
thickness and makes up the difference with other elements whose dips lie
next to the flattened one.

So the fit takes a constant $a$ off the spectrum (`fit_floor`, on by
default; `nrti-classify --fit --no-floor` turns it off). A floor is only
tried when the spectrum has a flat bottom: the bins within $3\sigma$ of
the darkest span at least 2.5 % in energy, and they are a small part of
the spectrum. Those bins are left out, since with the floor taken off
they are noise about zero. The search is run at a few floors up to
$3\sigma$ above the darkest bin, and the best floor is refined. It is kept
only when it lowers $\chi^2$, on the same bins, by as much as an element
must; it is then shown in the summary, and the reduced $\chi^2$ are those
of the bins fitted:

```text
fit: Au(573745) (reduced chi2 777.2 -> 8.9, floor 0.078)
```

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

## Known elements

When some of a sample's elements are known, give them as `fit_known`
(`nrti-classify --fit --known In Cu`). Isotopes can be given too
(`Ag-109`). The fit puts the known elements in first, whatever their
significance, and the search then looks for anything else. Their dips are
then taken by the right element, so they cannot be claimed by another with
dips nearby. Known elements are not counted in `fit_max_elements`, and an
isotope given as known leaves its element out of the search.

Each element of the final fit, known or found, has a significance: how
much $\chi^2$ rises when it is taken out, in $\sigma$ (scaled by the
reduced $\chi^2$ like the threshold). A known element less significant
than `fit_sigma` is marked *not seen*, so a section where it does not show
stands out:

```text
fit: known In(13σ) Cu(2σ, not seen); Au(8927) (reduced chi2 18.7 -> 0.5)
```

Here In is confirmed, Cu is not seen, and the search found Au. In Python,
`.known`, `.not_seen` and `.found` list them, and each step has its
`.significance`.

## Testing elements

To check an idea of what else is in a sample, give the elements to test as
`fit_test` (`nrti-classify --fit --test Cu Zn`). Each is added on its own
to the final fit of each section, and its significance is given whether or
not the search would have chosen it, so an idea can be ruled out as well
as confirmed:

```text
fit: In(3700432) Os(692)?; tested Cu(1σ, not seen) Os(11σ) (reduced chi2 3547.6 -> 6.3)
```

An element already in the fit keeps its significance there. In Python,
`.tested` holds a
{class}`~nrti_analysis.analysis.element_search.TestedElement` for each,
and `.seen` lists those at least as significant as `fit_sigma`.

With `fit_search=False` (`--no-search`), only the known and tested
elements are fitted. Every significance is scaled by the reduced
$\chi^2$ of the fit, so this only suits a section the known elements
explain: where a strong element is missing from the fit, the others look
weaker than they are.

## Fitting chosen sections

`fit_sections` (`--sections`) fits only the sections given, by the numbers
the summary shows. In Python the other sections keep the fit they had, so a
run can be fitted once and single sections then refitted with what is
known about them, without segmenting again:

```python
result = analysis.run()
result = analysis.with_settings(
    fit_sections=[2], fit_known=["Au"], fit_test=["Cu"]
).classify_fit(result)
```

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
fit: Au(263090) Cs(88798) Ag(24239) Tm(4514)? Ta(2665)? (reduced chi2 673.0 -> 80.3, floor 0.097)
isotopes of Ag: Ag-107 1.7 %, Ag-109 98.3 % (natural 52 %, 48 %): not natural (χ² 96956 -> 17048); with them, Au, Cs, Tm, Ta not needed
```

The shares are atomic fractions among the isotopes with resonances in
range, given only when the verdict is *not natural*. They add up the
isotope templates chosen and the element's own, split in its natural
proportions, and are as rough as the fit's amounts. The elements after
"with them" are those of the fit that the second search did without. As in
this example, the natural element can fit a sample of almost one isotope
so badly that the fit lists other elements first, so for such a sample
the fit's elements should be read with the check. In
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
