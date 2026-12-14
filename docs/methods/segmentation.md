# Segmentation

{meth}`~nrti_analysis.NRTIAnalysis.segment` (or `nrti-segment`) splits the
image into sections whose summed spectra are distinct, and sums the counts
of each. This page explains what it does and which settings change it;
every setting is listed under
{class}`~nrti_analysis.analysis.segmentation.SegmentationConfig`.

## Inputs

The sample run and the empty run, as raw counts per pixel and energy bin.
The transmission is the sample counts over the empty counts, divided by the
exposure of the sample run relative to the empty run. By default the
exposure is the ratio of the runs' `good_frames` logs; give `exposure=`
(`--exposure`) when the runs are not logged, for example `.npz` arrays.

A run that is already divided by its empty run is given as `normalised=`
(`--normalised`) instead; see [Normalised maps](#normalised-maps).

## Finding the regions

1. **The beam.** The beam is found from the empty run alone, and the pixels
   outside it are dark. Its dim edge, with less than `penumbra_fraction`
   (a fifth) of the typical flux, is set aside as a boundary, because
   background is a large share of the counts there.
2. **The noise.** Every pixel is compared with the average transmission,
   using the binomial noise of its sample counts out of its total counts,
   so pure noise has unit variance whatever the flux.
3. **The signal.** Blocks of `pool` × `pool` pixels are decomposed with an
   SVD. The spectral directions with an eigenvalue above the largest that
   noise can give (the Marchenko–Pastur edge) are kept, so their number
   comes from the data.
4. **The clusters.** Each pixel is projected onto those directions, the
   score maps are smoothed (`smoothing`), and the scores are clustered with
   a Gaussian mixture of up to `max_clusters` clusters, chosen by BIC.
5. **Merging.** Regions whose summed spectra are statistically the same
   (`merge_sigma`) are merged, and so are regions that are the same
   material at another thickness, $T_a = T_b^{\,k}$ (`merge_thickness`).
   The thickness test also allows one of the two a share $\beta$ of open
   beam, up to `max_background`:

   $$
   T_a = \frac{T_b^{\,k} + \beta\, T_\text{open}}{1 + \beta}
   $$

   This models open-beam neutrons that the detector's long-range blur
   spreads onto the rim of a foil. They raise the transmission of
   saturated resonances, where the foil itself transmits almost none.
   The same model describes a foil with fine holes.
6. **Boundaries.** A region whose spectrum is a mix of two others, and that
   is a thin strip between them, such as the blurred edge of a foil, is
   labelled a boundary and left out (`find_boundaries`). Both tests are
   needed: a thin layer of a weak absorber also looks like a mix.
7. **Spectra.** Each region is eroded by `erosion` pixels, and the counts of
   each run are summed and divided. A region with no resonance dips (no bin
   more than `open_beam_sigma` standard deviations below a running median)
   is flagged `open_beam`: open beam, or an even absorber such as a holder.
   These have nothing to identify, and are skipped.

## Sections, not pure materials

A section is any area whose summed spectrum is distinct, whatever it is
made of: a foil, a foil with fine holes in it, or an alloy whose parts also
appear on their own. A region whose spectrum is a mix of other regions is
kept, and reported in the summary:

```text
region 1 looks like 0.91 x region 0 + 0.09 x region 2 (chi2/dof 1.04); kept as a section
```

Whether a mix is distinct is decided by the statistics of the merge test,
so the share of a second component needed to make a new section falls as
the counts grow.

## The section map

The regions are found from smoothed scores, so they are a few pixels
narrower than the sections, and features of a few pixels are lost in the
boundaries. So once the regions are known, every pixel is compared at full
resolution with each section's summed spectrum, and with a mix
$f\,T_j + (1 - f)\,T_k$ of each pair, since a pixel on an edge sees both
(`pixel_map`).

- A mix is chosen only when it fits better by more than `mix_penalty` in
  $\chi^2$. Otherwise the single section wins, which keeps a section that
  is itself a mix whole.
- Sections that a single pixel cannot tell apart (less than
  `min_pixel_separation` standard deviations apart at typical counts) are
  fitted as one spectrum, and their pixels are then given back to whichever
  of them is nearest.
- Each pixel is labelled with the section that covers at least
  `section_threshold` of it. Pixels with no dominant section are mixed.

The result is {attr}`~nrti_analysis.AnalysisResult.section_map`, and the
share of each section in each pixel (the bottom row of the
[figure](../examples/python.md#the-figure)).

## The broadband level

Each pixel's broadband level, its transmission averaged over energy, is
kept as part of its spectrum, because the smooth absorption of a material
can be the clearest difference in an image. Set `pixel_scale=True`
(`--pixel-scale`) to divide it out, but only if the beam profile changed
between the sample and empty runs.

## Normalised maps

The steps above need counts. For a map that is already normalised, with a
transmission $T$ and uncertainty $\sigma$ per pixel and bin, the counts are
put back from the uncertainties: for a ratio of two Poisson counts,
$\sigma^2 = T(1 + T)/O$, which gives the empty counts $O$, and then
$S = T\,O$. Where $T$ is near zero or the error is zero this fails, so $O$
is fitted as a pixel level times a flux spectrum, from the bins where $T$
is well measured. The transmissions are kept exactly; only the noise model
is rebuilt.

A map in time of flight is converted to energy first (`--l2`, the
sample–detector distance).

## The saved file

{meth}`~nrti_analysis.AnalysisResult.save` and `nrti-segment --output`
write a `.npz` file that `nrti-classify` reads. It holds:

| Key | What it is |
| --- | --- |
| `spectra_samples`, `spectra_uncertainties` | The transmission of each section and its uncertainty |
| `x_bins` | The energy bin edges, in meV |
| `sample_counts`, `empty_counts` | The summed counts of each section |
| `labels` | The region of each pixel (`-1` dark, `-2` boundary) |
| `cores` | The eroded regions that were summed |
| `open_beam` | Whether each region has no dips |
| `sections`, `section_of_region` | Which region names each section, and the section of each region |
| `mixture_of_region` | Each region's weights as a mix of the others (zero if it is not one) |
| `section_labels` | The section of each pixel at full resolution |
| `fractions`, `fraction_uncertainties` | The share of each section in each pixel |
| `pixel_chi2` | How well each pixel fits |
