# Finding the regions of an image

Before a sample can be identified, the image has to be split into the
areas whose spectra differ: the dark area outside the beam, open beam, and
each material of the sample. `src/nrti_analysis/analysis/segmentation.py` does this
from a sample run and its empty run, both as raw counts per pixel:

```bash
pixi run python -m nrti_analysis.analysis.segmentation \
    --sample Gd_Ta_foils_6_25041_energy.nxs \
    --empty Gd_Ta_foils_6_empty_run_25040_energy.nxs \
    --output gd_ta_regions.npz --plot gd_ta_regions.png
```

The runs may also be arrays in an `.npz` file (`--sample-key`,
`--empty-key`). The transmissions are divided by the exposure of the
sample run relative to the empty run, which is the ratio of their
`good_frames` logs; give `--exposure` when the runs come from `.npz` files
or the frames are not logged. The In-Au holes sample run, for example, has
half the frames of its empty run. The steps are:

1. The beam is found from the empty run alone; pixels outside it are dark.
   Its dim edge (less than a fifth of the typical flux,
   `--penumbra-fraction`), where background is a large share of the
   counts, is set aside as a boundary. Do not raise this much: in the
   In-Au holes data the only open beam lies between a fifth and a half of
   the typical flux.
2. Every pixel is compared with the average transmission, using the
   binomial noise of its sample counts out of its total counts, so pure
   noise has unit variance whatever the flux.
3. Blocks of 3x3 pixels are decomposed with an SVD, and the spectral
   directions with an eigenvalue above the largest that noise can give
   (the Marchenko-Pastur edge) are kept. Their number comes from the data.
4. Each pixel is projected onto those directions, the score maps are
   smoothed, and the scores are clustered with a Gaussian mixture.
5. Regions whose summed spectra are statistically the same, or are the
   same material at another thickness (`T_a = T_b ** k`), are merged.
   The thickness test also allows one region a little more background
   (`(T_b ** k + beta * T_open) / (1 + beta)`, with `beta` up to
   `--max-background`, 0.15). The detector's long-range blur spreads
   open-beam neutrons onto the rim of a foil, raising the transmission of
   saturated resonances, where the foil itself transmits almost none; without this a foil splits into a core and a rim. The same
   model describes a foil with fine holes, so the two allowances together
   are also the limit below which a mix counts as the same section: on
   synthetic data a mix of material A with 10 % of material B is already a
   section of its own, but A with open beam needs about 30 % (10 % with
   either allowance turned off).
   Regions whose spectra are a mix of two others *and* that are thin
   strips between those two, such as the blurred edge of a foil, are
   labelled boundaries and left out. The spatial test matters: a thin
   layer of a weak absorber also looks like a mix spectrally.
6. Each region is eroded by a pixel, and the counts of each run are summed
   and divided. A region with no resonance dips (no bin more than 5
   standard deviations below a running median of its spectrum) is flagged
   `open_beam`: open beam, or an even absorber such as a holder. Bumps are
   ignored, because open beam next to a foil picks up the neutrons the foil
   scatters at its resonances. These regions have nothing to identify, and
   `nrti-classify` skips them.
7. Every pixel is mapped to the sections at full resolution (see below).

## Maps that are already normalised

Some data are kept only as normalised maps: the sample divided by the
empty run, one transmission and its uncertainty per pixel and bin, such as
the files in `Normalised nGEM data/2Dmaps`. `--normalised` segments these
instead of `--sample` and `--empty`:

```bash
pixi run python -m nrti_analysis.analysis.segmentation \
    --normalised "SnPbSb/SnPbSb_3f_1f_normMonitor.nxs" \
    --output snpbsb_regions.npz --plot snpbsb_regions.png
```

A map in time of flight is converted to energy with the same conversion as
the selections (`--l2`, 0.63 m by default). The steps above need counts,
so the counts are put back from the uncertainties (`pseudo_counts`): for a
ratio of two Poisson counts, `sigma**2 = T (1 + T) / O`, which gives the
empty counts `O` and then `S = T O`. That fails where `T` is near zero (a
saturated resonance) or the error is zero (outside the beam), so `O` is fitted
as a pixel level times a flux spectrum, by medians over the bins where `T`
is above 0.2. The transmissions are kept exactly; only the noise model is
rebuilt, and on the 2Dmaps files a pixel's chi-squared per degree of
freedom against its section comes out at 1.0 to 1.2, as it should.

Around the beam of these maps there is a dim halo, with about 1/50 of the
beam's flux and a transmission of 0.05 to 0.4 that changes smoothly with
energy, which comes from the fall-off of the flux, not from a material.
Pixels with less than 5 % of the bright beam's flux are put outside the
beam. Results on the 2Dmaps files:

| map | sections found |
| --- | --- |
| Sn letters on a bronze sheet | the letters "NS" and the top band (one section), the sheet (open beam) |
| SnPbSb, 3 foils and 1 foil | the main area, the left and top strips, and a small patch of Au (109 pixels, CNN Au 0.78) |
| SrTiO powder | the powder (open beam), the vertical strip (a dip near 3.5 eV) |
| Cu and bronze | the main area and the top band, both flagged open beam (the Cu dips are weak) |

In every map a thin strip along the edge of the beam square is also a
section of its own, with a smooth, low spectrum: the edge of the aperture,
not a material. Its flux is about a fifth of the beam's, too close to that
of real strips near the edge (about 0.4) to cut it by flux.

## Sections, not pure materials

A section is any area whose summed spectrum is distinct, whatever it is
made of: a foil, a foil with fine holes in it, or an alloy whose parts also
appear on their own. A region whose spectrum happens to be a mix of other
regions is kept, and only reported (`mixture_of_region`, and a line such
as `region 1 looks like 0.91 x region 0 + 0.09 x region 2`). Whether a
mix is distinct is decided by the statistics of the merge test, so a small
share of a second component is merged and a larger one is not, at a share
that falls as the counts grow.

## Section maps at full resolution

The regions are found from smoothed scores, so they are a few pixels
narrower than the sections, and features of a few pixels, such as the
holes in the In-Au foils, are lost in the boundaries. The detector itself
blurs much less: across the edge of a foil the material changes within
about 0.8 pixels (one standard deviation).

So once the regions are known, every pixel is compared with each
section's summed spectrum and with a mix `f T_j + (1 - f) T_k` of each
pair (a pixel on an edge sees both). A mix is chosen only if it fits
better by more than `--mix-penalty` (9) in chi-squared; otherwise the
single section wins. That preference is what keeps a section that is
itself a mix whole: its pixels fit it and the pair equally well. The price
is that a blurred edge between those two others can pick up a line of that
section (seen in the gold run, where a small corner region that mixes
three others appears along one edge). The summed spectra are nearly free
of noise and there is no smoothing, so the map is as sharp as the
detector.

Sections that a single pixel cannot tell apart, less than
`--min-pixel-separation` (10) standard deviations apart with typical
counts, are fitted as one spectrum, and their pixels are then given back
to whichever of them is nearest in the region labels. The rim and core of
the In foil differ when hundreds of pixels are summed but by only 4.6
standard deviations in one pixel, so they share a fraction map but are
still separate sections in the map.

The section map labels each pixel with the section that covers at least
`--section-threshold` (0.75) of it, wherever the pixel is: separate
pieces of the same section, such as a hole and the open beam beside the
foil, get the same label. Pixels with no dominant section are mixed. In
the In-Au holes data the three largest holes in each foil stand out in
the fraction maps, with peak open-beam shares of about 0.25, 0.7 and 1; the
two smallest reach less than 0.1. `--no-pixel-map` turns this step off.

Each pixel's broadband level is kept as part of its spectrum. For the
Gd-Ta foils that level, the 1/v absorption of Gd, is the strongest
difference in the image: with it the Gd stands at ten times the noise in
single pixels, and without it the Gd sits at the noise edge. Use
`--pixel-scale` to divide it out only if the beam profile changed between
the two runs. NMF on the whole normalised image struggled because the
noisy dark pixels dominate a squared-error loss.

The output holds `spectra_samples` and `x_bins`, so it can be passed
straight to `fit_abundances --input`, along with `spectra_uncertainties`,
the summed `sample_counts` and `empty_counts`, the `labels` image (`-1`
dark, `-2` boundary), the eroded `cores` that were summed, and an
`open_beam` flag for each region. It also holds `sections` (the region
that names each fitted spectrum), `section_of_region`, `mixture_of_region`
(each region's weights as a mix of the others, zero if it is not one) and,
from the pixel map, `fractions` and `fraction_uncertainties` (rows, cols,
sections), `pixel_chi2` and the full-resolution `section_labels`.
