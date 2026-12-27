# Peaks and Strain Results

For an independently executable synthetic example, see
[Tutorial 6: Strain mapping and R/Q calibration](../tutorials/strain-mapping-and-rq-calibration.md).
It checks coordinate ordering and known real-frame components without using
an arbitrary 90-degree basis correction, and distinguishes residuals from
confidence and reciprocal-stretch strain from finite direct-lattice strain.

[Tutorial 5](../tutorials/peak-analysis-and-braggness.md) provides a runnable
synthetic and replaceable-input lesson on independent detection, ragged
centers/intensities, threshold sensitivity, and Braggness. It keeps detection
scores, intensity windows, and sharp-contrast scores distinct.

The [DEMO notebook](https://github.com/mirelesadan/4Denoise/blob/main/DEMO_exp_4dstem_ripple_processing.ipynb) shows
one verified path from a reference diffraction pattern through peak
detection, center refinement, intensity integration, and a relative strain
map. Peak-selection thresholds and reference regions are data-dependent;
the [experimental case study](../case-studies/3d-strain-mapping.md) uses
different choices.

For a shared reference, detect spots once on an averaged diffraction pattern
and pass those `(y, x)` pixel positions to `get_centers`. Alternatively,
`HyperData.get_peaks(...)` detects each pattern independently and returns
ragged peak lists by default. Keep the peak coordinate order and units
consistent when supplying `ref_centers` or `intensity_array` to a strain fit.

```python
reference_dp = data.get_dp(operation="mean")
reference_peaks = reference_dp.get_peaks(
    radius=3, min_distance=7, threshold_rel=0.1, r_range=(10, 61),
)
measured = data.get_centers(r=5, ref_coords=reference_peaks)
```

These thresholds illustrate the included mini dataset, not general detector
defaults. Inspect an overlay before fitting strain and adjust the peak set
for your material and calibration.

For an in-memory scan, refinement and integration accept a shared list of
pairs, a dense per-pattern array, a nested list or the scan-shaped
`PeakScanResult.coords` from a disk-backed detector. Supply absolute
**pixel** coordinates in `(Ky, Kx)` order, not calibrated offsets. For
example, after verifying that `peaks` refers to the same scan and that
its rows represent observed peaks:

```python
refined = data.get_centers(3, peaks.coords, progress=False)
counts = data.get_intensities(3, centers=refined, progress=False)
# Alternatively, refine and integrate each pattern in a single pass:
counts_only = data.get_intensities(3, ref_coords=peaks.coords, progress=False)
```

An exactly flat aperture (even on a bright background) or a zero-mass
centroid returns NaN coordinates, not the seed or the upper left pixel.
Detector padding cannot manufacture contrast. Non-finite centers retain
their row and yield NaN intensities.
An explicitly skipped `real_mask` location retains zero placeholders;
use the mask to distinguish those entries from actual measurements.

The [streaming tutorial](../getting-started/streaming.md) runs the independent
detector on the included mini dataset and writes a numeric peak file. This is
separate from reference-based center refinement: no shared reference or
fixed peak count is assumed.

## Measure Peak Reliability

Start with one question: **is there evidence of a spot where I put this
seed?** A good strain residual cannot answer it. A missing reflection,
a wrong seed, a hot pixel and a broad spot on a bright background can all
give a plausible centroid.

For a fixed list of detector-pixel seeds, keep the original indices even
when a measurement fails. The following example continues from
`reference_peaks` above. Work with a representative region first.

```python
import numpy as np

spots = data.get_centers(
    r=5, ref_coords=reference_peaks,
    method="background_com", return_details=True, progress=False,
)
spots.plot_diagnostics()
ij = (0, 0)  # (Ry, Rx); use one integer for a stack
if len(spots.status[ij]):
    k = 0
    print(spots.status[ij][k], spots.snr[ij][k], spots.center_se_px[ij][k])
    spots.plot_spot(data, k, index=ij)
```

The solid circle is the signal disk; the dashed circle marks the outside
of the background ring. The plus sign marks the seed. A circle around
the refined point appears only on success. Inspect failures and successful
fits. This is a view of the original pixels, not a new fit. On one
`ReciprocalSpace` use `dp.get_centers(..., return_details=True)` and
`spots.plot_spot(dp, k)` without a scan index.

Refinement runs on `HyperData` or `ReciprocalSpace`, not an open source.
For a large file, work on one matching scan region at a time. Detailed
results store measurements per seed, not the diffraction patterns.
For independent detections, use `ref_coords=peaks` with the complete
pixel-space `PeakScanResult`, not just `peaks.coords`. This preserves
the processed mask and skips symmetry repairs. The detector finds candidate
positions; the refiner measures those positions. It does not match peaks
between patterns. Passing calibrated offsets as raw seeds is incorrect.
For a ragged scan, index the pattern first, then the local peak number.

### Choose the estimator

| `method` | Good starting point | Important limitation |
|---|---|---|
| `"CoM"` (default) | Quick coordinate-only checks with negligible background. | Raw counts pull positions toward the aperture center. No center SE. |
| `"background_com"` | Isolated, not necessarily Gaussian spots on a locally flat background. | Signed excess over a ring median; a gradient or neighbor can shift the centroid. |
| `"gaussian_background"` | Compact spots with a sloping background. | Fits two positive axis-aligned widths, amplitude, center and a plane. Not a model of arbitrary disks. |
| `"template"` | A reproducible non-Gaussian shape. | Supply an odd-sized, finite 2D `template`. Its geometric midpoint defines the origin. A mismatched shape biases the result. |
| `"disk_edge"` | An isolated circular disk whose bright side changes between patterns. | Fits a blurred circular rim, not an ellipse or overlapping disks. A small or poorly resolved disk can be indistinguishable from a peak. |
| `"gaussian"`, `"elliptical_gaussian"` | Repeating the original masked fits. | These include zero-filled corners. No center SE. |

Template fitting varies subpixel position, a positive amplitude and a
background plane; it interpolates the **template**, not the scan. Pick a
representative isolated patch, with its feature centered and a clean border.
The Gaussian-background, template and disk-edge fits use only measured pixels.
`iterations=3` permits up to three recentered passes. The default is one.
Movement is always bounded relative to the original seed by the smaller
of `max_shift` and `r`. Choose a bound below half the spacing of nearby
spots when possible. More passes can pull a centroid toward a neighbor.

### Track a circular disk

If the bright side of a diffraction disk changes as you scan, an intensity
centroid can move even when the rim stays in place. Try a circular edge fit
when the rim is visible. For a compact peak, prefer a Gaussian or a measured
template. Do not choose a method from the convergence angle alone.

```python
# Example for an isolated disk about 9 pixels in radius.
disks = data.get_centers(
    r=12, ref_coords=reference_peaks, method="disk_edge",
    disk_radius=9, return_details=True, progress=False,
)
ij = (0, 0)  # one integer instead for an (N, Ky, Kx) stack
print(disks.status[ij], disks.disk_radius_px[ij])
disks.plot_spot(data, 0, index=ij)
```

- `r` is the **measurement window** in detector pixels. Leave space for
  the expected shift and a few pixels beyond the rim, without including
  a neighboring disk. The background ring should not touch the direct beam.
- `disk_radius` is an optional **starting size**, one scalar for the scan.
  If the pitch is in mrad per pixel, divide the convergence semiangle in
  mrad by the pitch to estimate the radius. The fit allows up to 25%
  variation either way, subject to the window and resolution limits.
  Omit it to initialize each radius at 70% of its window without that prior.
- `disk_radius_px` is the **measured radius** of the fitted step, not the
  window (`radii_px`), a camera calibration, or an integrated intensity.
  The cyan circle in `plot_spot` shows this rim on the original pixels.
  On one pattern, use `dp.get_centers(...)` then `disks.plot_spot(dp, 0)`.

The fit varies center, radius and blur over a background plane. It compares
a uniform disk against a quadratic brightness profile on the same pixels;
smaller disks need stronger evidence for the extra terms. Since only the
circular boundary moves with the center, the fit is less sensitive to a
bright sector than a first moment. A poor shape model, missing rim or
strong internal texture can still bias it. Check several bright and dim
reflections, failed fits and the fraction of retained rows. A high score
or small conditional standard error is not a guarantee of accuracy.
Do not use this independent model for overlapping, partly masked or
obscured disks. The visible part can resemble a smaller disk even when
you provide a radius estimate.

The fit needs at least 24 pixels and a window radius of at least 2.5 px.
It rejects radii below 1.5 px or twice the fitted blur, disks crossing the
detector edge, and fits with less than three quarters of the sampled rim
inside the window. It also requires a positive step along at least three
quarters of the rim, a better fit than a plane after penalizing additional
parameters, and a score of at least 0.25. `min_fit_score` can tighten that
last check, not override the internal checks. A final check tests whether
an elliptical distortion of the fitted rim would explain the residuals
better after accounting for two extra parameters (BIC). It flags a radial
change larger than both 0.30 px and 8% of the radius. This approximate
check does not fit an ellipse or detect every missing sector.

### Fit overlapping spots together

If two nearby **detected seeds** might describe separate reflections, inspect
the detector pixels before deciding which rows to use. Independent fits can
both move toward the brighter spot. To test a small group together:

```python
joint = data.get_centers(
    r=5, ref_coords=peaks, method="gaussian_background", overlap="joint",
    max_group_size=4, return_details=True, progress=False,
)
nearby = np.flatnonzero(joint.group_size[ij] > 1)
if nearby.size:
    j = nearby[0]
    print(joint.group_id[ij][j], joint.status[ij][j], joint.delta_bic[ij][j])
    joint.plot_spot(data, int(j), index=ij)
```

Here `peaks` is a pixel-coordinate `PeakScanResult` and `ij` is one scan
position. A single `ReciprocalSpace` pattern accepts the same fitting options
with an array of seeds. Try the
[two-spot experiment in Tutorial 5](../tutorials/peak-analysis-and-braggness.md)
with and without the second signal.

The default `overlap="independent"` is unchanged. Joint mode requires
`iterations=1` and either `method="gaussian_background"` or `method="template"`
with a common centered template. Strictly overlapping seed disks form
connected groups, including chains. The group ID is the smallest original
row number in that pattern. Skipped rows have ID -1 and size 0. Isolated
seeds still use the individual fit.

The fit counts each pixel in the disk union once, with positive component
amplitudes and one shared background plane. It compares the complete model
with every one-component omission refitted on those same pixels.
For a pair of templates it also tests one Gaussian with adjustable Ky and
Kx widths. A broad spot may otherwise look like two narrower templates.
This deliberately trades some sensitivity to very close pairs for fewer
false splits. It never replaces two supplied rows with a single new spot.
`delta_bic` is the best reduced model's Bayesian information criterion
minus the full model's criterion. Positive values favor retaining the
group; they are not probabilities. Signal strength, uncertainty, separation,
identity and displacement checks also have to pass. `fit_score` and
`delta_bic` describe the group, not an individual component.

Inspect `status`: `group_too_large` skips the connected group instead of
splitting it arbitrarily. `unresolved_group` means the data did not support
all components; `ambiguous_group` means seed identities could not be kept
distinct. No failed group falls back to two apparently independent spots.
After fitting, each seed still has its own aperture and quality checks.
`joint.intensity` and the ring statistics subtract the other modeled
components. A separate `get_intensities` call on the source pixels does not.
Position uncertainties for neighbors can be correlated. Joint fitting
cannot identify a second spot that has no seed and a mismatched template
can invent structure. Compare against a single-spot control.

`template_mismatch` flags a group whose residuals strongly favor
changing the fixed template's width or aspect ratio. The check
projects out the fitted parameters and requires both a first-order width
change above 10% and a residual component above five noise scales. It
uses the residual noise or a larger supplied `noise_sigma`. This is a
conservative guard, not a significance test or an automatic rescaling.
Check the template size and centering against an isolated reflection.
Other shape errors or weak signals can still evade this check.

### Read the measurements

All lengths below are in detector pixels. A single radius or a radius
per seed is accepted. The measurements describe the **original seed
disk**, even after recentering. The background ring is disjoint:
`r < distance <= r + max(2, r/2)`. Both regions stop at detector edges.
At least eight finite ring pixels are required. A nonfinite disk pixel
invalidates the row.

- `background` is the ring median; `intensity` sums the signed disk
  excess above that median. In contrast, `data.get_intensities(r=5,
  centers=spots)` integrates a new disk at the **refined** position
  without subtracting a background by default.
- `snr = (disk_mean - ring_mean) / (noise_sigma * sqrt(1/n + 1/m))`,
  for `n` disk pixels and `m` finite ring pixels. The means account
  for sparse bright events in both regions. A positive median-subtracted
  sum need not mean the disk is brighter than the ring. `noise_sigma`
  is the sample SD of the ring or a supplied positive per-pixel SD in
  intensity units. A constant ring gives unknown noise, not infinite SNR.
- `prominence` is the brightest pixel minus the background. `width_px`
  is the per-axis RMS spread of positive excess around its centroid, not
  a fitted Gaussian width. `support_pixels` counts the 8-connected
  half-prominence region around the brightest disk pixel. `bright_regions`
  counts separate islands at that level. Multiple islands merit inspection.
- `displacement_px` is the signed `(Ky, Kx)` shift. `fit_score` for
  Gaussian-background, disk-edge and template fits is one minus the ratio of
  residual sums of squares for the spot-plus-plane versus plane alone
  in the final window. A high score is not proof of the correct identity.

The default coordinate-only calls keep the fast raw estimator and masked
zero placeholders. Requesting details, quality controls or a new estimator
also checks the ring and requires positive net signal and disk-to-ring
contrast. No universal SNR or shape cutoff is imposed. `valid_mask` marks
successful rows after the requested checks; it is not a probability.
`processed_mask` separates skipped patterns from evaluated empty tables.
`status` preserves why a row was not used:

| Status | Action |
|---|---|
| `masked`, `synthetic` | Not a measurement. Check scan masks and symmetry settings. |
| `invalid_seed`, `outside`, `empty_aperture` | Check absolute coordinates, detector shape and radius. |
| `nonfinite`, `insufficient_ring` | Inspect missing pixels and background coverage. |
| `flat`, `no_signal`, `low_snr`, `noise_unknown` | Check disk and ring, including contamination, before changing thresholds. |
| `low_support`, `poor_fit` | Inspect detector spikes, split spots and model mismatch. |
| `unresolved_edge` | Check disk size, blur and radius limits. Try a compact peak model if the rim is not resolved. |
| `clipped_edge` | The fitted disk extends past the detector. A larger fitting window cannot recover missing data. |
| `weak_edge` | Too little of the circumference is inside the window, or the data do not sufficiently support a bright disk over the background. |
| `noncircular_edge` | A large directional change in radius would better explain the measured rim. Check for missing sectors, neighbors or detector distortion. |
| `coincident` | Two accepted centers converged within 0.001 px. Neither is counted. Check seed identities and total-shift limits. |
| `shift_limit`, `fit_boundary`, `too_few_pixels` | Revisit the seed, window size and neighboring spots. |
| `fit_failed`, `singular_fit`, `imprecise` | The local fit failed or a coordinate SE reached the aperture radius. Inspect the pixels rather than filling the gap with the seed. |

### Compare center estimators

Two methods can both report a strong signal and still place the same
reflection at different coordinates. Inspect one spot, then check how
often each method returns a usable measurement. The comparison does not
detect new peaks or choose a winner.

```python
import numpy as np
from fourdenoise import HyperData

data = HyperData("mini_dataset_binned.npy")
strip = data.get_dp(y=(2, 11), x=6, selection_units="pixels")
seeds = strip.get_peaks(radius=3, min_distance=7, trench_width=2,
                        threshold_abs=None, threshold_rel=0.1, r_range=(10, 61))
sample = HyperData(data.array[3:10:2, 1:12:2])
comparison = sample.compare_localization(
    r=5, ref_coords=seeds, iterations=2,
    methods=["CoM", "background_com", "gaussian_background", "disk_edge"],
)
comparison.plot_spot(sample, peak=13, index=(1, 4), power=0.5)
comparison.show(baseline="gaussian_background")
for name, row in comparison.summary(baseline="gaussian_background").items():
    print(name, row["accepted"], row["attempted"], row["paired"],
          row["median_distance_px"])
```

- **Coverage** is accepted / attempted, not a probability of correctness.
  Masked positions and synthetic rows are not trials. Failed fits stay in
  the denominator. A pattern without candidate rows has no fraction.
- **Separation** is the Euclidean distance in detector pixels between
  corresponding accepted centers. The baseline defaults to the first
  method. Its zero distance to itself is not evidence of accuracy. The
  summary pools individual reflections; the plot takes a median within
  each pattern. No shared fits gives NaN, not zero.
- **Common rows**: use `common_only=True` in `show`, `summary` or
  `distance_px` to restrict distances to the same intersection for every
  method. The original coverage stays visible. Inspect the all-method
  count: an unusually selective model can shrink everyone's sample.

For a sloping background, compare raw CoM with `background_com` and
`gaussian_background`. A uniform positive offset can pull raw CoM back
toward the aperture center, making a true shift appear too small. Try
adding a constant to the same floating-point images without clipping:
a background-corrected centroid should not move on well-supported spots.
This tests offset sensitivity, not detector calibration. Inspect the
plane and width assumptions for
compact peaks. For a resolved circular edge with an uneven interior,
also try `disk_edge`; its radius must be smaller than the search window.
For reproducible shapes, add `"template"` to the method list and pass a
**centered, odd-sized** 2D patch as `template=patch`. Build the patch on
a separate representative region when validating performance. A shifted
template origin biases the reported centers. A convergence semiangle by
itself does not specify how well a disk is sampled.

**Vary the window before increasing the pass count.** On a handful of
isolated reflections, repeat the comparison using the same seeds with
a wider `r`. Include enough background beyond the rim even after the
expected shift, but stay clear of other reflections and detector edges.
Compare the recovered displacement at one and two passes. If it changes
sign relative to the known shift or the center moves back and forth,
more passes need not solve the problem. Even an accepted Gaussian fit
can track a broad disk poorly. Check a template or the disk boundary
and repeat the test after shifting the image by a known amount.

The [ripple DEMO](../getting-started/quickstart.md) shows how to make an
empirical template from the reference strip: center isolated patches at
subpixel coordinates, subtract the outer background, normalize their
positive contrast, then take the median. Inspect the patch before reuse.
Combining different spot shapes can give an unrepresentative template.
For example, a template built from a direct beam need not represent
an internally textured diffracted disk.

When comparing shells, choose rows by the **radius of the original seed**
from the beam, not by a new radius after refinement. Use the same indices
for every method and for the reference. Weak outer reflections can
contribute large errors even with a long lever arm. Compare the inner
reflections, a single well-resolved shell, and the entire set. Report
the number of retained scan positions alongside the maps. The order of
the detections is not necessarily their order in radius.

Indexing by name returns a full `PeakMeasurements` object, so the same
data can be passed to `get_strains` or inspected without refitting.
To compare **relative** strain on indexed rows, choose the same
reference mask for every fit. For example, on the sample above:

```python
region = np.zeros(sample.real_shape, dtype=bool)
region[:, 2] = True  # example only; choose a physical reference for your scan
fits = {}
for name in comparison.methods:
    shared = comparison.common_centers(name)
    reference = sample.get_strain_reference(shared, mask=region)
    fits[name] = sample.get_strains(
        shared, ref_centers=reference, match_peaks="ordered",
        center=(63.5, 63.5), min_peak_pairs=4, uncertainty="jackknife",
        progress=False,
    )
keep = np.logical_and.reduce([fit.valid_mask for fit in fits.values()])
print("Comparable positions:", keep.sum(), "/", keep.size)

# An inspection layer, not a second rejection rule.
fit = fits["gaussian_background"]
incomplete = keep & (fit.match_counts < len(seeds))
undefined = keep & (fit.uncertainty_status != "success")
change_pp = np.where(keep & ~undefined, 100 * fit.max_strain_change, np.nan)
print("Missing expected IDs:", incomplete.sum(), "Undefined deletions:", undefined.sum())
print("Above 0.5 percentage points:", np.count_nonzero(change_pp > 0.5))
```

This keeps an estimator's own zero while holding the region fixed. Supply
one shared numerical `ref_centers` table instead to study systematic
offsets against an independent reference. When comparing rotation near
the branch cut, wrap the angular difference before converting to degrees.
Use the same output frame, origin, weights and QC thresholds. A small
difference on a sparse intersection is not enough: also check results
with each method's own accepted observations. Use simulated truth or
known incremental distortions to estimate recovery error. A digital warp
tests tracking, not changes in diffraction intensities caused by tilt.

**Separate three questions.** Do methods agree on the same spots?
Would dropping one spot move the result? Can the fit recover a known
change? These are different checks. In the example the jackknife
repeats the fit after deleting each contributing reflection in turn.
`max_strain_change` is the largest absolute change among the three strain
components, as a fraction. The 0.5 percentage point cutoff is illustrative,
not a calibrated error bar. A sensitive position can be scientifically
important. Map the flag alongside the measurement instead of replacing
the strain with zero. Count missing IDs only where the same reflections
are physically expected. Here the all-method intersection can itself
cause missing rows; repeat the check with individual estimators.
For example, in one run on the supplied mini dataset all 24 positions
had a fit, but none retained the full set of 18 seeds in the four-way
intersection. Requiring a complete set would hide every position.

**Check selection before interpreting a difference.** Compare windows on
the same scan positions. Report how many survive in each region, especially
if a signal cut can remove more dark sites than bright ones. Repeat a fit
using different reflection shells with the same spatial reference. A
longer vector constrains the fit strongly, but a faint or unresolved spot
can bias it. If shells disagree, report the spread before pooling them.

**Test the actual workflow.** To validate a before/after measurement, fit
both states independently to the same reference with `return_transform=True`.
For detector-frame linear maps acting on column vectors, the incremental
transform is `F_after @ np.linalg.inv(F_before)` on valid, nonsingular
fits, not the difference between the two matrices. Use the linear parts
from `result.diagnostics["transforms"]`. Check how often the accepted IDs
change. Then refit each pair on the intersection of its accepted IDs.
This is not the same test as fitting the after pattern directly to the
before pattern. The latter excludes lost spots by construction and can
miss errors caused by changes in which reflections contribute.

**Check opposite reflections together.** First compare two methods on
their own accepted rows, then repeat on the same reflection IDs for both
the reference and the measurement. Restrict the comparison to scan
positions valid in both runs. If the difference shrinks, inspect which
rows one method lost. In particular, a weak pair far from the origin may
carry much of the information about one direction. Refit without that
pair as a sensitivity check, not as a reason to drop it automatically.
When both members are visible, half their separation vector cancels a
common shift. A small residual, high SNR, or small reported center error
alone cannot rule out two unresolved spots. Inspect the original pixels.

**Check for motion of the entire pattern.** A fixed center can work when
the diffraction origin is stable or the scan has been aligned. If the
beam wanders, a missing or weak reflection can make an overall shift look
like strain. On the same indexed rows, compare the default with
`fit_translation=True` in `get_strains`. This fits a common displacement
in addition to the linear transform; it does not resample the images.
Check that surviving reflections cover both directions, and use more
than the minimum three non-collinear points for that fit. As a control,
translate a pattern without deforming it: the relative strain should
stay near zero. Do not report a change of detector origin as a rotation
between real and reciprocal space.

For independent detections, pass a pixel-space `PeakScanResult` directly.
Ragged rows stay aligned **within** each pattern. Do not average a row
across positions or use ordered matching across independently detected
patterns. For an indexed example with known truth see
[Tutorial 6](../tutorials/strain-mapping-and-rq-calibration.md).

#### Process a large scan

The in-memory result contains multiple diagnostic arrays per seed per
method. Unlike a detector stack, it does not retain the original pixels.
For a shared measured seed list, consume one block at a time:

```python
with HyperData.open("mini_dataset_binned.npy") as source:
    accepted = np.zeros(source.scan_shape, dtype=int)
    for selection, part in source.iter_localization(
        r=5, ref_coords=seeds, methods=["CoM", "background_com"],
        chunk_shape=(4, 8), working_memory_mb=32,
    ):
        accepted[selection] = part.common_mask.sum(axis=-1)
```

The budget applies to input blocks, not the Python process, file-backed
pages cached by the operating system or results you accumulate.
With a scan-shaped `real_mask`, blocks containing no selected positions
still yield their original slices and masked rows without reading detector
pixels. A partially selected block reads the whole block. For a sparse
mask, try smaller blocks before adding workers. For varying seed lists,
slice them alongside
`source.iter_chunks()`. Do not compute a different zero-strain reference
in every block. Use a single reference table for the entire field, or
use a separate first pass over a chosen region.

`workers=1` is serial. For longer fits compare timings with
`workers=2` on representative blocks. Worker startup, imports and copying
can outweigh any savings on small inputs. In a script protect the entry
point with `if __name__ == "__main__":`. A parallel `iter_localization`
iterator shares one worker pool across its blocks. Exhaust the iterator
or call its `close()` method if stopping early. Do not combine it with
an outer process pool.

### Carry reliability into strain

For the shared, ordered list above, keep the same reference while varying
the screen. Use a scientifically justified reference for quantitative
work: the example mean-pattern seeds are integer positions, not a certified
unstrained lattice. Prefer `match_peaks="auto"` for independently ordered
detections. See [Tutorial 6](../tutorials/strain-mapping-and-rq-calibration.md)
for the comparison on synthetic images with known strain.

Inspect close pairs directly. Two overlapping spots can look like one
excellent fit with a small standard error but a biased center. A single
bright region, a high fit score or a small residual cannot rule out an
unresolved doublet. The coincidence guard only catches duplicate fitted
positions, not this broader failure mode.

```python
options = dict(
    centers=spots, ref_centers=reference_peaks, match_peaks="ordered",
    min_snr=5, return_transform=True, progress=False,
)
equal = data.get_strains(**options)
fit = data.get_strains(**options, weighting="inverse_variance", uncertainty="jackknife")
details = fit.diagnostics["matching_information"][ij]
if details is not None:
    print(details["measurement_status"])
    print("Excluded before matching:", details["measurement_rejected_indices"])
    print("Used in fit:", details.get("inlier_measured_indices", []))
```

Apply `min_snr`, `min_support` and, for the two fitted models,
`min_fit_score` at either stage. Screening in `get_strains` lets you
compare cutoffs without repeating localization; screening at refinement
can avoid expensive fits but cannot subsequently recover rejected rows.
Start with blank regions and known bright spots. A value of 5 is an
example, not a calibrated significance level. A hot pixel can have high
SNR: try `min_support=2` **only** if real spots span several pixels.

Default fitting gives equal weight to retained pairs. `weighting="intensity"`
uses positive net intensity. `weighting="inverse_variance"` uses one
weight per peak, `2 / (se_Ky**2 + se_Kx**2)`. Unavailable weights exclude
the row. Neither option combines with an explicit `intensity_array`.
Peak weights apply to measured positions, not to reference estimation.
This example uses fixed reference coordinates. Compare retained counts
and positions as well as map values.
Weighted and unweighted residuals use different objectives.

To keep a very bright or very precise row from dominating, try
`weight_cap=3` alongside `weighting` or `intensity_array`. The final weight
is at most three times the median positive weight of the **retained** pairs.
This example cap is not a rejection threshold. With a cap or predictive
screening, nonfinite and nonpositive weights are excluded before matching.
Inspect `details["fit_weights"]` in the order of `inlier_measured_indices`.

`center_se_px` estimates random position uncertainty **conditional on**
the fitted spot and window. The corrected centroid uses first-order
propagation of independent, equal-variance noise including the common
ring-median error. The two fitted models use the larger per-axis estimate
from the local noise and the fitted Jacobian or leverage-corrected
residuals (HC3). These are approximations, not detector calibration.
Correlated pixels, beam damage, truncation, overlap, background gradients
and a wrong model can all introduce bias. Raw CoM and the older Gaussian
models deliberately do not provide precision weights. The strain jackknife
answers a different question: how much does the fitted strain change
when one retained pair is omitted?

## Inspect a Scan of Detections

For a scan that fits in memory, request one result object instead of
nested lists. The following example uses an in-memory `HyperData` named
`data`. Choose the detector radii and threshold for your own patterns.

```python
peaks = data.get_peaks(
    radius=3, min_distance=6, return_scan=True, intensity_radius=3,
)
maps = peaks.diagnostics()
maps.show()  # Equivalent to peaks.plot_diagnostics(), without computing twice.
peaks.plot_examples(n=6, data=data, power=0.35)
```

| Field | Interpretation |
| --- | --- |
| `observed_counts` | Measured spots only. Zero means searched, none measured. A skipped position is NaN. |
| `median_score` | Median finite response at measured spots. Not a probability. |
| `total_intensity` | Sum of raw measured windows, or `None` without `intensity_radius`. Overlap can count a pixel twice. |
| `repair_fraction` | Fraction of returned rows generated by symmetry. Undefined for no returned peaks. |
| `status` | `skipped`, `empty`, `repaired_only` or `measured`. A measurement may coexist with repairs. |

Crosses represent generated coordinates; open circles represent detections.
To inspect specific patterns, pass `indices=[(0, 0), (1, 2)]` for a 4D scan
or `indices=[0, 2]` for a stack. Without `data`, the plot shows spots alone.
The peak object does not duplicate the diffraction tensor. Use the same
data, with the same processing and geometry, to draw the underlying patterns.
For lists of individual `PeakDetectionResult` objects use
`return_details=True` **instead** of `return_scan=True`.

### Check dim and bright patterns separately

`threshold_rel` is relative to the largest **template response in each
pattern**. In dim regions that maximum can itself be noise. A higher count
there need not mean stronger diffraction. Compare overlays at a few dim and
bright positions using the same display limits. Then repeat the detection
with a `threshold_abs` chosen from the response scores on a known background
region. With both limits set, the stricter one applies. Check that the floor
removes spurious detections without erasing real weak spots. It is in template
response units, not a raw detector count, and should be reconsidered after
changing the template, gain, or preprocessing.

## Peak Extraction From Disk-Backed Sources

`DiffractionSource.get_peaks()` uses the same detector as in-memory peak
finding, with bounded input blocks and one reused detector/template:

```python
with HyperData.open("experiment.h5") as source:
    peaks = source.get_peaks(
        radius=3, min_distance=7, threshold_rel=0.1, r_range=(10, 61),
        intensity_radius=3, coords_units="pixels",
        working_memory_mb=64, progress=True,
    )

counts = peaks.observed_peak_counts        # (Ry, Rx), excluding repaired peaks
positions = peaks.coords[0, 0]             # (n_peaks, 2), ordered (Ky, Kx)
intensities = peaks.intensities[0, 0]       # raw circular-window sums
```

The result is a `PeakScanResult`, not a diffraction tensor or RealSpace image.
Its ragged **object arrays** share the original scan shape: `(Ry, Rx)` for 4D
or `(N,)` for a 3D stack. `coords`, `scores`, `synthetic_mask`, `orbit_ids` and
optional `intensities` align row-by-row in each pattern. `processed_mask`
distinguishes masked-out positions from evaluated patterns containing no
peaks. Use `real_mask` for a Boolean 4D scan selection; fully masked read
blocks are skipped, while unselected patterns inside mixed blocks are never
evaluated. Returned arrays/metadata survive source closure independently.

Detection radii, separation, radial ranges, centers and integration radii
remain **pixels**. `coords_units` affects only output: `"pixels"` is the
default; `"auto"` uses reciprocal calibration when available; `"calibrated"`
requires it. Calibrated coordinates are y-up/x-right relative to the geometric
detector midpoint, consistent with diffraction display. The search center
uses current beam metadata (or an explicit pixel override), but does not
change that coordinate origin. The result records both settings and source
scan/detector calibration. Pixel results can be passed as reference positions
for subsequent center refinement; streamed detection itself does not refine
coordinates, align images, normalize intensities or estimate background.

`scores` are template-correlation responses, **not integrated intensities**.
`intensity_radius` requests raw sums in circular windows, accumulated in
float64 and clipped to the detector edges. Supply background-subtracted
patterns beforehand when that is scientifically appropriate. Counts above
float64's exact-integer range can lose precision. Symmetry repair adds
coordinates, not observations: generated peaks have True `synthetic_mask`
and NaN scores/intensities. `peak_counts` includes repaired rows;
`observed_peak_counts` excludes them. Neither count is a crystalline fraction.

### Incremental Peak Files

For large peak collections, write directly to a distinct peak file:

```python
from fourdenoise import PeakDiagnostics, PeakScanResult

with HyperData.open("experiment.dm4") as source:
    peak_path = source.get_peaks(
        radius=3, min_distance=7, intensity_radius=3,
        destination="peaks.h5", working_memory_mb=64,
    )

# Scan maps only: no diffraction data or coordinate arrays needed.
maps = PeakDiagnostics.load(peak_path, working_memory_mb=64)
maps.show()
observed = maps.observed_counts
print(maps.metadata["detector_options"])
for step in maps.metadata.get("source_history", []):
    print(step["operation"], step["output_shape"])

# Optional: materialize all per-peak arrays only if needed.
peaks = PeakScanResult.load(peak_path, max_memory_mb=256)
```

Peak files use append-only numeric `/coords`, `/scores`, `/synthetic_mask`,
`/orbit_ids` and optional `/intensities` tables, plus scan-shaped `/starts`,
`/counts` and `/processed_mask`. They do not use pickle or variable-length
object datasets. For a selected scan index, use h5py to read its start/count
and only the corresponding numeric table slices. Metadata includes coordinate
convention, detection/integration settings, resolved search center and the
source calibration/acquisition record. These files are not HyperData saves:
use `PeakDiagnostics.load` for maps or `PeakScanResult.load` for individual
peaks, not `HyperData(path)`. The maps-only reader checks the file layout
and the scan index. It reads the score, repair and optional intensity
columns in blocks, **not** coordinate values or orbit IDs. Its working
budget must fit the scan index and the largest single pattern's peak rows.
The returned maps, HDF5 caches, metadata and allocator overhead are extra.
New files retain the input dataset's `source_history` separately from the
peak detector settings. Older files without it still load. The maps-only
reader retains the real calibration and settings, not the complete acquisition record.

File mode returns a path and never allocates the full ragged collection. The
source remains open and unmodified. Atomic publication is default: failures
remove the temporary sibling and preserve an existing destination. Replacement
requires `overwrite=True`; `atomic=False` explicitly permits partial output.
Use `.h5`/`.hdf5`/`.hdf`; no suffix appends `.peaks.h5`.

The temporary `working_memory_mb` budget defaults to 256 MiB and reserves one
Rosetta reader chunk plus conservative FFT/template/candidate/symmetry
workspace and two raw read/copy buffers. Too-small budgets fail before pixel
reads. `chunk_size` further limits patterns per read; for transposed storage
the reader can follow a scan column instead of a row. Metadata, existing
caches, allocator overhead and retained results
are outside the estimate, which is not a process-RAM limit. Symmetry can need
larger budgets. Without file mode, result memory grows with scan size and peak
count. `PeakScanResult.load` explicitly materializes the full peak collection;
its cap excludes metadata and Python/NumPy object-header overhead.

To read one entry without materializing the complete peak collection:

```python
import h5py

scan_index = (0, 0)  # use (i,) for a 3D stack
with h5py.File(peak_path, "r") as file:
    processed = bool(file["processed_mask"][scan_index])
    start = int(file["starts"][scan_index])
    count = int(file["counts"][scan_index])
    positions = file["coords"][start:start + count]
    synthetic = file["synthetic_mask"][start:start + count]
    measured_positions = positions[~synthetic]
```

The slices own their returned values after the file closes. This is a
low-level read of a known peak schema, not a dedicated lazy peak-file object.
Use `PeakScanResult.load` for schema validation and whole-collection access.
For a `PeakScanResult` from memory, inspect `processed_mask` before interpreting
a zero in `observed_peak_counts`. Repair-generated rows must not be counted
as measured peaks or passed as measured intensity observations.

## Strain Results

`HyperData.get_strains(centers=measured, ref_centers=reference)` returns a
`StrainResult` with named maps and fit diagnostics. Pass dense arrays,
nested lists or scan-shaped object arrays such as `peaks.coords` and
`peaks.intensities` from the earlier example. A global reference has shape
`(n_ref, 2)`. A local reference has the same scan shape as the measured
sets; each pair may have different numbers of peaks. Use the same units
for both sets. Filter any synthetic peaks from the coordinates and weights
with the same row mask before calling this method.

An explicit reference is the safest choice. If omitted, the code requires
dense measurements in corresponding peak order. It averages the brightest
5% of positions by annular intensity (including ties), intersected with
the scan mask. That is a heuristic, not an unstrained reference. Supply
both `r_inner` and `r_outer` in pixels to change the selection annulus.

```python
result = data.get_strains(centers=measured, ref_centers=reference)
result.as_real_space("exx").show()
result.as_real_space("relative_fit_rmse").show()
valid = result.valid_mask
```

`exx`, `eyy`, and `exy` are dimensionless. `erot` is in radians.

**Tensor directions are separate from map positions.** Peak coordinates have
order `(Ky, Kx)`. The default `output_frame="reciprocal"`, at `ang=0`, assigns
`exx` to detector Kx and `eyy` to detector Ky. A `(Ry, Rx)` map's location in
the scan does not make those tensor directions scan-aligned.

To report strain along real-space directions, establish the real-to-detector
orientation and store it on the dataset. You can use `compare_rq(...).apply()`
after adjusting the interactive comparison, or set a known calibration:

```python
data.set_rq_calibration(rotation_deg=verified_angle, mirror_axis=None)
result = data.get_strains(
    centers=measured,
    ref_centers=reference,
    output_frame="real",
)
result.as_real_space("exx").show()
print(result.output_frame)
print(result.rq_calibration)
```

`verified_angle` must describe the counterclockwise real-to-detector rotation
in Cartesian image axes (x right, y up). Set `mirror_axis="x"` or `"y"` when
the real frame is reflected about that axis before rotation. Recorded
acquisition scan rotation alone does not establish this relationship.

`output_frame="real"` reads the stored calibration and uses its full rotation
and reflection matrix. `exx` and `eyy` then follow real-space x and y, and
`exy` is the Cartesian off-diagonal component of `I - U`, where `U` is the
polar stretch. `erot` is positive counterclockwise. Pixel peaks have downward
positive rows, while calibrated peaks have upward positive Ky; both are
converted to the same Cartesian reporting frame. Reflections can reverse the
rotation sign relative to detector-frame output. Map locations, match counts,
and fit errors are retained. Real output requires stored `rq_calibration`.

For a manual detector-basis correction, use
`get_strains(..., ang=angle_degrees, output_frame="reciprocal")`. For example,
`ang=90` exchanges the normal components and reverses the shear sign without
moving map pixels. A nonzero `ang` cannot be combined with `output_frame="real"`.
With a rotation-only calibration, real output is equivalent to the
corresponding manual angle. Use the stored calibration for reflections.

**Migrating calibrated peaks:** changing `peak_units` without changing
the physical positions should not change strain or rotation. Previously
the default detector-frame calculation treated upward-positive Ky as
downward-positive pixel rows. This reversed `exy` and `erot` for calibrated
inputs at `ang=0` and affected manual basis rotations. Rerun such maps and
remove any compensating sign flips. Pixel inputs and real-frame output
do not need a sign correction. Scale `match_radius`, the supplied center
and translation guesses to match the peak coordinate units.

`result.output_basis_matrix` maps centered input `(Ky, Kx)` vectors to the
reporting coordinates. `result.rq_calibration` records the calibration used
for real output; `result.basis_angle_deg` records only the manual `ang` and
is zero for real output. Fitted transforms and translations in `diagnostics`
remain in the supplied peak-coordinate frame. `as_real_space()` displays
the already-selected components without applying another basis conversion.

`fit_rmse` measures residual peak-position error in the supplied peak
coordinate units; `relative_fit_rmse` divides that error by the RMS
reference-peak radius. Neither number is a confidence probability. Check
`match_counts`, `outlier_counts`, and `valid_mask` as well, especially
when only a few peaks are fitted. A 2D map inherits scan calibration from
the source 4D data when its shape matches that scan.

Existing four-value unpacking and numeric indexing still work. With
`return_transform=True`, transform and peak-rejection diagnostics are
available in `result.diagnostics` and as `result[4]`.

## Local Peak Pairing and Failure Diagnostics

The default matcher uses one-to-one candidates within a neighborhood of each
reference peak, not centroids of differently populated peak sets. Extra,
missing, or distant peaks can remain unmatched. `match_radius` uses the same
units as the supplied peaks; None selects 45% of the median nearest-reference
peak spacing. For a large misorientation, supply an initial guess:

```python
result = data.get_strains(
    centers=measured, ref_centers=reference, center=beam_center,
    initial_rotation=rotation_angles, match_radius=0.15,
    peak_units="calibrated", return_transform=True,
)
```

Angles are Cartesian counterclockwise degrees, either scalar or scan-shaped.
`initial_transform` instead accepts global/scan-shaped (2, 2) matrices in
the input `(Ky, Kx)` order. Guesses guide matching only: the full fitted transform
and its rotation are retained, not just a residual rotation. Stored current
beam centers take precedence over historical pre-alignment mean-fit centers.

`fit_translation=True` enables translation consensus that does not assume
equal peak counts. An explicit `initial_translation` may be supplied in peak
units. `ambiguity_ratio` optionally rejects close competing alternatives;
smaller values are stricter. The reported pair-confidence margin is geometric,
not a calibrated probability. Intensity weights remain attached to original
measured-peak indices through cleaning, filtering and assignment.

Inspect `result.fit_status` for masked locations, insufficient peaks/matches,
no candidates, ambiguity rejection, ill-conditioned fits, or success.
`condition_numbers` reports fitted design conditioning when available.
With `return_transform=True`, `diagnostics['matching_information'][index]`
contains original matched/unmatched indices, candidate counts, pair distances,
confidence margins and the initial transform/translation actually used.
Failed fits remain NaN; they are not silently converted to zero strain.

A negative determinant reports `reflected_transform`, not a 180-degree
rotation. Check for a swapped axis or mirrored reference before fitting.
This differs from a verified mirror in an R/Q calibration: the latter
changes the reporting basis, not the physical deformation.

Use `match_peaks="ordered"` only for known correspondences. Explicit
`"hungarian"` allows unrestricted assignment when no gate is specified; it
can force unrelated peaks into pairs and is not the recommended default.

## Iterative Pairing and Plots

The default `match_peaks="auto"` assigns candidates once. Try iterative
matching if several plausible neighbors compete, or an initial elastic
distortion moves a reference peak outside its search neighborhood:

```python
import numpy as np

result = data.get_strains(
    centers=measured, ref_centers=reference, peak_units="pixels",
    match_peaks="iterative", matching_iterations=5,
    match_radius=3.0, reject_peak_outliers=True, return_transform=True,
)
result.plot_diagnostics()
if result.valid_mask.any():
    # Inspect the valid position with the largest residual, not just a good fit.
    index = np.unravel_index(
        np.argmax(np.where(result.valid_mask, result.fit_rmse, -np.inf)),
        result.valid_mask.shape,
    )
    index = index if len(index) == 2 else index[0]
    result.plot_matches(index)
    info = result.diagnostics["matching_information"][index]
    print(info["stop_reason"], info["selected_iteration"], info["history"])
```

Choose `match_radius` for your detector scale; 3 pixels is an example.
Each pass predicts candidates from the current transform, assigns at most
one measured peak per reference, and refits the **full** reference-to-measured
transform. The gate stays fixed. A repeated assignment, failed fit or the
pass limit stops the process. The best valid pass balances retained pairs
against their residuals relative to the gate; it may not be the last pass.
The limit includes the initial fit. `matching_steps` counts completed fits.

Read the residual map alongside the pair counts, number of rejected pairs,
conditioning, pass counts and fit status. Low RMSE with poorly distributed
peaks can still be unreliable. `plot_diagnostics()` needs only compact maps.
`plot_matches` requires `return_transform=True`, which stores extra per-peak
arrays; it does not rerun the fit. It overlays measured circles and fitted
crosses with equal scales on both axes. Residual segments expose mispairings.
Use `(Ry, Rx)` for scans or an integer for stacks. R/Q changes the reported
strain basis, not the points in this detector-coordinate view.

## Choose and Challenge the Reference

A reference determines what **zero** means; R/Q calibration determines
**which directions** the components describe. Neither solves the other.
Start with reflections indexed consistently across positions. In the
following example the same detector seeds are refined throughout the
scan. Do not average lists returned by separate peak searches in detection
order. Leave missing reflections as NaN pairs in their original rows.

### Reproduce a reference shift

This standalone example uses the bundled mini scan from the repository root.
Leave the output in detector coordinates. The DEMO uses an empirical manual
90-degree reporting basis, so its `exx` corresponds to the `eyy` below.
That equality is a change of basis, not an independent R/Q measurement.

```python
import numpy as np
from fourdenoise import HyperData

data = HyperData("mini_dataset_binned.npy")
stripe = data.get_dp(y=(2, 11), x=6, selection_units="pixels")
seeds = stripe.get_peaks(
    radius=3, min_distance=7, trench_width=2,
    threshold_abs=None, threshold_rel=0.1, r_range=(10, 61),
)
centers = data.get_centers(5, seeds, method="CoM", progress=False)
ry, rx = np.indices(data.scan_shape)
regions = [(ry >= 2) & (ry < 11) & (rx == col) for col in (6, 5, 7)]

reference = data.get_strain_reference(centers, mask=regions[0], method="mean")
reference.show()
print(reference.counts, reference.center_se)
relative = data.get_strains(centers, ref_centers=reference, progress=False)
relative.show("eyy", vmin=-0.04, vmax=0.04)

study = data.reference_sensitivity(centers, regions, progress=False)
change = study.compare("eyy")
print("Offset (percentage points):", 100 * change["offset"])
print("Spatial RMS (percentage points):", 100 * change["spatial_rms"])
print("Sign changes:", change["sign_change_count"])
study.show("eyy", candidate=2)
study.show("eyy", candidate="all", zero_tolerance=0.001)
```

With the bundled data, changing column 6 to 7 shifts mean detector
`eyy` by about **+1.086 percentage points**. The RMS difference after
subtracting that offset is only **0.011 percentage points**, yet 66 of
195 positions reverse sign. The experiment says the selected baseline
matters. It does not establish which strip is undeformed.

The first mask is the baseline. The comparison uses only positions
with valid fits in every run; inspect `study.common_mask` and each
result's `match_counts`. The top strain maps use the same scale. The
difference panels have separate scales. For `erot`, angular differences
wrap at the branch cut. Pass `zero_tolerance=0.001` to both `compare`
and `show` to require both strain magnitudes to exceed 0.1% before
counting a reversal. This is not a significance test.

Use `candidate="all"` to look beyond the first region. For example,
two alternatives can predict compression and tension where the baseline
is nearly zero. The map `change["span"]` measures the largest minus the
smallest estimate at each position (the shortest covering arc for
rotation). `change["sign_disagreement"]` flags **any** pair of opposing
signs and `change["sign_disagreement_count"]` counts affected positions
once each. These summaries do not depend on which region comes first.
Pass the same `zero_tolerance` to `compare` and `show` when comparing counts.

### Build a defensible baseline

Use `mask` to define the reference and `real_mask` in `get_strains` to
define the output. They need not overlap. Any earlier measurement mask
must have included the reference **and** the positions to fit. An omitted
reference mask selects all processed positions. Explicit regions do not
use the automatic annular brightness heuristic.

| Estimator | What it answers | Limitation |
|---|---|---|
| `mean` | Where is the average position of each indexed reflection? | A displaced spot can move the estimate. |
| `median` | What is the middle coordinate separately along Ky and Kx? | Not rotation invariant; follows a wrong majority. |
| `robust_mean` | How does limiting the influence of distant observations change the mean? | The radial Huber fit is not phase identification. |
| `weighted_mean` | What is the mean with unequal localization precision? | A biased spot can still be precise. Use reliable errors or explicit weights. |

Supply `min_observations` to require repeated measurements per row.
`counts` counts observations passing selection, before that minimum.
`valid_mask` flags usable reference rows. The reference stores
`indices` and `observations` for the processed selection, not images.
`contributing_mask` marks scan positions actually contributing to at least
one retained reference row. `spread` describes observed coordinate variation;
`center_se` is sensitivity of the center to sampling those positions.
A lone observation gives neither. Means use a delete-one estimate;
medians and robust means use 256 resamples per reflection. Spatially
correlated observations may give overoptimistic estimates.

Use `peak_units="calibrated"` on **both** calls for calibrated arrays.
A `PeakMeasurements` object is in detector pixels. A pixel reference
requires the same detector shape and, when available on both datasets,
matching units and sampling. On another acquisition also check detector
origin, orientation and phase before reusing any table. The software
cannot establish physical equivalence from the metadata alone.

### Propagate measurement errors

Continue from the example above. The ordinary centroid does not supply
coordinate errors. Here a background-corrected centroid supplies
conditional errors using a noise estimate from its local ring. The
reference uses only accepted observations. In the example `real_mask`
can be omitted to report the entire scan.

```python
spots = data.get_centers(
    5, seeds, method="background_com", return_details=True, progress=False,
)
zero = data.get_strain_reference(
    spots, regions[0], method="robust_mean", min_snr=5, min_observations=3,
)
fit = data.get_strains(
    spots, zero, match_peaks="ordered", min_snr=5, progress=False,
    uncertainty="monte_carlo", n_samples=500, random_state=24,
)
print(fit.reference_noise, np.unique(fit.uncertainty_status, return_counts=True))
fit.show("eyy", uncertainty=True, confidence_level=0.95)
lo, hi = fit.confidence_interval("eyy", 0.95)
usable = fit.quality_mask(max_strain_se=0.005)
```

Three questions require different checks. Compare **regions** to test
reference choice. Delete individual **pairs** with `uncertainty="jackknife"`
to test fit sensitivity. For measurement precision use
`uncertainty="monte_carlo"`. The nominal transform is not changed. Gaussian
perturbations are independent per coordinate and spot; the estimates hold
the assignments, filtering, weighting, beam origin and reporting frame fixed.
Jointly fitted spots can have correlated errors not captured by their
marginal standard errors. Nonuniform background, detector distortion and
model bias may not be captured either.

For coordinate arrays, supply `center_se` in the same units as the peaks:
a scalar, a pair, one (peaks, 2) table or a dense array shaped like
`centers`. Pass it to `get_strains` even if you supplied it to
`get_strain_reference`: the reference stores only selected observations.
The simulation uses the same error model on both sides of a shared fit.
A measured localization error is not the spot width. Do not specify zero
to stand in for an unknown error.

| `reference_noise` | What changes in each Monte Carlo draw |
|---|---|
| `"auto"` | Same-scan reference object or inferred mean: shared. Explicit coordinates: fixed. Explicit `reference_se`: independent. |
| `"shared"` | Perturb measured peaks and re-estimate the region. A contributing position uses the same noise in its fit and the reference. |
| `"fixed"` | Perturb only the measured coordinates. Appropriate for an ideal model treated as exact. |
| `"independent"` | Perturb one global table independently of the measured scan, using `reference_se` or an independent object's `center_se`. Errors within this table are treated as independent. |
| `"bootstrap"` | Resample contributing positions or acquisition groups with replacement. Measurements stay fixed; only reference sampling changes. Use a reference object and omit `center_se`. |

For shared noise the reference must be built from the same indexed scan.
Each draw uses one reference for the whole field. A position compared
to itself can have exactly zero propagated error without providing any
evidence about its absolute strain. Reference bootstrap is not a second
independent error term to add in quadrature. It resamples within the
chosen region, not across alternative regions.
It needs at least two contributors per fitted reference row. If even one
draw loses a required row, the fit keeps its nominal value but reports a
missing uncertainty (`missing_reference`). Fits not using that row can
still report errors.

**Correlated positions.** The ordinary bootstrap assumes independent
positions. If you know that positions within one scan line share an error
but separate lines are independent, assign the same integer label to
each position in a line. For example, with fast scanning along Rx use
`line_ids = np.indices(data.scan_shape)[0]`. Pass
`reference_noise="bootstrap", bootstrap_groups=line_ids` to the Monte Carlo
fit. This draws **whole scan lines**, not a fixed number of points from
each line. Every selected observation keeps its weight. Label 0 is an
ordinary group; only positions contributing to the reference are used.

Each reflection needs support from at least two independent groups, and
two is not enough for a reliable interval. Use many independent groups.
If drift spans several lines, grouping by single lines still understates
uncertainty. The code cannot infer independent units or correct a systematic
shift. Grouping affects the bootstrap fit, not `reference.center_se`.

`fit.show(..., uncertainty=True)` displays the component, conditional
standard error and sign of a **pointwise normal-approximation interval**
relative to zero. Blank locations on the last panel lack a positive finite
SE. The interval uses the nominal value plus or minus the normal quantile
times the SE; it is neither a simultaneous test nor a percentile interval.
For rotations, bounds follow the branch local to the fitted angle.
`quality_mask(max_strain_se=...)` limits the largest of the three strain SEs.
Look at `uncertainty_status` as well as `valid_mask`.

When a difference matters, request `return_samples=True` and subtract
paired draws before taking a standard deviation. For example, with
`draws = fit.samples[..., 1]` use
`(draws[:, 4, 3] - draws[:, 4, 7]).std(ddof=1)` for a detector `eyy`
contrast. The last sample axis is (exx, eyy, exy, erot). Retaining samples
costs 32 bytes per draw per position, about 1 GiB at 500 draws on a
256 by 256 scan. It is off by default. Reference comparisons store one
fit per candidate; omit full transforms unless inspecting assignments.

## Check Predictive Error

A high-weight spot can pull a transform toward itself and still have a
small fitted residual. Ask instead: **where do the other pairs predict it
should be?** The following reuses `options` from
[the measurement example](#carry-reliability-into-strain). Use ordered
matching only for corresponding seeds. For unordered lists, change
`match_peaks` to `"iterative"` and check the initial rotation and radius.

```python
check = dict(options, outlier_method="predictive", uncertainty="jackknife")
audit = data.get_strains(**check)  # No rejection.
scores = audit.max_prediction_score
if np.isfinite(scores).any():
    index = np.unravel_index(np.nanargmax(scores), scores.shape)
    print(index, audit.max_prediction_error[index], scores[index], audit.peak_units)
    audit.plot_matches(index, show_prediction=True,
                       show_influence=audit.uncertainty_status[index] == "success")
```

Each prediction omits the measured/reference pair and fits the rest
**with equal weights**, including a new translation if requested. The raw
error is the distance between the omitted measurement and its prediction.
Multiplying by `sqrt(1 - leverage)` reduces the penalty for extrapolating
along a poorly supported direction. The leverage is the corresponding
diagonal of the linear fit's projection matrix. This adjustment assumes
equal independent coordinate noise; it does not account for a wrong
reference or unequal noise. Both errors use peak-coordinate units, not
percent strain, probabilities or standard deviations. The maxima need
not come from the same peak.

To **opt in** to rejection, first estimate a tolerable adjusted error on
known-good patterns with comparable sampling, spot count and geometry.
For example, the following value is an illustration in pixels only:

```python
tolerance = 0.45  # Replace with a value justified by your controls.
screened = data.get_strains(
    **check, reject_peak_outliers=True, prediction_tolerance=tolerance,
    outlier_max_iterations=2, outlier_min_peak_pairs=4,
)
report = screened.quality_mask(min_matches=4, max_prediction_score=tolerance)
print(np.unique(screened.prediction_status, return_counts=True))
```

The screen removes at most one uniquely worst pair above tolerance per
round, then recomputes all predictions. It respects the minimum pair count
or fraction, keeping at least three pairs (four with translation). A tie,
an unsolvable deletion, a minimum count or the pass limit can stop rejection
early. **A valid strain fit is not necessarily within tolerance.** Missing
predictions give NaN maxima, not zero. The final fit uses the requested
weights and its maps summarize the remaining pairs.

With iterative matching and predictive rejection enabled, a new assignment
can recover an alternative measured neighbor. A retained pair's held-out
position guides its next search only within one search radius of the fitted
prediction. Rejected or unmatched rows use the fitted transform. When all
predictions are available, the pass ranking uses adjusted prediction errors
instead of fitted residuals. Diagnostic-only prediction leaves the original
search rule intact.

For per-pair records, use `return_transform=True` and inspect
`screened.diagnostics["matching_information"][index]` on a valid fit.
The `prediction` entry contains `initial_errors`, `initial_scores` and
`initial_predictions` in matched order for the selected assignment.
`errors`, `scores` and `predictions` are final for retained pairs or from
the rejection round for removed pairs. `removed_measured_indices` and
`removed_reference_indices` give original row numbers in removal order.
The diamond in `plot_matches(show_prediction=True)` marks the largest
initial adjusted error; the jackknife ring marks influence on the final
strain. See [Tutorial 6](../tutorials/strain-mapping-and-rq-calibration.md)
for a controlled bright-spot error.

## Screen Fits and Estimate Sensitivity

Keep the numerical fit separate from the decision to display or report it.
Here is one **illustrative** rule for a 4D scan with many reference peaks:

```python
result = data.get_strains(
    centers=measured, ref_centers=reference, uncertainty="jackknife",
)
result.plot_reliability()
keep = result.quality_mask(
    min_matches=6, min_matched_fraction=0.6, max_relative_rmse=0.03,
)
if keep.any():
    result.as_real_space("exx").show(mask=keep, cmap="RdBu", symmetric=True)
```

With no criteria, `quality_mask()` returns the finite `valid_mask`.
Each additional limit is inclusive and requires a finite measurement.
The original component maps are untouched. Keep the mask and thresholds
when exporting a screened map. Check three complementary questions:

1. **How many reference spots are represented?** `matched_fraction` is
   retained pairs divided by finite reference peaks before filtering.
   A missing spot and a rejected pair can both lower this fraction.
2. **Which directions constrain the fit?** `angular_coverage` is one minus
   the largest angular gap as a fraction of a full turn. Six evenly spaced
   spots give 5/6, not 1. `directional_balance` is one minus the length
   of the average unit vector at twice each angle. Opposite spots describe
   one axis: an opposing pair alone has zero balance. Both metrics omit the
   origin and noncontributing rows. Neither replaces the condition number.
3. **Does one pair dominate?** With `uncertainty="jackknife"` the fit is
   repeated once per contributing pair, dropping that pair and holding
   matching and weights fixed. `max_strain_change` is the largest absolute
   single-deletion change in exx, eyy or exy. The standard-error maps
   `exx_se`, `eyy_se` and `exy_se` are dimensionless; `erot_se` is in radians.
   `max_strain_se` tests the largest of the three strain standard errors;
   `max_rotation_se` tests the rotation separately.

The jackknife calculation is off by default. Small fits use batched
singular value decompositions. Larger well-conditioned fits reuse a single
decomposition with rank-one deletion updates. Borderline fits fall back to
individual solves, including your condition-number limit.
You need at least three contributing pairs without a fitted translation,
or four with translation, and every deletion must remain solvable.
Check `uncertainty_status`: an unavailable estimate is NaN,
not zero. With `return_transform=True` the per-pair changes are saved as
`leave_one_out_changes` inside each successful fit's matching information.
A green ring in `result.plot_matches(index, show_influence=True)` marks
the measured peak responsible for the largest change in a strain component.
The legend lists the zero-based measured and reference rows and the signed
change. This requires a complete jackknife and `return_transform=True`.
A small error describes stability **conditional on the chosen pairs**.
It does not quantify uncertainty in pairing, reference state, calibration,
R/Q orientation or correlated peak errors.

For example, if every measured reciprocal vector is 1% too long relative
to the reference because of a scale mismatch, the reported small strains
`exx` and `eyy` can both be -0.01 with nearly zero jackknife errors.
Likewise, on a regular 12-spot ring, shifting all ordered assignments by one
spot gives an apparent 30-degree rotation with a perfect fit. Check the
reference scale and several indexed overlays, not just the uncertainty
maps. See the [worked strain example](../tutorials/strain-mapping-and-rq-calibration.md).

Use `center=None` for the stored beam or image midpoint,
`center="midpoint"` to bypass a stored center or `center="centroid"` to
request the older peak-centroid estimate. An explicit pair follows
`peak_units`. The estimate can be biased by missing or extra peaks.
Iterative matching does not infer a symmetry sector or fit a mirror;
start from a physically justified orientation.
