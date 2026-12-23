# Visualize a 4D Scan

For a runnable hexagonal teaching dataset and quantitative detector checks,
open [Tutorial 2: Visualization and virtual detectors](../tutorials/visualization-and-virtual-detectors.md).
It needs no external acquisition or output from another notebook.

`HyperData` holds the full scan. `get_dp(...)` returns a
`ReciprocalSpace` view of one or more diffraction patterns, while
`virtual_image(...)` returns a `RealSpace` image integrated through a
virtual detector. In a native scan, the final two axes are the detector
axes, `(Ky, Kx)`. Check `axis_names` before working with unfolded data.
For native or optional RosettaSciIO disk-backed inputs, use
`HyperData.open(...)` and its `get_dp`/`virtual_image` methods instead.
They return independent in-memory patterns/images with the same display
interfaces; they do not load the complete diffraction tensor.

## Diffraction Patterns and Peak Overlays

```python
from fourdenoise import HyperData

data = HyperData("mini_dataset_binned.npy")
dp = data.get_dp(y=7, x=6)
dp.show(
    axis_units="pixels", grid=True, grid_ticks=(5, 5),
    scale_bar=20, scale_bar_color="white",
)
```

To show measured peak positions, pass `coords` in `(Ky, Kx)` pixel order:

```python
dp.show(coords=reference_peaks, c="white", s=25)
```

`mode="polar"` displays a circular radius/angle projection without changing
the stored data. For Cartesian diffraction patterns, the image, mask and
markers share the stored beam center or the subpixel midpoint. Use
`dp.show(mode="polar", center=(31.25, 45.5))` to override it in pixels;
`center="midpoint"` ignores beam metadata. Stored polar data already have
a defined center. For an actual transformed array, use
`HyperData.to_polar(...)`; the returned object's metadata records the polar
geometry, and `to_cartesian(...)` remaps it back by interpolation.

For nearest-neighbor sampling, use `order=0`. Polar, Cartesian and rotation
operations then read the selected pixels directly, including large integer
counts. Other orders use floating point for integer input. Choose a
`fill_value` for unsampled positions in either polar transform; it is applied
**after** any `clip=True` floor on sampled values. An out-of-range fill
such as `-1` for unsigned 16-bit counts widens the output dtype. For 64-bit
integer input use an in-range integer fill or convert to float explicitly.
The same fill-value rule applies to `block_direct_beam`.

## Aggregate Diffraction Patterns Without a Large Selected Copy

Mean, population standard deviation (`ddof=0`), minimum and maximum are
calculated over bounded scan blocks. A Boolean `mask` of shape `(Ry, Rx)`
selects which patterns contribute, without gathering the complete selected
stack first. The returned `ReciprocalSpace` object retains detector calibration
and polar/cepstral geometry. For example, if `clusters` is a scan-shaped label map:

```python
mean_dp = data.get_dp(mask=clusters == 0, operation="mean", working_memory_mb=64)
mean_dp.show()
std_dp = data.get_dp(operation="std", working_memory_mb=64)
```

The same reductions support half-open scan regions with `y=(start, stop)`
and `x=(start, stop)`, or the entire scan when no selection is supplied.
Use `selection_units="calibrated"` for physical scan limits. A mask takes
precedence over y/x, and empty or non-Boolean masks raise errors.

Both source and in-memory HyperData selections default to pixel indices.
Set `selection_units="calibrated"` for physical limits or `"auto"` to use
calibration when present; `axis_units` controls display independently.
Sources support mean/std/min/max, but reject exact median rather than
gathering the full selected stack. See [disk-backed sources](io-and-calibration.md#disk-backed-sources-and-large-files).

`working_memory_mb=None` automatically uses 256 MiB (one MiB is `1024**2`
bytes). This budget accounts conservatively for explicit processing arrays,
including dtype conversion and statistic buffers; it does not cap total RAM
or include the resident source, caller's mask, allocator overhead or file
caches. A budget too small for one pattern and its buffers raises an error
showing the minimum required size. Integer means/stds return floating-point
arrays; floating input retains its output dtype, with accumulation using at
least float64 precision. No NaN filtering or intensity clipping is implicit.

`operation="median"` remains exact and may allocate a large selected array.
It is not bounded-memory; explicit `working_memory_mb` is rejected for median
and random selection. Two scalar scan indices return one pattern directly
without reduction buffers. The heuristic flat-field operation and its
`percentile`/`show_mask` options have been removed; select a scientifically
justified scan mask explicitly instead.

## Virtual Detectors

Choose exactly one detector specification: an annulus, one or more disks,
or a pixel mask. Radii and disk `centers` use `detector_units`. An annulus
has a single optional `center` in **absolute detector pixels** regardless
of the radius units, so the fitted beam can be reused without conversion.
The default is the stored beam center or, if absent, the image midpoint.
`center="midpoint"` forces the latter. Disks use `centers` (plural) and can
be placed independently of that beam.

```python
virtual = data.virtual_image(
    annulus=(37, 50), detector_units="pixels", show=False,
)
virtual.show(axes=False, cmap="magma")
```

An annulus includes the inner edge and excludes the outer edge:
`inner <= r < outer`. Adjacent rings can therefore share a boundary without
counting its pixels twice. Use `include_outer=True` for an inclusive outer
edge when reproducing earlier results. Circular disks include their rim.

Use `plot_mask=True` to preview the detector over a mean diffraction
pattern. `ring_color`, `ring_alpha`, `mask_cmap`, `mask_vmin`, and
`mask_vmax` control that preview. For an arbitrary detector, supply a
Boolean or weighted `mask` with shape `(Ky, Kx)`.

The same call works inside a source context:

```python
with HyperData.open("mini_dataset_binned.npy") as source:
    virtual = source.virtual_image(
        annulus=(37, 50), detector_units="pixels", show=False,
        working_memory_mb=64,
    )

virtual.show(axis_units="auto", axes=False, cmap="magma")
```

Only the complete 2D scan image is retained; the 4D diffraction data stays
on disk. A detector preview or `return_detector=True` also accumulates the
mean pattern in the same pass. The latter returns `(image, masked_detector)`;
the preview displays an unmasked mean with the detector overlay. Without
either option, no mean is computed. Weights are summed without normalization,
overlapping disks count each pixel once, and complex amplitudes must first be
converted to real-valued intensities by an appropriate physical procedure.

Polar virtual detectors use saved radial/angular geometry, including wrapped
`theta_range`. Cartesian disks are not valid on polar data. Source virtual
images require a 4D scan, because a bare 3D stack has no 2D scan layout.

```python
polar = data.to_polar(output_shape=(64, 360), progress=False)
sector = polar.virtual_image(
    (10, 30), theta_range=(330, 30), detector_units="pixels",
    polar_weighting="area", show=False,
)
```

The default `polar_weighting="samples"` sums selected polar samples equally.
It depends on the chosen sampling density. `"area"` weights each intersected
cell by its area in **original Cartesian pixel squared** units, including
partial radial and angular bins. A constant image then integrates to the
covered sector area times the intensity. This is quadrature on the
interpolated polar grid, not an exact recovery of discrete Cartesian counts.
A boundary of zero area does not change this integral. For either weighting,
set the center when converting to polar, not when integrating it.

## Reuse a Detector for Clustering

To cluster using the same band as the virtual image above:

```python
labels, details = data.get_clusters(
    n_components=3, n_clusters=2, r_centerBeam=37, outer_ring=50,
    detector_units="pixels", return_diagnostics=True,
)
same_band = data.virtual_image(mask=details["detector_mask"], show=False)
```

`details["detector_mask"]` is the candidate region, not the smaller set
of features that can remain after variance filtering. The returned
`details["center_px"]` records the center used for a radial selection.
Unlike `virtual_image`, `get_clusters` defaults to pixels; specify units
explicitly when comparing calibrated radii.

**Updating older clustering workflows:** both methods now use the same
`inner <= r < outer` rule. Earlier clustering used `inner < r <= outer`
about the midpoint. To reproduce that exact choice on Cartesian data,
pass a Boolean `detector_mask` built with the old inequalities and omit
the two radii. `include_outer=True` alone changes only the outer edge.

## Preview Beam Alignment

Inspect several patterns before committing to a crop. For an isolated
peak, try `method="com"`. For a known disk, use `method="disk"` with a
filled disk, a `"negative_trench"` to emphasize the boundary, or a
`"gaussian"` template for a smooth central spot. All fit distances below
are detector pixels, even when the display is calibrated.

```python
settings = dict(
    method="disk", template="negative_trench",
    radius_range=(3, 9), radius_step=0.5, search_radius=6,
)
preview = data.preview_alignment(n_samples=25, **settings)
preview.show(n=6, zoom=16, power=0.35)
print(preview.radius_px, preview.output_shape, preview.retained_fraction)
print(preview.diagnostics.radius_fit_position)
```

`n_samples` determines the number of patterns read; `n` controls how many
examples are drawn. Check the reference and the search region against the
actual beam. A best radius at an endpoint or centers near the search limit
are reasons to review the bounds. A bright feature outside the fitted
circle can be a missed beam **or** a Bragg spot. Do not decide from the
brightest pixel or the correlation alone. To change the initial search
location, pass `center=(ky, kx)` in absolute pixel indices.

`power=0.35` makes weaker spots visible without changing the template fit.
Pass both `vmin` and `vmax` (raw intensity limits) to compare brightness;
otherwise each panel auto-scales. This display control also works on the
crop inset of `fits.show()` and the patterns in `peaks.plot_examples()`.

The preview applies no shift. Its sample may miss extreme positions, so
the final crop can differ. By default a full run recomputes a requested
reference reduction from all patterns. To use exactly the sample reference
instead, include `radius_reference_dp=preview.diagnostics.reference_image`
in the full call. Use this only after reviewing the sample.

```python
aligned, fits = data.alignment(**settings, return_diagnostics=True)
fits.show()
print("Accepted:", int(fits.accepted_mask.sum()))
print("Missing:", int(fits.missing_mask.sum()))
print("Near search limit:", int(fits.search_boundary_mask.sum()))
print("Quadratic subpixel fits:", int(fits.quadratic_mask.sum()))
```

The template score measures the integer-pixel match. Subpixel localization
is a separate decision: a high score does **not** guarantee a precise shift.
For template matching, `refinement="auto"` uses a correlation-weighted
centroid below a radius of 3 pixels and attempts a local quadratic fit
otherwise. To compare a smooth, small beam against the default, try
`refinement="quadratic"`; for a very small hard-edged disk, also try
`refinement="centroid"`. Keep the same reference and sample for comparison.
The policy applies to both reference and individual fits. If the quadratic
fit is unstable, the centroid is used instead. `quadratic_mask` refers to
successful quadratic fits in the initial per-pattern measurements only.
COM alignment does not use this option or provide this mask.

**Tied spots.** A symmetric beam can peak between detector pixels. The
matcher combines tied estimates within one 2-by-2 neighborhood. If maxima
tie farther apart, it prefers the spot nearest the search center, then
the first in row-major order. Inspect `fits.ambiguous_mask` and
`fits.reference_ambiguous` when this happens. These flags identify ties
at numerical precision, not all close scores. They do not reject a fit.
A whole scan can consistently track the wrong feature without any ties
or outlier warnings. Always check the overlay on the original patterns.

`displacement_px` is the **measured center minus the input reference**
in (Ky, Kx) array order. Positive Ky means increasing row index; the
image shift that compensates for it goes in the opposite direction.
`residual_px` is measured again on the aligned output relative to its
target. Neither quantity alone proves that the fitted spot was the beam.

Flags are advisory by default. The position check compares distances to
the scan median with a robust threshold. A true smooth deflection or
sample change can produce a large offset. Only set `reject_outliers=True`
after inspecting the pattern and the spatial distribution of the flags.
`min_score` is a separate, active disk-correlation cutoff. Rejected fits
do not determine the common crop or fitted statistics: their **patterns
remain** in the output, shifted using the median accepted center. Missing
fits are distinct and fall back to the reference. `accepted_mask` describes
the initial decision. Use `valid_mask` to also exclude failed final refits;
do not treat fallback positions as measurements. A preview has no refits.

Both methods also work on an open file-backed source. In that case
`alignment` takes a `destination` and returns a path instead of an
in-memory array. Detailed diagnostics require space proportional to
the number of patterns, not the whole detector tensor. See the
[alignment tutorial](../tutorials/alignment-and-coordinate-transforms.md).

## Rotate a Pattern Stack

`data.rotate_dps(15, reshape=False)` rotates Cartesian patterns 15 degrees
counterclockwise about the stored beam or subpixel midpoint. `reshape=False`
retains the existing canvas and may clip corners; the default `True` allows
an expanded canvas. Pass `center=(ky, kx)` in pixel coordinates to override
the pivot. A full-circle polar grid instead uses a periodic angular shift,
including fractional samples. Cropped sectors cannot wrap correctly.
This rotates detector data, not the real-space scan or a strain map.


See the [streaming tutorial](../getting-started/streaming.md) for an executable
example and the [I/O guide](io-and-calibration.md#streamed-virtual-images)
for budgets and return types.

## Units and Scale Bars

When `real_units` and `real_conv_factor` are defined, `RealSpace.show`
accepts `axis_units="calibrated"` and `scale_bar` in those units. Likewise,
`ReciprocalSpace.show` uses reciprocal calibration for its axes and scale
bar. `axis_units="auto"` selects calibration when available and otherwise
uses pixels. Use `axis_units="pixels"` to request pixel labels explicitly.
Detector geometry and displayed scan axes are independent:
`virtual_image(detector_units=..., axis_units=...)` controls them separately.

See the [data model](../concepts/data-model.md) for the axis convention.

## Compare Real and Diffraction Orientations

Use `compare_rq` with a real-space image and a diffraction-space shadow image
showing the same specimen features. The real image stays fixed while the
diffraction image can rotate, translate, scale, or reflect. These are manual
preview controls; matching an ordinary Bragg pattern to a STEM image by
appearance does not establish an orientation calibration.

In Jupyter, install the optional backend with `%pip install ipympl` (or install
the package with `python -m pip install -e ".[interactive]"`). Restart the
kernel if this is the first installation, then run this before making the
viewer:

```python
%matplotlib widget
```

In Spyder, select an interactive Qt graphics backend. An inline notebook
image is static; the viewer warns if it detects that backend. Retain the
returned viewer to adjust it programmatically or export it later.

```python
# real_image is a RealSpace image or a 2D array.
# shadow_image is a Cartesian ReciprocalSpace image or a 2D array.
viewer = data.compare_rq(
    real_image=real_image,
    reciprocal_image=shadow_image,
    layout="overlay",              # also "side_by_side"
    real_alpha=0.7,
    reciprocal_alpha=0.7,
    real_show_kwargs={"cmap": "gray", "axis_units": "auto"},
    reciprocal_show_kwargs={"cmap": "magma", "logScale": False},
)
```

Each image has its own opacity slider. The diffraction rotation also has a
numeric entry box. Translation is `(dy, dx)` in reference-image pixels,
positive down/right. The preview scale is real horizontal pixels per
diffraction pixel; it does not overwrite the physical pixel calibration.
Known unequal scan pixel spacings are respected during rotation.

The pivot uses the diffraction image's `center_beam_metadata`: `center_px`,
then `mean_fit_center_px`, or a calibrated center converted to pixels. A raw
array matching the dataset's pattern shape inherits its beam metadata. Without
a stored center, the pivot is the exact fractional midpoint
`((Ky - 1) / 2, (Kx - 1) / 2)`. Stale metadata is rejected. The pivot marker
and its source are visible in the viewer. Initially it is placed at the
real-image midpoint; translation moves that anchor, and subsequent rotations
leave it fixed.

The displayed **diffraction correction** is positive counterclockwise. The
stored `RQCalibration` maps real directions to detector directions, so it
uses the inverse transform. Without reflection these two angles have opposite
signs. With reflection, the full matrix is inverted; the GUI mirrors the
diffraction image about its x or y axis before rotating it.

```python
viewer.set_parameters(rotation_deg=12.5, translation=(0.5, -2.0))
calibration = viewer.apply()        # same as Apply calibration in the GUI
print(calibration.rotation_deg, calibration.mirror_axis)
print(calibration.matrix)          # real -> reciprocal Cartesian (x, y)
viewer.export("rq_comparison.png") # image panels without GUI controls
data.save("calibrated.4denoise")
```

Apply stores only the orientation. The arrays are unchanged, and preview
scale, position and opacity do not become physical calibrations. Save/load,
copy, and value-only processing preserve the orientation; flips and
`rotate_dps` update its coordinate frame. If an angle is already known, use
`data.set_rq_calibration(rotation_deg=..., mirror_axis=...)` before opening
the viewer. This setter uses the real-to-detector convention.

The viewer accepts the intensity-related `.show()` options listed in the
[API reference](../reference/hyperdata.rst). Its axes and optional scale bar
use the reference image's units, including in side-by-side mode, where the
second panel shows the transformed diffraction image in that same frame.
Reset returns to the opening preview settings; it does not undo an already
applied calibration. Close the viewer with `viewer.close()` when finished.
