# Data Model

`HyperData` treats the final two axes as an image or diffraction pattern.
For a 4D-STEM scan, the convention is `(Ry, Rx, Ky, Kx)`: two real-space
scan coordinates followed by two reciprocal-space detector coordinates.

| Input | `scan_shape` | `pattern_shape` | `real_shape` |
| --- | --- | --- | --- |
| 2D image | `()` | `(Ky, Kx)` | `None` |
| 3D stack | `(N,)` | `(Ky, Kx)` | `None` |
| 4D scan | `(Ry, Rx)` | `(Ky, Kx)` | `(Ry, Rx)` |

Use `data.axis_names` or `source.axis_names` to check the layout. The detector
row index is `Ky` and the column index is `Kx`. Pixel indices increase down and
right. Centered calibrated Cartesian coordinates increase up and right.
The order never changes to `(x, y)` when switching units. A file may use other
labels: the [reader](../guides/io-and-calibration.md#inspect-before-loading)
preserves those labels separately. R/Q is the name of the relationship between
the two coordinate frames, not a second array convention.

A 3D stack does not retain a 2D scan layout unless supplied separately or
saved with traversal metadata. Unfolding the scan produces a stack of
diffraction patterns, `(Ry*Rx, Ky, Kx)`. Unfolding the detector produces
`(Ky*Kx, Ry, Rx)` instead: those frames are real-space images. Undo that
traversal before asking for a diffraction pattern. Polar and cepstral axes
are named `(Kr, Ktheta)` and `(Cy, Cx)`, respectively.

Use `reshape(Ry, Rx, Ky, Kx)` to fold an untagged row-major stack of
patterns with a known scan shape. A raw reshape does not undo a traversal.
For a tagged unfolding use `unfold(undo=True)`; choose `return_array=True`
on `reshape` only if you want to work directly in NumPy storage order.
Changing the detector shape by reshaping or replacing the array discards
detector calibration. Use `resize` or `crop` to resample with geometry.
`swap_domains` exchanges the two pairs of axes of a Cartesian 4D scan only.

`real_units` and
`real_conv_factor` describe the scan axes; `reciprocal_units` and
`reciprocal_conv_factor` describe the detector axes. Conversion factors
are units per pixel. `real_conv_factor` can also be `(y, x)` for unequal
scan-axis steps, and `real_origin` locates scan pixel `(0, 0)`.

Scan axes and detector axes are not necessarily physically aligned. A strain
map's `(Ry, Rx)` layout locates the measurement, while `exx` and `eyy` describe
directions in the fitted tensor basis. The default
`get_strains(output_frame="reciprocal", ang=0)` reports detector kx and ky.
Use `output_frame="real"` to report Cartesian real-space components using
stored `rq_calibration`, including its rotation and optional reflection.
The result records its output frame and the calibration used. Converting
the result to `RealSpace` displays those components at the original scan
positions without applying another tensor rotation. A recorded acquisition
scan rotation does not automatically establish R/Q calibration.
See [peaks and strain](../guides/peaks-and-strain.md) for this distinction.

## Choose the Object for the Job

| Object | What it contains | Typical return path |
| --- | --- | --- |
| `HyperData` | A complete in-memory diffraction array and its metadata | `HyperData(path)`, `source.load()`, or a returned chunk |
| `DiffractionSource` | Read-only file-backed access, not a public `.array` | `HyperData.open(path)` inside a `with` block |
| `ReciprocalSpace` | One in-memory diffraction pattern or reduction | `data.get_dp()` or `source.get_dp()` |
| `RealSpace` | One in-memory 2D scan image with scan calibration | A virtual image or a strain component view |
| `AlignmentPreview` | Original sampled patterns, their scan indices, fits and estimated detector crop | `data.preview_alignment()` or `source.preview_alignment()` |
| `AlignmentDiagnostics` | Per-pattern offsets, match scores, screening flags and measured residuals | Second result of `alignment(return_diagnostics=True)` |
| `PeakScanResult` | Ragged per-pattern coordinates, scores, provenance, and optional intensities | `data.get_peaks(..., return_scan=True)`, `source.get_peaks(...)` without a destination, or `PeakScanResult.load(path)` |
| `StrainReference` | Indexed baseline, scan selection, per-reflection support, dispersion and sampling errors | `data.get_strain_reference(...)` |
| `ReferenceSensitivity` | Fits over alternative zero regions and differences on common valid positions | `data.reference_sensitivity(...)` |
| `StrainResult` | Fitted components, residuals, reference coverage and optional jackknife or Monte Carlo errors | `data.get_strains(...)` |

`PeakScanResult` is not itself a `RealSpace` image: each scan position can
contain a different number of peaks. Its entries are NumPy **object arrays**
of shape `(Ry, Rx)` or `(N,)`; `coords[index]` is an `(n_peaks, 2)` array.
`observed_peak_counts` is a scan-shaped count array, while `processed_mask`
distinguishes excluded positions from evaluated patterns with no peaks.
Scores measure template response; optional intensities are raw integrated
counts. Neither peak count nor template response is a crystalline fraction.
See [peak collections](../guides/peaks-and-strain.md#peak-extraction-from-disk-backed-sources).

## Current Geometry and Original Acquisition Records

Active geometry determines how present pixels are interpreted: scan spacing
and origin, reciprocal sampling, the stored beam center, polar/cepstral axes,
and verified R/Q calibration. Crop, resize, flips, and diffraction rotation
update these together or invalidate records that no longer describe the
result. For a Cartesian detector, `center=None` takes the current stored
beam center before historical mean-fit coordinates, then uses the subpixel
image midpoint if there is no recorded center. Stale shapes are rejected.
Use `center="midpoint"` to ignore beam metadata, or pass an explicit
`(Ky, Kx)` pixel position to `to_polar`, `rotate_dps`, `get_braggness` or
an annular `virtual_image`. In `get_strains`, explicit peak origins instead
use `peak_units`. Calibrated detector coordinates are still referenced to
the image midpoint: changing the beam center does not move the axis labels.

`acquisition_metadata` instead describes the original experiment. Its
recorded shape, vendor axes, and instrument settings do not become the
geometry of a later crop. Compatible RosettaSciIO axis calibration can be
imported, but detector offsets are not assumed to identify the beam, and a
vendor rotation field does not automatically establish an R/Q relationship.
Explicit calibration overrides apply to returned objects, not the source file.
See [metadata interpretation](../guides/io-and-calibration.md#active-calibration-versus-acquisition-records).

Value-only methods generally return a new object rather than altering the
input. Geometric operations can change calibration or invalidate metadata
that no longer describes the result. Inspect the method's return value and
metadata before chaining a shape-changing operation.

## In-Memory Objects and Disk-Backed Sources

Start with `HyperData.inspect(path)` to check the header and memory estimate.
`HyperData(path)` loads pixels into RAM. `HyperData.open(path)` instead owns
a read-only `DiffractionSource` for a 3D/4D file within a `with` block. Its
shape, dtype and descriptive/calibration metadata are available without
reading the detector array. `get_dp()` returns a pattern or bounded reduction;
`iter_chunks()` returns independent, calibrated in-memory HyperData blocks.
Only `load()` deliberately materializes the complete array, including saved
unfolding undo payloads. Closing the source invalidates future reads but not
objects already returned.

An output is not necessarily small merely because the input is disk-backed:

| Operation on a source | Return value | Retained numerical output |
| --- | --- | --- |
| `get_dp()` | `ReciprocalSpace` | One pattern/reduction |
| `virtual_image()` | `RealSpace` | One complete 2D scan image; 4D scans only |
| `get_braggness()` | `BraggnessResult` | Score and validity arrays over scan positions |
| `get_peaks()` | `PeakScanResult` | The entire ragged peak collection |
| `get_peaks(destination=...)` | Saved path | Incrementally written peak tables |
| `to_polar`, `to_cartesian`, `resize`, `remove_bg` with `destination` | Saved path | Diffraction output written to disk |
| `clip`, `normalize`, `standardize`, `block_direct_beam`, `rotate_dps` with `destination` | Saved path | Processed patterns on disk |
| `alignment`, pattern-wise `denoise` with `destination` | Saved path | Aligned or filtered scan on disk |
| `load()` | `HyperData` | The entire diffraction array |

The source-to-file background operation requires a fixed 2D background;
global background estimation is not silently repeated on separate chunks.
`working_memory_mb` limits estimated temporary numerical buffers, **not total
process RAM**. Retained results, metadata, caches, allocator overhead, and
some reader internals are outside that estimate. Rosetta sources additionally
reserve a declared reader chunk. `load(max_memory_mb=...)` separately caps
the full numerical array; `PeakScanResult.load(max_memory_mb=...)` caps its
numeric tables and object-pointer arrays, not all Python object overhead.

This separation prevents implicit full-array conversions from looking like
lazy analysis. Global tensor decompositions are still in-memory operations.
See [I/O and calibration](../guides/io-and-calibration.md) for formats,
memory-budget semantics and explicit full loading.

## Saved Diffraction Data and Peak Files

`data.save("processed.4denoise")` and source-to-file transforms save pixels
plus supported metadata. Reopen with `HyperData.open(...)` for bounded access
or `HyperData(...)` to load all pixels. A peak file from
`source.get_peaks(destination="peaks.h5")` has a separate
`4denoise.peak_scan` schema; use `PeakScanResult.load`, not `HyperData`.
Its numeric tables also allow selected h5py slices without loading all peaks.
No pickle is used for these saved metadata/peak records.

On a dataset or open source, `history()` returns a copy of the processing
summary. It describes the steps that produced the current array, not the
original instrument settings or every action in a notebook. See
[processing history](../guides/io-and-calibration.md#processing-history).

File-output operations are atomic by default and replacement is explicit.
Atomicity applies to each output file, not a transaction across several
workflow steps. Reserve disk space for temporary output and, when replacing,
the existing destination. See the [streaming tutorial](../getting-started/streaming.md).

## Implementation Boundaries

Continue to import the public objects from `fourdenoise`; the implementation
is split into supporting modules without changing notebook imports.
`HyperData` owns calibration, unfolding orchestration, and result metadata.
The private `fourdenoise_denoising` module separates numerical algorithms
from method lookup, validation, and dimensional routing. It receives an
object factory when it needs to construct a `HyperData`, rather than importing
the main module.

The same detector, alignment, Braggness and intensity kernels are used by
in-memory datasets and disk-backed sources. The source controls block sizes
and file ownership; it does not silently replace a global calculation with
independent local fits.

`RealSpace.show()` and `ReciprocalSpace.show()` keep their public signatures
and delegate rendering to `fourdenoise_views`. Plotting does not own or replace
the underlying data. These supporting modules are implementation details,
not alternative user-facing APIs.
