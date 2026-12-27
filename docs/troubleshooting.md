# Troubleshooting

## A Different Package Version Imports

The active working directory does not choose the Python environment. In the
terminal and notebook, compare `sys.executable` and inspect the imported
module path:

```python
import sys
import fourdenoise
print(sys.executable)
print(fourdenoise.__file__)
```

Activate the intended environment and run `python -m pip install -e .`
from this repository. Select the matching Jupyter kernel, then restart it
to reload edited source code.

An older editable install can find `fourdenoise.py` but miss newly added
modules such as `fourdenoise_axes`. If importing fails, check the paths
**before** importing anything from the package:

```python
import importlib.util
import sys

print(sys.executable)
for name in ("fourdenoise", "fourdenoise_axes", "fourdenoise_sources"):
    spec = importlib.util.find_spec(name)
    print(name, spec.origin if spec else "not found")
```

The three files should come from the same checkout, or the same installed
package directory. Test from outside the repository as well: a notebook
beside the source files can mask a stale editable installation.

## A Raw File Has the Wrong Shape

Binary `.raw` data does not describe its own dimensions or byte order.
Pass `raw_shape`, `raw_dtype`, and `raw_order` explicitly when known. For
the study's EMPAD scan, use the dimensions shown in the
[case study](case-studies/3d-strain-mapping.md). Generic file loading does
not clip values below one or repair NaNs unless requested.

## An HDF5 File Has Multiple Datasets

Call `HyperData.inspect(path, print_info=True)` first. An ambiguous native
HDF5 file returns `candidates` with dataset paths, shapes and dtypes.
Pass `hdf5_dataset="/path/to/array"` to select the intended numeric data.
For a multi-gigabyte file, use `HyperData.open_hdf5(...)` and
the format-independent `HyperData.open(...)` rather than an eager
`HyperData(path)` load. Use source reductions, virtual imaging, chunk
iteration, or supported disk-output transforms. See
[I/O and calibration](guides/io-and-calibration.md).

## A Microscopy Format Needs RosettaSciIO

Install `python -m pip install -e ".[rosetta]"` in the active interpreter.
Use `HyperData.open(path)`, not the native eager constructor, for an optional
Rosetta reader; call `source.load(max_memory_mb=...)` only if full loading is
intended. The adapter requires a supported lazy reader and does not fall back
to an eager load. A plugin may need additional format-specific dependencies.

For vendor-specific HDF5 metadata, choose `backend="rosetta"` and a confirmed
`reader`, such as `"hspy"` for a HyperSpy file. Automatic HDF5 dispatch is
native and does not interpret arbitrary vendor metadata. Check the
[reader support boundary](guides/io-and-calibration.md#reader-support-and-validation-boundary)
before assuming a vendor acquisition has been validated.

## Dataset or Axis Selection Is Ambiguous

Native HDF5 uses `hdf5_dataset="/entry/data"`. Rosetta uses `dataset` with
the original result-list index or a unique title; thumbnails are not
renumbered away. Error messages list the alternatives.

Check `info = HyperData.inspect(path)` and compare `info["stored_axes"]`,
`info["effective_axes"]` and `info["axis_order"]`. A tagged py4DSTEM cube
may already be transposed to `(Ry, Rx, Ky, Kx)`. Remove any duplicated manual
transpose from older notebooks. A square pattern can hide this error:
check a known asymmetric peak and a non-diagonal scan position.

An unlabeled array does not establish physical y/x order. Confirm the stored
layout before giving `axis_order`, whose entries list original axes in target
`(Ry, Rx, Ky, Kx)` or `(N, Ky, Kx)` order. Do not guess a permutation just to
silence a warning. See [dataset and axis selection](guides/io-and-calibration.md#dataset-and-axis-selection).

## Calibration Is Missing or Selections Use Unexpected Units

Generic NumPy/HDF5 arrays do not acquire calibration merely from their file
format. Rosetta imports only compatible supported axis calibration; unsupported
units, nonlinear axes, and unequal detector scales remain descriptive with
warnings. Inspect `source.metadata` and `source.reader_metadata`. Supply
verified unit/scale pairs explicitly if needed; do not substitute guessed
beam coordinates or R/Q rotation from vendor field names.

Both source and in-memory `get_dp()` selections default to
`selection_units="pixels"`, even after loading a calibrated source.
Use `"calibrated"` for physical scan coordinates or `"auto"` to choose
calibration when available.
`detector_units` chooses virtual-detector input units; `axis_units` chooses
display units. For streamed peaks, detection/integration settings remain pixels
and `coords_units` selects only the returned coordinate frame. Calibrated peak
coordinates are y-up about the detector midpoint, not shifted to the search center.

## A Source Is Closed or Has No Array Attribute

Perform reads inside `with HyperData.open(path) as source:`. Source methods
borrow the open handle and do not close it early; leaving the context closes
it even on an exception. Reopen the source for later reads. Returned images,
patterns, chunks, and peak results own their data and remain usable.
No public `.array` or implicit NumPy conversion is provided; use a selection,
`iter_chunks`, or explicit full `load()` instead.

## A Peak File Will Not Load as HyperData

Incremental `peaks.h5` files contain peak tables, not diffraction tensors.
Use `PeakScanResult.load(path, max_memory_mb=...)` to materialize the collection,
or h5py `/starts` and `/counts` plus corresponding table slices for a selection.
The [peak guide](guides/peaks-and-strain.md#incremental-peak-files) describes
the schema. Zero counts can mean either no detections or an excluded location;
inspect `processed_mask`. Symmetry-generated rows have NaN measured scores
and intensities by design, not fabricated observations.

## An Excellent Strain Fit Looks Implausible

Check the input spots before tuning the fit. Use
`get_centers(..., method="background_com", return_details=True)`,
then `spots.plot_diagnostics()` and `spots.plot_spot(data, 0, index=(i, j))`.
A positive raw centroid is not proof of a reflection. Noise, a wrong
reference and isolated hot pixels can all produce plausible fits.
Compare `min_snr` and `min_support` on controls and examine rejected
rows. `weighting="inverse_variance"` requires a method with center
errors and does not fix misindexing. See
[measurement reliability](guides/peaks-and-strain.md#measure-peak-reliability).

If a bright sector moves inside a resolved circular disk, compare the
centroid against [a fitted rim](guides/peaks-and-strain.md#track-a-circular-disk)
with `method="disk_edge"`. Use a window larger than the disk, inspect the
background ring and compare the same accepted reflections. A rejected
disk is missing data, not a zero displacement.

If two seeds converge on one bright spot, inspect a
[joint fit](guides/peaks-and-strain.md#fit-overlapping-spots-together)
instead of assuming that both are real. If one pair might be steering
the entire fit, try [predictive error](guides/peaks-and-strain.md#check-predictive-error)
without rejection first. `prediction_status` distinguishes a successful
prediction from insufficient pairs or an unstable deletion. Check
`quality_mask(max_prediction_score=...)` after explicit rejection:
the fit can be valid even when its remaining errors exceed tolerance.

## An Unfolded Result Changes Shape

Full-shape traversals retain all scan positions. Hilbert, Morton, Peano,
and block-meander methods may crop to a compatible centered domain or
resize first. Check the emitted warning and `unfold_metadata`. With
`preserve_excess=True`, excluded values are retained for exact undo but
were not included in denoising. With `preserve_excess=False`, undo returns
only the cropped geometry. See [denoising and unfolding](guides/denoising-and-unfolding.md).

## Strain Changes Sign When the Reference Moves

Compare the same peaks with `data.reference_sensitivity(centers, masks)`.
Use `compare("exx")` to distinguish a nearly uniform change in zero from
spatial changes after subtracting that offset. Check the contributing
positions, phase, orientation, support and any changes in peak pairing.
The brightest annulus need not be unstrained. Do not rotate the basis
or silently recenter the maps to force agreement. See the
[mini scan example](guides/peaks-and-strain.md#reproduce-a-reference-shift).

## Valid Strain Has Missing Uncertainty

A finite fit need not support an error estimate. Inspect
`result.uncertainty_status`: `masked` and `no_fit` are not measured zeros.
For Monte Carlo, `missing_center_se` means a retained coordinate has no
usable error. Use a suitable measurement model or supply errors in peak
units. `missing_reference` can mean missing contributor errors or too
few observations for one reflection in a bootstrap draw. Inspect
`reference.counts` and the selected region. When using `bootstrap_groups`,
each reflection needs support from different groups, not just several
positions on one line. `invalid_refit` means a
replicate was singular, reflected or poorly conditioned. Do not filter
failed draws to force a small error. The jackknife also needs enough
independent directions after every deletion. See
[measurement errors](guides/peaks-and-strain.md#propagate-measurement-errors).

## A Large Workflow Exhausts Memory

The mini-data DEMO is the routine smoke test. The experimental scan is
multi-gigabyte and eager loading requires substantially more RAM than the
raw file size once intermediates are allocated. Use bounded HDF5 scan
chunks where a method supports them, avoid keeping multiple full outputs,
and review export cells before running the experimental notebook. Saving
intermediates uses disk space and does not free live arrays from RAM. Not
every `HyperData` method is lazy.

`working_memory_mb` is a temporary-buffer estimate, not a process-RAM cap.
An in-memory peak collection or returned scan image is outside that budget.
Use `get_peaks(destination=...)` for large peak collections and source-to-file
transforms for large diffraction outputs. Global TensorLy fits still require
in-memory data; independent per-chunk fitting would be a different model.

Rosetta may need an entire upstream chunk for one requested pattern. Inspect
`source.reader_chunk_nbytes`; lowering the scan block size cannot shrink a
fixed reader chunk. Increase the budget or use supported plugin-specific
chunk options. Decompression, task graphs, metadata, and caches add memory
beyond declared numerical buffers. A too-small budget fails rather than
silently loading the complete array.

## A Saved Output Already Exists

Streamed writes refuse replacement by default. Choose a new destination or
explicitly pass `overwrite=True` after reviewing the existing output. Default
atomic writes publish each completed file and preserve the prior destination
on processing failure, but need temporary disk space. `atomic=False` trades
that protection for lower disk requirements and can leave partial output.
Never reuse the source path as the destination.

## The Website Does Not Show Local Documentation Changes

Build and inspect the local guide first. The public site follows validated
`main` commits; editing files, committing on another branch, or opening a
pull request does not publish it. The Pages deployment waits for its required
checks. Failed validation leaves the previous site in place. See
[building this guide](getting-started/install.md#build-this-guide).
