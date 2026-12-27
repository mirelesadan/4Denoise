# I/O and Calibration

Load an array or a supported file path with `HyperData(...)`. Generic file
loading preserves stored values by default: clipping below one and repairing
NaNs are explicit `clip_on_load` and `repair_nans` choices.

For a complete, runnable native-source workflow, use the
[streaming tutorial](../getting-started/streaming.md). The
[data model](../concepts/data-model.md) compares return types and retained
output sizes; opening a file lazily does not make all methods lazy.
For a guided notebook with generated NumPy/HDF5/MATLAB/raw examples, use
[Tutorial 1: Loading and calibration](../tutorials/loading-and-calibration.md).

## Inspect Before Loading

Use `HyperData.inspect` with the same path and reader options you intend
to use for `open`. Native inspection reads the header, axis vectors and
metadata, not the detector tensor or stored undo arrays. No file stays open.

```python
from fourdenoise import HyperData

info = HyperData.inspect("scan.hdf5")
if "candidates" in info:
    print(info["selector"], info["candidates"])  # select a dataset, then inspect it
else:
    print(info["stored_axes"], "->", info["effective_axes"])
    print(info["stored_shape"], "->", info["shape"], info["dtype"])
    print(info["nbytes"] / 2**30, "GiB", info["lazy_supported"])
    print(info["axis_order"], info["axis_order_source"])
    print(info["calibration_sources"], info["calibration_notes"])
    print(info["center_px"], info["center_source"], info["rq_calibration"])
```

`print_info=True` prints all available fields and still returns the dictionary.
`nbytes` counts the effective uncompressed numerical array, not peak RAM or
space required by undo payloads. For pre-v7.3 MATLAB files the class-based
estimate is marked `nbytes_is_estimate`. Only v7.3 supports native lazy MAT
access. Some external readers may read metadata or chunks during discovery.

## py4DSTEM DataCubes in HDF5

The native reader recognizes tagged py4DSTEM DataCubes in HDF5 and EMD.
One tagged 4D cube can be selected automatically even when the file also
holds auxiliary images. Multiple cubes require `hdf5_dataset`. Complete
axis labels are normalized to `(Ry, Rx, Ky, Kx)` on eager and lazy reads.
External `Qy` and `Qx` labels mean `Ky` and `Kx` at this boundary only.

For example, a file labeled `(Rx, Ry, Qx, Qy)` uses permutation
`(1, 0, 3, 2)`. The pattern returned by `source.get_dp(y, x)` corresponds
to `stored[x, y].T`. Even when both grids are square, a transpose changes
which physical position or peak is being measured.

```python
from fourdenoise import HyperData

data = HyperData("scan.hdf5")
mean_dp = data.get_dp(operation="mean")
semiangle_mrad = data.acquisition_metadata.get("convergence_semiangle_mrad")

with HyperData.open("scan.hdf5") as source:
    regional_mean = source.get_dp(y=(10, 20), x=(15, 30), operation="mean")
```

The acquisition record keeps the original `axis_names`, `source_shape`,
`axis_order` and optional convergence semiangle in milliradians. Compatible
calibration fields are imported from the selected cube's calibration bundle
or uniform axis vectors. Unequal detector spacing cannot be represented by
a single reciprocal scale; inspect the notes before using calibrated radii.
Detector offsets and acquisition angles are not a beam fit or R/Q calibration.

**Migrating an existing analysis:** remove any manual transpose that the
reader now performs. To reproduce an older storage-order workflow, pass
`axis_order=(0, 1, 2, 3)` to `HyperData`, `HyperData.open` or
`HyperData.inspect`. That explicit override assigns axis roles; it does
not verify the physical orientation. Plain unlabeled HDF5 and NumPy arrays
retain their stored order. Partial or conflicting recognized labels need
an explicit permutation. A saved `.4denoise` already has an analysis layout,
so it cannot be reinterpreted with `axis_order`.

## Raw Detector Data

For a binary file with known layout, provide the full stored shape and dtype:

```python
from fourdenoise import HyperData

data = HyperData(
    "scan.raw", raw_shape=(Ry, Rx, Ky, Kx),
    raw_dtype=">u2", raw_order="C",
)
```

Here `>u2` means big-endian unsigned 16-bit data; use the dtype of your
actual detector file. With an explicit `raw_shape`, detector rows are not
trimmed unless you set `raw_trim_meta=True` and `raw_trim_dims=(Ky, Kx)`.
The [case-study scan](../case-studies/3d-strain-mapping.md) uses float32
data with two stored metadata rows. Rectangular scans need an explicit
`raw_shape`; otherwise the legacy float32 EMPAD reader infers a square scan.

## Acquisition Metadata

For `.raw` files, `HyperData` looks for **legacy EMPAD XML** files in the same
directory by default. A sidecar must explicitly name the raw file; its XML
filename need not match the raw filename. This native sidecar loader does not
interpret other XML families. Optional RosettaSciIO readers have a separate
[axis-calibration and vendor-metadata path](#calibration-and-metadata).

```python
data = HyperData("scan_x256_y256.raw")  # metadata_path="auto" is the default
print(data.metadata_summary())

# Select a sidecar explicitly if several XML files describe the same raw file.
data = HyperData("scan_x256_y256.raw", metadata_path="acquisition.xml")
angle = data.acquisition_metadata.get("scan_rotation_deg")
voltage = data.acquisition_metadata.get("accelerating_voltage_V")
```

Multiple matching sidecars raise an error listing the candidates. Explicit
paths are resolved from the working directory. A malformed sidecar warns and
is skipped in auto mode; an explicitly selected malformed or unsupported XML
raises an error. Imported acquisition scan dimensions must match the loaded
scan, or the pattern count for a 3D stack. This metadata import does not change
the raw shape, dtype, storage order, or trimming rules described above.
Use `metadata_path=None` to disable external sidecar loading.

The dictionary stores the acquisition timestamp, software version, acquired
`scan_shape` in `(Ry, Rx)` order, scan rotation in degrees, accelerating voltage
in volts, nominal camera length and field of view in meters, and available
exposure information. Missing fields are absent, not zero. Unlabelled EMPAD
exposure units remain unknown. The recorded FOV scale factor is retained but
not applied to infer a scan-pixel size.

`source_path` and `source_sha256` identify the XML source. `field_sources`
records original values, source units, and conversions; `raw_metadata`
preserves the parsed XML tree, including fields the reader does not normalize.
Metadata can contain instrument names and original filesystem paths; review
it before sharing a saved dataset.

**Acquisition settings are not verified calibration.** In particular,
`scan_rotation_deg` does not populate `rq_calibration`, and nominal camera
length or field of view does not set pixel calibration. Explicit user
calibrations remain unchanged. An angle such as the case-study acquisition's
87.276-degree scan setting is not, by itself, a measured detector-to-scan
rotation.

Acquisition metadata describes the **original experiment**, so its recorded
scan shape stays unchanged after cropping, resizing, unfolding, or axis
flips. Derived `HyperData` objects have independently copied metadata;
their current dimensions are in `data.shape` and `data.scan_shape`.

NumPy and generic HDF5 exports do not automatically inherit nearby raw-file
sidecars. You can explicitly attach an XML to an unchanged exported array
(the scan-shape check still applies), or supply a descriptive dictionary:

```python
data = HyperData(array, acquisition_metadata={"experiment": "sample A"})
```

For already cropped/processed arrays, pass a copy of their source object's
`acquisition_metadata` rather than attaching an XML whose full-scan shape no
longer matches. A supplied dictionary takes precedence over saved acquisition
metadata and cannot be combined with an explicit `metadata_path`.

`.save()` retains this record. Reloading a saved HyperData file, including
with `metadata_path=None`, restores embedded acquisition metadata without
requiring the original XML. HDF5 chunks and streamed polar transforms also
preserve it. Older saved files without this field load with an empty dictionary.

## Disk-Backed Sources and Large Files

`HyperData(path)` loads a selected dataset eagerly. Use `HyperData.open(path)`
instead when a nonempty 3D stack or 4D scan should stay on disk. It returns a
read-only `DiffractionSource` inside a `with` block. Supported sources are
memory-mapped `.npy` and `.raw` arrays, generic `.h5` / `.hdf5` / `.hdf` files,
tagged py4DSTEM `.emd`, MATLAB v7.3 (`mat_variable`), and saved
`.4denoise` files. Pass the same `raw_shape`, `raw_dtype`, `raw_order` and
trimming options to `inspect`, `open` and the eager constructor. Older
MAT files can be inspected and loaded eagerly but not opened lazily.
Other microscopy formats can use the optional RosettaSciIO backend below;
use `open(...).load()` to bring those files into RAM.

When generic HDF5 has multiple datasets, pass `hdf5_dataset="/entry/data"`.
Saved HyperData files automatically use `/array`. NumPy files contain one
array and do not accept an HDF5 dataset selector. Object arrays, `.npz`
archives, empty arrays and dimensions other than 3D/4D are rejected.

```python
with HyperData.open("experiment.h5") as source:
    print(source.shape, source.dtype, source.nbytes)  # no detector pixels read
    print(source.metadata)  # independent descriptive/calibration record
    pattern = source.get_dp(0, 0)  # 4D scan position
    mean_pattern = source.get_dp(operation="mean", working_memory_mb=64)
    regional_std = source.get_dp(
        y=(10, 30), x=(20, 50), operation="std", working_memory_mb=64,
    )
    for scan_slices, block in source.iter_chunks((16, 16), working_memory_mb=64):
        print(scan_slices, block.shape)
```

`HyperData.open_hdf5()` uses this same source interface and remains available
for HDF5-specific workflows. Both entry points close their owned resource
when leaving the `with` block, including on exceptions. `source.close()` is
also safe to call explicitly and repeatedly. Subsequent reads raise an error;
already returned patterns and blocks remain usable because they own their
data. Their modifications cannot write back to the original file.

Each block is an in-memory `HyperData`; operations on one block do not
automatically process the rest of the source. A 3D stack uses one pattern
index and a scalar or one-tuple chunk size; it does not invent a 2D scan grid.
For 4D chunks, `real_origin` accounts for the chunk's position in the original
scan, including signed or unequal axis spacing. `chunk_shape` is a maximum:
the working-memory budget can reduce it. Do not collect all chunks into a
list for a dataset too large to fit in RAM.

The reader's `get_dp()` also supports Boolean scan masks, calibrated scan
limits, and mean/std/min/max reductions using the same bounded reducer as
in-memory `HyperData`. Returned patterns retain saved detector calibration
and geometry and remain usable after the reader closes. Exact median is
explicitly rejected on this bounded reader; load data into `HyperData` when
an exact, potentially memory-intensive median is required.

Generic HDF5 and NumPy files have no assumed calibration. Set it explicitly
when opening, without modifying the file:

```python
with HyperData.open(
    "experiment.npy",
    real_units="nm", real_conv_factor=(2.0, 3.0), real_origin=(10.0, 20.0),
    reciprocal_units="mrad", reciprocal_conv_factor=0.5,
) as source:
    calibrated_pattern = source.get_dp(14.0, 29.0, selection_units="calibrated")
```

Specify both units and conversion factor for a domain. Saved HyperData files
restore their calibration and acquisition, R/Q, beam, polar and cepstral
records automatically; explicit calibration pairs override stored pairs only
in returned objects. Original acquisition metadata remains descriptive.
Cartesian beam metadata retains its pixel center/radius and updates its
calibrated labels when detector calibration is overridden. Reciprocal
calibration overrides are rejected for saved polar/cepstral data, because
those transformed axes have their own coordinate records; omit the overrides
to preserve the saved coordinate system.

### Streamed Virtual Images

Integrate a detector over a complete 4D scan while keeping the diffraction
patterns on disk. This works for native NumPy/HDF5 sources and the optional
RosettaSciIO backend:

```python
with HyperData.open("processed.4denoise") as source:
    image = source.virtual_image(
        annulus=(10, 35), detector_units="pixels",
        working_memory_mb=64, show=False,
    )

# The returned RealSpace owns its scan-sized array and keeps scan calibration.
image.show(axis_units="auto")
```

The inputs and display options match `HyperData.virtual_image()`. Choose one
of an annulus, a disk (or union of disks) using `radius` and `centers`, or a
Boolean/signed/fractional detector `mask`. `detector_units="auto"` uses saved
reciprocal calibration when available; specify `"pixels"` for pixel radii and
positions. `axis_units` chooses real-space image units; `units` chooses the
optional mean-detector preview units. Polar data accepts radial annuli and
wrapped angular `theta_range`, but not Cartesian disks.

The detector is built once, then basic scan blocks are integrated in a single
pass. Both eager and streamed methods use at least float64 products/sums,
without a full-size weighted tensor. `plot_mask=True` or
`return_detector=True` accumulates the mean diffraction pattern in that same
pass; otherwise no mean is computed. The latter returns
`(image, masked_mean_detector)`; polar detectors retain their coordinate record.
Overlapping disks count each pixel once, weights are not normalized, and
NaN/Inf propagate like ordinary NumPy multiplication/sums.
Complex amplitudes are rejected; supply real-valued intensities.

`working_memory_mb` bounds numerical input/work buffers (default 256 MiB).
Rosetta sources also reserve one declared reader chunk. The compact returned
scan image, detector construction, metadata, caches and visualization are
outside that budget. An insufficient budget raises before pixel reads. A
3D stack is rejected: folding it into a 2D scan requires an explicit scan shape.

### Explicit Full Loading

```python
with HyperData.open("processed.4denoise") as source:
    # Deliberately allocate the complete numerical array, capped here at 4 GiB.
    data = source.load(max_memory_mb=4096, working_memory_mb=64)

# Independent HyperData remains usable after source closure.
denoised = data.denoise("median", domain="reciprocal", window_size=3)
```

`load()` preserves dtype and saved metadata, including unfolding undo data.
Opening a source does **not** read large undo payloads; they are deferred until
full loading. Partial chunks do not carry those payloads and cannot undo a
full-source traversal. `source.has_unfold_metadata` reports their presence.

`max_memory_mb` caps the numerical output allocation and fails before pixel
reads if too small. None allows full loading without a size cap.
`working_memory_mb` separately bounds temporary numerical read/copy buffers
or reduction workspaces (256 MiB by default). Metadata, preserved undo values,
OS/HDF5 caches, allocator overhead and objects retained by the caller are
excluded; these options are not a process-RAM limit. NumPy memory mapping
also does not prevent the OS from caching pages while data is processed.

Disk-backed **loading** is not lazy execution of every analysis method. A
source has no public `array` and rejects implicit NumPy conversion; use
`get_dp`, `virtual_image`, `iter_chunks`, or explicit `load`. Global tensor decompositions still
require a full in-memory input, not independent chunk-by-chunk fitting.

## RosettaSciIO Microscopy Formats

Install the optional backend into the environment used by your notebook:

```bash
python -m pip install -e ".[rosetta]"
```

RosettaSciIO readers provide data, axes and metadata through a
[common reader interface](https://hyperspy.org/rosettasciio/api/index.html).
4Denoise currently enables lazy-capable plugins for Digital Micrograph,
EMD/DE5, HyperSpy, EMPAD, FEI, MRC, Blockfile, Ripple, Quantum Detector,
TIFF, TVIPS and NumPy. This is a curated initial subset, not a promise to
read every RosettaSciIO format, every vendor variant, or 2D images. Reader
errors are not hidden and unsupported lazy readers have no eager fallback.

### Reader Support and Validation Boundary

Reader availability is distinct from independent acquisition validation:

| Path | Current evidence | What is not implied |
| --- | --- | --- |
| Native NumPy, generic HDF5, saved HyperData | Regression tests cover slicing, reductions, metadata, streamed transforms, and peak extraction | Generic HDF5 attributes are not automatically understood as vendor calibration |
| Native tagged py4DSTEM DataCubes | Labeled-axis regression fixtures and read-only comparisons with stored detector pixels from eight 4 GiB HDF5 exports; a virtual image and Braggness were checked against direct sums and residuals on sampled patterns | Verifies the reader's interpretation of those labels, not the microscope orientation, beam center or physical scale |
| Rosetta EMD, HyperSpy, Ripple | Optional tests exercise the actual installed reader/writer plugins and generated fixtures | Every instrument-specific variant has not been validated |
| Experimental mini data through NumPy and generated EMD | Streamed peaks agree with the eager detector; disk-output and metadata paths have been smoke-tested | The generated EMD is not an original microscope acquisition |
| Other enabled lazy plugins | Registry/adapter contracts are covered, including selection, axes, ownership, and budgets | Digital Micrograph, EMPAD, FEI, MRC, Blockfile, Quantum Detector, TIFF, and TVIPS acquisitions still need file-specific verification |

For an original acquisition, verify the dataset, y/x ordering, detector
orientation, dtype/value range, representative patterns, and calibration
against the acquisition software or a trusted reference. Record the reader
version and options. Preserved metadata and a successful file open alone do
not establish physical calibration. A 2D image, unsupported signal layout,
or eager-only plugin remains outside this source interface.

### Open a Microscopy Source

```python
with HyperData.open("scan.dm4") as source:
    print(source.shape, source.dtype, source.reader_chunk_nbytes)
    print(source.reader_metadata["axes"])
    mean_pattern = source.get_dp(operation="mean", working_memory_mb=64)
    # Explicitly load everything only when RAM permits it.
    data = source.load(max_memory_mb=4096, working_memory_mb=64)
```

`backend="auto"` prefers native NumPy, raw, MAT and HDF5 readers. An
`.emd` file with a native py4DSTEM cube uses that reader; other `.emd`
variants use the optional backend. For a different vendor layout, explicitly
choose a RosettaSciIO reader rather than assuming a generic HDF5 array:

```python
with HyperData.open("vendor.hdf5", backend="rosetta", reader="hspy") as source:
    pattern = source.get_dp(0, 0)
```

`reader` accepts a registered plugin name, alias, or module suffix, such as
`"emd"` or `"digitalmicrograph"`. Ambiguous extensions report candidate
readers instead of selecting one silently. `backend="native"` forbids
Rosetta dispatch. Existing `open_hdf5()` remains a native-only entry point.

### Dataset and Axis Selection

Rosetta may return several datasets, including thumbnails. Only nonempty
numeric 3D/4D arrays are candidates. One suitable array is selected
automatically; multiple candidates raise an error listing every returned
dataset's original index, title, shape, dimensionality and dtype. Pass
`dataset=1` or `dataset="unique title"` to choose. Indices refer to the full
reader result list, including thumbnails, not a renumbered candidate list.
`hdf5_dataset` is for native HDF5; Rosetta plugin selectors such as
`dataset_path` belong in `reader_kwargs` when supported.

Axis dictionaries are interpreted using `index_in_array`, not their list
order. Automatic mapping requires explicit `Ry/Rx/Ky/Kx` labels (including
external Q aliases), or clear navigation/signal roles plus y/x names.
Ambiguous axes raise an error showing
their labels and navigation flags. Confirm the raw storage layout before
specifying `axis_order`; do not assume row-major storage proves a physical
y/x assignment.

```python
# Only for a confirmed original layout (Rx, Ry, Kx, Ky):
with HyperData.open("scan.emd", axis_order=(1, 0, 3, 2)) as source:
    data = source.load(max_memory_mb=4096)
```

The permutation lists original array indices in target
`(Ry, Rx, Ky, Kx)` or `(N, Ky, Kx)` order. Reordering happens on selected
blocks; it never requires transposing or loading the complete source.
Both source and in-memory `get_dp()` selections default to pixel indices,
including after `load()`. Request `selection_units="calibrated"` for physical
scan coordinates, or `"auto"` to use calibration when available. Display
`axis_units="auto"` is separate and does not change selection units.

### Calibration and Metadata

Uniform, compatible spatial scan units and signed axis spacings/offsets are
imported into `real_units`, `real_conv_factor` and `real_origin`. Common length
units can be converted between the two scan axes. Isotropic reciprocal-space
pixel-size magnitudes in inverse-length or angular units are imported as one
positive `reciprocal_conv_factor`. Unsupported units, nonlinear axes and
unequal detector pixel scales warn and remain descriptive; supply explicit
calibration overrides if appropriate.

Detector offsets and spacing signs are preserved in the original axis record,
but are **not** assumed to locate the central beam or define an R/Q transform.
Diffraction display coordinates retain 4Denoise's centered, y-up Cartesian
convention. Use alignment or explicit beam metadata to establish a beam
center, and independent R/Q calibration to establish the scan/detector frame.

Original axes, normalized reader metadata and vendor metadata are archived in
`acquisition_metadata`, along with reader/version, original dataset index,
source shape, applied permutation and calibration notes. The archive preserves
slash-containing vendor keys, numeric arrays, binary strings and timestamps
without pickle, and survives full loading and `.save()`/reload.

```python
from fourdenoise import unpack_reader_metadata

reader_record = unpack_reader_metadata(data.acquisition_metadata)
original_axes = reader_record["axes"]
vendor_metadata = reader_record["original_metadata"]
```

`source.reader_metadata` provides the same decoded defensive copy. Metadata
decoding works for saved files even when the optional RosettaSciIO/Dask
packages are not installed. Original acquisition records are descriptive;
cropping or resizing does not rewrite the vendor's original axes.

### Active Calibration Versus Acquisition Records

Only verified interpretations should drive coordinates and numerical results:

| Record | Active interpretation |
| --- | --- |
| Uniform compatible scan axes | Import signed spacing and offsets as scan calibration/origin |
| Compatible isotropic detector axes | Import positive reciprocal sampling magnitude |
| Detector axis offset or a vendor field named `center` | Preserve descriptively; do not assume a beam center |
| Vendor scan, image, or instrument rotation | Preserve descriptively; do not automatically populate `rq_calibration` |
| Nominal camera length or field of view | Preserve available acquisition values; do not infer pixel calibration from these alone |

The current Rosetta adapter archives normalized and original metadata; it
does not promote arbitrary similarly named vendor fields into beam or R/Q
geometry. Native legacy EMPAD XML normalization is separate and retains its
field-level source records. Missing fields remain absent rather than becoming
zeros or guessed defaults.

Explicit unit/scale pairs on `HyperData.open(...)` override imported pairs
in returned objects; they do not edit the file or erase the original reader
archive. Alignment establishes current beam geometry, while a verified
`set_rq_calibration` or `compare_rq(...).apply()` establishes the R/Q frame.
Later geometric operations update current geometry without rewriting the
historical experiment. Review archived paths and instrument identifiers
before sharing a saved file.

### Lazy Reader Memory

Rosetta readers are always called with `lazy=True`. Selected Dask slices are
computed synchronously, not with unconstrained parallel readers. Nevertheless,
a small selection can read an entire upstream chunk. Inspect
`source.reader_chunk_nbytes`: its largest declared chunk is reserved before
4Denoise budgets managed copy/reduction arrays. A budget too small for that
chunk fails before selection computation. Prefer smaller plugin chunks when
the reader supports them:

```python
with HyperData.open(
    "scan.dm4", reader_kwargs={"chunks": (1, 1, 128, 128)},
) as source:
    mean_pattern = source.get_dp(operation="mean", working_memory_mb=64)
```

`reader_kwargs` is plugin-specific; 4Denoise controls `filename` and `lazy`
and rejects attempts to override them or request writable file/memory-map
modes. Automatic Dask chunking uses a 16 MiB
target during reader construction, but plugins may have fixed or stored
chunking. That target is not an allocation guarantee. Task graphs, decompression
and other library workspaces, metadata and OS caches remain outside the budget.
The source closes discoverable owned file handles, blocks all later reads, and
keeps returned patterns and chunks independent of those resources.

## Source-to-File Processing

Disk-backed sources also support [streamed peak extraction](peaks-and-strain.md#peak-extraction-from-disk-backed-sources)
with ragged coordinates, optional integrated intensities and incremental
numeric peak-file output. Peak files have their own schema. Use
`PeakDiagnostics.load` for maps only or `PeakScanResult.load` for all
peaks, not `HyperData(path)`.

An opened source can process a complete dataset into a saved `.4denoise`
file without a complete numerical input or output array in RAM. The same
interface applies to NumPy, native HDF5 and supported RosettaSciIO sources:

```python
with HyperData.open("experiment.dm4") as source:
    polar_path = source.to_polar(
        output_shape=(64, 360), destination="polar.4denoise",
        working_memory_mb=64, progress=True,
    )

with HyperData.open(polar_path) as polar_source:
    cartesian_path = polar_source.to_cartesian(
        output_shape="original", destination="cartesian.4denoise",
        working_memory_mb=64,
    )
```

Pass reader/dataset/axis-order options and calibration overrides to
`HyperData.open(...)`, not to each transform. The saved output retains
descriptive acquisition metadata, scan origin/calibration and applicable R/Q
records. Coordinate metadata follows the corresponding in-memory operation:
polar conversion creates radial/angular geometry, Cartesian conversion
restores its detector calibration, and resizing updates the affected axes.
No R/Q calibration or beam center is inferred from an unknown vendor field.

These methods **return paths**, not eager `HyperData` objects, and require
an explicit `destination`. Open the result with `HyperData.open(path)` for
bounded access; `HyperData(path)` intentionally loads it into RAM. Sources
remain open after the method returns or raises. The enclosing `with` block
still owns their lifetime, and neither pixels nor source metadata are mutated.

### Choose a Scan-Wide or Per-Pattern Operation

The destination always contains the full processed scan. The memory budget
changes the reads, not the meaning of a global statistic.

| Source method | Passes over pixels | Interpretation |
| --- | --- | --- |
| `clip`, `block_direct_beam`, `remove_bg`, `rotate_dps` | One | Applies the requested mask, fixed background or detector transform |
| `normalize("local")`, `standardize("local")` | One | A separate intensity scale for each pattern; constants become zero |
| `normalize("global")`, `standardize("global")` | Two | One set of extrema or moments across all positions, then writing |
| `alignment(method="com")` | One by default, two with diagnostics or scan-wide screening | Center of mass in the selected window |
| `alignment(method="disk")` | Two, plus one if computing a radius reference | Measure all centers, then apply the common crop and subpixel shifts |
| `denoise("median", window_size=(3, 3))` | One | Independent 2D filters, never 3D neighborhoods or a global decomposition |

```python
with HyperData.open("scan.hdf5") as source:
    aligned = source.alignment(
        method="disk", r_center=10, fit_radius=True, radius_range=(8, 12),
        search_radius=5, destination="aligned.4denoise", working_memory_mb=64,
    )

with HyperData.open(aligned) as source:
    scores = source.get_braggness(annulus=(15, 45), working_memory_mb=64)
    filtered = source.denoise(
        "median", window_size=(3, 3), destination="filtered.4denoise",
        working_memory_mb=64,
    )
```

Choose radii in detector pixels after inspecting the pattern. Passing an
explicit `radius_reference_dp` avoids the reference pass. If center storage
exceeds the budget, ordinary disk alignment recomputes centers during writing.
Review a sample first with `source.preview_alignment(n_samples=25, ...)`.
For `return_diagnostics=True` the return is `(path, diagnostics)`.
Diagnostics and explicit rejection require scan-wide fit storage. If it
cannot fit, increase the budget or omit these options rather than screening
each block independently. The saved dataset contains beam summary metadata,
not the per-position diagnostic arrays. See
[beam checks](visualization.md#preview-beam-alignment).
Use the resulting beam metadata for later detector placement. A 3D median,
BM4D, scan-domain filter or tensor decomposition requires an in-memory
`HyperData.denoise` call, not a series of independent block fits.

`to_polar`, `to_cartesian` and `remove_bg` process independent patterns.
`resize` uses global coordinates rather than resampling each block separately.
`working_memory_mb` defaults to 256 MiB and budgets
numerical buffers/interpolation work plus one declared Rosetta reader chunk.
For per-pattern transforms, an insufficient budget fails before reading the
probe. `chunk_shape` can further limit `to_polar` blocks. Metadata, caller-owned
arrays, allocator overhead and library/OS caches remain outside the budget;
this is not a process-RAM limit. Large library workspaces may need more RAM.

Writes use the normal metadata-preserving save schema and are atomic by
default. A failed atomic write removes its temporary sibling and leaves an
existing destination intact. Replacing a file requires `overwrite=True`.
The source itself, symlinks to it and hardlinks to it are invalid destinations.
Atomic replacement needs disk space for both old and new outputs.
`atomic=False` explicitly permits an incomplete destination after failure.

The HDF5-specific class methods remain available and delegate to this same
implementation. Use the source methods for format-independent workflows.

## Memory-Budgeted Resizing

`HyperData.resize()` and `RealSpace.resize()` use one tiled numerical engine:

```python
resized = data.resize(
    (64, 64), domain="real", method="area", working_memory_mb=64,
)
```

`area` averages overlapping pixel/scan bins, including fractional weights for
non-integer reductions. It preserves constant intensity, not total summed
counts. `linear` and `nearest` also support upsampling. Bins and interpolation
halos are defined in global coordinates, so changing the block size does not
introduce seams or change which neighboring diffraction patterns contribute.

Floating/complex outputs retain their dtype; averaging and linear interpolation
of integer/Boolean data produce float64. Accumulators use at least float64
precision. Nearest sampling and completely unchanged resizes retain the exact
source dtype/values, including large integers. Results own independent storage.

The default `working_memory_mb=None` uses a 256 MiB **temporary-array** budget.
Resident source and complete returned output arrays, allocator overhead, and
HDF5 caches are excluded. A budget cannot make a multi-GB output fit in RAM;
use the disk-output path instead. Too-small budgets raise an informative error
before allocating the complete output.

```python
with HyperData.open("experiment.h5") as source:
    saved_path = source.resize(
        (64, 64), domain="real", method="area", destination="resized.4denoise",
        working_memory_mb=64, progress=True,
    )
with HyperData.open(saved_path) as resized_source:
    mean_pattern = resized_source.get_dp(working_memory_mb=64)
```

The source and output stay on disk; output tiles are written directly to HDF5.
For a generic input with several arrays, specify `hdf5_dataset="/entry/data"`.
Saved HyperData inputs retain their calibration and acquisition/R-Q records;
generic inputs are not assumed to have calibration. Real-space spacing and
origin, beam/cepstral geometry, and polar radial/angular sampling receive the
same updates as in-memory resizing. Polar interpolation remains periodic for
full-circle data. Unfolding undo metadata is not attached to resized outputs.

Writes are atomic by default: failure leaves an existing destination intact
and removes the temporary file. Replacement requires `overwrite=True`; source
and destination must be different files. The return value is a path, not a
fully loaded `HyperData`. `HyperData(saved_path)` deliberately loads the whole
result into RAM. Atomic overwrites need space for both old and new outputs.

## Streamed Cartesian and Background Processing

Saved polar data can be converted without holding the full Cartesian output:

```python
with HyperData.open("polar.4denoise") as source:
    cartesian_path = source.to_cartesian(
        output_shape="original", destination="cartesian.4denoise",
        working_memory_mb=256,
    )
with HyperData.open(cartesian_path) as source:
    background_path = source.remove_bg(
        background_dp, bg_frac=0.8, a_min=None,
        destination="background-corrected.4denoise", working_memory_mb=64,
    )
```

The source's `to_cartesian()` requires saved polar metadata and uses the same radius,
angle, interpolation, support-fill and output-calibration rules as
`to_cartesian()`. None chooses `(2*n_r, 2*n_r)`; `"original"` uses its recorded
Cartesian canvas. The source's `remove_bg()` accepts a fixed 2D background matching the
diffraction axes, not a scan-shaped background stack. Estimate that background
explicitly first; inferred global/residual backgrounds are not recomputed on
independent blocks.

Both methods preserve global scan origin, acquisition and R/Q records, use
one optional outer progress bar, and return paths rather than full arrays.
The default is atomic publication with explicit `overwrite=True` for existing
destinations. An insufficient one-pattern workspace budget fails before the
probe transform. Coordinate/interpolation workspaces, conversion and input/
output blocks are budgeted; caller data/background, metadata, allocator
overhead and HDF5 caches are excluded. The estimate is conservative, so the
required minimum may exceed measured allocations. Use `HyperData.open()` for
bounded access to the saved result.

Only independent per-pattern transforms are streamed this way. Splitting
global tensor decompositions into independent chunks changes their mathematical
meaning and is deliberately not provided as an automatic denoising shortcut.

## Preserve the Scan Origin

For scan ranges, `get_dp`, `HyperData.crop` and `RealSpace.crop` select
pixel centers in the half-open physical interval `low <= coordinate < high`.
This is independent of whether the scan steps are positive or negative.
With a zero origin and a 0.1 nm step, `[0.3, 0.7)` selects indices 3 through
6 inclusive. A lower bound of 0.301 excludes index 3. Single calibrated
positions select the nearest pixel. Detector crops can instead resample
fractional pixel windows.

Changing `real_units` between recognized length units also converts a
nonzero `real_origin` unless explicitly supplied. You still specify the
new physical step. To use custom units or move the first scan position:

```python
data.set_real_scale("nm", (0.20, 0.15), real_origin=(2.0, 1.5))
```

For a `RealSpace` image, use `image.set_scale(..., origin=(2.0, 1.5))`.
Loading overrides follow the same convention. If the old and new units
cannot be converted, set the new origin explicitly instead of reusing a
number labeled in the wrong units.

## Change a Detector Calibration

Calibrate the Cartesian detector before transforming it. For example,
if one detector pixel corresponds to 0.025 inverse angstroms:

```python
data.set_reciprocal_scale("A^-1", 0.025)
pattern = data.get_dp(operation="mean")
print(pattern.units, pattern.conv_factor)
```

The setter changes the object in place, not the pixel values. A stored beam
stays at the same pixel center and radius; its physical labels are recomputed.
`data.clear_reciprocal_scale()` keeps the pixel geometry. The corresponding
single-pattern methods are `pattern.set_scale(...)` and `pattern.clear_scale()`.
Overriding both reciprocal calibration fields when reopening a Cartesian
`.4denoise` file follows the same rule. The acquisition record remains a
description of the source, not the current geometry.

Do not relabel a polar radius or a cepstral axis with a Cartesian calibration.
Return to Cartesian data first. For a saved unfolded tensor with a geometry
restore record, use `unfold(undo=True)` before changing the calibration;
otherwise undo would silently undo the new labels as well.

## Processing History

After a multistep operation, inspect the result rather than the original:

```python
processed = data.clip(a_min=0).normalize(method="local")
steps = processed.history(print_info=True)
print(steps[-1]["operation"], steps[-1]["parameters"])
processed.save("normalized.4denoise")
with HyperData.open("normalized.4denoise") as reopened:
    assert reopened.history() == steps
```

Each step has input and output shapes and dtypes. The first input is
`None`. For reordered data the load parameters include the original shape,
the applied axis order and how it was chosen. For unlabeled native NumPy
or HDF5 input, `"assumed storage order"` means the loader did not verify
the microscope axes. A later flip is a separate step. A streamed transform
records one step for the whole file with
`streamed=True`, not one per block. Copying, saving and reopening do
not append processing operations. Older 4Denoise files without a history
begin with a load record describing their stored calibration. Supplying
a different calibration when opening one adds a separate
`override_calibration` step. Both readers use the same backend names
in history, e.g. `numpy` for .npy and `hdf5` for .h5 and .hdf5.
Returned dictionaries are independent copies.

This is a compact summary, not a reproducible recipe. For example, it can
tell you the shape and dtype of a mask, not which positions were selected.
Keep the acquisition identifier, masks, reference patterns, environment
and analysis code separately. Direct writes to `data.array[...]` bypass
the history. A plot or a peak or strain result does not modify its input.
New structured peak results and peak files retain a snapshot of the input
steps under `metadata["source_history"]`. Older peak files lack that key.

## Save and Reopen

```python
data.save("processed.4denoise")
reopened = HyperData("processed.4denoise")
```

The save format retains calibration and supported object metadata. Saving
is atomic by default: on overwrite, the old and new files coexist briefly,
so ensure there is enough free disk space. Use `atomic=False` only if that
extra space is unavailable and a partial destination on failure is
acceptable. `requirements.lock.txt` contains machine-specific `file:///`
paths; use `environment.yml` or the editable install on another computer.
