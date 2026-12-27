"""Read-only diffraction sources, independent of in-memory analysis objects.

Backends supply shape, dtype, basic slicing and a resource-closing callback.
Object factories keep this module independent of the main fourdenoise import.
Opening a source never converts its complete array or reads unfolding payloads.
"""

from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from math import prod
from numbers import Integral
from pathlib import Path

import h5py
import numpy as np
from fourdenoise_axes import (
    _OrderedArray, _axis_names, _axis_permutation, _require_pattern_axes, _unfolded_axis_names,
)

from fourdenoise_geometry import (
    _beam_center_pixels, _recalibrated_beam, _recalibrated_origin, _real_spacing_pair,
    _polar_grid, _polar_spec, _rotation_plan,
)
from fourdenoise_io import (
    _HYPERDATA_HDF5_FORMAT, _checked_hyperdata_format_version,
    _decode_hdf5_value, _migrate_hyperdata_metadata, _read_hdf5_value,
    _select_hdf5_dataset, _hdf5_layout, _is_native_emd, _raw_layout, _mat_layout,
)
from fourdenoise_metadata import _load_acquisition_metadata, _validate_acquisition_shape
from fourdenoise_history import _history_calibration, _history_copy, _initial_history, _record
from fourdenoise_reductions import (
    _block_lengths, _diffraction_shape, _fast_scan_axis, _get_dp_array,
    _source_chunk_slices, _working_memory_bytes,
)
from fourdenoise_traversals import _clone_unfold_metadata
from fourdenoise_detectors import _virtual_image
from fourdenoise_braggness import _get_braggness
from fourdenoise_resampling import _interpolation_dtype, _normalize_resize_shape
from fourdenoise_intensity import _clip_mask
from fourdenoise_streaming import (
    _stream_alignment, _stream_intensity, _stream_resize, _stream_transform,
)
from fourdenoise_peaks import _get_source_peaks, _validate_peak_options


_SOURCE_METADATA_KEYS = (
    'real_units', 'real_conv_factor', 'real_origin', 'reciprocal_units',
    'reciprocal_conv_factor', 'polar_metadata', 'cepstral_metadata',
    'center_beam_metadata', 'rq_calibration', 'acquisition_metadata',
)


def _source_metadata(metadata, overrides, hyperdata_type, pattern_shape):
    """Validate calibrations without constructing an array-backed HyperData."""
    result = deepcopy(metadata)
    for domain in ('real', 'reciprocal'):
        unit_key, scale_key = f'{domain}_units', f'{domain}_conv_factor'
        if overrides.get(unit_key) is not None or overrides.get(scale_key) is not None:
            result[unit_key] = overrides.get(unit_key)
            result[scale_key] = overrides.get(scale_key)
        units, scale = result.get(unit_key), result.get(scale_key)
        if units is not None or scale is not None:
            result[unit_key], result[scale_key] = hyperdata_type._validate_scale(
                units, scale, domain,
            )
    result['real_origin'] = _recalibrated_origin(
        metadata.get('real_origin', (0.0, 0.0)), metadata.get('real_units'),
        result.get('real_units'), overrides.get('real_origin'),
    )
    if result.get('polar_metadata') is not None and result.get('cepstral_metadata') is not None:
        raise ValueError('Cepstral and polar coordinate metadata cannot be combined.')
    reciprocal_override = (
        overrides.get('reciprocal_units') is not None
        or overrides.get('reciprocal_conv_factor') is not None
    )
    if reciprocal_override:
        if result.get('polar_metadata') is not None or result.get('cepstral_metadata') is not None:
            raise ValueError(
                'Reciprocal calibration overrides require Cartesian diffraction axes; '
                'omit them for saved polar/cepstral data so its coordinate metadata remains valid.'
            )
        if result.get('center_beam_metadata') is not None:
            result['center_beam_metadata'] = _recalibrated_beam(
                result['center_beam_metadata'], pattern_shape, metadata.get('reciprocal_conv_factor'),
                result['reciprocal_units'], result['reciprocal_conv_factor'],
            )
    return result


def _source_header(path, backend, array, metadata, overrides, dataset_path=None, *,
                   stored_shape=None, saved=False, unfold=None, matlab_class=None):
    """Build a detached header. Historical file axes never relabel a processed save."""
    shape, dtype = tuple(array.shape), np.dtype(array.dtype)
    acquired = metadata.get('acquisition_metadata') or {}
    polar = metadata.get('polar_metadata')
    cepstral = metadata.get('cepstral_metadata')
    axes = (_unfolded_axis_names(unfold, len(shape)) if unfold is not None else
            _axis_names(len(shape), polar=polar is not None, cepstral=cepstral is not None))
    center = source = None
    if polar is not None:
        center = polar.get('cartesian_center', polar.get('center'))
        source = 'polar Cartesian origin'
    elif axes and axes[-2:] == ('Ky', 'Kx'):
        center, source = _beam_center_pixels(
            shape[-2:], metadata.get('center_beam_metadata'), metadata.get('reciprocal_conv_factor'),
        )
    formats = {'hdf5': 'HDF5', 'numpy': 'NumPy', 'raw': 'raw',
               'rosetta': 'RosettaSciIO', 'mat': 'MATLAB'}
    if saved:
        file_format = '4Denoise'
    elif path.suffix.lower() == '.mat' and backend == 'hdf5':
        file_format = 'MATLAB v7.3'
    else:
        file_format = acquired.get('format', formats[backend])
    provenance = {}
    for domain in ('real', 'reciprocal'):
        if overrides.get(f'{domain}_conv_factor') is not None:
            provenance[domain] = 'explicit'
        elif metadata.get(f'{domain}_conv_factor') is None:
            provenance[domain] = 'uncalibrated'
        elif saved:
            provenance[domain] = 'saved'
        else:
            provenance[domain] = acquired.get('calibration_sources', {}).get(domain, backend)
    storage = acquired if not saved else {}
    default_order = tuple(range(len(shape)))
    report = dict(
        filename=str(path.resolve()), format=file_format, backend=backend,
        dataset_path=dataset_path, shape=shape, dtype=str(dtype), nbytes=prod(shape) * dtype.itemsize,
        lazy_supported=(backend != 'mat' and len(shape) in (3, 4) and min(shape) > 0
                        and dtype.kind in 'biufc'),
        stored_shape=tuple(stored_shape or storage.get('source_shape', shape)),
        stored_axes=axes if saved else storage.get('axis_names'),
        effective_axes=axes, axis_order=storage.get('axis_order', default_order),
        axis_order_source=storage.get('axis_order_source', 'saved' if saved else 'assumed storage order'),
        real_units=metadata.get('real_units'), real_conv_factor=metadata.get('real_conv_factor'),
        real_origin=metadata['real_origin'], reciprocal_units=metadata.get('reciprocal_units'),
        reciprocal_conv_factor=metadata.get('reciprocal_conv_factor'),
        calibration_sources=provenance, calibration_notes=acquired.get('calibration_notes', []),
        center_px=center, center_source=source, rq_calibration=metadata.get('rq_calibration'),
        has_unfold_metadata=unfold is not None, reader_chunk_nbytes=getattr(array, 'reader_chunk_nbytes', 0),
    )
    if matlab_class:
        report.update(matlab_class=matlab_class, nbytes_is_estimate=True)
    if polar is not None:
        report['polar_metadata'] = polar
    if cepstral is not None:
        report['cepstral_metadata'] = cepstral
    if metadata.get('center_beam_metadata'):
        report['beam_radius_px'] = metadata['center_beam_metadata'].get('radius_px')
    if acquired:
        report['acquisition'] = {k: acquired[k] for k in (
            'format', 'source_path', 'dataset_path', 'source_shape', 'axis_names', 'axis_order',
            'scan_rotation_deg', 'convergence_semiangle_mrad', 'reader', 'reader_version',
            'real_axis_steps', 'real_axis_offsets', 'reciprocal_axis_steps', 'reciprocal_axis_offsets',
        ) if k in acquired}
    return deepcopy(report)


def _chunk_lengths(shape, chunk_shape, dtype, working_memory_mb, *, fast_axis=None):
    """Bound requested scan chunks by two explicit read/copy buffers."""
    n_scan_axes = len(shape) - 2
    if isinstance(chunk_shape, Integral) and not isinstance(chunk_shape, (bool, np.bool_)):
        lengths = (int(chunk_shape),) * n_scan_axes
    else:
        try:
            lengths = tuple(chunk_shape)
        except TypeError as exc:
            raise ValueError('chunk_shape must contain positive integers.') from exc
    if len(lengths) != n_scan_axes or any(
        not isinstance(length, Integral) or isinstance(length, (bool, np.bool_)) or length < 1
        for length in lengths
    ):
        raise ValueError(f'chunk_shape must contain {n_scan_axes} positive integer(s).')
    budget = _working_memory_bytes(working_memory_mb)
    pattern_bytes = prod(shape[-2:]) * np.dtype(dtype).itemsize
    max_patterns = budget // (2 * pattern_bytes)
    if max_patterns < 1:
        raise ValueError(
            'working_memory_mb is too small for one pattern and its copy; '
            f'need at least {2 * pattern_bytes} bytes.'
        )
    if fast_axis is not None:
        return _block_lengths(shape, max_patterns, lengths, fast_axis)
    lengths = [min(int(length), size) for length, size in zip(lengths, shape[:-2])]
    # Preserve rectangular blocks, reducing the largest requested axis first.
    while prod(lengths) > max_patterns:
        axis = max(range(n_scan_axes), key=lengths.__getitem__)
        other_size = prod(lengths[:axis] + lengths[axis + 1:])
        lengths[axis] = max(1, min(lengths[axis] - 1, max_patterns // other_size))
    return tuple(lengths)


class DiffractionSource:
    """Read-only, on-demand access to a nonempty 3D stack or 4D scan.

    Obtain a source with ``HyperData.open(...)`` inside a ``with`` block.
    Shapes follow ``(N, Ky, Kx)`` or ``(Ry, Rx, Ky, Kx)``. ``get_dp`` and
    ``iter_chunks`` return independent in-memory objects; ``load`` explicitly
    loads the complete dataset. There is deliberately no public ``array``
    property or implicit NumPy conversion. This is disk-backed reading, not
    a promise that all analysis or denoising methods execute lazily.

    ``to_polar``, ``to_cartesian``, ``resize`` and fixed ``remove_bg`` write
    directly to a distinct, metadata-preserving file and return its path.
    They borrow this source without closing it and never allocate a complete
    numerical output in RAM. Global tensor denoising is not implicitly chunked.

    ``metadata`` returns a defensive copy of descriptive/calibration records.
    Large unfolding undo payloads are deferred until ``load`` and are not
    attached to partial chunks. ``has_unfold_metadata`` reports their presence
    without reading them. Generic HDF5 and NumPy files have no assumed
    calibration; provide calibration explicitly when opening them.

    The source owns its file handle or memory map. Closing it is idempotent,
    prevents further reads, and does not invalidate already returned objects.
    Shape, dtype and copied metadata remain inspectable after closing.
    """

    def __init__(self, dataset, hyperdata_type, reciprocal_type, *, metadata=None,
                 backend, filename, dataset_path=None, close_callback,
                 unfold_loader=None, real_type=None, unfold_axes=None, saved_history=None,
                 load_overrides=None, load_settings=None):
        self._shape = _diffraction_shape(dataset)
        self._dtype = np.dtype(dataset.dtype)
        self._dataset = dataset
        self._hyperdata_type = hyperdata_type
        self._reciprocal_type = reciprocal_type
        self._real_type = real_type
        self._metadata = deepcopy(metadata or {})
        calibration = _history_calibration(self._metadata)
        history_backend = backend
        if load_overrides is not None:
            history_backend = '4denoise'
        elif backend == 'hdf5' and Path(filename).suffix.lower() == '.mat':
            history_backend = 'mat'
        self._history = _initial_history(
            self._shape, self._dtype, saved=saved_history,
            backend=history_backend,
            parameters=dict(calibration, **(load_settings or {})),
            acquisition=self._metadata.get('acquisition_metadata') if load_overrides is None else None,
        )
        if load_overrides and any(v is not None for v in load_overrides.values()):
            self._history = _record(self._history, 'override_calibration', calibration, self._shape, self._dtype)
        self._backend = backend
        self._filename = str(Path(filename).resolve())
        self._dataset_path = dataset_path
        self._close_callback = close_callback
        self._unfold_loader = unfold_loader
        self._has_unfold_metadata = unfold_loader is not None
        self._unfold_axes = unfold_axes
        self._closed = False

    @property
    def shape(self):
        """Complete stored shape, available without reading pixels."""
        return self._shape

    @property
    def ndim(self):
        """Number of array axes: three for a stack, four for a scan."""
        return len(self.shape)

    @property
    def axis_names(self):
        """Names in analysis order, not the underlying storage order."""
        if self.has_unfold_metadata:
            return self._unfold_axes
        return _axis_names(self.ndim, polar=self._metadata.get('polar_metadata') is not None,
                           cepstral=self._metadata.get('cepstral_metadata') is not None)

    @property
    def dtype(self):
        """Stored NumPy dtype, including its byte order."""
        return self._dtype

    @property
    def nbytes(self):
        """Uncompressed numerical-array size, excluding metadata and overhead."""
        return prod(self.shape) * self.dtype.itemsize

    @property
    def scan_shape(self):
        """Leading scan axes, without inventing a 2D layout for 3D stacks."""
        return self.shape[:-2]

    @property
    def pattern_shape(self):
        """Detector axes ``(Ky, Kx)``."""
        return self.shape[-2:]

    @property
    def real_shape(self):
        """2D scan shape for 4D data; None for a 3D stack."""
        return self.scan_shape if self.ndim == 4 else None

    @property
    def backend(self):
        """Storage backend: ``'hdf5'``, ``'numpy'`` or ``'rosetta'``."""
        return self._backend

    @property
    def filename(self):
        """Absolute source-file path."""
        return self._filename

    @property
    def dataset_path(self):
        """HDF5 path, Rosetta result index label, or None for NumPy files."""
        return self._dataset_path

    @property
    def reader_chunk_nbytes(self):
        """Largest declared lazy reader chunk; zero for native direct slicing.

        RosettaSciIO may read a complete Dask chunk even for a small selection.
        Its size is reserved separately from 4Denoise's read/reduction buffers.
        Task graphs, compression/library workspaces and OS caches are not
        covered by this estimate or by a process-RAM guarantee.
        """
        return int(getattr(self._dataset, 'reader_chunk_nbytes', 0))

    @property
    def reader_metadata(self):
        """Independent decoded Rosetta axes/metadata, or None for other records."""
        from fourdenoise_rosetta import unpack_reader_metadata
        return unpack_reader_metadata(self._metadata.get('acquisition_metadata') or {})

    @property
    def metadata(self):
        """Independent metadata copy, excluding deferred unfolding payloads."""
        return deepcopy(self._metadata)

    def history(self, *, print_info=False):
        """Return a copy of processing steps without reading diffraction pixels.

        The optional printed summary matches HyperData.history. Saving a
        streamed result appends one full operation in the output, not one
        event per block. Opening a file never changes its history.
        """
        return _history_copy(self._history, print_info)

    @property
    def real_units(self):
        """Stored or explicitly supplied scan-axis units."""
        return self._metadata.get('real_units')

    @property
    def real_conv_factor(self):
        """Scan spacing, either scalar or signed ``(y, x)`` units per pixel."""
        return self._metadata.get('real_conv_factor')

    @property
    def real_origin(self):
        """Calibrated scan coordinate at pixel ``(0, 0)``."""
        return self._metadata.get('real_origin', (0.0, 0.0))

    @property
    def reciprocal_units(self):
        """Stored or explicitly supplied detector-axis units."""
        return self._metadata.get('reciprocal_units')

    @property
    def reciprocal_conv_factor(self):
        """Positive detector spacing in units per pixel."""
        return self._metadata.get('reciprocal_conv_factor')

    @property
    def has_unfold_metadata(self):
        """Whether a full load can restore saved unfolding undo metadata."""
        return self._has_unfold_metadata

    @property
    def closed(self):
        """Whether the owned disk resource has been closed."""
        return self._closed

    def _require_open(self):
        if self.closed:
            raise RuntimeError('The diffraction source is closed; use it inside the with block.')

    def _reader_working_memory(self, working_memory_mb):
        """Reserve one serial lazy IO chunk before budgeting managed arrays."""
        if not self.reader_chunk_nbytes:
            return working_memory_mb
        budget = _working_memory_bytes(working_memory_mb)
        remaining = budget - self.reader_chunk_nbytes
        if remaining < 1:
            raise ValueError(
                f'working_memory_mb cannot hold the reader chunk ({self.reader_chunk_nbytes} bytes). '
                'Increase the budget or use smaller reader_kwargs chunks if the plugin supports them.'
            )
        return remaining / 1024 ** 2

    def __array__(self, dtype=None, copy=None):
        """Reject implicit materialization; call load explicitly instead."""
        raise TypeError('A DiffractionSource cannot be converted implicitly; call source.load() explicitly.')

    def close(self):
        """Close the owned resource once; returned data remains independent."""
        if not self.closed:
            self._closed = True
            self._unfold_loader = None
            self._close_callback()

    def get_dp(self, y=None, x=None, mask=None, operation=None,
               selection_units='pixels', *, working_memory_mb=None):
        """Read a pattern or perform a bounded scan reduction on disk.

        Accepts the same pixel/calibrated scan selections and masks as
        ``HyperData.get_dp``. Supported reductions are mean, std, min and max;
        random selection is supported too. Exact median is rejected because
        it is not bounded-memory. ``working_memory_mb`` budgets reduction
        arrays, not OS caches or process RAM. The returned ReciprocalSpace
        owns its data, so edits never change the source file.
        """
        self._require_open()
        _require_pattern_axes(self.axis_names, 'get_dp')
        effective_memory = self._reader_working_memory(working_memory_mb)
        selected_operation = y if isinstance(y, str) and x is None and operation is None else operation
        if selected_operation == 'random':
            effective_memory = working_memory_mb
        pattern = _get_dp_array(
            self._dataset, y, x, mask, operation, selection_units=selection_units,
            real_units=self.real_units, real_conv_factor=self.real_conv_factor,
            real_origin=self.real_origin, working_memory_mb=effective_memory,
            allow_median=False,
        )
        return self._reciprocal_type(
            np.array(pattern, copy=True), units=self.reciprocal_units,
            conv_factor=self.reciprocal_conv_factor,
            polar_metadata=self._metadata.get('polar_metadata'),
            cepstral_metadata=self._metadata.get('cepstral_metadata'),
            center_beam_metadata=self._metadata.get('center_beam_metadata'),
        )

    def virtual_image(self, annulus=None, *, radius=None, centers=None,
                      center=None, include_outer=False, polar_weighting='samples',
                      mask=None, theta_range=None, detector_units='auto',
                      axis_units='auto', vmin=None, vmax=None, grid=True,
                      num_div=10, plot_mask=False, grid_color='black', axes=True,
                      return_detector=False, title='Virtual Detector Image',
                      units='auto', mask_cmap='turbo', mask_vmin=None,
                      mask_vmax=None, mask_power=1, mask_log_scale=True,
                      mask_show_kwargs=None, ring_color='green', ring_alpha=0.3,
                      show=True, working_memory_mb=None):
        """Integrate a virtual detector without loading the complete 4D scan.

        By default a Cartesian annulus uses the stored beam, then the midpoint.
        Use a pixel pair or ``center='midpoint'`` to override it. Annuli use
        ``inner <= r < outer`` unless ``include_outer=True``. On polar data
        ``polar_weighting='area'`` integrates cell area instead of samples.
        Detector definitions, units and display options
        are the same as :meth:`fourdenoise.HyperData.virtual_image`: specify exactly one
        of ``annulus=(inner, outer)``, ``radius`` with ``centers``, or a real
        Boolean/signed/fractional detector ``mask``. Overlapping disks count
        once. Polar data supports annuli, wrapped ``theta_range`` or masks,
        but not Cartesian disks. Radii in polar pixel mode refer to original
        Cartesian-pixel distances, not row indices.

        ``detector_units='auto'`` uses reciprocal calibration if available;
        choose ``'pixels'`` explicitly for pixel radii/positions. ``axis_units``
        chooses real-space display units, while ``units`` chooses detector
        preview units. All other visualization options follow HyperData's
        method, including the optional unmasked mean-pattern overlay.

        Return a fully owned :class:`fourdenoise.RealSpace` image with scan calibration,
        spacing and origin. It remains usable after the source closes. With
        ``return_detector=True``, also return the masked mean detector image
        (ReciprocalSpace, or polar HyperData). Mean patterns are accumulated
        in the same read pass only when requested by this option or plot_mask.

        ``working_memory_mb`` budgets numerical input/work buffers (default
        256 MiB), reserving one declared Rosetta reader chunk too. It excludes
        the returned scan-sized image, detector construction, metadata,
        library/OS caches and plotting; it is not a process-RAM limit. A budget
        too small for one pattern raises before pixel reads. Products and sums
        use at least float64 precision; source data/dtype is never modified.
        NaN/Inf propagate according to ordinary NumPy multiplication/sums.
        Complex amplitudes are rejected; supply real-valued intensities.
        3D stacks are rejected because they have no defined 2D scan grid.

        Examples
        --------
        >>> with HyperData.open('scan.hdf5') as source:
        ...     image = source.virtual_image(
        ...         annulus=(10, 35), detector_units='pixels',
        ...         working_memory_mb=64, show=False,
        ...     )
        >>> image.show()
        """
        self._require_open()
        _require_pattern_axes(self.axis_names, 'virtual_image')
        if self._real_type is None:
            raise RuntimeError('Obtain virtual-image sources through HyperData.open().')
        geometry = {
            key: self._metadata.get(key) for key in (
                'reciprocal_units', 'reciprocal_conv_factor', 'polar_metadata',
                'center_beam_metadata', 'cepstral_metadata',
            )
        }
        return _virtual_image(
            self._dataset, annulus, radius=radius, centers=centers, mask=mask,
            center=center, include_outer=include_outer, polar_weighting=polar_weighting,
            theta_range=theta_range, detector_units=detector_units,
            axis_units=axis_units, vmin=vmin, vmax=vmax, grid=grid,
            num_div=num_div, plot_mask=plot_mask, grid_color=grid_color,
            axes=axes, return_detector=return_detector, title=title, units=units,
            mask_cmap=mask_cmap, mask_vmin=mask_vmin, mask_vmax=mask_vmax,
            mask_power=mask_power, mask_log_scale=mask_log_scale,
            mask_show_kwargs=mask_show_kwargs, ring_color=ring_color,
            ring_alpha=ring_alpha, show=show,
            working_memory_mb=self._reader_working_memory(working_memory_mb),
            geometry=geometry,
            real_factory=partial(
                self._real_type, units=self.real_units,
                conv_factor=self.real_conv_factor, origin=self.real_origin,
                quantity='Virtual detector signal',
            ),
            reciprocal_factory=partial(
                self._reciprocal_type, units=self.reciprocal_units,
                conv_factor=self.reciprocal_conv_factor,
                polar_metadata=self._metadata.get('polar_metadata'),
                cepstral_metadata=self._metadata.get('cepstral_metadata'),
                center_beam_metadata=self._metadata.get('center_beam_metadata'),
            ),
            polar_factory=partial(
                self._hyperdata_type,
                polar_metadata=self._metadata.get('polar_metadata'),
            ),
        )

    def get_braggness(self, annulus=(18.0, 50.0), *, center=None, sigma=2.0,
                      top_pixels=50, denominator_floor=1.0, scan_mask=None,
                      nonfinite='raise', progress=False, include_outer=False,
                      working_memory_mb=None):
        """Return Bragg contrast and validity maps without loading the dataset.

        Geometry, units (detector pixels) and nonfinite handling are identical
        to :meth:`fourdenoise.HyperData.get_braggness`. The optional Boolean
        ``scan_mask`` selects scan positions, not detector pixels. False entries
        are not requested from the reader. ``working_memory_mb`` bounds managed
        temporary arrays, excluding the returned maps and library caches.
        """
        self._require_open()
        _require_pattern_axes(self.axis_names, 'get_braggness')
        return _get_braggness(
            self._dataset, self._metadata, self._hyperdata_type._braggness_result_type, annulus,
            center=center, sigma=sigma, top_pixels=top_pixels,
            denominator_floor=denominator_floor, scan_mask=scan_mask,
            nonfinite=nonfinite, progress=progress, include_outer=include_outer,
            working_memory_mb=self._reader_working_memory(working_memory_mb),
        )

    def get_peaks(self, radius, min_distance, trench_width=1.0, kernel_amp=1.0,
                  trench_amp=-0.5, threshold_abs=1.0, threshold_rel=None,
                  r_range=None, n_fold=None, sym_mode='none', sym_tolerance_px=2.0,
                  center_tolerance_px=2.0, orbit_min_fraction=0.5, reorder=False,
                  real_mask=None, center=None, *, intensity_radius=None,
                  coords_units='pixels', working_memory_mb=None, chunk_size=None,
                  destination=None, overwrite=False, atomic=True, progress=True):
        """Detect peaks in Cartesian patterns without loading the whole scan.

        Detection options have the same pixel meanings as
        :meth:`fourdenoise.HyperData.get_peaks` and use its existing
        ReciprocalSpace kernel. Parameters are validated before pixel reads.
        One detector wrapper/template is reused, one progress bar is shown,
        and blocks are discarded before the next read. No center refinement,
        intensity normalization, background subtraction or alignment is implied.
        Center defaults to valid stored beam metadata, then the image midpoint.
        ``real_mask`` is a Boolean (Ry, Rx) selection for 4D scans; fully masked
        read blocks are skipped. Mixed blocks can contain unselected patterns,
        but the detector is never applied to them. 3D stacks retain (N,) indexing.
        Polar and cepstral data must be converted appropriately before use.

        Returns
        -------
        fourdenoise.PeakScanResult or str
            Without destination, a ragged result with scan-shaped object arrays:
            coords[index] is (n_peaks, 2), in (y, x) order; scores, synthetic_mask
            and orbit_ids align with its rows. processed_mask distinguishes
            excluded scans from evaluated patterns having zero peaks.
            Metadata includes source calibration, resolved pixel center and
            detector settings. This owned result survives source closure.
            With destination, return the atomically published peak-file path
            instead; never retain a complete peak collection in RAM. Load it
            explicitly with PeakScanResult.load(path), or read selected numeric
            /starts, /counts and /coords/... slices with h5py. Peak files are
            distinct from saved HyperData arrays and use .h5/.hdf5/.hdf;
            no suffix appends .peaks.h5.

        Other Parameters
        ----------------
        intensity_radius : float or None
            Optional positive integration radius in detector pixels. Sum raw
            circular windows in float64 about measured integer peak positions
            using the existing intensity kernel, clipped at image boundaries.
            None does not integrate intensities. Correlation scores are *not*
            integrated intensity. Symmetry-generated rows have NaN scores and
            intensities, not fabricated observations; inspect synthetic_mask.
        coords_units : {'pixels', 'auto', 'calibrated'}
            Output coordinates only. Default pixels means array (y-down,x-right).
            Calibrated means reciprocal units, y-up/x-right about the geometric
            midpoint, not the fitted beam center. Auto uses calibration if
            available. Search/template/integration parameters remain pixels.
        working_memory_mb : float or None
            Temporary-buffer budget, default 256 MiB. Reserve a declared Rosetta
            IO chunk plus conservative template/FFT/candidate/symmetry workspace
            and two raw read/copy buffers. Too small raises before pixel reads.
            Metadata, existing detector/library/OS caches, Python allocator
            overhead and retained result arrays are excluded; not a RAM limit.
            Symmetry options can require a substantially larger budget.
        chunk_size : int or None
            Maximum patterns per read, additionally limited by the budget.
            Rectangular blocks follow the fastest stored scan direction;
            the complete source is not flattened. For file output the
            scan index buffer holds at most 256 pattern locations per block.
        destination : path or None
            Incremental numeric peak-file output. Atomic publication is default;
            overwrite=True permits replacement, atomic=False permits a partial
            file on failure. Source aliases are forbidden. This source stays
            open on success/failure and pixels/metadata are never modified.
        progress : bool
            Show one optional scan-progress bar, default True.

        Examples
        --------
        >>> with HyperData.open('scan.h5') as source:
        ...     peaks = source.get_peaks(3, 5, intensity_radius=3, progress=False)
        >>> counts = peaks.observed_peak_counts
        >>> positions = peaks.coords[0, 0]
        """
        self._require_open()
        _require_pattern_axes(self.axis_names, 'get_peaks')
        options = _validate_peak_options(
            radius, min_distance, trench_width, kernel_amp, trench_amp,
            threshold_abs, threshold_rel, r_range, n_fold, sym_mode,
            sym_tolerance_px, center_tolerance_px, orbit_min_fraction,
            reorder, True,
        )
        return _get_source_peaks(
            self, options, center=center, real_mask=real_mask,
            intensity_radius=intensity_radius, coords_units=coords_units,
            working_memory_mb=working_memory_mb, chunk_size=chunk_size,
            destination=destination, overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def preview_alignment(self, *, n_samples=25, working_memory_mb=None, **alignment_options):
        """Fit a spatial sample of up to ``n_samples`` patterns without a full read.

        Returns an AlignmentPreview, usable after closing the file. Options
        match HyperData.preview_alignment. A sampled reference and crop are
        estimates: inspect the full alignment's diagnostics before analysis.
        The MiB budget includes the retained patterns and one reader chunk.
        """
        from fourdenoise_alignment import _preview_alignment

        self._require_open()
        _require_pattern_axes(self.axis_names, 'preview_alignment')
        return _preview_alignment(
            self._dataset, self._metadata, n_samples=n_samples,
            working_memory_mb=self._reader_working_memory(working_memory_mb), **alignment_options,
        )

    def alignment(self, r_center=5, iterations=1, center=None, method='com',
                  search_radius=None, enforce_square=False, fit_radius=False,
                  radius_range=None, radius_step=1, radius_operation='mean',
                  radius_reference_dp=None, template='disk', trench_width=1.0,
                  kernel_amp=1.0, trench_amp=-0.5, gaussian_sigma=None, *,
                  destination, working_memory_mb=None, chunk_shape=None,
                  compression='gzip', compression_opts=4, overwrite=False,
                  atomic=True, progress=True, return_diagnostics=False,
                  reject_outliers=False, outlier_sigma=5.0, min_score=None, refinement='auto'):
        """Align the full scan or stack into a saved file and return its path.

        The alignment arguments match :meth:`fourdenoise.HyperData.alignment`.
        By default center-of-mass alignment reads each pattern once. Disk alignment
        measures one common output crop across the scan, then reads the scan
        again to apply all shifts. If two center coordinates per scan position
        do not fit in the workspace, they are recomputed on the second pass.
        Additional iterations refine the patterns while their block is in RAM.

        Radius fitting uses one supplied ``radius_reference_dp`` or one
        extra pass for the scan-wide mean, min, max or standard deviation.
        The saved beam statistics include all valid patterns, not just the
        first block. Output controls follow :meth:`to_polar`.

        ``return_diagnostics=True`` returns ``(path, diagnostics)``. This
        option, ``reject_outliers=True`` or ``min_score`` reserves scan-wide
        fit arrays in the workspace and adds a measurement pass for COM.
        Screening is independent of block boundaries. The diagnostic arrays
        are returned in memory; only aggregate beam statistics are saved.
        """
        from fourdenoise_alignment import _Alignment

        self._require_open()
        _require_pattern_axes(self.axis_names, 'alignment')
        plan = _Alignment(
            self.shape, self.dtype, self._metadata,
            r_center=r_center, iterations=iterations, center=center, method=method,
            search_radius=search_radius, enforce_square=enforce_square,
            fit_radius=fit_radius, radius_range=radius_range, radius_step=radius_step,
            radius_operation=radius_operation, radius_reference_dp=radius_reference_dp,
            template=template, trench_width=trench_width, kernel_amp=kernel_amp,
            trench_amp=trench_amp, gaussian_sigma=gaussian_sigma,
            return_diagnostics=return_diagnostics, reject_outliers=reject_outliers,
            outlier_sigma=outlier_sigma, min_score=min_score, refinement=refinement,
        )
        return _stream_alignment(
            self, destination, plan, working_memory_mb=working_memory_mb,
            chunk_shape=chunk_shape, compression=compression, compression_opts=compression_opts,
            overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def clip(self, a_min=1, a_max=None, mask=None, *, destination,
             working_memory_mb=None, chunk_shape=None, compression='gzip',
             compression_opts=4, overwrite=False, atomic=True, progress=True):
        """Clip selected values directly to a saved dataset and return its path.

        A Boolean mask may select scan positions, detector pixels or full-array
        entries. As with :meth:`fourdenoise.HyperData.clip`, disambiguate
        equal scan/detector shapes with singleton axes. The caller's mask is
        outside the workspace budget; broadcasting it does not copy data.
        Output controls follow :meth:`to_polar`. Saved unfolding data is
        copied unchanged, not loaded into RAM.
        """
        self._require_open()
        selected = None if mask is None else _clip_mask(self.shape, mask)

        def clip_block(block, slices):
            return block.clip(a_min, a_max, mask=None if selected is None else selected[slices])

        return _stream_transform(
            self, destination, transform=clip_block, indexed=True, preserve_unfold=True,
            history_step=('clip', dict(a_min=a_min, a_max=a_max, mask=mask)),
            output_pattern_shape=self.pattern_shape, working_memory_mb=working_memory_mb,
            chunk_shape=chunk_shape, compression=compression, compression_opts=compression_opts,
            overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def normalize(self, method='global', *, destination, working_memory_mb=None,
                  chunk_shape=None, compression='gzip', compression_opts=4,
                  overwrite=False, atomic=True, progress=True):
        """Save intensities scaled to [0, 1] and return the path.

        ``'global'`` makes a first pass for a single minimum and maximum
        over the whole scan. ``'local'`` scales the final two axes of each
        pattern independently in one pass. Constants become zeros. Real finite
        input is required. Output controls follow :meth:`to_polar`.
        """
        return _stream_intensity(
            self, destination, 'normalize', method, working_memory_mb=working_memory_mb,
            chunk_shape=chunk_shape, compression=compression, compression_opts=compression_opts,
            overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def standardize(self, method='local', *, destination, working_memory_mb=None,
                    chunk_shape=None, compression='gzip', compression_opts=4,
                    overwrite=False, atomic=True, progress=True):
        """Save zero-mean, unit-population-variance values and return the path.

        ``'local'`` works pattern by pattern on the last two axes.
        ``'global'`` pools the entire scan's moments in one pass before
        writing in a second pass. Constant patterns (or a constant global
        dataset) become zeros. Output controls follow :meth:`to_polar`.
        """
        return _stream_intensity(
            self, destination, 'standardize', method, working_memory_mb=working_memory_mb,
            chunk_shape=chunk_shape, compression=compression, compression_opts=compression_opts,
            overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def block_direct_beam(self, radius=None, center=None, beam_units='auto', fill_value=1,
                          *, destination, working_memory_mb=None, chunk_shape=None,
                          compression='gzip', compression_opts=4, overwrite=False,
                          atomic=True, progress=True):
        """Mask the direct beam in every Cartesian pattern and return a saved path.

        Defaults to alignment radius and center when present. Explicit radius
        and center use ``beam_units``, as for HyperData.block_direct_beam.
        Use ``beam_units='pixels'`` for absolute (Ky, Kx) pixels or
        ``center='midpoint'`` to ignore a stored position. Output controls
        follow :meth:`to_polar`.
        """
        self._require_open()
        _require_pattern_axes(self.axis_names, 'block_direct_beam')
        return _stream_transform(
            self, destination, transform=lambda block: block.block_direct_beam(
                radius, center, beam_units, fill_value,
            ), output_pattern_shape=self.pattern_shape, preserve_unfold=True,
            working_memory_mb=working_memory_mb, chunk_shape=chunk_shape, compression=compression,
            compression_opts=compression_opts, overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def rotate_dps(self, angle, units='deg', order=3, *, center=None, reshape=True,
                   destination, working_memory_mb=None, chunk_shape=None,
                   compression='gzip', compression_opts=4, overwrite=False,
                   atomic=True, progress=True):
        """Rotate Cartesian or full-circle polar patterns and return the saved path.

        Uses the same pivot, angle convention and interpolation as
        HyperData.rotate_dps. Set ``reshape=False`` for a fixed Cartesian
        canvas. A geometric transformation invalidates unfolding undo data.
        Output controls follow :meth:`to_polar`.
        """
        self._require_open()
        _require_pattern_axes(self.axis_names, 'rotate_dps')
        _, shape, _, _ = _rotation_plan(
            self.pattern_shape, self._metadata, angle, units, order, center, reshape,
        )
        return _stream_transform(
            self, destination, transform=lambda block: block.rotate_dps(
                angle, units, order, center=center, reshape=reshape, progress=False,
            ), output_pattern_shape=shape, working_memory_mb=working_memory_mb,
            chunk_shape=chunk_shape, compression=compression, compression_opts=compression_opts,
            overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def denoise(self, method, domain='reciprocal', *, destination,
                working_memory_mb=None, chunk_shape=None, compression='gzip',
                compression_opts=4, overwrite=False, atomic=True, progress=True, **kwargs):
        """Filter independent 2D patterns in a 3D stack or 4D scan and save the result.

        Accepts the image, frequency and tensor filters supporting single
        2D images, e.g. ``'median'``, ``'gaussian'`` or ``'total_variation'``.
        Filter options apply to each (Ky, Kx) pattern, never to the stack
        axis, including on a 3D source. Only ``domain='reciprocal'`` is
        supported. Scan-wide, volume, unfolded and factorization methods
        require HyperData.denoise instead. Returns a saved path.

        Output controls follow :meth:`to_polar`. The memory budget limits
        managed scan buffers, not third-party filter workspaces; for example,
        large median footprints or BM3D can need substantial additional RAM.
        """
        from fourdenoise_denoising import _DenoiseEngine

        self._require_open()
        _require_pattern_axes(self.axis_names, 'denoise')
        _DenoiseEngine.validate_pattern_filter(method, domain, kwargs)

        def denoise_patterns(block):
            scan = block.array if block.ndim == 4 else block.array[None, ...]
            engine = _DenoiseEngine(scan, hyperdata_type=self._hyperdata_type)
            result = engine._apply_to_slices(method, domain, kwargs, progress=False)
            return block._spawn(result if block.ndim == 4 else result[0])

        return _stream_transform(
            self, destination, transform=denoise_patterns, output_pattern_shape=self.pattern_shape,
            history_step=('denoise', dict(method=method, domain=domain, options=kwargs)),
            preserve_unfold=True, working_memory_mb=working_memory_mb, chunk_shape=chunk_shape,
            compression=compression, compression_opts=compression_opts,
            overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def to_polar(self, center=None, r_max=None, output_shape=None, order=1,
                 fill_value=0.0, clip=False, *, destination, working_memory_mb=None,
                 chunk_shape=None, compression='gzip', compression_opts=4,
                 overwrite=False, atomic=True, progress=True):
        """Convert Cartesian patterns directly into a saved polar dataset.

        ``center``, ``r_max``, ``output_shape``, ``order``, ``fill_value`` and
        ``clip`` have the same meanings as :meth:`fourdenoise.HyperData.to_polar`.
        In particular center/radius are Cartesian pixels, and the default
        center is the stored beam or subpixel image midpoint. Set
        ``center='midpoint'`` to ignore beam metadata. No fitting or hidden alignment
        is performed. The saved data retains scan calibration/origin,
        acquisition and R/Q records; polar metadata replaces Cartesian
        detector geometry as in the in-memory method.

        ``destination`` is a distinct .4denoise/.h5/.hdf5/.hdf path; no suffix
        adds .4denoise. Return its path, not an eager HyperData. Read each
        pattern once, with one optional progress bar. ``working_memory_mb``
        (default 256 MiB) budgets numerical blocks/interpolation work plus one
        declared Rosetta reader chunk. Metadata, caches, allocator overhead,
        caller-owned arrays and plotting are excluded. ``chunk_shape`` can
        further limit scan positions per block; the memory budget still wins.

        Atomic output is the default: failures preserve an existing file and
        remove the temporary sibling. Replacing a destination requires
        ``overwrite=True``. ``atomic=False`` allows incomplete output on error.
        The source stays open on success/failure and is never modified.
        """
        self._require_open()
        _require_pattern_axes(self.axis_names, 'to_polar')
        if self._metadata.get('polar_metadata') is not None or self._metadata.get('cepstral_metadata') is not None:
            raise ValueError('to_polar requires Cartesian diffraction data.')
        _interpolation_dtype(self.dtype, order, clip, fill_value)
        center, r_max, pattern_shape = _polar_spec(
            self.pattern_shape, center, r_max, output_shape,
            beam_metadata=self._metadata.get('center_beam_metadata'),
            conv_factor=self.reciprocal_conv_factor,
        )
        return _stream_transform(
            self, destination, transform=lambda block: block.to_polar(
                center=center, r_max=r_max, output_shape=pattern_shape, order=order,
                fill_value=fill_value, clip=clip, progress=False,
            ), output_pattern_shape=pattern_shape, working_memory_mb=working_memory_mb,
            chunk_shape=chunk_shape, compression=compression, compression_opts=compression_opts,
            overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def to_cartesian(self, output_shape=None, center=None, order=1,
                     fill_value=0.0, clip=False, *, destination,
                     working_memory_mb=None, compression='gzip', compression_opts=4,
                     overwrite=False, atomic=True, progress=True):
        """Convert saved polar patterns directly into a Cartesian saved file.

        Numerical/coordinate options match :meth:`fourdenoise.HyperData.to_cartesian`.
        None uses a square of side 2*n_r; ``output_shape='original'`` uses
        the stored Cartesian canvas/center. Missing cropped annuli/sectors
        stay filled and only a complete angular domain wraps. Valid polar
        metadata is required; plain NumPy or vendor pixels do not imply it.
        The output recalibrates Cartesian detector pixels from the radial
        scale and retains unchanged scan/acquisition/R/Q metadata.

        Destination, memory budget, compression, atomic publication and source
        ownership follow :meth:`to_polar`. Return a path, not a full RAM array.
        """
        self._require_open()
        metadata = self._metadata.get('polar_metadata')
        if metadata is None:
            raise ValueError('to_cartesian requires saved polar metadata.')
        _polar_grid(metadata, self.pattern_shape)
        _interpolation_dtype(self.dtype, order, clip, fill_value)
        if output_shape is None:
            pattern_shape = (2 * self.pattern_shape[0],) * 2
        elif isinstance(output_shape, str):
            if output_shape.lower() != 'original' or metadata.get('cartesian_shape') is None:
                raise ValueError("output_shape='original' requires a stored Cartesian shape.")
            pattern_shape = _normalize_resize_shape(metadata['cartesian_shape'], 2)
        else:
            pattern_shape = _normalize_resize_shape(output_shape, 2)
        return _stream_transform(
            self, destination, transform=lambda block: block.to_cartesian(
                output_shape=output_shape, center=center, order=order,
                fill_value=fill_value, clip=clip, progress=False,
            ), output_pattern_shape=pattern_shape, working_memory_mb=working_memory_mb,
            compression=compression, compression_opts=compression_opts,
            overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def resize(self, shape, domain, method='area', *, destination,
               working_memory_mb=None, compression='gzip', compression_opts=4,
               overwrite=False, atomic=True, progress=True):
        """Resize scan or detector axes into a saved file without seams.

        Shape/domain/method follow :meth:`fourdenoise.HyperData.resize`:
        real-space resizing supports a 2D 4D scan or the leading axis of a 3D
        stack; reciprocal resizing changes the final two axes. Area mode
        downsamples; linear/nearest also upsample. Fractional bins and
        interpolation halos use global coordinates across processing blocks,
        not independent local resizes. Polar reciprocal resizing retains the
        correct sample origins, radial scale and angular periodicity.

        Geometry/calibration are updated identically to in-memory resize.
        Return a saved path. Memory/publication/compression controls and source
        ownership follow :meth:`to_polar`. The budget includes one declared
        Rosetta reader chunk plus tiled numerical work buffers. Unfolding undo
        payloads are not preserved by this geometry-changing operation.
        """
        _require_pattern_axes(self.axis_names, 'resize')
        return _stream_resize(
            self, destination, shape, domain, method, working_memory_mb=working_memory_mb,
            compression=compression, compression_opts=compression_opts,
            overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def remove_bg(self, background, bg_frac=1, a_min=1, a_max=None, *,
                  destination, working_memory_mb=None, compression='gzip',
                  compression_opts=4, overwrite=False, atomic=True, progress=True):
        """Subtract one fixed detector-sized background directly into a saved file.

        ``background`` is a 2D array or ReciprocalSpace matching pattern_shape.
        ``bg_frac`` and clipping limits match :meth:`fourdenoise.HyperData.remove_bg`;
        set ``a_min=None`` to disable lower clipping. No global background
        estimation, residual inference or denoising is approximated per block.
        Estimate any common background explicitly first. Coordinate/acquisition
        metadata and full saved unfolding undo data are retained.

        Return a saved path. Destination, numerical memory budget, compression,
        atomic publication and source ownership follow :meth:`to_polar`. The
        caller's background array is excluded from the budget and never changed.
        """
        self._require_open()
        _require_pattern_axes(self.axis_names, 'remove_bg')
        background = np.asarray(background.array if isinstance(background, self._reciprocal_type) else background)
        if background.shape != self.pattern_shape:
            raise ValueError(f'background must have shape {self.pattern_shape}.')
        if background.dtype.kind not in 'biufc':
            raise TypeError('background must contain numeric or Boolean values.')
        fraction = np.asarray(bg_frac)
        if fraction.ndim != 0 or fraction.dtype.kind not in 'iuf' or not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError('bg_frac must be a finite number between 0 and 1.')
        if a_min is not None and a_max is not None and a_min > a_max:
            raise ValueError('a_min must be less than or equal to a_max.')
        return _stream_transform(
            self, destination, transform=lambda block: block.remove_bg(
                background, bg_frac=bg_frac, a_min=a_min, a_max=a_max,
            ), output_pattern_shape=self.pattern_shape, working_memory_mb=working_memory_mb,
            preserve_unfold=True,
            compression=compression, compression_opts=compression_opts,
            overwrite=overwrite, atomic=atomic, progress=progress,
        )

    def _make_block(self, array, scan_slices):
        metadata = self.metadata
        if self.ndim == 4:
            spacing = _real_spacing_pair(self.real_conv_factor)
            metadata['real_origin'] = tuple(
                origin + selection.start * step
                for origin, selection, step in zip(self.real_origin, scan_slices, spacing)
            )
        return self._hyperdata_type(array, **metadata)

    def iter_localization(self, r, ref_coords, methods=('CoM', 'background_com', 'gaussian_background'),
                          *, chunk_shape=16, working_memory_mb=None, real_mask=None, workers=1,
                          progress=False, **options):
        """Yield (scan slices, LocalizationComparison) for a shared seed table.

        Use the block layout of :meth:`iter_chunks`. Provide measured
        (Ky, Kx) pixels as a single (n_peaks, 2) table. For independent seed
        lists call ``block.compare_localization`` inside your own block loop.
        A Boolean real_mask addresses the entire 4D scan. Fully masked
        blocks still yield masked results but read no pixels. Other options
        go to :meth:`fourdenoise.HyperData.compare_localization`; progress
        defaults to False here. The memory budget controls detector reads,
        not peak tables, worker processes or results kept by the caller.
        Consume each block before requesting the next one. With workers > 1
        the iterator reuses a process pool. Exhaust it or call its close()
        method when breaking out of the loop early.
        """
        from fourdenoise_comparison import _compare_localization, _comparison_pool
        from fourdenoise_localization import _peak_pixels

        self._require_open()
        _require_pattern_axes(self.axis_names, 'iter_localization')
        coords = _peak_pixels(ref_coords)
        if real_mask is not None:
            real_mask = np.asarray(real_mask)
            if self.ndim != 4 or real_mask.shape != self.scan_shape or real_mask.dtype.kind != 'b':
                raise ValueError('real_mask must be a Boolean array matching a 4D scan.')
        plan = self._hyperdata_type._localization_plan(methods, r, **options)
        chunks = self._scan_blocks(chunk_shape, working_memory_mb, real_mask)
        with _comparison_pool(workers, int(np.prod(self.scan_shape))) as pool:
            for selection, block in chunks:
                block._check_peak_axes('iter_localization')
                mask = None if real_mask is None else real_mask[selection]
                result = _compare_localization(
                    block, r, coords, plan, real_mask=mask, progress=progress, workers=workers, pool=pool,
                )
                yield selection, result
                del block, result

    def iter_chunks(self, chunk_shape=16, *, working_memory_mb=None):
        """Yield ``(scan_slices, HyperData)`` blocks with independent storage.

        ``chunk_shape`` is a maximum number of scan positions per axis:
        one positive integer, a one-tuple for 3D, or a two-tuple for 4D.
        ``working_memory_mb`` defaults to 256 MiB and may reduce those sizes.
        It budgets two numerical read/copy buffers, excluding metadata, OS/
        HDF5 caches and chunks retained by the caller. Do not collect all
        chunks into a list when the full dataset is too large for RAM.

        Detector geometry is preserved and 4D scan origins are offset for
        each block. Unfolding undo metadata is deliberately absent from
        partial blocks. A reciprocal unfolding contains scan images, not
        detector frames: load and fold it first to avoid mislabeling chunks.
        Iterator reads fail clearly after source closure.
        """
        yield from self._scan_blocks(chunk_shape, working_memory_mb)

    def _scan_blocks(self, chunk_shape, working_memory_mb, real_mask=None):
        """Share slice planning; only internal fully masked blocks can omit reads."""
        self._require_open()
        _require_pattern_axes(self.axis_names, 'iter_chunks')
        lengths = _chunk_lengths(self.shape, chunk_shape, self.dtype,
                                 self._reader_working_memory(working_memory_mb))
        for scan_slices in _source_chunk_slices(self.shape, lengths):
            self._require_open()
            if real_mask is not None and not real_mask[scan_slices].any():
                # Supply just shape and dtype for the masked measurement table.
                shape = tuple(s.stop - s.start for s in scan_slices) + self.pattern_shape
                array = np.broadcast_to(np.zeros((), dtype=self.dtype), shape)
            else:
                selection = scan_slices + (slice(None), slice(None))
                array = np.array(self._dataset[selection], copy=True)
            block = self._make_block(array, scan_slices)
            block._history = _record(self._history, 'select_block',
                                     dict(bounds=[(s.start, s.stop) for s in scan_slices]),
                                     block.shape, block.dtype)
            yield scan_slices, block
            del block, array

    def load(self, *, max_memory_mb=None, working_memory_mb=None):
        """Explicitly load all pixels and saved metadata into HyperData.

        The returned object owns independent, writable storage and remains
        usable after closing this source. Dtype, calibration, acquisition,
        R/Q, beam and transformed-coordinate metadata are preserved. Saved
        unfolding undo data is read only here and restored on the full object.

        ``max_memory_mb`` optionally caps the full numerical output allocation;
        an insufficient cap raises MemoryError before any pixel reads.
        None permits that allocation, which may require many GiB.
        ``working_memory_mb`` separately bounds temporary input blocks
        (default 256 MiB). Neither limit includes metadata/undo payloads,
        library caches, allocator overhead, or other caller-owned arrays.
        """
        self._require_open()
        if max_memory_mb is not None:
            try:
                limit = _working_memory_bytes(max_memory_mb)
            except ValueError as exc:
                raise ValueError(str(exc).replace('working_memory_mb', 'max_memory_mb')) from exc
            if self.nbytes > limit:
                raise MemoryError(
                    f'Loading {self.shape} ({self.dtype}) requires {self.nbytes} bytes '
                    f'for pixels, exceeding max_memory_mb={max_memory_mb}. '
                    'Use get_dp/iter_chunks or explicitly increase the limit.'
                )
        fast = _fast_scan_axis(self._dataset)
        lengths = _chunk_lengths(self.shape, self.scan_shape, self.dtype,
                                 self._reader_working_memory(working_memory_mb), fast_axis=fast)
        array = np.empty(self.shape, dtype=self.dtype)
        for scan_slices in _source_chunk_slices(self.shape, lengths, fast):
            self._require_open()
            selection = scan_slices + (slice(None), slice(None))
            array[selection] = self._dataset[selection]
        result = self._hyperdata_type(array, **self.metadata)
        result._history = self._history
        if self._unfold_loader is not None:
            result.unfold_metadata = _clone_unfold_metadata(
                self._unfold_loader(), share_payload=True,
            )
        return result


@contextmanager
def _open_diffraction_source(filename, hyperdata_type, reciprocal_type, *, real_type=None,
                             hdf5_dataset=None, real_units=None,
                             real_conv_factor=None, reciprocal_units=None,
                             reciprocal_conv_factor=None, real_origin=None,
                             backend='auto', reader=None, dataset=None,
                             axis_order=None, reader_kwargs=None, raw_shape=None,
                             raw_dtype=np.float32, raw_order='C', raw_trim_meta=None,
                             raw_trim_dims=(128, 128), metadata_path='auto', mat_variable=None,
                             header_only=False):
    """Select a backend and own its resource for the source's entire lifetime."""
    path = Path(filename).expanduser()
    suffix = path.suffix.lower()
    if not isinstance(backend, str) or backend not in ('auto', 'native', 'rosetta'):
        raise ValueError("backend must be 'auto', 'native' or 'rosetta'.")
    native_suffixes = {'.npy', '.h5', '.hdf5', '.hdf', '.4denoise', '.raw', '.mat'}
    if suffix == '.emd' and (backend == 'native' or (
            reader is None and backend == 'auto' and _is_native_emd(path))):
        native_suffixes.add('.emd')
    rosetta_requested = reader is not None or backend == 'rosetta' or (
        backend == 'auto' and suffix not in native_suffixes
    )
    if backend == 'native' and (rosetta_requested or suffix not in native_suffixes):
        raise ValueError('Native disk-backed open supports NumPy, raw, MATLAB v7.3, HDF5, EMD and .4denoise.')
    if not rosetta_requested and any(item is not None for item in (dataset, reader_kwargs)):
        raise ValueError('dataset and reader_kwargs require a RosettaSciIO reader.')
    if not path.is_file():
        raise FileNotFoundError(f"'{path}' does not exist or is not a file.")
    if rosetta_requested and hdf5_dataset is not None:
        raise ValueError('For RosettaSciIO use dataset or reader_kwargs, not hdf5_dataset.')
    if suffix in ('.npy', '.raw', '.mat') and hdf5_dataset is not None:
        raise ValueError('hdf5_dataset applies only to HDF5 files. For .mat use mat_variable.')
    if (rosetta_requested or suffix != '.raw') and (
        raw_shape is not None or raw_trim_meta is not None or metadata_path != 'auto'
        or raw_order != 'C' or np.dtype(raw_dtype) != np.dtype(np.float32)
        or tuple(raw_trim_dims) != (128, 128)
    ):
        raise ValueError('Raw options and metadata_path apply only to native .raw files.')
    if mat_variable is not None and (suffix != '.mat' or rosetta_requested):
        raise ValueError('mat_variable applies only to native .mat files.')
    if not rosetta_requested and axis_order is not None and suffix in ('.raw', '.mat'):
        raise ValueError('axis_order applies only to native NumPy, HDF5 and RosettaSciIO sources.')
    overrides = {
        'real_units': real_units, 'real_conv_factor': real_conv_factor,
        'reciprocal_units': reciprocal_units,
        'reciprocal_conv_factor': reciprocal_conv_factor, 'real_origin': real_origin,
    }
    source = None
    if rosetta_requested:
        from fourdenoise_rosetta import _open_rosetta_data
        with _open_rosetta_data(
            path, reader=reader, dataset=dataset, axis_order=axis_order,
            reader_kwargs=reader_kwargs,
        ) as (array, metadata, label, close_callback):
            try:
                metadata = _source_metadata(metadata, overrides, hyperdata_type, array.shape[-2:])
                if header_only:
                    yield _source_header(path, 'rosetta', array, metadata, overrides, label)
                    return
                source = DiffractionSource(
                    array, hyperdata_type, reciprocal_type, metadata=metadata,
                    backend='rosetta', filename=path, dataset_path=label,
                    close_callback=close_callback, real_type=real_type,
                )
                yield source
            finally:
                if source is not None:
                    source.close()
    elif suffix in ('.npy', '.raw'):
        metadata = {}
        if suffix == '.raw':
            dtype, stored, shape = _raw_layout(
                path, raw_shape, raw_dtype, raw_order, raw_trim_meta, raw_trim_dims,
            )
            acquisition = _load_acquisition_metadata(path, metadata_path)
            if acquisition:
                _validate_acquisition_shape(acquisition, shape)
                metadata['acquisition_metadata'] = acquisition
            dataset = np.memmap(path, dtype=dtype, mode='r', shape=stored, order=raw_order)
            dataset = dataset[..., :shape[-2], :shape[-1]]
            backend_name = 'raw'
        else:
            dataset = np.load(path, mmap_mode='r', allow_pickle=False)
            stored = getattr(dataset, 'shape', None)
            backend_name = 'numpy'
        if not isinstance(dataset, np.memmap):
            if hasattr(dataset, 'close'):
                dataset.close()
            raise ValueError('Expected one memory-mappable .npy array, not a NumPy archive.')
        close_callback = dataset._mmap.close
        try:
            if axis_order is not None:
                order = _axis_permutation(dataset.ndim, axis_order)
                metadata['acquisition_metadata'] = dict(
                    format='NumPy', source_shape=dataset.shape, axis_order=order,
                    effective_axes=_axis_names(dataset.ndim), axis_order_source='explicit',
                )
                dataset = dataset.transpose(order)
            metadata = _source_metadata(metadata, overrides, hyperdata_type, dataset.shape[-2:])
            if header_only:
                yield _source_header(path, backend_name, dataset, metadata, overrides,
                                     stored_shape=stored)
                return
            source = DiffractionSource(
                dataset, hyperdata_type, reciprocal_type, metadata=metadata,
                backend=backend_name, filename=path, close_callback=close_callback,
                real_type=real_type, load_settings=(
                    dict(raw_shape=raw_shape, raw_order=raw_order, raw_dtype=str(dtype),
                         raw_trim_meta=raw_trim_meta, raw_trim_dims=raw_trim_dims)
                    if backend_name == 'raw' else None
                ),
            )
            yield source
        finally:
            source.close() if source is not None else close_callback()
    else:
        if suffix == '.mat' and not h5py.is_hdf5(path):
            if header_only:
                from types import SimpleNamespace
                name, shape, kind = _mat_layout(path, mat_variable)
                dtype = {'single': 'float32', 'double': 'float64', 'logical': 'bool'}.get(kind, kind)
                metadata = _source_metadata({}, overrides, hyperdata_type, shape[-2:])
                yield _source_header(path, 'mat', SimpleNamespace(shape=shape, dtype=dtype),
                                     metadata, overrides, name, matlab_class=kind)
                return
            raise ValueError('Only MATLAB v7.3 supports lazy access. Use HyperData(path) for earlier MAT files.')
        file = h5py.File(path, 'r')
        try:
            metadata, unfold_loader, unfold = {}, None, None
            saved_history = None
            file_format = _decode_hdf5_value(file.attrs.get('fourdenoise_format'))
            if file_format == _HYPERDATA_HDF5_FORMAT:
                if axis_order is not None:
                    raise ValueError('axis_order cannot override a saved HyperData coordinate system.')
                version = _checked_hyperdata_format_version(file, path)
                if hdf5_dataset is not None and str(hdf5_dataset).strip('/\\') != 'array':
                    raise ValueError(
                        "Saved HyperData files contain their data at '/array'; "
                        "omit hdf5_dataset or use '/array'."
                    )
                if 'array' not in file or not isinstance(file['array'], h5py.Dataset):
                    raise ValueError(f"'{path}' does not contain a saved data array.")
                dataset = file['array']
                if 'metadata' in file:
                    group = file['metadata']
                    if 'processing_history' in group and not header_only:
                        saved_history = _read_hdf5_value(group, 'processing_history')
                    metadata = {
                        key: _read_hdf5_value(group, key)
                        for key in _SOURCE_METADATA_KEYS if key in group
                    }
                    if 'unfold_metadata' in group and _decode_hdf5_value(
                        group['unfold_metadata'].attrs.get('kind')
                    ) != 'none':
                        fields = group['unfold_metadata']
                        if 'restore_geometry' in fields and any(v is not None for v in overrides.values()):
                            raise ValueError('Use unfold(undo=True) before overriding saved calibration.')
                        unfold = {key: _read_hdf5_value(fields, key)
                                  for key in ('method', 'domain', 'detector_axes')
                                  if key in fields}

                        def load_saved_unfolding():
                            saved = {'unfold_metadata': _read_hdf5_value(group, 'unfold_metadata')}
                            return _migrate_hyperdata_metadata(saved, version)['unfold_metadata']

                        unfold_loader = load_saved_unfolding
                metadata = _migrate_hyperdata_metadata(metadata, version)
            elif suffix == '.4denoise':
                raise ValueError(f"'{path}' is not a valid 4Denoise HyperData save file.")
            elif suffix == '.mat':
                dataset = _select_hdf5_dataset(file, mat_variable, selector_name='mat_variable',
                                               exclude_internal=True, list_ambiguous=header_only)
                if not isinstance(dataset, list):
                    order = tuple(range(dataset.ndim))
            else:
                dataset = _select_hdf5_dataset(file, hdf5_dataset, list_ambiguous=header_only)
                if not isinstance(dataset, list):
                    order, metadata = _hdf5_layout(dataset, axis_order)
            if isinstance(dataset, list):
                yield dict(filename=str(path.resolve()), backend='hdf5', dataset_path=None,
                           candidates=dataset, selector='mat_variable' if suffix == '.mat' else 'hdf5_dataset')
                return
            dataset_path = dataset.name
            stored = dataset.shape
            if file_format != _HYPERDATA_HDF5_FORMAT and order != tuple(range(dataset.ndim)):
                dataset = _OrderedArray(dataset, order)
            # A file without recorded steps starts with its stored calibration,
            # before any overrides made during this particular open.
            load_settings = None
            if file_format == _HYPERDATA_HDF5_FORMAT and saved_history is None and not header_only:
                load_settings = _history_calibration(metadata)
            elif mat_variable is not None:
                load_settings = {'mat_variable': mat_variable}
            metadata = _source_metadata(metadata, overrides, hyperdata_type, dataset.shape[-2:])
            if header_only:
                yield _source_header(
                    path, 'hdf5', dataset, metadata, overrides, dataset_path,
                    stored_shape=stored, saved=file_format == _HYPERDATA_HDF5_FORMAT,
                    unfold=unfold,
                )
                return
            source = DiffractionSource(
                dataset, hyperdata_type, reciprocal_type, metadata=metadata,
                backend='hdf5', filename=path, dataset_path=dataset_path,
                close_callback=file.close, unfold_loader=unfold_loader,
                saved_history=saved_history,
                load_overrides=overrides if file_format == _HYPERDATA_HDF5_FORMAT else None,
                load_settings=load_settings,
                unfold_axes=_unfolded_axis_names(unfold, dataset.ndim) if unfold is not None else None,
                real_type=real_type,
            )
            yield source
        finally:
            source.close() if source is not None else file.close()
