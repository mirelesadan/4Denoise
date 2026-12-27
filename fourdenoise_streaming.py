"""Budgeted transforms from any diffraction source to a saved HDF5 file.

This is not a chunking adapter for global denoisers. The transform must
preserve the leading scan axes. A separate reduction pass can provide
scan-wide statistics. Callers supply the reader factory and transform;
this module deliberately never imports ``fourdenoise``.
"""

from copy import deepcopy
from contextlib import nullcontext
from math import prod
from numbers import Integral
from pathlib import Path
import os
import tempfile

import h5py
import numpy as np
from tqdm import tqdm

from fourdenoise_geometry import _transform_geometry
from fourdenoise_history import _encode_history, _record
from fourdenoise_intensity import _intensity_stats, _rescale_intensity
from fourdenoise_io import (
    _HYPERDATA_HDF5_FORMAT, _HYPERDATA_HDF5_VERSION, _write_hdf5_value,
)
from fourdenoise_reductions import (
    _block_lengths, _fast_scan_axis, _reduce_diffraction, _source_chunk_slices, _working_memory_bytes,
)
from fourdenoise_resampling import _resize_array, _resize_plan, _resize_spec


# Separate ordinary source workspace from angular padding, whose cost scales
# with radial rows, not the full polar image. Twelve columns cover order 0..5.
_SOURCE_WORKSPACE_BYTES_PER_PIXEL = 64
_OUTPUT_WORKSPACE_BYTES_PER_PIXEL = 128
_MAX_ANGULAR_PADDING_COLUMNS = 12
_ANGULAR_PADDING_BYTES_PER_PIXEL = 64
_PROBE_OUTPUT_ITEMSIZE = 32
_METADATA_KEYS = (
    'acquisition_metadata', 'real_units', 'real_conv_factor', 'real_origin',
    'reciprocal_units', 'reciprocal_conv_factor', 'polar_metadata',
    'cepstral_metadata', 'center_beam_metadata',
)


def _pattern_shape(value):
    try:
        shape = tuple(value)
    except TypeError as exc:
        raise ValueError('output_pattern_shape must contain two positive integers.') from exc
    if len(shape) != 2 or any(
        isinstance(size, (bool, np.bool_)) or not isinstance(size, Integral)
        or size < 1 for size in shape
    ):
        raise ValueError('output_pattern_shape must contain two positive integers.')
    return tuple(map(int, shape))


def _stream_transform_plan(shape, dtype, output_pattern_shape,
                           working_memory_mb=None, *, output_dtype=None,
                           extra_bytes_per_pixel=0):
    """Bound explicit buffers; this is not a process-wide resident RAM limit.

    Reserve 64 bytes/source pixel for conversions and spline workspace, and
    128 bytes/output pixel for coordinate maps, masks and interpolation
    temporaries. Separately reserve 64 bytes for each of 12 extra angular
    columns per radial row, covering padding and spline buffers even for
    narrow polar patterns. Add two input and two output block buffers at
    their actual dtypes. Before the probe, reserve 32 bytes/output element
    (the largest supported numeric NumPy element). Allocator overhead, HDF5
    caches, caller-owned data and metadata are excluded. Custom transforms
    must stay within this workspace contract and must not retain blocks.
    """
    shape = tuple(shape)
    if len(shape) not in (3, 4) or any(
        isinstance(size, (bool, np.bool_)) or not isinstance(size, Integral)
        or size < 1 for size in shape
    ):
        raise ValueError('source must be a nonempty 3D stack or 4D scan.')
    dtype = np.dtype(dtype)
    if dtype.kind not in 'biufc' or dtype.itemsize > _PROBE_OUTPUT_ITEMSIZE:
        raise TypeError('source must contain supported numeric or Boolean data.')
    output_pattern_shape = _pattern_shape(output_pattern_shape)
    output_itemsize = _PROBE_OUTPUT_ITEMSIZE
    if output_dtype is not None:
        output_dtype = np.dtype(output_dtype)
        if output_dtype.kind not in 'biufc' or output_dtype.itemsize > _PROBE_OUTPUT_ITEMSIZE:
            raise TypeError('transform output must contain supported numeric or Boolean data.')
        output_itemsize = output_dtype.itemsize
    budget = _working_memory_bytes(working_memory_mb)
    source_pixels, output_pixels = prod(shape[-2:]), prod(output_pattern_shape)
    source_workspace_bytes = _SOURCE_WORKSPACE_BYTES_PER_PIXEL * source_pixels
    output_workspace_bytes = _OUTPUT_WORKSPACE_BYTES_PER_PIXEL * output_pixels
    angular_padding_bytes = (
        _ANGULAR_PADDING_BYTES_PER_PIXEL * _MAX_ANGULAR_PADDING_COLUMNS * int(shape[-2])
    )
    fixed_bytes = source_workspace_bytes + output_workspace_bytes + angular_padding_bytes
    pattern_bytes = (2 * (source_pixels * dtype.itemsize + output_pixels * output_itemsize)
                     + source_pixels * extra_bytes_per_pixel)
    minimum_bytes = fixed_bytes + pattern_bytes
    if budget < minimum_bytes:
        raise ValueError(
            'working_memory_mb is too small for one pattern and transform workspace; '
            f'need at least {minimum_bytes / 1024 ** 2:.6g} MiB ({minimum_bytes} bytes).'
        )
    scan_shape = tuple(map(int, shape[:-2]))
    max_patterns = min(prod(scan_shape), (budget - fixed_bytes) // pattern_bytes)
    if len(scan_shape) == 1:
        chunk_shape = (min(scan_shape[0], max_patterns),)
    else:
        width = min(scan_shape[1], max_patterns)
        chunk_shape = (min(scan_shape[0], max_patterns // width), width)
    return {
        'budget_bytes': budget, 'fixed_bytes': fixed_bytes,
        'source_workspace_bytes': source_workspace_bytes,
        'output_workspace_bytes': output_workspace_bytes,
        'angular_padding_bytes': angular_padding_bytes,
        'pattern_bytes': pattern_bytes, 'max_patterns': max_patterns,
        'chunk_shape': chunk_shape,
        'estimated_peak_bytes': fixed_bytes + prod(chunk_shape) * pattern_bytes,
    }


def _scan_chunk_limits(scan_shape, chunk_shape):
    """Validate optional scan-block limits independently of the memory plan."""
    if chunk_shape is None:
        return scan_shape
    if isinstance(chunk_shape, Integral) and not isinstance(chunk_shape, (bool, np.bool_)):
        lengths = (int(chunk_shape),) * len(scan_shape)
    else:
        try:
            lengths = tuple(chunk_shape)
        except TypeError as exc:
            raise ValueError('chunk_shape must contain positive integers.') from exc
    if len(lengths) != len(scan_shape) or any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 1 for n in lengths
    ):
        raise ValueError(f'chunk_shape must contain {len(scan_shape)} positive integer(s).')
    return tuple(min(int(n), size) for n, size in zip(lengths, scan_shape))


def _remaining_scan_slices(scan_shape, chunk_shape, fast_axis=-1):
    """Cover the scan exactly once, excluding the already-written origin probe."""
    if len(scan_shape) == 1:
        for start in range(1, scan_shape[0], chunk_shape[0]):
            yield (slice(start, min(start + chunk_shape[0], scan_shape[0])),)
        return
    if fast_axis == 0:
        for pair in _remaining_scan_slices(scan_shape[::-1], chunk_shape[::-1]):
            yield pair[::-1]
        return
    height, width = scan_shape
    rows, columns = chunk_shape
    for start in range(1, width, columns):
        yield slice(0, 1), slice(start, min(start + columns, width))
    for y in range(1, height, rows):
        for x in range(0, width, columns):
            yield slice(y, min(y + rows, height)), slice(x, min(x + columns, width))


def _transformed_block(reader, scan_slices, transform, output_pattern_shape,
                       output_dtype=None):
    """Read one basic slice and construct the same calibrated block as the reader.

    The reader protocol is HyperData.open's context-managed DiffractionSource.
    An independent copy prevents transforms from mutating a NumPy mapping.
    Direct slices avoid
    the iter_chunks generator retaining a previous input during the next read.
    """
    reader._require_open()
    array = np.array(reader._dataset[scan_slices + (slice(None), slice(None))], copy=True)
    block = reader._make_block(array, scan_slices)
    transformed = transform(block, scan_slices)
    if not isinstance(transformed, reader._hyperdata_type):
        raise TypeError('transform must return a HyperData object.')
    array = transformed.array
    scan_shape = tuple(selection.stop - selection.start for selection in scan_slices)
    expected_shape = scan_shape + output_pattern_shape
    if not isinstance(array, np.ndarray) or array.shape != expected_shape:
        raise ValueError(
            f'transform must preserve scan shape and return shape {expected_shape}; '
            f'got {getattr(array, "shape", None)}.'
        )
    if array.dtype.kind not in 'biufc' or array.dtype.itemsize > _PROBE_OUTPUT_ITEMSIZE:
        raise TypeError('transform output must contain supported numeric or Boolean data.')
    if output_dtype is not None and array.dtype != output_dtype:
        raise ValueError(
            f'transform output dtype changed from {output_dtype} to {array.dtype}.'
        )
    return transformed


def _write_block(dataset, reader, scan_slices, transform, output_pattern_shape):
    # Keep all block references local so they disappear before the next read.
    transformed = _transformed_block(
        reader, scan_slices, transform, output_pattern_shape, dataset.dtype,
    )
    dataset[scan_slices + (slice(None), slice(None))] = transformed.array


def _stream_destination(source, destination, *, overwrite, atomic, progress, compression):
    """Validate publication controls and reject any alias of the source file."""
    for name, value in (('overwrite', overwrite), ('atomic', atomic), ('progress', progress)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be a boolean.')
    if compression is not None and not isinstance(compression, str):
        raise ValueError('compression must be a string or None.')
    source, destination = Path(source).expanduser(), Path(destination).expanduser()
    if not destination.suffix:
        destination = destination.with_suffix('.4denoise')
    if destination.suffix.lower() not in {'.4denoise', '.h5', '.hdf5', '.hdf'}:
        raise ValueError('destination must be a HyperData/HDF5 file path.')
    if source.resolve() == destination.resolve() or (
        source.exists() and destination.exists() and source.samefile(destination)
    ):
        raise ValueError('source and destination must be different files.')
    if (destination.exists() or destination.is_symlink()) and not overwrite:
        raise FileExistsError(f"'{destination}' exists; use overwrite=True to replace it.")
    if destination.is_dir():
        raise IsADirectoryError(f"'{destination}' is a directory.")
    if not destination.parent.is_dir():
        raise FileNotFoundError(f"Output directory '{destination.parent}' does not exist.")
    return destination


def _create_saved_dataset(file, shape, dtype, metadata, compression, compression_opts, *, chunks=True):
    """Write the normal HyperData save schema without an eager numerical array."""
    file.attrs['fourdenoise_format'] = _HYPERDATA_HDF5_FORMAT
    file.attrs['format_version'] = _HYPERDATA_HDF5_VERSION
    file.attrs['saved_class'] = 'HyperData'
    file.attrs['array_ndim'] = len(shape)
    file.attrs['array_dtype'] = str(dtype)
    options = {} if compression is None else {'compression': compression}
    if compression is not None and compression_opts is not None:
        options['compression_opts'] = compression_opts
    dataset = file.create_dataset('array', shape=shape, dtype=dtype, chunks=chunks, **options)
    group = file.create_group('metadata')
    group.attrs['kind'] = 'dict'
    for key, value in metadata.items():
        _write_hdf5_value(group, key, value, compression=compression, compression_opts=compression_opts)
    return dataset


def _stream_resize(reader, destination, shape, domain, method='area', *,
                   working_memory_mb=None, compression='gzip', compression_opts=4,
                   overwrite=False, atomic=True, progress=True):
    """Resize global scan/detector coordinates into a saved array, never per-block bins.

    Borrow the source without closing it. The tiled resampler spans global
    fractional bins and halos, including those crossing reader-chunk boundaries.
    Reserve one Rosetta IO chunk before planning numerical work buffers.
    """
    reader._require_open()
    destination_path = _stream_destination(
        reader.filename, destination, overwrite=overwrite, atomic=atomic,
        progress=progress, compression=compression,
    )
    axes, full_shape = _resize_spec(reader.shape, shape, domain)
    domain = domain.lower()
    effective_memory = reader._reader_working_memory(working_memory_mb)
    polar = reader._metadata.get('polar_metadata') if domain == 'reciprocal' else None
    plan = _resize_plan(reader.shape, reader.dtype, full_shape, axes, method,
                        working_memory_mb=effective_memory, polar_metadata=polar)
    metadata = reader.metadata
    metadata.update(_transform_geometry(
        metadata, reader.shape, full_shape, 'resize', domain=domain, method=plan['method'],
    ))
    metadata['unfold_metadata'] = None
    metadata['processing_history'] = _encode_history(_record(
        reader._history, 'resize', dict(domain=domain, shape=shape, method=plan['method']),
        full_shape, plan['result_dtype'], streamed=True,
    ))
    temporary = None
    try:
        if atomic:
            descriptor, name = tempfile.mkstemp(
                prefix=f'.{destination_path.name}.', suffix='.tmp', dir=destination_path.parent,
            )
            os.close(descriptor)
            temporary = Path(name)
        with h5py.File(temporary or destination_path, 'w' if atomic or overwrite else 'x') as file:
            dataset = _create_saved_dataset(
                file, full_shape, plan['result_dtype'], metadata, compression, compression_opts,
            )
            del metadata
            with tqdm(total=prod(full_shape), desc='Resizing', unit='pixels', disable=not progress) as bar:
                _resize_array(reader._dataset, full_shape, axes, plan['method'],
                              working_memory_mb=effective_memory, polar_metadata=polar,
                              out=dataset, on_tile=bar.update)
        if atomic:
            if overwrite:
                os.replace(temporary, destination_path)
            else:
                os.link(temporary, destination_path)
        return str(destination_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _copy_unfold_metadata(reader, destination):
    """Copy an intact saved traversal without materializing excluded pixels."""
    group = reader._dataset.file['metadata']
    group.copy('unfold_metadata', destination['metadata'])
    saved = destination['metadata/unfold_metadata']
    if 'preserved_values_nbytes' not in saved:
        # Version 1.0 did not record this count. Inspect dataset headers only.
        size = 0
        for key in ('original_values', 'excess_values'):
            if key in saved:
                entry = saved[key]
                arrays = entry.values() if isinstance(entry, h5py.Group) else (entry,)
                size += sum(a.nbytes for a in arrays if isinstance(a, h5py.Dataset))
        _write_hdf5_value(saved, 'preserved_values_nbytes', size)


def _stream_intensity(reader, destination, operation, method, **options):
    """Build single-pass local or two-pass global intensity transforms."""
    reader._require_open()
    if method not in ('global', 'local'):
        raise ValueError("method must be 'global' or 'local'.")
    if reader.dtype.kind not in 'biuf':
        raise ValueError(f'{operation} requires a nonempty, real-valued numeric array.')

    def prepare(source, lengths):
        stats = None
        if method == 'global':
            with tqdm(total=prod(source.scan_shape), desc='Global statistics',
                      disable=not options.get('progress', True)) as bar:
                for slices in _source_chunk_slices(source.shape, lengths, _fast_scan_axis(source._dataset)):
                    array = source._dataset[slices + (slice(None), slice(None))]
                    current = _intensity_stats(
                        array, method, operation, origin=None if stats is None else stats.origin,
                    )
                    if stats is None:
                        stats = current
                    else:
                        stats.combine(current, operation)
                    bar.update(prod(array.shape[:-2]))
                    del array

        def apply(block, slices):
            return block._spawn(_rescale_intensity(block.array, method, operation, stats))

        return apply

    return _stream_transform(
        reader, destination, output_pattern_shape=reader.pattern_shape,
        history_step=(operation, dict(method=method)),
        prepare=prepare, preserve_unfold=True, extra_bytes_per_pixel=64, **options,
    )


def _stream_alignment(reader, destination, alignment, *, working_memory_mb,
                      chunk_shape, progress, overwrite, atomic, compression, compression_opts):
    """Measure a single scan crop before writing aligned blocks and final statistics."""
    reader._require_open()
    _stream_destination(reader.filename, destination, overwrite=overwrite, atomic=atomic,
                        progress=progress, compression=compression)
    budget = _working_memory_bytes(reader._reader_working_memory(working_memory_mb))
    limits = _scan_chunk_limits(reader.scan_shape, chunk_shape)
    is_disk = alignment.method == 'disk'
    # Include FFT work on a padded search region, local fits and moments.
    fixed = alignment.workspace_nbytes
    available = budget - fixed
    if available < 1:
        raise ValueError('working_memory_mb is too small for alignment workspace.')
    plan = _stream_transform_plan(
        reader.shape, reader.dtype, reader.pattern_shape, available / 1024**2,
        extra_bytes_per_pixel=128,
    )
    fast = _fast_scan_axis(reader._dataset)
    lengths = _block_lengths(reader.shape, plan['max_patterns'], limits, fast)

    def reference(operation):
        if operation not in ('mean', 'min', 'max', 'std'):
            raise ValueError("Streamed radius_operation must be 'mean', 'min', 'max' or 'std'; "
                             "or supply a fixed radius_reference_dp.")
        return _reduce_diffraction(reader._dataset, operation, chunk_limits=lengths,
                                   working_memory_mb=available / 1024**2)

    alignment.configure(reference)
    cache = None
    if is_disk or alignment.collect:
        # Cache only two scalars per position when they fit. Otherwise
        # remeasure centers from each block during the write pass.
        cache_bytes = prod(reader.scan_shape) * 2 * np.dtype('float64').itemsize
        if not alignment.collect and cache_bytes <= min(
                available // 4, available - plan['fixed_bytes'] - plan['pattern_bytes']):
            cache = np.empty(reader.scan_shape + (2,))
            available -= cache_bytes
            fixed += cache_bytes
            plan = _stream_transform_plan(
                reader.shape, reader.dtype, reader.pattern_shape, available / 1024**2,
                extra_bytes_per_pixel=128,
            )
            lengths = _block_lengths(reader.shape, plan['max_patterns'], limits, fast)
        with tqdm(total=prod(reader.scan_shape), desc='Measuring beam centers', disable=not progress) as bar:
            for slices in _source_chunk_slices(reader.shape, lengths, fast):
                block = reader._dataset[slices + (slice(None), slice(None))]
                centers = alignment.measure(block, slices)
                if cache is not None:
                    cache[slices] = centers
                bar.update(prod(block.shape[:-2]))
                del block, centers
        alignment.plan_crop()

    def apply(block, slices):
        centers = None if cache is None else cache[slices]
        array = alignment.apply(block.array, centers, slices=slices)
        return block._spawn(array, center_beam_metadata=None)

    path = _stream_transform(
        reader, destination, transform=apply, indexed=True,
        history_step=('alignment', alignment.parameters),
        output_pattern_shape=alignment.output_shape,
        working_memory_mb=(_working_memory_bytes(working_memory_mb) - fixed) / 1024**2,
        chunk_shape=lengths, progress=progress, overwrite=overwrite, atomic=atomic,
        compression=compression, compression_opts=compression_opts,
        extra_bytes_per_pixel=128, final_beam=alignment.metadata,
    )
    return alignment.result(path)


def _stream_transform(source, destination, *, reader_factory=None, transform=None,
                      output_pattern_shape, working_memory_mb=None,
                      hdf5_dataset=None, compression='gzip', compression_opts=4,
                      overwrite=False, atomic=True, progress=True, chunk_shape=None,
                      indexed=False, prepare=None, preserve_unfold=False,
                      extra_bytes_per_pixel=0, final_beam=None, history_step=None):
    """Write an independent diffraction-pattern transform to disk and return its path.

    ``source`` can be an already-open DiffractionSource (borrowed, not closed),
    or a path with a ``reader_factory`` such as ``HyperData.open``.
    ``transform(block)`` must
    return HyperData with unchanged scan axes and the supplied diffraction
    shape, a stable numeric dtype, and no internal progress bar. For an indexed
    transform, pass the global scan slices as the second argument. Alternatively
    ``prepare(reader, lengths)`` returns such a transform after a bounded
    reduction pass. A one-pattern probe discovers
    dtype and output metadata; it is written once and released before the next
    read. The memory plan is checked BEFORE any probe read or allocation.

    All metadata follows the first transformed block, including the global
    real origin, acquisition, R/Q, reciprocal, polar, cepstral and center-beam
    fields. Only shape-preserving value operations opt in to copying the
    source's full undo payload directly from disk; partial undo data is ignored.

    The budget follows _stream_transform_plan, not an arbitrary callable's
    total RAM use. Source/output arrays stay on disk; only current scan blocks
    are held. The default budget is _working_memory_bytes(None)'s 256 MiB.
    Atomic output uses a same-directory temporary file and publishes only
    after the output file closes. Path-owned readers also close before
    publication; borrowed sources stay open. Failed atomic writes remove
    the temporary file and preserve an existing destination. ``atomic=False``
    explicitly allows an incomplete destination on failure. Existing files
    require ``overwrite=True``; source aliases (including hardlinks) are never
    valid destinations. No eager output object is returned.
    """
    opened = not isinstance(source, (str, os.PathLike))
    if prepare is not None:
        if not callable(prepare) or transform is not None:
            raise TypeError('Supply either a transform or a preparation callback.')
    elif not callable(transform) or (not opened and not callable(reader_factory)):
        raise TypeError('reader_factory and transform must be callable for path inputs.')
    if opened:
        if not callable(getattr(source, '_require_open', None)):
            raise TypeError('source must be a path or an open DiffractionSource.')
        source._require_open()
        if hdf5_dataset is not None or reader_factory is not None:
            raise ValueError('An opened source already has its reader and dataset selected.')
    output_pattern_shape = _pattern_shape(output_pattern_shape)
    _working_memory_bytes(working_memory_mb)
    source_path = Path(source.filename if opened else source).expanduser()
    destination_path = _stream_destination(
        source_path, destination, overwrite=overwrite, atomic=atomic,
        progress=progress, compression=compression,
    )

    temporary_path = None
    try:
        context = nullcontext(source) if opened else reader_factory(source_path, hdf5_dataset=hdf5_dataset)
        with context as reader:
            effective_memory = reader._reader_working_memory(working_memory_mb)
            chunk_limits = _scan_chunk_limits(reader.scan_shape, chunk_shape)
            probe = _stream_transform_plan(
                reader.shape, reader.dtype, output_pattern_shape, effective_memory,
                extra_bytes_per_pixel=extra_bytes_per_pixel,
            )
            if preserve_unfold and output_pattern_shape != reader.pattern_shape:
                raise ValueError('Cannot preserve unfolding metadata after a geometry change.')
            fast = _fast_scan_axis(reader._dataset)
            if prepare is not None:
                lengths = _block_lengths(reader.shape, probe['max_patterns'], chunk_limits, fast)
                apply = prepare(reader, lengths)
            elif indexed:
                apply = transform
            else:
                def apply(block, slices):
                    return transform(block)
            scan_shape = tuple(map(int, reader.shape[:-2]))
            first_slices = (slice(0, 1),) * len(scan_shape)
            first = _transformed_block(reader, first_slices, apply, output_pattern_shape)
            output_dtype = first.array.dtype
            plan = _stream_transform_plan(
                reader.shape, reader.dtype, output_pattern_shape, effective_memory,
                output_dtype=output_dtype, extra_bytes_per_pixel=extra_bytes_per_pixel,
            )
            lengths = _block_lengths(reader.shape, plan['max_patterns'], chunk_limits, fast)
            metadata = {key: deepcopy(getattr(first, key)) for key in _METADATA_KEYS}
            # Ordinary pattern transforms already resolve parameters in
            # HyperData. Record that operation once for the full geometry.
            if history_step is None:
                step = first._history[-1]
                history_step = ((step['operation'], step['parameters'])
                                if len(first._history) > 1 else ('transform', {}))
            if final_beam is not None:
                del metadata['center_beam_metadata']
            copy_undo = preserve_unfold and reader.has_unfold_metadata
            if not copy_undo:
                metadata['unfold_metadata'] = None
            metadata['rq_calibration'] = (
                deepcopy(first.rq_calibration.to_dict())
                if first.rq_calibration is not None else None
            )
            if atomic:
                descriptor, name = tempfile.mkstemp(
                    prefix=f'.{destination_path.name}.', suffix='.tmp',
                    dir=destination_path.parent,
                )
                os.close(descriptor)
                temporary_path = Path(name)
            write_path = temporary_path or destination_path
            with h5py.File(write_path, 'w' if atomic or overwrite else 'x') as file:
                full_shape = scan_shape + output_pattern_shape
                dataset = _create_saved_dataset(
                    file, full_shape, output_dtype, metadata, compression, compression_opts,
                    chunks=(1,) * len(scan_shape) + output_pattern_shape,
                )
                if copy_undo:
                    _copy_unfold_metadata(reader, file)
                del metadata
                dataset[first_slices + (slice(None), slice(None))] = first.array
                del first
                with tqdm(total=prod(scan_shape), desc='Diffraction patterns',
                          disable=not progress) as bar:
                    bar.update(1)
                    for scan_slices in _remaining_scan_slices(scan_shape, lengths, fast):
                        _write_block(dataset, reader, scan_slices, apply, output_pattern_shape)
                        bar.update(prod(selection.stop - selection.start for selection in scan_slices))
                if final_beam is not None:
                    _write_hdf5_value(file['metadata'], 'center_beam_metadata', final_beam(),
                                      compression=compression, compression_opts=compression_opts)
                # A one-pass alignment knows the final fit counts only now.
                operation, parameters = history_step
                steps = _record(reader._history, operation,
                                parameters() if callable(parameters) else parameters,
                                full_shape, output_dtype, streamed=True)
                _write_hdf5_value(file['metadata'], 'processing_history', _encode_history(steps),
                                  compression=compression, compression_opts=compression_opts)
        if atomic:
            if overwrite:
                os.replace(temporary_path, destination_path)
            else:
                # Link publication fails rather than clobbering a racing writer.
                os.link(temporary_path, destination_path)
        return str(destination_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
