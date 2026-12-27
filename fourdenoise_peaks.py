"""Peak-scan results and bounded source routing around the existing detector.

No detection algorithm is duplicated here. Object factories supplied by the
source keep this module independent of the public fourdenoise import.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import prod
from numbers import Integral
from pathlib import Path
import os
import tempfile

import h5py
import numpy as np
from scipy.fft import next_fast_len
from tqdm import tqdm

from fourdenoise_geometry import _resolve_unit_mode
from fourdenoise_history import _encode_history, _initial_history
from fourdenoise_io import (
    _PEAK_SCAN_HDF5_FORMAT, _decode_hdf5_value, _read_hdf5_value, _write_hdf5_value,
)
from fourdenoise_reductions import _fast_scan_axis, _scan_block_slices, _working_memory_bytes
from fourdenoise_streaming import _stream_destination


def _peak_layout(value, name, scan_shape=None, *, allow_shared=True):
    """Interpret a global table, dense scan, or ragged scan without upcasting it.

    A per-pattern entry has shape (n, 2) for coordinates or (n,) for
    intensities. Object arrays such as PeakScanResult.coords have only the
    scan dimensions; the local entry is checked at the point of use.
    """
    weights = name == 'intensity_array'
    local_ndim = 1 if weights else 2
    try:
        data = np.asarray(value)
    except ValueError:
        try:
            data = np.asarray(value, dtype=object)
        except ValueError as exc:
            raise ValueError(f'{name} must have a rectangular scan grid of peak sets.') from exc
    if (not weights and data.ndim in (2, 3) and data.shape[-1] == 0
            and data.shape[:-1] == scan_shape):
        # [[], ...] is a valid set of empty peak sets, not a (0, 2) table.
        data = data.reshape(*data.shape, 2)
    if data.dtype == object and data.ndim in (1, 2):
        shape = data.shape
        # Distinguish irregular scan rows from valid ragged peak vectors.
        if data.ndim == 1 and not weights:
            for entry in data:
                sample = np.asarray(entry, dtype=object)
                if sample.size and (sample.ndim != 2 or sample.shape[1] != 2):
                    raise ValueError(f'{name} must use a rectangular scan grid and (n_peaks, 2) entries.')
                if sample.size:
                    break
    else:
        if (data.ndim < local_ndim or data.ndim > local_ndim + 2
                or (not weights and data.shape[-1] != 2)):
            expected = '(n_peaks,)' if weights else '(n_peaks, 2)'
            raise ValueError(f'{name} must have per-pattern shape {expected}.')
        shape = data.shape[:-local_ndim]
    if not allow_shared and not shape:
        raise ValueError('centers must have shape (N, n_peaks, 2) or (Ry, Rx, n_peaks, 2).')
    if not all(shape):
        raise ValueError(f'{name} must have nonempty scan axes.')
    if scan_shape is not None and shape and shape != scan_shape:
        raise ValueError(f'{name} must be shared or match the centers scan shape {scan_shape}, got {shape}.')
    return data, shape


def _peak_table_plan(scan_shape, coordinates, name, real_mask):
    """Validate scan geometry and decide whether to retain per-pattern tables."""
    if real_mask is not None:
        if len(scan_shape) != 2:
            raise ValueError("real_mask is only supported for 4D datasets.")
        real_mask = np.asarray(real_mask)
        if real_mask.shape != scan_shape:
            raise ValueError(f"real_mask must have shape {scan_shape}, got {real_mask.shape}.")
        if real_mask.dtype.kind != 'b':
            raise TypeError('real_mask must be a boolean array.')

    tables, layout = _peak_layout(coordinates, name, scan_shape)
    # Keep the nested-list API even when a particular scan happens to have
    # the same number of peaks everywhere. A shared list of pairs is dense.
    ragged = bool(layout) and (tables.dtype == object or isinstance(coordinates, list))
    return tables, layout, ragged, real_mask


def _map_peak_tables(array, coordinates, name, operation, *, refine, real_mask,
                     progress, description):
    """Apply one per-pattern operation to common, dense or ragged pixel tables."""
    scan_shape = array.shape[:-2]
    tables, layout, ragged, real_mask = _peak_table_plan(scan_shape, coordinates, name, real_mask)
    tail = (2,) if refine else ()
    if ragged:
        result = np.empty(scan_shape, dtype=object)
    else:
        result = np.zeros(scan_shape + (tables.shape[-2],) + tail, dtype=float)
    for index in tqdm(np.ndindex(scan_shape), total=prod(scan_shape),
                      desc=description, disable=not progress):
        local = tables[index] if layout else tables
        if ragged:
            local = np.asarray(local)
            if not local.size:
                local = np.empty((0, 2))
            if local.ndim != 2 or local.shape[-1] != 2:
                raise ValueError(f'{name} at {index} must have shape (n_peaks, 2).')
        if real_mask is not None and not real_mask[index]:
            if ragged:
                result[index] = np.zeros((len(local),) + tail, dtype=float)
            continue
        result[index] = operation(array[index], local)
    return result.tolist() if ragged else result


def _finite_peak_scalar(value, name, *, positive=False, nonnegative=False):
    """Validate scalar detector parameters identically for eager/streamed paths."""
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f'{name} must be a finite scalar.')
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite scalar.') from exc
    if not np.isfinite(value):
        raise ValueError(f'{name} must be a finite scalar.')
    if positive and value <= 0:
        raise ValueError(f'{name} must be positive.')
    if nonnegative and value < 0:
        raise ValueError(f'{name} must be non-negative.')
    return value


def _validate_peak_options(radius, min_distance, trench_width=1.0,
                           kernel_amp=1.0, trench_amp=-0.5, threshold_abs=1.0,
                           threshold_rel=None, r_range=None, n_fold=None,
                           sym_mode='none', sym_tolerance_px=2.0,
                           center_tolerance_px=2.0, orbit_min_fraction=0.5,
                           reorder=False, return_details=False):
    """Normalize options without touching source pixels or allocating a template."""
    if not isinstance(return_details, (bool, np.bool_)):
        raise ValueError('return_details must be a Boolean value.')
    radius = _finite_peak_scalar(radius, 'radius', positive=True)
    trench_width = _finite_peak_scalar(trench_width, 'trench_width', positive=True)
    kernel_amp = _finite_peak_scalar(kernel_amp, 'kernel_amp')
    trench_amp = _finite_peak_scalar(trench_amp, 'trench_amp')
    if kernel_amp <= trench_amp:
        raise ValueError('kernel_amp must exceed trench_amp.')
    if isinstance(min_distance, (bool, np.bool_)) or not isinstance(min_distance, Integral) or min_distance < 1:
        raise ValueError('min_distance must be a positive integer.')
    min_distance = int(min_distance)
    if threshold_abs is not None:
        threshold_abs = _finite_peak_scalar(threshold_abs, 'threshold_abs')
    if threshold_rel is not None:
        threshold_rel = _finite_peak_scalar(threshold_rel, 'threshold_rel', nonnegative=True)
        if threshold_rel > 1:
            raise ValueError('threshold_rel must be between 0 and 1.')
    if r_range is not None:
        try:
            limits = np.asarray(r_range, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError('r_range must be a finite (r_min, r_max) pair.') from exc
        if limits.shape != (2,) or not np.all(np.isfinite(limits)) or not 0 <= limits[0] < limits[1]:
            raise ValueError('r_range must satisfy 0 <= r_min < r_max.')
        r_range = tuple(map(float, limits))
    if n_fold is not None:
        if isinstance(n_fold, (bool, np.bool_)) or not isinstance(n_fold, Integral) or n_fold < 1:
            raise ValueError('n_fold must be a positive integer or None.')
        n_fold = int(n_fold)
    if not isinstance(sym_mode, str) or sym_mode not in ('none', 'repair', 'prune', 'both'):
        raise ValueError("sym_mode must be 'none', 'repair', 'prune', or 'both'.")
    if sym_mode != 'none' and (n_fold is None or n_fold < 2):
        raise ValueError('sym_mode requires n_fold >= 2.')
    if not isinstance(reorder, (bool, np.bool_)):
        raise ValueError('reorder must be a Boolean value.')
    if reorder and (n_fold is None or n_fold < 2):
        raise ValueError('reorder=True requires n_fold >= 2.')
    sym_tolerance_px = _finite_peak_scalar(sym_tolerance_px, 'sym_tolerance_px', positive=True)
    center_tolerance_px = _finite_peak_scalar(center_tolerance_px, 'center_tolerance_px', nonnegative=True)
    orbit_min_fraction = _finite_peak_scalar(orbit_min_fraction, 'orbit_min_fraction', positive=True)
    if orbit_min_fraction > 1:
        raise ValueError('orbit_min_fraction must be in (0, 1].')
    return dict(radius=radius, min_distance=min_distance, trench_width=trench_width,
                kernel_amp=kernel_amp, trench_amp=trench_amp, threshold_abs=threshold_abs,
                threshold_rel=threshold_rel, r_range=r_range, n_fold=n_fold,
                sym_mode=sym_mode, sym_tolerance_px=sym_tolerance_px,
                center_tolerance_px=center_tolerance_px, orbit_min_fraction=orbit_min_fraction,
                reorder=bool(reorder), return_details=bool(return_details))


_PEAK_FIELDS = ('coords', 'scores', 'synthetic_mask', 'orbit_ids')
_PEAK_SCAN_VERSION = '1.0'


def _peak_file_schema(file):
    """Validate headers before allocating the scan index or any peak columns."""
    if _decode_hdf5_value(file.attrs.get('fourdenoise_format')) != _PEAK_SCAN_HDF5_FORMAT:
        raise ValueError('Not a saved 4Denoise peak collection.')
    if _decode_hdf5_value(file.attrs.get('format_version')) != _PEAK_SCAN_VERSION:
        raise ValueError('Unsupported peak-collection format_version.')
    try:
        scan_shape = tuple(file.attrs.get('scan_shape', ()))
    except TypeError as exc:
        raise ValueError('Peak file has an invalid scan_shape.') from exc
    if len(scan_shape) not in (1, 2) or any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 1 for n in scan_shape
    ):
        raise ValueError('Peak file has an invalid scan_shape.')
    scan_shape = tuple(map(int, scan_shape))
    names = _PEAK_FIELDS + ('starts', 'counts', 'processed_mask')
    has_intensities = file.attrs.get('has_intensities', False)
    if not isinstance(has_intensities, (bool, np.bool_)) or bool(has_intensities) != ('intensities' in file):
        raise ValueError('Peak file has an inconsistent has_intensities flag.')
    if has_intensities:
        names += ('intensities',)
    if any(name not in file or not isinstance(file[name], h5py.Dataset) for name in names):
        raise ValueError('Peak file is missing a required numeric dataset.')
    total = file['coords'].shape[0] if file['coords'].ndim == 2 else -1
    for name in names:
        expected = (total, 2) if name == 'coords' else (total,)
        if name in ('starts', 'counts', 'processed_mask'):
            expected = scan_shape
        kinds = 'iuf'
        if name in ('starts', 'counts', 'orbit_ids'):
            kinds = 'iu'
        elif name in ('processed_mask', 'synthetic_mask'):
            kinds = 'b'
        if file[name].shape != expected or file[name].dtype.kind not in kinds:
            raise ValueError(f'Peak file has incompatible shape/dtype for {name}.')
    return scan_shape, names, total


def _peak_file_index(file, total):
    """Validate nonempty intervals partition the table in any block order."""
    starts, counts, mask = (file[key][()] for key in ('starts', 'counts', 'processed_mask'))
    if (np.any(starts < 0) or np.any(counts < 0)
            or np.any(starts > total) or np.any(counts > total)):
        raise ValueError('Peak file has out-of-range starts/counts.')
    starts = starts.astype(np.int64, copy=False)
    counts = counts.astype(np.int64, copy=False)
    if np.any(counts > total - starts):
        raise ValueError('Peak file has out-of-range starts/counts.')
    if np.any(counts[~mask] != 0) or sum(map(int, counts.flat)) != total:
        raise ValueError('Peak file counts disagree with the processed mask or total peak count.')
    order = np.flatnonzero(counts)
    if order.size:
        first = starts.ravel()[order]
        if np.any(first[1:] < first[:-1]):
            indices = np.argsort(first)
            order, first = order[indices], first[indices]
        if first[0] != 0 or not np.array_equal(np.diff(first), counts.ravel()[order[:-1]]):
            raise ValueError('Peak file contains overlapping or missing peak-table ranges.')
    return starts, counts, mask, order


def _peak_file_metadata(file, scan_shape, *, summary=False):
    if 'metadata' not in file or not isinstance(file['metadata'], h5py.Group):
        raise ValueError('Peak file is missing metadata.')
    if summary:
        group = file['metadata']
        keys = ('scan_shape', 'pattern_shape', 'source_dtype', 'source_history',
                'detector_options', 'search_center_pixels', 'intensity_radius_pixels')
        metadata = {key: _read_hdf5_value(group, key) for key in keys if key in group}
        source = group.get('source_metadata')
        if source is not None:
            if not isinstance(source, h5py.Group):
                raise ValueError('Peak file has invalid source metadata.')
            metadata['source_metadata'] = {
                key: _read_hdf5_value(source, key)
                for key in ('real_units', 'real_origin', 'real_conv_factor') if key in source
            }
    else:
        metadata = _read_hdf5_value(file, 'metadata')
    if (not isinstance(metadata, dict) or not isinstance(metadata.get('source_metadata', {}), dict)
            or not np.array_equal(metadata.get('scan_shape'), scan_shape)):
        raise ValueError('Peak file metadata has an incompatible scan shape.')
    if 'source_history' in metadata:
        pattern = metadata.get('pattern_shape')
        if (not isinstance(pattern, (tuple, list)) or len(pattern) != 2
                or not isinstance(metadata.get('source_dtype'), str)
                or not isinstance(metadata['source_history'], str)):
            raise ValueError('Peak file has invalid source history metadata.')
        metadata['source_history'] = list(_initial_history(
            scan_shape + tuple(pattern), metadata['source_dtype'],
            saved=metadata['source_history'],
        ))
    return metadata


_MAP_FIELDS = ('observed_counts', 'total_intensity', 'median_score', 'repair_fraction', 'status')


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class PeakDiagnostics(Mapping):
    """Scan-shaped measurements with no per-peak arrays or open file handles.

    Obtain a result from :meth:`PeakScanResult.diagnostics` or :meth:`load`.
    The five maps are accessible as attributes and by name, for example
    ``maps.observed_counts`` or ``maps['observed_counts']``. Measured
    counts and raw window sums are zero for a searched but empty pattern
    and NaN for a skipped one. The intensity map is None without integration.
    Median score uses finite measured rows only; repair fraction divides
    generated rows by all returned rows. Undefined ratios are NaN.

    Status is one of ``skipped``, ``empty``, ``repaired_only`` and
    ``measured``. A measured peak is a detector candidate, not proof of
    crystallinity. ``metadata`` contains scan calibration, detector settings
    and the source history if recorded, not the full acquisition metadata.
    """

    observed_counts: np.ndarray
    total_intensity: np.ndarray | None
    median_score: np.ndarray
    repair_fraction: np.ndarray
    status: np.ndarray
    metadata: dict

    def __getitem__(self, key):
        if key not in _MAP_FIELDS:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self):
        return iter(_MAP_FIELDS)

    def __len__(self):
        return len(_MAP_FIELDS)

    @property
    def scan_shape(self):
        """Original stack length or scan grid."""
        return self.observed_counts.shape

    @property
    def processed_mask(self):
        """True for evaluated positions, including patterns with zero peaks."""
        return self.status != 'skipped'

    def show(self, *, axis_units='auto', figsize=(13, 7.5), show=True):
        """Plot the five maps and a measured-count histogram; return (fig, axes)."""
        from fourdenoise_diagnostics import _plot_peak_diagnostics

        return _plot_peak_diagnostics(self, axis_units=axis_units, figsize=figsize, show=show)

    @classmethod
    def load(cls, filename, *, working_memory_mb=None):
        """Summarize a numeric peak file without materializing its ragged arrays.

        Checks the table layout and scan index, then reads scores, synthetic
        flags and optional intensities in contiguous blocks. Coordinates and
        orbit IDs are not read or checked for content. Use
        :meth:`PeakScanResult.load` if you need the individual spots.

        ``working_memory_mb`` (MiB) covers the index, numeric column blocks
        and reduction scratch. It must fit the index and at least one full
        pattern's rows for an exact median. The returned maps, metadata, HDF5
        caches and allocator overhead are separate. No source file is reopened
        and no diagnostic maps are written to disk.
        """
        budget = _working_memory_bytes(working_memory_mb)
        with h5py.File(filename, 'r', rdcc_nbytes=128 * 1024) as file:
            shape, names, total = _peak_file_schema(file)
            # During range validation: starts, counts, mask, ordered row IDs,
            # selected offsets and the cumulative sum plus sorting scratch.
            available = budget - 96 * prod(shape)
            if available < 0:
                raise ValueError('working_memory_mb is too small for the peak scan index.')
            starts, counts, mask, order = _peak_file_index(file, total)
            metadata = _peak_file_metadata(file, shape, summary=True)
            integrated = 'intensities' in names
            columns = {name: file[name] for name in ('scores', 'synthetic_mask', 'intensities')
                       if name in names}
            row_bytes = 64 + 2 * sum(column.dtype.itemsize for column in columns.values())
            limit = min(65536, available // row_bytes)
            largest = int(counts.max())
            if largest > available // row_bytes:
                raise ValueError('working_memory_mb must fit the scan index and one pattern of peak rows.')
            rows = _peak_file_rows(columns, starts.ravel(), counts.ravel(), order, max(limit, largest))
            return cls._summarize(mask, integrated, rows, metadata)

    @classmethod
    def _summarize(cls, mask, integrated, rows, metadata):
        """Share handling of empty, skipped, measured and synthetic entries."""
        observed = np.where(mask, 0., np.nan)
        intensity = observed.copy() if integrated else None
        median = np.full(mask.shape, np.nan)
        fraction = np.full(mask.shape, np.nan)
        status = np.where(mask, 'empty', 'skipped').astype('U13')
        for i, scores, synthetic, values in rows:
            if not len(scores):
                continue
            keep = ~synthetic
            measured = np.count_nonzero(keep)
            observed.flat[i] = measured
            fraction.flat[i] = (len(scores) - measured) / len(scores)
            status.flat[i] = 'measured' if measured else 'repaired_only'
            selected = scores[keep & np.isfinite(scores)]
            if len(selected):
                median.flat[i] = np.median(selected, overwrite_input=True)
            if integrated:
                intensity.flat[i] = np.sum(values[keep], dtype=float)
        source = metadata.get('source_metadata', {})
        calibration = {key: deepcopy(source[key]) for key in ('real_units', 'real_conv_factor', 'real_origin')
                       if key in source}
        for key in ('detector_options', 'search_center_pixels', 'intensity_radius_pixels', 'source_history'):
            if key in metadata:
                calibration[key] = deepcopy(metadata[key])
        return cls(observed, intensity, median, fraction, status, calibration)


def _peak_file_rows(columns, starts, counts, order, limit):
    """Read consecutive table ranges, returning positions in original scan indexing."""
    stop = 0
    for i in order:
        first = int(starts[i])
        last = first + int(counts[i])
        if last > stop:
            # The final row views can keep the previous buffer alive briefly.
            start = first
            stop = min(start + limit, len(columns['scores']))
            block = {key: column[start:stop] for key, column in columns.items()}
        rows = slice(first - start, last - start)
        yield (i, block['scores'][rows], block['synthetic_mask'][rows],
               block['intensities'][rows] if 'intensities' in block else None)


@dataclass(slots=True, repr=False, eq=False)
class PeakScanResult:
    """Ragged peak arrays indexed by the original scan position.

    ``coords``, ``scores``, ``synthetic_mask`` and ``orbit_ids`` are object
    arrays with shape (Ry, Rx) for a 4D scan or (N,) for a 3D stack. Each
    ``coords[index]`` has shape (n_peaks, 2), in (y, x) order. The other entries
    have matching row order. ``intensities`` has the same ragged structure when
    requested, otherwise None. These are raw circular-window sums, not template
    correlation scores or background-corrected estimates. Symmetry-generated
    rows have NaN scores/intensities and True synthetic_mask.

    ``processed_mask`` distinguishes masked-out positions from evaluated
    patterns containing zero peaks. Masked-out entries are empty arrays.
    ``metadata`` records coordinate units/convention, pixel detection settings,
    resolved beam/search center, scan geometry and original source metadata.
    ``metadata['source_history']`` records the processing steps before
    detection (absent on older peak files).
    Calibrated coordinates are y-up/x-right about the *geometric* detector
    midpoint; choosing an off-center search origin does not shift this frame.

    The result owns its arrays and remains usable after source closure. It is
    a peak collection, not a RealSpace image; peak_counts is a scan-shaped array
    suitable for plotting. Its size grows with the number of scan positions and
    peaks, independently of the temporary-workspace budget. For larger results,
    supply destination to DiffractionSource.get_peaks instead.
    """

    coords: np.ndarray
    scores: np.ndarray
    synthetic_mask: np.ndarray
    orbit_ids: np.ndarray
    processed_mask: np.ndarray
    metadata: dict
    intensities: np.ndarray | None = None

    @property
    def scan_shape(self):
        """Original leading scan-axis shape, without inventing a 2D layout."""
        return self.coords.shape

    @property
    def peak_counts(self):
        """Scan-shaped counts of all returned peaks, including repaired rows."""
        return np.array([len(a) for a in self.coords.flat], dtype=np.int64).reshape(self.scan_shape)

    @property
    def observed_peak_counts(self):
        """Scan-shaped counts excluding symmetry-generated peaks."""
        return np.array([np.count_nonzero(~a) for a in self.synthetic_mask.flat],
                        dtype=np.int64).reshape(self.scan_shape)

    def diagnostics(self):
        """Return :class:`PeakDiagnostics` using measured rows, not repairs.

        Use ``maps['observed_counts']`` or ``maps.observed_counts``.
        Counts and raw intensity sums are zero for an evaluated pattern
        without peaks and NaN for a skipped position. Raw window sums
        may include background and overlapping windows; this is not a Bragg
        fraction. Detector errors raise during extraction, not as empty data.
        """
        rows = ((i, self.scores.flat[i], self.synthetic_mask.flat[i],
                 self.intensities.flat[i] if self.intensities is not None else None)
                for i in np.flatnonzero(self.processed_mask))
        return PeakDiagnostics._summarize(
            self.processed_mask, self.intensities is not None, rows, self.metadata,
        )

    def plot_diagnostics(self, *, axis_units='auto', figsize=(13, 7.5), show=True):
        """Plot counts, raw intensity, scores, repair fraction and scan coverage.

        Scans use calibrated real axes if available; stacks use pattern indices.
        See :meth:`diagnostics` for definitions. Returns (fig, axes).
        """
        return self.diagnostics().show(axis_units=axis_units, figsize=figsize, show=show)

    def plot_examples(self, n=9, *, data=None, indices=None, axis_units='auto',
                      cmap='gray', power=1, vmin=None, vmax=None, figsize=None, show=True):
        """Plot detector coordinates for up to ``n`` spatially distributed processed positions.

        Observations are open circles and symmetry repairs are crosses.
        Optionally supply the corresponding HyperData, open DiffractionSource
        or array as ``data`` to overlay those spots on the original patterns.
        No detector pixels are stored in the result. Match the original
        acquisition and processing geometry; shape alone cannot identify it.
        The positive display ``power`` is applied after normalization using
        raw ``vmin`` / ``vmax`` limits, by default per pattern. It does
        not alter the detector, scores or integrated intensities.
        Explicit ``indices`` (a list of (Ry, Rx) pairs or stack indices)
        override ``n`` and can include skipped positions. Coordinates use a
        centered Ky-up, Kx-right frame as in ReciprocalSpace.show. Returns
        (fig, axes), always with a two-dimensional axes array.
        """
        from fourdenoise_diagnostics import _plot_peak_examples

        return _plot_peak_examples(self, n=n, data=data, indices=indices, axis_units=axis_units,
                                   cmap=cmap, power=power, vmin=vmin, vmax=vmax, figsize=figsize, show=show)

    def copy(self):
        """Return independent numerical arrays, ragged entries and metadata."""
        return deepcopy(self)

    @classmethod
    def load(cls, filename, *, max_memory_mb=None):
        """Explicitly load a saved peak collection, not the diffraction pixels.

        File mode stores append-only numeric tables and per-scan starts/counts,
        not pickle or HDF5 variable-length object arrays. This loader validates
        schema, table lengths, ranges and scan indexing before exposing entries.
        max_memory_mb optionally caps stored numeric arrays and object pointer
        tables before reading them. Metadata, Python/NumPy object headers and
        allocator/library overhead are excluded; this is not a RAM guarantee.
        This materializes the entire collection. For summary maps alone use
        :meth:`PeakDiagnostics.load`; for individual entries, read /starts,
        /counts and the corresponding /coords/... slices with h5py.
        """
        with h5py.File(filename, 'r') as file:
            scan_shape, names, total = _peak_file_schema(file)
            has_intensities = 'intensities' in names
            numeric_bytes = sum(file[name].size * file[name].dtype.itemsize for name in names)
            numeric_bytes += prod(scan_shape) * np.dtype(object).itemsize * (4 + has_intensities)
            if max_memory_mb is not None:
                try:
                    limit = _working_memory_bytes(max_memory_mb)
                except ValueError as exc:
                    raise ValueError(str(exc).replace('working_memory_mb', 'max_memory_mb')) from exc
                if numeric_bytes > limit:
                    raise MemoryError('Peak collection exceeds max_memory_mb; read selected numeric slices with h5py.')
            starts, counts, mask, _ = _peak_file_index(file, total)
            metadata = _peak_file_metadata(file, scan_shape)
            columns = _PEAK_FIELDS + (('intensities',) if has_intensities else ())
            arrays = {name: file[name][()] for name in columns}
            if not np.all(np.isfinite(arrays['coords'])):
                raise ValueError('Peak file coordinates must be finite.')
        ragged = {name: np.empty(scan_shape, dtype=object) for name in columns}
        for index in np.ndindex(scan_shape):
            start, count = int(starts[index]), int(counts[index])
            for name in ragged:
                ragged[name][index] = arrays[name][start:start + count]
        return cls(**ragged, processed_mask=mask, metadata=metadata)


def _peak_source_plan(shape, dtype, options, working_memory_mb, chunk_shape, *, writing=False):
    """Reserve conservative one-pattern FFT/candidate workspace and raw buffers.

    Estimates include template construction, padded FFT arrays, full detector
    masks, candidate/provenance arrays, integration work and symmetry matching.
    Existing caches, metadata and retained output are outside this estimate.
    """
    budget = _working_memory_bytes(working_memory_mb)
    radius = options['radius'] + options['trench_width']
    if not np.isfinite(radius):
        raise ValueError('radius + trench_width must be finite.')
    side = 2 * int(np.ceil(radius)) + 1
    pixels = prod(shape[-2:])
    fft_pixels = prod(next_fast_len(int(n) + side - 1) for n in shape[-2:])
    symmetry = options['n_fold'] or 1
    symmetry_bytes = 512 * pixels * symmetry + 64 * symmetry ** 2 if (options['sym_mode'] != 'none' or options['reorder']) else 0
    fixed = 512 * pixels + 256 * fft_pixels + 64 * side ** 2 + symmetry_bytes
    per_pattern = 2 * pixels * np.dtype(dtype).itemsize
    if budget < fixed + per_pattern:
        raise ValueError(f'working_memory_mb is too small for peak detection; need at least {fixed + per_pattern} bytes.')
    # Finish one rectangular scan block at a time. Reserve a bounded
    # buffer for table rows in addition to the current pattern's fit.
    buffered_rows = 0
    if writing:
        per_pattern += 17  # int64 starts/counts and Boolean selection
        if budget < fixed + per_pattern:
            raise ValueError('working_memory_mb is too small for the peak table index.')
        buffered_rows = min(4096, (budget - fixed - per_pattern) // 128)
        fixed += 48 * buffered_rows
    max_patterns = min(prod(shape[:-2]), (budget - fixed) // per_pattern)
    if writing:
        max_patterns = min(256, max_patterns)
    if chunk_shape is not None:
        if isinstance(chunk_shape, (bool, np.bool_)) or not isinstance(chunk_shape, Integral) or chunk_shape < 1:
            raise ValueError('chunk_size must be a positive integer or None.')
        max_patterns = min(max_patterns, int(chunk_shape))
    return {'max_patterns': max_patterns, 'fixed_bytes': fixed, 'pattern_bytes': per_pattern,
            'buffered_rows': buffered_rows,
            'estimated_peak_bytes': fixed + max_patterns * per_pattern}


def _empty_peak_entry(calibrated, with_intensities):
    entry = dict(coords=np.empty((0, 2), dtype=float if calibrated else np.int64),
                 scores=np.empty(0, dtype=float), synthetic_mask=np.empty(0, dtype=bool),
                 orbit_ids=np.empty(0, dtype=np.int64))
    if with_intensities:
        entry['intensities'] = np.empty(0, dtype=float)
    return entry


def _create_peak_tables(file, scan_shape, metadata, with_intensities):
    file.attrs['fourdenoise_format'] = _PEAK_SCAN_HDF5_FORMAT
    file.attrs['format_version'] = _PEAK_SCAN_VERSION
    file.attrs['scan_shape'] = scan_shape
    file.attrs['has_intensities'] = with_intensities
    options = {'compression': 'gzip', 'compression_opts': 4}
    for name, dtype in (('starts', np.int64), ('counts', np.int64), ('processed_mask', bool)):
        file.create_dataset(name, shape=scan_shape, dtype=dtype, chunks=True, **options)
    fields = dict(coords=np.float64 if metadata['coordinate_unit_mode'] == 'calibrated' else np.int64,
                  scores=np.float64, synthetic_mask=bool, orbit_ids=np.int64)
    if with_intensities:
        fields['intensities'] = np.float64
    for name, dtype in fields.items():
        extra = (2,) if name == 'coords' else ()
        file.create_dataset(name, shape=(0,) + extra, maxshape=(None,) + extra,
                            chunks=(4096,) + extra, dtype=dtype, **options)
    stored = dict(metadata, source_history=_encode_history(metadata['source_history']))
    _write_hdf5_value(file, 'metadata', stored, compression='gzip', compression_opts=4)


class _PeakTableWriter:
    """Append numeric peaks without reopening or resizing datasets for every DP."""

    def __init__(self, file, capacity):
        self.capacity = capacity
        self.size = self.written = 0
        self.columns = {k: file[k] for k in (*_PEAK_FIELDS, 'intensities') if k in file}
        self.buffer = {k: np.empty((capacity,) + d.shape[1:], d.dtype)
                       for k, d in self.columns.items()}
        self.index = {k: file[k] for k in ('starts', 'counts', 'processed_mask')}

    def _write(self, entry, count):
        end = self.written + count
        for name, column in self.columns.items():
            column.resize(end, axis=0)
            column[self.written:end] = entry[name][:count]
        self.written = end

    def flush(self):
        if self.size:
            self._write(self.buffer, self.size)
            self.size = 0

    def append(self, entry):
        count = len(entry['coords'])
        start = self.written + self.size
        if count:
            if self.size + count > self.capacity:
                self.flush()
            if count > self.capacity:
                # One dense pattern can exceed the optional batch buffer.
                self._write(entry, count)
            else:
                for name, column in self.buffer.items():
                    column[self.size:self.size + count] = entry[name]
                self.size += count
        return start, count

    def index_block(self, slices, starts, counts, mask):
        self.index['starts'][slices] = starts
        self.index['counts'][slices] = counts
        self.index['processed_mask'][slices] = True if mask is None else mask


def _peak_scan_options(detector, center, options):
    """Validate the cached template and region even on an entirely masked scan."""
    center = detector._peak_search_center(center)
    kernel = detector._peak_template(options['radius'], options['trench_width'],
                                     options['kernel_amp'], options['trench_amp'])
    detector._peak_search_geometry(detector.shape, center, options['r_range'], kernel.shape[0] // 2)
    return dict(options, center=center)


def _detect_scan_peaks(detector, options, pattern, index):
    """Preserve the exception type and identify the failing scan position."""
    try:
        return detector.get_peaks(**options, _array=pattern)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise type(exc)(f'Peak detection failed at scan index {index}: {exc}') from exc


def _peak_scan_metadata(shape, dtype, source_metadata, options, center, intensity_radius, mode, units,
                        *, history, filename=None, backend='memory', dataset=None):
    return dict(scan_shape=tuple(shape[:-2]), pattern_shape=tuple(shape[-2:]),
                source_dtype=str(dtype), source_filename=filename,
                source_backend=backend, source_dataset=dataset,
                coordinate_order=('y', 'x'), detector_axes=('Ky', 'Kx'), coordinate_unit_mode=mode,
                coordinate_units=units if mode == 'calibrated' else 'pixels',
                coordinate_reference=('geometric midpoint, y-up/x-right' if mode == 'calibrated'
                                      else 'array pixels, y-down/x-right'),
                search_center_pixels=center, detector_options=options,
                intensity_radius_pixels=intensity_radius,
                intensity_policy='raw float64 circular-window sums; synthetic entries NaN',
                source_metadata=source_metadata, source_history=history)


def _new_peak_scan(metadata):
    shape = metadata['scan_shape']
    fields = _PEAK_FIELDS + (('intensities',) if metadata['intensity_radius_pixels'] is not None else ())
    return PeakScanResult(**{name: np.empty(shape, dtype=object) for name in fields},
                          processed_mask=np.zeros(shape, dtype=bool), metadata=metadata)


def _peak_entry(detected, pattern, detector, scale, intensity_radius):
    """Use exactly the same coordinate frame and measured rows for RAM and files."""
    pixels = detected.coords
    coords = pixels
    if scale is not None:
        coords = np.column_stack((((pattern.shape[0] - 1) / 2 - pixels[:, 0]) * scale,
                                  (pixels[:, 1] - (pattern.shape[1] - 1) / 2) * scale))
    entry = dict(coords=coords, scores=detected.scores, synthetic_mask=detected.synthetic_mask,
                 orbit_ids=detected.orbit_ids)
    if intensity_radius is not None:
        intensities = np.full(len(pixels), np.nan)
        observed = ~detected.synthetic_mask
        if np.any(observed):
            intensities[observed] = detector.get_intensities(
                intensity_radius, centers=pixels[observed], _array=np.asarray(pattern, dtype=np.float64),
            )
        entry['intensities'] = intensities
    return entry


def _get_source_peaks(source, options, *, center=None, real_mask=None,
                      intensity_radius=None, coords_units='pixels', working_memory_mb=None,
                      chunk_size=None, destination=None, overwrite=False, atomic=True, progress=True):
    """Read bounded row-major scan blocks and reuse one ReciprocalSpace detector."""
    source._require_open()
    if source.dtype.kind not in 'biuf':
        raise TypeError('get_peaks requires real-valued diffraction intensities.')
    if source._metadata.get('polar_metadata') is not None or source._metadata.get('cepstral_metadata') is not None:
        raise ValueError('Streamed get_peaks requires Cartesian diffraction intensities.')
    for name, value in (('progress', progress), ('overwrite', overwrite), ('atomic', atomic)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be a boolean.')
    if destination is None and (overwrite or not atomic):
        raise ValueError('overwrite/atomic file controls require destination.')
    if intensity_radius is not None:
        intensity_radius = _finite_peak_scalar(intensity_radius, 'intensity_radius', positive=True)
    scan_shape = source.scan_shape
    if real_mask is not None:
        if source.ndim != 4:
            raise ValueError('real_mask is only supported for 4D scans.')
        real_mask = np.asarray(real_mask)
        if real_mask.shape != scan_shape or real_mask.dtype.kind != 'b':
            raise ValueError(f'real_mask must be Boolean with shape {scan_shape}.')
    units, scale, mode = _resolve_unit_mode(coords_units, source.reciprocal_units,
                                            source.reciprocal_conv_factor, label='coords_units')
    plan = _peak_source_plan(source.shape, source.dtype, options,
                             source._reader_working_memory(working_memory_mb), chunk_size,
                             writing=destination is not None)
    # A zero-stride placeholder supplies shape/calibration but allocates one scalar.
    detector = source._reciprocal_type(
        np.broadcast_to(np.zeros((), dtype=source.dtype), source.pattern_shape),
        units=source.reciprocal_units, conv_factor=source.reciprocal_conv_factor,
        center_beam_metadata=source._metadata.get('center_beam_metadata'),
    )
    options = _peak_scan_options(detector, center, dict(options, return_details=True))
    metadata = _peak_scan_metadata(
        source.shape, source.dtype, source.metadata, options, options['center'], intensity_radius, mode, units,
        history=source.history(), filename=source.filename, backend=source.backend, dataset=source.dataset_path,
    )
    result = None
    file = temporary = None
    if destination is None:
        result = _new_peak_scan(metadata)
    else:
        path = Path(destination).expanduser()
        if not path.suffix:
            path = path.with_suffix('.peaks.h5')
        path = _stream_destination(source.filename, path, overwrite=overwrite,
                                   atomic=atomic, progress=progress, compression='gzip')
        if path.suffix.lower() not in ('.h5', '.hdf5', '.hdf'):
            raise ValueError('Peak collections must use .h5/.hdf5/.hdf, not .4denoise.')
    try:
        if destination is not None:
            if atomic:
                descriptor, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
                os.close(descriptor)
                temporary = Path(name)
            # The writer advances monotonically. Two 4096-by-2 coordinate
            # chunks suffice; avoid a multi-MiB default cache per open column.
            file = h5py.File(temporary or path, 'w' if atomic or overwrite else 'x',
                             rdcc_nbytes=128 * 1024, rdcc_nslots=127)
            _create_peak_tables(file, scan_shape, metadata, intensity_radius is not None)
            writer = _PeakTableWriter(file, plan['buffered_rows'])
        slices = _scan_block_slices(source.shape, plan['max_patterns'],
                                    fast_axis=_fast_scan_axis(source._dataset))
        with tqdm(total=prod(scan_shape), desc='Detecting peaks', disable=not progress) as bar:
            for scan_slices in slices:
                source._require_open()
                local_mask = None if real_mask is None else real_mask[scan_slices]
                block = None
                if local_mask is None or np.any(local_mask):
                    block = np.array(source._dataset[scan_slices + (slice(None), slice(None))], copy=True)
                local_shape = tuple(s.stop - s.start for s in scan_slices)
                if file is not None:
                    starts = np.empty(local_shape, dtype=np.int64)
                    counts = np.empty(local_shape, dtype=np.int64)
                for local_index in np.ndindex(local_shape):
                    index = tuple(s.start + i for s, i in zip(scan_slices, local_index))
                    processed = local_mask is None or bool(local_mask[local_index])
                    if processed:
                        dp = block[local_index]
                        detected = _detect_scan_peaks(detector, options, dp, index)
                        entry = _peak_entry(detected, dp, detector, scale, intensity_radius)
                        del dp, detected
                    else:
                        entry = _empty_peak_entry(mode == 'calibrated', intensity_radius is not None)
                    if file is not None:
                        starts[local_index], counts[local_index] = writer.append(entry)
                    else:
                        for name, values in entry.items():
                            getattr(result, name)[index] = values
                        result.processed_mask[index] = processed
                    del entry
                    bar.update(1)
                if file is not None:
                    writer.index_block(scan_slices, starts, counts, local_mask)
                    del starts, counts
                del block
        if file is not None:
            writer.flush()
            file.close()
            file = None
            if atomic:
                if overwrite:
                    os.replace(temporary, path)
                else:
                    os.link(temporary, path)
            return str(path)
        return result
    finally:
        if file is not None:
            file.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
