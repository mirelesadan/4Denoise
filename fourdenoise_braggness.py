"""Pattern-local Bragg contrast for arrays and basic-slice disk sources."""
from math import prod
from numbers import Integral

import numpy as np
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from fourdenoise_geometry import _beam_center_pixels, _cartesian_annulus, _pixel_pair
from fourdenoise_reductions import _fast_scan_axis, _scan_block_slices, _working_memory_bytes


def _braggness_pattern(pattern, annulus_mask, sigma, top_pixels, denominator_floor):
    """Evaluate one pattern or a small batch, filtering only (Ky, Kx)."""
    dtype = np.float32 if pattern.dtype.kind == 'f' and pattern.dtype.itemsize <= 4 else np.float64
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        work = np.asarray(pattern, dtype=dtype, order='C')
        residual = gaussian_filter(work, sigma=sigma, axes=(-2, -1), mode='reflect', truncate=4.0)
        np.subtract(work, residual, out=residual)
        np.maximum(residual, 0, out=residual)
        if not np.isfinite(residual).all():
            raise FloatingPointError('Gaussian residual is not finite.')
        # Keep the peak-ranking axis contiguous so partition works in place.
        selected = np.ascontiguousarray(residual[..., annulus_mask])
        selected.partition(-top_pixels, axis=-1)
        numerator = selected[..., -top_pixels:].sum(axis=-1, dtype=np.float64)
        total = work[..., annulus_mask].sum(axis=-1, dtype=np.float64)
        score = (numerator / np.maximum(total, denominator_floor)).astype(np.float32)
    if not (np.isfinite(total).all() and np.isfinite(numerator).all() and np.isfinite(score).all()):
        raise FloatingPointError('Braggness is not representable as a finite float32 score.')
    return score


def _selected_blocks(shape, limit, mask, fast_axis=-1):
    """Use contiguous scan runs for sparse masks, including a single scalar scan."""
    if not shape[:-2]:
        if mask is None or mask[()]:
            yield ()
        return
    if not prod(shape[:-2]):
        return
    for block in _scan_block_slices(shape, limit, fast_axis=fast_axis):
        if mask is None or mask[block].all():
            yield block
        elif mask[block].any():
            # No advanced HDF5 indexing or full-scan gather. Excluded patterns
            # are never requested, even within a partially occupied block.
            slow = 1 - (fast_axis % 2)
            for row in range(block[slow].start, block[slow].stop) if len(block) == 2 else (None,):
                selection = list(block)
                if row is not None:
                    selection[slow] = slice(row, row + 1)
                line = mask[tuple(selection)].reshape(-1)
                changes = np.flatnonzero(np.diff(line, prepend=False, append=False))
                for start, stop in changes.reshape(-1, 2):
                    origin = block[fast_axis].start
                    selection[fast_axis] = slice(origin + int(start), origin + int(stop))
                    yield tuple(selection)


def _positive_scalar(value, name):
    scalar = np.asarray(value)
    if scalar.ndim or scalar.dtype.kind not in 'iuf' or not np.isfinite(scalar) or scalar <= 0:
        raise ValueError(f'{name} must be a positive finite scalar.')
    return float(scalar)


def _get_braggness(source, geometry, result_type, annulus, *, center, sigma,
                   top_pixels, denominator_floor, scan_mask, nonfinite, progress,
                   include_outer, working_memory_mb):
    """Compute one compact result using the same numerical path for all backends."""
    shape = tuple(source.shape)
    scan_shape, pattern_shape = shape[:-2], shape[-2:]
    dtype = np.dtype(source.dtype)
    if len(shape) not in (2, 3, 4):
        raise ValueError('get_braggness requires 2D, 3D, or 4D diffraction data.')
    if geometry.get('polar_metadata') is not None or geometry.get('cepstral_metadata') is not None:
        raise ValueError('get_braggness requires Cartesian detector pixels, not polar or cepstral data.')
    if dtype.kind not in 'iuf':
        raise TypeError('get_braggness requires real numeric data; complex, boolean and object inputs are unsupported.')
    if not isinstance(nonfinite, str) or nonfinite not in ('raise', 'omit'):
        raise ValueError("nonfinite must be 'raise' or 'omit'.")
    if not isinstance(progress, (bool, np.bool_)):
        raise TypeError('progress must be boolean.')
    if isinstance(top_pixels, (bool, np.bool_)) or not isinstance(top_pixels, Integral) or top_pixels <= 0:
        raise ValueError('top_pixels must be a positive integer.')
    top_pixels = int(top_pixels)
    sigma = _positive_scalar(sigma, 'sigma')
    denominator_floor = _positive_scalar(denominator_floor, 'denominator_floor')
    center, key = _beam_center_pixels(pattern_shape, geometry.get('center_beam_metadata'),
                                      geometry.get('reciprocal_conv_factor'), center=center)
    center_source = {'explicit': 'explicit', 'image midpoint': 'image_center'}.get(
        key, f'center_beam_metadata.{key}',
    )
    annulus = _pixel_pair(annulus, 'annulus')
    if scan_mask is not None:
        scan_mask = np.asarray(scan_mask)
        if scan_mask.dtype.kind != 'b' or scan_mask.shape != scan_shape:
            raise ValueError(f'scan_mask must be boolean with shape {scan_shape}.')
    # Reserve the first pattern's Gaussian and selection buffers plus two
    # reads. Grow the batch only while the full per-pattern workspace fits.
    budget = _working_memory_bytes(working_memory_mb)
    pixels = prod(pattern_shape)
    per_pattern = max(1, pixels * (48 + 2 * dtype.itemsize))
    kernel_bytes = 64 * (8 * sigma + 1)
    if kernel_bytes + per_pattern > budget:
        raise ValueError('working_memory_mb is too small for one pattern and Braggness workspace.')
    limit = min(24, int((budget - kernel_bytes) // per_pattern))
    annulus_mask = _cartesian_annulus(pattern_shape, center, annulus, include_outer)
    pixel_count = int(np.count_nonzero(annulus_mask))
    if top_pixels > pixel_count:
        raise ValueError(f'top_pixels={top_pixels} exceeds the annulus pixel count ({pixel_count}).')
    score = np.full(scan_shape, np.nan, dtype=np.float32)
    valid_mask = np.zeros(scan_shape, dtype=bool)
    skipped = 0 if scan_mask is None else int(score.size - np.count_nonzero(scan_mask))
    nonfinite_count = numerical_failures = 0
    with tqdm(total=score.size - skipped, desc='Braggness', disable=not progress) as bar:
        for slices in _selected_blocks(shape, limit, scan_mask, _fast_scan_axis(source)):
            block = source[slices + (slice(None), slice(None))]
            # Fast path for the usual finite block. Retry a bad block per
            # pattern so a single invalid value never drops neighboring fits.
            if dtype.kind != 'f' or np.isfinite(block).all():
                try:
                    score[slices] = _braggness_pattern(
                        block, annulus_mask, sigma, top_pixels, denominator_floor,
                    )
                except FloatingPointError:
                    pass
                else:
                    valid_mask[slices] = True
                    bar.update(prod(block.shape[:-2]))
                    del block
                    continue
            for local in np.ndindex(block.shape[:-2]):
                index = tuple(s.start + i for s, i in zip(slices, local))
                if not np.isfinite(block[local]).all():
                    nonfinite_count += 1
                    if nonfinite == 'raise':
                        raise ValueError(f'Nonfinite diffraction values at scan index {index}.')
                    continue
                try:
                    score[index] = _braggness_pattern(
                        block[local], annulus_mask, sigma, top_pixels, denominator_floor,
                    )
                except FloatingPointError as exc:
                    numerical_failures += 1
                    if nonfinite == 'raise':
                        raise ValueError(f'Braggness calculation failed at scan index {index}: {exc}') from exc
                    continue
                valid_mask[index] = True
            bar.update(prod(block.shape[:-2]))
            del block
    metadata = {
        'definition': 'positive_gaussian_residual_top_pixels_over_annulus_intensity',
        'input_shape': list(shape), 'scan_shape': list(scan_shape),
        'pattern_shape': list(pattern_shape), 'coordinate_order': 'Ky,Kx',
        'units': 'pixels', 'center': list(center), 'center_source': center_source,
        'annulus': list(annulus),
        'annulus_bounds': 'inner <= r <= outer' if include_outer else 'inner <= r < outer',
        'sigma': sigma, 'gaussian_mode': 'reflect', 'gaussian_truncate': 4.0,
        'top_pixels': top_pixels, 'annulus_pixel_count': pixel_count,
        'denominator_floor': denominator_floor, 'nonfinite': nonfinite,
        'input_dtype': str(dtype),
        'calculation_dtype': 'float32' if dtype.kind == 'f' and dtype.itemsize <= 4 else 'float64',
        'accumulation_dtype': 'float64', 'output_dtype': 'float32',
        'scan_mask_applied': scan_mask is not None,
        'total_patterns': int(score.size), 'evaluated_patterns': int(np.count_nonzero(valid_mask)),
        'skipped_patterns': skipped, 'nonfinite_patterns': nonfinite_count,
        'numerical_failures': numerical_failures,
    }
    return result_type(
        score, valid_mask, metadata, real_units=geometry.get('real_units'),
        real_conv_factor=geometry.get('real_conv_factor'),
        real_origin=geometry.get('real_origin', (0.0, 0.0)),
    )
