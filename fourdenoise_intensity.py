"""Intensity-only operations shared by eager arrays and streamed scan blocks."""

from dataclasses import dataclass

import numpy as np


def _clip_mask(shape, mask):
    """Return a broadcast view; resolve scan vs. detector masks before tiling."""
    mask = np.asarray(getattr(mask, 'array', mask))
    if mask.dtype.kind != 'b':
        raise TypeError('mask must contain Boolean values.')
    if len(shape) >= 3 and mask.shape == shape[:-2]:
        if mask.shape == shape[-2:]:
            raise ValueError(
                f'mask shape {mask.shape} matches both the leading and reciprocal '
                'dimensions. Use mask[..., None, None] for scan positions or '
                'mask[None, None, ...] for detector pixels in 4D data.'
            )
        mask = mask[..., None, None]
    try:
        return np.broadcast_to(mask, shape)
    except ValueError as exc:
        raise ValueError(
            f'mask with shape {mask.shape} cannot be applied to data with shape '
            f'{shape}. Provide a scan, detector or broadcastable Boolean mask.'
        ) from exc


def _fill_dtype(dtype, value):
    """Keep representable fills in the detector dtype; never round 64-bit counts."""
    dtype = np.dtype(dtype)
    scalar = np.asarray(value)
    if scalar.ndim or scalar.dtype.kind not in 'biufc':
        raise ValueError('fill_value must be a numeric scalar.')
    fill_dtype = scalar.dtype
    if dtype.kind in 'biu' and (scalar.dtype.kind in 'biu'
                               or scalar.dtype.kind == 'f' and float(value).is_integer()):
        low, high = (0, 1) if dtype.kind == 'b' else (np.iinfo(dtype).min, np.iinfo(dtype).max)
        if low <= int(value) <= high:
            return dtype
        minimum = np.min_scalar_type(int(value))
        if minimum.kind in 'iu':
            fill_dtype = minimum
    if dtype.kind in 'fc' and np.can_cast(np.min_scalar_type(value), dtype, casting='safe'):
        return dtype
    result = np.result_type(dtype, fill_dtype)
    if dtype.kind in 'iu' and dtype.itemsize >= 8 and result.kind not in 'iu':
        raise ValueError('fill_value cannot be combined losslessly with 64-bit integer counts. '
                         'Choose an in-range integer or explicitly convert the data to float.')
    return result


def _validate_intensity(array, method, operation):
    if method not in ('global', 'local'):
        raise ValueError("method must be 'global' or 'local'.")
    if not array.size or array.dtype.kind not in 'biuf':
        raise ValueError(f'{operation} requires a nonempty, real-valued numeric array.')
    if array.dtype.kind == 'f' and not np.isfinite(array).all():
        raise ValueError(f'{operation} requires finite input values.')
    if method == 'local' and array.ndim < 2:
        raise ValueError('Local normalization requires at least 2 dimensions.')


def _safe_exponent(low, high):
    """Use exact powers of two for finite float64 ranges near either limit.

    Zero-only blocks get the lowest exponent so they cannot suppress a
    later, very small signal when combining moments. Normal data needs no
    extra multiplication or division.
    """
    if low.dtype.kind != 'f' or low.dtype.itemsize < 8:
        return None
    magnitude = np.maximum(np.abs(low), np.abs(high))
    power = np.frexp(magnitude)[1]
    power = np.where(magnitude == 0, np.finfo(low.dtype).minexp - np.finfo(low.dtype).nmant,
                     np.where(np.abs(power) > 450, power, 0))
    return power if np.any(power) else None


def _scaled(values, exponent):
    if exponent is None:
        return values
    # Terms far below the largest value may be unrepresentable in that scale.
    with np.errstate(under='ignore'):
        return np.ldexp(values, -exponent)


def _differences(array, origin, exponent=None):
    """Subtract a shared origin before averaging, even for high counter offsets."""
    dtype = np.result_type(array.dtype, np.float64)
    if array.dtype.kind in 'iu' and array.dtype.itemsize == 8:
        # Subtract in the unsigned ring in the direction that cannot underflow.
        positive = array >= origin
        high = np.maximum(array, origin).astype(np.uint64, copy=False)
        low = np.minimum(array, origin).astype(np.uint64, copy=False)
        delta = (high - low).astype(dtype)
        np.negative(delta, out=delta, where=~positive)
        return delta
    return np.subtract(_scaled(array, exponent), _scaled(origin, exponent), dtype=dtype)


@dataclass
class _IntensityStats:
    """Min/max or shifted mean/population std, including the first pixel."""

    origin: np.ndarray
    offset: np.ndarray | None
    scale: np.ndarray
    count: int
    exponent: np.ndarray | None = None

    def combine(self, other, operation):
        """Pool populations, not per-block standard deviations or extrema."""
        if operation == 'normalize':
            self.origin = np.minimum(self.origin, other.origin)
            self.scale = np.maximum(self.scale, other.scale)
        else:
            if self.exponent is not None or other.exponent is not None:
                # Blocks share a raw origin, but extreme blocks can be stored
                # in different powers of two. Convert before combining.
                left = 0 if self.exponent is None else self.exponent
                right = 0 if other.exponent is None else other.exponent
                power = np.maximum(left, right)
                for stats, old in ((self, left), (other, right)):
                    stats.offset = _scaled(stats.offset, power - old)
                    stats.scale = _scaled(stats.scale, power - old)
                self.exponent = power
            a = self.count / (self.count + other.count)
            b = other.count / (self.count + other.count)
            delta = other.offset - self.offset
            within = np.hypot(np.sqrt(a) * self.scale, np.sqrt(b) * other.scale)
            self.scale = np.hypot(within, np.sqrt(a * b) * delta)
            self.offset = self.offset + b * delta
        self.count += other.count


def _intensity_stats(array, method, operation, *, origin=None, return_centered=False):
    """Use one common shift across all streamed blocks, or one per pattern."""
    _validate_intensity(array, method, operation)
    axes = (-2, -1) if method == 'local' else None
    if operation == 'normalize':
        minimum = array.min(axis=axes, keepdims=True)
        maximum = array.max(axis=axes, keepdims=True)
        # Preserve exact integer extrema across the first pass of a stream.
        return _IntensityStats(minimum, None, maximum, array.size)
    if origin is None:
        origin = array[..., :1, :1].copy() if axes else np.asarray(array.flat[0])
    exponent = None
    if array.dtype.kind == 'f' and array.dtype.itemsize >= 8:
        low = np.minimum(array.min(axis=axes, keepdims=True), origin)
        high = np.maximum(array.max(axis=axes, keepdims=True), origin)
        exponent = _safe_exponent(low, high)
    values = _differences(array, origin, exponent)
    mean = values.mean(axis=axes, keepdims=True)
    # A block that differs from the origin can be constant without having
    # an exactly representable mean. Use its own value in that case.
    if axes is None:
        first = values.flat[0]
        if np.all(values == first):
            mean.fill(first)
    values -= mean
    if array.dtype.kind != 'f' or array.dtype.itemsize <= 4:
        # The squared range of every float32 or integer fits in float64.
        # Avoid allocating a second full-sized buffer for a variance pass.
        if axes is None:
            flat = values.reshape(-1)
            variance = np.einsum('i,i->', flat, flat) / values.size
        else:
            squared = np.einsum('...ij,...ij->...', values, values)
            variance = squared[..., None, None] / (values.shape[-2] * values.shape[-1])
        std = np.sqrt(variance)
    else:
        max_abs = np.abs(values).max(axis=axes, keepdims=True)
        scaled = np.divide(values, max_abs, where=max_abs != 0, out=np.zeros_like(values))
        np.square(scaled, out=scaled)
        std = max_abs * np.sqrt(scaled.mean(axis=axes, keepdims=True))
    stats = _IntensityStats(origin, mean, std, array.size, exponent)
    return (stats, values) if return_centered else stats


def _rescale_intensity(array, method, operation, stats=None):
    """Apply local or global statistics, returning exact zeros for constants."""
    dtype = np.result_type(array.dtype, np.float32)
    if operation == 'normalize':
        _validate_intensity(array, method, operation)
        if stats is None:
            axes = (-2, -1) if method == 'local' else None
            low = array.min(axis=axes, keepdims=True)
            high = array.max(axis=axes, keepdims=True)
        else:
            low, high = stats.origin, stats.scale
        # Small integer detector counts subtract exactly in float32.
        if array.dtype.kind in 'biu' and array.dtype.itemsize <= 2:
            values = np.subtract(array, low, dtype=dtype)
            denominator = np.subtract(high, low, dtype=dtype)
        else:
            exponent = _safe_exponent(low, high)
            values = _differences(array, low, exponent)
            denominator = _differences(high, low, exponent)
        np.divide(values, denominator, out=values, where=denominator != 0)
        return values.astype(dtype, copy=False)
    if stats is None:
        stats, values = _intensity_stats(array, method, operation, return_centered=True)
    else:
        _validate_intensity(array, method, operation)
        values = _differences(array, stats.origin, stats.exponent)
        values -= stats.offset
    denominator = stats.scale
    # The numerator of a constant pattern is already exactly zero.
    if np.all(denominator != 0):
        return np.divide(values, denominator, out=np.empty(array.shape, dtype=dtype))
    return np.divide(values, denominator, out=np.zeros(array.shape, dtype=dtype),
                     where=denominator != 0)
