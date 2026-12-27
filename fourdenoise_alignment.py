"""Scan-wide beam alignment shared by in-memory and disk-backed scans.

Coordinates are always (Ky, Kx). Only the final warp converts to (x, y).
Separate measuring, planning a single common crop, and shifting so a scan
can be processed in smaller blocks without changing the fitted geometry.
"""

from dataclasses import dataclass
from math import prod
from numbers import Integral
import warnings

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import fftconvolve
from skimage import transform
from tqdm import tqdm

from fourdenoise_geometry import _beam_center_pixels, _center_beam_metadata_from_pixels
from fourdenoise_reductions import _get_dp_array, _working_memory_bytes


# Normalized correlations are bounded by one. Treat only FFT-level
# roundoff as a tie, never a physically meaningful score difference.
_SCORE_ATOL = 64 * np.finfo(float).eps


@dataclass(slots=True, repr=False, eq=False)
class AlignmentDiagnostics:
    """Per-pattern beam measurements, in detector pixels ordered (Ky, Kx).

    ``centers_px`` and ``scores`` describe the original fits, including
    suspicious fits. Missing centers and unavailable correlations (COM) are
    NaN. ``displacement_px`` is measured minus reference, *not* the shift
    applied to the image. ``residual_px`` uses the final output coordinate
    system. It is NaN for missing, rejected or unsuccessfully refined fits.

    ``outlier_mask`` flags unusual positions relative to the scan median;
    it is a review aid, not a declaration that the displacement is wrong.
    ``rejected_mask`` identifies measured fits explicitly excluded from
    the crop and alignment. It never includes ``missing_mask``. The
    reference image is the radius-fit input or the mean of measured input
    patterns; the displayed crop is representative, not a fixed ROI.

    For template matching, ``refinement`` is the requested policy and
    ``quadratic_mask`` marks initial measurements actually refined by
    a local quadratic. Other finite measurements use the centroid fallback.
    ``ambiguous_mask`` marks tied maxima spanning more than one 2x2
    neighborhood. ``reference_ambiguous`` is the equivalent warning for
    a fitted radius reference. A tie is not a rejection criterion. The
    masks are None for COM. The correlation score precedes refinement.
    """

    method: str
    template: str | None
    radius_px: float
    reference_center_px: tuple
    target_center_px: tuple
    output_shape: tuple
    reference_image: np.ndarray
    centers_px: np.ndarray
    scores: np.ndarray
    final_centers_px: np.ndarray | None
    missing_mask: np.ndarray
    outlier_mask: np.ndarray
    low_score_mask: np.ndarray
    rejected_mask: np.ndarray
    outlier_limit_px: float | None
    radius_candidates_px: np.ndarray
    radius_scores: np.ndarray
    real_units: str | None
    real_conv_factor: object
    real_origin: tuple
    search_center_px: tuple
    search_radius_px: float | None
    refinement: str | None
    quadratic_mask: np.ndarray | None
    ambiguous_mask: np.ndarray | None
    reference_ambiguous: bool

    @property
    def radius_fit_position(self):
        """Return lower, upper, single, interior or None for a fixed radius."""
        return _radius_position(self.radius_candidates_px, self.radius_px)

    @property
    def search_boundary_mask(self):
        """Disk fits within half a pixel of a nonzero search limit."""
        if self.method == 'com' or not self.search_radius_px:
            return np.zeros(self.missing_mask.shape, dtype=bool)
        return self.magnitude_px >= self.search_radius_px - .5

    @property
    def brightest_pixel_px(self):
        """Maximum of the reference image, a visual cross-check, not a beam identification."""
        return tuple(map(int, np.unravel_index(np.argmax(self.reference_image), self.reference_image.shape)))

    @property
    def reference_at_boundary(self):
        """Whether the fitted reference lies within half a pixel of its search limit."""
        if not self.radius_scores.size or not self.search_radius_px:
            return False
        delta = np.subtract(self.reference_center_px, self.search_center_px)
        return bool(np.linalg.norm(delta) >= self.search_radius_px - .5)

    @property
    def displacement_px(self):
        """Initial (Ky, Kx) offset from the input reference at each position."""
        return self.centers_px - self.reference_center_px

    @property
    def magnitude_px(self):
        """Euclidean length of each measured displacement, including outliers."""
        return np.linalg.norm(self.displacement_px, axis=-1)

    @property
    def residual_px(self):
        """Measured residual after the last pass; None for an unwarped preview."""
        if self.final_centers_px is not None:
            return self.final_centers_px - self.target_center_px
        return None

    @property
    def accepted_mask(self):
        """Initial measurements used for alignment, before refinement."""
        return ~(self.missing_mask | self.rejected_mask)

    @property
    def valid_mask(self):
        """Usable fits: accepted initially and finite after any refinement.

        In a preview this is the initial acceptance mask. On the full
        result use it for downstream analysis requiring a measured center
        on the aligned detector. This is a numerical check only.
        """
        valid = self.accepted_mask
        if self.final_centers_px is not None:
            valid &= np.isfinite(self.final_centers_px).all(axis=-1)
        return valid

    @property
    def retained_fraction(self):
        """Fraction of the original detector area retained by the crop."""
        return prod(self.output_shape) / self.reference_image.size

    def show(self, *, axis_units='auto', cmap='gray', power=1, vmin=None, vmax=None,
             figsize=(13, 8), show=True):
        """Plot shifts, correlation or residual, fit flags and crop; return (fig, axes).

        Two-dimensional maps use real-space calibration when available;
        stacks use the pattern index. The detector inset always uses pixels.
        Only this inset uses ``cmap``, raw limits ``vmin`` and ``vmax``,
        and a positive display ``power`` applied after normalization.
        """
        from fourdenoise_diagnostics import _plot_alignment

        return _plot_alignment(self, axis_units=axis_units, cmap=cmap, power=power,
                               vmin=vmin, vmax=vmax, figsize=figsize, show=show)


@dataclass(slots=True, repr=False, eq=False)
class AlignmentPreview:
    """A deterministic sample of unmodified patterns and their initial fits.

    ``indices`` has shape (samples, scan dimensions); ``patterns`` is a
    separate stack of the sampled input. ``diagnostics`` is indexed by
    sample number, not the full scan. No alignment warp has been performed.
    """

    indices: np.ndarray
    patterns: np.ndarray
    scan_shape: tuple
    diagnostics: AlignmentDiagnostics

    @property
    def radius_px(self):
        """Selected radius in pixels, fitted on the sample or supplied reference."""
        return self.diagnostics.radius_px

    @property
    def output_shape(self):
        """Estimated detector shape, not a guarantee for the full acquisition."""
        return self.diagnostics.output_shape

    @property
    def retained_fraction(self):
        """Estimated retained detector area, between zero and one."""
        return self.diagnostics.retained_fraction

    def show(self, *, n=9, cmap='gray', power=1, vmin=None, vmax=None, zoom=None,
             figsize=None, show=True):
        """Show sampled fits, radius scores and displacement distribution.

        Return (fig, axes). ``n`` limits the number of examples displayed,
        not the number used to estimate the crop. Use ``n=None`` for all.
        ``zoom`` optionally sets a half-width in detector pixels around
        the fitted reference in each example. The reference inset always
        shows the complete input. Orange dashed lines mark the search area;
        a magenta cross marks a reference maximum outside the fitted disk.
        Use a positive ``power`` below one to reveal weak spots. Display
        power is applied after normalization using raw ``vmin`` and ``vmax``
        (default: each panel auto-scales); it never changes fitted values.
        """
        from fourdenoise_diagnostics import _plot_alignment_preview

        return _plot_alignment_preview(
            self, n=n, cmap=cmap, power=power, vmin=vmin, vmax=vmax, zoom=zoom, figsize=figsize, show=show,
        )


def _radius_position(candidates, radius):
    if not len(candidates):
        return None
    low, high = float(np.min(candidates)), float(np.max(candidates))
    if low == high:
        return 'single'
    if radius == low:
        return 'lower'
    if radius == high:
        return 'upper'
    return 'interior'


def _position_outliers(centers, sigma):
    """Robust radial fence, deliberately inactive for fewer than four fits."""
    valid = np.isfinite(centers).all(axis=-1)
    flags = np.zeros(valid.shape, dtype=bool)
    if np.count_nonzero(valid) < 4:
        return flags, None
    points = centers[valid]
    distances = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    median = np.median(distances)
    mad = np.median(np.abs(distances - median))
    # Repeated integer centers often make MAD zero. Do not flag subpixel
    # noise in those scans, even at a small user-specified sigma.
    limit = float(median + max(1.0, sigma * 1.4826 * mad))
    flags[valid] = distances > limit
    return flags, limit


def _number(value, label, *, minimum=None, positive=False):
    raw = np.asarray(value)
    if raw.ndim or raw.dtype.kind not in 'iuf' or not np.isfinite(raw):
        raise ValueError(f'{label} must be a finite number.')
    value = float(raw)
    if positive and value <= 0:
        raise ValueError(f'{label} must be positive.')
    if minimum is not None and value < minimum:
        raise ValueError(f'{label} must be at least {minimum}.')
    return value


def _radii(radius, radius_range, step):
    if radius_range is None:
        span = max(2.0, 0.25 * radius)
        radius_range = (max(1.0, radius - span), radius + span)
    candidates = np.asarray(radius_range, dtype=float).ravel()
    if not candidates.size or not np.isfinite(candidates).all() or np.any(candidates <= 0):
        raise ValueError('radius_range must contain positive finite radii.')
    if candidates.size == 2:
        low, high = sorted(candidates)
        intervals = float(high - low) / step
        if not np.isfinite(intervals) or intervals >= 100_000:
            raise ValueError('radius_step gives too many candidates; narrow radius_range or increase radius_step.')
        return low + step * np.arange(int(np.floor(intervals + 1e-10)) + 1)
    return candidates


def _template_kernel(radius, template, trench_width, kernel_amp, trench_amp, gaussian_sigma):
    sigma = gaussian_sigma if gaussian_sigma is not None else radius / 2
    extent = {'disk': radius, 'negative_trench': radius + trench_width, 'gaussian': 3 * sigma}
    half = max(1, int(np.ceil(extent[template])))
    axis = np.arange(-half, half + 1)
    distance = np.hypot(axis[:, None], axis)
    if template == 'gaussian':
        kernel = np.exp(-0.5 * (distance / sigma) ** 2)
    elif template == 'negative_trench':
        kernel = np.where(distance <= radius, kernel_amp,
                          np.where(distance <= radius + trench_width, trench_amp, 0.0))
    else:
        kernel = (distance <= radius).astype(float)
    kernel -= kernel.mean()
    norm = np.linalg.norm(kernel)
    if norm <= 0:
        raise ValueError('The selected alignment template has zero contrast.')
    return kernel / norm


def _normalized_correlation(region, kernel):
    """Compute normalized correlation after shifting and scaling the ROI.

    Local variance is E[I**2] - E[I]**2. A large constant background can
    hide contrast in roundoff, and flat tails can yield spurious maxima.
    """
    low, high = float(region.min()), float(region.max())
    span = high - low
    if not np.isfinite(span):
        region = region * 0.5
        low, span = low * 0.5, high * 0.5 - low * 0.5
    if span == 0:
        return np.full(region.shape, -np.inf)
    region = (region - low) / span
    corr = fftconvolve(region, kernel[::-1, ::-1], mode='same')
    local_mean = uniform_filter(region, size=kernel.shape, mode='constant')
    variance = uniform_filter(region ** 2, size=kernel.shape, mode='constant')
    variance -= local_mean ** 2
    valid = variance > 64 * np.finfo(float).eps
    corr[~valid] = -np.inf
    np.sqrt(variance * kernel.size, out=variance, where=valid)
    np.divide(corr, variance, out=corr, where=valid)
    return corr


def _quadratic_peak(patch):
    """Fit all nine samples to a quadratic; accept only a nearby maximum."""
    if patch.shape != (3, 3) or not np.isfinite(patch).all():
        return None
    # Closed-form least squares on {-1,0,1} squared, including the cross term.
    rows, cols = patch.sum(axis=1), patch.sum(axis=0)
    gy, gx = (rows[2] - rows[0]) / 6, (cols[2] - cols[0]) / 6
    yy = (rows[0] + rows[2] - 2 * rows[1]) / 3
    xx = (cols[0] + cols[2] - 2 * cols[1]) / 3
    xy = (patch[0, 0] + patch[2, 2] - patch[0, 2] - patch[2, 0]) / 4
    determinant = yy * xx - xy * xy
    if yy >= 0 or determinant <= np.finfo(float).eps:
        return None
    dy = (xy * gx - xx * gy) / determinant
    dx = (xy * gy - yy * gx) / determinant
    if max(abs(dy), abs(dx)) > 1:
        return None
    return dy, dx


class _DiskMatcher:
    """Cache one neighborhood, translation mask and normalized kernel per fit."""

    def __init__(self, shape, center, radius, search_radius, kernel, refinement='auto'):
        self.kernel = kernel
        self.refine_radius = max(2, int(np.ceil(radius / 4)))
        self.use_quadratic = refinement == 'quadratic' or (refinement == 'auto' and radius >= 3)
        self.center, self.search_radius = center, search_radius
        self.excluded = None
        if search_radius is None:
            self.region = (slice(None), slice(None))
            self.origin = (0, 0)
        else:
            extent = search_radius + kernel.shape[0] // 2 + self.refine_radius
            self.region = tuple(
                slice(max(0, int(np.floor(pos - extent))), min(size, int(np.ceil(pos + extent)) + 1))
                for pos, size in zip(center, shape)
            )
            self.origin = tuple(s.start for s in self.region)
            y, x = (np.arange(s.start, s.stop) - pos for s, pos in zip(self.region, center))
            self.excluded = y[:, None] ** 2 + x ** 2 > search_radius ** 2
            if self.excluded.all():
                raise ValueError('search_radius neighborhood contains no detector pixels.')

    def _tied_pixels(self, indices, width):
        """Keep a local plateau together, never average separate spots."""
        y, x = np.divmod(indices, width)
        if np.ptp(y) <= 1 and np.ptp(x) <= 1:
            return list(zip(y, x)), False
        # Distinct, equally strong spots: prefer the one nearest the
        # requested center. Equal distances resolve in row-major order.
        d2 = ((y + self.origin[0] - self.center[0]) ** 2
              + (x + self.origin[1] - self.center[1]) ** 2)
        first = np.argmax(d2 <= d2.min() + _SCORE_ATOL * max(1., d2.min()))
        nearby = (abs(y - y[first]) <= 1) & (abs(x - x[first]) <= 1)
        ny, nx = y[nearby], x[nearby]
        if np.ptp(ny) <= 1 and np.ptp(nx) <= 1:
            return list(zip(ny, nx)), True
        return [(y[first], x[first])], True

    def _refine(self, corr, row, col, quadratic):
        """Refine one integer maximum without clipping the correlation patch."""
        cy, cx = row + self.origin[0], col + self.origin[1]
        if quadratic and row > 0 and col > 0:
            offset = _quadratic_peak(corr[row - 1:row + 2, col - 1:col + 2])
            if offset is not None:
                return cy + offset[0], cx + offset[1], True
        r = self.refine_radius
        y0, x0 = max(0, row - r), max(0, col - r)
        patch = corr[y0:row + r + 1, x0:col + r + 1]
        valid = np.isfinite(patch)
        weights = np.where(valid, patch - patch[valid].min(), 0.0)
        total = weights.sum()
        if total > 0:
            cy = (self.origin[0] + y0
                  + np.dot(np.arange(weights.shape[0]), weights.sum(axis=1)) / total)
            cx = (self.origin[1] + x0
                  + np.dot(np.arange(weights.shape[1]), weights.sum(axis=0)) / total)
        return cy, cx, False

    def fit(self, pattern):
        region = np.asarray(pattern[self.region], dtype=float)
        if not np.isfinite(region).all():
            raise ValueError('Alignment needs finite intensities in the search region.')
        corr = _normalized_correlation(region, self.kernel)
        # Limit candidates, not the local refinement patch. Truncating the
        # patch biases even a perfect match back toward the search center.
        candidates = corr if self.excluded is None else np.where(self.excluded, -np.inf, corr)
        score = candidates.max()
        if not np.isfinite(score):
            return None, -np.inf, False, False
        maxima = np.flatnonzero(candidates >= score - _SCORE_ATOL)
        if maxima.size == 1:
            row, col = divmod(int(maxima[0]), corr.shape[1])
            cy, cx, quadratic = self._refine(corr, row, col, self.use_quadratic)
            ambiguous = False
        else:
            pixels, ambiguous = self._tied_pixels(maxima, corr.shape[1])
            fits = [self._refine(corr, y, x, self.use_quadratic) for y, x in pixels]
            quadratic = all(fit[2] for fit in fits)
            if not quadratic and any(fit[2] for fit in fits):
                fits = [self._refine(corr, y, x, False) for y, x in pixels]
            cy, cx = np.mean(fits, axis=0)[:2]
            # A tiny error around a symmetric half-pixel location can
            # change the common crop by two pixels via integer rounding.
            half = np.rint(2 * np.array([cy, cx])) / 2
            cy, cx = np.where(abs(half - (cy, cx)) <= _SCORE_ATOL * max(corr.shape),
                              half, (cy, cx))
        if self.search_radius is not None:
            dy, dx = cy - self.center[0], cx - self.center[1]
            distance = np.hypot(dy, dx)
            if distance > self.search_radius:
                ratio = self.search_radius / distance
                cy, cx = self.center[0] + dy * ratio, self.center[1] + dx * ratio
        # FFT and cumulative variance roundoff can put a perfect match on
        # either side of 1. Keep the min_score=1 endpoint deterministic.
        if abs(score) >= 1.0 - 32 * np.finfo(float).eps:
            score = np.copysign(1.0, score)
        return (float(cy), float(cx)), float(score), quadratic, ambiguous


class _CenterStats:
    """Merge moments of valid fits without retaining a scan-sized history."""

    def __init__(self):
        self.count = self.missing = 0
        self.mean = np.zeros(2)
        self.m2 = np.zeros(2)
        self.minimum = np.full(2, np.inf)
        self.maximum = np.full(2, -np.inf)

    def update(self, centers):
        points = centers.reshape(-1, 2)
        valid = np.isfinite(points).all(axis=1)
        self.missing += int(np.count_nonzero(~valid))
        if not np.any(valid):
            return
        points = points[valid]
        n = len(points)
        mean = points.mean(axis=0)
        delta = mean - self.mean
        self.m2 += ((points - mean) ** 2).sum(axis=0) + delta ** 2 * self.count * n / (self.count + n)
        self.mean += delta * (n / (self.count + n))
        self.count += n
        self.minimum = np.minimum(self.minimum, points.min(axis=0))
        self.maximum = np.maximum(self.maximum, points.max(axis=0))

    @property
    def std(self):
        return np.sqrt(self.m2 / self.count)


class _COMWindow:
    """Build the mass and moment weights once per scan, within the local ROI."""

    def __init__(self, shape, center, radius):
        outer = radius[1] if isinstance(radius, tuple) else radius
        self.roi = tuple(slice(max(0, int(np.ceil(pos - outer))),
                               max(0, min(n, int(np.floor(pos + outer)) + 1)))
                         for n, pos in zip(shape, center))
        y, x = (np.arange(s.start, s.stop) for s in self.roi)
        distance = (y[:, None] - center[0]) ** 2 + (x - center[1]) ** 2
        self.mask = distance <= outer ** 2
        if isinstance(radius, tuple):
            self.mask &= distance >= radius[0] ** 2
        self.weights = (self.mask * y[:, None], self.mask * x)

    def measure(self, array, missing=np.nan):
        output = np.full(array.shape[:-2] + (2,), missing, dtype=float)
        region = array[(...,) + self.roi]
        mass = np.einsum('...ij,ij->...', region, self.mask, dtype=float)
        for axis, weight in enumerate(self.weights):
            moment = np.einsum('...ij,ij->...', region, weight, dtype=float)
            np.divide(moment, mass, out=output[..., axis], where=mass != 0)
        return output


def _com_centers(array, center, radius, *, missing=np.nan):
    """Resolve center-of-mass coordinates for a single standalone calculation."""
    return _COMWindow(array.shape[-2:], center, radius).measure(array, missing)


def _translate(pattern, location, target, output_shape, *, crop):
    """Crop at integer coordinates first; then interpolate only the residual."""
    if crop:
        starts = tuple(max(0, min(round(pos) - width // 2, size - width))
                       for pos, width, size in zip(location, output_shape, pattern.shape))
        pattern = pattern[tuple(slice(start, start + n) for start, n in zip(starts, output_shape))]
        location = location - starts
    dy, dx = location[0] - target[0], location[1] - target[1]
    if dy == 0 and dx == 0:
        return pattern
    if crop:
        # Disk alignment already returns float64. A float32 input would
        # otherwise round the inverse warp coordinates before interpolation.
        pattern = pattern.astype(np.float64, copy=False)
    inverse = np.array(((1., 0., dx), (0., 1., dy), (0., 0., 1.)))
    # The integer crop already has the requested shape. Let warp reuse it
    # instead of validating the same output_shape for every pattern.
    return transform.warp(pattern, inverse_map=inverse, preserve_range=True)


class _Alignment:
    """One scan's fitted template, global crop and aggregated fit statistics."""

    def __init__(self, shape, dtype, metadata, *, r_center=5, iterations=1, center=None,
                 method='com', search_radius=None, enforce_square=False, fit_radius=False,
                 radius_range=None, radius_step=1, radius_operation='mean',
                 radius_reference_dp=None, template='disk', trench_width=1.0,
                 kernel_amp=1.0, trench_amp=-0.5, gaussian_sigma=None,
                 reject_outliers=False, outlier_sigma=5.0, min_score=None,
                 return_diagnostics=False, refinement='auto'):
        if len(shape) not in (3, 4) or not all(shape) or np.dtype(dtype).kind not in 'iuf':
            raise ValueError('alignment requires a nonempty real 3D stack or 4D scan.')
        if metadata.get('polar_metadata') is not None or metadata.get('cepstral_metadata') is not None:
            raise ValueError('alignment requires Cartesian diffraction data.')
        method = method.lower() if isinstance(method, str) else None
        if method in ('center_of_mass', 'centre_of_mass'):
            method = 'com'
        if method in ('circle', 'template_matching', 'template'):
            method = 'disk'
        if method not in ('com', 'disk'):
            raise ValueError("method must be 'com', 'disk', or 'template'.")
        if not isinstance(iterations, Integral) or isinstance(iterations, bool) or iterations < 1:
            raise ValueError('iterations must be a positive integer.')
        if not isinstance(template, str):
            raise TypeError('template must be a string.')
        template = template.strip().lower().replace('-', '_')
        if template in ('circle', 'filled_disk'):
            template = 'disk'
        elif template in ('neg_trench', 'disk_trench', 'trench'):
            template = 'negative_trench'
        elif template == 'gauss':
            template = 'gaussian'
        if template not in ('disk', 'negative_trench', 'gaussian'):
            raise ValueError("template must be 'disk', 'negative_trench', or 'gaussian'.")
        self.pattern_shape = tuple(shape[-2:])
        self.scan_shape = tuple(shape[:-2])
        self.units = metadata.get('reciprocal_units')
        self.conv_factor = metadata.get('reciprocal_conv_factor')
        self.reference, self.center_source = _beam_center_pixels(
            self.pattern_shape, metadata.get('center_beam_metadata'), self.conv_factor, center=center,
        )
        self.search_center = self.reference
        if any(not 0 <= c <= n - 1 for c, n in zip(self.reference, self.pattern_shape)):
            raise ValueError('Alignment center must lie inside the detector.')
        self.method = method
        if not isinstance(refinement, str) or refinement not in ('auto', 'quadratic', 'centroid'):
            raise ValueError("refinement must be 'auto', 'quadratic' or 'centroid'.")
        if method == 'com' and refinement != 'auto':
            raise ValueError("Subpixel template refinement requires method='disk'.")
        self.refinement = refinement if method == 'disk' else None
        self.quadratic_mask = None
        self.ambiguous_mask = None
        self.reference_ambiguous = False
        if not isinstance(reject_outliers, (bool, np.bool_)) or not isinstance(return_diagnostics, (bool, np.bool_)):
            raise TypeError('reject_outliers and return_diagnostics must be boolean.')
        self.reject_outliers = bool(reject_outliers)
        self.outlier_sigma = _number(outlier_sigma, 'outlier_sigma', positive=True)
        self.min_score = None if min_score is None else _number(min_score, 'min_score')
        if self.min_score is not None and (method != 'disk' or not -1 <= self.min_score <= 1):
            raise ValueError("min_score requires method='disk' and a correlation in [-1, 1].")
        self.return_diagnostics = bool(return_diagnostics)
        self.collect = self.return_diagnostics or self.reject_outliers or self.min_score is not None
        self.scan_calibration = (
            metadata.get('real_units'), metadata.get('real_conv_factor'),
            metadata.get('real_origin', (0., 0.)),
        )
        self.iterations = int(iterations)
        self.radius = _number(r_center, 'r_center', positive=True)
        self.search = None if search_radius is None else _number(search_radius, 'search_radius', minimum=0)
        self.square = enforce_square
        self.radius_step = _number(radius_step, 'radius_step', positive=True)
        self.radius_range = radius_range
        self.radius_reference_dp = radius_reference_dp
        self.operation = radius_operation
        if not isinstance(fit_radius, (bool, np.bool_)) or not isinstance(enforce_square, (bool, np.bool_)):
            raise TypeError('fit_radius and enforce_square must be boolean.')
        self.fit_radius = bool(fit_radius or radius_range is not None or radius_reference_dp is not None)
        if self.fit_radius and template == 'gaussian' and gaussian_sigma is not None:
            raise ValueError('Leave gaussian_sigma=None for radius fitting; a fixed sigma makes all candidates identical.')
        if method == 'com' and (self.fit_radius or template != 'disk'):
            raise ValueError("Template and radius fitting options require method='disk' or 'template'.")
        self.template = template
        self.kernel_options = (
            template, _number(trench_width, 'trench_width', positive=True),
            _number(kernel_amp, 'kernel_amp'), _number(trench_amp, 'trench_amp'),
            None if gaussian_sigma is None else _number(gaussian_sigma, 'gaussian_sigma', positive=True),
        )
        self.candidates = (_radii(self.radius, radius_range, self.radius_step)
                           if self.fit_radius else (self.radius,))
        self.workspace_nbytes = 0
        if self.method == 'disk':
            largest = float(np.max(self.candidates))
            extent = largest
            if self.template == 'negative_trench':
                extent += self.kernel_options[1]
            elif self.template == 'gaussian':
                extent = 3 * (self.kernel_options[-1] or largest / 2)
            if np.ceil(extent) > max(self.pattern_shape):
                raise ValueError('The template radius is too large for this detector.')
            width = 2 * int(np.ceil(extent)) + 1
            self.workspace_nbytes = 96 * prod(n + width for n in self.pattern_shape)
        self.radius_score = None
        self.reference_image = self.centers = self.scores = self.final_centers = None
        self.rejected = None
        self.rejected_count = 0
        if self.collect:
            # Raw/finished coordinates, scores, masks, robust-statistics scratch
            # and a reference pattern. Do not allocate before checking the budget.
            self.workspace_nbytes += 160 * prod(self.scan_shape)
            if self.return_diagnostics:
                self.workspace_nbytes += 16 * prod(self.pattern_shape) + 16 * len(self.candidates)
        self.initial = _CenterStats()
        self.final = _CenterStats()
        self.output_shape = self.pattern_shape
        self.target = self.reference
        self.matcher = self.refiner = None

    def configure(self, get_reference):
        """Resolve one radius and center on a single reference for the scan."""
        if self.collect:
            self.centers = np.empty(self.scan_shape + (2,))
            self.scores = np.full(self.scan_shape, np.nan)
        if self.return_diagnostics:
            self.reference_image = np.zeros(self.pattern_shape, dtype=float)
            if self.method == 'disk':
                self.quadratic_mask = np.zeros(self.scan_shape, dtype=bool)
                self.ambiguous_mask = np.zeros(self.scan_shape, dtype=bool)
            self.radius_scores = np.full(len(self.candidates) if self.fit_radius else 0, np.nan)
        if self.method == 'com':
            self.matcher = self.refiner = _COMWindow(self.pattern_shape, self.reference, self.radius)
            return
        if self.fit_radius:
            ref = self.radius_reference_dp
            if ref is None:
                ref = get_reference(self.operation)
            ref = np.asarray(getattr(ref, 'array', ref))
            if ref.shape != self.pattern_shape or ref.dtype.kind not in 'iuf' or not np.isfinite(ref).all():
                raise ValueError(f'radius_reference_dp must be a finite real pattern of shape {self.pattern_shape}.')
            best = -np.inf
            position = None
            if self.return_diagnostics:
                self.reference_image[...] = ref
            for i, radius in enumerate(self.candidates):
                matcher = _DiskMatcher(self.pattern_shape, self.reference, radius, self.search,
                                       _template_kernel(radius, *self.kernel_options), self.refinement)
                location, score, _, ambiguous = matcher.fit(ref)
                if self.return_diagnostics and location is not None:
                    self.radius_scores[i] = score
                if score > best + _SCORE_ATOL:
                    best, self.radius, position = score, float(radius), location
                    self.reference_ambiguous = ambiguous
            if position is None:
                raise ValueError('No valid template match in the radius reference pattern.')
            self.reference, self.radius_score = position, best
        self.matcher = _DiskMatcher(
            self.pattern_shape, self.reference, self.radius, self.search,
            _template_kernel(self.radius, *self.kernel_options), self.refinement,
        )

    def _fit(self, array, matcher, scores=None, quadratic_mask=None, ambiguous_mask=None):
        if self.method == 'com':
            return matcher.measure(array)
        centers = np.full(array.shape[:-2] + (2,), np.nan)
        for index in np.ndindex(array.shape[:-2]):
            location, score, quadratic, ambiguous = matcher.fit(array[index])
            if location is not None:
                centers[index] = location
                if scores is not None:
                    scores[index] = score
                if quadratic_mask is not None:
                    quadratic_mask[index] = quadratic
                    ambiguous_mask[index] = ambiguous
        return centers

    def measure(self, array, slices=...):
        """Collect raw measurements only when scan-wide review was requested."""
        scores = self.scores[slices] if self.collect else None
        used = self.quadratic_mask[slices] if self.quadratic_mask is not None else None
        ties = self.ambiguous_mask[slices] if self.ambiguous_mask is not None else None
        centers = self._fit(array, self.matcher, scores, used, ties)
        if self.collect:
            self.centers[slices] = centers
            if self.return_diagnostics and not self.fit_radius:
                axes = tuple(range(array.ndim - 2))
                self.reference_image += array.sum(axis=axes, dtype=float)
        else:
            self.initial.update(centers)
        return centers

    def _screen_centers(self):
        """Decide once across *all* scan positions, never per processing tile."""
        self.missing = ~np.isfinite(self.centers).all(axis=-1)
        self.low_score = (np.zeros(self.scan_shape, dtype=bool) if self.min_score is None
                          else self.scores < self.min_score)
        measured = self.centers.copy()
        measured[self.low_score] = np.nan
        self.outliers, self.limit = _position_outliers(measured, self.outlier_sigma)
        self.rejected = self.low_score.copy()
        if self.reject_outliers:
            self.rejected |= self.outliers
        self.rejected_count = int(self.rejected.sum())
        measured[self.rejected] = np.nan
        self.initial.update(measured)
        if not self.initial.count:
            raise ValueError('No valid beam centers after screening; check the signal and rejection thresholds.')
        if self.rejected_count:
            self.fallback = np.median(measured[~(self.rejected | self.missing)], axis=0)
        if self.return_diagnostics and not self.fit_radius:
            self.reference_image /= prod(self.scan_shape)

    def plan_crop(self):
        """Choose the largest common odd centered rectangle across the scan."""
        if self.collect:
            self._screen_centers()
        if self.method == 'com':
            return
        if not self.initial.count:
            raise ValueError('No valid beam centers found; check the search region and signal.')
        margin = np.minimum(np.rint(self.initial.minimum),
                            np.asarray(self.pattern_shape) - 1 - np.rint(self.initial.maximum))
        if self.square:
            margin.fill(margin.min())
        self.output_shape = tuple(int(2 * n + 1) for n in margin)
        if min(self.output_shape) < 2 * self.radius + 1:
            warnings.warn('The common alignment crop is smaller than the fitted disk diameter.',
                          UserWarning, stacklevel=3)
        self.target = tuple(map(float, margin))
        self.refiner = _DiskMatcher(self.output_shape, self.target, self.radius,
                                    self.search, self.matcher.kernel, self.refinement)

    def apply(self, array, centers=None, *, progress=False, slices=...):
        """Apply integer crop and all refinement steps on the current block."""
        if array.dtype.kind == 'f' and not np.isfinite(array).all():
            raise ValueError('Alignment requires finite input values.')
        is_disk = self.method == 'disk'
        if self.collect:
            centers = self.centers[slices]
        elif not is_disk:
            centers = self.measure(array)
        elif centers is None:
            centers = self._fit(array, self.matcher)
        dtype = np.result_type(array.dtype, np.float64 if is_disk else np.float32)
        output = np.empty(array.shape[:-2] + self.output_shape, dtype=dtype)
        # Do not let a missing beam force a spurious shift from detector (0, 0).
        missing = ~np.isfinite(centers).all(axis=-1)
        rejected = self.rejected[slices] if self.rejected_count else None
        if rejected is not None:
            missing |= rejected
        for step in range(self.iterations):
            crop = is_disk and step == 0
            current = array if step == 0 else output
            indices = np.ndindex(array.shape[:-2])
            if progress:
                indices = tqdm(indices, total=prod(array.shape[:-2]),
                               desc=f'Aligning patterns ({step + 1}/{self.iterations})')
            for index in indices:
                location = centers[index]
                if step == 0 and rejected is not None and rejected[index]:
                    location = self.fallback
                elif missing[index] or (step and not np.isfinite(location).all()):
                    location = np.asarray(self.reference if crop else self.target)
                pattern = current[index]
                if not is_disk:
                    pattern = pattern.astype(dtype, copy=False)
                output[index] = _translate(pattern, location, self.target, self.output_shape, crop=crop)
            centers = self._fit(output, self.refiner)
            centers[missing] = np.nan
        self.final.update(centers)
        if self.return_diagnostics:
            if self.final_centers is None:
                self.final_centers = np.empty_like(self.centers)
            self.final_centers[slices] = centers
        return output

    def diagnostics(self):
        """Detach numeric results without retaining the source or FFT workspace."""
        return AlignmentDiagnostics(
            self.method, self.template if self.method == 'disk' else None, self.radius,
            self.reference, self.target, self.output_shape, self.reference_image,
            self.centers, self.scores, self.final_centers, self.missing,
            self.outliers, self.low_score, self.rejected, self.limit,
            np.array(self.candidates if self.fit_radius else (), dtype=float),
            self.radius_scores, *self.scan_calibration, self.search_center,
            self.search if self.method == 'disk' else None, self.refinement, self.quadratic_mask,
            self.ambiguous_mask, self.reference_ambiguous,
        )

    def result(self, aligned):
        """Wrap a new HyperData or its saved path on request only."""
        return (aligned, self.diagnostics()) if self.return_diagnostics else aligned

    def parameters(self):
        """Compact settings and scan-wide decisions for saved processing history."""
        settings = dict(
            method=self.method, template=self.template if self.method == 'disk' else None,
            refinement=self.refinement,
            search_center_px=self.search_center, center_source=self.center_source,
            iterations=self.iterations, center_px=self.reference, target_px=self.target,
            r_center=self.radius, fit_radius=self.fit_radius, search_radius=self.search,
            radius_range=self.radius_range, radius_step=self.radius_step,
            radius_operation=('provided' if self.radius_reference_dp is not None else self.operation)
            if self.fit_radius else None,
            enforce_square=self.square, reject_outliers=self.reject_outliers, min_score=self.min_score,
            outlier_sigma=self.outlier_sigma, rejected_fit_count=self.rejected_count,
            initial_missing_fit_count=self.initial.missing - self.rejected_count,
            valid_fit_count=self.final.count, missing_fit_count=self.final.missing - self.rejected_count,
        )
        if self.method == 'disk':
            settings['reference_ambiguous'] = self.reference_ambiguous
            if self.ambiguous_mask is not None:
                settings['ambiguous_fit_count'] = int(self.ambiguous_mask.sum())
        if self.template == 'negative_trench':
            _, width, disk, trench, _ = self.kernel_options
            settings.update(trench_width=width, kernel_amp=disk, trench_amp=trench)
        elif self.template == 'gaussian':
            settings['gaussian_sigma'] = self.kernel_options[-1] or self.radius / 2
        return settings

    def metadata(self):
        """Summarize valid positions only, using the correct current canvas."""
        if not self.initial.count or not self.final.count:
            raise ValueError('No valid beam centers found; check the search region and signal.')
        info = dict(
            source='alignment', alignment_method=self.method, iterations=self.iterations,
            initial_mean_fit_center_px=tuple(self.initial.mean),
            initial_std_fit_center_px=tuple(self.initial.std),
            mean_fit_center_px=tuple(self.final.mean), std_fit_center_px=tuple(self.final.std),
            valid_fit_count=self.final.count, missing_fit_count=self.final.missing - self.rejected_count,
            initial_missing_fit_count=self.initial.missing - self.rejected_count,
        )
        if self.collect:
            info.update(
                suspected_outlier_count=int(self.outliers.sum()), rejected_fit_count=self.rejected_count,
                low_score_count=int(self.low_score.sum()), reject_outliers=self.reject_outliers,
                outlier_sigma=self.outlier_sigma, outlier_limit_px=self.limit, min_score=self.min_score,
            )
            if self.rejected_count:
                info['rejected_fallback_center_px'] = tuple(self.fallback)
        if self.method == 'disk':
            info.update(
                template=self.template, radius_fit_requested=self.fit_radius, refinement=self.refinement,
                reference_ambiguous=self.reference_ambiguous,
                radius_score=self.radius_score, reference_center_px=self.reference,
                target_center_px=self.target, original_reciprocal_shape=self.pattern_shape,
                output_reciprocal_shape=self.output_shape, search_radius_px=self.search,
                radius_range=None if self.radius_range is None else np.asarray(self.radius_range, float).tolist(),
                radius_step=self.radius_step,
            )
            if self.ambiguous_mask is not None:
                info['ambiguous_fit_count'] = int(self.ambiguous_mask.sum())
            if self.fit_radius:
                # Compare with actual samples, not the requested interval: a
                # step can miss its upper end and lists need not be sorted.
                low, high = float(np.min(self.candidates)), float(np.max(self.candidates))
                info['radius_sample_bounds_px'] = (low, high)
                info['radius_fit_position'] = _radius_position(self.candidates, self.radius)
        return _center_beam_metadata_from_pixels(
            self.radius, self.final.mean if self.method == 'disk' else self.target,
            self.output_shape, units=self.units, conv_factor=self.conv_factor, **info,
        )


def _sample_positions(scan_shape, n_samples):
    """Spread exactly min(n_samples, size) positions over a stack or scan."""
    def spaced(length, count):
        if count == 1:
            return np.array([length // 2])
        return np.rint(np.linspace(0, length - 1, count)).astype(int)

    count = min(n_samples, prod(scan_shape))
    if len(scan_shape) == 1:
        return spaced(scan_shape[0], count)[:, None]
    height, width = scan_shape
    rows = round(np.sqrt(count * height / width))
    rows = min(height, count, max(rows, (count + width - 1) // width))
    positions = []
    for i, y in enumerate(spaced(height, rows)):
        ncols = (i + 1) * count // rows - i * count // rows
        positions.extend((y, x) for x in spaced(width, ncols))
    return np.asarray(positions, dtype=int)


def _preview_alignment(source, metadata, *, n_samples, working_memory_mb, **options):
    """Fit a bounded, deterministic sample without applying spatial transforms."""
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, Integral) or n_samples < 1:
        raise ValueError('n_samples must be a positive integer.')
    if len(source.shape) not in (3, 4) or not all(source.shape):
        raise ValueError('preview_alignment requires a nonempty 3D stack or 4D scan.')
    if 'return_diagnostics' in options or 'iterations' in options:
        raise TypeError('A preview always returns initial diagnostics and performs no refinement iterations.')
    scan_shape, detector = tuple(source.shape[:-2]), tuple(source.shape[-2:])
    count = min(int(n_samples), prod(scan_shape))
    plan = _Alignment((count,) + detector, source.dtype, metadata, return_diagnostics=True, **options)
    if (plan.fit_radius and plan.radius_reference_dp is None
            and plan.operation not in ('mean', 'max', 'min', 'std', 'median')):
        raise ValueError('Preview radius_operation must be mean, min, max, std or median.')
    # Reserve room for the sample, one read, median or variance work, and
    # the FFT/center budgets. Avoid even the first read if it cannot fit.
    budget = _working_memory_bytes(working_memory_mb)
    required = (plan.workspace_nbytes + prod(detector)
                * ((count + 1) * np.dtype(source.dtype).itemsize + 64))
    if plan.fit_radius and plan.radius_reference_dp is None:
        required += prod(detector) * count * max(8, np.dtype(source.dtype).itemsize)
    if required > budget:
        raise ValueError('working_memory_mb is too small for this preview; reduce n_samples '
                         'or increase the preview budget.')
    indices = _sample_positions(scan_shape, count)
    patterns = np.empty((count,) + detector, dtype=source.dtype)
    for i, index in enumerate(indices):
        slices = tuple(slice(int(j), int(j) + 1) for j in index)
        patterns[i] = source[slices + (slice(None), slice(None))].reshape(detector)
    if not np.isfinite(patterns).all():
        raise ValueError('Alignment preview requires finite intensities.')
    plan.configure(lambda operation: _get_dp_array(patterns, operation=operation))
    plan.measure(patterns)
    plan.plan_crop()
    return AlignmentPreview(indices, patterns, scan_shape, plan.diagnostics())
