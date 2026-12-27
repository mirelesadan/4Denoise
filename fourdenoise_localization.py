"""Local measurement of supplied detector peaks, separate from peak detection."""

from copy import copy
from dataclasses import dataclass
from math import prod
from numbers import Integral
import warnings

import numpy as np
from scipy.ndimage import label, map_coordinates, spline_filter
from scipy.optimize import OptimizeWarning, least_squares
from scipy.spatial import cKDTree
from tqdm import tqdm

from fourdenoise_peaks import PeakScanResult, _finite_peak_scalar, _peak_table_plan
from fourdenoise_joint import _disk_groups, _fit_group, _parameter_errors
from fourdenoise_disk import _fit_disk_edge


@dataclass(slots=True)
class PeakMeasurements:
    """Subpixel spot measurements in the original seed order.

    Created by ``HyperData.get_centers(..., return_details=True)`` or
    ``ReciprocalSpace.get_centers(..., return_details=True)``. This is not a
    peak finder. It tests supplied positions for local signal. An accepted
    row is not proof of crystallinity or of the correct reflection identity.

    For a shared or dense table, scalar fields have shape
    ``(*scan_shape, n_peaks)`` and vector fields add a trailing pair in
    ``(Ky, Kx)`` order, in detector pixels. For ragged scans, each field
    is a scan-shaped object array of per-pattern tables. A single pattern
    has no scan axes. No diffraction stack is retained.

    Attributes
    ----------
    seeds, radii_px : numpy.ndarray
        Original detector pixel coordinates and disk radii, including
        skipped and rejected rows. These are fitting windows, not measured
        Bragg disk sizes.
    disk_radius_px : numpy.ndarray or None
        Fitted half-height radius of the circular edge in detector pixels
        for ``method='disk_edge'``. Failed or skipped rows are NaN.
        None for other methods.
    centers, displacement_px : numpy.ndarray
        Absolute coordinates and signed offsets from the input seeds.
        Failed centers are NaN, never the initial guess. Displacement can
        remain available for a fit rejected by the shift limit.
    background, noise_sigma : numpy.ndarray
        Median of the local background ring and its sample standard
        deviation, or the supplied noise SD. Unknown noise is NaN.
    intensity, prominence, width_px : numpy.ndarray
        Signed background-subtracted disk sum, brightest disk pixel minus
        background, and RMS width per axis about the centroid of the positive
        excess. These describe a fixed seed aperture, not a model integral,
        fitted Gaussian sigma or topographic prominence.
    snr : numpy.ndarray
        Difference of disk and ring means divided by its background-only
        standard error. Unlike the median-corrected sum, this contrast
        accounts for sparse bright pixels in the background. It is a
        screening metric, not a significance probability.
    fit_score : numpy.ndarray
        Fraction of the disk's residual sum of squares about a plane
        explained by a fitted Gaussian, disk edge or template. NaN for other methods.
        For joint fits this is a shared score for the disk union.
    group_id, group_size, delta_bic : numpy.ndarray or None
        In joint mode only. Group IDs are the smallest original seed index
        within a pattern. Skipped rows use -1 and size 0. For successful
        groups of at least two spots, ``delta_bic`` is the improvement over
        the best tested one-fewer-component fit on the same pixels. Two
        templates must also beat a single free-width Gaussian. It is NaN for
        isolated spots. Aperture statistics exclude other fitted group
        components. Center errors are marginal, not independent. They
        account for both group residuals and local detector noise.
    support_pixels, bright_regions : numpy.ndarray
        Size of the 8-connected region containing the brightest disk pixel
        and number of separate regions, at half the positive prominence.
        One supported pixel may be a hot pixel. Multiple regions can indicate
        overlapping peaks, shot noise or a structured disk.
    center_se_px : numpy.ndarray
        Conditional standard errors in ``(Ky, Kx)`` pixels. Estimates assume
        independent noise and a correct spot model. They do not include
        bias, drift, misindexing or uncertainty of the strain reference.
        Unsupported estimates are NaN.
    status, valid_mask : numpy.ndarray
        Per-row status and success flags. Rejected and skipped rows retain
        their original indices. Use ``status`` to distinguish, for example,
        ``'flat'``, ``'no_signal'``, ``'low_snr'``, ``'noise_unknown'``,
        ``'shift_limit'``, ``'masked'`` and ``'synthetic'``.
    processed_mask : numpy.ndarray
        Which patterns were examined, including patterns with no seeds.
    """

    centers: np.ndarray
    seeds: np.ndarray
    radii_px: np.ndarray
    background: np.ndarray
    noise_sigma: np.ndarray
    intensity: np.ndarray
    prominence: np.ndarray
    width_px: np.ndarray
    snr: np.ndarray
    fit_score: np.ndarray
    support_pixels: np.ndarray
    bright_regions: np.ndarray
    displacement_px: np.ndarray
    center_se_px: np.ndarray
    status: np.ndarray
    processed_mask: np.ndarray
    pattern_shape: tuple
    method: str
    settings: dict
    real_units: str | None = None
    real_conv_factor: float | tuple | None = None
    real_origin: tuple = (0., 0.)
    group_id: np.ndarray | None = None
    group_size: np.ndarray | None = None
    delta_bic: np.ndarray | None = None
    disk_radius_px: np.ndarray | None = None

    @property
    def scan_shape(self):
        """Leading scan axes, or ``()`` for a single detector image."""
        return self.processed_mask.shape

    @property
    def valid_mask(self):
        """Per-peak flags for successful measurements, including any SNR cut."""
        if self.centers.dtype != object:
            return self.status == 'success'
        valid = np.empty(self.scan_shape, dtype=object)
        for index in np.ndindex(self.scan_shape):
            valid[index] = self.status[index] == 'success'
        return valid

    def _checked_centers(self, scan_shape, pattern_shape):
        if self.scan_shape != scan_shape or self.pattern_shape != pattern_shape:
            raise ValueError('PeakMeasurements scan and pattern shapes must match the data.')
        return self.centers

    def plot_diagnostics(self, *, axis_units='auto', figsize=(13, 7.5), show=True):
        """Show accepted counts, signal, displacement, precision and statuses.

        Scans use calibrated axes when available. Stacks use pattern indices,
        a single pattern uses peak indices. Returns ``(fig, axes)``.
        """
        from fourdenoise_diagnostics import _plot_measurements

        return _plot_measurements(self, axis_units=axis_units, figsize=figsize, show=show)

    def plot_spot(self, data, peak, *, index=None, cmap='gray', power=1., vmin=None,
                  vmax=None, figsize=(6, 5), show=True):
        """Inspect an accepted or rejected row in its original detector pixels.

        Pass the original data and a zero-based local ``peak`` number.
        ``index`` is a scan pair, a stack index, or None for a single
        pattern. The two gold circles delimit the original signal disk
        and the surrounding noise ring. For a successful disk-edge fit,
        the cyan circle marks the fitted rim. Scaling affects only the display.
        Returns ``(fig, ax)``. Use the same dataset and preprocessing:
        matching shapes alone cannot establish data provenance.
        """
        from fourdenoise_diagnostics import _plot_measured_spot

        return _plot_measured_spot(self, data, peak, index=index, cmap=cmap, power=power,
                                   vmin=vmin, vmax=vmax, figsize=figsize, show=show)


def _peak_radii(r, num_peaks):
    """Return one integration radius per peak without changing the input."""
    radii = np.asarray(r, dtype=float)
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError('Peak radii must be finite and positive.')
    if radii.ndim == 0:
        return np.full(num_peaks, radii.item())
    if radii.shape != (num_peaks,):
        raise ValueError("r must be a scalar or contain one radius per peak.")
    return radii


def _peak_pixels(values):
    """Check one table, allowing empty detections to pass through the scan."""
    coords = np.asarray(values)
    if coords.ndim == 1 and not coords.size:
        return np.empty((0, 2))
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.dtype.kind not in 'iuf':
        raise ValueError('Supply (n_peaks, 2) pixel coordinates in (Ky, Kx) order.')
    return coords


@dataclass(slots=True)
class _Aperture:
    pixels: np.ndarray
    positions: np.ndarray
    background: float
    noise: float
    background_count: int
    intensity: float
    prominence: float
    width: float
    snr: float
    support: int
    regions: int
    fit_score: float = np.nan
    disk_radius: float = np.nan


def _ring_outer(radius):
    return radius + max(2., radius / 2)


def _aperture(image, seed, radius, noise_sigma, *, joint=None, component=None, support_stats=True):
    """Sample only detector pixels. Keep the annulus disjoint from the disk."""
    outer = _ring_outer(radius)
    y, x = seed
    y0, x0 = max(0, int(np.ceil(y - outer))), max(0, int(np.ceil(x - outer)))
    y1 = min(image.shape[0], int(np.floor(y + outer)) + 1)
    x1 = min(image.shape[1], int(np.floor(x + outer)) + 1)
    patch = np.asarray(image[y0:y1, x0:x1], dtype=float)
    if joint is not None:
        coords = np.indices(patch.shape).reshape(2, -1).T + (y0, x0)
        patch = patch - joint.neighbors(component, coords).reshape(patch.shape)
    dy, dx = np.ogrid[y0:y1, x0:x1]
    distance2 = (dy - y)**2 + (dx - x)**2
    disk = distance2 <= radius**2
    ring = patch[~disk & (distance2 <= outer**2)]
    ring = ring[np.isfinite(ring)]
    pixels = patch[disk]
    if not pixels.size:
        return None, 'empty_aperture'
    if not np.isfinite(pixels).all():
        return None, 'nonfinite'
    if len(ring) < 8:
        return None, 'insufficient_ring'
    background = float(np.median(ring))
    noise = noise_sigma
    if noise is None:
        noise = np.std(ring, ddof=1)
        if noise <= np.finfo(float).eps * max(abs(background), np.max(np.abs(pixels))):
            noise = np.nan
    excess = pixels - background
    net = excess.sum()
    # A skewed ring can be mostly dark with a few bright events. The
    # median is useful for photometry but overstates contrast in this case.
    contrast = pixels.mean() - ring.mean()
    snr = contrast / (noise * np.sqrt(1 / len(pixels) + 1 / len(ring)))
    positions = np.column_stack(np.nonzero(disk)) + np.array([y0, x0], dtype=float)
    positive = np.maximum(excess, 0)
    width = np.nan
    support = regions = 0
    if positive.sum() > 0:
        centroid = positive @ positions / positive.sum()
        width = np.sqrt(positive @ ((positions - centroid)**2).sum(axis=1) / (2 * positive.sum()))
        # Support is screened and reported at the original seed only.
        if support_stats:
            high = np.zeros_like(disk)
            high[disk] = positive >= .5 * positive.max()
            islands, regions = label(high, structure=np.ones((3, 3), bool))
            support = np.count_nonzero(islands == islands[disk][positive.argmax()])
    window = _Aperture(pixels, positions, background, noise, len(ring), net, excess.max(),
                       width, snr, support, regions)
    if pixels.min() == pixels.max():
        return window, 'flat'
    if net <= 0 or contrast <= 0:
        return window, 'no_signal'
    return window, 'success'


_METHODS = ('CoM', 'background_com', 'gaussian_background', 'template', 'disk_edge',
            'gaussian', 'elliptical_gaussian')
_CENTER_TOLERANCE_PX = .001


def _centroid(window):
    """Use signed excess, not a positive noise floor, in the first moment."""
    excess = window.pixels - window.background
    center = excess @ window.positions / window.intensity
    # Delta method with an independent background median. The same
    # background error affects every pixel in the disk, not n independent
    # errors. This conditions on the aperture, not on peak selection.
    offsets = window.positions - center
    variance = ((offsets**2).sum(axis=0)
                + (np.pi / (2 * window.background_count)) * offsets.sum(axis=0)**2)
    se = np.sqrt(variance) * window.noise / window.intensity
    return center, se


def _template_coefficients(template):
    """Prepare one fixed, odd-sized reference patch for subpixel translations."""
    patch = np.asarray(template)
    if (patch.ndim != 2 or patch.dtype.kind not in 'iuf'
            or min(patch.shape) < 3 or any(n % 2 == 0 for n in patch.shape)
            or not np.isfinite(patch).all()):
        raise ValueError('template must be a finite 2D patch with odd sides of at least 3 pixels.')
    patch = patch.astype(float)
    border = np.r_[patch[0], patch[-1], patch[1:-1, 0], patch[1:-1, -1]]
    patch -= np.median(border)
    amplitude = np.max(patch)
    if amplitude <= 0:
        raise ValueError('template must contain a positive peak above its border median.')
    # Pad the template, never the detector. Its geometric midpoint defines
    # the reported position, so an off-center motif retains that offset.
    return spline_filter(np.pad(patch / amplitude, 3), order=3)


def _fit_spot(window, seed, radius, template):
    """Fit a shifted shape, positive amplitude and local plane on real pixels.

    With a fixed template this is continuous matched filtering: least squares
    after projecting off the plane maximizes positive normalized correlation.
    The free Gaussian adds two widths. No zero-filled corners
    are used as measurements.
    """
    if len(window.pixels) <= (8 if template is None else 6):
        return None, None, 'too_few_pixels'
    # Fit a dimensionless patch for the same conditioning across count scales.
    pixels = (window.pixels - window.background) / window.prominence
    locations = window.positions - seed
    positive = np.maximum(pixels, 0)
    offset = positive @ locations / positive.sum()
    plane = np.column_stack((np.ones(len(pixels)), locations / radius))
    baseline = plane @ np.linalg.lstsq(plane, pixels, rcond=None)[0] - pixels
    null_cost = baseline @ baseline
    if null_cost <= np.finfo(float).eps * (pixels @ pixels):
        return None, None, 'no_signal'
    lower = [-radius, -radius, 0., -np.inf, -np.inf, -np.inf]
    upper = [radius, radius, np.inf, np.inf, np.inf, np.inf]
    guess = [*np.clip(offset, -radius, radius), 1., 0., 0., 0.]
    if template is None:
        if radius <= .35:
            return None, None, 'too_few_pixels'
        lower.extend([.35, .35])
        upper.extend([radius, radius])
        guess.extend([np.clip(window.width, .4, .8 * radius)] * 2)

        last_key = last_profile = None

        def profile(params):
            nonlocal last_key, last_profile
            key = (params[0], params[1], params[6], params[7])
            if key != last_key:
                delta = (locations - params[:2]) / params[6:]
                last_profile = delta, np.exp(-.5 * (delta**2).sum(axis=1))
                last_key = key
            return last_profile

        def residual(params):
            _, shape = profile(params)
            return params[2] * shape + plane @ params[3:6] - pixels

        def jacobian(params):
            delta, shape = profile(params)
            grad = (params[2] * shape[:, None] * delta) / params[6:]
            return np.column_stack((grad, shape, plane, grad * delta))

        jac = jacobian
    else:
        origin = (np.array(template.shape) - 1.) / 2
        sample_positions = locations + origin
        last_key = last_shape = None

        def residual(params):
            nonlocal last_key, last_shape
            # The four linear parameter probes leave both coordinates fixed.
            key = (params[0], params[1])
            if last_key != key:
                last_shape = map_coordinates(template, (sample_positions - params[:2]).T,
                                             order=3, mode='constant', prefilter=False)
                last_key = key
            return params[2] * last_shape + plane @ params[3:6] - pixels

        jac = '2-point'

    try:
        fit = least_squares(residual, guess, bounds=(lower, upper), jac=jac, max_nfev=100)
        if not fit.success:
            return None, None, 'fit_failed'
        window.fit_score = max(0., 1. - 2. * fit.cost / null_cost)
        if np.any(fit.active_mask):
            return None, None, 'fit_boundary'
        se = _parameter_errors(fit, slice(2), window.noise / window.prominence)
        if se is None:
            return None, None, 'singular_fit'
        return seed + fit.x[:2], se, 'success'
    except (RuntimeError, FloatingPointError, np.linalg.LinAlgError):
        return None, None, 'fit_failed'


@dataclass(slots=True)
class _Options:
    method: str
    iterations: int
    max_shift: float | None
    noise_sigma: float | None
    min_snr: float | None
    min_fit_score: float | None
    min_support: int | None
    template: np.ndarray | None
    legacy_center: object
    overlap: str
    max_group_size: int
    disk_radius: float | None


def _refine(image, seed, radius, initial, options):
    """Recenter the aperture if requested, always bounding total movement."""
    window = initial
    point = seed
    limit = radius if options.max_shift is None else min(radius, options.max_shift)
    for step in range(options.iterations):
        if step:
            window, status = _aperture(image, point, radius, options.noise_sigma,
                                       support_stats=False)
            if status != 'success':
                return None, None, status
        if options.method == 'background_com':
            center, se = _centroid(window)
        elif options.method == 'disk_edge':
            center, se, status = _fit_disk_edge(
                window, point, radius, options.disk_radius, image.shape,
            )
            initial.fit_score = window.fit_score
            initial.disk_radius = window.disk_radius
            if status != 'success':
                return None, None, status
        elif options.method in ('gaussian_background', 'template'):
            center, se, status = _fit_spot(window, point, radius, options.template)
            initial.fit_score = window.fit_score
            if status != 'success':
                return None, None, status
        else:
            # Preserve the original integer-window convention and Gaussian
            # models exactly, including the radius used by get_centers.
            if options.method == 'CoM':
                center = np.asarray(options.legacy_center(image, *point, radius + 1e-10))
            else:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('error', OptimizeWarning)
                        center = np.asarray(options.legacy_center(
                            image, *point, radius + 1e-10, method=options.method,
                        ))
                except OptimizeWarning:
                    return None, None, 'singular_fit'
                except (RuntimeError, FloatingPointError, TypeError, np.linalg.LinAlgError):
                    return None, None, 'fit_failed'
            # The raw centroid can have arbitrarily small scatter around a
            # background-biased position. Do not advertise that as precision.
            se = None
        if not np.isfinite(center).all():
            return None, None, 'fit_failed'
        if np.linalg.norm(center - seed) > limit + 1e-10:
            return center, None, 'shift_limit'
        if np.any(center < 0) or np.any(center >= image.shape):
            return center, None, 'outside'
        if np.linalg.norm(center - point) <= _CENTER_TOLERANCE_PX:
            break
        point = center
    if options.min_fit_score is not None and initial.fit_score < options.min_fit_score:
        return center, se, 'poor_fit'
    if se is not None and np.any(se >= radius):
        return center, se, 'imprecise'
    return center, se, 'success'


_SCALARS = ('radii_px', 'background', 'noise_sigma', 'intensity', 'prominence', 'width_px', 'snr',
            'fit_score', 'support_pixels', 'bright_regions')
_VECTORS = ('seeds', 'centers', 'displacement_px', 'center_se_px')
_GROUP_FIELDS = ('group_id', 'group_size', 'delta_bic')


def _measurement_arrays(shape, joint=False, edge=False):
    fields = {name: np.full(shape, np.nan) for name in _SCALARS}
    fields.update({name: np.full((*shape, 2), np.nan) for name in _VECTORS})
    fields['status'] = np.full(shape, 'masked', dtype='U20')
    if edge:
        fields['disk_radius_px'] = np.full(shape, np.nan)
    if joint:
        fields['group_id'] = np.full(shape, -1, dtype=np.intp)
        fields['group_size'] = np.zeros(shape, dtype=np.intp)
        fields['delta_bic'] = np.full(shape, np.nan)
    return fields


def _measure_group(image, coords, radii, options, fields, ids, windows=None):
    """Fit a neighborhood, retaining the existing single-seed path for isolated spots."""
    joint = None
    if options.overlap == 'joint':
        fields['group_id'][ids] = ids[0]
        fields['group_size'][ids] = len(ids)
        if len(ids) > options.max_group_size:
            fields['status'][ids] = 'group_too_large'
            return
        if len(ids) > 1:
            joint, status = _fit_group(image, coords[ids], radii[ids], options.template,
                                       options.noise_sigma, options.max_shift)
            if joint is None:
                fields['status'][ids] = status
                return
            fields['delta_bic'][ids] = joint.delta_bic
    for i, j in enumerate(ids):
        seed, radius = coords[j], radii[j]
        if windows is None:
            window, status = _aperture(image, seed, radius, options.noise_sigma,
                                       joint=joint, component=i)
        else:
            # Share only the initial pixels and statistics, never mutable
            # fit scores or the apertures recentered by later iterations.
            if j not in windows:
                windows[j] = _aperture(image, seed, radius, options.noise_sigma)
            initial, status = windows[j]
            window = copy(initial)
        if window is not None:
            fields['background'][j] = window.background
            fields['noise_sigma'][j] = window.noise
            fields['intensity'][j] = window.intensity
            fields['prominence'][j] = window.prominence
            fields['width_px'][j] = window.width
            fields['snr'][j] = window.snr
            fields['support_pixels'][j] = window.support
            fields['bright_regions'][j] = window.regions
        if status == 'success' and options.min_snr is not None:
            if not np.isfinite(window.snr):
                status = 'noise_unknown'
            elif window.snr < options.min_snr:
                status = 'low_snr'
        if status == 'success' and options.min_support is not None and window.support < options.min_support:
            status = 'low_support'
        if status == 'success':
            if joint is None:
                center, se, status = _refine(image, seed, radius, window, options)
            else:
                center = joint.components[i, :2]
                se = joint.center_error(i, window.noise)
                window.fit_score = joint.score
                if options.min_fit_score is not None and joint.score < options.min_fit_score:
                    status = 'poor_fit'
                elif se is not None and np.any(se >= radius):
                    status = 'imprecise'
            fields['fit_score'][j] = window.fit_score
            if center is not None:
                fields['displacement_px'][j] = center - seed
            if se is not None:
                fields['center_se_px'][j] = se
            if status == 'success':
                fields['centers'][j] = center
                if options.method == 'disk_edge':
                    fields['disk_radius_px'][j] = window.disk_radius
        fields['status'][j] = status


def _measure_pattern(image, coords, radii, options, fields, synthetic=None, *, windows=None):
    """Fill one local table without changing row identities on rejection."""
    status = fields['status']
    outside = np.any((coords < 0) | (coords >= image.shape), axis=1)
    status[outside] = 'outside'
    status[~np.isfinite(coords).all(axis=1)] = 'invalid_seed'
    if synthetic is not None:
        status[synthetic] = 'synthetic'
    eligible = status == 'masked'
    if options.overlap == 'joint':
        groups = _disk_groups(coords, radii, eligible)
    else:
        groups = (np.flatnonzero(eligible),)
    for ids in groups:
        _measure_group(image, coords, radii, options, fields, ids, windows)

    # Distinct rows can converge to the same spot. Do not count it twice
    # as independent evidence or select one identity based on input order.
    valid = np.flatnonzero(fields['status'] == 'success')
    if len(valid) > 1:
        tree = cKDTree(fields['centers'][valid])
        neighbors = tree.query_ball_point(tree.data, _CENTER_TOLERANCE_PX, return_length=True)
        ambiguous = valid[neighbors > 1]
        fields['centers'][ambiguous] = np.nan
        if options.method == 'disk_edge':
            fields['disk_radius_px'][ambiguous] = np.nan
        fields['status'][ambiguous] = 'coincident'


def _support_threshold(value):
    if value is not None and (isinstance(value, bool) or not isinstance(value, Integral) or value < 1):
        raise ValueError('min_support must be a positive integer number of connected pixels.')
    return value


def _score_threshold(value, method):
    if value is None:
        return None
    if method not in ('gaussian_background', 'template', 'disk_edge'):
        raise ValueError("min_fit_score requires 'gaussian_background', 'template' or 'disk_edge'.")
    value = _finite_peak_scalar(value, 'min_fit_score', nonnegative=True)
    if value > 1:
        raise ValueError('min_fit_score must be between 0 and 1.')
    return value


def _measurement_options(r, method, *, legacy_center, iterations=1, max_shift=None, min_snr=None,
                         noise_sigma=None, template=None, min_fit_score=None, min_support=None,
                         overlap='independent', max_group_size=4, disk_radius=None):
    """Validate one local estimator and prepare its fixed template once."""
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError(f'method must be one of {_METHODS}.')
    edge = method == 'disk_edge'
    if disk_radius is not None:
        if not edge:
            raise ValueError("disk_radius requires method='disk_edge'.")
        disk_radius = _finite_peak_scalar(disk_radius, 'disk_radius', positive=True)
        if disk_radius < 1.5 or np.any(np.asarray(r, dtype=float) <= disk_radius):
            raise ValueError('disk_radius must be at least 1.5 pixels and smaller than each window r.')
    if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
        raise ValueError('iterations must be a positive integer.')
    if not isinstance(overlap, str) or overlap not in ('independent', 'joint'):
        raise ValueError("overlap must be 'independent' or 'joint'.")
    joint = overlap == 'joint'
    if joint and method not in ('gaussian_background', 'template'):
        raise ValueError("overlap='joint' requires method='gaussian_background' or 'template'.")
    if joint and iterations != 1:
        raise ValueError("Use iterations=1 with overlap='joint'; joint fits use a fixed disk union.")
    if (isinstance(max_group_size, bool) or not isinstance(max_group_size, Integral)
            or max_group_size < 2):
        raise ValueError('max_group_size must be an integer of at least 2.')
    if noise_sigma is not None:
        noise_sigma = _finite_peak_scalar(noise_sigma, 'noise_sigma', positive=True)
    if max_shift is not None:
        max_shift = _finite_peak_scalar(max_shift, 'max_shift', positive=True)
    if min_snr is not None:
        min_snr = _finite_peak_scalar(min_snr, 'min_snr', nonnegative=True)
    if (template is not None) != (method == 'template'):
        raise ValueError("Supply template exactly when method='template'.")
    if template is not None:
        template = _template_coefficients(template)
    return _Options(method, iterations, max_shift, noise_sigma, min_snr,
                    _score_threshold(min_fit_score, method), _support_threshold(min_support),
                    template, legacy_center, overlap, int(max_group_size), disk_radius)


def _measurement_tables(array, ref_coords, real_mask, synthetic_mask, progress):
    """Return shared, indexed or ragged seeds and their measurement masks."""
    if not isinstance(progress, (bool, np.bool_)):
        raise TypeError('progress must be boolean.')
    if array.dtype.kind not in 'biuf':
        raise ValueError('Peak measurements require real-valued detector intensities.')
    shape = array.shape[:-2]
    processed = np.ones(shape, dtype=bool)
    if isinstance(ref_coords, PeakScanResult):
        if (ref_coords.scan_shape != shape
                or tuple(ref_coords.metadata['pattern_shape']) != array.shape[-2:]):
            raise ValueError('PeakScanResult scan and pattern shapes must match the data.')
        if ref_coords.metadata['coordinate_unit_mode'] != 'pixels':
            raise ValueError("PeakScanResult must use coords_units='pixels' for refinement.")
        processed &= ref_coords.processed_mask
        synthetic_mask = ref_coords.synthetic_mask
        ref_coords = ref_coords.coords
    tables, layout, ragged, real_mask = _peak_table_plan(shape, ref_coords, 'ref_coords', real_mask)
    if real_mask is not None:
        processed &= real_mask
    return tables, layout, ragged, processed, synthetic_mask


def _allocate_fields(shape, count, options, return_details):
    """Allocate a dense stack, or object tables for variable peak counts."""
    joint = options.overlap == 'joint'
    edge = options.method == 'disk_edge'
    if count is None:
        names = (*_SCALARS, *_VECTORS, 'status') if return_details else ('centers',)
        if joint and return_details:
            names += _GROUP_FIELDS
        if edge and return_details:
            names += ('disk_radius_px',)
        arrays = {name: np.empty(shape, dtype=object) for name in names}
    else:
        arrays = (_measurement_arrays((*shape, count), joint, edge) if return_details
                  else {'centers': np.full((*shape, count, 2), np.nan)})
    return arrays


def _measurement_result(arrays, processed, pattern_shape, options, **geometry):
    settings = dict(iterations=int(options.iterations), max_shift=options.max_shift,
                    noise_sigma=options.noise_sigma, min_snr=options.min_snr,
                    min_fit_score=options.min_fit_score, min_support=options.min_support,
                    overlap=options.overlap, max_group_size=options.max_group_size)
    if options.method == 'disk_edge':
        settings['disk_radius'] = options.disk_radius
    return PeakMeasurements(**arrays, processed_mask=processed, pattern_shape=pattern_shape,
                            settings=settings, method=options.method, **geometry)


def _measure_centers(array, r, ref_coords, method, *, legacy_center, real_mask=None,
                     return_details=False, iterations=1, max_shift=None, min_snr=None,
                     noise_sigma=None, template=None, progress=False, synthetic_mask=None,
                     min_fit_score=None, min_support=None, overlap='independent', max_group_size=4,
                     disk_radius=None,
                     real_units=None, real_conv_factor=None, real_origin=(0., 0.)):
    """Route one image or a scan through the same bounded local measurement."""
    if not isinstance(return_details, (bool, np.bool_)):
        raise TypeError('return_details must be boolean.')
    options = _measurement_options(
        r, method, legacy_center=legacy_center, iterations=iterations, max_shift=max_shift,
        min_snr=min_snr, noise_sigma=noise_sigma, template=template, min_fit_score=min_fit_score,
        min_support=min_support, overlap=overlap, max_group_size=max_group_size, disk_radius=disk_radius,
    )
    tables, layout, ragged, processed, synthetic_mask = _measurement_tables(
        array, ref_coords, real_mask, synthetic_mask, progress,
    )
    shape = processed.shape
    edge = method == 'disk_edge'
    joint = overlap == 'joint'
    count = None if ragged else tables.shape[-2]
    if not ragged:
        radii = _peak_radii(r, count)
    arrays = _allocate_fields(shape, count, options, return_details)

    for index in tqdm(np.ndindex(shape), total=prod(shape), disable=not progress,
                      desc='Measuring peaks'):
        coords = _peak_pixels(tables[index] if layout else tables).astype(float, copy=False)
        if ragged:
            radii = _peak_radii(r, len(coords))
        if ragged or not return_details:
            local = _measurement_arrays((len(coords),), joint, edge)
        else:
            local = {key: values[index] for key, values in arrays.items()}
        if return_details:
            local['seeds'][:] = coords
            local['radii_px'][:] = radii
        if processed[index]:
            synthetic = None if synthetic_mask is None else synthetic_mask[index]
            _measure_pattern(array[index], coords, radii, options, local, synthetic)
        elif not return_details:
            local['centers'].fill(0)  # Historical masked coordinates-only convention.
        if ragged or not return_details:
            for key in arrays:
                arrays[key][index] = local[key]
    if not return_details:
        return arrays['centers'].tolist() if ragged else arrays['centers']
    return _measurement_result(arrays, processed, array.shape[-2:], options,
                               real_units=real_units, real_conv_factor=real_conv_factor,
                               real_origin=real_origin)



@dataclass(slots=True)
class _MeasurementSelection:
    """Filter one measurement table at a time, preserving rejected row numbers."""

    result: PeakMeasurements
    min_snr: float | None
    min_fit_score: float | None
    min_support: int | None
    weighting: str | None

    def at(self, index, *, details=False):
        data = self.result
        centers = data.centers[index]
        snr = data.snr[index]
        status = data.status[index]
        keep = status == 'success'
        reasons = status.copy() if details else None
        if self.min_snr is not None:
            if details:
                reasons[keep & ~np.isfinite(snr)] = 'noise_unknown'
                reasons[keep & np.isfinite(snr) & (snr < self.min_snr)] = 'low_snr'
            keep &= np.isfinite(snr) & (snr >= self.min_snr)
        if self.min_support is not None:
            enough = data.support_pixels[index] >= self.min_support
            if details:
                reasons[keep & ~enough] = 'low_support'
            keep &= enough
        if self.min_fit_score is not None:
            scores = data.fit_score[index]
            enough = np.isfinite(scores) & (scores >= self.min_fit_score)
            if details:
                reasons[keep & ~enough] = 'poor_fit'
            keep &= enough
        weights = None
        if self.weighting == 'intensity':
            weights = data.intensity[index]
        elif self.weighting == 'inverse_variance':
            errors = data.center_se_px[index]
            with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
                weights = 2. / (errors**2).sum(axis=-1)
            weights[~(errors > 0).all(axis=-1)] = np.nan
        if weights is not None:
            available = np.isfinite(weights) & (weights > 0)
            if details:
                reasons[keep & ~available] = 'invalid_weight'
            keep &= available
            weights = np.where(keep, weights, np.nan)
        # Never fall back to an unweighted fit when no usable weight remains.
        if not keep.all():
            centers = np.where(keep[:, None], centers, np.nan)
        info = None
        if details:
            info = dict(measurement_status=reasons, measurement_rejected_indices=np.flatnonzero(~keep),
                        measurement_snr=snr.copy(), measurement_fit_score=data.fit_score[index].copy(),
                        measurement_support_pixels=data.support_pixels[index].copy(),
                        measurement_weights=weights,
                        center_se_px=data.center_se_px[index].copy())
        return centers, weights, info

    def mean_reference(self, reference_mask):
        """Average usable rows only; missing everywhere stays missing."""
        shape = self.result.centers.shape[-2:]
        sums = np.zeros(shape)
        counts = np.zeros((len(sums), 1), dtype=int)
        for index in zip(*np.nonzero(reference_mask)):
            rows = self.at(index)[0]
            valid = np.isfinite(rows).all(axis=-1)
            sums[valid] += rows[valid]
            counts[valid] += 1
        return np.divide(sums, counts, where=counts > 0, out=np.full(shape, np.nan))


def _strain_measurements(centers, scan_shape, pattern_shape, peak_units, min_snr,
                         min_fit_score, min_support, weighting, intensity_array):
    """Validate structured inputs before entering the strain scan loop."""
    if not isinstance(centers, PeakMeasurements):
        if any(v is not None for v in (min_snr, min_support, weighting, min_fit_score)):
            raise ValueError('min_snr, min_support, min_fit_score and weighting require centers from '
                             'get_centers(return_details=True).')
        return None
    if peak_units != 'pixels':
        raise ValueError("PeakMeasurements are detector pixels; use peak_units='pixels'.")
    centers._checked_centers(scan_shape, pattern_shape)
    if min_snr is not None:
        min_snr = _finite_peak_scalar(min_snr, 'min_snr', nonnegative=True)
    if weighting is not None:
        if not isinstance(weighting, str) or weighting not in ('intensity', 'inverse_variance'):
            raise ValueError("weighting must be None, 'intensity' or 'inverse_variance'.")
        if intensity_array is not None:
            raise ValueError('Use either weighting or intensity_array, not both.')
        if (weighting == 'inverse_variance'
                and centers.method not in ('background_com', 'gaussian_background', 'template', 'disk_edge')):
            raise ValueError("inverse_variance requires center errors. Use method='gaussian_background', "
                             "'template', 'disk_edge' or 'background_com' in get_centers.")
    return _MeasurementSelection(centers, min_snr, _score_threshold(min_fit_score, centers.method),
                                 _support_threshold(min_support), weighting)
