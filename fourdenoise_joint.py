"""Simultaneous subpixel fitting on the union of overlapping detector disks."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def _disk_groups(seeds, radii, eligible):
    """Connected components of strictly overlapping disks, in original row order."""
    rows = np.flatnonzero(eligible)
    if not rows.size:
        return
    coords = seeds[rows]
    tree = cKDTree(coords)
    max_radius = radii[rows].max()
    seen = np.zeros(len(rows), bool)
    for first in range(len(rows)):
        if seen[first]:
            continue
        seen[first] = True
        stack = [first]
        group = []
        while stack:
            i = stack.pop()
            group.append(rows[i])
            ri = radii[rows[i]]
            for j in tree.query_ball_point(coords[i], ri + max_radius):
                if seen[j]:
                    continue
                gap = coords[i] - coords[j]
                if gap @ gap < (ri + radii[rows[j]])**2:
                    seen[j] = True
                    stack.append(j)
        yield np.array(sorted(group), dtype=int)


def _parameter_errors(fit, indices, relative_noise, *, with_sensitivity=False):
    """Propagate local noise and HC3 residuals through the full model Jacobian.

    Return the larger per-parameter estimate. Fitting offsets, all neighboring
    spots and the background together preserves nuisance-parameter correlations
    in the marginal errors, but does not make adjacent centers independent.
    """
    u, singular, vh = np.linalg.svd(fit.jac, full_matrices=False)
    if singular[-1] <= 1e-8 * singular[0]:
        return None
    influence = (vh[:, indices].T / singular) @ u.T
    leverage = (u**2).sum(axis=1)
    adjusted = fit.fun / np.maximum(1. - leverage, 1e-8)
    sensitivity = np.linalg.norm(influence, axis=1)
    errors = np.maximum(sensitivity * relative_noise, np.linalg.norm(influence * adjusted, axis=1))
    return (errors, sensitivity) if with_sensitivity else errors


def _profile(coords, peak, template):
    """Evaluate a single component in detector pixels without a background."""
    offsets = coords - peak[:2]
    if template is None:
        return peak[2] * np.exp(-.5 * np.sum((offsets / peak[3:])**2, axis=-1))
    origin = (np.array(template.shape) - 1.) / 2
    return peak[2] * map_coordinates(template, (offsets + origin).T, order=3,
                                    mode='constant', prefilter=False)


@dataclass(slots=True)
class _JointFit:
    components: np.ndarray
    template: np.ndarray | None
    errors: np.ndarray
    sensitivity: np.ndarray
    score: float
    delta_bic: float

    def center_error(self, i, local_noise):
        """Do not assign a near-perfect residual more precision than the detector allows."""
        if not np.isfinite(local_noise):
            return None
        return np.maximum(self.errors[i], self.sensitivity[i] * local_noise)

    def neighbors(self, i, positions):
        """Contribution of all other components, evaluated only at requested pixels."""
        total = np.zeros(len(positions))
        for j, peak in enumerate(self.components):
            if j != i:
                total += _profile(positions, peak, self.template)
        return total


def _union_pixels(image, centers, radii):
    """Collect each measured detector pixel in the disk union exactly once."""
    lo = np.maximum(0, np.ceil((centers - radii[:, None]).min(axis=0))).astype(int)
    hi = np.minimum(image.shape, np.floor((centers + radii[:, None]).max(axis=0)) + 1).astype(int)
    y, x = np.ogrid[lo[0]:hi[0], lo[1]:hi[1]]
    mask = np.zeros(hi - lo, dtype=bool)
    for (ky, kx), radius in zip(centers, radii):
        mask |= (y - ky)**2 + (x - kx)**2 <= radius**2
    positions = np.column_stack(np.nonzero(mask)) + lo
    return positions.astype(float), image[tuple(positions.T)].astype(float)


def _solve_group(positions, pixels, plane, seeds, radii, template, initial=None):
    """Optimize independent positive components plus one shared background plane."""
    n = len(seeds)
    stride = 5 if template is None else 3
    lower = np.zeros((n, stride))
    upper = np.full_like(lower, np.inf)
    lower[:, :2] = seeds - radii[:, None]
    upper[:, :2] = seeds + radii[:, None]
    if template is None:
        lower[:, 3:] = .35
        upper[:, 3:] = radii[:, None]
    if initial is None:
        initial = np.zeros_like(lower)
        initial[:, :2] = seeds
        nearest = cdist(seeds, positions).argmin(axis=1)
        initial[:, 2] = np.maximum(.1, pixels[nearest])
        if template is None:
            initial[:, 3:] = np.minimum(1.15, .75 * radii[:, None])
    guess = np.r_[np.clip(initial, lower, upper).ravel(), np.zeros(3)]
    bounds = (np.r_[lower.ravel(), [-np.inf]*3], np.r_[upper.ravel(), [np.inf]*3])

    def residual(params):
        result = plane @ params[-3:] - pixels
        for peak in params[:-3].reshape(n, stride):
            result += _profile(positions, peak, template)
        return result

    def gaussian_jacobian(params):
        jac = np.empty((len(positions), len(params)))
        for i, peak in enumerate(params[:-3].reshape(n, stride)):
            delta = (positions - peak[:2]) / peak[3:]
            shape = np.exp(-.5 * (delta**2).sum(axis=1))
            grad = peak[2] * shape[:, None] * delta / peak[3:]
            jac[:, i*stride:(i+1)*stride] = np.column_stack((grad, shape, grad * delta))
        jac[:, -3:] = plane
        return jac

    return least_squares(residual, guess, bounds=bounds, max_nfev=120,
                         jac=gaussian_jacobian if template is None else '2-point')


def _template_mismatch(fit, positions, peaks, noise):
    """Check for residuals consistent with a shared template shape error.

    Fractional width derivatives are offsets times center derivatives.
    Project out the parameters already fitted. Test each axis, a common
    width change and an aspect-ratio change. Require both a substantial
    (>10%) first-order change and evidence above five noise scales. This
    is a guard, not a calibrated hypothesis test.
    """
    dilation = np.zeros_like(positions)
    for i, peak in enumerate(peaks):
        gradient = fit.jac[:, 3*i:3*i+2]
        dilation += (positions - peak[:2]) * gradient
    dilation -= fit.jac @ np.linalg.lstsq(fit.jac, dilation, rcond=None)[0]
    dy, dx = dilation.T
    directions = np.stack((dy, dx, dy + dx, dy - dx))
    length = np.linalg.norm(directions, axis=1)
    # Compare before division to handle unidentifiable (zero) directions.
    threshold = length * np.maximum(.10 * length, 5. * noise)
    return np.any(np.abs(directions @ fit.fun) > threshold)


def _fit_group(image, seeds, radii, template, noise_sigma, max_shift):
    """Fit one connected group or report why its identities cannot be trusted.

    Compare with one fewer component on exactly the same pixels, trying
    each component omission. A simpler model is allowed to recenter. The
    score is the BIC improvement over the best reduced fit; it is not a
    probability of resolving individual reflections. For two templates
    also require improvement over one Gaussian of adjustable widths.
    """
    stride = 5 if template is None else 3
    n = len(seeds)
    if (radii <= .35).any():
        return None, 'too_few_pixels'
    pairwise = cdist(seeds, seeds)
    np.fill_diagonal(pairwise, np.inf)
    if np.min(pairwise) <= .001:
        return None, 'coincident'
    positions, values = _union_pixels(image, seeds, radii)
    if len(values) <= n * stride + 3:
        return None, 'too_few_pixels'
    if not np.isfinite(values).all():
        return None, 'nonfinite'
    with np.errstate(over='ignore'):
        scale = np.ptp(values)
    if not np.isfinite(scale):
        return None, 'nonfinite'
    if scale == 0:
        return None, 'flat'
    pixels = (values - np.median(values)) / scale
    plane = np.column_stack((np.ones(len(values)), (positions - positions.mean(axis=0)) / radii.max()))
    null = pixels - plane @ np.linalg.lstsq(plane, pixels, rcond=None)[0]
    null_cost = null @ null
    if null_cost <= np.finfo(float).eps * (pixels @ pixels):
        return None, 'no_signal'
    try:
        fit = _solve_group(positions, pixels, plane, seeds, radii, template)
        if not fit.success:
            return None, 'fit_failed'
        if fit.active_mask.any():
            return None, 'fit_boundary'
        peaks = fit.x[:-3].reshape(n, stride).copy()
        centers = peaks[:, :2]
        if np.any(centers < 0) or np.any(centers >= image.shape):
            return None, 'outside'
        limit = radii if max_shift is None else np.minimum(radii, max_shift)
        distance = cdist(centers, seeds)
        if np.any(distance.diagonal() > limit + 1e-10):
            return None, 'shift_limit'
        # Keep row identities; never resolve a swap or a tie by input order.
        own = distance.diagonal().copy()
        np.fill_diagonal(distance, np.inf)
        if np.any(own + .001 >= distance.min(axis=1)):
            return None, 'ambiguous_group'

        rss = 2 * fit.cost
        known = noise_sigma is not None
        residual_noise = np.sqrt(rss / (len(values) - len(fit.x)))
        if known:
            # An arbitrarily small declared noise cannot buy precision
            # below floating-point resolution in the normalized fit.
            with np.errstate(over='ignore', under='ignore'):
                noise = max(noise_sigma / scale, np.finfo(float).eps)
            if noise > np.sqrt(np.finfo(float).max):
                return None, 'unresolved_group'
        else:
            noise = residual_noise
        if template is not None and _template_mismatch(fit, positions, peaks, max(noise, residual_noise)):
            return None, 'template_mismatch'
        # Avoid division by zero in model comparisons on noiseless data.
        floor = np.finfo(float).eps * max(1., null_cost)
        reduced = np.inf
        for j in range(n):
            take = np.arange(n) != j
            simpler = _solve_group(positions, pixels, plane, seeds[take], radii[take],
                                    template, peaks[take])
            if not simpler.success:
                return None, 'fit_failed'
            reduced = min(reduced, 2 * simpler.cost)
        def bic_gain(smaller_rss, extra_parameters):
            improvement = ((smaller_rss - rss) / noise**2 if known else
                           len(values) * np.log(max(smaller_rss, floor) / max(rss, floor)))
            return improvement - extra_parameters * np.log(len(values))

        delta_bic = bic_gain(reduced, stride)
        if template is not None and n == 2 and delta_bic > 0:
            # Two mismatched templates can mimic one broad reflection.
            # A single free-width Gaussian has five non-background
            # parameters, versus six for a pair of shifted templates.
            single = _solve_group(positions, pixels, plane, seeds.mean(axis=0, keepdims=True),
                                  np.array([radii.max()]), None)
            if not single.success:
                return None, 'fit_failed'
            delta_bic = min(delta_bic, bic_gain(2 * single.cost, 1))
        if not np.isfinite(delta_bic) or delta_bic <= 0:
            return None, 'unresolved_group'

        indices = (np.arange(n)[:, None] * stride + np.arange(3)).ravel()
        uncertainty = _parameter_errors(fit, indices, noise, with_sensitivity=True)
        if uncertainty is None:
            return None, 'singular_fit'
        errors, sensitivity = uncertainty
        errors = errors.reshape(n, 3)
        # A bright neighbor alone must not establish a second reflection.
        if not np.isfinite(errors).all() or np.any(peaks[:, 2] <= 3 * errors[:, 2]):
            return None, 'unresolved_group'
        sep = cdist(centers, centers)
        np.fill_diagonal(sep, np.inf)
        precision = errors[:, :2].max(axis=1)
        if np.any(precision >= radii) or np.any(2 * (precision[:, None] + precision) >= sep):
            return None, 'imprecise'
        peaks[:, 2] *= scale
        return _JointFit(peaks, template, errors[:, :2], sensitivity.reshape(n, 3)[:, :2] / scale,
                         max(0., 1. - rss / null_cost), float(delta_bic)), 'success'
    except (RuntimeError, FloatingPointError, np.linalg.LinAlgError):
        return None, 'fit_failed'
