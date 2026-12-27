"""Subpixel localization of isolated circular Bragg disks in detector pixels."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from fourdenoise_joint import _parameter_errors

_ANGLES = np.arange(32) * (np.pi/16.)
_NORMALS = np.column_stack((np.sin(_ANGLES), np.cos(_ANGLES)))


def _basis(coords):
    """Quadratic illumination in a fixed, dimensionless detector frame."""
    y, x = coords.T
    return np.column_stack((np.ones(len(x)), y, x, y*y, x*x, y*x))


def _solve(coords, values, plane, inside, start, lower, upper):
    # Use a smooth step across the rim. Only the rim moves with the center:
    # the plane and internal brightness terms are fixed in detector space.
    last_key = last_boundary = None

    def boundary(p):
        nonlocal last_key, last_boundary
        # Cost and Jacobian normally refer to the same rim. Cache one
        # evaluation for this fit only; a solver may reuse its input array.
        key = (p[0], p[1], p[2], p[3])
        if key != last_key:
            delta = coords - p[:2]
            distance = np.sqrt(np.sum(delta*delta, axis=1) + 1.e-14)
            t = (p[2] - distance) / p[3]
            last_boundary = delta, distance, t, ndtr(t)
            last_key = key
        return last_boundary

    def residual(p):
        return plane @ p[4:7] + (inside @ p[7:]) * boundary(p)[3] - values

    def jacobian(p):
        delta, distance, t, step = boundary(p)
        slope = np.exp(-.5*t*t) * (inside @ p[7:]) / (p[3] * np.sqrt(2*np.pi))
        return np.column_stack((delta * (slope/distance)[:, None], slope, -slope*t,
                                plane, inside * step[:, None]))

    design = np.column_stack((plane, inside * boundary(start)[3][:, None]))
    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    bounds = (np.r_[lower, np.full(len(beta), -np.inf)],
              np.r_[upper, np.full(len(beta), np.inf)])
    return least_squares(residual, np.r_[start, beta], jac=jacobian, bounds=bounds,
                         ftol=1.e-6, max_nfev=45)


def _noncircular(fit, coords, penalty):
    """Check for a large, coherent deviation of the rim from a circle.

    A missing sector can cause a confident fit to the wrong, smaller disk.
    Perturb the fitted radius by a*cos(2*theta) + b*sin(2*theta), the
    leading elliptical distortion. Keep all nuisance parameters in the
    linearized test. Do not substitute an ellipse or move the fitted center.
    """
    y, x = (coords - fit.x[:2]).T
    radial = fit.jac[:, 2] / (x*x + y*y + 1.e-14)
    design = np.column_stack((fit.jac, radial*(x*x - y*y), radial*2*x*y))
    change, rss, _, _ = np.linalg.lstsq(design, -fit.fun, rcond=None)
    # Require both evidence for two extra parameters (BIC) and a
    # practically large radial change, not just detector pixelation.
    return (rss.size > 0 and rss[0]*np.exp(2*penalty) < 2.*fit.cost
            and np.hypot(*change[-2:]) > max(.30, .08*fit.x[2]))


def _fit_disk_edge(window, seed, radius, disk_radius, shape):
    """Fit an isolated blurred disk, rejecting poorly defined or clipped rims."""
    pixels = window.pixels
    if len(pixels) < 24 or radius < 2.5:
        return None, None, 'too_few_pixels'
    values = (pixels - window.background) / window.prominence
    coords = window.positions - seed
    scale = .7 * radius if disk_radius is None else disk_radius
    basis = _basis(coords / scale)
    plane = basis[:, :3]
    lo, hi = 1.25, radius - .1
    if disk_radius is not None:
        lo, hi = max(lo, .75*scale), min(hi, 1.25*scale)
    lower = [-radius, -radius, lo, .22]
    upper = [radius, radius, hi, min(1.6, .4*radius)]
    start = [0., 0., np.clip(scale, lo, hi), .62]
    try:
        with np.errstate(under='ignore'):
            trend = plane @ np.linalg.lstsq(plane, values, rcond=None)[0]
            null_cost = np.sum((values - trend)**2)
            if null_cost <= np.finfo(float).eps * (values @ values):
                return None, None, 'no_signal'
            simple = _solve(coords, values, plane, basis[:, :1], start, lower, upper)
            varied = _solve(coords, values, plane, basis, start, lower, upper)
        # The quadratic interior must beat the uniform model on identical
        # pixels, including the BIC cost of five extra parameters. Also
        # require a larger improvement on small disks, where a gradient
        # can mimic translation. At a 3 px radius the cost must halve.
        penalty = np.log(len(values)) / len(values)
        threshold = max(np.exp(5*penalty), 1. + (3. / varied.x[2])**4)
        fit = simple
        if varied.success and (not simple.success or varied.cost * threshold < simple.cost):
            fit = varied
        if not fit.success:
            return None, None, 'fit_failed'
        window.fit_score = max(0., 1. - 2.*fit.cost / null_cost)
        offset, size, blur = fit.x[:2], fit.x[2], fit.x[3]
        center = seed + offset
        if fit.active_mask[2] or size < max(1.5, 2*blur) or fit.active_mask[3] > 0:
            return None, None, 'unresolved_edge'
        if np.any(center < size - .5) or np.any(center + size > np.asarray(shape) - .5):
            return None, None, 'clipped_edge'
        rim = offset + size * _NORMALS
        height = _basis(rim/scale)[:, :len(fit.x) - 7] @ fit.x[7:]
        if (np.mean(height > 0) < .75 or window.fit_score < .25
                or 2.*fit.cost*np.exp((len(fit.x)-3)*penalty) >= null_cost
                or np.mean(np.linalg.norm(rim, axis=1) <= radius) < .75):
            return None, None, 'weak_edge'
        if _noncircular(fit, coords, penalty):
            return None, None, 'noncircular_edge'
        se = _parameter_errors(fit, slice(2), window.noise/window.prominence)
        if se is None:
            return None, None, 'singular_fit'
        window.disk_radius = size
        return center, se, 'success'
    except (RuntimeError, FloatingPointError, np.linalg.LinAlgError):
        return None, None, 'fit_failed'
