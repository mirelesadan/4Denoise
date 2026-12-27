"""Reference estimation and comparison for scans of indexed peak coordinates."""

from dataclasses import dataclass
from numbers import Integral, Real
import warnings

import numpy as np

from fourdenoise_axes import _require_pattern_axes
from fourdenoise_localization import _strain_measurements
from fourdenoise_peaks import _peak_layout


_COMPONENTS = ('exx', 'eyy', 'exy', 'erot')


def _component(name):
    if not isinstance(name, str) or name not in _COMPONENTS:
        raise ValueError(f'component must be one of {_COMPONENTS}.')
    return name


def _se_array(value, shape, name):
    """Expand isotropic or paired uncertainties, not accidental axis broadcasts."""
    if value is None:
        return None
    a = np.asarray(value)
    if a.dtype.kind not in 'iuf' or a.shape not in ((), (2,), shape[-2:], shape):
        raise ValueError(f'{name} must be scalar, (Ky, Kx), {shape[-2:]} or {shape}.')
    if np.isinf(a).any() or (a < 0).any():
        raise ValueError(f'{name} must be nonnegative and finite, or NaN if unknown.')
    return np.broadcast_to(a.astype(float, copy=False), shape)


def _check_reference_units(data, peak_units):
    _require_pattern_axes(data.axis_names, 'get_strain_reference')
    if data.is_polar or data.ndim not in (3, 4):
        raise ValueError('Reference estimation requires Cartesian peaks on a 3D stack or 4D scan.')
    if not isinstance(peak_units, str) or peak_units not in ('pixels', 'calibrated'):
        raise ValueError("peak_units must be 'pixels' or 'calibrated'.")
    if peak_units == 'calibrated' and (
            data.reciprocal_units is None or data.reciprocal_conv_factor is None):
        raise ValueError('Calibrated reference peaks require reciprocal_units and reciprocal_conv_factor.')


def _estimate(points, method, weights=None):
    """Reduce rows of shape (..., observations, peaks, 2), retaining peak slots."""
    valid = np.isfinite(points).all(axis=-1)
    clean = np.where(valid[..., None], points, 0.)
    if method in ('median', 'robust_mean'):
        # Entirely unavailable reflections keep a NaN row, including in resamples.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
            center = np.nanmedian(np.where(valid[..., None], points, np.nan), axis=-3)
            if method == 'median':
                return center
            distances = np.linalg.norm(points - center[..., None, :, :], axis=-1)
            scale = np.nanmedian(np.where(valid, distances, np.nan), axis=-2)
        # A majority of exactly coincident points should anchor the estimate.
        floor = np.finfo(float).eps * np.maximum(1., np.abs(center).max(axis=-1))
        cutoff = 1.5 * np.maximum(scale, floor)
        for _ in range(25):
            distance = np.linalg.norm(points - center[..., None, :, :], axis=-1)
            weight = np.minimum(1., cutoff[..., None, :] / np.maximum(distance, floor[..., None, :]))
            updated = _weighted_center(clean, np.where(valid, weight, 0.))
            if np.allclose(center, updated, atol=1e-12, rtol=1e-12, equal_nan=True):
                break
            center = updated
        return updated
    return _weighted_center(clean, valid if weights is None else np.where(valid, weights, 0.))


def _weighted_center(points, weights):
    total = weights.sum(axis=-2)[..., None]
    numerator = (points * weights[..., None]).sum(axis=-3)
    return np.divide(numerator, total, out=np.full_like(numerator, np.nan), where=total > 0)


def _reference_se(values, method, weights, counts):
    """Quantify sampling variability across scan positions, never across peaks."""
    out = np.full(values.shape[1:], np.nan)
    for k in np.flatnonzero(counts > 1):
        use = np.isfinite(values[:, k]).all(axis=1)
        xy = values[use, k]
        n = len(xy)
        if method in ('mean', 'weighted_mean'):
            w = np.ones((n, 1)) if weights is None else weights[use, k, None]
            # Subtracting the dominant row can erase all smaller weights.
            # Use prefix/suffix sums for deletions without cancellation.
            def others(a):
                empty = np.zeros_like(a[:1])
                before = np.concatenate((empty, a[:-1].cumsum(axis=0)))
                after = np.concatenate((a[:0:-1].cumsum(axis=0)[::-1], empty))
                return before + after
            estimates = others(w * xy) / others(w)
            out[k] = np.std(estimates, axis=0) * np.sqrt(n - 1)
        else:
            # Quantiles are not smooth: a delete-one jackknife can give
            # spuriously zero precision. Use a deterministic position bootstrap.
            rng = np.random.default_rng(0)
            samples = []
            batch = max(1, 65536 // n)
            for i in range(0, 256, batch):
                rows = rng.integers(n, size=(min(batch, 256 - i), n))
                samples.append(_estimate(xy[rows, None, :], method)[:, 0])
            out[k] = np.std(np.concatenate(samples), axis=0, ddof=1)
    return out


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class StrainReference:
    """Shared indexed reference from a chosen subset of scan positions.

    Use HyperData.get_strain_reference, not the constructor. Positions and
    errors are (Ky, Kx) in the specified peak units. The requested mask and
    contributing_mask distinguish selection from actual support. Each row of
    observations corresponds to one entry in indices, keeping the original
    reflection order and using NaN pairs for unavailable measurements.
    counts gives usable observations per reflection, including rows below
    min_observations; those rows have NaN centers and cannot enter a fit.

    spread is the sample SD of the available coordinates. center_se estimates
    sensitivity of the estimated center to sampling those positions: delete-one
    jackknife for means, 256 deterministic bootstrap resamples for medians
    and robust means. Both require two observations. Neither establishes an
    unstrained state. observation_se records localization errors at the
    selected positions, not the whole scan. Shared perturbations use the
    errors given to get_strains for both the measurement and its reference.
    All arrays are snapshots, not references to the diffraction data.
    """

    centers: np.ndarray
    counts: np.ndarray
    spread: np.ndarray
    center_se: np.ndarray
    mask: np.ndarray
    contributing_mask: np.ndarray
    indices: np.ndarray
    observations: np.ndarray
    observation_se: np.ndarray | None
    weights: np.ndarray | None
    method: str
    min_observations: int
    peak_units: str
    pattern_shape: tuple
    reciprocal_units: str | None
    reciprocal_conv_factor: float | None
    real_units: str | None
    real_conv_factor: float | tuple | None
    real_origin: tuple
    is_cepstral: bool

    @property
    def valid_mask(self):
        """Finite rows available to the strain fitter."""
        return np.isfinite(self.centers).all(axis=-1)

    def _validate_for(self, data, peak_units):
        if self.peak_units != peak_units:
            raise ValueError(f"Reference uses peak_units={self.peak_units!r}; use matching coordinates.")
        if self.is_cepstral != data.is_cepstral:
            raise ValueError('Cannot mix cepstral and diffraction reference coordinates.')
        if peak_units == 'pixels' and self.pattern_shape != data.pattern_shape:
            raise ValueError('Pixel reference detector shape does not match the dataset.')
        if (peak_units == 'pixels' and self.reciprocal_conv_factor is not None
                and data.reciprocal_conv_factor is not None
                and (self.reciprocal_units != data.reciprocal_units or not np.isclose(
                    self.reciprocal_conv_factor, data.reciprocal_conv_factor, rtol=1e-12, atol=0.))):
            raise ValueError('Reference and dataset pixel calibration differ. Convert both sets '
                             'of peaks to matching calibrated units before fitting.')
        if peak_units == 'calibrated' and self.reciprocal_units != data.reciprocal_units:
            raise ValueError('Reference and dataset reciprocal units must match.')

    def show(self, *, axis_units='auto', figsize=(13, 4), show=True):
        """Plot selected scan positions, indexed detector coordinates and dispersion.

        Returns (figure, axes). The first panel distinguishes requested and
        contributing positions. Detector and dispersion units follow peak_units.
        """
        from fourdenoise_diagnostics import _plot_reference
        return _plot_reference(self, axis_units=axis_units, figsize=figsize, show=show)

    def __repr__(self):
        return (f'StrainReference(method={self.method!r}, positions={self.contributing_mask.sum()}, '
                f'peaks={self.valid_mask.sum()}/{len(self.counts)}, peak_units={self.peak_units!r})')


def _build_reference(data, centers, mask, *, method, min_observations, peak_units,
                     min_snr, min_fit_score, min_support, center_se, weights, selection=None):
    _check_reference_units(data, peak_units)
    methods = ('mean', 'median', 'robust_mean', 'weighted_mean')
    if not isinstance(method, str) or method not in methods:
        raise ValueError(f'method must be one of {methods}.')
    if (isinstance(min_observations, (bool, np.bool_)) or not isinstance(min_observations, Integral)
            or min_observations < 1):
        raise ValueError('min_observations must be a positive integer.')
    if selection is None:
        selection = _strain_measurements(centers, data.scan_shape, data.pattern_shape, peak_units,
                                         min_snr, min_fit_score, min_support, None, None)
    table = centers if selection is None else selection.result.centers
    table, scan = _peak_layout(table, 'centers', data.scan_shape, allow_shared=False)
    if table.dtype.kind not in 'iuf' or not table.shape[-2]:
        raise ValueError('Reference estimation requires dense, indexed peak rows, not ragged or empty '
                         'detections. Align identities first and fill missing rows with NaN.')
    if mask is None:
        mask = np.ones(scan, dtype=bool)
    else:
        mask = np.array(mask, copy=True)
        if mask.dtype.kind != 'b' or mask.shape != scan:
            raise ValueError(f'mask must be a Boolean selection of scan shape {scan}.')
    if not mask.any():
        raise ValueError('The reference mask is empty.')
    idx = mask if selection is None else mask & selection.result.processed_mask
    indices = np.argwhere(idx)
    if not len(indices):
        raise ValueError('No processed positions in the reference mask.')
    if selection is None:
        values = np.asarray(table[idx], dtype=float)
    else:
        values = np.empty((len(indices),) + table.shape[-2:])
        for j, ij in enumerate(indices):
            values[j] = selection.at(tuple(ij))[0]
    errors = _se_array(center_se, table.shape, 'center_se')
    if selection is not None and errors is None:
        errors = selection.result.center_se_px
    errors = None if errors is None else errors[idx].astype(float, copy=False)
    if weights is not None:
        if method != 'weighted_mean':
            raise ValueError("Explicit weights require method='weighted_mean'.")
        weights = np.asarray(weights)
        if weights.dtype.kind not in 'iuf' or weights.shape != table.shape[:-1]:
            raise ValueError(f'weights must have shape {table.shape[:-1]}.')
        weights = weights[idx].astype(float, copy=False)
        if (weights < 0).any() or np.isinf(weights).any():
            raise ValueError('weights must be nonnegative; use zero or NaN to exclude a peak.')
    elif method == 'weighted_mean':
        if errors is None:
            raise ValueError('weighted_mean requires explicit weights, center_se or measured localization errors.')
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            weights = 2. / (errors ** 2).sum(axis=-1)
        weights[~(errors > 0).all(axis=-1)] = np.nan

    valid = np.isfinite(values).all(axis=-1)
    if weights is not None:
        valid &= np.isfinite(weights) & (weights > 0)
        weights[~valid] = 0.
        maximum = weights.max(axis=0)
        weights /= np.where(maximum > 0, maximum, 1.)
    values[~valid] = np.nan
    counts = valid.sum(axis=0)
    accepted = counts >= min_observations
    if not accepted.any():
        raise ValueError('No usable reference rows meet min_observations after filtering.')
    contributing = (valid & accepted).any(axis=1)
    used = np.zeros_like(mask)
    used[idx] = contributing
    estimate = _estimate(values, method, weights)
    estimate[~accepted] = np.nan
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Degrees of freedom', category=RuntimeWarning)
        spread = np.nanstd(values, axis=0, ddof=1)
    se = _reference_se(values, method, weights, counts)
    se[~accepted] = np.nan
    if errors is not None:
        errors[~valid] = np.nan
    result = StrainReference(
        estimate, counts, spread, se, mask, used, indices, values, errors, weights,
        method, int(min_observations), peak_units, data.pattern_shape,
        data.reciprocal_units, data.reciprocal_conv_factor, data.real_units,
        data.real_conv_factor, data.real_origin, data.is_cepstral,
    )
    for item in (estimate, counts, spread, se, mask, used, indices, values, errors, weights):
        if item is not None:
            item.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class ReferenceSensitivity:
    """Fits for alternative zero-strain regions, in the supplied order.

    The first region is the baseline. References and results retain their
    own support; comparisons always use the common finite scan positions.
    The differences reflect reference choice, not a calibration of accuracy.
    """

    references: tuple
    results: tuple

    @property
    def common_mask(self):
        """Positions fitted successfully with every candidate reference."""
        return np.logical_and.reduce([s.valid_mask for s in self.results])

    def compare(self, component='exx', *, zero_tolerance=0.):
        """Compare each reference with the first on exactly the same positions.

        Returns arrays indexed by candidate, including the baseline. 'offset'
        is the mean signed difference. 'spatial_rms' is the RMS remaining
        after removing that offset. 'difference', 'centered_difference' and
        'sign_changed' are maps. Opposite signs must both be farther from
        zero than zero_tolerance. 'sign_change_count' excludes invalid
        positions and numerical zeros (within 64 machine epsilons).
        'span' is the full range across all regions at each position.
        'sign_disagreement' and 'sign_disagreement_count' test whether any
        two regions disagree, even when the baseline is near zero. These
        summaries are independent of the baseline order. For rotation use
        circular differences, circular means and the shortest covering arc
        in radians; strain uses fractions, not percentage points.
        """
        _component(component)
        if (isinstance(zero_tolerance, (bool, np.bool_)) or not isinstance(zero_tolerance, Real)
                or not np.isfinite(zero_tolerance) or zero_tolerance < 0):
            raise ValueError('zero_tolerance must be finite and nonnegative.')
        common = self.common_mask
        if not common.any():
            raise ValueError('No common valid fits across the reference masks.')
        maps = np.stack([getattr(r, component) for r in self.results])
        maps[:, ~common] = np.nan
        diff = maps - maps[0]
        rotation = component == 'erot'
        if rotation:
            diff = np.arctan2(np.sin(diff), np.cos(diff))
            vector = np.exp(1j * diff[:, common]).mean(axis=1)
            offset = np.where(np.abs(vector) > 1e-12, np.angle(vector), np.nan)
        else:
            offset = diff[:, common].mean(axis=1)
        residual = diff - offset.reshape((-1,) + (1,) * common.ndim)
        if rotation:
            residual = np.arctan2(np.sin(residual), np.cos(residual))
        tolerance = max(zero_tolerance, 64 * np.finfo(float).eps)
        changed = ((maps < -tolerance) & (maps[0] > tolerance)
                   | (maps > tolerance) & (maps[0] < -tolerance))
        if rotation:
            # +/-pi is a branch cut, not a crossing of zero rotation.
            changed &= np.abs(maps - maps[0]) < np.pi
            # The complement of the largest empty angular gap is the
            # shortest arc covering all of the candidate orientations.
            ordered = np.sort(maps, axis=0)
            span = np.minimum(ordered[-1] - ordered[0],
                              2 * np.pi - np.diff(ordered, axis=0).max(axis=0))
            positive = np.where(maps > tolerance, maps, np.inf).min(axis=0)
            negative = np.where(maps < -tolerance, maps, -np.inf).max(axis=0)
            disagreement = (positive - negative) < np.pi
        else:
            low, high = maps.min(axis=0), maps.max(axis=0)
            span = high - low
            disagreement = (low < -tolerance) & (high > tolerance)
        return dict(common_mask=common, offset=offset,
                    spatial_rms=np.sqrt(np.mean(residual[:, common] ** 2, axis=1)),
                    difference=diff, centered_difference=residual, sign_changed=changed,
                    sign_change_count=changed[:, common].sum(axis=1),
                    span=span, sign_disagreement=disagreement,
                    sign_disagreement_count=int(disagreement.sum()))

    def show(self, component='exx', *, candidate=1, zero_tolerance=0.,
             axis_units='auto', figsize=None, cmap='RdBu', show=True):
        """Plot a comparison and return the Matplotlib figure and axes.

        An integer candidate selects one alternative relative to the first
        region (index 0). Use candidate='all' for the baseline, range and
        sign disagreement across every region on the common valid support.
        """
        from fourdenoise_diagnostics import _plot_reference_sensitivity
        return _plot_reference_sensitivity(self, component, candidate, zero_tolerance,
                                           axis_units, figsize, cmap, show)

    def __repr__(self):
        return (f'ReferenceSensitivity(regions={len(self.references)}, '
                f'common_fits={self.common_mask.sum()})')


def _reference_sensitivity(data, centers, masks, method, reference_options, fit_options):
    try:
        masks = tuple(masks)
    except TypeError as exc:
        raise ValueError('reference_masks must contain at least two Boolean masks.') from exc
    if len(masks) < 2:
        raise ValueError('Provide at least two reference masks; the first is the baseline.')
    if 'ref_centers' in fit_options:
        raise ValueError('reference_masks define ref_centers; do not also supply ref_centers.')
    settings = {key: fit_options[key] for key in ('min_snr', 'min_support', 'min_fit_score',
                                                 'peak_units', 'center_se') if key in fit_options}
    if reference_options is not None:
        if not isinstance(reference_options, dict):
            raise TypeError('reference_options must be a dictionary.')
        settings.update(reference_options)
    refs = tuple(data.get_strain_reference(centers, mask=mask, method=method, **settings)
                 for mask in masks)
    fits = tuple(data.get_strains(centers, ref_centers=ref, **fit_options) for ref in refs)
    return ReferenceSensitivity(refs, fits)
