"""Conditional coordinate-noise propagation for indexed or matched peaks."""

from numbers import Integral, Real
from statistics import NormalDist

import numpy as np

from fourdenoise_reference import _component, _estimate, _se_array
from fourdenoise_strain import _strain_components, _usable_weights


def _confidence_interval(result, component, level):
    """Pointwise normal intervals; use the local unwrapped branch for rotation."""
    _component(component)
    if (isinstance(level, (bool, np.bool_)) or not isinstance(level, Real)
            or not np.isfinite(level) or not 0 < level < 1):
        raise ValueError('confidence_level must be strictly between zero and one.')
    error = getattr(result, component + '_se')
    if error is None:
        raise ValueError("Request uncertainty='jackknife' or 'monte_carlo' in get_strains.")
    margin = -NormalDist().inv_cdf((1. - level) / 2.) * error
    values = getattr(result, component)
    return values - margin, values + margin


def _simulation_options(uncertainty, n_samples, random_state, center_se, reference_se,
                        reference_noise, return_samples, bootstrap_groups):
    if uncertainty is not None and (not isinstance(uncertainty, str) or
                                    uncertainty not in ('jackknife', 'monte_carlo')):
        raise ValueError("uncertainty must be None, 'jackknife' or 'monte_carlo'.")
    if not isinstance(return_samples, (bool, np.bool_)):
        raise TypeError('return_samples must be Boolean.')
    modes = ('auto', 'shared', 'fixed', 'independent', 'bootstrap')
    if not isinstance(reference_noise, str) or reference_noise not in modes:
        raise ValueError(f'reference_noise must be one of {modes}.')
    if bootstrap_groups is not None and reference_noise != 'bootstrap':
        raise ValueError("bootstrap_groups requires reference_noise='bootstrap'.")
    if uncertainty != 'monte_carlo':
        if (any(x is not None for x in (n_samples, random_state, center_se, reference_se))
                or reference_noise != 'auto' or return_samples):
            raise ValueError("Simulation options require uncertainty='monte_carlo'.")
        return None
    if n_samples is None:
        n_samples = 500
    if (isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, Integral)
            or n_samples < 2):
        raise ValueError('n_samples must be an integer >= 2.')
    if random_state is not None and (isinstance(random_state, (bool, np.bool_))
                                     or not isinstance(random_state, Integral) or random_state < 0):
        raise ValueError('random_state must be a nonnegative integer or None.')
    return int(n_samples)


def _fit_coordinates(points, center, weights, translate):
    """Apply the nominal origin, optional intercept and retained fit weights."""
    values = points - center
    if translate:
        values -= np.average(values, axis=-2, weights=weights, keepdims=True)
    if weights is not None:
        values *= np.sqrt(weights)[:, None]
    if not np.isfinite(values).all():
        raise np.linalg.LinAlgError('missing sample')
    return values


def _reference_factors(engine, reference, weights, center):
    """Factor one fixed design or a batch of uncertain designs."""
    x = _fit_coordinates(reference, center, weights, engine.fit_translation)
    u, singular, vh = np.linalg.svd(x, full_matrices=False)
    limit = min(engine.max_condition_number, 1. / (np.finfo(float).eps * max(x.shape[-2:])))
    if np.any(singular[..., 0] > limit * singular[..., 1]) or np.any(singular[..., 1] <= 0):
        raise np.linalg.LinAlgError('rank or conditioning')
    return u, singular[..., None, :], vh


def _perturbed_transforms(engine, factors, measured, weights, center):
    """Use the same weighted least squares, rejecting the entire batch on failure."""
    y = _fit_coordinates(measured, center, weights, engine.fit_translation)
    u, singular, vh = factors
    matrices = (y.swapaxes(-1, -2) @ u / singular) @ vh
    if not np.isfinite(matrices).all() or np.any(np.linalg.det(matrices) <= np.finfo(float).eps):
        raise np.linalg.LinAlgError('singular or reflected sample')
    return matrices


def _resolved_mode(mode, reference, reference_se):
    if mode == 'auto':
        if reference_se is not None:
            return 'independent'
        return 'shared' if reference is not None else 'fixed'
    if mode in ('shared', 'bootstrap') and reference is None:
        raise ValueError(f"reference_noise={mode!r} requires a StrainReference.")
    if mode != 'independent' and reference_se is not None:
        raise ValueError("reference_se requires reference_noise='auto' or 'independent'.")
    return mode


def _noise_seed(seed, position):
    # Fixed pattern IDs, not loop order: applying a real-space mask must
    # never alter another pattern's noise. Reserve stream 0 for the reference.
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(int(position) + 1,)))


def _shared_draws(ref, centers, errors, seed, n, shape):
    """Use identical coordinate draws on both sides for reference contributors.

    Recreate a pattern's normal sequence inside the scan loop instead of
    retaining a samples-by-scan-by-peaks copy of the measurement noise.
    """
    if centers.dtype == object or ref.mask.shape != shape or centers.shape[-2:] != ref.centers.shape:
        raise ValueError("Shared reference requires the same dense scan and peak rows. "
                         "For another measurement use reference_noise='independent' or 'fixed'.")
    valid = ref.valid_mask
    available = np.isfinite(ref.observations).all(axis=-1)
    samples = np.zeros((n,) + ref.centers.shape)
    linear = ref.method in ('mean', 'weighted_mean')
    generators = []
    for j, position in enumerate(ref.indices):
        index = tuple(position)
        values = ref.observations[j]
        good = available[j] & valid
        if not np.array_equal(centers[index][good], values[good]):
            raise ValueError("Reference contributors differ from centers. Rebuild the reference or use "
                             "reference_noise='independent' or 'fixed'.")
        generator = _noise_seed(seed, np.ravel_multi_index(index, shape))
        if linear:
            # Only one contributor's noise is live at a time. Accumulate
            # perturbations rather than summing large detector offsets.
            scale = np.where(good[:, None], errors[index], 0.)
            if ref.weights is not None:
                scale *= ref.weights[j, :, None]
            samples += scale * generator.standard_normal(samples.shape)
        else:
            generators.append(generator)
    if linear:
        totals = ref.counts if ref.weights is None else ref.weights.sum(axis=0)
        samples /= np.where(valid, totals, 1.)[:, None]
        samples += ref.centers
        return samples
    se = errors[tuple(ref.indices.T)]
    missing = np.any(available & ~np.isfinite(se).all(axis=-1), axis=0)
    valid &= ~missing
    batch = max(1, 262144 // ref.observations.size)
    for start in range(0, n, batch):
        size = min(n - start, batch)
        block = np.empty((size,) + ref.observations.shape)
        for j, generator in enumerate(generators):
            block[:, j] = (ref.observations[j] +
                           generator.standard_normal((size,) + ref.centers.shape) * se[j])
        samples[start:start + size] = _estimate(block, ref.method, ref.weights)
    samples[:, ~valid] = np.nan
    return samples


def _grouped_draws(ref, rng, samples, active, groups):
    """Resample acquisition groups, preserving the original observation weights."""
    if groups.shape != ref.mask.shape or groups.dtype.kind not in 'iu':
        raise ValueError(f'bootstrap_groups must be integer labels of reference shape {ref.mask.shape}.')
    labels = groups[tuple(ref.indices[active].T)]
    unique, group = np.unique(labels, return_inverse=True)
    count = len(unique)
    if count < 2:
        raise ValueError('Reference bootstrap requires at least two contributing groups.')
    values = ref.observations[active]
    valid = np.isfinite(values).all(axis=-1)
    totals = np.zeros((count, len(ref.counts)))
    weights = valid if ref.weights is None else ref.weights[active]
    np.add.at(totals, group, weights)
    if ref.method in ('mean', 'weighted_mean'):
        # Group totals, not averages of group means: groups need not
        # contain the same number of usable observations for each row.
        sums = np.zeros(totals.shape + (2,))
        np.add.at(sums, group, np.where(valid[..., None], values, 0.) * weights[..., None])
        batch = max(1, 262144 // sums.size)
        for start in range(0, len(samples), batch):
            size = min(len(samples) - start, batch)
            draw = rng.integers(count, size=(size, count))
            denominator = totals[draw].sum(axis=1)[..., None]
            with np.errstate(invalid='ignore'):
                samples[start:start + size] = sums[draw].sum(axis=1) / denominator
    else:
        for i in range(len(samples)):
            draw = rng.integers(count, size=count)
            multiplicity = np.bincount(draw, minlength=count)[group]
            samples[i] = _estimate(np.repeat(values, multiplicity, axis=0), ref.method)
    samples[:, (np.count_nonzero(totals, axis=0) < 2) | ~ref.valid_mask] = np.nan
    return samples


def _bootstrap_draws(ref, rng, n, groups):
    """Resample whole positions or groups, keeping their reflection rows together."""
    active = np.flatnonzero(ref.contributing_mask[tuple(ref.indices.T)])
    if len(active) < 2:
        raise ValueError('Reference bootstrap requires at least two contributing positions.')
    samples = np.empty((n,) + ref.centers.shape)
    if groups is not None:
        return _grouped_draws(ref, rng, samples, active, groups)
    batch = max(1, 262144 // ref.observations.size)
    for start in range(0, n, batch):
        size = min(n - start, batch)
        take = rng.choice(active, size=(size, len(active)))
        w = None if ref.weights is None else ref.weights[take]
        samples[start:start + size] = _estimate(ref.observations[take], ref.method, w)
    samples[:, (ref.counts < 2) | ~ref.valid_mask] = np.nan
    return samples


class _StrainSimulation:
    """Shared reference realizations and one-pattern-at-a-time error propagation."""

    def __init__(self, *, centers, measurements, reference, ref_centers, reference_shape,
                 output_shape, center_se, reference_se, reference_noise, n_samples,
                 random_state, return_samples, bootstrap_groups=None):
        self.shape = output_shape
        self.n = n_samples
        self.seed = np.random.SeedSequence(random_state).entropy
        self.mode = _resolved_mode(reference_noise, reference, reference_se)
        self.samples = None
        rng = _noise_seed(self.seed, -1)
        self.draws = None
        self.errors = None
        self.groups = None
        self._last_design = None
        if self.mode == 'bootstrap':
            if center_se is not None:
                raise ValueError('Reference bootstrap holds measurements fixed; omit center_se.')
            if bootstrap_groups is not None:
                self.groups = np.array(bootstrap_groups, copy=True)
                self.groups.setflags(write=False)
            self.draws = _bootstrap_draws(reference, rng, self.n, self.groups)
        else:
            self._coordinate_noise(centers, center_se, measurements, reference, ref_centers,
                                   reference_shape, reference_se, rng)
        if return_samples:
            self.samples = np.full((self.n,) + self.shape + (4,), np.nan)

    def _coordinate_noise(self, centers, center_se, measurements, reference, ref_centers,
                          reference_shape, reference_se, rng):
        if centers.dtype == object:
            if center_se is not None:
                self.errors = _se_array(center_se, (1, 2), 'center_se')[0]
            elif measurements is not None:
                self.errors = measurements.result.center_se_px
        elif center_se is not None:
            self.errors = _se_array(center_se, centers.shape, 'center_se')
        elif measurements is not None:
            self.errors = measurements.result.center_se_px
        if self.errors is None:
            raise ValueError('Monte Carlo requires center_se in peak units or PeakMeasurements. '
                             "Use reference_noise='bootstrap' for reference sampling alone.")
        if center_se is None and measurements.result.method not in ('background_com', 'gaussian_background',
                                                                    'template', 'disk_edge'):
            raise ValueError('This measurement method does not estimate center errors. '
                             "Supply center_se or use reference_noise='bootstrap' for the reference alone.")
        if self.mode == 'shared':
            self.draws = _shared_draws(reference, centers, self.errors, self.seed, self.n, self.shape)
        elif self.mode == 'independent':
            if reference_shape:
                raise ValueError('Independent reference errors require a single global reference.')
            if reference_se is None:
                if reference is None:
                    raise ValueError('Supply reference_se or a StrainReference with estimated center_se.')
                reference_se = reference.center_se
            errors = _se_array(reference_se, ref_centers.shape, 'reference_se')
            self.draws = ref_centers + errors * rng.standard_normal((self.n,) + ref_centers.shape)

    def _measured_errors(self, index, points):
        if self.errors is None:
            return np.zeros_like(points)
        if self.errors.ndim == 1 and self.errors.dtype != object:
            return np.broadcast_to(self.errors, points.shape)
        return self.errors[index]

    def evaluate(self, index, engine, peaks, fit, center, basis, real_frame, ewpc, components):
        """Propagate uncertainty conditional on the retained identities and weights."""
        weights = _usable_weights(fit.weights)
        active = np.ones(len(fit.reference), bool) if weights is None else weights > 0
        if weights is not None:
            weights = weights[active]
        rows = peaks.ref_indices[fit.information['matched_reference_indices'][fit.keep]][active]
        cols = peaks.measured_indices[fit.information['matched_measured_indices'][fit.keep]][active]
        se = self._measured_errors(index, peaks.measured)
        invalid = np.full(4, np.nan)
        if not np.isfinite(se[cols]).all() or np.any(se[cols] < 0):
            return invalid, 'missing_center_se'
        position = np.ravel_multi_index(np.atleast_1d(index), self.shape)
        rng = _noise_seed(self.seed, position)
        values = np.empty((self.n, 4))
        batch = max(1, 131072 // peaks.measured.size)
        try:
            # A fixed reference needs just one solve per position, even if
            # reference coordinates vary across the scan. Shared draws reuse
            # the last design only if the retained rows and weights agree.
            if self.draws is None:
                factors = _reference_factors(engine, fit.reference[active], weights, center)
            elif self.n <= batch:
                key = (rows.tobytes(), None if weights is None else weights.tobytes())
                if self._last_design is None or self._last_design[0] != key:
                    ref = self.draws[:, rows]
                    if not np.isfinite(ref).all():
                        return invalid, 'missing_reference'
                    self._last_design = key, _reference_factors(engine, ref, weights, center)
                factors = self._last_design[1]
            for start in range(0, self.n, batch):
                end = min(start + batch, self.n)
                shape = (end - start,) + peaks.measured.shape
                measured = np.broadcast_to(fit.measured[active], (end - start, len(cols), 2))
                if self.errors is not None:
                    measured = measured + se[cols] * rng.standard_normal(shape)[:, cols]
                if self.draws is not None and self.n > batch:
                    ref = self.draws[start:end, rows]
                    if not np.isfinite(ref).all():
                        return invalid, 'missing_reference'
                    factors = _reference_factors(engine, ref, weights, center)
                matrices = _perturbed_transforms(engine, factors, measured, weights, center)
                values[start:end] = _strain_components(matrices, basis, real_frame, ewpc)
        except np.linalg.LinAlgError:
            return invalid, 'invalid_refit'
        if not np.isfinite(values).all():
            return invalid, 'invalid_refit'
        angle_delta = values[:, 3] - components[3]
        values[:, 3] = components[3] + np.arctan2(np.sin(angle_delta), np.cos(angle_delta))
        # A pattern used as its own reference has zero physical variance.
        # Do not turn roundoff from repeated 2x2 decompositions into an SE.
        floor = 64 * np.finfo(float).eps * np.maximum(1., np.abs(components))
        constant = np.max(np.abs(values - components), axis=0) <= floor
        values[:, constant] = components[constant]
        if self.samples is not None:
            self.samples[(slice(None),) + tuple(np.atleast_1d(index))] = values
        return np.std(values - components, axis=0, ddof=1), 'success'
