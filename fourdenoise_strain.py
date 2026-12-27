"""Peak matching and numerical strain fitting, independent of data objects."""
from dataclasses import dataclass
from numbers import Real
import numpy as np
from scipy.linalg import polar
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def _mean_peak_coordinate(data, scan_shape, mask, *, measurement_selection=None):
    """Compute the legacy finite-row centroid without stacking a second scan."""
    if not scan_shape:
        peaks, finite = _valid_peaks(data, 'ref_centers')
        if not len(finite):
            raise ValueError('Cannot infer center from non-finite or empty peaks.')
        return peaks[finite].mean(axis=0)
    total, count = np.zeros(2), 0
    for index in np.ndindex(scan_shape):
        if mask is not None and not mask[index]:
            continue
        local = data[index] if measurement_selection is None else measurement_selection.at(index)[0]
        peaks, finite = _valid_peaks(local, 'centers')
        total += peaks[finite].sum(axis=0)
        count += len(finite)
    if count == 0:
        raise ValueError('Cannot infer center from non-finite or empty peaks.')
    return total / count


def _valid_peaks(peaks, name):
    """Validate coordinate pairs without silently flattening extra columns."""
    peaks = np.asarray(peaks, dtype=float)
    if not peaks.size:
        peaks = np.empty((0, 2))
    if peaks.ndim != 2 or peaks.shape[1] != 2:
        raise ValueError(f'Each {name} entry must have shape (n_peaks, 2) in (Ky, Kx) order.')
    return peaks, np.flatnonzero(np.isfinite(peaks).all(axis=1))


def _intensity_keep_mask(weights, percentile, clip):
    finite = np.isfinite(weights)
    if not np.any(finite):
        return finite
    if clip == 'both':
        tail = percentile / 2
        low, high = np.percentile(weights[finite], [tail, 100 - tail])
        return finite & (weights >= low) & (weights <= high)
    if clip == 'lower':
        return finite & (weights >= np.percentile(weights[finite], percentile))
    return finite & (weights <= np.percentile(weights[finite], 100 - percentile))


@dataclass(slots=True)
class _PeakSelection:
    """Local arrays and mappings back to original rows, before matching."""

    reference: np.ndarray
    measured: np.ndarray
    ref_indices: np.ndarray
    measured_indices: np.ndarray
    weights: np.ndarray | None
    filtered: np.ndarray
    reference_count: int

    @classmethod
    def prepare(cls, reference, measured, weights, *, ordered, percentile, clip,
                require_positive=False):
        reference, rows = _valid_peaks(reference, 'ref_centers')
        measured, cols = _valid_peaks(measured, 'centers')
        reference_count = len(rows)
        filtered = np.empty(0, dtype=int)
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if weights.ndim != 1:
                raise ValueError('Each intensity_array peak vector must be 1D.')
            if len(weights) == len(measured):
                weights = weights[cols]
            elif len(weights) != len(cols):
                raise ValueError('intensity_array has a peak count that does not match the measured peaks in centers.')
        if percentile is not None:
            if weights is None:
                raise ValueError('intensity_percentile requires intensity_array.')
            keep = _intensity_keep_mask(weights, percentile, clip)
            filtered = cols[~keep]
            cols, weights = cols[keep], weights[keep]
        if require_positive and weights is not None:
            # Zero-weight rows must not vote in the unweighted prediction
            # step or win a match that a contributing peak could have used.
            usable = np.isfinite(weights) & (weights > 0)
            filtered = np.union1d(filtered, cols[~usable])
            cols, weights = cols[usable], weights[usable]
        if ordered:
            # Ordered correspondence refers to original row identities, not
            # compressed row numbers after NaN or intensity filtering.
            common, _, selection = np.intersect1d(rows, cols, return_indices=True)
            rows = cols = common
            if weights is not None:
                weights = weights[selection]
        return cls(reference, measured, rows, cols, weights, filtered, reference_count)

    def details(self, info, fit):
        """Keep diagnostic snapshots independent of later edits to user inputs."""
        result = dict(info, reference=self.reference.copy(), measured=self.measured.copy(),
                      intensity_filtered_indices=self.filtered)
        if 'held_out_reference_indices' in info:
            result['held_out_reference_indices'] = self.ref_indices[info['held_out_reference_indices']]
        for name, values, mapping in (
            ('reference', self.reference, self.ref_indices), ('measured', self.measured, self.measured_indices),
        ):
            finite = np.isfinite(values).all(axis=1)
            result[f'invalid_{name}_indices'] = np.flatnonzero(~finite)
            for kind in ('matched', 'ambiguous'):
                key = f'{kind}_{name}_indices'
                result[key] = mapping[info[key]] if key in info else np.empty(0, int)
            accepted = result[f'matched_{name}_indices']
            result[f'unmatched_{name}_indices'] = np.setdiff1d(np.flatnonzero(finite), accepted)
            if fit is not None:
                result[f'inlier_{name}_indices'] = accepted[fit.keep]
                result[f'rejected_{name}_indices'] = accepted[~fit.keep]
        if fit is not None:
            result['inlier_mask'] = fit.keep
            result['residual_distances'] = fit.residuals
            result['fit_weights'] = None if fit.weights is None else fit.weights.copy()
            if fit.outlier_info is not None and fit.outlier_info['method'] == 'predictive':
                prediction = fit.outlier_info
                for axis in ('reference', 'measured'):
                    ids = result[f'matched_{axis}_indices']
                    prediction[f'removed_{axis}_indices'] = ids[prediction['removed_pairs']]
                result['prediction'] = prediction
        return result


@dataclass(slots=True)
class _PeakFit:
    matrix: np.ndarray
    shift: np.ndarray
    condition: float
    rmse: float
    relative_rmse: float
    keep: np.ndarray
    residuals: np.ndarray
    probabilities: np.ndarray | None
    outlier_info: dict | None
    information: dict
    iteration: int
    reference: np.ndarray
    measured: np.ndarray
    weights: np.ndarray | None


def _strain_components(matrix, basis, real_frame, ewpc):
    """Decompose a fit and its resamples in exactly the same reporting frame."""
    transform = np.linalg.inv(matrix) if ewpc else matrix
    reporting = basis @ transform @ basis.T
    if reporting.ndim == 2:
        rotation, stretch = polar(reporting)
    else:
        # The solvers reject nonpositive determinants. For A = R S with
        # S symmetric positive definite, (a+d, c-b) = tr(S) (cos, sin).
        # Recover the same right polar factors without an SVD per draw.
        trace = reporting[..., 0, 0] + reporting[..., 1, 1]
        skew = reporting[..., 1, 0] - reporting[..., 0, 1]
        magnitude = np.hypot(trace, skew)
        rotation = np.empty_like(reporting)
        rotation[..., 0, 0] = rotation[..., 1, 1] = trace / magnitude
        rotation[..., 1, 0] = skew / magnitude
        rotation[..., 0, 1] = -rotation[..., 1, 0]
        stretch = rotation.swapaxes(-1, -2) @ reporting
    angle = np.arctan2(rotation[..., 1, 0], rotation[..., 0, 0])
    if real_frame:
        values = (1 - stretch[..., 0, 0], 1 - stretch[..., 1, 1], -stretch[..., 0, 1], angle)
    else:
        values = (1 - stretch[..., 1, 1], 1 - stretch[..., 0, 0], stretch[..., 1, 0], angle)
    return np.stack(values, axis=-1) if reporting.ndim > 2 else np.array(values)


def _usable_weights(weights):
    """Share the fit's all-zero fallback and treatment of invalid weights."""
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.)
        if np.any(weights):
            return weights
    return None


def _directional_support(fit, center):
    """Return angular coverage and axial balance of contributing reference vectors."""
    offsets = fit.reference - center
    weights = _usable_weights(fit.weights)
    if weights is not None:
        offsets = offsets[weights > 0]
    offsets = offsets[np.any(offsets != 0, axis=1)]
    if not len(offsets):
        return np.nan, np.nan
    angles = np.sort(np.arctan2(offsets[:, 0], offsets[:, 1]))
    gaps = np.diff(angles, append=angles[0] + 2 * np.pi)
    coverage = 1 - float(gaps.max()) / (2 * np.pi)
    # Double the angles so Friedel opposites count as the same direction.
    balance = 1 - np.hypot(np.cos(2 * angles).mean(), np.sin(2 * angles).mean())
    return max(0., coverage), max(0., float(balance))


def _deletion_updates(engine, reference, measured, weights, center, threshold):
    """Compute all rank-one deletion updates from one thin SVD in linear space.

    Work in weighted, centered coordinates. With a fitted translation,
    centering makes the intercept orthogonal to both position columns.
    It adds w_i / sum(w) to leverage, but not to the slope update vector.
    """
    x, y = reference - center, measured - center
    if engine.fit_translation:
        x = x - np.average(x, axis=0, weights=weights)
        y = y - np.average(y, axis=0, weights=weights)
    if weights is not None:
        root = np.sqrt(weights)[:, None]
        x = x * root
        y = y * root
    u, singular, vh = np.linalg.svd(x, full_matrices=False)
    gap = 1. - np.sum(u**2, axis=1)
    if engine.fit_translation:
        gap -= 1. / len(x) if weights is None else weights / weights.sum()
    # Every centered deletion has minimum singular value at least
    # s_min * sqrt(1 - h_ii). Fall back if this bound is inconclusive
    # or the subtraction would amplify roundoff substantially.
    smallest = gap.min()
    if smallest < .01 or singular[0] >= threshold * singular[1] * np.sqrt(smallest):
        return None
    influence = (u / singular) @ vh
    matrix = ((y.T @ u) / singular) @ vh
    residual = (y - x @ matrix.T) / gap[:, None]
    return matrix - residual[:, :, None] * influence[:, None, :]


def _deletion_transforms(engine, reference, measured, weights, center):
    """Evaluate independent leave-one-out fits without large quadratic arrays.

    Use thin SVD (not normal equations) for the two-column reference
    matrix. A near-singular or borderline case returns None so the caller
    can use the standard scalar solver and its exact rejection rules.
    """
    n = len(reference)
    threshold = min(1e3, engine.max_condition_number * (1 - 1e-10))
    if n >= 16:
        transforms = _deletion_updates(engine, reference, measured, weights, center, threshold)
    else:
        transforms = _batched_deletions(engine, reference, measured, weights, center, threshold)
    if transforms is None:
        return None
    det = np.linalg.det(transforms)
    # Leave reflections and nearly singular transforms to the checked solver.
    scale_sq = np.maximum(1., np.sum(transforms ** 2, axis=(1, 2)))
    if not np.isfinite(det).all() or np.any(det <= scale_sq * 1e-6):
        return None
    return transforms


def _batched_deletions(engine, reference, measured, weights, center, threshold):
    """Solve small groups of independent two-column systems together."""
    n = len(reference)
    rows = np.arange(n - 1)
    take = rows + (rows >= np.arange(n)[:, None])
    X = (reference - center)[take]
    Y = (measured - center)[take]
    w = None if weights is None else weights[take]
    if engine.fit_translation:
        scaled = None if w is None else np.broadcast_to(w[..., None], X.shape)
        X -= np.average(X, axis=1, weights=scaled, keepdims=True)
        Y -= np.average(Y, axis=1, weights=scaled, keepdims=True)
    if w is not None:
        scale = np.sqrt(w)[..., None]
        X *= scale
        Y *= scale
    u, singular, vh = np.linalg.svd(X, full_matrices=False)
    # Near the user limit use lstsq, including its exact cutoff semantics.
    if np.any(singular[:, 0] >= threshold * singular[:, 1]):
        return None
    # Each row vector satisfies Y = X @ F.T in detector coordinates.
    return (Y.swapaxes(-1, -2) @ u / singular[:, None, :]) @ vh


def _individual_deletions(engine, reference, measured, weights, center):
    """Use the original solver and preserve any unsolvable deletion as NaN."""
    transforms = np.full((len(reference), 2, 2), np.nan)
    rows = np.arange(len(reference))
    for row in rows:
        keep = rows != row
        try:
            transforms[row], _ = engine._fit_peak_transform(
                reference[keep], measured[keep], center,
                None if weights is None else weights[keep],
            )
        except np.linalg.LinAlgError:
            continue
    return transforms


def _checked_deletions(engine, reference, measured, weights, center):
    """Share condition, rank and orientation checks between both deletion tests."""
    args = engine, reference, measured, weights, center
    try:
        matrices = _deletion_transforms(*args)
    except np.linalg.LinAlgError:
        matrices = None
    return _individual_deletions(*args) if matrices is None else matrices


def _held_out_predictions(engine, reference, measured, center):
    """Predict each measured point from the other pairs, in detector coordinates.

    Use equal weights for screening: the brightest point can itself be wrong.
    When translations are fitted, both means must exclude the held-out row.
    A degenerate deletion has no prediction, not zero error.
    """
    n = len(reference)
    if n <= (3 if engine.fit_translation else 2):
        return np.full_like(measured, np.nan, dtype=float)
    matrices = _checked_deletions(engine, reference, measured, None, center)
    x = reference - center
    origin = center
    if engine.fit_translation:
        y = measured - center
        origin = center + (y.sum(axis=0) - y) / (n - 1)
        x = x - (x.sum(axis=0) - x) / (n - 1)
    return np.einsum('nij,nj->ni', matrices, x) + origin


def _prediction_scale(reference, center, translate):
    """Scale held-out errors to the noise of a single measured coordinate.

    For equal independent errors with variance s^2, the deleted residual
    has variance s^2 / (1 - h_ii). Compute the hat diagonal from a thin
    SVD, including the intercept's 1/n contribution for a translated fit.
    This only accounts for geometry, not heterogeneous detector noise.
    """
    x = reference - center
    if translate:
        x = x - x.mean(axis=0)
    u = np.linalg.svd(x, full_matrices=False)[0]
    leverage = np.sum(u**2, axis=1)
    if translate:
        leverage += 1. / len(reference)
    return np.sqrt(np.clip(1. - leverage, 0., 1.))


def _jackknife_fit(engine, fit, center, basis, real_frame, ewpc, components):
    """Delete one contributing pair at a time with fixed matching and rejection.

    All contributing replicates must be estimable; omitting a high-leverage
    pair and silently dropping its failed refit would bias uncertainty low.
    Delta rows follow the retained pairs (zero-weight rows remain NaN).
    """
    weights = _usable_weights(fit.weights)
    active = np.ones(len(fit.reference), dtype=bool) if weights is None else weights > 0
    n = int(active.sum())
    changes = np.full((len(active), 4), np.nan)
    invalid = np.full(4, np.nan)
    if n <= (3 if engine.fit_translation else 2):
        return invalid, changes, 'insufficient_pairs'
    matrices = _checked_deletions(engine, fit.reference[active], fit.measured[active],
                                  None if weights is None else weights[active], center)
    solved = np.isfinite(matrices).all(axis=(1, 2))
    if np.any(solved):
        try:
            delta = _strain_components(matrices[solved], basis, real_frame, ewpc) - components
        except np.linalg.LinAlgError:
            return invalid, changes, 'invalid_refit'
        # A small change across +/-pi is not a 2*pi rotation.
        delta[:, 3] = np.arctan2(np.sin(delta[:, 3]), np.cos(delta[:, 3]))
        changes[np.flatnonzero(active)[solved]] = delta
    valid = changes[active]
    if not np.isfinite(valid).all():
        return invalid, changes, 'invalid_refit'
    centered = valid - valid.mean(axis=0)
    return np.sqrt((n - 1) / n * np.sum(centered**2, axis=0)), changes, 'success'


class _InvalidFit(np.linalg.LinAlgError):
    """A rejected solve with an explicit diagnostic independent of error text."""

    def __init__(self, status, condition_number):
        super().__init__(status)
        self.status = status
        self.condition_number = condition_number


def _validate_matching_parameters(radius, ambiguity_ratio):
    """Validate options once, even when every requested scan point is masked."""
    for label, value in (('match_radius', radius), ('ambiguity_ratio', ambiguity_ratio)):
        if value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f'{label} must be a finite real scalar or None.')
        if value <= 0 or (label == 'ambiguity_ratio' and value >= 1):
            raise ValueError(f'{label} must be positive' + (' and less than 1.' if label == 'ambiguity_ratio' else '.'))
    return radius, ambiguity_ratio


def _initial_transform(rotation, transform, peak_units):
    """Map a Cartesian CCW angle to the supplied (y, x) coordinate convention."""
    if rotation is not None and transform is not None:
        raise ValueError('Specify initial_rotation or initial_transform, not both.')
    if transform is not None:
        matrix = np.asarray(transform, dtype=float)
        if matrix.shape != (2, 2) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
            raise ValueError('initial_transform must be a finite nonsingular (2, 2) matrix.')
        return matrix
    if rotation is None:
        return np.eye(2)
    angle = float(rotation)
    if not np.isfinite(angle):
        raise ValueError('initial_rotation must be finite.')
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    sign = 1 if peak_units == 'pixels' else -1
    return np.array([[c, -sign * s], [sign * s, c]])


def _automatic_match_radius(reference, measured):
    """Use less than half the typical nearest-peak separation as the gate."""
    for peaks in (reference, measured):
        if len(peaks) > 1:
            distances = cdist(peaks, peaks)
            np.fill_diagonal(distances, np.inf)
            distances[distances <= np.finfo(float).eps] = np.inf
            nearest = distances.min(axis=1)
            finite = nearest[np.isfinite(nearest)]
            if len(finite):
                return 0.45 * float(np.median(finite))
    return 1.0


def _gated_assignment(distances, radius):
    """Maximize accepted cardinality, then minimize distance using unmatched slots."""
    if not distances.size:
        return np.array([], dtype=int), np.array([], dtype=int)
    if not np.isfinite(radius):
        return linear_sum_assignment(distances)
    nref, nmeas = distances.shape
    penalty = (nref + 1) * radius
    cost = np.full((nref, nmeas + nref), penalty)
    cost[:, :nmeas] = np.where(distances <= radius, distances, 2 * penalty)
    rows, columns = linear_sum_assignment(cost)
    valid = columns < nmeas
    return rows[valid], columns[valid]


def _match_peak_candidates(reference, measured, center, *, mode='auto',
                           radius=None, rotation=None, transform=None,
                           translation=None, fit_translation=False,
                           peak_units='pixels', ambiguity_ratio=None, details=True,
                           held_out=None):
    """One-to-one local matching without centroids distorted by missing peaks.

    Initial transforms are used only to predict candidates; strain fitting
    still estimates the complete reference-to-measured transform. Distances
    and the optional gate use the supplied peak-coordinate units. A robust
    translation consensus is sought only when translation fitting is enabled.
    Explicit Hungarian mode has no gate unless radius is supplied. Ordered
    mode retains caller-provided pairing. Ambiguity confidence is a geometric
    distance margin, not a calibrated probability.
    """
    if mode not in ('auto', 'nearest', 'hungarian', 'ordered'):
        raise ValueError("match_peaks must be 'auto', 'nearest', 'hungarian', or 'ordered'.")
    radius, ambiguity_ratio = _validate_matching_parameters(radius, ambiguity_ratio)
    matrix = _initial_transform(rotation, transform, peak_units)
    shift = np.zeros(2) if translation is None else np.asarray(translation, dtype=float)
    if shift.shape != (2,) or not np.isfinite(shift).all():
        raise ValueError('initial_translation must contain finite (y, x) coordinates.')
    if translation is not None and not fit_translation:
        raise ValueError('initial_translation requires fit_translation=True.')
    if mode == 'ordered' and not details and ambiguity_ratio is None:
        # Pair identities are already fixed. The full fit estimates translation;
        # no n-by-n distances or prediction guesses are needed in this path.
        indices = np.arange(min(len(reference), len(measured)))
        return indices, indices, {'match_radius': radius, 'status': 'matched'}
    predicted = (reference - center) @ matrix.T + center
    base_radius = (_automatic_match_radius(predicted, measured)
                   if radius is None or (fit_translation and translation is None) else radius)
    gate = float(radius) if radius is not None else (np.inf if mode == 'hungarian' else base_radius)
    if fit_translation and translation is None and len(reference) and len(measured):
        # Histogram voting proposes shifts without assuming equally populated
        # peak sets. Local assignments score each proposal, including zero.
        deltas = (measured[None, :, :] - predicted[:, None, :]).reshape(-1, 2)
        bins = np.rint(deltas / (base_radius * 0.5))
        _, inverse, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
        proposals = [np.zeros(2)]
        for index in np.argsort(-counts, kind='stable')[:16]:
            proposals.append(np.median(deltas[inverse == index], axis=0))
        best = None
        for candidate in proposals:
            distances = cdist(predicted + candidate, measured)
            rows, columns = _gated_assignment(distances, float(radius) if radius is not None else base_radius)
            score = (len(rows), -float(np.sum(distances[rows, columns])), -float(np.linalg.norm(candidate)))
            if best is None or score > best:
                best, shift = score, candidate
    predicted += shift
    if held_out is not None:
        # A previously assigned bright peak must not draw the next search
        # toward itself. Keep the fitted prediction on unstable extrapolation.
        previous, independent = held_out
        usable = np.linalg.norm(independent - predicted[previous], axis=1) <= gate
        predicted[previous[usable]] = independent[usable]
    distances = cdist(predicted, measured)
    if mode == 'ordered':
        rows = columns = np.arange(min(len(reference), len(measured)))
    else:
        rows, columns = _gated_assignment(distances, gate)
    if not details and ambiguity_ratio is None:
        return rows, columns, {'match_radius': gate, 'status': 'matched' if len(rows) else 'no_candidates'}
    candidates = np.sum(distances <= gate, axis=1) if details else None
    paired_distances = distances[rows, columns]
    confidence = np.ones(len(rows))
    if len(rows):
        # One-to-one assignments have disjoint rows and columns. Removing all
        # winners at once leaves exactly the alternatives for every pair.
        distances[rows, columns] = np.inf
        second = np.minimum(distances[rows].min(axis=1), distances[:, columns].min(axis=0))
        confidence = np.maximum(0.0, 1 - paired_distances / np.maximum(second, np.finfo(float).eps))
        confidence[(second == 0) & (paired_distances == 0)] = 0
    keep = np.ones(len(rows), dtype=bool) if ambiguity_ratio is None else confidence >= 1 - ambiguity_ratio
    status = 'matched' if np.any(keep) else ('ambiguous_matches' if len(rows) else 'no_candidates')
    if not details:
        return rows[keep], columns[keep], {'match_radius': gate, 'status': status}
    info = {
        'match_radius': gate, 'initial_transform': matrix.copy(), 'initial_translation': shift.copy(),
        'candidate_counts': candidates, 'pair_distances': paired_distances[keep],
        'pair_confidence': confidence[keep], 'ambiguous_pair_count': int(np.count_nonzero(~keep)),
        'ambiguous_reference_indices': rows[~keep], 'ambiguous_measured_indices': columns[~keep],
        'unmatched_reference_indices': np.setdiff1d(np.arange(len(reference)), rows[keep]),
        'unmatched_measured_indices': np.setdiff1d(np.arange(len(measured)), columns[keep]),
        'matched_reference_indices': rows[keep], 'matched_measured_indices': columns[keep],
        'status': status,
    }
    if held_out is not None:
        info['held_out_reference_indices'] = previous[usable]
        info['held_out_positions'] = independent[usable]
    return rows[keep], columns[keep], info

@dataclass(slots=True)
class _StrainFitEngine:
    """Validated fitting settings and robust residual/outlier calculations."""
    fit_translation: bool = False
    max_condition_number: float = 1e8
    min_peak_pairs: int = 2
    reject_peak_outliers: bool = False
    outlier_threshold: float = 3.5
    outlier_min_peak_pairs: int = 4
    outlier_min_peak_fraction: float | None = None
    outlier_max_iterations: int = 2
    outlier_space: str = 'radial_angular'
    outlier_method: str = 'auto_mixture'
    outlier_bic_delta: float = 0.0
    prediction_tolerance: float | None = None
    weight_cap: float | None = None

    def _cap_weights(self, weights):
        """Cap weights relative to the median of the current contributing pairs."""
        if weights is None or self.weight_cap is None:
            return weights
        median = np.median(weights)
        return np.minimum(weights, self.weight_cap * median)

    def _predictive_screen(self, reference, measured, weights, center, minimum):
        """Delete at most one uniquely worst pair per round and recompute.

        All arrays except the rejection sequence use matched-pair order.
        Retain each rejected row's prediction at its decision time. Stop
        rather than break ties by peak order or hide an unsolvable deletion.
        """
        n = len(reference)
        keep = np.ones(n, bool)
        predicted = np.full((n, 2), np.nan)
        errors = np.full(n, np.nan)
        scores = np.full(n, np.nan)
        removed = []
        minimum = max(minimum, self.min_peak_pairs, 4 if self.fit_translation else 3)
        while True:
            active = np.flatnonzero(keep)
            local = _held_out_predictions(self, reference[keep], measured[keep], center)
            distances = np.linalg.norm(measured[keep] - local, axis=1)
            predicted[active] = local
            errors[active] = distances
            # A high-leverage peak may be the only one that constrains an
            # axis. Large extrapolation errors alone must not discard it.
            scale = _prediction_scale(reference[keep], center, self.fit_translation)
            local_scores = distances * scale
            local_scores[scale <= np.sqrt(np.finfo(float).eps)] = np.nan
            scores[active] = local_scores
            if not removed:
                first = errors.copy()
                first_predictions = predicted.copy()
                first_scores = scores.copy()
            if len(active) <= (3 if self.fit_translation else 2):
                status = 'insufficient_pairs'
                break
            if not np.isfinite(local_scores).all():
                status = 'invalid_refit'
                break
            if not self.reject_peak_outliers:
                status = 'diagnostic'
                break
            worst = int(np.argmax(local_scores))
            if local_scores[worst] <= self.prediction_tolerance:
                status = 'within_tolerance'
                break
            if len(active) <= minimum:
                status = 'minimum_pairs'
                break
            if len(removed) >= self.outlier_max_iterations:
                status = 'iteration_limit'
                break
            if np.count_nonzero(np.isclose(local_scores, local_scores[worst],
                                           rtol=1e-10, atol=0.)) > 1:
                status = 'ambiguous_worst'
                break
            drop = active[worst]
            candidate = keep.copy()
            candidate[drop] = False
            if weights is not None:
                # A valid equal-weight deletion can fail under extreme weights.
                try:
                    self._fit_peak_transform(reference[candidate], measured[candidate], center,
                                             self._cap_weights(weights[candidate]))
                except np.linalg.LinAlgError:
                    status = 'invalid_weighted_refit'
                    break
            keep = candidate
            removed.append(drop)
        return keep, dict(method='predictive', status=status, initial_errors=first,
                          initial_predictions=first_predictions, errors=errors,
                          initial_scores=first_scores, scores=scores,
                          predictions=predicted, removed_pairs=np.asarray(removed, dtype=int))

    def _fit_assignment(self, ref, measured, weights, center, info, iteration, minimum):
        """Fit the complete original coordinates, never a product of incremental fits."""
        keep = np.ones(len(ref), dtype=bool)
        probabilities = model = None
        if self.outlier_method == 'predictive':
            keep, model = self._predictive_screen(ref, measured, weights, center, minimum)
        elif self.reject_peak_outliers:
            keep, _, probabilities, model = self._reject_peak_outliers(
                ref, measured, weights, center, minimum,
            )
        if not keep.all():
            selected = ref[keep], measured[keep], None if weights is None else weights[keep]
        else:
            selected = ref, measured, weights
        x, y, w = selected
        w = self._cap_weights(w)
        matrix, shift, condition = self._fit_peak_transform(x, y, center, w, return_condition=True)
        residuals = self._peak_residual_distances(ref, measured, matrix, shift, center)
        rmse, relative = self._fit_residual_quality(x, residuals[keep], center, w)
        return _PeakFit(matrix, shift, condition, rmse, relative, keep, residuals,
                        probabilities, model, info, iteration, x, y, w)

    def fit_pattern(self, peaks, center, *, mode, iterations, radius, rotation,
                    transform, translation, peak_units, ambiguity_ratio, details,
                    keep_indices=False):
        """Alternate gated assignment and fitting, keeping the best valid fit.

        An unchanged assignment implies an unchanged deterministic weighted
        fit. Stop there or on a cycle. A later failed fit never erases an
        earlier valid one. For iterative fits compare the gain over leaving
        each pair unmatched: one minus its squared residual in gate units,
        clipped at zero. Predictive rejection substitutes adjusted held-out
        errors when available. The gate radius stays fixed after pass one.
        """
        ref = peaks.reference[peaks.ref_indices]
        measured = peaks.measured[peaks.measured_indices]
        minimum = self._resolve_outlier_min_peak_pairs(peaks.reference_count)
        limit = iterations if mode == 'iterative' else 1
        best = None
        best_score = None
        held_out = None
        predictive_matching = (self.reject_peak_outliers and self.outlier_method == 'predictive'
                               and self.outlier_max_iterations > 0)
        seen = set()
        previous = None
        history = []
        initial = 0
        condition = np.nan
        reason = 'iteration_limit' if mode == 'iterative' else 'single_pass'
        status = 'insufficient_peaks'
        info = {}
        completed = 0
        if len(peaks.filtered) and not len(measured):
            status = 'intensity_filtered'
        if min(len(ref), len(measured)) < self.min_peak_pairs:
            reason, limit = status, 0
        for iteration in range(1, limit + 1):
            rows, cols, info = _match_peak_candidates(
                ref, measured, center, mode='auto' if mode == 'iterative' else mode,
                radius=radius, rotation=rotation, transform=transform,
                translation=translation, fit_translation=self.fit_translation,
                peak_units=peak_units, ambiguity_ratio=ambiguity_ratio, details=details,
                held_out=held_out,
            )
            if keep_indices and not details:
                # Propagate errors in original row order without retaining
                # complete diagnostic snapshots or ordered distance tables.
                info.update(matched_reference_indices=rows, matched_measured_indices=cols)
            if iteration == 1:
                initial = len(rows)
                radius = info['match_radius']
                if details:
                    first_matrix = info['initial_transform']
                    first_translation = info['initial_translation']
            if len(rows) < self.min_peak_pairs:
                status = info['status'] if not len(rows) else 'insufficient_matches'
                reason = status
                break
            if limit > 1:
                key = rows.tobytes(), cols.tobytes()
                if key in seen:
                    reason = 'stable_pairs' if key == previous else 'cycle'
                    break
                seen.add(key)
                previous = key
            weights = None if peaks.weights is None else peaks.weights[cols]
            try:
                current = self._fit_assignment(ref[rows], measured[cols], weights,
                                               center, info, iteration, minimum)
            except np.linalg.LinAlgError as exc:
                condition = getattr(exc, 'condition_number', np.nan)
                status = getattr(exc, 'status', 'ill_conditioned')
                reason = status
                break
            completed = iteration
            count = int(current.keep.sum())
            if details:
                history.append(dict(iteration=iteration, assigned=len(rows), retained=count,
                                    rmse=current.rmse, condition_number=current.condition))
            if limit == 1:
                best = current
                break
            distances = current.residuals[current.keep]
            if predictive_matching:
                prediction = current.outlier_info
                # Each retained row was checked against the same final set.
                # Rejected rows and previously unmatched rows use the refit.
                scores = prediction['scores'][current.keep]
                if np.isfinite(scores).all():
                    distances = scores
                    held_out = rows[current.keep], prediction['predictions'][current.keep]
                else:
                    held_out = None
            errors = np.minimum(distances / radius, 1.0)
            score = (float(np.sum(1.0 - errors ** 2)), count, -current.rmse)
            if best_score is None or score > best_score:
                best_score, best = score, current
            rotation, transform = None, current.matrix
            translation = current.shift if self.fit_translation else None
        if best is not None:
            status = 'success'
            condition = best.condition
            info = best.information
        if details:
            info = peaks.details(info, best)
            if limit:
                info['prediction_transform'] = info['initial_transform']
                info['prediction_translation'] = info['initial_translation']
                info['initial_transform'] = first_matrix
                info['initial_translation'] = first_translation
            info.update(status=status, stop_reason=reason, history=history,
                        selected_iteration=best.iteration if best else 0)
        return best, status, initial, condition, completed, info if details else None

    def _fit_peak_transform(self, reference, measured, strain_center, weights=None, *, return_condition=False):
        reference = reference - strain_center
        measured = measured - strain_center
        weights = _usable_weights(weights)
        if self.fit_translation:
            if weights is None:
                ref_origin = np.mean(reference, axis=0)
                measured_origin = np.mean(measured, axis=0)
            else:
                ref_origin = np.average(reference, axis=0, weights=weights)
                measured_origin = np.average(measured, axis=0, weights=weights)
            X = reference - ref_origin
            Y = measured - measured_origin
        else:
            ref_origin = np.zeros(2)
            measured_origin = np.zeros(2)
            X = reference
            Y = measured
        if weights is None:
            X_fit = X
            Y_fit = Y
        else:
            sqrt_weights = np.sqrt(weights)[:, np.newaxis]
            X_fit = X * sqrt_weights
            Y_fit = Y * sqrt_weights
        coeffs, _, rank, singular_values = np.linalg.lstsq(X_fit, Y_fit, rcond=None)
        condition = (float(singular_values[0] / singular_values[-1])
                     if rank == 2 and singular_values[-1] > 0 else np.inf)
        if condition > self.max_condition_number:
            raise _InvalidFit('ill_conditioned', condition)
        transform_matrix = coeffs.T
        determinant = np.linalg.det(transform_matrix)
        if not np.isfinite(determinant) or abs(determinant) <= np.finfo(float).eps:
            raise _InvalidFit('singular_transform', condition)
        if determinant < 0:
            # A reflection has no proper 2D rotation angle. R/Q mirror changes
            # are handled separately as basis changes, never as deformations.
            raise _InvalidFit('reflected_transform', condition)
        translation = measured_origin - ref_origin @ coeffs
        if return_condition:
            return transform_matrix, translation, condition
        return (transform_matrix, translation)

    def _robust_zscore(self, values):
        values = np.asarray(values, dtype=float)
        z = np.full(values.shape, np.inf, dtype=float)
        finite = np.isfinite(values)
        if not np.any(finite):
            return z
        finite_values = values[finite]
        median = np.median(finite_values)
        deviation = np.abs(finite_values - median)
        scale = 1.4826 * np.median(deviation)
        if scale <= np.finfo(float).eps:
            z[finite] = 0.0
            z[np.flatnonzero(finite)[deviation > np.finfo(float).eps]] = np.inf
            return z
        z[finite] = np.abs(values[finite] - median) / scale
        return z

    def _peak_residual_vectors(self, reference, measured, transform_matrix, translation, strain_center):
        reference_centered = reference - strain_center
        measured_centered = measured - strain_center
        predicted = reference_centered @ transform_matrix.T + translation
        return measured_centered - predicted

    def _peak_residual_distances(self, reference, measured, transform_matrix, translation, strain_center):
        residual = self._peak_residual_vectors(reference, measured, transform_matrix, translation, strain_center)
        return np.linalg.norm(residual, axis=1)

    def _fit_residual_quality(self, reference, residuals, strain_center, weights):
        residual_sq = np.square(residuals)
        reference_centered = reference - strain_center
        reference_radius_sq = np.einsum('ij,ij->i', reference_centered, reference_centered)
        weights = _usable_weights(weights)
        if weights is None:
            mean_residual_sq = np.mean(residual_sq)
            mean_reference_radius_sq = np.mean(reference_radius_sq)
        else:
            mean_residual_sq = np.average(residual_sq, weights=weights)
            mean_reference_radius_sq = np.average(reference_radius_sq, weights=weights)
        rmse = float(np.sqrt(mean_residual_sq))
        reference_rms_radius = float(np.sqrt(mean_reference_radius_sq))
        relative_rmse = rmse / reference_rms_radius if reference_rms_radius > np.finfo(float).eps else np.nan
        return (rmse, relative_rmse)

    def _peak_outlier_scores(self, reference, measured, transform_matrix, translation, strain_center):
        reference_centered = reference - strain_center
        residual = self._peak_residual_vectors(reference, measured, transform_matrix, translation, strain_center)
        if self.outlier_space == 'radial_angular':
            radii = np.linalg.norm(reference_centered, axis=1)
            safe_radii = np.where(radii > np.finfo(float).eps, radii, 1.0)
            radial_unit = np.divide(reference_centered, safe_radii[:, np.newaxis], out=np.zeros_like(reference_centered, dtype=float), where=safe_radii[:, np.newaxis] > 0)
            tangential_unit = np.column_stack((-radial_unit[:, 1], radial_unit[:, 0]))
            radial_residual = np.sum(residual * radial_unit, axis=1) / safe_radii
            angular_residual = np.sum(residual * tangential_unit, axis=1) / safe_radii
            radial_z = self._robust_zscore(radial_residual)
            angular_z = self._robust_zscore(angular_residual)
            score = np.hypot(radial_z, angular_z)
        elif self.outlier_space == 'cartesian':
            y_z = self._robust_zscore(residual[:, 0])
            x_z = self._robust_zscore(residual[:, 1])
            score = np.hypot(y_z, x_z)
        elif self.outlier_space == 'distance':
            score = self._robust_zscore(np.linalg.norm(residual, axis=1))
        else:
            raise ValueError("outlier_space must be 'radial_angular', 'cartesian', or 'distance'.")
        return score

    def _auto_mixture_outlier_mask(self, reference, measured, transform_matrix, translation, strain_center):
        residual_distances = self._peak_residual_distances(reference, measured, transform_matrix, translation, strain_center)
        probabilities = np.full(residual_distances.shape, np.nan, dtype=float)
        model_info = {'method': 'auto_mixture', 'accepted_two_component_model': False, 'bic_one_component': np.nan, 'bic_two_component': np.nan, 'low_residual_log_mean': np.nan, 'high_residual_log_mean': np.nan}
        reject = np.zeros(residual_distances.shape, dtype=bool)
        finite = np.isfinite(residual_distances)
        if np.count_nonzero(finite) < 2:
            return (reject, residual_distances, probabilities, model_info)
        finite_distances = residual_distances[finite]
        if np.ptp(finite_distances) <= np.finfo(float).eps:
            return (reject, residual_distances, probabilities, model_info)
        eps = max(np.finfo(float).eps, np.nanmedian(finite_distances) * 1e-12)
        log_distances = np.log10(np.maximum(finite_distances, eps))
        if np.unique(log_distances).size < 2:
            return (reject, residual_distances, probabilities, model_info)
        from sklearn.mixture import GaussianMixture

        values = log_distances.reshape(-1, 1)
        low_start, high_start = np.percentile(log_distances, [25, 90])
        if high_start <= low_start:
            low_start, high_start = (np.min(log_distances), np.max(log_distances))
        one_component = GaussianMixture(n_components=1, covariance_type='full', reg_covar=1e-09, random_state=0, init_params='random', n_init=1)
        two_component = GaussianMixture(n_components=2, covariance_type='full', reg_covar=1e-09, random_state=0, init_params='random', means_init=np.array([[low_start], [high_start]]), weights_init=np.array([0.8, 0.2]), n_init=1)
        try:
            one_component.fit(values)
            two_component.fit(values)
        except ValueError:
            return (reject, residual_distances, probabilities, model_info)
        bic_one = one_component.bic(values)
        bic_two = two_component.bic(values)
        model_info['bic_one_component'] = float(bic_one)
        model_info['bic_two_component'] = float(bic_two)
        if not np.isfinite(bic_one) or not np.isfinite(bic_two):
            return (reject, residual_distances, probabilities, model_info)
        if bic_two + self.outlier_bic_delta >= bic_one:
            return (reject, residual_distances, probabilities, model_info)
        means = two_component.means_.reshape(-1)
        high_component = int(np.argmax(means))
        low_component = int(np.argmin(means))
        model_info['low_residual_log_mean'] = float(means[low_component])
        model_info['high_residual_log_mean'] = float(means[high_component])
        labels = two_component.predict(values)
        high_probabilities = two_component.predict_proba(values)[:, high_component]
        finite_indices = np.flatnonzero(finite)
        probabilities[finite_indices] = high_probabilities
        reject[finite_indices] = labels == high_component
        model_info['accepted_two_component_model'] = bool(np.any(reject))
        return (reject, residual_distances, probabilities, model_info)

    def _resolve_outlier_min_peak_pairs(self, reference_peak_count):
        if self.outlier_min_peak_fraction is None:
            return self.outlier_min_peak_pairs
        return max(2, int(np.ceil(float(reference_peak_count) * self.outlier_min_peak_fraction)))

    def _reject_peak_outliers(self, reference, measured, weights, strain_center, local_outlier_min_peak_pairs):
        keep = np.ones(reference.shape[0], dtype=bool)
        residual_distances = np.full(reference.shape[0], np.nan, dtype=float)
        probabilities = np.full(reference.shape[0], np.nan, dtype=float)
        model_info = {'method': self.outlier_method, 'accepted_two_component_model': False, 'bic_one_component': np.nan, 'bic_two_component': np.nan}
        if not self.reject_peak_outliers or reference.shape[0] < local_outlier_min_peak_pairs or self.outlier_max_iterations <= 0:
            return (keep, residual_distances, probabilities, model_info)
        min_remaining = max(self.min_peak_pairs, local_outlier_min_peak_pairs)
        for _ in range(self.outlier_max_iterations):
            if np.count_nonzero(keep) < min_remaining:
                break
            current_weights = self._cap_weights(weights[keep]) if weights is not None else None
            transform_matrix, translation = self._fit_peak_transform(reference[keep], measured[keep], strain_center, weights=current_weights)
            kept_indices = np.flatnonzero(keep)
            # Do not fit an outlier model to ordinary solver roundoff.
            residual = self._peak_residual_distances(
                reference[keep], measured[keep], transform_matrix, translation, strain_center,
            )
            residual_distances[kept_indices] = residual
            magnitude = max(1., np.max(np.abs(measured[keep])), np.max(np.abs(reference[keep])))
            if residual.max() <= 64 * np.finfo(float).eps * magnitude:
                break
            if self.outlier_method == 'auto_mixture':
                local_reject, local_residual_distances, local_probabilities, local_model_info = self._auto_mixture_outlier_mask(reference[keep], measured[keep], transform_matrix, translation, strain_center)
                residual_distances[kept_indices] = local_residual_distances
                probabilities[kept_indices] = local_probabilities
                model_info = local_model_info
            else:
                scores = self._peak_outlier_scores(reference[keep], measured[keep], transform_matrix, translation, strain_center)
                local_residual_distances = residual
                residual_distances[kept_indices] = local_residual_distances
                local_reject = ~np.isfinite(scores) | (scores > self.outlier_threshold)
            if not np.any(local_reject):
                break
            available_rejections = np.count_nonzero(keep) - min_remaining
            if available_rejections <= 0:
                break
            reject_candidates = np.flatnonzero(local_reject)
            if reject_candidates.size > available_rejections:
                if self.outlier_method == 'auto_mixture':
                    candidate_scores = local_residual_distances[reject_candidates]
                else:
                    candidate_scores = scores[reject_candidates]
                candidate_scores = np.where(np.isfinite(candidate_scores), candidate_scores, np.inf)
                reject_candidates = reject_candidates[np.argsort(candidate_scores)[-available_rejections:]]
            candidate_keep = keep.copy()
            candidate_keep[np.flatnonzero(keep)[reject_candidates]] = False
            if np.array_equal(candidate_keep, keep):
                break
            # A high-residual pair can also be the only off-axis point.
            # Never replace a valid fit with a rank-deficient subset.
            try:
                self._fit_peak_transform(
                    reference[candidate_keep], measured[candidate_keep], strain_center,
                    weights=self._cap_weights(weights[candidate_keep]) if weights is not None else None,
                )
            except np.linalg.LinAlgError:
                break
            keep = candidate_keep
        return (keep, residual_distances, probabilities, model_info)
