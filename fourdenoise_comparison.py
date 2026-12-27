"""Compare independent fits to identical detector pixels and indexed seeds."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from math import prod
from multiprocessing import get_context
from numbers import Integral

import numpy as np
from tqdm import tqdm

from fourdenoise_localization import (
    _allocate_fields, _measure_pattern, _measurement_arrays, _measurement_options,
    _measurement_result, _measurement_tables, _peak_pixels, _peak_radii,
)


@dataclass(slots=True)
class LocalizationComparison:
    """Measurements of the same candidate rows with different estimators.

    Created by ``HyperData.compare_localization``. Index by method name
    to get a regular ``PeakMeasurements``. No detector images are retained.
    All differences are in detector pixels and describe agreement, not
    absolute accuracy. A missing fit is not a zero-distance observation.
    """

    measurements: dict

    @property
    def methods(self):
        """Method names, in the order requested."""
        return tuple(self.measurements)

    def __getitem__(self, method):
        """Return this method's measurements, without refitting."""
        if not isinstance(method, str) or method not in self.measurements:
            raise KeyError(f'Choose a method from {self.methods}.')
        return self.measurements[method]

    @property
    def common_mask(self):
        """Rows accepted by every method, retaining the input scan layout."""
        mask = self[self.methods[0]].valid_mask
        for other in self.methods[1:]:
            valid = self[other].valid_mask
            if mask.dtype == object:
                for index in np.ndindex(mask.shape):
                    mask[index] &= valid[index]
            else:
                mask &= valid
        return mask

    def common_centers(self, method):
        """Copy this method's centers, filling non-common rows with NaN.

        For indexed dense data, use this array for both strain reference
        selection and fitting with ``match_peaks='ordered'``. Do not average
        rows across patterns if seed lists are independently detected.
        """
        centers = self[method].centers
        keep = self.common_mask
        if centers.dtype != object:
            return np.where(keep[..., None], centers, np.nan)
        selected = np.empty_like(centers)
        for index in np.ndindex(centers.shape):
            selected[index] = np.where(keep[index][:, None], centers[index], np.nan)
        return selected

    def distance_px(self, method, other, *, common_only=False):
        """Euclidean center separation by seed, NaN where either fit failed.

        Set common_only to compare the same subset across all methods.
        For ragged scans each entry contains a local vector of distances.
        """
        if not isinstance(common_only, (bool, np.bool_)):
            raise TypeError('common_only must be boolean.')
        a, b = self[method].centers, self[other].centers
        keep = self.common_mask if common_only else None
        if a.dtype != object:
            delta = np.linalg.norm(a - b, axis=-1)
            if keep is not None:
                delta[~keep] = np.nan
            return delta
        delta = np.empty_like(a)
        for index in np.ndindex(a.shape):
            delta[index] = np.linalg.norm(a[index] - b[index], axis=-1)
            if keep is not None:
                delta[index][~keep[index]] = np.nan
        return delta

    def summary(self, baseline=None, *, common_only=False):
        """Return counts and median / 90th percentile distances by method.

        Baseline defaults to the first method and is not ground truth.
        Counts are pooled over individual seeds, not averaged per scan
        pattern. Coverage excludes synthetic and masked rows. Failed
        attempts (including out-of-bounds seeds) count against coverage.
        Only the distance statistics and paired count depend on common_only.
        """
        baseline = self.methods[0] if baseline is None else baseline
        self[baseline]
        summary = {}
        for name, result in self.measurements.items():
            status = _flatten(result.status)
            attempted = int(np.count_nonzero((status != 'masked') & (status != 'synthetic')))
            valid = int(np.count_nonzero(status == 'success'))
            distances = _flatten(self.distance_px(name, baseline, common_only=common_only))
            finite = distances[np.isfinite(distances)]
            stats = np.percentile(finite, (50, 90)) if finite.size else (np.nan, np.nan)
            summary[name] = dict(attempted=attempted, accepted=valid,
                                 coverage=valid / attempted if attempted else np.nan,
                                 paired=int(finite.size), baseline=baseline,
                                 median_distance_px=float(stats[0]), p90_distance_px=float(stats[1]))
        return summary

    def show(self, baseline=None, *, common_only=False, axis_units='auto', cmap='magma',
             vmax=None, figsize=None, show=True):
        """Plot coverage and median paired separation by scan position.

        Baseline defaults to the first method. Its second panel shows how
        many rows all methods accepted. Separation panels use one color
        scale, optionally capped at vmax detector pixels. For a stack,
        plot against pattern number. Returns (figure, axes).
        """
        from fourdenoise_diagnostics import _plot_localization_comparison

        return _plot_localization_comparison(
            self, self.methods[0] if baseline is None else baseline, common_only=common_only,
            axis_units=axis_units, cmap=cmap, vmax=vmax, figsize=figsize, show=show,
        )

    def plot_spot(self, data, peak, *, index, cmap='gray', power=1., vmin=None, vmax=None,
                  figsize=(8, 5), show=True):
        """Overlay fitted centers for one candidate on its detector pixels.

        Supply the original data and a zero-based stack index or (Ry, Rx)
        pair. Failed measurements are named but never plotted as centers.
        Shape checks cannot certify that data came from the same experiment.
        """
        from fourdenoise_diagnostics import _plot_localization_spot

        return _plot_localization_spot(self, data, peak, index=index, cmap=cmap, power=power,
                                       vmin=vmin, vmax=vmax, figsize=figsize, show=show)


def _flatten(field):
    if field.dtype == object:
        return np.concatenate(list(field.flat))
    return field.ravel()


def _comparison_plan(methods, r, legacy_center, *, iterations=1, template=None, disk_radius=None,
                     max_shift=None, min_snr=None, min_support=None, noise_sigma=None):
    """Prepare the independent models once, even when processing multiple chunks."""
    if isinstance(methods, (str, set, dict)):
        raise TypeError('methods must be an ordered sequence of at least two method names.')
    try:
        names = tuple(methods)
    except TypeError as exc:
        raise TypeError('methods must be a sequence of names.') from exc
    if len(names) < 2 or not all(isinstance(m, str) for m in names) or len(set(names)) != len(names):
        raise ValueError('Specify at least two distinct localization methods.')
    if (template is not None) != ('template' in names):
        raise ValueError("Supply template exactly when 'template' is among methods.")
    if disk_radius is not None and 'disk_edge' not in names:
        raise ValueError("disk_radius requires 'disk_edge' among methods.")
    return tuple(_measurement_options(
        r, name, legacy_center=legacy_center, iterations=iterations,
        template=template if name == 'template' else None,
        disk_radius=disk_radius if name == 'disk_edge' else None, max_shift=max_shift,
        min_snr=min_snr, min_support=min_support, noise_sigma=noise_sigma,
    ) for name in names)


def _measure_block(tasks, options):
    """Share only initial apertures within one pattern; never cache a scan."""
    results = []
    for index, image, seeds, radii, synthetic in tasks:
        windows = {}
        rows = {}
        for opt in options:
            fields = _measurement_arrays((len(seeds),), edge=opt.method == 'disk_edge')
            fields['seeds'][:] = seeds
            fields['radii_px'][:] = radii
            if image is not None:
                _measure_pattern(image, seeds, radii, opt, fields, synthetic, windows=windows)
            rows[opt.method] = fields
        results.append((index, rows))
    return results


def _blocks(tasks, limit):
    # Bound both detector payload and returned peak tables for queued work.
    block = []
    size = 0
    for item in tasks:
        image, seeds = item[1:3]
        cost = (0 if image is None else image.nbytes) + len(seeds) * 2048
        if block and (len(block) >= limit or size + cost > 4 * 1024**2):
            yield block
            block, size = [], 0
        block.append(item)
        size += cost
    if block:
        yield block


def _comparison_pool(workers, total):
    """Use one spawn-safe pool for the entire scan; never fork open files."""
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError('workers must be a positive integer.')
    workers = min(int(workers), max(1, total))
    if workers == 1:
        return nullcontext(None)
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'))


def _measured(tasks, options, workers, pool, total):
    workers = min(int(workers), max(1, total))
    if workers == 1:
        for task in tasks:
            yield from _measure_block((task,), options)
        return
    # Keep several batches per worker even when the scan is short.
    limit = min(16, max(1, (total + 2 * workers - 1) // (2 * workers)))
    # ProcessPoolExecutor.map eagerly submits all input in Python 3.10-3.13.
    # Keep only a short queue so workers never receive a complete data cube.
    pending = deque()
    for block in _blocks(tasks, limit):
        pending.append(pool.submit(_measure_block, block, options))
        if len(pending) >= 2 * workers:
            yield from pending.popleft().result()
    for future in pending:
        yield from future.result()


def _compare_localization(data, r, ref_coords, options, *, real_mask, progress, workers, pool,
                          synthetic_mask=None):
    """Apply the standard pixel-coordinate and measurement rules to each method."""
    tables, layout, ragged, processed, synthetic = _measurement_tables(
        data.array, ref_coords, real_mask, synthetic_mask, progress,
    )
    shape = processed.shape
    count = None if ragged else tables.shape[-2]
    radii = None if ragged else _peak_radii(r, count)
    fields = {opt.method: _allocate_fields(shape, count, opt, True) for opt in options}
    shared = None if layout else _peak_pixels(tables).astype(float, copy=False)
    if shared is not None:
        # Masked rows retain their identities without sending blank tasks to workers.
        for table in fields.values():
            table['seeds'][...] = shared
            table['radii_px'][...] = radii

    def tasks():
        for index in np.ndindex(shape):
            if shared is not None and not processed[index]:
                continue
            coords = shared if shared is not None else _peak_pixels(tables[index]).astype(float, copy=False)
            sizes = _peak_radii(r, len(coords)) if ragged else radii
            skip = None if synthetic is None else synthetic[index]
            yield index, data.array[index] if processed[index] else None, coords, sizes, skip

    total = prod(shape) if layout else int(processed.sum())
    if total:
        output = _measured(tasks(), options, workers, pool, total)
        for index, results in tqdm(output, total=total, disable=not progress, desc='Comparing centers'):
            for name, rows in results.items():
                for key, values in rows.items():
                    fields[name][key][index] = values
    return LocalizationComparison({
        opt.method: _measurement_result(
            fields[opt.method], processed.copy(), data.array.shape[-2:], opt,
            real_units=data.real_units, real_conv_factor=data.real_conv_factor, real_origin=data.real_origin,
        ) for opt in options
    })
