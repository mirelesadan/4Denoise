"""Diagnostic plots shared by alignment, peak analysis and strain fitting.

Keep rendering separate from measurement, including for disk-backed sources.
"""

from math import ceil, prod
from numbers import Integral, Real

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, PowerNorm
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from fourdenoise_geometry import (
    _format_real_unit_text, _format_reciprocal_unit_text,
    _real_spacing_pair, _resolve_unit_mode,
)


def _scan_axes(shape, units, spacing, origin, axis_units):
    """Return (extent, axis label) for a scan or None for a pattern stack."""
    units, factor, _ = _resolve_unit_mode(axis_units, units, spacing)
    if len(shape) == 1:
        return None
    sy, sx = _real_spacing_pair(factor)
    oy, ox = origin if factor is not None else (0., 0.)
    ny, nx = shape
    extent = (ox - sx / 2, ox + (nx - .5) * sx, oy + (ny - .5) * sy, oy - sy / 2)
    return extent, _format_real_unit_text(units)


def _field(ax, geometry, values, title, cmap='viridis', *, vmin=None, vmax=None,
           categories=None, empty='No finite values'):
    """Draw a numeric map, or a series on the original pattern indices."""
    ax.set_title(title)
    if values is None or not np.isfinite(values).any():
        ax.text(.5, .5, empty, ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()
        return
    if geometry is None:
        ax.set_xlabel('Pattern index')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if categories:
            ax.scatter(np.arange(len(values)), values, c=values, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_yticks(range(len(categories)), categories)
            ax.set_ylim(vmin, vmax)
        else:
            ax.plot(values, '.-', linewidth=1, color='#126e75')
            ax.set_ylim(bottom=vmin, top=vmax)
        ax.grid(alpha=.2)
    else:
        extent, units = geometry
        im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent,
                       interpolation='nearest', origin='upper')
        ax.set(xlabel=f'Rx ({units})', ylabel=f'Ry ({units})')
        bar = ax.figure.colorbar(im, ax=ax, shrink=.8, pad=.03)
        if categories:
            bar.set_ticks(range(len(categories)), labels=categories)


def _pattern_display(cmap, power, vmin, vmax):
    """Power-scale normalized intensity for display, leaving the fitted data untouched."""
    for name, value in [('power', power), ('vmin', vmin), ('vmax', vmax)]:
        if name != 'power' and value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f'{name} must be a finite number.')
    if power <= 0:
        raise ValueError('power must be positive.')
    if vmin is not None and vmax is not None and vmin > vmax:
        raise ValueError('vmin must not exceed vmax.')
    palette = plt.get_cmap(cmap)

    def draw(ax, image, **kwargs):
        # A new norm per panel keeps autoscaling local when limits are omitted.
        low, high = vmin, vmax
        if (low is None) != (high is None):
            finite = np.ma.masked_invalid(image, copy=False)
            if low is None:
                low = min(high, float(np.ma.filled(finite.min(), high)))
                # Equal bounds map to zero, even if every intensity is
                # above the user's upper cutoff. Show saturation instead.
                if low == high:
                    low = float(high) - max(1., abs(float(high)) * 1e-5)
            else:
                high = max(low, float(np.ma.filled(finite.max(), low)))
        norm = PowerNorm(power, vmin=low, vmax=high, clip=True)
        ax.imshow(image, cmap=palette, origin='upper', norm=norm, **kwargs)
    return draw


def _crop_overlay(ax, diag, draw):
    """Draw the representative crop, not a putative fixed slice for all frames."""
    image = diag.reference_image
    draw(ax, image)
    ky, kx = diag.reference_center_px
    h, w = diag.output_shape
    y, x = (np.clip(round(c) - d // 2, 0, n - d)
            for c, d, n in zip((ky, kx), (h, w), image.shape))
    ax.add_patch(Rectangle((x - .5, y - .5), w, h, fill=False, color='#00e1c5', lw=2))
    ax.add_patch(Circle((kx, ky), diag.radius_px, fill=False, color='#ffd166', lw=1.5))
    if diag.search_radius_px:
        ax.add_patch(Circle(diag.search_center_px[::-1], diag.search_radius_px, fill=False,
                            color='#ff9c55', linestyle='--', lw=1.25))
    if diag.radius_scores.size:
        sy, sx = diag.search_center_px
        ax.plot(sx, sy, 'x', color='#ff9c55', ms=6, mew=1.5)
        label = f'Search ({sy:g}, {sx:g})   Fit ({ky:.2f}, {kx:.2f})'
        if diag.reference_ambiguous:
            label += '\nTied reference matches'
    else:
        label = f'Reference ({ky:.2f}, {kx:.2f})'
    brightest = diag.brightest_pixel_px
    if np.linalg.norm(np.subtract(brightest, diag.reference_center_px)) > diag.radius_px:
        ax.plot(*brightest[::-1], '+', color='#f414a1', ms=10, mew=1.8)
        ax.text(.03, .03, '+ reference maximum', transform=ax.transAxes, fontsize=8,
                color='#ff89d5', bbox=dict(facecolor='black', alpha=.75, edgecolor='none'))
    ax.set(xlabel=f'Kx (px)\n{label}', ylabel='Ky (px)',
           title=f'Crop: {h} x {w} ({diag.retained_fraction:.1%} retained)')


def _alignment_flags(diag):
    flags = diag.outlier_mask.astype(int)
    if diag.ambiguous_mask is not None:
        flags[diag.ambiguous_mask] = 5
    flags[diag.rejected_mask] = 2
    flags[diag.missing_mask] = 3
    if diag.final_centers_px is not None:
        flags[diag.accepted_mask & ~diag.valid_mask] = 4
    return flags


def _plot_alignment(diag, *, axis_units, cmap, power, vmin, vmax, figsize, show):
    draw = _pattern_display(cmap, power, vmin, vmax)
    geometry = _scan_axes(diag.scores.shape, diag.real_units, diag.real_conv_factor,
                          diag.real_origin, axis_units)
    fig, axes = plt.subplots(2, 3, figsize=figsize, layout='constrained')
    dy, dx, magnitude, score, status, crop = axes.flat
    shifts = diag.displacement_px
    limit = max(float(np.nanmax(np.abs(shifts))), .01)
    for axis, values, name in ((dy, shifts[..., 0], 'Ky'), (dx, shifts[..., 1], 'Kx')):
        _field(axis, geometry, values, f'{name} displacement (px)', 'RdBu_r',
               vmin=-limit, vmax=limit)
    _field(magnitude, geometry, diag.magnitude_px, 'Displacement magnitude (px)', vmin=0)
    if diag.method == 'disk':
        _field(score, geometry, diag.scores, 'Template correlation', 'cividis')
    else:
        residuals = diag.residual_px
        _field(score, geometry, None if residuals is None else np.linalg.norm(residuals, axis=-1),
               'Residual magnitude (px)', 'magma', vmin=0, empty='Preview: no refinement')
    colors = ['#209387', '#f1bb45', '#d85531', '#667080', '#783d73']
    categories = ['Used', 'Flagged, used', 'Rejected', 'Missing', 'Refit failed']
    if diag.ambiguous_mask is not None and diag.ambiguous_mask.any():
        colors.append('#4775cf')
        categories.append('Tied, used')
    _field(status, geometry, _alignment_flags(diag), 'Fit status', ListedColormap(colors),
           vmin=-.5, vmax=len(colors) - .5, categories=categories)
    _crop_overlay(crop, diag, draw)
    prefix = 'Sample only' if diag.final_centers_px is None else 'Alignment'
    failed = int(diag.accepted_mask.sum() - diag.valid_mask.sum())
    fig.suptitle(f'{prefix} | {diag.template or "COM"} | {diag.valid_mask.sum()} usable, '
                 f'{diag.rejected_mask.sum()} rejected, {diag.missing_mask.sum()} missing'
                 + (f', {failed} failed refits' if failed else ''))
    if show:
        plt.show()
    return fig, axes


def _example_count(n, size):
    if n is None:
        return size
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n <= 0:
        raise ValueError('n must be a positive integer or None.')
    return min(int(n), size)


def _example_ids(positions, count):
    """Spread a small panel over the scan, even on an irregular scan mask."""
    size, ndim = positions.shape
    if size == count:
        return np.arange(size)
    if count == 1:
        center = (positions.min(axis=0) + positions.max(axis=0)) / 2
        return np.array([np.argmin(np.sum((positions - center) ** 2, axis=1))])
    if ndim == 1 or count > 64:
        return np.rint(np.linspace(0, size - 1, count)).astype(int)

    # Equally spaced flat indices can pick only the two outer columns.
    # Start near the middle, then add the farthest remaining scan position.
    chosen = [_example_ids(positions, 1)[0]]
    nearest = np.full(size, np.inf)
    while len(chosen) < count:
        dy, dx = (positions - positions[chosen[-1]]).T
        np.minimum(nearest, dy * dy + dx * dx, out=nearest)
        chosen.append(np.argmax(nearest))
    return np.sort(chosen)


def _plot_alignment_preview(preview, *, n, cmap, power, vmin, vmax, zoom, figsize, show):
    draw = _pattern_display(cmap, power, vmin, vmax)
    diag = preview.diagnostics
    if zoom is not None and (isinstance(zoom, (bool, np.bool_)) or not isinstance(zoom, Real)
                             or not np.isfinite(zoom) or zoom <= 0):
        raise ValueError('zoom must be a positive half-width in pixels or None.')
    count = _example_count(n, len(preview.indices))
    rows = 1 + ceil(count / 3)
    fig, axes = plt.subplots(rows, 3, figsize=figsize or (11, 3.1 * rows + .5),
                             layout='constrained')
    crop, radius, hist = axes[0]
    _crop_overlay(crop, diag, draw)
    if len(diag.radius_scores):
        order = np.argsort(diag.radius_candidates_px)
        radius.plot(diag.radius_candidates_px[order], diag.radius_scores[order], 'o-', color='#126e75')
        radius.axvline(diag.radius_px, color='#cc4f29', linestyle='--')
        position = diag.radius_fit_position
        edge = f' ({position} limit)' if position in ('lower', 'upper') else ''
        radius.set(xlabel='Radius (px)', ylabel='Template correlation',
                   title=f'Selected radius: {diag.radius_px:g} px{edge}')
    else:
        offsets = diag.displacement_px
        radius.scatter(offsets[:, 1], offsets[:, 0], color='#126e75')
        radius.invert_yaxis()
        radius.set_aspect('equal', adjustable='datalim')
        radius.set(xlabel='Kx shift (px)', ylabel='Ky shift (px)',
                   title=f'Fixed radius: {diag.radius_px:g} px')
    magnitude = diag.magnitude_px
    hist.hist(magnitude[np.isfinite(magnitude)], bins='sturges', color='#126e75')
    hist.yaxis.set_major_locator(MaxNLocator(integer=True))
    boundary = diag.search_boundary_mask
    hist.set(xlabel='Distance from reference (px)', ylabel='Patterns',
             title=f'{diag.missing_mask.sum()} missing, {diag.rejected_mask.sum()} rejected')
    if boundary.any() or diag.reference_at_boundary:
        hist.axvline(diag.search_radius_px, color='#bd392c', ls='--')
        hist.set_title(f'{boundary.sum()} near search limit'
                       + (' + reference' if diag.reference_at_boundary else ''), color='#a33222')
    flags = _alignment_flags(diag)
    ids = _example_ids(preview.indices, count)
    # Include an example of each warning, even when displaying a subset.
    warnings = [np.flatnonzero(flags == flag)[0] for flag in (2, 3, 5, 1) if np.any(flags == flag)]
    if boundary.any():
        warnings.append(np.flatnonzero(boundary)[0])
    ids = list(dict.fromkeys(warnings + ids.tolist()))[:count]
    for ax in axes[1:].flat:
        ax.set_axis_off()
    for ax, i in zip(axes[1:].flat, sorted(ids)):
        draw(ax, preview.patterns[i])
        if zoom is not None:
            y0, x0 = diag.reference_center_px
            height, width = diag.reference_image.shape
            ax.set(xlim=(max(-.5, x0 - zoom), min(width - .5, x0 + zoom)),
                   ylim=(min(height - .5, y0 + zoom), max(-.5, y0 - zoom)))
        ky, kx = diag.centers_px[i]
        if np.isfinite(ky) and np.isfinite(kx):
            color = {0: '#00e1c5', 1: '#ffd166', 2: '#ff654c', 5: '#739dff'}[flags[i]]
            ax.add_patch(Circle((kx, ky), diag.radius_px, fill=False, color=color, lw=1.4))
            ax.plot(kx, ky, '+', color=color, ms=6)
        if diag.search_radius_px:
            ax.add_patch(Circle(diag.reference_center_px[::-1], diag.search_radius_px, fill=False,
                                color='#ff9c55', linestyle='--', lw=.9))
        label = ', '.join(str(j) for j in preview.indices[i])
        state = ('', ' flagged', ' rejected', ' missing', ' failed', ' tied')[flags[i]]
        if boundary[i]:
            state += ' limit'
        score = f'  score={diag.scores[i]:.3f}' if np.isfinite(diag.scores[i]) else ''
        ax.set_title(f'[{label}]{score}{state}', fontsize=10)
    fig.suptitle(f'Alignment preview | {len(flags)} of {prod(preview.scan_shape)} patterns '
                 f'| {diag.template or "COM"} | {diag.missing_mask.sum()} missing, '
                 f'{diag.rejected_mask.sum()} rejected | estimated crop')
    if show:
        plt.show()
    return fig, axes


def _plot_strain_reliability(result, *, axis_units, figsize, show):
    geometry = _scan_axes(result.exx.shape, result.real_units, result.real_conv_factor,
                          result.real_origin, axis_units)
    fig, axes = plt.subplots(2, 3, figsize=figsize, layout='constrained')
    fraction, coverage, balance, errors, sensitivity, uncertainty = axes.flat
    _field(fraction, geometry, result.matched_fraction, 'Retained / reference', vmin=0, vmax=1)
    _field(coverage, geometry, result.angular_coverage, 'Angular coverage', vmin=0, vmax=1)
    _field(balance, geometry, result.directional_balance, 'Directional balance', vmin=0, vmax=1)
    _field(errors, geometry, result.relative_fit_rmse, 'Relative peak RMSE', 'magma', vmin=0)
    if result.exx_se is not None:
        _field(sensitivity, geometry, result.max_strain_change, 'Largest deletion change', 'magma', vmin=0)
        strain_se = np.maximum(np.maximum(result.exx_se, result.eyy_se), result.exy_se)
        _field(uncertainty, geometry, strain_se, 'Largest strain SE (jackknife)', 'magma', vmin=0)
    else:
        counts = result.match_counts
        if result.fit_status is not None:
            counts = np.where(result.fit_status == 'masked', np.nan, counts)
        _field(sensitivity, geometry, counts, 'Retained pairs', vmin=0)
        _field(uncertainty, geometry, result.condition_numbers, 'Condition number', 'magma', vmin=0)
    fig.suptitle('Strain fit support | fractions and dimensionless errors')
    if show:
        plt.show()
    return fig, axes


def _plot_peak_diagnostics(fields, *, axis_units, figsize, show):
    metadata = fields.metadata
    geometry = _scan_axes(fields.scan_shape, metadata.get('real_units'), metadata.get('real_conv_factor'),
                          metadata.get('real_origin', (0., 0.)), axis_units)
    fig, axes = plt.subplots(2, 3, figsize=figsize, layout='constrained')
    counts, total, score, repair, coverage, histogram = axes.flat
    _field(counts, geometry, fields['observed_counts'], 'Measured peaks', vmin=0)
    _field(total, geometry, fields['total_intensity'], 'Sum of measured windows', 'magma',
           empty='Not integrated\nSet intensity_radius during detection')
    _field(score, geometry, fields['median_score'], 'Median peak score', 'cividis')
    _field(repair, geometry, fields['repair_fraction'], 'Repaired fraction', 'magma', vmin=0, vmax=1)
    labels = ('skipped', 'empty', 'repaired_only', 'measured')
    codes = np.select([fields['status'] == label for label in labels], np.arange(4), default=-1)
    _field(coverage, geometry, codes, 'Detection status',
           ListedColormap(['#8894a3', '#f5c86e', '#b45c89', '#188274']),
           vmin=-.5, vmax=3.5, categories=('Skipped', 'Empty', 'Repair only', 'Measured'))
    values = fields['observed_counts'][fields.processed_mask]
    if values.size:
        maximum = int(values.max())
        bins = np.arange(maximum + 2) - .5 if maximum <= 50 else 40
        histogram.hist(values, bins=bins, color='#126e75')
        histogram.xaxis.set_major_locator(MaxNLocator(integer=True))
        histogram.yaxis.set_major_locator(MaxNLocator(integer=True))
    histogram.set(title='Processed positions', xlabel='Measured peaks', ylabel='Patterns')
    fig.suptitle(f'Peak detection | {values.size} processed, {codes.size - values.size} skipped, '
                 f'{np.count_nonzero(codes == 1)} empty')
    if show:
        plt.show()
    return fig, axes


def _peak_indices(peaks, indices, n):
    if indices is None:
        eligible = np.argwhere(peaks.processed_mask)
        if not len(eligible):
            raise ValueError('No processed positions. Provide indices explicitly to inspect skipped patterns.')
        return eligible[_example_ids(eligible, _example_count(n, len(eligible)))]
    indices = np.asarray(indices)
    ndim = len(peaks.scan_shape)
    if indices.ndim == 1:
        indices = indices[:, None] if ndim == 1 else indices[None, :]
    if (indices.dtype.kind not in 'iu' or not indices.size or indices.ndim != 2
            or indices.shape[1] != ndim or (indices < 0).any() or (indices >= peaks.scan_shape).any()):
        raise ValueError(f'indices must contain integer scan positions inside shape {peaks.scan_shape}.')
    return indices


def _plot_peak_examples(peaks, *, n, data, indices, axis_units, cmap, power, vmin, vmax, figsize, show):
    draw = _pattern_display(cmap, power, vmin, vmax)
    indices = _peak_indices(peaks, indices, n)
    height, width = peaks.metadata['pattern_shape']
    if data is not None:
        if getattr(data, 'shape', None) != peaks.scan_shape + (height, width):
            raise ValueError('data must match the peak scan and original detector shape.')
        if getattr(data, 'closed', False):
            raise ValueError('The diffraction source is closed. Reopen it or omit data.')
        axes = getattr(data, 'axis_names', None)
        if axes and axes[-2:] != ('Ky', 'Kx'):
            raise ValueError('Peak overlays require Cartesian diffraction patterns.')
    calibration = peaks.metadata.get('source_metadata', {})
    factor = calibration.get('reciprocal_conv_factor')
    units, scale, _ = _resolve_unit_mode(axis_units, calibration.get('reciprocal_units'), factor)
    unit_text = _format_reciprocal_unit_text(units)
    calibrated = peaks.metadata['coordinate_unit_mode'] == 'calibrated'
    if calibrated and (factor is None or not np.isfinite(factor) or factor <= 0):
        raise ValueError('Calibrated peaks require a positive stored reciprocal conversion factor.')
    scale = 1.0 if scale is None else scale
    extent = np.array([-width, width, -height, height]) * (.5 * scale)
    cols = min(3, len(indices))
    rows = ceil(len(indices) / cols)
    fig, axes = plt.subplots(rows, cols, squeeze=False, layout='constrained',
                             figsize=figsize or (3.8 * cols, 3.5 * rows + .45))
    for ax in axes.flat:
        ax.set_axis_off()
    try:
        for ax, index in zip(axes.flat, indices):
            ax.set_axis_on()
            idx = tuple(int(i) for i in index)
            if data is not None:
                if hasattr(data, 'get_dp'):
                    pattern = data.get_dp(*idx, selection_units='pixels').array
                else:
                    pattern = data[idx]
                draw(ax, pattern, extent=extent)
            else:
                ax.set_facecolor('#152234')
            y, x = peaks.coords[idx].T.astype(float, copy=False)
            if calibrated:
                ky, kx = y * (scale / factor), x * (scale / factor)
            else:
                ky, kx = ((height - 1) / 2 - y) * scale, (x - (width - 1) / 2) * scale
            repaired = peaks.synthetic_mask[idx]
            ax.scatter(kx[~repaired], ky[~repaired], s=50, facecolors='none', edgecolors='#12dccc',
                       linewidths=1.2, label='Measured')
            ax.scatter(kx[repaired], ky[repaired], s=45, color='#fc8244', marker='x',
                       linewidths=1.3, label='Repaired')
            title = f'{np.count_nonzero(~repaired)} measured, {repaired.sum()} repaired'
            if not peaks.processed_mask[idx]:
                title = 'skipped'
            elif not len(y):
                title = 'no detections'
            label = ', '.join(map(str, idx))
            ax.set(title=f'[{label}]  {title}', xlim=extent[:2], ylim=extent[2:], aspect='equal',
                   xlabel=f'Kx ({unit_text})', ylabel=f'Ky ({unit_text})')
        fig.suptitle('Peak examples | circles: measured | crosses: symmetry repairs')
        if show:
            plt.show()
        return fig, axes
    except Exception:
        plt.close(fig)
        raise



def _plot_measurements(result, *, axis_units, figsize, show):
    """Summarize refined spots without pooling masked or rejected measurements."""
    from collections import Counter

    single = not result.scan_shape
    geometry = _scan_axes(result.scan_shape or (1,), result.real_units, result.real_conv_factor,
                          result.real_origin, axis_units)
    fig, axes = plt.subplots(2, 3, figsize=figsize, layout='constrained')
    values = np.full((5, *(result.status.shape if single else result.scan_shape)), np.nan)
    statuses = Counter()
    for idx in np.ndindex(result.scan_shape):
        labels = result.status[idx]
        statuses.update(labels)
        if not result.processed_mask[idx]:
            continue
        good = labels == 'success'
        if single:
            values[0] = good
        else:
            values[0][idx] = good.sum()
        for col, local in enumerate((
            result.intensity[idx], result.snr[idx],
            np.linalg.norm(result.displacement_px[idx], axis=-1),
            np.linalg.norm(result.center_se_px[idx], axis=-1) / np.sqrt(2.),
        ), 1):
            if single:
                values[col] = local
            else:
                keep = good & np.isfinite(local)
                if keep.any():
                    values[col][idx] = np.median(local[keep])
    titles = ('Accepted' if single else 'Accepted peaks', 'Net intensity', 'Contrast SNR',
              'Displacement (px)', 'Center SE, RMS per axis (px)')
    for k, (ax, title, cmap) in enumerate(zip(
            axes.flat, titles, ('viridis', 'magma', 'cividis', 'inferno', 'magma'))):
        if not single and k:
            title = 'Median ' + title[0].lower() + title[1:]
        empty = 'No finite measurements'
        if k == 4:
            if result.method in ('CoM', 'gaussian', 'elliptical_gaussian'):
                empty = f'No center SE for {result.method}\nTry background_com or gaussian_background'
            else:
                empty = 'No usable center errors\nCheck noise and accepted rows'
        _field(ax, geometry, values[k], title, cmap, vmin=0 if k in (0, 3, 4) else None, empty=empty)
        if single:
            ax.set_xlabel('Peak index')
    ax = axes.flat[-1]
    if statuses:
        names = list(statuses)
        colors = ['#126e75' if name == 'success' else '#b36032' for name in names]
        bars = ax.barh(names, list(statuses.values()), color=colors)
        ax.bar_label(bars, padding=3)
        ax.margins(x=.2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        ax.text(.5, .5, 'No seeds', ha='center', transform=ax.transAxes)
    ax.set(title='Measurement status', xlabel='Seeds')
    processed = result.processed_mask.sum()
    fig.suptitle(f'{result.method} | {processed} processed, '
                 f'{result.processed_mask.size - processed} skipped | '
                 f'{statuses["success"]} accepted spots')
    if show:
        plt.show()
    return fig, axes



def _plot_measured_spot(result, data, peak, *, index, cmap, power, vmin, vmax, figsize, show):
    """Read a single pattern, crop the displayed pixels, and keep absolute axes."""
    from fourdenoise_localization import _ring_outer

    if getattr(data, 'shape', None) != result.scan_shape + result.pattern_shape:
        raise ValueError('data must match the original scan and detector dimensions.')
    if getattr(data, 'closed', False):
        raise ValueError('Reopen the diffraction source to inspect this spot.')
    axes = getattr(data, 'axis_names', None)
    if getattr(data, 'is_polar', False) or (axes and axes[-2:] != ('Ky', 'Kx')):
        raise ValueError('Spot overlays require Cartesian diffraction patterns.')
    if index is None:
        idx = ()
    elif isinstance(index, (tuple, list)):
        idx = tuple(index)
    else:
        idx = (index,)
    if len(idx) != len(result.scan_shape) or any(
            isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < dim
            for i, dim in zip(idx, result.scan_shape)):
        raise ValueError(f'index must address one pattern in scan shape {result.scan_shape}.')
    if isinstance(peak, bool) or not isinstance(peak, Integral) or not 0 <= peak < len(result.seeds[idx]):
        raise ValueError('peak must be a valid zero-based seed number for this pattern.')
    seed = result.seeds[idx][peak]
    if not (np.isfinite(seed).all() and (seed >= 0).all() and (seed < result.pattern_shape).all()):
        raise ValueError('This seed is outside the detector or nonfinite.')
    if hasattr(data, 'get_dp'):
        pattern = data.get_dp(*idx, selection_units='pixels').array
    else:
        pattern = getattr(data, 'array', data)[idx]
    radius = result.radii_px[idx][peak]
    outer = _ring_outer(radius)
    y0, x0 = np.maximum(0, np.floor(seed - outer - 1)).astype(int)
    y1, x1 = np.minimum(result.pattern_shape, np.ceil(seed + outer + 2)).astype(int)
    draw = _pattern_display(cmap, power, vmin, vmax)
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    try:
        extent = (x0 - .5, x1 - .5, y1 - .5, y0 - .5)
        draw(ax, pattern[y0:y1, x0:x1], extent=extent, interpolation='nearest')
        ax.add_patch(Circle(seed[::-1], radius, fill=False, ec='#ffd17b', lw=1.3))
        ax.add_patch(Circle(seed[::-1], outer, fill=False, ec='#ffd17b', ls='--', lw=1.2))
        ax.scatter(*seed[::-1], marker='+', s=95, color='#ffd17b', label='Seed')
        center = result.centers[idx][peak]
        if np.isfinite(center).all():
            ax.scatter(*center[::-1], marker='o', s=105, facecolors='none', linewidths=1.7,
                       edgecolors='#12dccc', label='Refined')
        status, snr = result.status[idx][peak], result.snr[idx][peak]
        text = f'{snr:.2f}' if np.isfinite(snr) else 'unknown'
        location = f'{idx} | ' if idx else ''
        ax.set(title=f'{location}Peak {peak}: {status} | SNR {text}', aspect='equal',
               xlim=extent[:2], ylim=extent[2:], xlabel='Kx (px)', ylabel='Ky (px)')
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.14), ncol=2,
                  facecolor='#172632', labelcolor='white', framealpha=1)
        if show:
            plt.show()
        return fig, ax
    except Exception:
        plt.close(fig)
        raise
