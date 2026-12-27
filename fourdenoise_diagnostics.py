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
    if categories:
        # Categories can be signed (-1, 0, 1), not just zero-based codes.
        ticks = np.arange(len(categories)) + (vmin + .5 if vmin is not None else 0)
    if geometry is None:
        ax.set_xlabel('Pattern index')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if categories:
            ax.scatter(np.arange(len(values)), values, c=values, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_yticks(ticks, categories)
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
            bar.set_ticks(ticks, labels=categories)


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


def _plot_reference(ref, *, axis_units, figsize, show):
    geometry = _scan_axes(ref.mask.shape, ref.real_units, ref.real_conv_factor, ref.real_origin, axis_units)
    fig, axes = plt.subplots(1, 3, figsize=figsize, layout='constrained')
    selected, peaks, errors = axes
    codes = ref.mask.astype(int) + ref.contributing_mask
    _field(selected, geometry, codes, 'Reference region',
           ListedColormap(['#d7dfe2', '#eba74e', '#047c70']), vmin=-.5, vmax=2.5,
           categories=('Outside', 'Excluded', 'Used'))
    units = 'px' if ref.peak_units == 'pixels' else _format_reciprocal_unit_text(ref.reciprocal_units)
    xy = ref.observations[:, ref.valid_mask]
    peaks.scatter(xy[..., 1], xy[..., 0], s=8, alpha=.18, color='#5e7785', rasterized=True)
    peaks.scatter(ref.centers[:, 1], ref.centers[:, 0], marker='+', s=72, color='#c14310')
    for k in np.flatnonzero(ref.valid_mask):
        peaks.annotate(str(k), ref.centers[k, ::-1], xytext=(4, 3), textcoords='offset points', fontsize=8)
    if ref.peak_units == 'pixels':
        peaks.set_xlim(-.5, ref.pattern_shape[1] - .5)
        peaks.set_ylim(ref.pattern_shape[0] - .5, -.5)
    peaks.set_aspect('equal', adjustable='box')
    peaks.set(title='Observations and reference (+)', xlabel=f'Kx ({units})', ylabel=f'Ky ({units})')
    idx = np.arange(len(ref.counts))
    for array, label, color in ((ref.spread, 'Observed SD', '#547697'),
                                (ref.center_se, 'Reference SE', '#b54412')):
        errors.plot(idx, np.linalg.norm(array, axis=1), '.-', lw=1.2, label=label, color=color)
    errors.set(title='Coordinate dispersion', xlabel='Reflection row', ylabel=f'Combined Ky, Kx ({units})')
    errors.xaxis.set_major_locator(MaxNLocator(integer=True))
    errors.grid(alpha=.2)
    errors.legend(frameon=False)
    if not np.any(ref.counts > 1):
        errors.text(.5, .5, 'No repeated observations', ha='center', transform=errors.transAxes)
    fig.suptitle(f'{ref.method} | {ref.contributing_mask.sum()} contributing positions | '
                 f'{ref.valid_mask.sum()} of {len(idx)} reflections')
    if show:
        plt.show()
    return fig, axes


def _limits(values, vmin=None, vmax=None):
    for v in (vmin, vmax):
        if v is not None and (isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not np.isfinite(v)):
            raise ValueError('vmin and vmax must be finite numbers or None.')
    if vmin is not None and vmax is not None and vmin >= vmax:
        raise ValueError('vmin must be smaller than vmax.')
    if vmin is None and vmax is None and np.isfinite(values).any():
        bound = max(float(np.nanmax(np.abs(values))), np.finfo(float).eps)
        return -bound, bound
    return vmin, vmax


def _frame_label(result):
    if result.output_frame == 'real':
        return 'Real frame (R/Q calibration)'
    if result.basis_angle_deg:
        return f'Detector basis, manual {result.basis_angle_deg:g} deg'
    return 'Detector basis'


def _plot_strain_component(result, component, uncertainty, level, cmap, vmin, vmax,
                           axis_units, mask, figsize, show):
    from fourdenoise_reference import _component

    _component(component)
    if not isinstance(uncertainty, (bool, np.bool_)):
        raise TypeError('uncertainty must be Boolean in StrainResult.show().')
    values = getattr(result, component)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype.kind != 'b' or mask.shape != values.shape:
            raise ValueError(f'mask must be Boolean with shape {values.shape}.')
        values = np.where(mask, values, np.nan)
    if uncertainty:
        lower, upper = result.confidence_interval(component, level)
        se = np.where(np.isfinite(values), getattr(result, component + '_se'), np.nan)
        reliable = np.isfinite(se) & (se > 64 * np.finfo(float).eps)
        sign = np.where(reliable, (lower > 0).astype(float) - (upper < 0), np.nan)
    geometry = _scan_axes(values.shape, result.real_units, result.real_conv_factor,
                          result.real_origin, axis_units)
    low, high = _limits(values, vmin, vmax)
    units = 'rad' if component == 'erot' else 'fraction'
    size = figsize or ((14, 4.6) if uncertainty else (6, 5))
    fig, axes = plt.subplots(1, 3 if uncertainty else 1, figsize=size, layout='constrained')
    ax = axes[0] if uncertainty else axes
    _field(ax, geometry, values, f'{component} ({units})', cmap, vmin=low, vmax=high)
    if uncertainty:
        label = 'Jackknife' if result.uncertainty == 'jackknife' else 'Monte Carlo'
        _field(axes[1], geometry, se, f'{label} SE ({units})', 'magma', vmin=0)
        _field(axes[2], geometry, sign, f'{level:.1%} interval vs. zero',
               ListedColormap(['#b4412d', '#e3e6e8', '#155c85']), vmin=-1.5, vmax=1.5,
               categories=('Below', 'Includes 0', 'Above'), empty='No positive finite SE')
        note = '' if result.reference_noise is None else f' | reference: {result.reference_noise}'
        if result.bootstrap_groups is not None:
            note = ' | reference: grouped bootstrap'
        fig.suptitle(f'{_frame_label(result)} | pointwise normal intervals{note}')
    else:
        fig.suptitle(_frame_label(result))
    if show:
        plt.show()
    return fig, axes


def _plot_reference_sensitivity(result, component, candidate, zero_tolerance,
                                axis_units, figsize, cmap, show):
    all_regions = isinstance(candidate, str) and candidate == 'all'
    if not all_regions and (isinstance(candidate, (bool, np.bool_)) or not isinstance(candidate, Integral)
                            or not 1 <= candidate < len(result.results)):
        raise ValueError("candidate must be 'all' or index an alternative reference, starting at 1.")
    metrics = result.compare(component, zero_tolerance=zero_tolerance)
    first = result.results[0]
    common = metrics['common_mask']
    geometry = _scan_axes(common.shape, first.real_units, first.real_conv_factor,
                          first.real_origin, axis_units)
    baseline = np.where(common, getattr(first, component), np.nan)
    units = 'radians' if component == 'erot' else 'fraction'
    flag_colors = ListedColormap(['#d7dfe2', '#9f362a'])
    if all_regions:
        fig, axes = plt.subplots(1, 3, figsize=figsize or (13, 4.5), layout='constrained')
        low, high = _limits(baseline)
        _field(axes[0], geometry, baseline, f'{component} | baseline', cmap, vmin=low, vmax=high)
        _field(axes[1], geometry, metrics['span'], 'Range across references', 'magma', vmin=0.)
        flags = np.where(common, metrics['sign_disagreement'], np.nan)
        title = f'Opposite signs: {metrics["sign_disagreement_count"]} / {common.sum()}'
        _field(axes[2], geometry, flags, title, flag_colors, vmin=-.5, vmax=1.5,
               categories=('No', 'Yes'))
        fig.suptitle(f'{_frame_label(first)} | {component} ({units}) | {len(result.results)} references')
        if show:
            plt.show()
        return fig, axes
    other = result.results[candidate]
    fig, axes = plt.subplots(2, 3, figsize=figsize or (13, 7), layout='constrained')
    a, b, regions, change, spatial, signs = axes.flat
    alternate = np.where(common, getattr(other, component), np.nan)
    low, high = _limits([baseline, alternate])
    _field(a, geometry, baseline, f'{component} | baseline', cmap, vmin=low, vmax=high)
    _field(b, geometry, alternate, f'{component} | alternative {candidate}', cmap, vmin=low, vmax=high)
    codes = first.reference.contributing_mask.astype(int) + 2 * other.reference.contributing_mask
    _field(regions, geometry, codes, 'Contributing positions',
           ListedColormap(['#e0e6e8', '#137d74', '#dd7c2b', '#4a435e']), vmin=-.5, vmax=3.5,
           categories=('Neither', 'Baseline', 'Alternative', 'Both'))
    for ax, key, title in ((change, 'difference', 'Alternative minus baseline'),
                            (spatial, 'centered_difference', 'After subtracting offset')):
        difference = metrics[key][candidate]
        low, high = _limits(difference)
        _field(ax, geometry, difference, title, cmap, vmin=low, vmax=high)
    flips = np.where(common, metrics['sign_changed'][candidate], np.nan)
    _field(signs, geometry, flips, f'Sign changes: {metrics["sign_change_count"][candidate]} / {common.sum()}',
           flag_colors, vmin=-.5, vmax=1.5,
           categories=('No', 'Yes'))
    fig.suptitle(f'{_frame_label(first)} | {component} ({units}) | mean shift {metrics["offset"][candidate]:+.3g} | '
                 f'spatial RMS {metrics["spatial_rms"][candidate]:.3g}')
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
        if result.max_strain_change is not None:
            _field(sensitivity, geometry, result.max_strain_change, 'Largest deletion change', 'magma', vmin=0)
        else:
            _field(sensitivity, geometry, result.erot_se, 'Rotation SE (rad)', 'magma', vmin=0)
        strain_se = np.maximum(np.maximum(result.exx_se, result.eyy_se), result.exy_se)
        _field(uncertainty, geometry, strain_se, f'Largest strain SE ({result.uncertainty})', 'magma', vmin=0)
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



_CENTER_LABELS = {
    'CoM': 'CoM', 'background_com': 'Corrected CoM', 'gaussian_background': 'Gaussian + plane',
    'template': 'Template', 'disk_edge': 'Disk edge', 'gaussian': 'Gaussian',
    'elliptical_gaussian': 'Elliptical Gaussian',
}


def _plot_localization_comparison(comparison, baseline, *, common_only, axis_units, cmap,
                                  vmax, figsize, show):
    """Use common scales for coverage and disagreement, not an accuracy ranking."""
    first = comparison[baseline]
    if not isinstance(common_only, (bool, np.bool_)):
        raise TypeError('common_only must be boolean.')
    if vmax is not None and (isinstance(vmax, bool) or not isinstance(vmax, Real)
                             or not np.isfinite(vmax) or vmax <= 0):
        raise ValueError('vmax must be a positive finite number of pixels.')
    geometry = _scan_axes(first.scan_shape, first.real_units, first.real_conv_factor,
                          first.real_origin, axis_units)
    palette = plt.get_cmap(cmap)
    common = comparison.common_mask
    methods = (baseline,) + tuple(m for m in comparison.methods if m != baseline)
    coverage, distances = {}, {}
    ragged = common.dtype == object
    if ragged:
        attempts = np.empty(first.scan_shape, dtype=int)
        for idx in np.ndindex(first.scan_shape):
            status = first.status[idx]
            attempts[idx] = np.count_nonzero((status != 'masked') & (status != 'synthetic'))
    else:
        attempts = np.count_nonzero((first.status != 'masked') & (first.status != 'synthetic'), axis=-1)
    for name in methods:
        accepted = comparison[name].valid_mask
        fraction = np.full(first.scan_shape, np.nan)
        median = np.full(first.scan_shape, np.nan)
        delta = None if name == baseline else comparison.distance_px(name, baseline)
        if ragged:
            for idx in np.ndindex(first.scan_shape):
                if not attempts[idx]:
                    continue
                fraction[idx] = accepted[idx].sum() / attempts[idx]
                if name == baseline:
                    median[idx] = common[idx].sum()
                else:
                    local = delta[idx][common[idx]] if common_only else delta[idx]
                    if np.any(np.isfinite(local)):
                        median[idx] = np.nanmedian(local)
        else:
            np.divide(accepted.sum(axis=-1), attempts, out=fraction, where=attempts > 0)
            if name == baseline:
                median = np.where(attempts > 0, common.sum(axis=-1), np.nan)
            else:
                if common_only:
                    delta[~common] = np.nan
                paired = np.isfinite(delta).any(axis=-1)
                if paired.any():
                    median[paired] = np.nanmedian(delta[paired], axis=-1)
        coverage[name] = fraction
        distances[name] = median
    if vmax is None:
        vmax = max([.001] + [float(np.nanmax(values)) for name, values in distances.items()
                             if name != baseline and np.isfinite(values).any()])

    fig, axes = plt.subplots(len(methods), 2, figsize=figsize or (9, 3.4 * len(methods)),
                             layout='constrained')
    try:
        for name, (left, right) in zip(methods, axes):
            label = _CENTER_LABELS.get(name, name)
            _field(left, geometry, coverage[name], f'{label} | coverage',
                   'viridis', vmin=0, vmax=1, empty='No measured seeds')
            if name == baseline:
                values = distances[name]
                hi = max(1, np.nanmax(values)) if np.any(np.isfinite(values)) else 1
                _field(right, geometry, values, 'Accepted by all | count',
                       'cividis', vmin=0, vmax=hi, empty='No measured seeds')
            else:
                _field(right, geometry, distances[name], 'Median separation (px)',
                       palette, vmin=0, vmax=vmax, empty='No shared fits')
        scope = 'all-method intersection' if common_only else 'pairwise intersection'
        fig.suptitle(f'Center agreement with {_CENTER_LABELS.get(baseline, baseline)} | {scope}')
        if show:
            plt.show()
        return fig, axes
    except Exception:
        plt.close(fig)
        raise


def _plot_localization_spot(comparison, data, peak, *, index, cmap, power, vmin, vmax,
                            figsize, show):
    """Display the seed and all independently fitted centers on a single patch."""
    first = comparison[comparison.methods[0]]
    idx, seed, pattern = _spot_inputs(first, data, peak, index)
    draw = _pattern_display(cmap, power, vmin, vmax)
    radius = first.radii_px[idx][peak]
    margin = radius + max(2., radius / 2)
    y0, x0 = np.maximum(0, np.floor(seed - margin)).astype(int)
    y1, x1 = np.minimum(first.pattern_shape, np.ceil(seed + margin + 1)).astype(int)
    extent = (x0 - .5, x1 - .5, y1 - .5, y0 - .5)
    colors = ('#70dbff', '#ffb05d', '#f3a4ff', '#73f4a3', '#fff489', '#ff6a80', '#c9befb')
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    try:
        draw(ax, pattern[y0:y1, x0:x1], extent=extent, interpolation='nearest')
        ax.add_patch(Circle(seed[::-1], radius, fill=False, ec='#dee6f1', lw=1, ls=':'))
        ax.plot(*seed[::-1], '+', ms=12, color='white', label='Seed')
        for i, name in enumerate(comparison.methods):
            m = comparison[name]
            label = _CENTER_LABELS.get(name, name)
            status = m.status[idx][peak]
            y, x = m.centers[idx][peak]
            if status != 'success':
                ax.plot([], [], color='none', label=f'{label}: {status}')
                continue
            marker = 'os^DxvP'[i]
            ax.plot(x, y, marker=marker, color=colors[i], ls='none', mew=1.8, ms=9 + i,
                    fillstyle='none', label=f'{label}: ({y:.2f}, {x:.2f})')
            if m.disk_radius_px is not None:
                ax.add_patch(Circle((x, y), m.disk_radius_px[idx][peak], fill=False,
                                    ec=colors[i], lw=1.2))
        ax.set(title=f'Pattern {idx} | peak {peak}', xlim=extent[:2], ylim=extent[2:],
               aspect='equal', xlabel='Kx (px)', ylabel='Ky (px)')
        ax.legend(title='(Ky, Kx) in pixels', loc='center left', bbox_to_anchor=(1, .5),
                  facecolor='#172632', labelcolor='white', framealpha=1,
                  fontsize=9, handlelength=1.4).get_title().set_color('white')
        if show:
            plt.show()
        return fig, ax
    except Exception:
        plt.close(fig)
        raise


def _spot_inputs(result, data, peak, index):
    """Validate the image and select one indexed detector observation."""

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
    return idx, seed, pattern


def _plot_measured_spot(result, data, peak, *, index, cmap, power, vmin, vmax, figsize, show):
    """Read a single pattern, crop the displayed pixels, and keep absolute axes."""
    from fourdenoise_localization import _ring_outer

    idx, seed, pattern = _spot_inputs(result, data, peak, index)
    radius = result.radii_px[idx][peak]
    outer = _ring_outer(radius)
    nearby = np.empty(0, dtype=int)
    if result.group_id is not None and result.group_size[idx][peak] > 1:
        ids = result.group_id[idx]
        nearby = np.flatnonzero((ids == ids[peak]) & (np.arange(len(ids)) != peak))
    lo, hi = seed - outer, seed + outer
    if len(nearby):
        coords, radii = result.seeds[idx][nearby], result.radii_px[idx][nearby, None]
        lo = np.minimum(lo, (coords - radii).min(axis=0))
        hi = np.maximum(hi, (coords + radii).max(axis=0))
    y0, x0 = np.maximum(0, np.floor(lo - 1)).astype(int)
    y1, x1 = np.minimum(result.pattern_shape, np.ceil(hi + 2)).astype(int)
    draw = _pattern_display(cmap, power, vmin, vmax)
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    try:
        extent = (x0 - .5, x1 - .5, y1 - .5, y0 - .5)
        draw(ax, pattern[y0:y1, x0:x1], extent=extent, interpolation='nearest')
        ax.add_patch(Circle(seed[::-1], radius, fill=False, ec='#ffd17b', lw=1.3))
        ax.add_patch(Circle(seed[::-1], outer, fill=False, ec='#ffd17b', ls='--', lw=1.2))
        ax.scatter(*seed[::-1], marker='+', s=95, color='#ffd17b', label='Seed')
        if len(nearby):
            others = result.centers[idx][nearby]
            for point, r in zip(coords, radii[:, 0]):
                ax.add_patch(Circle(point[::-1], r, fill=False, ec='#acbcdf', lw=1.1, ls=':'))
            ax.scatter(coords[:, 1], coords[:, 0], marker='+', s=80,
                       color='#acbcdf', label='Joint seeds')
            finite = others[np.isfinite(others).all(axis=1)]
            if len(finite):
                ax.scatter(finite[:, 1], finite[:, 0], marker='s', s=70, facecolors='none',
                           linewidths=1.4, edgecolors='#83caff', label='Joint centers')
        center = result.centers[idx][peak]
        if np.isfinite(center).all():
            if result.disk_radius_px is not None:
                size = result.disk_radius_px[idx][peak]
                ax.add_patch(Circle(center[::-1], size, fill=False, ec='#12dccc', lw=1.5,
                                    label=f'Fitted rim ({size:.2f} px)'))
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
