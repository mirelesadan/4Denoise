"""Common coordinate names, numeric scales and reader-side axis ordering."""
from numbers import Integral

import numpy as np


_ROLE_NAMES = {
    'Ry': {'ry', 'r_y', 'scan_y', 'scan y', 'real_y', 'real y'},
    'Rx': {'rx', 'r_x', 'scan_x', 'scan x', 'real_x', 'real x'},
    # External Q labels are aliases on input, never the internal axis names.
    'Ky': {'ky', 'k_y', 'qy', 'q_y', 'detector_y', 'detector y', 'reciprocal_y', 'reciprocal y'},
    'Kx': {'kx', 'k_x', 'qx', 'q_x', 'detector_x', 'detector x', 'reciprocal_x', 'reciprocal x'},
}


_UNITS = {
    'm': ('length', 1.0), 'meter': ('length', 1.0), 'metre': ('length', 1.0),
    'mm': ('length', 1e-3), 'um': ('length', 1e-6),
    '\u00b5m': ('length', 1e-6), '\u03bcm': ('length', 1e-6),
    'nm': ('length', 1e-9), 'nanometer': ('length', 1e-9), 'nanometre': ('length', 1e-9),
    'pm': ('length', 1e-12), 'angstrom': ('length', 1e-10),
    'angstroms': ('length', 1e-10), '\u00e5': ('length', 1e-10),
    'rad': ('angle', 1.0), 'radian': ('angle', 1.0),
    'mrad': ('angle', 1e-3), 'milliradian': ('angle', 1e-3),
    'deg': ('angle', np.pi / 180), 'degree': ('angle', np.pi / 180),
    'degrees': ('angle', np.pi / 180),
}


def _unit_description(units):
    """Recognize microscopy lengths, inverse lengths and angular pixel scales."""
    if not isinstance(units, str):
        return None
    key = units.strip().lower().replace(' ', '').replace('\u2212', '-')
    inverse = False
    if key.startswith('1/'):
        key, inverse = key[2:].strip('()'), True
    elif key.endswith(('^-1', '**-1', '-1')):
        for suffix in ('**-1', '^-1', '-1'):
            if key.endswith(suffix):
                key, inverse = key[:-len(suffix)].strip('()'), True
                break
    if key == 'a' and inverse:
        key = 'angstrom'
    description = _UNITS.get(key)
    if description is None or (inverse and description[0] != 'length'):
        return None
    return ('inverse_length', 1 / description[1]) if inverse else description


def _uniform_coordinate_step(values):
    """Infer signed spacing from a 1D regular axis or return None.

    Reject coincident samples and reversals. Check the line through both ends
    rather than comparing adjacent differences, whose cancellation error grows
    with the coordinate magnitude, especially in float32 acquisition records.
    """
    values = np.asarray(values)
    if values.ndim != 1 or values.size < 2 or values.dtype.kind not in 'iuf':
        return None
    if values.dtype.kind in 'iu':
        # Do not take differences in an unsigned dtype or round 64-bit counts.
        step = int(values[1]) - int(values[0])
        if not step or int(values[-1]) - int(values[0]) != (values.size - 1) * step:
            return None
        if step > 0:
            ordered = values[1:] > values[:-1]
        else:
            ordered = values[1:] < values[:-1]
        return float(step) if ordered.all() and np.all(np.diff(values) == np.diff(values[:2])) else None
    coords = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(coords)):
        return None
    step = (float(coords[-1]) - float(coords[0])) / (values.size - 1)
    if not np.isfinite(step) or step == 0:
        return None
    if not np.all(coords[1:] > coords[:-1] if step > 0 else coords[1:] < coords[:-1]):
        return None
    expected = coords[0] + np.arange(coords.size) * step
    magnitude = np.max(np.abs(coords))
    tolerance = max(1e-7 * abs(step), 2 * np.finfo(values.dtype).eps * magnitude)
    return step if np.all(np.abs(coords - expected) <= tolerance) else None


def _axis_names(ndim, *, polar=False, cepstral=False):
    """Return the package's effective axes, not a file's original labels."""
    leading = {2: (), 3: ('N',), 4: ('Ry', 'Rx')}.get(ndim)
    if leading is None:
        return None
    if polar:
        return leading + ('Kr', 'Ktheta')
    if cepstral:
        return leading + ('Cy', 'Cx')
    return leading + ('Ky', 'Kx')


def _unfolded_axis_names(metadata, ndim):
    """Describe data layout without loading potentially large undo arrays."""
    domain = metadata.get('domain')
    y, x = metadata.get('detector_axes', ('Ky', 'Kx'))
    if metadata.get('method') == 'coordinate_aligned':
        return (f'Ry*{y}', f'Rx*{x}') if domain == 'real' else (f'{y}*Ry', f'{x}*Rx')
    axes = {'real': ('Ry*Rx', y, x), 'reciprocal': (f'{y}*{x}', 'Ry', 'Rx'),
            'both': ('Ry*Rx', f'{y}*{x}')}.get(domain)
    return axes if axes and len(axes) == ndim else None


def _require_pattern_axes(axes, operation):
    """Do not treat unfolded real-space images as diffraction patterns."""
    if axes and axes[-2:] not in (('Ky', 'Kx'), ('Kr', 'Ktheta'), ('Cy', 'Cx')):
        raise ValueError(
            f'{operation} requires diffraction patterns, not unfolded axes {axes}. '
            'Use unfold(undo=True) first.'
        )


def _axis_permutation(ndim, order):
    """Validate indices in analysis-axis order, as for numpy.transpose."""
    try:
        order = tuple(order)
    except TypeError as exc:
        raise ValueError('axis_order must be a permutation of source axis indices.') from exc
    if len(order) != ndim or any(not isinstance(i, Integral) or isinstance(i, (bool, np.bool_))
                                for i in order):
        raise ValueError(f'axis_order must contain {ndim} integer source axis indices.')
    if set(order) != set(range(ndim)):
        raise ValueError(f'axis_order must be a permutation of range({ndim}).')
    return tuple(map(int, order))


def _labeled_order(names):
    """Return None for unlabeled axes, reject partial or duplicated roles."""
    target = _axis_names(len(names))
    if target is None:
        return None
    labels = [str(name).strip().lower() for name in names]
    roles = [next((role for role, aliases in _ROLE_NAMES.items() if name in aliases), None)
             for name in labels]
    if not any(roles):
        return None
    if len(roles) == 3 and roles.count(None) == 1:
        roles[roles.index(None)] = 'N'
    if set(roles) != set(target):
        raise ValueError(
            f'Incomplete or ambiguous source axes {tuple(names)}. '
            f'Supply axis_order with source indices for {target}.'
        )
    return tuple(roles.index(name) for name in target)


class _OrderedArray:
    """Expose a read-only canonical axis order without transposing a full file."""

    def __init__(self, array, order):
        self._array = array
        self._order = order
        self.shape = tuple(int(array.shape[i]) for i in order)
        self.dtype = np.dtype(array.dtype)
        # Storage is usually C-ordered. After correcting Rx/Ry ordering, the
        # fastest scan dimension can be the first rather than the second.
        self.fast_scan_axis = (int(order[1] > order[0]) if len(order) == 4 else 0)

    def __array__(self, *args, **kwargs):
        raise TypeError('Disk-backed source arrays must be read through basic slices.')

    def __getitem__(self, selection):
        if not isinstance(selection, tuple) or len(selection) != len(self.shape) or any(
            not isinstance(item, (slice, Integral)) or isinstance(item, (bool, np.bool_))
            for item in selection
        ):
            raise TypeError('Source reads require one basic integer/slice per axis.')
        raw_selection = [None] * len(selection)
        for axis, item in zip(self._order, selection):
            raw_selection[axis] = item
        block = self._array[tuple(raw_selection)]
        if hasattr(block, 'compute'):
            block = block.compute(scheduler='synchronous')
        # Integer indexing removes axes before the local permutation is applied.
        remaining = [i for i, item in enumerate(raw_selection) if isinstance(item, slice)]
        permutation = tuple(remaining.index(i) for i, item in zip(self._order, selection)
                            if isinstance(item, slice))
        return np.transpose(block, permutation)
