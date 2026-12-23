"""Small JSON-compatible provenance records for successful dataset operations.

No arrays, open readers, UI objects or executable Python values are retained.
The internal tuple is append-only; public access always returns a copy.
"""

from copy import deepcopy
from itertools import islice
import json
from pathlib import PurePath

import numpy as np

from fourdenoise_axes import _axis_names


def _summary(value, depth=0):
    """Keep small settings and describe bulky inputs without traversing them."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else str(value)
    if isinstance(value, str):
        if value.startswith('1/') and value.count('/') == 1 and '\\' not in value:
            return value[:160]  # Reciprocal units, e.g. 1/nm.
        return value[:160] if '/' not in value and '\\' not in value else '<path>'
    if isinstance(value, PurePath):
        return '<path>'
    if isinstance(value, np.ndarray):
        if value.ndim <= 1 and value.size <= 12 and value.dtype.kind in 'iuf':
            return _summary(value.tolist(), depth)
        return {'shape': list(value.shape), 'dtype': str(value.dtype)}
    if depth >= 4:
        return {'type': type(value).__name__}
    if isinstance(value, dict):
        result = {}
        for k, v in islice(value.items(), 48):
            if not isinstance(k, str):
                continue
            if any(word in k.lower() for word in ('password', 'secret', 'token', 'api_key', 'credential')):
                continue
            result[_summary(k)] = _summary(v, depth + 1)
        if len(value) > 48:
            result['_omitted'] = len(value) - 48
        return result
    if isinstance(value, (list, tuple)):
        if len(value) > 16:
            return {'type': type(value).__name__, 'length': len(value)}
        return [_summary(v, depth + 1) for v in value]
    if isinstance(value, type):
        return value.__name__
    return {'type': type(value).__name__}


def _record(previous, operation, parameters, shape, dtype, *, streamed=False):
    """Append a successful transform; steps share previously frozen snapshots."""
    last = previous[-1] if previous else {}
    step = dict(operation=operation, parameters=_summary(parameters),
                input_shape=last.get('output_shape'), input_dtype=last.get('output_dtype'),
                output_shape=list(map(int, shape)), output_dtype=str(dtype))
    if streamed:
        step['streamed'] = True
    return previous + (step,)


def _history_calibration(metadata):
    """Use the same calibration keys for saved, eager and disk-backed reads."""
    settings = {key: metadata.get(key) for key in (
        'real_units', 'real_conv_factor', 'real_origin',
        'reciprocal_units', 'reciprocal_conv_factor',
    )}
    if settings['real_origin'] is None:
        settings['real_origin'] = (0.0, 0.0)
    rq = metadata.get('rq_calibration')
    if rq is not None:
        settings['rq_calibration'] = rq.to_dict() if hasattr(rq, 'to_dict') else rq
    return settings


def _initial_history(shape, dtype, *, saved=None, backend=None, parameters=None, acquisition=None):
    """Restore recorded steps without inventing the steps of an old save."""
    if saved is not None:
        try:
            payload = json.loads(saved)
            if not isinstance(payload, dict) or type(payload.get('version')) is not int or payload['version'] != 1:
                raise ValueError
            steps = payload['steps']
            if not isinstance(steps, list) or not steps:
                raise ValueError
            previous = {}
            for step in steps:
                if (not isinstance(step, dict) or not isinstance(step['operation'], str)
                        or not step['operation'] or (not previous and step['operation'] not in ('load', 'create'))
                        or not isinstance(step['parameters'], dict)
                        or not isinstance(step['output_shape'], list)
                        or len(step['output_shape']) < 2
                        or any(type(n) is not int or n < 0 for n in step['output_shape'])
                        or not isinstance(step['output_dtype'], str)
                        or not step['output_dtype'] or not isinstance(step.get('streamed', False), bool)
                        or step['input_shape'] != previous.get('output_shape')
                        or step['input_dtype'] != previous.get('output_dtype')):
                    raise ValueError
                previous = step
            # Reject non-finite JSON extensions on load, not during a later save.
            json.dumps(steps, allow_nan=False)
            if previous['output_shape'] != list(shape) or previous['output_dtype'] != str(dtype):
                raise ValueError
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise ValueError('Saved processing_history is invalid or does not describe this dataset.') from exc
        return tuple(steps)
    settings = dict(parameters or {})
    if backend is not None:
        # File suffixes and source backend names refer to the same readers.
        backend = {'npy': 'numpy', 'h5': 'hdf5', 'hdf': 'hdf5', 'emd': 'hdf5'}.get(backend, backend)
        settings['backend'] = backend
        if backend in ('numpy', 'hdf5', 'mat', 'raw'):
            settings.setdefault('clip_on_load', False)
            settings.setdefault('repair_nans', False)
        if acquisition:
            # Store the applied permutation, not an instrument metadata tree
            # or the original path. Old saves already contain effective axes.
            for key in ('format', 'axis_order', 'axis_order_source', 'source_shape',
                        'effective_axes', 'reader', 'reader_version', 'dataset_index'):
                if key in acquisition:
                    settings[key] = acquisition[key]
        if backend in ('numpy', 'hdf5') and 'axis_order' not in settings:
            # Absence of labels is not evidence for a particular microscope layout.
            # The convention used for these reads is the stored order.
            settings.update(source_shape=shape, axis_order=tuple(range(len(shape))),
                            axis_order_source='assumed storage order', effective_axes=_axis_names(len(shape)))
    return _record((), 'load' if backend is not None else 'create', settings, shape, dtype)


def _encode_history(steps):
    """Use a single non-executable UTF-8 field, not an HDF5 group per parameter."""
    return json.dumps(dict(version=1, steps=steps), allow_nan=False, separators=(',', ':'))


def _history_copy(steps, print_info):
    """Return ordinary JSON-compatible dictionaries, optionally with a short listing."""
    if print_info:
        for i, step in enumerate(steps, 1):
            shape = ' x '.join(map(str, step['output_shape']))
            label = step['operation'] + (' [streamed]' if step.get('streamed') else '')
            settings = ', '.join(f'{k}={v}' for k, v in step['parameters'].items() if v is not None)
            print(f"{i:2}. {label}({settings}) -> {shape} {step['output_dtype']}")
    return deepcopy(list(steps))
