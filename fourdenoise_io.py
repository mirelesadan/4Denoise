"""Standalone HDF5 serialization, dataset selection, and schema reading."""

from math import prod, isqrt
from numbers import Integral
from pathlib import Path
import h5py
import numpy as np
from fourdenoise_axes import _axis_names, _axis_permutation, _labeled_order, _uniform_coordinate_step
from fourdenoise_traversals import _unfold_payload_arrays


_HYPERDATA_HDF5_FORMAT = '4denoise.hyperdata'
_PEAK_SCAN_HDF5_FORMAT = '4denoise.peak_scan'


_HYPERDATA_HDF5_VERSION = '1.1'


_HYPERDATA_HDF5_READABLE_VERSIONS = ('1.0', '1.1')


def _validate_raw_dimensions(value, name, allowed_lengths):
    """Normalize user-specified raw dimensions without silently rounding."""
    try:
        dimensions = tuple(value)
    except TypeError as exc:
        raise ValueError(
            f"{name} must contain {allowed_lengths} positive integer dimensions."
        ) from exc
    if (
        len(dimensions) not in allowed_lengths
        or any(
            not isinstance(size, Integral)
            or isinstance(size, (bool, np.bool_))
            or size <= 0
            for size in dimensions
        )
    ):
        raise ValueError(
            f"{name} must contain {allowed_lengths} positive integer dimensions."
        )
    return tuple(map(int, dimensions))


def _raw_layout(fname, raw_shape, raw_dtype, raw_order, trim_meta, trim_dims, dp_dims=(128, 130)):
    """Check raw byte layout and trimming without allocating or reading pixels."""
    try:
        dtype = np.dtype(raw_dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid raw_dtype {raw_dtype!r}.") from exc
    if dtype.kind not in 'biufc':
        raise ValueError("raw_dtype must be a numeric or boolean dtype.")
    if raw_order not in ('C', 'F'):
        raise ValueError("raw_order must be 'C' or 'F'.")
    if trim_meta is not None and not isinstance(trim_meta, (bool, np.bool_)):
        raise ValueError("trim_meta must be a boolean or None.")

    explicit_raw_shape = raw_shape is not None
    if explicit_raw_shape:
        raw_shape = _validate_raw_dimensions(
            raw_shape, 'raw_shape', (2, 3, 4),
        )
    else:
        columns, rows = _validate_raw_dimensions(dp_dims, 'dp_dims', (2,))

    file_size = Path(fname).stat().st_size
    if file_size % dtype.itemsize:
        raise ValueError(
            f"Raw file has {file_size} bytes, not a multiple of "
            f"raw_dtype item size {dtype.itemsize}."
        )
    if raw_shape is None:
        frame_elements = rows * columns
        n_elements = file_size // dtype.itemsize
        if n_elements % frame_elements:
            raise ValueError(
                "Raw file size is not divisible by dp_dims; specify the "
                "correct dp_dims or raw_shape."
            )
        n_patterns = n_elements // frame_elements
        scan_side = isqrt(n_patterns)
        if scan_side == 0 or scan_side * scan_side != n_patterns:
            raise ValueError(
                "Raw scan is not square; specify raw_shape=(Ry, Rx, Ky, Kx)."
            )
        raw_shape = (scan_side, scan_side, rows, columns)

    expected_size = prod(raw_shape) * dtype.itemsize
    if file_size != expected_size:
        raise ValueError(
            f"Raw file has {file_size} bytes but raw_shape={raw_shape} "
            f"and raw_dtype={dtype} require {expected_size} bytes."
        )


    if trim_meta is None:
        trim_meta = False
        if not explicit_raw_shape:
            trim_dims = _validate_raw_dimensions(trim_dims, 'trim_dims', (2,))
            trim_meta = all(
                size <= limit for size, limit in zip(trim_dims, raw_shape[-2:])
            )
    if trim_meta:
        trim_dims = _validate_raw_dimensions(trim_dims, 'trim_dims', (2,))
        if any(size > limit for size, limit in zip(trim_dims, raw_shape[-2:])):
            raise ValueError(
                "trim_dims must contain two positive sizes no larger than "
                f"the raw detector shape {raw_shape[-2:]}."
            )
    shape = raw_shape[:-2] + trim_dims if trim_meta else raw_shape
    return dtype, raw_shape, shape


_MAT_NUMERIC_CLASSES = frozenset({
    'double', 'single', 'int8', 'uint8', 'int16', 'uint16',
    'int32', 'uint32', 'int64', 'uint64', 'logical',
})


def _format_mat_variable_listing(variables):
    """List MATLAB variables without loading their array contents."""
    if not variables:
        return '  (no variables found)'
    return '\n'.join(
        f'  {name}: shape={shape}, class={matlab_class}'
        for name, shape, matlab_class in variables
    )


def _mat_layout(path, mat_variable=None):
    """Inspect one numeric variable in a pre-v7.3 MAT file without loading it."""
    from scipy import io

    if mat_variable is not None:
        if not isinstance(mat_variable, (str, Path)):
            raise TypeError("mat_variable must be a string or pathlib.Path.")
        mat_variable = str(mat_variable)
        if not mat_variable:
            raise ValueError("mat_variable must name a MATLAB variable.")

    try:
        variables = io.whosmat(str(path))
    except Exception as exc:
        raise ValueError(
            f"Could not inspect '{path}' as a MATLAB MAT file: {exc}"
        ) from exc

    candidates = [
        info for info in variables
        if len(info[1]) >= 2 and info[2] in _MAT_NUMERIC_CLASSES
    ]
    if mat_variable is None:
        if not candidates:
            raise ValueError(
                f"No numeric array with at least 2 dimensions was found in "
                f"'{path}'.\nAvailable variables:\n"
                f"{_format_mat_variable_listing(variables)}"
            )
        if len(candidates) > 1:
            raise ValueError(
                f"{len(candidates)} numeric multidimensional variables were "
                f"found in '{path}'. Select one with "
                "HyperData(filename, mat_variable='name').\n"
                f"Candidate variables:\n{_format_mat_variable_listing(candidates)}"
            )
        mat_variable = candidates[0][0]
    else:
        selected = next(
            (info for info in variables if info[0] == mat_variable), None
        )
        if selected is None:
            raise KeyError(
                f"MATLAB variable '{mat_variable}' was not found in "
                f"'{path}'.\nAvailable variables:\n"
                f"{_format_mat_variable_listing(variables)}"
            )
        if selected[2] not in _MAT_NUMERIC_CLASSES:
            raise TypeError(
                f"MATLAB variable '{mat_variable}' has non-numeric class "
                f"{selected[2]!r}."
            )
        if len(selected[1]) < 2:
            raise ValueError(
                f"MATLAB variable '{mat_variable}' has fewer than 2 dimensions."
            )
    return next(info for info in candidates if info[0] == mat_variable)


def _is_native_emd(path):
    """Route only HDF5 files with an actual tagged DataCube to the native reader."""
    if not path.is_file() or not h5py.is_hdf5(path):
        return False
    with h5py.File(path, 'r') as file:
        if _emd_string(file.attrs.get('emd_group_type')) != 'file':
            return False
        return bool(file.visititems(lambda name, obj: True if isinstance(obj, h5py.Dataset)
                                     and _is_py4dstem_cube(obj) else None))


def _decode_hdf5_value(value):
    """Convert HDF5 byte strings and NumPy scalars to Python values."""
    if isinstance(value, bytes):
        return value.decode('utf-8')
    if isinstance(value, np.ndarray) and value.dtype.kind == 'S':
        return value.astype(str)
    if isinstance(value, np.ndarray) and value.dtype == object:
        flat_values = value.ravel()
        if all(isinstance(item, (bytes, str)) for item in flat_values):
            decoded = [
                item.decode('utf-8') if isinstance(item, bytes) else item
                for item in flat_values
            ]
            return np.array(decoded, dtype=str).reshape(value.shape)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _hdf5_dataset_kwargs(value, compression, compression_opts):
    """Return compression kwargs only when HDF5 supports them for the value."""
    array = np.asarray(value)
    if compression is None or array.shape == ():
        return {}
    kwargs = {'compression': compression}
    if compression_opts is not None:
        kwargs['compression_opts'] = compression_opts
    return kwargs


def _write_hdf5_value(parent, name, value, compression=None,
                      compression_opts=None):
    """Recursively write a Python metadata value into an HDF5 group."""
    if value is None:
        group = parent.create_group(name)
        group.attrs['kind'] = 'none'
        return

    if isinstance(value, dict):
        group = parent.create_group(name)
        group.attrs['kind'] = 'dict'
        for key, item in value.items():
            key_name = str(key)
            if '/' in key_name:
                raise ValueError(
                    "Metadata dictionary keys cannot contain '/'. "
                    f"Got key {key_name!r}."
                )
            _write_hdf5_value(
                group,
                key_name,
                item,
                compression=compression,
                compression_opts=compression_opts,
            )
        return

    if isinstance(value, (list, tuple)):
        group = parent.create_group(name)
        group.attrs['kind'] = 'tuple' if isinstance(value, tuple) else 'list'
        group.attrs['length'] = len(value)
        for idx, item in enumerate(value):
            _write_hdf5_value(
                group,
                f'item_{idx:08d}',
                item,
                compression=compression,
                compression_opts=compression_opts,
            )
        return

    if isinstance(value, str):
        dtype = h5py.string_dtype(encoding='utf-8')
        dataset = parent.create_dataset(name, data=value, dtype=dtype)
        dataset.attrs['kind'] = 'str'
        return

    if isinstance(value, bytes):
        dtype = h5py.string_dtype(encoding='utf-8')
        dataset = parent.create_dataset(
            name,
            data=value.decode('utf-8'),
            dtype=dtype,
        )
        dataset.attrs['kind'] = 'str'
        return

    if isinstance(value, np.ndarray):
        if value.dtype == object:
            group = parent.create_group(name)
            group.attrs['kind'] = 'ndarray-object'
            group.attrs['shape'] = value.shape
            flat_values = value.ravel()
            group.attrs['length'] = flat_values.size
            for idx, item in enumerate(flat_values):
                _write_hdf5_value(
                    group,
                    f'item_{idx:08d}',
                    item,
                    compression=compression,
                    compression_opts=compression_opts,
                )
            return

        if value.dtype.kind in {'U', 'S'}:
            dtype = h5py.string_dtype(encoding='utf-8')
            dataset = parent.create_dataset(
                name,
                # h5py accepts Python strings, not NumPy's fixed-width Unicode dtype.
                data=value.astype(str).astype(object),
                dtype=dtype,
            )
        else:
            dataset = parent.create_dataset(
                name,
                data=value,
                **_hdf5_dataset_kwargs(value, compression, compression_opts),
            )
        dataset.attrs['kind'] = 'ndarray'
        return

    if np.isscalar(value):
        dataset = parent.create_dataset(name, data=value)
        dataset.attrs['kind'] = 'scalar'
        return

    raise TypeError(
        f"Cannot save metadata value {name!r} with unsupported type "
        f"{type(value).__name__}."
    )


def _read_hdf5_value(parent, name):
    """Recursively read a Python metadata value from an HDF5 group."""
    obj = parent[name]
    kind = _decode_hdf5_value(obj.attrs.get('kind', 'ndarray'))

    if kind == 'none':
        return None

    if isinstance(obj, h5py.Dataset):
        value = obj[()]
        return _decode_hdf5_value(value)

    if kind == 'dict':
        return {
            key: _read_hdf5_value(obj, key)
            for key in obj.keys()
        }

    if kind in {'list', 'tuple'}:
        length = int(obj.attrs.get('length', len(obj.keys())))
        values = [
            _read_hdf5_value(obj, f'item_{idx:08d}')
            for idx in range(length)
        ]
        return tuple(values) if kind == 'tuple' else values

    if kind == 'ndarray-object':
        shape = tuple(int(v) for v in obj.attrs['shape'])
        length = int(obj.attrs.get('length', np.prod(shape)))
        values = [
            _read_hdf5_value(obj, f'item_{idx:08d}')
            for idx in range(length)
        ]
        return np.array(values, dtype=object).reshape(shape)

    raise ValueError(f"Unsupported HDF5 metadata kind {kind!r}.")


def _is_hyperdata_hdf5_file(filename):
    """Return True if filename is a 4Denoise HyperData HDF5 file."""
    path = Path(filename).expanduser()
    if not path.exists() or not path.is_file():
        return False
    try:
        with h5py.File(path, 'r') as file:
            file_format = _decode_hdf5_value(
                file.attrs.get('fourdenoise_format', None)
            )
            return file_format == _HYPERDATA_HDF5_FORMAT
    except OSError:
        return False


def _checked_hyperdata_format_version(file, path):
    """Validate the on-disk schema before reading saved HyperData metadata."""
    version = _decode_hdf5_value(file.attrs.get('format_version'))
    if version is None:
        raise ValueError(
            f"'{path}' is missing its 4Denoise format_version; the saved "
            "metadata schema cannot be determined safely."
        )
    if version not in _HYPERDATA_HDF5_READABLE_VERSIONS:
        raise ValueError(
            f"'{path}' uses unsupported 4Denoise format version "
            f"{version!r}; this installation can read versions "
            f"{', '.join(_HYPERDATA_HDF5_READABLE_VERSIONS)}."
        )
    return version


def _migrate_hyperdata_metadata(metadata, version):
    """Normalize each supported file schema to the current in-memory form."""
    if version in _HYPERDATA_HDF5_READABLE_VERSIONS:
        migrated = dict(metadata)
        migrated.setdefault('real_origin', (0.0, 0.0))
        if version == '1.0' and isinstance(migrated.get('unfold_metadata'), dict):
            unfolded = dict(migrated['unfold_metadata'])
            unfolded.setdefault(
                'preserved_values_nbytes',
                sum(values.nbytes for values in _unfold_payload_arrays(unfolded)),
            )
            migrated['unfold_metadata'] = unfolded
        return migrated
    raise ValueError(f"No metadata migration is defined for version {version!r}.")


def _load_hyperdata_hdf5(filename):
    """Load array and metadata from a 4Denoise HyperData HDF5 file."""
    path = Path(filename).expanduser()
    with h5py.File(path, 'r') as file:
        file_format = _decode_hdf5_value(
            file.attrs.get('fourdenoise_format', None)
        )
        if file_format != _HYPERDATA_HDF5_FORMAT:
            raise ValueError(
                f"'{path}' is not a 4Denoise HyperData file."
            )
        if 'array' not in file:
            raise ValueError(f"'{path}' does not contain a saved data array.")

        version = _checked_hyperdata_format_version(file, path)
        array = file['array'][()]
        metadata = {}
        if 'metadata' in file:
            metadata_group = file['metadata']
            metadata = {
                key: _read_hdf5_value(metadata_group, key)
                for key in metadata_group.keys()
            }
    return array, _migrate_hyperdata_metadata(metadata, version)


def _format_hdf5_dataset_listing(dataset_info):
    """Format discovered HDF5 datasets for selection and error messages."""
    if not dataset_info:
        return '  (no datasets found)'

    return '\n'.join(
        f"  {info['path']}: shape={info['shape']}, "
        f"ndim={info['ndim']}, dtype={info['dtype']}"
        for info in dataset_info
    )


def _emd_string(value):
    """Read an EMD string only when the HDF5 value is a UTF-8 scalar."""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        try:
            return value.decode('utf-8')
        except UnicodeDecodeError:
            pass
    return None


def _is_py4dstem_cube(dataset):
    """Identify an EMD 1.0 DataCube by its schema, not its path or size."""
    return (
        dataset.ndim == 4 and dataset.dtype.kind in 'biufc'
        and dataset.name.rsplit('/', 1)[-1] == 'data'
        and _emd_string(dataset.file.attrs.get('emd_group_type')) == 'file'
        and _emd_string(dataset.parent.attrs.get('emd_group_type')) == 'array'
        and _emd_string(dataset.parent.attrs.get('python_class')) == 'DataCube'
    )


def _emd_scalar(group, key):
    """Read only scalar metadata, leaving arrays and unrelated objects alone."""
    node = group.get(key) if group is not None else None
    if isinstance(node, h5py.Dataset) and node.shape == ():
        value = node[()]
        if isinstance(value, (bytes, str)):
            return _emd_string(value)
        if isinstance(value, np.generic) and value.dtype.kind in 'iuf':
            return value.item()
    return None


def _py4dstem_calibration(dataset):
    """Find the Calibration record attached to this cube's EMD tree."""
    root = dataset.parent
    while root.name != '/' and _emd_string(root.attrs.get('emd_group_type')) != 'root':
        root = root.parent
    if root.name == '/':
        return None
    calibration = root.get('metadatabundle/calibration')
    if (not isinstance(calibration, h5py.Group) or
            _emd_string(calibration.attrs.get('python_class')) != 'Calibration'):
        return None
    targets = calibration.get('_target_paths')
    if isinstance(targets, h5py.Group):
        # py4DSTEM stores rooted paths relative to the EMD root, e.g. '/datacube'.
        relative_path = dataset.parent.name[len(root.name):]
        if not any(_emd_scalar(targets, key) == relative_path for key in targets):
            return None
    elif targets is not None:
        return None
    else:
        # Without registered targets only an unambiguous, single-cube tree can
        # associate the record with its data (other trees in the file are independent).
        cubes = []

        def collect_cube(name, node):
            if isinstance(node, h5py.Dataset) and _is_py4dstem_cube(node):
                cubes.append(name)

        root.visititems(collect_cube)
        if len(cubes) != 1:
            return None
    return calibration


def _hdf5_layout(dataset, axis_order=None):
    """Resolve the storage permutation once for eager, lazy and header access."""
    is_cube = _is_py4dstem_cube(dataset)
    names = tuple(dim.label or None for dim in dataset.dims)
    if is_cube:
        dims = [dataset.parent.get(f'dim{i}') for i in range(4)]
        names = tuple((_emd_string(d.attrs.get('name')) if isinstance(d, h5py.Dataset)
                       else None) or names[i] for i, d in enumerate(dims))
    if axis_order is not None:
        order = _axis_permutation(dataset.ndim, axis_order)
        order_source = 'explicit'
    else:
        order = _labeled_order(names)
        order_source = 'axis labels' if order is not None else 'assumed storage order'
        if order is None:
            order = tuple(range(dataset.ndim))
    if not is_cube and not any(names) and axis_order is None:
        return order, {}
    acquisition = {
        'format': 'py4DSTEM' if is_cube else 'HDF5', 'dataset_path': dataset.name,
        'source_path': str(Path(dataset.file.filename).resolve()),
        'axis_names': names, 'source_shape': tuple(dataset.shape),
        'axis_order': order, 'effective_axes': _axis_names(dataset.ndim),
        'axis_order_source': order_source,
    }
    if dataset.ndim == 4:
        acquisition['scan_shape'] = tuple(dataset.shape[i] for i in order[:2])
    if is_cube:
        return order, _py4dstem_metadata(dataset, acquisition, [dims[i] for i in order])
    return order, {'acquisition_metadata': acquisition}


def _py4dstem_metadata(dataset, acquisition, dims):
    """Read only the selected DataCube's calibration, in analysis-axis order."""
    calibration = _py4dstem_calibration(dataset)
    order = acquisition['axis_order']
    notes = acquisition['calibration_notes'] = []
    provenance = acquisition['calibration_sources'] = {}
    convergence = _emd_scalar(calibration, 'convergence_semiangle_mrad')
    if isinstance(convergence, (int, float)) and np.isfinite(convergence) and convergence > 0:
        acquisition['convergence_semiangle_mrad'] = float(convergence)
    metadata = {'acquisition_metadata': acquisition}
    for domain, prefix, first in [('real', 'R', 0), ('reciprocal', 'Q', 2)]:
        axis_dims = dims[first:first + 2]
        if all(d is None for d in axis_dims):
            # The calibration record supplies an isotropic magnitude when no
            # dimension vectors were written for this domain.
            unit = _emd_scalar(calibration, f'{prefix}_pixel_units')
            size = _emd_scalar(calibration, f'{prefix}_pixel_size')
            if (isinstance(unit, str) and unit.strip() and
                    isinstance(size, (int, float))
                    and np.isfinite(size) and size > 0):
                metadata[f'{domain}_units'] = unit
                metadata[f'{domain}_conv_factor'] = float(size)
                provenance[domain] = calibration.name
            continue
        # EMD stores uniform axes as [origin, second coordinate], or writes
        # the complete coordinate vector. Match each against its *stored* axis.
        descriptions = []
        for i, dim in enumerate(axis_dims, start=first):
            if (not isinstance(dim, h5py.Dataset) or dim.ndim != 1 or dim.dtype.kind not in 'iuf'
                    or dim.size < 2 or dim.size not in (2, dataset.shape[order[i]])):
                break
            unit = _emd_string(dim.attrs.get('units'))
            coords = dim[()]
            step = _uniform_coordinate_step(coords)
            if not isinstance(unit, str) or not unit.strip() or step is None:
                break
            descriptions.append((unit.strip(), step, float(coords[0])))
        if len(descriptions) != 2 or descriptions[0][0] != descriptions[1][0]:
            notes.append(f'{domain}: missing, nonuniform or inconsistent dimension vectors.')
            continue
        (unit, step0, origin0), (_, step1, origin1) = descriptions
        acquisition[f'{domain}_axis_steps'] = (step0, step1)
        acquisition[f'{domain}_axis_offsets'] = (origin0, origin1)
        acquisition[f'{domain}_axis_units'] = unit
        provenance[domain] = tuple(dim.name for dim in axis_dims)
        if domain == 'real':
            metadata['real_units'] = unit
            metadata['real_conv_factor'] = step0 if step0 == step1 else (step0, step1)
            metadata['real_origin'] = (origin0, origin1)
        elif np.isclose(abs(step0), abs(step1), rtol=1e-6, atol=0):
            metadata['reciprocal_units'] = unit
            metadata['reciprocal_conv_factor'] = abs(step0)
        else:
            notes.append('reciprocal: unequal Ky and Kx spacing; using detector pixels.')
    acquisition['detector_coordinate_policy'] = (
        'Detector offsets and signs are descriptive. No beam or R/Q calibration inferred.'
    )
    return metadata


def _select_hdf5_dataset(file, dataset_path=None, *,
                         selector_name='hdf5_dataset', exclude_internal=False,
                         list_ambiguous=False):
    """Select a numeric dataset without loading it into memory."""
    if _decode_hdf5_value(file.attrs.get('fourdenoise_format')) == _PEAK_SCAN_HDF5_FORMAT:
        raise ValueError('This file contains a peak collection; use PeakScanResult.load(...) instead of HyperData.')
    path = Path(file.filename)
    dataset_info = []
    emd_cubes = []
    detect_cubes = (dataset_path is None and selector_name == 'hdf5_dataset' and
                    _emd_string(file.attrs.get('emd_group_type')) == 'file')

    def _collect_dataset(name, obj):
        if isinstance(obj, h5py.Dataset):
            if detect_cubes and _is_py4dstem_cube(obj):
                emd_cubes.append('/' + name)
            dataset_info.append({
                'path': f'/{name}', 'shape': tuple(obj.shape),
                'ndim': obj.ndim, 'dtype': str(obj.dtype),
                'is_candidate': obj.ndim >= 2 and (
                    np.issubdtype(obj.dtype, np.number)
                    or np.issubdtype(obj.dtype, np.bool_)
                ),
            })

    file.visititems(_collect_dataset)
    if dataset_path is not None:
        if not isinstance(dataset_path, (str, Path)):
            raise TypeError(
                f"{selector_name} must be a string or pathlib.Path."
            )
        selected_path = str(dataset_path).replace('\\', '/')
        if not selected_path.strip('/'):
            raise ValueError(f"{selector_name} must name a dataset.")
        if not selected_path.startswith('/'):
            selected_path = f'/{selected_path}'
        try:
            selected = file[selected_path]
        except KeyError as exc:
            listing = _format_hdf5_dataset_listing(dataset_info)
            raise KeyError(
                f"HDF5 dataset '{selected_path}' was not found in "
                f"'{path}'.\nAvailable datasets:\n{listing}"
            ) from exc
        if not isinstance(selected, h5py.Dataset):
            raise ValueError(
                f"HDF5 path '{selected_path}' refers to a group, not a dataset."
            )
        if selected.ndim < 2:
            raise ValueError(
                f"HDF5 dataset '{selected_path}' has {selected.ndim} "
                "dimension(s); HyperData requires at least 2."
            )
        if not (
            np.issubdtype(selected.dtype, np.number)
            or np.issubdtype(selected.dtype, np.bool_)
        ):
            raise TypeError(
                f"HDF5 dataset '{selected_path}' has non-numeric dtype "
                f"{selected.dtype}."
            )
        return selected

    if len(emd_cubes) == 1:
        return file[emd_cubes[0]]
    if len(emd_cubes) > 1:
        if list_ambiguous:
            return [item for item in dataset_info if item['path'] in emd_cubes]
        raise ValueError(f"Multiple py4DSTEM DataCubes in '{path}'. Select one with "
                         f"hdf5_dataset. Candidate paths:\n" + '\n'.join(emd_cubes))

    candidates = [
        info for info in dataset_info
        if info['is_candidate'] and (
            not exclude_internal
            or not any(
                part.startswith('#') for part in info['path'].split('/')
            )
        )
    ]
    if len(candidates) == 1:
        return file[candidates[0]['path']]
    if not candidates:
        listing = _format_hdf5_dataset_listing(dataset_info)
        raise ValueError(
            f"No numeric dataset with at least 2 dimensions was found "
            f"in '{path}'.\nAvailable datasets:\n{listing}"
        )
    if list_ambiguous:
        return candidates
    listing = _format_hdf5_dataset_listing(candidates)
    raise ValueError(
        f"{len(candidates)} numeric multidimensional datasets were "
        f"found in '{path}'. Select one with "
        f"HyperData(filename, {selector_name}='/path/to/dataset').\n"
        f"Candidate datasets:\n{listing}"
    )


def _read_hdf5_file(filename, dataset_path=None, *, return_metadata=False, axis_order=None):
    """Load a selected generic HDF5 dataset into a NumPy array."""
    path = Path(filename).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"'{path}' does not exist.")
    if not path.is_file():
        raise ValueError(f"'{path}' is not a file.")
    try:
        with h5py.File(path, 'r') as file:
            dataset = _select_hdf5_dataset(file, dataset_path)
            order, metadata = _hdf5_layout(dataset, axis_order)
            array = dataset[()].transpose(order)
            return (array, metadata) if return_metadata else array
    except OSError as exc:
        raise ValueError(f"Could not open '{path}' as an HDF5 file.") from exc
