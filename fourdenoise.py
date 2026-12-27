"""
The 4denoise data structures:
    - HyperData
    - DiffractionSource
    - ReciprocalSpace
    - RealSpace
    - StrainResult
    - BraggnessResult
    - _DenoisingMethods
    - _DenoiseEngine

Author: 
    Adan J Mireles
    Smalley Curl Insitute, Applied Physics
    Department of Materials Science and Nanoengineering
    Rice University; Houston, TX 

Date:
    April 2024
"""

import os
import tempfile
import warnings
import numpy as np
import h5py
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from math import hypot, prod
from numbers import Integral, Real
from pathlib import Path
import inspect

import cv2
from scipy import ndimage, io
from scipy.ndimage import (
    affine_transform, center_of_mass, gaussian_filter, grey_dilation,
    grey_erosion,
)
from scipy.fft import fft2, fftshift
from scipy.optimize import curve_fit, linear_sum_assignment, minimize
from scipy.signal import fftconvolve
from scipy.spatial import ConvexHull

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.colors import ListedColormap
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable
from tqdm import tqdm
from skimage.feature import peak_local_max
from skimage import transform

from fourdenoise_denoising import (
    _DenoisingMethods, _DenoiseEngine, _DenoisingMethodContract,
    _DENOISING_METHOD_CONTRACTS,
)
from fourdenoise_views import (
    _plot_strain_diagnostics, _plot_strain_matches, _show_real_space, _show_reciprocal_space,
)
from fourdenoise_traversals import (
    _row_major_indices,
    _serpentine_indices,
    _spiral_indices,
    _diagonal_zigzag_indices,
    _hilbert_d2yx,
    _hilbert_indices,
    _morton_code,
    _morton_indices,
    _peano_indices,
    _opposite_corner,
    _peano_base_path,
    _peano_next_entry_corner,
    _peano_path,
    _corner_coordinate,
    _compatible_corner_pairs,
    _base_meander_path,
    _meander_block_template,
    _peano_meander_path,
    _peano_meander_indices,
    _MEANDER4_BLOCK_SIZE,
    _MEANDER4_CORNERS,
    _MEANDER4_SIDE_EXIT_CORNERS,
    _MEANDER4_DIRECTION_TO_SIDE,
    _MEANDER4_NEXT_ENTRY,
    _MEANDER4_BASE_NW_NE,
    _meander4_transform_path,
    _meander4_corner_name,
    _meander4_tile_paths,
    _MEANDER4_TILE_PATHS,
    _meander4_corners_are_adjacent,
    _meander4_choose_exit_corner,
    _meander4_indices,
    _MEANDER5_BLOCK_SIZE,
    _MEANDER5_SIDE_COORDS,
    _MEANDER5_DIRECTION_TO_SIDE,
    _MEANDER5_OPPOSITE_SIDE,
    _MEANDER5_STEP_DIRECTIONS,
    _MEANDER5_SPIRAL_RANK,
    _meander5_block_path,
    _meander5_indices,
    _moore_indices,
    _FULL_SHAPE_TRAVERSAL_METHODS,
    _CURVE_TRAVERSAL_METHODS,
    _BLOCK_TRAVERSAL_METHODS,
    _TRAVERSAL_INDEX_GENERATORS,
    _TRAVERSAL_METHOD_ALIASES,
    _is_power_of,
    _largest_power_leq,
    _largest_multiple_leq,
    _smallest_power_geq,
    _nearest_power,
    _curve_base_for_method,
    _block_size_for_method,
    _normalize_traversal_method,
    _validate_unfold_shape,
    _normalize_unfold_request,
    _validate_resize_side,
    _select_resize_side,
    _center_crop_metadata,
    _excess_indices_for_crop,
    _validate_traversal_indices,
    _get_traversal_indices,
    _inverse_transpose_order,
    _copy_traversal_metadata,
    _build_unfold_metadata,
    _require_metadata,
    _validate_unfolded_shape,
    _extract_excess_values,
    _unfold_payload_arrays,
    _clone_unfold_metadata,
    _crop_restore_shape,
    _local_crop_indices,
    _restore_real_stack,
    _restore_reciprocal_stack,
    _restore_both_matrix,
    _infer_square_side,
    _infer_row_major_original_shape,
    _build_row_major_undo_metadata,
    _unfold_array,
)
from fourdenoise_plotting import (
    plot_traversals,
)
from fourdenoise_axes import _axis_names, _axis_permutation, _require_pattern_axes, _unfolded_axis_names
from fourdenoise_alignment import (
    AlignmentDiagnostics, AlignmentPreview, _Alignment, _com_centers, _preview_alignment,
)
from fourdenoise_io import (
    _hdf5_layout, _is_native_emd, _raw_layout, _validate_raw_dimensions,
    _MAT_NUMERIC_CLASSES, _format_mat_variable_listing, _mat_layout,
    _HYPERDATA_HDF5_FORMAT,
    _PEAK_SCAN_HDF5_FORMAT,
    _HYPERDATA_HDF5_VERSION,
    _HYPERDATA_HDF5_READABLE_VERSIONS,
    _decode_hdf5_value,
    _hdf5_dataset_kwargs,
    _write_hdf5_value,
    _read_hdf5_value,
    _is_hyperdata_hdf5_file,
    _checked_hyperdata_format_version,
    _migrate_hyperdata_metadata,
    _load_hyperdata_hdf5,
    _format_hdf5_dataset_listing,
    _emd_string, _is_py4dstem_cube, _emd_scalar,
    _py4dstem_calibration, _py4dstem_metadata,
    _select_hdf5_dataset,
    _read_hdf5_file,
)
from typing import Union, Sequence, Tuple
from fourdenoise_reductions import (
    _get_dp_array,
)
from fourdenoise_resampling import (
    _interpolation_dtype, _normalize_resize_shape, _resample_patterns,
    _resize_array, _resize_plan, _resize_spec,
)
from fourdenoise_strain import (
    _PeakSelection, _StrainFitEngine, _match_peak_candidates, _mean_peak_coordinate,
    _directional_support, _jackknife_fit, _strain_components, _validate_matching_parameters,
)
from fourdenoise_reference import (
    ReferenceSensitivity, StrainReference, _build_reference, _reference_sensitivity,
)
from fourdenoise_uncertainty import _StrainSimulation, _confidence_interval, _simulation_options
from fourdenoise_streaming import _stream_transform
from fourdenoise_intensity import (
    _clip_mask, _fill_dtype, _rescale_intensity, _validate_intensity,
)
from fourdenoise_sources import DiffractionSource, _open_diffraction_source
from fourdenoise_history import _encode_history, _history_calibration, _history_copy, _initial_history, _record
from fourdenoise_comparison import (
    LocalizationComparison, _compare_localization, _comparison_plan, _comparison_pool,
)
from fourdenoise_localization import (
    PeakMeasurements, _measure_centers, _peak_pixels, _peak_radii, _strain_measurements,
)
from fourdenoise_peaks import (
    PeakDiagnostics, PeakScanResult, _map_peak_tables, _peak_layout, _validate_peak_options,
    _detect_scan_peaks, _finite_peak_scalar, _new_peak_scan, _peak_entry,
    _peak_scan_metadata, _peak_scan_options,
)
from fourdenoise_geometry import _full_turn, _polar_origin_beam, _polar_spec, _reconstructed_beam
from fourdenoise_detectors import _detector_scale, _virtual_image
from fourdenoise_braggness import _braggness_pattern, _get_braggness
from fourdenoise_rosetta import unpack_reader_metadata
from fourdenoise_metadata import (
    _acquisition_summary,
    _copy_acquisition_metadata,
    _load_acquisition_metadata,
    _validate_acquisition_shape,
)
from fourdenoise_rq import (
    RQCalibration,
    RQComparison,
    _coerce_rq_calibration,
    _reframe_rq_calibration,
    _rq_center,
    _rotation_matrix as _rq_rotation_matrix,
)
from fourdenoise_geometry import (
    _center_beam_metadata_from_pixels,
    _recalibrated_beam,
    _recalibrated_origin,
    _resampled_center_beam_metadata,
    _resized_data_metadata,
    _transform_geometry,
    _beam_center_pixels,
    _rotation_plan,
    _annulus_mask,
    _snap_pixel_indices,
    _cartesian_annulus,
    _calibrated_center_to_pixels,
    _center_to_calibrated,
    _normalize_real_origin,
    _normalize_real_spacing,
    _normalize_unit_mode,
    _parse_reciprocal_crop_limits,
    _parse_real_selection,
    _polar_grid,
    _reciprocal_crop_shape,
    _format_real_unit_text,
    _format_reciprocal_unit_text,
    _real_spacing_pair,
    _resampled_cepstral_metadata,
    _resampled_polar_metadata,
    _resample_reciprocal_crop,
    _resolve_unit_mode,
    _scaled_real_spacing,
)

_SCALE_UNSET = object()


@dataclass(frozen=True)
class PeakDetectionResult:
    """Peak coordinates and their origin, in matching row order.

    ``scores`` are template-correlation values for measured peaks and NaN for
    symmetry-generated peaks. ``orbit_ids`` is -1 for peaks not assigned to a
    complete-enough rotational orbit (including central peaks).
    """

    coords: np.ndarray
    scores: np.ndarray
    synthetic_mask: np.ndarray
    orbit_ids: np.ndarray

    @property
    def observed_mask(self):
        """Boolean mask selecting peaks actually detected in the pattern."""
        return ~self.synthetic_mask




def _validate_center_pair(value, name):
    """Return a finite ``(ky, kx)`` pair as floats."""
    arr = np.asarray(value, dtype=float)
    if arr.shape != (2,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain exactly two finite values.")
    return (float(arr[0]), float(arr[1]))


def _resolve_center_beam_parameters(shape, metadata=None, *, radius=None,
                                    center=None, units=None, conv_factor=None,
                                    beam_units='auto'):
    """
    Resolve direct-beam center and radius to pixel coordinates.

    Explicit ``radius`` and ``center`` values take precedence over metadata.
    Missing centers fall back to metadata and then the geometric midpoint.
    """
    shape = tuple(int(v) for v in shape)
    if len(shape) != 2:
        raise ValueError("Direct-beam operations require 2D reciprocal axes.")
    metadata = deepcopy(metadata) if metadata is not None else {}
    if not isinstance(metadata, dict):
        raise ValueError("center_beam_metadata must be a dictionary or None.")

    _, factor, unit_mode = _resolve_unit_mode(
        beam_units,
        units,
        conv_factor,
        label='beam_units',
    )

    radius_source = 'explicit'
    if radius is None:
        radius_source = 'metadata'
        if 'radius_px' in metadata:
            radius_px = float(metadata['radius_px'])
        elif 'radius_calibrated' in metadata:
            metadata_factor = metadata.get('conv_factor', conv_factor)
            if metadata_factor is None:
                raise ValueError(
                    "center_beam_metadata stores radius_calibrated but no "
                    "conv_factor, and this object has no reciprocal-space "
                    "calibration."
                )
            radius_px = float(_snap_pixel_indices(float(metadata['radius_calibrated']) / float(metadata_factor)))
        else:
            raise ValueError(
                "No direct-beam radius was provided and no "
                "center_beam_metadata['radius_px'] is available. Provide "
                "radius=... or run alignment(...) first."
            )
    else:
        radius_px = float(radius)
        if unit_mode == 'calibrated':
            radius_px = float(_snap_pixel_indices(radius_px / float(factor)))

    if not np.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("Direct-beam radius must be positive and finite.")

    if center is None or isinstance(center, str):
        center_px, key = _beam_center_pixels(shape, metadata, conv_factor, center=center)
        center_source = 'geometric_center' if key == 'image midpoint' else 'metadata'
    else:
        center_source = 'explicit'
        center_px = _validate_center_pair(center, 'center')
        if unit_mode == 'calibrated':
            center_px = _calibrated_center_to_pixels(center_px, factor, shape)

    if not np.all(np.isfinite(center_px)):
        raise ValueError("Direct-beam center could not be resolved to pixels.")

    resolved_metadata = _center_beam_metadata_from_pixels(
        radius_px,
        center_px,
        shape,
        units=units,
        conv_factor=conv_factor,
        resolution={
            'radius_source': radius_source,
            'center_source': center_source,
            'beam_units': beam_units,
            'beam_unit_mode': unit_mode,
        },
    )
    return center_px, radius_px, resolved_metadata






#%%

# =============================================================================
# Useful Functions
# =============================================================================

#TODO: Allow for reading data that has more than (128,128) in k-space
#TODO: read EMD file data
#TODO: combine with RosettaSciIO

def _prepare_loaded_array(dp, fname, clip, repair_nans):
    """Apply optional intensity cleanup consistently to all eager file readers."""
    def _replace_nan_patterns(dp):
        """Replace corrupted 2D patterns in 3D/4D stacks with neighbor averages."""
        if not np.issubdtype(dp.dtype, np.number) or not np.isnan(dp).any():
            return dp

        if dp.ndim < 3:
            print('Found NaNs. Replacing with zeros...')
            return np.nan_to_num(dp, nan=0.0)

        scan_shape = dp.shape[:-2]
        nan_mask = np.isnan(dp).any(axis=(-2, -1))

        num_NaNs = int(nan_mask.sum())
        if num_NaNs == 0:
            return dp

        print(f'Found {num_NaNs} corrupted diffraction patterns. Replacing with local average...')

        bad_indices = np.argwhere(nan_mask)
        for bad_index_array in bad_indices:
            bad_index = tuple(bad_index_array)
            neighbors = []

            for offset_values in np.ndindex(*(3,) * len(scan_shape)):
                offsets = tuple(value - 1 for value in offset_values)
                if all(offset == 0 for offset in offsets):
                    continue

                neighbor_index = tuple(
                    index + offset
                    for index, offset in zip(bad_index, offsets)
                )
                in_bounds = all(
                    0 <= index < size
                    for index, size in zip(neighbor_index, scan_shape)
                )
                if in_bounds and not nan_mask[neighbor_index]:
                    neighbors.append(dp[neighbor_index])

            if neighbors:
                dp[bad_index] = np.stack(neighbors, axis=0).mean(axis=0)
            else:
                dp[bad_index] = 0.0

        print('...Done')
        return dp

    if dp is None:
        raise ValueError(f"Could not read data from '{fname}'.")

    dp = np.asarray(dp)

    if clip and np.issubdtype(dp.dtype, np.number):
        dp = np.array(dp, copy=True)
        # Replace negative and near-zero pixel values with 1
        low_vals_mask = dp < 1
        dp[low_vals_mask] = 1

    if repair_nans:
        dp = _replace_nan_patterns(np.array(dp, copy=True))

    return dp


def read_4D(fname, dp_dims=(128, 130), trim_dims=(128, 128),
            trim_meta=None, clip=False, hdf5_dataset=None, repair_nans=False,
            raw_shape=None, raw_dtype=np.float32, raw_order='C',
            mat_variable=None, axis_order=None):
    """
    Read array data from a .raw, .mat, .npy, .h5, .hdf5, or .hdf file.
    
    Function written by Chuqiao Shi (2022)
    See on GitHub: Chuqiao2333/Hierarchical_Clustering
    
    Modified by Adan J Mireles (April, 2024)
    - Addition of 'dp_dims', 'trim_dims', and 'trim_meta'
    - Modified 'print' statement
    
    Parameters
    ----------
    fname : str or pathlib.Path
        Path to the input file.
    hdf5_dataset : str or pathlib.Path or None, optional
        HDF5 dataset path to load. A uniquely tagged py4DSTEM EMD DataCube
        is selected automatically. Generic HDF5 requires a unique numeric
        multidimensional dataset or an explicit path.
    axis_order : sequence of int or None
        Source indices in ``(Ry, Rx, Ky, Kx)`` order for HDF5 and NumPy files.
        Tagged HDF5 axes are inferred when unambiguous. Unlabeled files
        retain storage order. Use the identity permutation to force it.
    mat_variable : str or pathlib.Path or None, optional
        Name of a numeric array in a MATLAB ``.mat`` file. For MATLAB v7.3
        (HDF5) files, a nested dataset path is also accepted. When omitted,
        the only numeric array with at least two dimensions is selected;
        multiple candidates require an explicit choice.
    raw_shape : tuple of 2 to 4 ints or None, optional
        Full shape stored in a raw file, in array axis order. For 4D-STEM,
        specify ``(Ry, Rx, Ky, Kx)``. If omitted, the legacy EMPAD layout
        uses ``dp_dims`` and requires a square scan grid.
    raw_dtype : numpy dtype, optional
        Stored raw scalar type, including byte order (for example ``'>u2'``).
        Defaults to float32. Used only for ``.raw`` files.
    raw_order : {'C', 'F'}, optional
        Storage order of raw values. Defaults to NumPy row-major order.
    trim_meta : bool or None, optional
        Crop the raw detector axes to ``trim_dims``. None keeps the historical
        crop for inferred EMPAD layouts and disables it for explicit
        ``raw_shape``, so an explicit shape is loaded without hidden trimming.
    clip : bool, optional
        Replace values below 1 with 1. Disabled by default to preserve raw
        detector counts, including zeros and negative values.
    repair_nans : bool, optional
        Replace patterns containing NaNs with neighbor averages (or replace
        NaNs with zero for 2D images). Disabled by default.

    Return:
        dp : numpy array
        
    Function modified by Adan Mireles to make '.mat' file reading more general (July 2024)
    """

    # Read 4D data from .raw file
    fname_end = Path(fname).suffix.lower()
    if axis_order is not None and fname_end not in ('.npy', '.h5', '.hdf5', '.hdf', '.emd'):
        raise ValueError('axis_order applies only to native NumPy and HDF5 files.')
    if fname_end != '.raw' and raw_shape is not None:
        raise ValueError("raw_shape applies only to .raw files.")
    if fname_end != '.mat' and mat_variable is not None:
        raise ValueError("mat_variable applies only to .mat files.")

    if fname_end == '.raw':
        dtype, stored, shape = _raw_layout(
            fname, raw_shape, raw_dtype, raw_order, trim_meta, trim_dims, dp_dims,
        )
        dp = np.fromfile(fname, dtype=dtype).reshape(stored, order=raw_order)
        if stored != shape:
            dp = dp[..., :shape[-2], :shape[-1]]

    elif fname_end == '.mat':
        if hdf5_dataset is not None:
            raise ValueError(
                "Use mat_variable, not hdf5_dataset, to select .mat data."
            )
        dp = _read_mat_file(fname, mat_variable=mat_variable)
        
    elif fname_end == '.npy':
        dp = np.load(fname, allow_pickle=False)
        if axis_order is not None:
            dp = dp.transpose(_axis_permutation(dp.ndim, axis_order))

    elif fname_end in {'.h5', '.hdf5', '.hdf', '.emd'}:
        dp = _read_hdf5_file(fname, dataset_path=hdf5_dataset, axis_order=axis_order)
        
    else:
        raise ValueError(
            "This function supports .mat, .raw, .npy, .h5, .hdf5, and .hdf "
            "files."
        )

    return _prepare_loaded_array(dp, fname, clip, repair_nans)

def _read_mat_file(filename, mat_variable=None):
    """Load one numeric 2D+ MATLAB variable, with explicit ambiguity handling.

    MATLAB v4-v7.2 files are inspected with ``whosmat`` and only the selected
    variable is loaded. MATLAB v7.3 files are read as HDF5 datasets.
    """
    path = Path(filename).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"'{path}' does not exist.")
    if not path.is_file():
        raise ValueError(f"'{path}' is not a file.")
    if h5py.is_hdf5(path):
        return _read_mat_file_h5py(path, mat_variable=mat_variable)

    mat_variable, _, _ = _mat_layout(path, mat_variable)
    try:
        data = io.loadmat(str(path), variable_names=[mat_variable])[mat_variable]
    except Exception as exc:
        raise ValueError(
            f"Could not load MATLAB variable '{mat_variable}' from '{path}': "
            f"{exc}"
        ) from exc
    if data.ndim < 2 or not (
        np.issubdtype(data.dtype, np.number)
        or np.issubdtype(data.dtype, np.bool_)
    ):
        raise TypeError(
            f"MATLAB variable '{mat_variable}' did not load as a numeric "
            "array with at least 2 dimensions."
        )
    return data


def _read_mat_file_h5py(filename, mat_variable=None):
    """Load one MATLAB v7.3 dataset; ignore #refs# during auto-selection."""
    path = Path(filename).expanduser()
    try:
        with h5py.File(path, 'r') as file:
            dataset = _select_hdf5_dataset(
                file, mat_variable, selector_name='mat_variable',
                exclude_internal=True,
            )
            return dataset[()]
    except OSError as exc:
        raise ValueError(
            f"Could not open '{path}' as a MATLAB v7.3 HDF5 file: {exc}"
        ) from exc


def save_mat_data(data, fileName, varName):
    """
    Save a numpy array as .mat file.
    
    Inputs: 
    - data: numpy array
    - fileName: string with '.mat' termination
    - varName: string - name of the variable to appear on MATLAB
    """
    
    # Must verify that function has termination '.npy'
    io.savemat(fileName, {varName: data})


def circular_mask(center_y, center_x, radius):
    """
    Make a 2D boolean mask where 'True' corresponds to a circular region of 
    user-defined radius and position.
    
    Inputs:
        center_y: y-coordinate center of mask (int or float) 
        center_x: x-coordinate center of mask (int or float) 
        radius: radius of 'True'-valued values
    """ 
    
    y, x = np.ogrid[-center_y:radius*2-center_y, -center_x:radius*2-center_x]
    mask = x**2 + y**2 <= radius**2
    return mask


def make_mask(centers, r_mask, mask_dim=(128, 128), invert=False,):
    """
    Create a circular or annular mask around given center points.

    Generates a boolean mask of specified dimensions, marking pixels
    within a radius or between radii from the given center point(s).
    Optionally inverts the mask.

    Parameters
    ----------
    center : tuple or list of tuples
        A tuple (y, x) representing the center of the mask, or a list of such 
        tuples for multiple centers.
    r_mask : float or tuple of floats
        Radius of the mask. If a tuple (inner_radius, outer_radius) is provided, 
        an annular mask is created.
    mask_dim : tuple of ints, optional
        Dimensions of the mask (height, width). Default is (128, 128).
    invert : bool, optional
        If True, inverts the mask. Default is False.

    Returns
    -------
    mask : np.ndarray of bool
        The generated boolean mask.

    Notes
    -----
    The function assumes the origin (0, 0) is at the top-left corner.
    """

    mask = np.zeros(mask_dim, dtype=bool)
    centers = np.atleast_2d(np.array(centers))
    
    # Create vertical and horizontal vectors with indices
    y_grid, x_grid = np.ogrid[:mask_dim[0], :mask_dim[1]] 
    
    for center in centers:
        y, x = center
        
        # Get a 2D map of all combinations of distances
        dist_sq = (y_grid - y) ** 2 + (x_grid - x) ** 2
        
        if isinstance(r_mask, tuple):
            mask |= (r_mask[0]**2 <= dist_sq) & (dist_sq <= r_mask[1]**2)
        else:
            mask |= dist_sq <= r_mask**2

    if invert:
        mask = ~mask

    return mask

def anscombe_transform(array, inverse=False):
    """
    Function that will perform the forward Anscombe transform of input array
    to stabilize the variance of Poisson noise and make it a constant value.
    
    If 'inverse' is True, the inverse (unbiased) Anscombre transform is applied.
    
    We approximate the exact unbiased inverse transform using a closed-form
    expression. See Makitalo & Foi (2011); doi:10.1109/TIP.2011.2121085.
    """
    
    if not inverse:
        transformed_arr = 2*np.sqrt(array + 3/8)
        
    else:
        transformed_arr = (1/4)*array**2 + (1/4)*np.sqrt(3/2)*array**(-1) - \
                          (11/8)*array**(-2) + (5/8)*np.sqrt(3/2)*array**(-3) - 1/8
    
    return transformed_arr

def add_poisson_noise(array, counts):
    """Draw Poisson counts from the relative intensities of an array.

    Parameters
    ----------
    array : array_like
        Input intensities. Negative values are set to zero in a copy before
        normalizing the array; the original is not modified. The remaining
        intensities must have a positive sum.
    counts : float
        Expected total count across the array, distributed in proportion to
        its nonnegative intensities.

    Returns
    -------
    numpy.ndarray
        Random integer counts with the same shape as ``array``. The realized
        total generally differs from ``counts`` because it is Poisson sampled.
    """

    # Remove any negative numbers and normalize
    noisy_array = np.copy(array)
    noisy_array[noisy_array < 0] = 0
    noisy_array /= np.sum(noisy_array)

    # Apply Poisson noise
    noisy_array = np.random.default_rng().poisson(noisy_array * counts,)

    return noisy_array

def get_surface_tilt_and_direction(surface, units='rad', show_results=True, figsize=(8, 5)):
    """
    Calculate the tilt magnitude and tilt axis (gradient direction) of a surface and optionally display the results.

    Parameters
    ----------
    surface : numpy.ndarray
        A 2D array of height values representing the surface.
    units : str, optional
        The unit of the tilt magnitude and direction. Can be 'rad' for radians or 'deg' for degrees.
        Default is 'rad'.
    show_results : bool, optional
        If True, plots the tilt magnitude and direction. Default is True.

    Returns
    -------
    tilt_magnitude : numpy.ndarray
        A 2D array where each value represents the angular magnitude of the gradient (tilt magnitude),
        in specified units (either radians or degrees).
    tilt_direction : numpy.ndarray
        A 2D array where each value represents the direction of the gradient, in specified units
        (either radians or degrees).


    Notes
    -----
    The tilt direction is calculated relative to the horizontal axis. Edge values for the tilt
    magnitude and direction are set based on the boundary conditions and may not accurately
    represent the actual tilt due to the lack of neighboring data.
    """

    # Compute gradients along x and y axes
    gy, gx = np.gradient(surface)

    # Calculate gradient magnitude and then calculate arctan of this magnitude
    gradient_magnitude = np.sqrt(gx**2 + gy**2)
    tilt_magnitude = np.arctan(gradient_magnitude)
    tilt_direction = np.arctan2(gy, gx) + np.pi

    # Convert tilt magnitude and direction to degrees if required
    if units == 'deg':
        tilt_magnitude = np.degrees(tilt_magnitude)
        tilt_direction = np.degrees(tilt_direction)
        unit_label = '(°)'
    else:
        unit_label = '(rad)'

    if show_results:
        fig, axs = plt.subplots(1, 2, figsize=figsize)

        # First subplot
        im1 = axs[0].imshow(tilt_direction, cmap='hsv')
        axs[0].axis('off')
        axs[0].set_title('Azimuthal\nAngle', fontsize=8)
        cbar1 = fig.colorbar(im1, ax=axs[0],)
        cbar1.ax.set_title(r'$\phi$ '+unit_label, fontsize=8, pad=5)

        # Second subplot
        im2 = axs[1].imshow(tilt_magnitude, cmap='gray')
        axs[1].axis('off')
        axs[1].set_title('Elevation\nAngle', fontsize=8)
        cbar2 = fig.colorbar(im2, ax=axs[1],)
        cbar2.ax.set_title(r'$\theta$ '+unit_label, fontsize=8, pad=5)

        # Adjust layout to make the subplots fit well
        plt.tight_layout()
        plt.show()

    return tilt_direction, tilt_magnitude


def visualize_field_phase_amplitude(field, Amp='raw', scale=True, subplot=True):
    """
    Visualize the phase and amplitude of a field as an RGB image and optionally display a color wheel.

    Parameters
    ----------
    field : complex ndarray or tuple
        The input field. Can be a complex array or a tuple of (phase, magnitude).
    Amp : str, optional
        Control for amplitude visualization:
        'uniform' - use a uniform amplitude across the image,
        'log' - use logarithmic scaling of the amplitude,
        'raw' - use the raw amplitude values.
    scale : bool, optional
        If True, plots a color wheel with corresponding phase hues. Default is False.
    subplot : bool, optional
        If True, uses subplots to show the image and color wheel; otherwise, separate figures.

    Returns
    -------
    rgb_image : ndarray
        An array representing the RGB visualization of the input field.

    Notes
    -----
    This code is based on the MATLAB code written by [author] in [date].
    """

    if isinstance(field, tuple):
        phase, amplitude = field
    else:
        phase = np.angle(field)
        amplitude = np.abs(field)

    # Normalize amplitude
    amplitude = amplitude/np.max(amplitude)

    if Amp == 'uniform':
        amplitude = np.ones_like(amplitude)
    elif Amp == 'log':
        min_amplitude = np.min(amplitude[amplitude > 0])
        amplitude = np.log(amplitude / min_amplitude) / np.log(amplitude.max())
    elif Amp != 'raw':
        raise ValueError("Amp must be 'uniform', 'log', or 'raw'.")

    # Create RGB image
    rgb_image = np.zeros((*amplitude.shape, 3))
    rgb_image[..., 0] = 0.5 * (np.sin(phase) + 1) * amplitude  # Red
    rgb_image[..., 1] = 0.5 * (np.sin(phase + np.pi / 2) + 1) * amplitude  # Green
    rgb_image[..., 2] = 0.5 * (-np.sin(phase) + 1) * amplitude  # Blue

    if not subplot:
        plt.figure(figsize=(10, 10))
        plt.axis('off')
        plt.imshow(rgb_image)
        plt.show()

    if scale:
        # Color wheel
        phase = np.linspace(0, 2 * np.pi, 256)
        r = 0.5 * (np.sin(phase) + 1)
        g = 0.5 * (np.sin(phase + np.pi / 2) + 1)
        b = 0.5 * (-np.sin(phase) + 1)
        colorwheel = np.stack([r, g, b], axis=1)
        warphase = ListedColormap(colorwheel)

        x, y = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(-1, 1, 256))
        z = x + 1j * y
        mask = x**2 + y**2 > 1
        z[mask] = np.nan

        hue = np.angle(z)
        idx = np.clip(((hue + np.pi) / (2 * np.pi) * 255).astype(int), 0, 255)
        color_wheel = colorwheel[idx]
        color_wheel = (color_wheel.T * np.abs(z)).T
        color_wheel = np.rot90(color_wheel, 2)
        color_wheel[np.isnan(color_wheel)] = 1.0

        if subplot:
            fig, axs = plt.subplots(1, 2, figsize=(12, 6))  # Unified figure creation
            axs[0].imshow(rgb_image)
            axs[0].axis('off')
            axs[1].imshow(color_wheel, origin='lower')
            axs[1].axis('off')
            sm = ScalarMappable(cmap=warphase)
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=axs[1], orientation='vertical', ticks=[0, 0.25, 0.5, 0.75, 1], fraction=0.046, pad=0.04)
            cbar.set_label('Hue', rotation=270, labelpad=15)
            cbar.set_ticklabels(["0", "π/2", "π", "3π/2", "2π"])
            plt.tight_layout()
            plt.show()
        else:
            plt.figure(figsize=(10, 10))
            plt.imshow(color_wheel, origin='lower')
            plt.axis('off')
            plt.show()


    return rgb_image














def clip_values(array, a_min=1, a_max=None):
    """Clip values in a numpy array to a specified range.

    This function clips the values in the input array to lie within the specified minimum and maximum 
    limits. Values less than `a_min` are set to `a_min`, and values greater than `a_max` (if provided) 
    are set to `a_max`. If `a_max` is not specified, no upper limit is applied.

    Parameters
    ----------
    array : np.ndarray
        The input numpy array whose values are to be clipped.
    a_min : float or int, optional
        The minimum value to which the elements in the array are clipped. Default is 1.
    a_max : float or int, optional
        The maximum value to which the elements in the array are clipped. If not specified, no upper 
        limit is applied.

    Returns
    -------
    clipped_array : np.ndarray
        The numpy array with values clipped to the specified range.

    Examples
    --------
    >>> arr = np.array([0, 2, 5, 10])
    >>> clip_values(arr, a_min=1, a_max=5)
    array([1, 2, 5, 5])

    Notes
    -----
    This function is a wrapper around `numpy.clip`, which performs the actual clipping operation. 
    The `a_min` and `a_max` parameters are inclusive, meaning that any value equal to `a_min` or 
    `a_max` will remain unchanged.
    """
    return np.clip(array, a_min, a_max)


def plot_centers_of_mass_with_histograms(centers_data, colors, labels=None, drawConvexHull=True,
                                         transparency=0.5, hist_height=0.16, bins=150,
                                         alpha=0.5, density=True, label_size=22, tick_label_size=18,
                                         x_range=(-0.9, 0.9), y_range=(-0.9, 0.9), hist_title_size=16):
    """
    Plots the centers of mass for all features from each dataset, centered at (0, 0),
    with histograms of the x and y coordinates.

    centers_data: The dataset with shape (n_datasets, A1, A2, n_spots, 2)
    hist_height: Height of the histograms as a fraction of total figure height
    label_size: Font size for the labels
    """

    # Check data compatibility
    assert type(drawConvexHull) is bool, "'drawConvexHull' must be a boolean (True/False) variable"
    assert type(density) is bool, "'density' must be a boolean  (True/False) variable"
    assert len(colors) == centers_data.shape[0], "The number of colors must match the number of datasets to plot."
    assert all(isinstance(item, str) for item in colors), "Not all elements are strings."

    n_datasets = centers_data.shape[0]

    # Create the main plot
    fig = plt.figure(figsize=(9, 9))
    ax_scatter = fig.add_axes([0.1, 0.1, 0.65, 0.65])
    ax_histx = fig.add_axes([0.1, 0.75, 0.65, hist_height], sharex=ax_scatter)
    ax_histy = fig.add_axes([0.75, 0.1, hist_height, 0.65], sharey=ax_scatter)

    # Disable labels on histogram to prevent overlap
    plt.setp(ax_histx.get_xticklabels(), visible=False)
    plt.setp(ax_histy.get_yticklabels(), visible=False)

    # Initialize standard deviation lists
    std_dev_y = []
    std_dev_x = []

    markers = ['*', 'D', 's', '.', 'v', 'o', 'P', 'X']  # Different markers
    line_styles = ['--', '-', '-.', ':']  # Different line styles

    for i in range(n_datasets):
        all_x_coords = []
        all_y_coords = []

        # Collect all coordinates from all feature indices for the current dataset
        for feature_index in range(centers_data.shape[3]):
            y_coords = centers_data[i, :, :, feature_index, 0].flatten()
            x_coords = centers_data[i, :, :, feature_index, 1].flatten()
            y_mean, x_mean = np.mean(y_coords), np.mean(x_coords)

            all_y_coords.extend(y_coords - y_mean)
            all_x_coords.extend(x_coords - x_mean)

            # Scatter plot for each feature of the dataset with different markers
            if feature_index == 1:
                transparency /= 3
            ax_scatter.scatter(x_coords - x_mean, y_coords - y_mean, color=colors[i], alpha=transparency,
                               marker=markers[i % len(markers)])

        # Calculate and store standard deviations
        std_dev_y.append(np.std(all_y_coords))
        std_dev_x.append(np.std(all_x_coords))

        # Combine all x and y coordinates
        combined_coords = np.column_stack((all_x_coords, all_y_coords))

        # Draw convex hull for the combined coordinates of the dataset with different line styles
        if drawConvexHull and len(combined_coords) > 2:
            hull = ConvexHull(combined_coords)
            for simplex in hull.simplices:
                ax_scatter.plot(combined_coords[simplex, 0], combined_coords[simplex, 1], color=colors[i],
                                linewidth=2, linestyle=line_styles[i % len(line_styles)])

        # Add label for the dataset
        if labels is not None:
            ax_scatter.plot([], [], color=colors[i], label=labels[i], linestyle='None',
                            marker=markers[i % len(markers)], markerfacecolor=colors[i])
        else:
            ax_scatter.plot([], [], color=colors[i], label=f'Dataset {i+1}', linestyle='None',
                            marker=markers[i % len(markers)], markerfacecolor=colors[i],)

        # Plot histograms
        ax_histx.hist(all_x_coords, bins=bins, color=colors[i], alpha=alpha,
                      density=density, label=rf'$\sigma$ = {std_dev_x[-1]:.2f}')
        ax_histy.hist(all_y_coords, bins=bins, color=colors[i], alpha=alpha, orientation='horizontal',
                      density=density, label=rf'$\sigma$ = {std_dev_y[-1]:.2f}')

        print(rf'$\sigma$ = {std_dev_x[-1]:.2f}')
        print(rf'$\sigma$ = {std_dev_y[-1]:.2f}')

    # Set labels and title for the scatter plot
    ax_scatter.set_xlabel(r'$k_x$ Displacement (px.)', fontsize=label_size)
    ax_scatter.set_ylabel(r'$k_y$ Displacement (px.)', fontsize=label_size)
    # ax_scatter.set_title('Centers of Mass with Histograms', fontsize=label_size)
    # ax_scatter.legend(fontsize=label_size)
    
    ax_scatter.set_xlim(x_range)
    ax_scatter.set_ylim(y_range)
    ax_scatter.set_xticks(np.linspace(-.8,.8,9))
    ax_scatter.set_yticks(np.linspace(-.8,.8,9))

    
    ax_scatter.tick_params(axis='both', which='major', labelsize=tick_label_size)
    ax_histx.tick_params(axis='both', which='major', labelsize=tick_label_size)
    ax_histy.tick_params(axis='both', which='major', labelsize=tick_label_size)
    ax_histx.set_title('Center of Mass Precision', fontsize=25, pad=30)

    # Set the tick labels for the histograms
    ax_histx.set_yticks([0, 1, 2, 3])
    ax_histy.set_xticks([0, 1, 2, 3])
    
    # ax_histx.set_title('Probability\n Density', fontsize=hist_title_size, rotation=270,pad=50)
    ax_histy.set_title('Noisy Dataset\n \n Denoised Dataset', fontsize=hist_title_size,pad=50)
    
    plt.show()

def plotStrain(strain_data, title='Strain', axis='on', lim_val=0.05, cmap='RdBu', **kwargs):
    """ Strain/Rotation map plotting """

    plt.figure(figsize=(4.5, 10))

    im1 = plt.imshow(strain_data, vmin=-lim_val, vmax=lim_val, cmap=cmap, **kwargs)

    # plt.xticks(np.arange(0, 255, 10))
    # plt.yticks(np.arange(0, 110, 10))
    # plt.yticks(np.arange(0, 60, step=10), size = 20)
    
    plt.axis(axis)
    plt.title(title)
    # plt.grid()
    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)

    cb = plt.colorbar(im1, cax=cax)
    cb.ax.tick_params(labelsize=10)

    plt.show()

def plotHist_andClusters(data, clusters, cluster_indices, bins=100, xrange=None, yrange=None, 
                         axis_title_size=18, tick_label_size=14, color='blue', outline_color='red'):
    """
    Plot a histogram from "data" and outline histograms for specified clusters.

    :param data: Data to be plotted.
    :param clusters: Array of integers indicating cluster membership for each data point.
    :param cluster_indices: List of cluster indices for which to plot histogram outlines.
    :param bins: Number of bins in the histogram.
    :param xrange: Tuple specifying the (min, max) range of the x-axis.
    :param color: Color of the main histogram.
    :param outline_color: Color of the outlines for specified clusters.
    """

    # Flatten data
    flattened_data = data.flatten()

    plt.figure(figsize=(6.5, 5))

    # Plot the main histogram
    counts, bin_edges, _ = plt.hist(
        flattened_data, bins=bins, range=xrange, color=color, alpha=0.5, label='All Data')

    # Calculate bin centers from edges
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])

    for index in cluster_indices:
        # Extract data for the current cluster
        cluster_data = flattened_data[clusters.flatten() == index]

        # Calculate histogram for the current cluster
        cluster_counts, _ = np.histogram(cluster_data, bins=bin_edges)

        # Plot histogram outline for the current cluster with the user-specified outline color
        plt.plot(bin_centers, cluster_counts,
                 label=f'Cluster {index}', color=outline_color, drawstyle='steps-mid')
    
    # Set the x-axis and y-axis range if specified
    if xrange:
        plt.xlim(xrange)
    if yrange:
        plt.ylim(yrange)
    
    for tick in plt.gca().get_xticks():
        plt.axvline(x=tick, color='gray', linestyle='--', linewidth=0.5)
    
    # Set tick label sizes
    plt.xticks(fontsize=tick_label_size)
    plt.yticks(fontsize=tick_label_size)
    
    plt.xlabel('Strain (%)', fontsize=axis_title_size)
    plt.ylabel('Frequency', fontsize=axis_title_size)
    # plt.legend()
    plt.show()

def inpaint_background(image, centers=None, radius=6, mask=None,
                       method='biharmonic', split_into_regions=False):
    """
    Estimate a smooth background by inpainting selected diffraction features.

    The inpainted region can be defined by one or more circular spot masks,
    an explicit Boolean mask, or the union of both. The default biharmonic
    method is useful for filling Bragg disks/spots with a locally smooth
    background estimate.

    Parameters
    ----------
    image : ndarray
        Two-dimensional diffraction pattern or image to inpaint.
    centers : array-like or None, optional
        One ``(ky, kx)`` center or an ``(N, 2)`` array of centers. Each center
        defines a circular region to inpaint. Required when ``mask`` is not
        provided.
    radius : float or array-like of floats, optional
        Radius, in pixels, of the circular region around each center. A scalar
        radius is applied to every center; otherwise provide one radius per
        center. Defaults to 6.
    mask : ndarray of bool or None, optional
        Explicit mask with the same shape as ``image``. True-valued pixels are
        inpainted. If both ``mask`` and circular regions are provided, their
        union is used.
    method : {'biharmonic'}, optional
        Inpainting method. 
    split_into_regions : bool, optional
        Passed to ``skimage.restoration.inpaint_biharmonic``. Splitting can be
        faster for disconnected masks, while ``False`` preserves the previous
        4Denoise behavior.

    Returns
    -------
    ndarray
        Image with selected pixels replaced by inpainted background values.
    """
    from skimage.restoration import inpaint_biharmonic

    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError(
            f"inpaint_background requires a 2D image; got shape {image.shape}."
        )
    if np.iscomplexobj(image):
        raise TypeError("inpaint_background requires a real-valued image.")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must contain only finite values.")

    if not isinstance(method, str):
        raise ValueError("method must be 'biharmonic'.")
    normalized_method = method.strip().lower().replace('-', '_')
    if normalized_method not in {'biharmonic', 'biharmonic_inpaint'}:
        raise NotImplementedError(
            "Only method='biharmonic' is currently implemented for "
            "inpaint_background."
        )
    if not isinstance(split_into_regions, (bool, np.bool_)):
        raise ValueError("split_into_regions must be a boolean.")

    h, w = image.shape
    inpaint_mask = np.zeros((h, w), dtype=bool)

    if mask is not None:
        explicit_mask = np.asarray(mask, dtype=bool)
        if explicit_mask.shape != image.shape:
            raise ValueError(
                f"mask must have shape {image.shape}; got "
                f"{explicit_mask.shape}."
            )
        inpaint_mask |= explicit_mask

    if centers is not None:
        center_values = np.asarray(centers, dtype=float)
        if center_values.shape == (2,):
            center_values = center_values.reshape(1, 2)
        elif center_values.ndim != 2 or center_values.shape[1] != 2:
            raise ValueError(
                "centers must be one (ky, kx) pair or an (N, 2) array."
            )
        if center_values.shape[0] == 0:
            raise ValueError("centers must contain at least one center.")
        if not np.all(np.isfinite(center_values)):
            raise ValueError("centers must contain only finite values.")

        radius_values = np.asarray(radius, dtype=float)
        if radius_values.ndim == 0:
            radius_values = np.full(
                center_values.shape[0],
                float(radius_values),
            )
        elif (
            radius_values.ndim == 1
            and radius_values.size == center_values.shape[0]
        ):
            pass
        else:
            raise ValueError(
                "radius must be a scalar or contain one value per center."
            )
        if (
            not np.all(np.isfinite(radius_values))
            or np.any(radius_values <= 0)
        ):
            raise ValueError("All radii must be positive and finite.")

        y_grid, x_grid = np.ogrid[:h, :w]
        for (center_y, center_x), spot_radius in zip(center_values, radius_values):
            dist_sq = (y_grid - center_y) ** 2 + (x_grid - center_x) ** 2
            inpaint_mask |= dist_sq <= float(spot_radius) ** 2

    if centers is None and mask is None:
        raise ValueError("Provide centers/radius, an explicit mask, or both.")
    if not np.any(inpaint_mask):
        raise ValueError("The inpainting mask selects no pixels.")
    if np.all(inpaint_mask):
        raise ValueError("The inpainting mask cannot cover the entire image.")

    inpaint_input = image.astype(np.result_type(image.dtype, np.float32), copy=True)
    return inpaint_biharmonic(
        inpaint_input,
        inpaint_mask,
        split_into_regions=bool(split_into_regions),
    )

def sort_peaks(peak_centers, center, order_length=None):
    """
    Sorts peak centers by distance from a center point and optionally resorts 
    them by angle in groups.

    Parameters
    ----------
    peak_centers : ndarray
        Array of shape (A, 2) containing the coordinates of the peak centers.
    center : tuple
        Tuple (center_y, center_x) specifying the center point for distance calculation.
    order_length : int, optional
        The number of elements in each group to sort based on angle after initial distance sorting.
        If None, no secondary sorting is performed.

    Returns
    -------
    sorted_array : ndarray
        Array of peak centers sorted by distance and optionally resorted by angle in groups.
    """
    center_y, center_x = center

    # Calculate distances from the center point
    distances = np.sqrt((peak_centers[:, 0] - center_y) ** 2 + (peak_centers[:, 1] - center_x) ** 2)
    sorted_indices = np.argsort(distances)
    sorted_peaks = peak_centers[sorted_indices]

    if order_length is not None and order_length > 1:
        # Secondary sorting by angle within groups defined by order_length
        num_full_groups = len(sorted_peaks) // order_length
        resorted_array = []

        for i in range(num_full_groups):
            start_idx = i * order_length
            end_idx = start_idx + order_length
            subgroup = sorted_peaks[start_idx:end_idx]
            angles = np.arctan2(subgroup[:, 1] - center_x, subgroup[:, 0] - center_y)
            angle_indices = np.argsort(angles)
            resorted_array.append(subgroup[angle_indices])

        # Process the remaining elements
        if len(sorted_peaks) % order_length != 0:
            start_idx = num_full_groups * order_length
            remaining_group = sorted_peaks[start_idx:]
            remaining_angles = np.arctan2(remaining_group[:, 1] - center_x, remaining_group[:, 0] - center_y)
            remaining_angle_indices = np.argsort(remaining_angles)
            resorted_array.append(remaining_group[remaining_angle_indices])

        # Concatenate all the groups back into a single array
        sorted_peaks = np.concatenate(resorted_array, axis=0)

    return sorted_peaks

def reconstruct_height(xGrad, yGrad, y_bds_flat, x_bds_flat, iterations=10, threshold_percent=0.5, 
                       returnGradients=True, max_window_size=7):
    
    """
    Make 3D reconstruction based on xGrad and yGrad information. For each 
    iteration, the gradient sign (without changing its magnitude) is refined 
    for surface continuity.
    """
    
    # Use the adaptive median filter for initial sign correction
    xCorr = fix_sign_errors_adaptive(xGrad, max_window_size=max_window_size, initial_window_size=3)
    yCorr = fix_sign_errors_adaptive(yGrad, max_window_size=max_window_size, initial_window_size=3)

    initial_threshold_percent = threshold_percent
    for i in tqdm(range(iterations), desc="Reconstructing height"):
        current_threshold_percent = initial_threshold_percent * (iterations - i) / iterations
               
        h_map = reconFromGradDir(yCorr, xCorr, plot=False)
        hmap_fixed = fix_tilt_and_height(h_map, y_bds_flat, x_bds_flat)

        if i < iterations - 1:
            
            # Obtain the gradients from the reconstructed map
            xGrad_recon, yGrad_recon = compute_gradients(hmap_fixed)

            # Compare the original, modified gradients xCorr, yCorr with xGrad_recon, yGrad_recon
            xDiff = np.abs(xCorr - xGrad_recon) 
            yDiff = np.abs(yCorr - yGrad_recon)

            # Determine threshold based on percentile
            xThreshold = np.percentile(xDiff, 100 - current_threshold_percent)
            yThreshold = np.percentile(yDiff, 100 - current_threshold_percent)
            
            # Flip signs where the difference exceeds the threshold
            xCorr[xDiff > xThreshold] *= -1
            yCorr[yDiff > yThreshold] *= -1
            
            # Fix signs of gradients using the adaptive function
            xCorr = fix_sign_errors_adaptive(xCorr, max_window_size=max_window_size, initial_window_size=3)
            yCorr = fix_sign_errors_adaptive(yCorr, max_window_size=max_window_size, initial_window_size=3)
                
            # Flip signs where the difference exceeds the threshold
            xCorr[xDiff > xThreshold] = 0.5 * (xCorr[xDiff > xThreshold] + xGrad_recon[xDiff > xThreshold])
            yCorr[yDiff > yThreshold] = 0.5 * (yCorr[yDiff > yThreshold] + yGrad_recon[yDiff > yThreshold])
                               
    if returnGradients:
        return hmap_fixed, xCorr, yCorr
        
    else: 
        
        return hmap_fixed


def fix_sign_errors_adaptive(img, max_window_size=7, initial_window_size=3, variance_threshold=0.05):
    """Flip pixels whose signs disagree with an adaptive local median.

    Parameters
    ----------
    img : numpy.ndarray
        Two-dimensional array of signed values. It is not modified.
    max_window_size : int, optional
        Largest odd neighborhood width considered around each pixel.
    initial_window_size : int, optional
        Starting odd neighborhood width; it must not exceed
        ``max_window_size``.
    variance_threshold : float, optional
        Stop expanding a neighborhood once its variance is below this value.

    Returns
    -------
    numpy.ndarray
        Copy of ``img`` with sign-disagreeing pixels multiplied by -1.

    Notes
    -----
    Neighborhoods are clipped at image edges. If no window falls below the
    variance threshold, the median of the largest examined window is used.
    """

    # Ensure both dimensions of the initial window size are odd for center pixel calculation
    if initial_window_size % 2 == 0 or max_window_size % 2 == 0:
        raise ValueError("Both initial_window_size and max_window_size must be odd.")

    # Create a copy of the original image to store the corrected values.
    corrected_img = np.copy(img)

    # Get the dimensions of the image.
    rows, cols = img.shape

    # Slide through the image using the adaptive window.
    for i in range(rows):
        for j in range(cols):
            # Start with the initial window size
            window_size = initial_window_size
            margin = window_size // 2

            # Get the center pixel value
            center_val = img[i, j]

            # Loop to adaptively increase window size
            while window_size <= max_window_size:
                # Ensure the window does not exceed the image boundaries
                r_start = max(0, i - margin)
                r_end = min(rows, i + margin + 1)
                c_start = max(0, j - margin)
                c_end = min(cols, j + margin + 1)

                # Extract the current neighborhood window
                window = img[r_start:r_end, c_start:c_end]
                
                # Compute the median and variance of the current window
                window_median = np.median(window)
                window_variance = np.var(window)

                # Check if the variance is below a threshold, meaning it's not noisy
                if window_variance < variance_threshold:
                    break  # Stop increasing window size, variance is low
                
                # Otherwise, increase the window size and try again
                window_size += 2  # Increase the window size by 2 (to maintain odd size)
                margin = window_size // 2

            # Check the sign of the center pixel and the median
            if np.sign(window_median) != np.sign(center_val):
                corrected_img[i, j] *= -1

    return corrected_img


def reconFromGradDir(grad_x, grad_y, im_height=None, plot=True):
    
    """
    Function based on MATLAB code written by Colin Ophus (MM/YYYY) 
    """
    
    padding = 2  # padding of reconstruction space
    qMin = 0.00  # min spatial frequency in 1/pixels
    qMax = 0.25  # max spatial frequency in 1/pixels
    num_iter = 50
    step_size = 0.99

    # Coordinates
    im_size = grad_x.shape
    N = tuple(s * padding for s in im_size)
    ky_grid, kx_grid = makeFourierCoords(N, 1)
    q2a = ky_grid**2 + kx_grid**2

    # Operators
    q2inv = np.divide(1, q2a, out=np.zeros_like(q2a), where=q2a > 0)
    qFilt = np.exp(q2a / (-2 * qMax**2))
    if qMin > 0:
        qFilt = qFilt * (1 - np.exp(q2a / (-2 * qMin**2)))
    ky_operator = (-1j / 4) * ky_grid * q2inv * qFilt
    kx_operator = (-1j / 4) * kx_grid * q2inv * qFilt

    # Normalize the gradients
    grad_x = grad_x - np.median(grad_x)
    grad_y = grad_y - np.median(grad_y)

    # Mask updates
    vx = np.arange(im_size[0])
    vy = np.arange(im_size[1])
    mask = np.zeros(N, dtype=bool)
    mask[np.ix_(vx, vy)] = True
    mask_inv = ~mask

    # Reconstruct height
    recon_height = np.zeros(N)
    for a0 in range(num_iter):
        grad_x_recon = (np.roll(recon_height, shift=-1, axis=0) -
                        np.roll(recon_height, shift=1, axis=0)) / 2
        grad_y_recon = (np.roll(recon_height, shift=-1, axis=1) -
                        np.roll(recon_height, shift=1, axis=1)) / 2

        # Difference and masking
        grad_x_recon[mask] = grad_x_recon[mask] - grad_x.ravel()
        grad_y_recon[mask] = grad_y_recon[mask] - grad_y.ravel()
        grad_x_recon[mask_inv] = 0
        grad_y_recon[mask_inv] = 0

        recon_update = np.fft.ifft2(
            np.fft.fft2(grad_x_recon) * ky_operator +
            np.fft.fft2(grad_y_recon) * kx_operator
        ).real

        recon_height -= step_size * recon_update

    # Crop
    recon_height = recon_height[np.ix_(vx, vy)]

    # Plotting
    if plot:
        plt.figure(11)
        plt.clf()
        ax = plt.gca()
        Ip1 = recon_height - np.median(recon_height)
        if im_height is None:
            im = ax.imshow(Ip1, cmap='turbo')
        else:
            Ip2 = im_height - np.median(im_height)
            im = ax.imshow(np.hstack((Ip1, Ip2)), cmap='turbo')

        plt.axis('equal')
        plt.axis('off')

        # Adjust the colorbar to have the same height as the image
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax)
        plt.show()

    return recon_height

def makeFourierCoords(size, spacing):
    """Return ``(Ky, Kx)`` FFT frequency grids for a ``(Ny, Nx)`` image."""
    ny, nx = size
    ky = np.fft.fftfreq(ny, spacing)
    kx = np.fft.fftfreq(nx, spacing)
    return tuple(np.meshgrid(ky, kx, indexing='ij'))

def fix_tilt_and_height(height_map, y_bds, x_bds):
    """
    Helper function to perform linear regression and return the slope
    """
    def get_slope(ave_height):
        x = np.arange(ave_height.size)
        A = np.vstack([x, np.ones_like(x)]).T
        slope, _ = np.linalg.lstsq(A, ave_height, rcond=None)[0]
        return slope

    # 1. Linear regression for x-axis and adjust tilt
    ave_height_x = np.mean(height_map, axis=0)
    slope_x = get_slope(ave_height_x)
    height_map = rotate_height(
        height_map, np.arctan(slope_x) * 180 / np.pi, axis='x')

    # 2. Linear regression for y-axis and adjust tilt
    ave_height_y = np.mean(height_map, axis=1)
    slope_y = get_slope(ave_height_y)
    height_map = rotate_height(
        height_map, np.arctan(slope_y) * 180 / np.pi, axis='y')

    # 3. Adjust the average height based on a chosen region
    height_map = height_map - np.mean(height_map[y_bds[0]:y_bds[1], x_bds[0]:x_bds[1]])

    return height_map

def compute_gradients(height_map):
    """
    Compute gradients given a 3D map
    """
    
    phi, theta = get_surface_tilt_and_direction(height_map, units='rad', show_results=False)
    
    grads = get_gradients(np.stack((phi, theta), axis=-1), rot_angle=180)

    return grads[...,1], grads[...,0]  

def rotate_height(height, angle, axis='x'):
    """Rotate the height map based on the specified axis and angle.

    Parameters:
    - height: 2D numpy array representing the height map.
    - angle: float, rotation angle in degrees.
    - axis: str, 'x' for x-axis rotation, 'y' for y-axis rotation.

    Returns:
    - 2D numpy array representing the rotated height map.
    """

    shape_array = np.shape(height)

    if axis == 'x':
        i_values = np.arange(shape_array[1])
        adjustment = i_values * np.tan(angle * np.pi / 180)
        height_rot = height[:, :shape_array[1]] - adjustment
    elif axis == 'y':
        i_values = np.arange(shape_array[0])
        adjustment = i_values * np.tan(angle * np.pi / 180)
        height_rot = height[:shape_array[0], :] - adjustment[:, np.newaxis]

    return height_rot

def low_std_mask_and_average(data, percentile=5):
    """
    Generates a mask for the X% of pixels with the lowest standard deviation along the N axis
    and returns a vector of length N by averaging those masked pixels.

    Parameters:
    - data: numpy array of shape (A, B, N) where N is the number of features
    - percentile: Percentage of pixels to be considered with the lowest standard deviation

    Returns:
    - avg_vector: numpy array of length N representing the averaged values across the masked pixels
    """

    # Calculate standard deviation along the last axis
    std_dev = np.std(data, axis=2)
    
    # Determine the threshold for the lowest X% standard deviation
    threshold = np.percentile(std_dev, percentile)

    # Generate the mask where std_dev is less than or equal to the threshold
    mask = std_dev <= threshold

    # Plot the mask with flat pixels
    plt.figure(figsize=(6, 6))
    plt.imshow(mask, cmap='gray')
    plt.title(f'Flat Mask ({percentile}%)')
    plt.axis('off')
    plt.show()

    # Apply the mask and calculate mean intensities
    masked_data = data[mask, :]
    avg_vector = np.mean(masked_data, axis=0)

    return avg_vector

def mask_and_average(data, function='std', percentile=5, threshold='lower', 
                     return_mask=False, show_mask=True):
    """
    Generates a mask for the X% of pixels based on the specified metric along the last axis
    and returns a vector of length N (or N, M) by averaging those masked pixels.

    Parameters:
    - data: numpy array of shape (A, B, N) or (A, B, N, M)
    - function: Metric to calculate ('std_1d', 'sum_2d', etc.)
    - percentile: Percentage of pixels to be considered based on the metric
    - threshold: 'lower' or 'upper' to specify the percentile direction

    Returns:
    - avg_vector: numpy array representing the averaged values across the masked pixels
    """

    # Calculate the specified metric along the last axis
    metric = _calculate_metric(data, function)

    # Determine the threshold based on the specified percentile and direction
    if threshold == 'lower':
        thresh_value = np.percentile(metric, percentile)
        mask = metric <= thresh_value
    elif threshold == 'upper':
        thresh_value = np.percentile(metric, 100 - percentile)
        mask = metric >= thresh_value
    else:
        raise ValueError(f"Unsupported threshold type: {threshold}")
        
    if show_mask:
        # Plot the mask
        plt.figure(figsize=(6, 6))
        plt.imshow(mask, cmap='gray')
        plt.title(f'Mask ({threshold} {percentile}%) based on {function}')
        plt.axis('off')
        plt.show()

    # Apply the mask and calculate the mean across the masked pixels
    masked_data = data[mask]
    avg = np.mean(masked_data, axis=0)
    
    if return_mask:
        return avg, mask
    
    else:
        return avg

def _calculate_metric(data, function):
    """
    Calculate the metric based on the specified function.

    Parameters:
    - data: numpy array of shape (A, B, N) or (A, B, N, M)
    - function: String specifying the metric to calculate ('std', 'sum', etc.)

    Returns:
    - metric: 2D numpy array of shape (A, B) containing the calculated metric
    """
    if function == 'std_1d':
        metric = np.std(data, axis=-1)
    elif function == 'sum_2d':
        metric = np.sum(data, axis=(-2, -1))
    else:
        raise ValueError(f"Unsupported function: {function}")
    return metric

def get_average_clusters(dataset, cluster_map,
                         plot_averages=True, vmin=4, vmax=14,cmap='turbo',logScale=False):
    """Average diffraction patterns at scan positions with the same cluster ID.

    Parameters
    ----------
    dataset : HyperData
        Four-dimensional data with shape ``(Ry, Rx, Ky, Kx)``.
    cluster_map : numpy.ndarray
        Integer labels with shape ``(Ry, Rx)``. The current implementation
        expects contiguous labels ``0, 1, ..., K-1``.
    plot_averages : bool, optional
        Display each cluster average before returning it.
    vmin, vmax : float, optional
        Color limits for the displayed images only.
    cmap : str, optional
        Matplotlib colormap for the displayed images.
    logScale : bool, optional
        Display ``log(average + 1)`` rather than ``average + 1``. This does
        not change the returned data.

    Returns
    -------
    HyperData
        Stack of cluster-mean patterns with shape ``(K, Ky, Kx)``. The
        returned object does not currently inherit the input calibration.
    """

    A, B, C, D = dataset.shape
    E, F = cluster_map.shape
    
    assert A == E and B == F, "The 1st and 2nd dimensions of 'dataset' must match the dimensions of 'cluster_map'" 
    
    # Count number of clusters
    n_clusters = len(np.unique(cluster_map))
    average_values = np.zeros((n_clusters, C, D))
    
    # Loop over each cluster
    for cluster_idx in range(n_clusters):
            
        # Calculate the average across all selected patterns for this cluster
        average_values[cluster_idx] = np.mean(dataset.array[cluster_map == cluster_idx], axis=0)
        
    if plot_averages:
        for i in range(n_clusters):
            if logScale:
                plt.imshow(np.log(average_values[i]+1), vmin=vmin, vmax=vmax, cmap=cmap)
            else:
                plt.imshow(average_values[i]+1,vmin=vmin,vmax=vmax,cmap=cmap)
            plt.axis(False)
            plt.show()
    
    return HyperData(average_values)

def get_cluster_masks(clusterMap):
    """
    Separate the clusters in cluster map
    """
    
    A, B = clusterMap.shape
    labels = np.unique(clusterMap)

    cluster_masks = np.zeros((len(labels),A,B), dtype=bool)
    
    for label in labels:
        
        cluster_masks[label][clusterMap == label] = clusterMap[clusterMap == label]
        
def shift_mask_integer(mask: np.ndarray, 
                       dy: int = 0, 
                       dx: int = 0) -> np.ndarray:
    """
    Shift a boolean mask by integer dy, dx with padding of False (no wrap).

    Parameters
    ----------
    mask : np.ndarray of bool
    dy : int
        Shift in the y–direction (positive moves content *down*).
    dx : int
        Shift in the x–direction (positive moves content *right*).

    Returns
    -------
    shifted : np.ndarray of bool
    """
    h, w = mask.shape
    # create empty output
    shifted = np.zeros_like(mask, dtype=bool)

    # source and destination slicing
    # dest y-range
    y0_dst = max(dy, 0)
    y1_dst = min(h + dy, h)
    # dest x-range
    x0_dst = max(dx, 0)
    x1_dst = min(w + dx, w)

    # corresponding source ranges
    y0_src = max(-dy, 0)
    y1_src = min(h - dy, h)
    x0_src = max(-dx, 0)
    x1_src = min(w - dx, w)

    shifted[y0_dst:y1_dst, x0_dst:x1_dst] = mask[y0_src:y1_src, x0_src:x1_src]
    return shifted

def fill_nans_1d(arr: np.ndarray) -> np.ndarray:
    """
    Return a copy of the 1D array `arr` where NaNs have been replaced by
    linear interpolation between the surrounding valid points.
    
    Leading/trailing NaNs are filled with the first/last valid value.
    
    Parameters
    ----------
    arr : np.ndarray, shape (N,)
        Input array containing floats and possibly NaNs.
    
    Returns
    -------
    out : np.ndarray, shape (N,)
        Copy of `arr` with NaNs replaced by interpolated values.
    
    Raises
    ------
    ValueError
        If `arr` is not 1D or if all values are NaN.
    """
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 1:
        raise ValueError("Only 1D arrays are supported")
    
    x = np.arange(arr.size)
    mask_good = ~np.isnan(arr)
    
    if not mask_good.any():
        raise ValueError("Array contains only NaNs; cannot interpolate")
    
    # np.interp: for x < first_good it returns arr[first_good],
    # for x > last_good returns arr[last_good].
    filled = arr.copy()
    filled[np.isnan(arr)] = np.interp(
        x[np.isnan(arr)],
        x[mask_good],
        arr[mask_good]
    )
    return filled

def merge_cluster_maps(cluster_maps):
    """
    Merge N cluster maps (same shape) by fragmenting overlapping regions.
    Each pixel has an N‐tuple of original labels; we assign a new unique
    label to each distinct N‐tuple, and remap background (all zeros) → 0.

    Parameters
    ----------
    cluster_maps : list of np.ndarray, each shape (H, W), integer labels
        The input cluster maps to merge. 0 is background.

    Returns
    -------
    merged_map : np.ndarray[int], shape (H, W)
        Integer map where each unique combination of input‐map labels
        has its own cluster ID (0 for background).
    """
    # stack into (H, W, N) and flatten to (H*W, N)
    stack = np.stack(cluster_maps, axis=-1)
    H, W, N = stack.shape
    flat = stack.reshape(-1, N)

    # build map from tuple of original labels → new ID
    combo_to_id = {}
    next_id = 1
    merged_flat = np.zeros(flat.shape[0], dtype=int)

    for i, row in enumerate(flat):
        key = tuple(row)
        if key not in combo_to_id:
            combo_to_id[key] = next_id
            next_id += 1
        merged_flat[i] = combo_to_id[key]

    # background key is all zeros
    bg_key = tuple([0]*N)
    if bg_key in combo_to_id:
        bg_id = combo_to_id[bg_key]
        # set background pixels to 0
        merged_flat[merged_flat == bg_id] = 0
        # shift down any IDs > bg_id by 1 so labels remain contiguous
        merged_flat = merged_flat - (merged_flat > bg_id).astype(int)

    # reshape back to (H, W)
    merged_map = merged_flat.reshape(H, W)
    return merged_map

from scipy.ndimage import binary_dilation

def filter_and_split_cluster_map(cluster_map: np.ndarray, min_size: int = 10) -> np.ndarray:
    """
    Split each integer-labeled region into connected-component "islands",
    reassign any island smaller than min_size to the majority neighboring island,
    and renumber islands so labels run from 0..M-1 consecutively.

    Notes
    -----
    - There is no special "background" label; every integer label in `cluster_map`
      is treated the same (including 0, if present).
    - Connected components use 4-connectivity (same default as scipy.ndimage.label).
    - Neighbor voting uses an 8-neighborhood around the island boundary.

    Parameters
    ----------
    cluster_map : np.ndarray[int], shape (H, W)
        Input 2D array of cluster labels (all labels treated equally).
    min_size : int
        Minimum island size to keep. Islands smaller than this are reassigned
        to the most common neighboring island label when possible.

    Returns
    -------
    np.ndarray[int], shape (H, W)
        Filtered and fully-split cluster map, with new labels 0..M-1.
    """
    cluster_map = np.asarray(cluster_map)
    H, W = cluster_map.shape

    comp_global = np.zeros((H, W), dtype=int)
    next_id = 0
    island_sizes: dict[int, int] = {}

    # Step 1: split every label (including 0) into connected-component islands
    for lab in np.unique(cluster_map):
        mask_lab = (cluster_map == lab)
        if not mask_lab.any():
            continue
        comp_lab, num_comp = ndimage.label(mask_lab)  # default 4-connectivity
        for comp_idx in range(1, num_comp + 1):
            comp_mask = (comp_lab == comp_idx)
            comp_size = int(comp_mask.sum())
            comp_global[comp_mask] = next_id
            island_sizes[next_id] = comp_size
            next_id += 1

    # Step 2: reassign small islands based on majority neighbor (no background special-casing)
    neigh_struct = np.ones((3, 3), dtype=bool)  # 8-neighborhood for boundary expansion

    for island_id in sorted(island_sizes, key=island_sizes.get):
        if island_sizes[island_id] >= min_size:
            continue
        if not np.any(comp_global == island_id):  # may have been merged already
            continue

        mask = (comp_global == island_id)
        border = binary_dilation(mask, structure=neigh_struct) & ~mask
        neigh = comp_global[border]
        neigh = neigh[neigh != island_id]

        if neigh.size:
            target = int(np.bincount(neigh).argmax())
            comp_global[mask] = target
        # else: no neighbors (e.g., single-island map); keep it as-is

    # Step 3: renumber islands consecutively (0..M-1)
    old_ids = np.unique(comp_global)
    remap = {old_id: new_id for new_id, old_id in enumerate(old_ids)}
    new_map = np.vectorize(remap.get, otypes=[int])(comp_global).astype(int)

    return new_map

#%%

def spiral_matrix(matrix, return_indices=True):
    """
    Extract elements from a 2D NumPy array in a spiral order or returns the flat indices of the spiral order.
    
    Parameters
    ----------
    matrix : numpy.ndarray
        The 2D array from which to extract elements in a spiral order.
    indices : bool, optional
        If True, returns the flat indices of the elements in spiral order.
        If False, returns the elements themselves.
    
    Returns
    -------
    numpy.ndarray
        An array of values or indices in spiral order.
    
    Examples
    --------
    >>> matrix = np.array([[10, 20], [30, 40]])
    >>> spiral_matrix(matrix, indices=False)
    array([10, 20, 40, 30])
    >>> spiral_matrix(matrix, indices=True)
    array([0, 1, 3, 2])
    
    Notes
    -----
    This function assumes the input matrix is 2D and at least 1x1 in size. The indices are computed relative to the flattened matrix.
    """
    
    
    result = []
    while matrix.size > 0:
        # Add the first row
        result.append(matrix[0, :])
        matrix = matrix[1:]  # Remove the first row
        
        if matrix.size == 0:
            break
        
        # Add the last column
        result.append(matrix[:, -1])
        matrix = matrix[:, :-1]  # Remove the last column
        
        if matrix.size == 0:
            break
        
        # Add the last row reversed
        result.append(matrix[-1, ::-1])
        matrix = matrix[:-1]  # Remove the last row
        
        if matrix.size == 0:
            break
        
        # Add the first column reversed
        result.append(matrix[::-1, 0])
        matrix = matrix[:, 1:]  # Remove the first column

    return np.concatenate(result)

def gradient_ascent(data, start, learning_rate=0.1, max_iters=100):
    """Walk uphill in a 2D image using its local numerical gradient.

    Parameters
    ----------
    data : numpy.ndarray
        Two-dimensional scalar field.
    start : tuple of float
        Initial ``(y, x)`` position in pixel coordinates.
    learning_rate : float, optional
        Step multiplier applied to the gradient at each visited pixel.
    max_iters : int, optional
        Maximum number of update steps.

    Returns
    -------
    tuple of float
        Final ``(y, x)`` position, which can be subpixel.

    Notes
    -----
    Gradient values are sampled at integer-truncated coordinates. The walk
    does not constrain positions to the image bounds; an oversized step can
    produce an indexing error.
    """
    y, x = start
    for i in range(max_iters):
        grad_y, grad_x = np.gradient(data)
        y += learning_rate * grad_y[int(y), int(x)]
        x += learning_rate * grad_x[int(y), int(x)]
        if grad_y[int(y), int(x)] == 0 and grad_x[int(y), int(x)] == 0:
            break
    return y, x

# Gaussian fitting
def gaussian_2d(xdata, y0, x0, yalpha, xalpha, amplitude, offset):
    """Evaluate an axis-aligned 2D Gaussian in ``(y, x)`` coordinates.

    Parameters
    ----------
    xdata : pair of array_like
        Broadcastable ``(y, x)`` coordinate arrays, or a ``(2, N)`` array.
    y0, x0 : float
        Center in pixel coordinates.
    yalpha, xalpha : float
        Gaussian standard deviations along the y and x axes.
    amplitude : float
        Gaussian peak amplitude relative to the baseline.
    offset : float
        Constant baseline.

    Returns
    -------
    numpy.ndarray
        Model values with the broadcast shape of the coordinates.
    """
    y, x = xdata
    return offset + amplitude * np.exp(
        -(((y - y0) ** 2 / (2 * yalpha ** 2)) + ((x - x0) ** 2 / (2 * xalpha ** 2)))
    )

def fit_gaussian_2d(data):
    """Fit an axis-aligned Gaussian and return its ``(y, x)`` center.

    Parameters
    ----------
    data : numpy.ndarray
        Two-dimensional image to fit with :func:`gaussian_2d`.

    Returns
    -------
    tuple of float
        Fitted center ``(y0, x0)`` in pixel coordinates. Other fitted
        parameters are not returned.

    Notes
    -----
    The fit is unweighted and unconstrained. Its initial center is the middle
    pixel, with unit widths, maximum image value as amplitude, and zero offset.
    """
    x = np.arange(data.shape[1])
    y = np.arange(data.shape[0])
    x, y = np.meshgrid(x, y)
    xdata = np.vstack((y.ravel(), x.ravel()))
    initial_guess = (data.shape[0]//2, data.shape[1]//2, 1, 1, data.max(), 0)
    popt, _ = curve_fit(gaussian_2d, xdata, data.ravel(), p0=initial_guess)
    return popt[0], popt[1]

# Elliptical Gaussian fitting
def elliptical_gaussian_2d(xdata, y0, x0, yalpha, xalpha, theta, amplitude, offset):
    """Evaluate a rotated elliptical Gaussian in ``(y, x)`` coordinates.

    Parameters
    ----------
    xdata : pair of array_like
        Broadcastable ``(y, x)`` coordinate arrays, or a ``(2, N)`` array.
    y0, x0 : float
        Center in pixel coordinates.
    yalpha, xalpha : float
        Gaussian standard deviations along the rotated principal axes.
    theta : float
        In-plane rotation angle in radians.
    amplitude : float
        Gaussian peak amplitude relative to the baseline.
    offset : float
        Constant baseline.

    Returns
    -------
    numpy.ndarray
        Model values with the broadcast shape of the coordinates.
    """
    y, x = xdata
    a = (np.cos(theta)**2 / (2 * xalpha**2)) + (np.sin(theta)**2 / (2 * yalpha**2))
    b = -(np.sin(2*theta) / (4 * xalpha**2)) + (np.sin(2*theta) / (4 * yalpha**2))
    c = (np.sin(theta)**2 / (2 * xalpha**2)) + (np.cos(theta)**2 / (2 * yalpha**2))
    return offset + amplitude * np.exp(-(a * ((x - x0)**2) + 2 * b * (x - x0) * (y - y0) + c * ((y - y0)**2)))

def fit_elliptical_gaussian_2d(data):
    """Fit a rotated elliptical Gaussian and return its ``(y, x)`` center.

    Parameters
    ----------
    data : numpy.ndarray
        Two-dimensional image to fit with :func:`elliptical_gaussian_2d`.

    Returns
    -------
    tuple of float
        Fitted center ``(y0, x0)`` in pixel coordinates. Widths, angle,
        amplitude, and offset are fitted but not returned.

    Notes
    -----
    The fit is unweighted and unconstrained. It starts at the middle pixel
    with unit widths, zero rotation, maximum image value as amplitude, and
    zero offset.
    """
    x = np.arange(data.shape[1])
    y = np.arange(data.shape[0])
    x, y = np.meshgrid(x, y)
    xdata = np.vstack((y.ravel(), x.ravel()))
    initial_guess = (data.shape[0]//2, data.shape[1]//2, 1, 1, 0, data.max(), 0)
    popt, _ = curve_fit(elliptical_gaussian_2d, xdata, data.ravel(), p0=initial_guess)
    return popt[0], popt[1]

def mask_corrupted_pixels(arr, threshold=3, window_size=3):
    """
    Identify and mask corrupted pixels in a 2D array based on a threshold difference
    from the neighboring area, which is defined by the window size.

    Parameters
    ----------
    arr : np.ndarray
        The input 2D array.
    threshold : float, optional
        The threshold difference to identify corrupted pixels. A pixel is considered
        corrupted if its value differs from the mean of its neighbors by more than
        this threshold. Default is 3.
    window_size : int, optional
        The size of the window used to define the neighboring area around each pixel.
        Must be an odd integer. Default is 3.

    Returns
    -------
    mask : np.ndarray
        A 2D boolean array where `True` indicates a corrupted pixel.
    """
    if window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer.")
    
    # Initialize the mask with False
    mask = np.zeros_like(arr, dtype=bool)
    
    # Calculate the offset based on the window size
    offset = window_size // 2
    
    # Get the dimensions of the array
    rows, cols = arr.shape
    
    # Iterate over each pixel (excluding the border pixels)
    for i in range(offset, rows - offset):
        for j in range(offset, cols - offset):
            # Extract the pixel's neighboring area based on the window size
            neighbors = arr[i-offset:i+offset+1, j-offset:j+offset+1]
            neighbors_mean = np.std(neighbors)
            
            # Calculate the difference between the pixel and the mean of its neighbors
            if np.abs(arr[i, j] - neighbors_mean) > threshold:
                mask[i, j] = True
                
    return mask

def get_gradients(sol_array, rot_angle=0, show_result=False, invertY=False, invertX=False, cbar_fraction=0.04):
    """Calculate directional gradients from a solution array of (phi, theta) values.

    This function computes the directional gradients (dz/dx and dz/dy) from a solution array that 
    contains azimuthal (phi) and elevation (theta) angles. The gradients are computed considering 
    a specified rotation angle. Optionally, the gradients can be visualized as 2D images.

    Parameters
    ----------
    sol_array : ndarray
        A 3D numpy array of shape (rows, cols, 2) where the last dimension represents the angles 
        (phi, theta) in radians.
    rot_angle : float, optional
        The rotation angle in degrees to adjust the azimuthal angle (phi). Default is 0.
    show_result : bool, optional
        If True, displays the gradients as images with colorbars. Default is False.
    invertY : bool, optional
        If True, inverts the y-axis gradient. Default is False.
    invertX : bool, optional
        If True, inverts the x-axis gradient. Default is False.

    Returns
    -------
    array_gradients : ndarray
        A 3D numpy array of shape (rows, cols, 2) containing the computed gradients. 
        The last dimension holds the gradients (dz/dx, dz/dy).

    Examples
    --------
    Given a solution array `sol_array` with shape (100, 100, 2):
    
    >>> gradients = get_gradients(sol_array, rot_angle=45, show_result=True)
    This will calculate the gradients after rotating phi by 45 degrees and display the results.

    Notes
    -----
    The function assumes that the input array contains azimuthal angles in the first channel 
    (phi) and elevation angles in the second channel (theta). The rotation angle is applied 
    to the azimuthal angle before computing the gradients. The option to invert the gradients 
    allows flexibility in adjusting the gradient directions based on the specific application.
    """

    # Adjust phi by the rotation angle
    phi = sol_array[:, :, 0] - rot_angle * np.pi / 180
    theta = sol_array[:, :, 1]
    
    # Compute gradients
    dzdy = np.tan(theta) * np.cos(phi)
    dzdx = np.tan(theta) * np.sin(phi)

    # Apply inversion if required
    if invertY:
        dzdy = -dzdy
    if invertX:
        dzdx = -dzdx

    # Stack gradients into a single array
    array_gradients = np.stack((dzdx, dzdy), axis=-1)
    
    if show_result:
        # Plotting the gradients
        fig, axs = plt.subplots(1, 2, figsize=(8, 4))

        # Gradient X
        im1 = axs[0].imshow(array_gradients[:,:,0], cmap='RdBu')
        axs[0].axis('off')
        axs[0].set_title('Gradient X', fontsize=10)
        cbar1 = fig.colorbar(im1, ax=axs[0], fraction=cbar_fraction)
        cbar1.ax.set_title(r'$\nabla_X$', fontsize=8, pad=5)
        
        # Gradient Y
        im2 = axs[1].imshow(array_gradients[:,:,1], cmap='RdBu')
        axs[1].axis('off')
        axs[1].set_title('Gradient Y', fontsize=10)
        cbar2 = fig.colorbar(im2, ax=axs[1], fraction=cbar_fraction)
        cbar2.ax.set_title(r'$\nabla_Y$', fontsize=8, pad=5)
        
        plt.tight_layout()
        plt.show()
    
    return array_gradients

def correct_strain(exx, eyy, exy, phi, theta):
    """
    Correct strain arrays for in-plane surface tilt
    
    The input strain arrays `exx`, `eyy`, and `exy` must be corrected to account for 
    the in-plane tilt of the surface, described by the azimuthal (`phi`) and elevation (`theta`) angles.
    
    Parameters
    ----------
    exx : array
       Uniaxial strain array in the x-direction
    eyy : array
       Uniaxial strain array in the y-direction
    exy : array
       Shear strain array
    phi : array
       Array of azimuthal angles for each position's local tilt
    theta : array
       Array of elevation angles for each position's local tilt
    
    Returns
    -------
    corrected_exx : array
       Corrected uniaxial strain array in the x-direction
    corrected_eyy : array
       Corrected uniaxial strain array in the y-direction
    corrected_exy : array
       Corrected shear strain array
    
    Examples
    --------
    Correct strain arrays with given tilt angles:
    >>> corrected_exx, corrected_eyy, corrected_exy = correct_strain(exx, eyy, exy, phi, theta)
    Corrected arrays aligned to the tilt angles
    
    Notes
    -----
    This function applies Mohr's circle transformations to align with `phi` 
    and then corrects for the tilt in `theta`.
    """
                    
    # Apply Mohr's circle transformations
    e_parallel =       (exx + eyy)/2 + (exx - eyy)/2*np.cos(2*phi) + exy*np.sin(2*phi)
    e_perpendicular =  (exx + eyy)/2 - (exx - eyy)/2*np.cos(2*phi) - exy*np.sin(2*phi)
    e_shear =         -(exx - eyy)/2*np.sin(2*phi) + exy*np.cos(2*phi)
    
    # Apply strain correction using physical tilt information
    e_parallel = (e_parallel + 1)/np.cos(theta) - 1
    
    # Return to original orientation
    exx_corr =  (e_parallel + e_perpendicular)/2 + (e_parallel - e_perpendicular)/2*np.cos(-2*phi) + e_shear*np.sin(-2*phi)
    eyy_corr =  (e_parallel + e_perpendicular)/2 - (e_parallel - e_perpendicular)/2*np.cos(-2*phi) - e_shear*np.sin(-2*phi)
    exy_corr =  -(e_parallel - e_perpendicular)/2*np.sin(-2*phi) + e_shear*np.cos(-2*phi)

    return exx_corr, eyy_corr, exy_corr


def rotate_strain(exx, eyy, exy, alpha):
    """

    Parameters
    ----------
    exx : array
       Uniaxial strain array in the x-direction
    eyy : array
       Uniaxial strain array in the y-direction
    exy : array
       Shear strain array
    alpha : float
       Angle (radians)
    
    Returns
    -------
    e_parallel : array
       uniaxial strain array in the alpha-direction
    e_perpendicular : array
       uniaxial strain array in the direction perpendicular to alpha
    e_shear : array
       shear strain array
    
    Examples
    --------
    Correct strain arrays with given tilt angles:
    >>> corrected_exx, corrected_eyy, corrected_exy = correct_strain(exx, eyy, exy, phi, theta)
    Corrected arrays aligned to the tilt angles
    
    Notes
    -----
    This function applies Mohr's circle transformations to align with `alpha` 
    and then corrects for the tilt in `theta`.
    """
                    
    # Apply Mohr's circle transformations
    e_parallel =       (exx + eyy)/2 + (exx - eyy)/2*np.cos(2*alpha) + exy*np.sin(2*alpha)
    e_perpendicular =  (exx + eyy)/2 - (exx - eyy)/2*np.cos(2*alpha) - exy*np.sin(2*alpha)
    e_shear =         -(exx - eyy)/2*np.sin(2*alpha) + exy*np.cos(2*alpha)
    
    return e_parallel, e_perpendicular, e_shear       

def bin_array_with_padding(array, new_shape, padding=10):
    """
    Bin an array by averaging over the first two axes (ny, nx) 
    to resize it to the new shape (ny_new, nx_new), with white padding.
    
    Parameters:
        array (ndarray): Input array of shape (ny, nx, ky, kx).
        new_shape (tuple): Desired shape for the first two axes (ny_new, nx_new).
        padding (int): Number of pixels for the white padding between images.
        
    Returns:
        visualization_grid (ndarray): 2D array representing the padded grid visualization.
    """
    ny, nx, ky, kx = array.shape
    ny_new, nx_new = new_shape

    # Compute binning factors
    bin_size_y = ny / ny_new
    bin_size_x = nx / nx_new

    # Initialize the binned array
    binned_array = np.zeros((ny_new, nx_new, ky, kx))

    for i in range(ny_new):
        for j in range(nx_new):
            # Determine the slice indices for the bin
            y_start = int(i * bin_size_y)
            y_end = int((i + 1) * bin_size_y)
            x_start = int(j * bin_size_x)
            x_end = int((j + 1) * bin_size_x)

            # Take the average over the selected slice
            binned_array[i, j] = array[y_start:y_end, x_start:x_end].mean(axis=(0, 1))

    # Pad each image with white space
    padded_images = np.array(
        [
            [
                np.pad(
                    binned_array[i, j], 
                    pad_width=((padding, padding), (padding, padding)), 
                    mode="constant", 
                    constant_values=0
                )
                for j in range(nx_new)
            ]
            for i in range(ny_new)
        ]
    )

    # Combine the padded images into a grid
    visualization_grid = np.block([[padded_images[i, j] for j in range(nx_new)] for i in range(ny_new)])

    return visualization_grid


def rolling_ball_background(image, radius, smooth=True, smooth_sigma_frac=0.25):
    """
    Estimate a smooth 2D background using a rolling-ball (sphere) algorithm.

    Parameters
    ----------
    image : (H, W) array_like
        Input 2D image (e.g., diffraction pattern). Casts to float.
    radius : float
        Ball radius in pixels. Sets the length scale of the background.
    smooth : bool, optional
        If True, apply a small Gaussian blur to the background at the end.
    smooth_sigma_frac : float, optional
        Fraction of `radius` used as Gaussian sigma when `smooth=True`.

    Returns
    -------
    background : (H, W) ndarray
        Estimated background image.
    """
    im = np.asarray(image, dtype=float)

    # Build a spherical structuring element (ball) in 2D
    r = int(np.ceil(radius))
    yy, xx = np.ogrid[-r:r+1, -r:r+1]
    dist2 = xx*xx + yy*yy
    mask = dist2 <= radius**2

    ball = np.zeros_like(dist2, dtype=float)
    ball[mask] = np.sqrt(radius**2 - dist2[mask])
    # Top of the ball at 0, rest <= 0 (what grey_* expects)
    ball -= ball.max()

    # Morphological opening with a spherical structuring element
    eroded = grey_erosion(im, footprint=mask, structure=ball)
    background = grey_dilation(eroded, footprint=mask, structure=ball)

    if smooth and radius > 0:
        sigma = smooth_sigma_frac * radius
        background = gaussian_filter(background, sigma=sigma)

    return background

def split_disconnected_clusters(cluster_map,
                                connectivity: int = 2,
                                background: int = -1):
    """
    Split disconnected "islands" within each cluster label into separate clusters.

    Parameters
    ----------
    cluster_map : (H, W) ndarray of int
        2D map of cluster labels. Pixels with the same integer label belong
        to the same cluster (before splitting).
    connectivity : {1, 2}, optional
        Connectivity for defining local adjacency:
        - 1 → 4-connected (up, down, left, right)
        - 2 → 8-connected (also includes diagonals)
    background : int, optional
        Label to treat as background (left unchanged and not split).

    Returns
    -------
    new_map : (H, W) ndarray of int
        Relabeled map where every spatially connected component that was part
        of a given label gets its own unique new label. New labels are
        consecutive integers starting from 0 (excluding background).
    mapping : dict
        Dictionary describing how old labels were split:
        keys:   (old_label, component_index) where component_index ∈ {1..n_islands}
        values: new_label (int) in `new_map`.

        Example:
            mapping[(3, 1)] = 0   # first island of old label 3 → new label 0
            mapping[(3, 2)] = 1   # second island of old label 3 → new label 1

    Notes
    -----
    - Two regions with the same original label but not touching (given the
      specified connectivity) will become distinct clusters in `new_map`.
    - The background label is preserved as-is wherever it appears.
    """

    cluster_map = np.asarray(cluster_map)
    if cluster_map.ndim != 2:
        raise ValueError("cluster_map must be a 2D array.")

    H, W = cluster_map.shape
    new_map = np.full((H, W), background, dtype=int)

    labels = np.unique(cluster_map)
    struct = ndimage.generate_binary_structure(2, connectivity)

    next_label = 0
    mapping = {}

    for lab in labels:
        if lab == background:
            # copy background pixels directly
            new_map[cluster_map == lab] = background
            continue

        mask = (cluster_map == lab)
        if not mask.any():
            continue

        # Label connected components within this mask
        comp_map, n_comp = ndimage.label(mask, structure=struct)

        for comp_id in range(1, n_comp + 1):
            comp_mask = (comp_map == comp_id)
            new_map[comp_mask] = next_label
            mapping[(lab, comp_id)] = next_label
            next_label += 1

    return new_map, mapping

def combine_strain_maps(strain_maps: np.ndarray,
                        all_intensities: np.ndarray,
                        peaks: np.ndarray,
                        n_fold: int = 6,
                        intensity_power: float = 1.0,
                        intensity_percentile: float | None = None,
                        min_total_intensity_frac: float = 0.0,
                        eps: float = 1e-12) -> np.ndarray:
    """
    Combine per-order strain maps into a final 4-component strain field using
    "smart" intensity weighting.

    Parameters
    ----------
    strain_maps : ndarray, shape (num_orders, 4, Ny, Nx)
        Strain/rotation maps per order (group of n_fold peaks).
        `strain_maps[o, s, y, x]` is the s-th strain component for order o
        at pixel (y, x). s = 0,1,2,3 → e_xx, e_yy, e_xy, rot (or similar).
    all_intensities : ndarray, shape (Ny, Nx, n_peaks)
        Bragg peak intensities for each peak at each pixel.
    peaks : ndarray, shape (n_peaks, 2)
        Peak coordinates (not used directly, only n_peaks is checked).
        Assumed grouped in contiguous blocks of size n_fold:
        [0..n_fold-1], [n_fold..2*n_fold-1], ...
    n_fold : int, optional
        Number of peaks per order (e.g. 6 for hexagonal, 4 for square).
    intensity_power : float, optional
        Exponent applied to intensities before weighting:
          - 1.0  → linear weighting by intensity
          - 0.5  → sub-linear (softens dominance of very bright peaks)
          - 2.0  → super-linear (emphasizes very bright peaks)
        Effective intensity is I_eff = I ** intensity_power.
    intensity_percentile : float in [0, 100] or None, optional
        If not None, intensities are clipped at this percentile of I_eff
        (over all peaks/pixels) before weighting. This prevents a few
        extreme pixels from dominating:
          vmax = percentile(|I_eff|, intensity_percentile)
          I_eff = clip(I_eff, 0, vmax)
    min_total_intensity_frac : float in [0, 1], optional
        Threshold for masking low-intensity pixels in the final map.
        Let T(x,y) = sum over all peaks of I_eff(x,y,peak). We compute
        T_max = T.max() and treat pixels with
            T(x,y) < min_total_intensity_frac * T_max
        as unreliable (weights too small). For those pixels, output is set
        to zero.
        Set = 0.0 to disable masking.
    eps : float, optional
        Small constant to avoid divide-by-zero.

    Returns
    -------
    final_strain_maps : ndarray, shape (4, Ny, Nx)
        Combined strain/rotation maps, intensity-weighted in a "smart" way.

    Notes
    -----
    The combination is:

        For each order o:
            group_weight_o(x,y) = sum_{k in group(o)} I_eff_k(x,y)

        Numerator_s(x,y) = sum_o [ strain_maps[o, s, x, y] * group_weight_o(x,y) ]
        Denominator(x,y) = sum_o group_weight_o(x,y)

        final_strain_maps[s, x, y] = Numerator_s(x,y) / Denominator(x,y)

    where I_eff_k is the possibly exponentiated and clipped intensity.
    """
    # ----------------- basic sanity checks ----------------- #
    Ny, Nx, n_peaks = all_intensities.shape
    num_orders = peaks.shape[0] // n_fold

    assert strain_maps.shape[0] == num_orders, (
        f"strain_maps.shape[0]={strain_maps.shape[0]} does not match "
        f"num_orders={num_orders} inferred from peaks and n_fold."
    )
    assert all_intensities.shape[2] == peaks.shape[0], (
        "Last dimension of all_intensities must match number of peaks."
    )

    # ----------------- build effective intensities ----------------- #
    I_eff = all_intensities.astype(float)

    # exponent on intensity
    if intensity_power != 1.0:
        I_eff = np.power(I_eff, intensity_power)

    # optional global clipping (percentile)
    if intensity_percentile is not None:
        vals = I_eff.ravel()
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            vmax = np.percentile(vals, intensity_percentile)
            if vmax > 0:
                I_eff = np.clip(I_eff, 0.0, vmax)

    # ----------------- group weights per order ----------------- #
    # group_weight[o, y, x] = sum_{k in group o} I_eff[y, x, k]
    group_weights = np.zeros((num_orders, Ny, Nx), dtype=float)

    for o in range(num_orders):
        sl = slice(o * n_fold, (o + 1) * n_fold)
        group_weights[o] = np.sum(I_eff[:, :, sl], axis=2)

    # Denominator: sum over all groups (equiv. sum over all peaks)
    denominator = np.sum(group_weights, axis=0)  # (Ny, Nx)

    # ----------------- build numerator ----------------- #
    final_strain_maps = np.zeros((4, Ny, Nx), dtype=float)
    numerator = np.zeros_like(final_strain_maps)

    for o in range(num_orders):
        gw = group_weights[o]  # (Ny, Nx)
        for s in range(4):
            numerator[s] += strain_maps[o, s] * gw

    # ----------------- normalize, apply masking ----------------- #
    # global threshold for low-intensity pixels
    if min_total_intensity_frac > 0.0:
        T_max = np.nanmax(denominator) if np.isfinite(denominator).any() else 0.0
        thresh = min_total_intensity_frac * T_max
        valid_mask = denominator > max(thresh, eps)
    else:
        valid_mask = denominator > eps

    with np.errstate(divide='ignore', invalid='ignore'):
        final_strain_maps = np.divide(
            numerator,
            denominator[np.newaxis, :, :],
            out=np.zeros_like(numerator),
            where=valid_mask[np.newaxis, :, :]
        )

    return final_strain_maps


@lru_cache(maxsize=32)
def _spot_window(radius):
    """Cache only small immutable windows common to many scan positions."""
    half = int(np.ceil(radius * 2)) // 2
    mask = circular_mask(half, half, radius)
    axis = np.arange(len(mask), dtype=float)
    mask.setflags(write=False)
    axis.setflags(write=False)
    return half, mask, axis


def _spot_center_from_array(array, ky, kx, r, method='CoM', plotSpot=False):
    """Refine one peak in a local zero-padded window of a 2D array."""
    if method not in ('CoM', 'gaussian', 'elliptical_gaussian'):
        raise ValueError("method must be 'CoM', 'gaussian', or 'elliptical_gaussian'.")
    height, width = array.shape
    if not (0 <= ky < height and 0 <= kx < width):
        return np.nan, np.nan
    pad_width = int(np.ceil(r))
    ky_padded, kx_padded = ky + pad_width, kx + pad_width
    half, mask, axis = _spot_window(r) if r <= 64 else _spot_window.__wrapped__(r)

    ymin, ymax = int(ky_padded - half), int(ky_padded + half) + 1
    xmin, xmax = int(kx_padded - half), int(kx_padded + half) + 1
    py0, py1, _ = slice(ymin, ymax).indices(height + 2 * pad_width)
    px0, px1, _ = slice(xmin, xmax).indices(width + 2 * pad_width)
    sy0, sy1 = max(py0, pad_width), min(py1, pad_width + height)
    sx0, sx1 = max(px0, pad_width), min(px1, pad_width + width)

    if sy0 == py0 and sy1 == py1 and sx0 == px0 and sx1 == px1:
        spot_data = array[
            sy0 - pad_width:sy1 - pad_width,
            sx0 - pad_width:sx1 - pad_width,
        ]
    else:
        spot_data = np.zeros(
            (max(py1 - py0, 0), max(px1 - px0, 0)), dtype=array.dtype
        )
        if sy0 < sy1 and sx0 < sx1:
            spot_data[
                sy0 - py0:sy1 - py0, sx0 - px0:sx1 - px0
            ] = array[
                sy0 - pad_width:sy1 - pad_width,
                sx0 - pad_width:sx1 - pad_width,
            ]

    if spot_data.shape != mask.shape:
        side = min(*spot_data.shape, *mask.shape)
        spot_data, mask = spot_data[:side, :side], mask[:side, :side]
        axis = axis[:side]
    # Neither padding nor the zeroes outside the disk are evidence of a peak.
    visible = np.s_[sy0 - py0:sy1 - py0, sx0 - px0:sx1 - px0]
    samples = spot_data[visible][mask[visible]]
    if not samples.size or not np.isfinite(samples).all() or samples.max() == samples.min():
        return np.nan, np.nan
    masked_spot_data = np.where(mask, spot_data, 0)

    if method == 'CoM':
        mass = masked_spot_data.sum()
        if mass == 0:
            return np.nan, np.nan
        com_y = (masked_spot_data * axis[:, None]).sum() / mass
        com_x = (masked_spot_data * axis).sum() / mass
    elif method == 'gaussian':
        com_y, com_x = fit_gaussian_2d(masked_spot_data)
    else:
        com_y, com_x = fit_elliptical_gaussian_2d(masked_spot_data)

    if plotSpot:
        base_cmap = plt.cm.turbo
        custom_cmap = ListedColormap(np.concatenate((
            [np.array([1, 1, 1, 1])],
            base_cmap(np.linspace(0, 1, 2**12))[1:],
        ), axis=0))
        plt.imshow(masked_spot_data, cmap=custom_cmap)
        plt.colorbar()
        plt.scatter(com_x, com_y, color='yellow', s=50, label='Refined center')
        plt.show()

    return com_y + ymin - pad_width, com_x + xmin - pad_width


def _refine_centers(array, r, ref_coords, method, *, real_mask=None, progress=False, show=False,
                    return_details=False, min_snr=None, max_shift=None, noise_sigma=None,
                    iterations=1, template=None, min_fit_score=None, min_support=None,
                    overlap='independent', max_group_size=4, disk_radius=None, **geometry):
    """Keep the original coordinates-only path free of diagnostic allocations."""
    if not isinstance(return_details, (bool, np.bool_)):
        raise TypeError('return_details must be boolean.')
    if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
        raise ValueError('iterations must be a positive integer.')
    original = (isinstance(method, str) and method in ('CoM', 'gaussian', 'elliptical_gaussian')
                and isinstance(overlap, str) and overlap == 'independent'
                and isinstance(max_group_size, Integral) and max_group_size == 4
                and not isinstance(ref_coords, (PeakScanResult, PeakDetectionResult))
                and not return_details and iterations == 1 and template is None and disk_radius is None
                and min_fit_score is None
                and min_snr is None and max_shift is None and noise_sigma is None and min_support is None)
    if original:
        if array.ndim == 2:
            return _peak_centers_from_array(array, r, ref_coords, method=method, show=show)
        return _map_peak_tables(
            array, ref_coords, 'ref_coords',
            lambda pattern, coords: _peak_centers_from_array(pattern, r, coords, method=method),
            refine=True, real_mask=real_mask, progress=progress, description='Computing centers',
        )
    synthetic = None
    if isinstance(ref_coords, PeakDetectionResult):
        synthetic = ref_coords.synthetic_mask
        if array.ndim > 2:
            synthetic = np.broadcast_to(synthetic, (*array.shape[:-2], len(synthetic)))
        ref_coords = ref_coords.coords
    result = _measure_centers(
        array, r, ref_coords, method, legacy_center=_spot_center_from_array,
        return_details=return_details, iterations=iterations, template=template, min_snr=min_snr,
        max_shift=max_shift, noise_sigma=noise_sigma, real_mask=real_mask, progress=progress,
        synthetic_mask=synthetic, min_fit_score=min_fit_score, min_support=min_support,
        overlap=overlap, max_group_size=max_group_size, disk_radius=disk_radius, **geometry,
    )
    if show:
        coords = result.centers if return_details else result
        _, ax = plt.subplots()
        ax.imshow(array, cmap='gray')
        ax.scatter(coords[:, 1], coords[:, 0], facecolors='none', edgecolors='tab:orange')
        ax.set(xlabel='Kx (pixels)', ylabel='Ky (pixels)', title='Refined centers')
        plt.show()
    return result


def _peak_centers_from_array(array, r, ref_coords, method='CoM', show=False):
    """Refine all reference peaks in one 2D diffraction pattern."""
    ref_coords = _peak_pixels(ref_coords)
    num_peaks = len(ref_coords)
    radii = _peak_radii(r, num_peaks)
    centers = np.full((num_peaks, 2), np.nan)
    for j in np.flatnonzero(np.isfinite(ref_coords).all(axis=1)):
        centers[j] = _spot_center_from_array(
            array, ref_coords[j, 0], ref_coords[j, 1],
            radii[j] + 1e-10, method, show,
        )
    return centers


def _peak_intensities_from_array(array, r, centers, return_pixel_counts=False):
    """Integrate local circular windows, optionally counting included pixels."""
    centers = _peak_pixels(centers)
    num_peaks = len(centers)
    radii = _peak_radii(r, num_peaks)
    ints = np.zeros(num_peaks)
    pixel_counts = np.zeros(num_peaks, dtype=int) if return_pixel_counts else None
    for int_idx, radius in enumerate(radii):
        cy, cx = centers[int_idx]
        if not (np.isfinite(cy) and np.isfinite(cx)):
            ints[int_idx] = np.nan
            continue
        y0 = max(0, min(array.shape[0], round(cy - (radius + 0.5))))
        y1 = max(0, min(array.shape[0], max(
            round(cy + (radius + 0.5)), int(np.floor(cy + radius + 1e-10)) + 1,
        )))
        x0 = max(0, min(array.shape[1], round(cx - (radius + 0.5))))
        x1 = max(0, min(array.shape[1], max(
            round(cx + (radius + 0.5)), int(np.floor(cx + radius + 1e-10)) + 1,
        )))
        if y0 >= y1 or x0 >= x1:
            continue

        yy = np.arange(y0, y1)[:, None]
        xx = np.arange(x0, x1)
        local_mask = (yy - cy)**2 + (xx - cx)**2 <= (radius + 1e-10)**2
        ints[int_idx] = np.sum(array[y0:y1, x0:x1] * local_mask)
        if return_pixel_counts:
            pixel_counts[int_idx] = np.count_nonzero(local_mask)
    return (ints, pixel_counts) if return_pixel_counts else ints

#%% Strain maps and their scan calibration

@dataclass(slots=True, repr=False, eq=False)
class StrainResult:
    """Strain maps and fit quality from :meth:`HyperData.get_strains`.

    ``exx``, ``eyy``, and ``exy`` are dimensionless; ``erot`` is in radians.
    ``fit_rmse`` is the final peak-position residual in the coordinate units
    supplied to ``get_strains``. ``relative_fit_rmse`` divides it by the RMS
    reference-peak distance from ``peak_origin`` and is dimensionless. A low
    residual with only a few matched peaks does not establish a reliable fit;
    inspect ``match_counts`` and ``valid_mask`` too.

    The maps use the source scan calibration only when their shape matches the
    source 4D scan. ``as_real_space`` is available for 2D maps. The result can
    also be indexed or unpacked like the historical four-array return; when
    ``return_transform=True``, the diagnostics dictionary is item five.

    ``output_frame='reciprocal'`` reports detector directions. Its default
    ``basis_angle_deg=0`` assigns ``exx`` to Kx and ``eyy`` to Ky. Pixel
    rows point down, calibrated Ky points up. Both give the same physical
    shear and counterclockwise rotation. The manual angle changes this
    reporting basis without moving scan pixels.

    ``output_frame='real'`` uses the stored R/Q orientation to report a
    Cartesian real-space tensor (x right, y up). The strain tensor is
    ``I - U``, with ``U`` the polar stretch in that frame; ``erot`` is positive
    counterclockwise. ``rq_calibration`` records the immutable calibration
    used, and ``output_basis_matrix`` maps centered input ``(Ky, Kx)`` vectors
    to detector (down, right) or real (right, up) coordinates, without
    changing their length units. ``basis_angle_deg`` is the manual angle only
    and is zero for real-frame output. Scan layout and fit errors are retained.

    ``matched_fraction`` is retained pairs divided by finite reference rows
    before matching or intensity filtering. ``angular_coverage`` is one minus
    the largest angular gap divided by a full turn. ``directional_balance``
    is one minus the length of the mean doubled-angle unit vector. Opposite
    spots count as the same axis for balance. Both metrics use contributing
    noncentral reference directions, each once per retained spot, on [0, 1].
    Neither is a confidence probability.

    With ``uncertainty='jackknife'``, the four ``*_se`` maps estimate
    sensitivity to individual peak pairs (rotation in radians). A failed
    deletion leaves NaN; inspect ``uncertainty_status``. ``max_strain_change``
    is the largest absolute change in exx, eyy or exy on deleting one pair.
    With ``uncertainty='monte_carlo'``, the same SE fields give the sample
    standard deviations from conditional coordinate refits. The resolved
    ``reference_noise``, ``n_samples`` and reproducible seed ``random_state``
    describe the simulation. Optional ``bootstrap_groups`` retains the
    reference scan's group labels. Optional ``samples`` has leading draw axis and
    final columns (exx, eyy, exy, erot), with rotations unwrapped about the
    fitted angle. A structured ``reference`` is retained when supplied.
    No estimates include calibration error, a systematically strained
    reference, or uncertainty about assignments.

    With ``outlier_method='predictive'``, ``max_prediction_error`` is the
    largest leave-one-out position error among retained pairs in peak units.
    ``max_prediction_score`` is the corresponding maximum after adjusting
    each error for reference geometry. The latter is used for rejection.
    Missing predictions give NaN, never a perfect score. Inspect
    ``prediction_status`` for stopping reasons, including unresolved errors.
    """

    exx: np.ndarray
    eyy: np.ndarray
    exy: np.ndarray
    erot: np.ndarray
    fit_rmse: np.ndarray
    relative_fit_rmse: np.ndarray
    match_counts: np.ndarray
    initial_match_counts: np.ndarray
    outlier_counts: np.ndarray
    peak_origin: tuple[float, float]
    peak_origin_source: str
    basis_angle_deg: float
    ewpc: bool
    peak_units: str = 'pixels'
    real_units: str | None = None
    real_conv_factor: float | tuple[float, float] | None = None
    real_origin: tuple[float, float] = (0.0, 0.0)
    diagnostics: dict | None = None
    output_frame: str = 'reciprocal'
    rq_calibration: RQCalibration | None = None
    output_basis_matrix: np.ndarray | None = None
    fit_status: np.ndarray | None = None
    condition_numbers: np.ndarray | None = None
    matching_steps: np.ndarray | None = None
    reference_counts: np.ndarray | None = None
    matched_fraction: np.ndarray | None = None
    angular_coverage: np.ndarray | None = None
    directional_balance: np.ndarray | None = None
    exx_se: np.ndarray | None = None
    eyy_se: np.ndarray | None = None
    exy_se: np.ndarray | None = None
    erot_se: np.ndarray | None = None
    max_strain_change: np.ndarray | None = None
    uncertainty_status: np.ndarray | None = None
    max_prediction_error: np.ndarray | None = None
    max_prediction_score: np.ndarray | None = None
    prediction_status: np.ndarray | None = None
    reference: StrainReference | None = None
    uncertainty: str | None = None
    reference_noise: str | None = None
    n_samples: int | None = None
    random_state: int | None = None
    samples: np.ndarray | None = None
    bootstrap_groups: np.ndarray | None = None

    @property
    def valid_mask(self):
        """Locations with a successful, finite strain fit."""
        return (
            (self.match_counts > 0)
            & np.isfinite(self.exx)
            & np.isfinite(self.eyy)
            & np.isfinite(self.exy)
            & np.isfinite(self.erot)
        )

    def quality_mask(self, *, min_matches=None, max_relative_rmse=None, min_matched_fraction=None,
                     min_angular_coverage=None, min_directional_balance=None, max_condition_number=None,
                     max_strain_change=None, max_strain_se=None, max_rotation_se=None,
                     max_prediction_error=None, max_prediction_score=None):
        """Select finite fits using explicit, inclusive thresholds, without changing maps.

        By default this is ``valid_mask``. All supplied criteria must hold
        and their measurements must be finite. Fraction, coverage and balance
        use [0, 1]; RMSE is relative to RMS reference radius. The three
        uncertainty criteria require SE maps; max_strain_change specifically
        requires ``uncertainty='jackknife'``. Strain
        limits are fractions (0.01 is 1%); rotation limits are radians.
        ``max_strain_se`` applies to the largest of the three strain standard
        errors. A small residual alone does not rule out poor peak geometry.
        ``max_prediction_error`` and ``max_prediction_score`` require
        ``outlier_method='predictive'``, using raw and leverage-adjusted
        errors respectively, both in peak units, not fractional strain.
        """
        keep = self.valid_mask
        if min_matches is not None:
            if (isinstance(min_matches, (bool, np.bool_)) or not isinstance(min_matches, Integral)
                    or min_matches < 0):
                raise ValueError('min_matches must be a nonnegative integer.')
            keep &= self.match_counts >= min_matches
        criteria = (
            ('max_relative_rmse', max_relative_rmse, ('relative_fit_rmse',)),
            ('min_matched_fraction', min_matched_fraction, ('matched_fraction',)),
            ('min_angular_coverage', min_angular_coverage, ('angular_coverage',)),
            ('min_directional_balance', min_directional_balance, ('directional_balance',)),
            ('max_condition_number', max_condition_number, ('condition_numbers',)),
            ('max_strain_change', max_strain_change, ('max_strain_change',)),
            ('max_strain_se', max_strain_se, ('exx_se', 'eyy_se', 'exy_se')),
            ('max_rotation_se', max_rotation_se, ('erot_se',)),
            ('max_prediction_error', max_prediction_error, ('max_prediction_error',)),
            ('max_prediction_score', max_prediction_score, ('max_prediction_score',)),
        )
        for name, bound, fields in criteria:
            if bound is None:
                continue
            lower = name.startswith('min_')
            if (isinstance(bound, (bool, np.bool_)) or not isinstance(bound, Real)
                    or not np.isfinite(bound) or bound < 0 or (lower and bound > 1)):
                limit = 'in [0, 1]' if lower else 'nonnegative'
                raise ValueError(f'{name} must be finite and {limit}.')
            for field in fields:
                values = getattr(self, field)
                if values is None:
                    hint = " Request uncertainty='jackknife' in get_strains." if field == 'max_strain_change' else ''
                    if field.endswith('_se'):
                        hint = " Request uncertainty='jackknife' or 'monte_carlo' in get_strains."
                    if field in ('max_prediction_error', 'max_prediction_score'):
                        hint = " Request outlier_method='predictive' in get_strains."
                    raise ValueError(f'{field} was not computed.{hint}')
                keep &= np.isfinite(values) & (values >= bound if lower else values <= bound)
        return keep

    def as_real_space(self, component='exx'):
        """Return a 2D map with the source scan-axis calibration.

        ``component`` may be a strain component, ``fit_rmse``,
        ``relative_fit_rmse``, a peak-count map, or ``valid_mask``.
        This changes neither the scan layout nor the strain tensor basis.
        """
        label = 'Jackknife' if self.uncertainty != 'monte_carlo' else 'Monte Carlo'
        quantities = {
            'exx': ('Strain exx', None),
            'eyy': ('Strain eyy', None),
            'exy': ('Strain exy', None),
            'erot': ('Rotation', 'rad'),
            'fit_rmse': ('Peak-fit RMSE', self.peak_units),
            'relative_fit_rmse': ('Relative peak-fit RMSE', None),
            'match_counts': ('Matched peaks', 'peaks'),
            'initial_match_counts': ('Initially matched peaks', 'peaks'),
            'outlier_counts': ('Rejected peaks', 'peaks'),
            'valid_mask': ('Valid strain fits', None),
            'condition_numbers': ('Fit condition number', None),
            'matching_steps': ('Matching iterations', 'passes'),
            'reference_counts': ('Finite reference peaks', 'peaks'),
            'matched_fraction': ('Retained reference fraction', None),
            'angular_coverage': ('Angular coverage', None),
            'directional_balance': ('Directional balance', None),
            'exx_se': (f'{label} SE: exx', None),
            'eyy_se': (f'{label} SE: eyy', None),
            'exy_se': (f'{label} SE: exy', None),
            'erot_se': (f'{label} SE: rotation', 'rad'),
            'max_strain_change': ('Largest single-pair strain change', None),
            'max_prediction_error': ('Largest held-out peak error', self.peak_units),
            'max_prediction_score': ('Largest adjusted peak error', self.peak_units),
        }
        if component not in quantities:
            raise ValueError(
                f"Unknown strain component {component!r}; choose from "
                f"{', '.join(quantities)}."
            )
        values = getattr(self, component)
        if values is None:
            raise ValueError(f'{component} was not recorded for this result.')
        if values.ndim != 2:
            raise ValueError(
                'as_real_space requires a 2D scan map; this result is a 1D stack.'
            )
        quantity, value_units = quantities[component]
        return RealSpace(
            values,
            units=self.real_units,
            conv_factor=self.real_conv_factor,
            origin=self.real_origin,
            quantity=quantity,
            value_units=value_units,
        )

    def confidence_interval(self, component='exx', confidence_level=.95):
        """Return pointwise normal-approximation (lower, upper) arrays.

        Intervals use the fitted component plus/minus a normal quantile
        times its conditional standard error; failed estimates give NaN.
        Rotation bounds use the local, unwrapped branch in radians. These
        are not simultaneous confidence bands, an assignment test or a
        guarantee of absolute strain accuracy.
        """
        return _confidence_interval(self, component, confidence_level)

    def show(self, component='exx', *, uncertainty=False, confidence_level=.95,
             cmap='RdBu', vmin=None, vmax=None, axis_units='auto', mask=None,
             figsize=None, show=True):
        """Plot one fitted component or show it beside SE and interval sign.

        Components are exx, eyy, exy (fractions) or erot (radians). Limits
        apply to the component only, symmetric by default. With uncertainty
        enabled, the third panel distinguishes intervals strictly above or
        below zero from those containing zero. Missing or zero SE is not
        evidence of nonzero strain. The mask is display-only. For other
        styling options on 2D scans, use as_real_space(component).show().
        Returns (figure, axis) or (figure, axes) for the three-panel view.
        """
        from fourdenoise_diagnostics import _plot_strain_component
        return _plot_strain_component(self, component, uncertainty, confidence_level,
                                      cmap, vmin, vmax, axis_units, mask, figsize, show)

    def plot_diagnostics(self, *, axis_units='auto', figsize=(13, 7), show=True):
        """Plot fit quality, retained/rejected counts, conditioning and status.

        Returns ``(fig, axes)``. A 2D scan uses scan calibration when
        available; a stack uses pattern indices. ``axis_units`` accepts
        'auto', 'pixels' or 'calibrated'. Residuals are always in the input
        peak units and are not a measure of orientation confidence. A low
        error with few pairs or a large condition number needs inspection.
        No per-peak diagnostics are required.
        """
        return _plot_strain_diagnostics(self, axis_units=axis_units, figsize=figsize, show=show)

    def plot_reliability(self, *, axis_units='auto', figsize=(13, 7.5), show=True):
        """Show pair coverage, directional support, errors and peak sensitivity.

        Without uncertainty estimates, show pair counts and conditioning in
        the last two panels instead. The original arrays are not filtered.
        Returns (fig, axes) for a scan or a pattern stack.
        """
        from fourdenoise_diagnostics import _plot_strain_reliability

        return _plot_strain_reliability(self, axis_units=axis_units, figsize=figsize, show=show)

    def plot_matches(self, index, *, show_unmatched=True, show_residuals=True,
                     show_influence=False, show_prediction=False, figsize=(8, 6), ax=None, show=True):
        """Overlay a selected fit, returning ``(fig, ax)`` with equal aspect.

        Requires ``get_strains(..., return_transform=True)``. Pass ``(Ry, Rx)``
        for a scan or one integer for a stack. Blue circles show measured
        peaks; orange crosses show fitted reference positions. Red symbols
        mark rejected pairs. Hide non-candidates, ambiguous or intensity-
        filtered peaks with ``show_unmatched=False``. Segment lengths show
        the actual residuals unless ``show_residuals=False``. Detector
        pixel rows increase downwards; calibrated Ky increases upwards.
        R/Q changes the strain reporting frame, not the peak coordinates.

        With ``uncertainty='jackknife'``, ``show_influence=True`` rings
        the measured spot whose removal most changes a strain component.
        The legend gives zero-based measured and reference indices, and
        the signed change (refit minus full fit) in dimensionless strain.
        This identifies a sensitive pair, not necessarily an incorrect one.

        With ``outlier_method='predictive'``, ``show_prediction=True``
        marks the largest initial adjusted error, including peaks later
        rejected. This marks a different quantity from jackknife influence.
        """
        return _plot_strain_matches(
            self, index, show_unmatched=show_unmatched, show_residuals=show_residuals,
            show_influence=show_influence, show_prediction=show_prediction,
            figsize=figsize, ax=ax, show=show,
        )

    def _tuple_values(self):
        maps = (self.exx, self.eyy, self.exy, self.erot)
        return maps if self.diagnostics is None else maps + (self.diagnostics,)

    def __iter__(self):
        return iter(self._tuple_values())

    def __len__(self):
        return 4 if self.diagnostics is None else 5

    def __getitem__(self, index):
        return self._tuple_values()[index]

    def __repr__(self):
        return (
            f'StrainResult(shape={self.exx.shape}, '
            f'output_frame={self.output_frame!r}, '
            f'real_units={self.real_units!r}, '
            f'diagnostics={self.diagnostics is not None})'
        )


@dataclass(slots=True, repr=False, eq=False)
class BraggnessResult:
    """Concentrated sharp diffraction contrast from :meth:`HyperData.get_braggness`.

    Attributes
    ----------
    score : numpy.ndarray
        Dimensionless float32 scores with the source ``scan_shape``: scalar
        shape ``()`` for one pattern, ``(N,)`` for a stack, or ``(Ry, Rx)``
        for a 4D scan. Skipped or invalid patterns contain NaN.
    valid_mask : numpy.ndarray
        Boolean array of the same shape; True means successfully evaluated.
        Geometric segmentation/refinement must retain this exclusion, e.g.
        ``refined_mask &= result.valid_mask``.
    metadata : dict
        Small JSON-serializable calculation settings and evaluation counts.
        Contains no diffraction arrays or per-pattern intermediates.
    real_units, real_conv_factor, real_origin
        Source scan calibration used by :meth:`as_real_space`.

    The score is not a phase label, crystalline volume fraction, or orientation
    confidence. Noise, intensity, detector geometry, and parameters affect it.
    """

    score: np.ndarray
    valid_mask: np.ndarray
    metadata: dict
    real_units: str | None = None
    real_conv_factor: float | tuple[float, float] | None = None
    real_origin: tuple[float, float] = (0.0, 0.0)

    def as_real_space(self):
        """Return a 2D score map retaining source scan units, spacing, and origin.

        Raises ValueError for a single pattern or 1D stack, whose 2D scan
        layout cannot be inferred. No scan or detector axes are transposed.
        """
        if self.score.ndim != 2:
            raise ValueError('as_real_space requires a 2D scan map from 4D data.')
        return RealSpace(
            self.score, units=self.real_units, conv_factor=self.real_conv_factor,
            origin=self.real_origin, quantity='Braggness', value_units=None,
        )

    def __repr__(self):
        return f'BraggnessResult(shape={self.score.shape}, real_units={self.real_units!r})'


#%% The main 4D-STEM object

class HyperData:
    """Hold diffraction data and its real- and reciprocal-space calibration.

    The final two axes are diffraction coordinates ``(Ky, Kx)``. A 4D array
    has scan axes ``(Ry, Rx, Ky, Kx)``; a 3D array is a stack of patterns
    ``(N, Ky, Kx)`` whose original 2D scan layout is not assumed. A 2D array
    represents one image or pattern. Input may be an array or a supported
    data-file path. Methods provide loading,
    visualization, preprocessing, denoising, peak analysis, and strain maps.

    See :meth:`__init__` for file-format, calibration, and metadata options.
    """

    _braggness_result_type = BraggnessResult

    def __init__(self, data,
                 real_units: str = None,
                 real_conv_factor: float | tuple[float, float] = None,
                 reciprocal_units: str = None,
                 reciprocal_conv_factor: float = None,
                 polar_metadata: dict = None,
                 center_beam_metadata: dict = None,
                 hdf5_dataset=None,
                 flip_axis=None,
                 real_origin=None,
                 clip_on_load=False,
                 repair_nans=False,
                 raw_shape=None,
                 raw_dtype=np.float32,
                 raw_order='C',
                 raw_trim_meta=None,
                 raw_trim_dims=(128, 128),
                 mat_variable=None,
                 rq_calibration=None,
                 metadata_path='auto',
                 acquisition_metadata=None,
                 cepstral_metadata=None, axis_order=None):
        """Wrap an array or load a dataset with optional axis reversal.

        ``flip_axis`` accepts one axis or a sequence of axes to reverse. For
        4D data, axes ``(0, 1, 2, 3)`` mean ``(Ry, Rx, Ky, Kx)``. For 3D
        data, axes ``(0, 1, 2)`` mean ``(pattern, Ky, Kx)``. Negative axes
        follow NumPy conventions. Flipping a NumPy array creates a view.
        ``real_conv_factor`` may be scalar or ``(y, x)`` units per pixel.
        Negative steps indicate axes reversed relative to physical coordinates.
        ``real_origin`` is the calibrated coordinate of scan pixel ``(0, 0)``
        and defaults to ``(0, 0)``.
        ``scan_shape`` contains all leading (non-pattern) axes and
        ``pattern_shape`` contains the last two axes. ``real_shape`` is the
        2D scan grid only for 4D data; a 3D stack has ``scan_shape=(N,)``
        and ``real_shape=None`` because its scan geometry is unknown.
        For generic files, ``clip_on_load`` replaces values below 1 with 1 and
        ``repair_nans`` replaces NaN-containing patterns with neighbor averages.
        Both are opt-in; loading preserves the stored data by default.
        Tagged HDF5/py4DSTEM axes are reordered to ``(Ry, Rx, Ky, Kx)``
        when labels unambiguously identify them. Original labels, shape and
        the applied permutation are kept in ``acquisition_metadata``. For a
        native HDF5 or NumPy file, ``axis_order`` explicitly specifies source
        indices in analysis order. An identity permutation forces storage order.
        ``flip_axis`` applies after reordering. Multiple DataCubes require
        an explicit ``hdf5_dataset``.
        For ``.raw`` files, ``raw_shape`` specifies the full stored shape;
        ``raw_dtype`` and ``raw_order`` specify the binary layout. Explicit
        ``raw_shape`` disables EMPAD metadata-row trimming by default. Set
        ``raw_trim_meta=True`` and ``raw_trim_dims`` to request that crop.
        For MATLAB ``.mat`` files, ``mat_variable`` selects a named numeric
        array; it is required when the file has multiple suitable arrays.
        Assigning a new ``array`` later refreshes the shape, dtype, and
        denoising engine; shape-dependent metadata is cleared when necessary.
        ``rq_calibration`` is an optional :class:`RQCalibration` or saved
        calibration dictionary describing real-to-detector orientation.
        Saved files restore it automatically; axis flips update its frame.

        ``metadata_path='auto'`` discovers recognized EMPAD XML sidecars in
        the same directory as a raw file. The XML must name that raw file;
        multiple matches raise an error rather than choosing silently. Pass
        an explicit XML path to select a sidecar, or None to disable external
        discovery. Explicit paths are relative to the working directory.
        Imported scan dimensions must match the loaded array (or the pattern
        count for a 3D stack); sidecars do not change raw layout or trimming.
        Malformed sidecars warn and are skipped in auto mode; explicit ones
        raise errors. Auto discovery does not search for XML beside NumPy or
        generic HDF5 files. Saved HyperData files restore embedded metadata
        even with ``metadata_path=None`` and do not rediscover sidecars.

        ``acquisition_metadata`` optionally supplies a descriptive dictionary
        for an array or overrides saved/imported acquisition information.
        It cannot be combined with an explicit ``metadata_path``. The record
        is deep-copied and describes the original acquisition, not the current
        cropped/resized geometry. It never sets pixel calibration or
        ``rq_calibration``; explicit user calibrations remain authoritative.
        ``cepstral_metadata`` identifies EWPC/Fourier-conjugate pattern axes
        and their zero pixel. Saved files restore it; it is not diffraction
        calibration and is mutually exclusive with ``polar_metadata``.
        """
        loaded_metadata = {}
        calibration_override = any(v is not None for v in (
            real_units, real_conv_factor, real_origin, reciprocal_units, reciprocal_conv_factor,
            polar_metadata, center_beam_metadata, cepstral_metadata, rq_calibration,
        ))
        saved_file = False
        imported_acquisition = {}
        data_path = None
        if metadata_path is not None and not isinstance(metadata_path, (str, Path)):
            raise TypeError("metadata_path must be 'auto', a file path, or None.")
        if acquisition_metadata is not None:
            if not isinstance(acquisition_metadata, dict):
                raise TypeError('acquisition_metadata must be a dictionary or None.')
            if metadata_path not in ('auto', None):
                raise ValueError('Use acquisition_metadata or an explicit metadata_path, not both.')

        # Read dataset from file path if input object is string/path-like.
        if isinstance(data, (str, Path)):
            data_path = Path(data).expanduser()
            if mat_variable is not None and data_path.suffix.lower() != '.mat':
                raise ValueError("mat_variable applies only to .mat files.")
            if raw_shape is not None and data_path.suffix.lower() != '.raw':
                raise ValueError("raw_shape applies only to .raw files.")
            if _is_hyperdata_hdf5_file(data_path):
                saved_file = True
                if axis_order is not None:
                    raise ValueError('axis_order cannot override a saved HyperData coordinate system.')
                if hdf5_dataset is not None and str(hdf5_dataset).strip('/\\') != 'array':
                    raise ValueError("Saved HyperData files contain their data at '/array'.")
                data, loaded_metadata = _load_hyperdata_hdf5(data_path)
                if 'restore_geometry' in (loaded_metadata.get('unfold_metadata') or {}) and any(
                    value is not None for value in (
                        real_units, real_conv_factor, real_origin, reciprocal_units, reciprocal_conv_factor,
                        polar_metadata, center_beam_metadata, cepstral_metadata, rq_calibration, flip_axis,
                    )
                ):
                    raise ValueError('Use unfold(undo=True) before overriding saved geometry.')
                if reciprocal_units is not None or reciprocal_conv_factor is not None:
                    if any(loaded_metadata.get(k) is not None for k in ('polar_metadata', 'cepstral_metadata')):
                        raise ValueError('Reciprocal calibration overrides require Cartesian diffraction axes.')
                    reciprocal_units, reciprocal_conv_factor = self._validate_scale(
                        reciprocal_units, reciprocal_conv_factor, 'reciprocal',
                    )
                    if center_beam_metadata is None:
                        center_beam_metadata = _recalibrated_beam(
                            loaded_metadata.get('center_beam_metadata'), data.shape[-2:],
                            loaded_metadata.get('reciprocal_conv_factor'),
                            reciprocal_units, reciprocal_conv_factor,
                        )
            elif data_path.suffix.lower() == '.4denoise':
                if not data_path.exists():
                    raise FileNotFoundError(f"'{data_path}' does not exist.")
                raise ValueError(
                    f"'{data_path}' has a .4denoise extension but is not a "
                    "valid 4Denoise HyperData save file."
                )
            else:
                if acquisition_metadata is None:
                    imported_acquisition = _load_acquisition_metadata(data_path, metadata_path)
                if data_path.suffix.lower() in {'.h5', '.hdf5', '.hdf', '.emd'}:
                    data, loaded_metadata = _read_hdf5_file(
                        data_path, hdf5_dataset, return_metadata=True, axis_order=axis_order,
                    )
                    data = _prepare_loaded_array(data, data_path, clip_on_load, repair_nans)
                else:
                    data = read_4D(
                        str(data_path),
                        hdf5_dataset=hdf5_dataset,
                        mat_variable=mat_variable,
                        clip=clip_on_load,
                        repair_nans=repair_nans,
                        raw_shape=raw_shape,
                        raw_dtype=raw_dtype,
                        raw_order=raw_order,
                        trim_meta=raw_trim_meta,
                        trim_dims=raw_trim_dims, axis_order=axis_order,
                    )
                    if axis_order is not None:
                        order = _axis_permutation(data.ndim, axis_order)
                        loaded_metadata['acquisition_metadata'] = dict(
                            format='NumPy', source_shape=tuple(np.asarray(data.shape)[np.argsort(order)]),
                            axis_order=order, effective_axes=_axis_names(data.ndim),
                            axis_order_source='explicit',
                        )
        elif axis_order is not None:
            raise ValueError('axis_order applies only to native NumPy and HDF5 files.')
        elif mat_variable is not None:
            raise ValueError("mat_variable applies only to .mat files.")

        if not imported_acquisition and metadata_path not in ('auto', None):
            imported_acquisition = _load_acquisition_metadata(data_path, metadata_path)
        if imported_acquisition:
            _validate_acquisition_shape(imported_acquisition, data.shape)
        if acquisition_metadata is None:
            acquisition_metadata = loaded_metadata.get('acquisition_metadata')
            if imported_acquisition:
                if acquisition_metadata:
                    acquisition_metadata = dict(acquisition_metadata, sidecar=imported_acquisition)
                else:
                    acquisition_metadata = imported_acquisition

        if (
            real_units is None
            and real_conv_factor is None
            and loaded_metadata
        ):
            real_units = loaded_metadata.get('real_units')
            real_conv_factor = loaded_metadata.get('real_conv_factor')
        if (
            reciprocal_units is None
            and reciprocal_conv_factor is None
            and loaded_metadata
        ):
            reciprocal_units = loaded_metadata.get('reciprocal_units')
            reciprocal_conv_factor = loaded_metadata.get('reciprocal_conv_factor')
        if polar_metadata is None and loaded_metadata:
            polar_metadata = loaded_metadata.get('polar_metadata')
        if cepstral_metadata is None and loaded_metadata:
            cepstral_metadata = loaded_metadata.get('cepstral_metadata')
        if cepstral_metadata is not None and polar_metadata is not None:
            raise ValueError('Cepstral and polar coordinate metadata cannot be combined.')
        if center_beam_metadata is None and loaded_metadata:
            center_beam_metadata = loaded_metadata.get('center_beam_metadata')
        if real_origin is None:
            real_origin = _recalibrated_origin(
                loaded_metadata.get('real_origin', (0.0, 0.0)), loaded_metadata.get('real_units'),
                real_units.strip() if isinstance(real_units, str) else None,
            )
        if rq_calibration is None:
            rq_calibration = loaded_metadata.get('rq_calibration')

        if data.ndim < 2:
            raise ValueError(
                "HyperData requires at least two spatial axes; expected a "
                "2D image, 3D image stack, or 4D scan."
            )

        flip_axes = self._normalize_flip_axes(flip_axis, data.ndim)
        if flip_axes:
            pre_flip = dict(real_origin=_normalize_real_origin(real_origin),
                            real_conv_factor=real_conv_factor, rq_calibration=rq_calibration)
            geometry = _transform_geometry(
                {'real_units': real_units, 'real_conv_factor': real_conv_factor,
                 'real_origin': real_origin, 'reciprocal_units': reciprocal_units,
                 'reciprocal_conv_factor': reciprocal_conv_factor,
                 'polar_metadata': polar_metadata, 'cepstral_metadata': cepstral_metadata,
                 'center_beam_metadata': center_beam_metadata, 'rq_calibration': rq_calibration},
                data.shape, data.shape, 'flip', flip_axes=flip_axes,
            )
            real_origin = geometry['real_origin']
            real_conv_factor = geometry['real_conv_factor']
            cepstral_metadata = geometry['cepstral_metadata']
            center_beam_metadata = geometry['center_beam_metadata']
            rq_calibration = geometry['rq_calibration']
            data = np.flip(data, axis=flip_axes)

        self.array = data
        self.acquisition_metadata = acquisition_metadata
        self.real_units = None
        self.real_conv_factor = None
        self.real_origin = _normalize_real_origin(real_origin)
        self.rq_calibration = rq_calibration

        self.reciprocal_units = None
        self.reciprocal_conv_factor = None
        self.unfold_metadata = _clone_unfold_metadata(
            loaded_metadata.get('unfold_metadata')
            if loaded_metadata and not flip_axes
            else None,
            share_payload=True,
        )
        self.polar_metadata = deepcopy(polar_metadata) if polar_metadata is not None else None
        self.cepstral_metadata = deepcopy(cepstral_metadata) if cepstral_metadata is not None else None
        self.center_beam_metadata = (
            deepcopy(center_beam_metadata)
            if center_beam_metadata is not None
            else None
        )

        if real_units is not None or real_conv_factor is not None:
            self.real_units, self.real_conv_factor = self._validate_scale(
                real_units, real_conv_factor, 'real',
            )
        if reciprocal_units is not None or reciprocal_conv_factor is not None:
            self.reciprocal_units, self.reciprocal_conv_factor = self._validate_scale(
                reciprocal_units, reciprocal_conv_factor, 'reciprocal',
            )

        calibration = _history_calibration(dict(self._coordinate_metadata(), rq_calibration=self.rq_calibration))
        if flip_axes:
            if hasattr(pre_flip['rq_calibration'], 'to_dict'):
                pre_flip['rq_calibration'] = pre_flip['rq_calibration'].to_dict()
            calibration.update(pre_flip)
        backend = None if data_path is None else '4denoise' if saved_file else data_path.suffix.lower()[1:]
        parameters = _history_calibration(loaded_metadata) if saved_file else dict(calibration)
        if data_path is not None and not saved_file:
            parameters.update(clip_on_load=clip_on_load, repair_nans=repair_nans)
            if backend == 'raw':
                parameters.update(raw_shape=raw_shape, raw_order=raw_order, raw_dtype=str(np.dtype(raw_dtype)),
                                  raw_trim_meta=raw_trim_meta, raw_trim_dims=raw_trim_dims)
            if mat_variable is not None:
                parameters['mat_variable'] = mat_variable
        self._history = _initial_history(
            self.shape, self.dtype, saved=loaded_metadata.get('processing_history'),
            backend=backend, parameters=parameters,
            acquisition=None if saved_file else (loaded_metadata.get('acquisition_metadata') or imported_acquisition),
        )
        if saved_file and calibration_override:
            self._record_change('override_calibration', calibration)
        if flip_axes:
            self._record_change('flip', dict(axes=flip_axes))

    def history(self, *, print_info=False):
        """Return an independent list of processing steps, optionally printing it.

        Each step stores ``operation``, compact ``parameters``, input/output
        shapes and dtypes. The first step is ``create`` or ``load``. Named
        dataset transforms and calibration edits append new steps. Copying,
        saving and reopening do not; old files start at load. Use
        ``data.history(print_info=True)`` for a readable listing.

        This is a processing summary, not a replay script. It omits full
        paths, array payloads, plot settings and direct element edits such
        as ``data.array[...] = ...``. Results that are not HyperData (for
        example, a peak table) do not alter the source's history.
        """
        return _history_copy(self._history, print_info)

    def _record_change(self, operation, parameters):
        self._history = _record(self._history, operation, parameters, self.shape, self.dtype)

    @property
    def acquisition_metadata(self):
        """Descriptive original-acquisition record; never an inferred calibration."""
        return self._acquisition_metadata

    @acquisition_metadata.setter
    def acquisition_metadata(self, value):
        self._acquisition_metadata = _copy_acquisition_metadata(value)

    def metadata_summary(self):
        """Return a readable acquisition and current-calibration summary.

        Use ``print(data.metadata_summary())`` in a notebook. Missing fields
        remain unknown. The original acquisition scan shape and instrument
        settings are reported separately from the current data shape and
        user/verified calibration; no rotation or scale is inferred here.
        Original XML values and conversion provenance are available through
        ``acquisition_metadata['raw_metadata']`` and ``['field_sources']``.
        """
        lines = [f'Current data shape: {self.shape}']
        if self.axis_names:
            lines.append(f'Current data axes: {self.axis_names}')
        lines.extend(_acquisition_summary(self.acquisition_metadata))
        for label, factor, units in (
            ('real-space', self.real_conv_factor, self.real_units),
            ('reciprocal-space', self.reciprocal_conv_factor, self.reciprocal_units),
        ):
            calibration = 'not set' if factor is None else f'{factor!r} {units!r} per pixel'
            lines.append(f'Current {label} calibration: {calibration}')
        lines.append(f'Current R/Q calibration: {self.rq_calibration!r}')
        return '\n'.join(lines)

    @property
    def array(self):
        """Data array; assignment refreshes cached geometry and denoising state."""
        return self._array

    @array.setter
    def array(self, data):
        """Replace data while invalidating metadata tied to changed axes."""
        new_array = np.asarray(data)
        if new_array.ndim < 2:
            raise ValueError(
                "HyperData requires at least two spatial axes; expected a "
                "2D image, 3D image stack, or 4D scan."
            )

        old_shape = self.__dict__.get('shape')
        engine = _DenoiseEngine(new_array, hyperdata_type=HyperData)
        self._array = new_array
        self.ndim = new_array.ndim
        self.shape = new_array.shape
        self.scan_shape = tuple(new_array.shape[:-2])
        self.pattern_shape = tuple(new_array.shape[-2:])
        self.real_shape = tuple(new_array.shape[:2]) if new_array.ndim == 4 else None
        self.k_shape = self.pattern_shape
        self.dtype = new_array.dtype
        self._denoise_engine = engine

        if old_shape is not None and old_shape != new_array.shape:
            self.unfold_metadata = None
            if old_shape[-2:] != new_array.shape[-2:]:
                self.reciprocal_units = self.reciprocal_conv_factor = None
                self.polar_metadata = None
                self.cepstral_metadata = None
                self.center_beam_metadata = None
                self._rq_calibration = None
        if old_shape is not None and hasattr(self, '_history'):
            self._record_change('replace_array', {})

    @staticmethod
    def _normalize_flip_axes(flip_axis, ndim):
        """Validate and normalize NumPy axis indices for ``flip_axis``."""
        if flip_axis is None:
            return ()
        if isinstance(flip_axis, (Integral, np.integer)) and not isinstance(
            flip_axis, (bool, np.bool_)
        ):
            axes = (flip_axis,)
        elif isinstance(flip_axis, (list, tuple, np.ndarray)):
            axes_array = np.asarray(flip_axis)
            if axes_array.ndim == 0:
                axes = (axes_array.item(),)
            elif axes_array.ndim == 1:
                axes = tuple(axes_array)
            else:
                raise ValueError("flip_axis must be an integer or a 1D sequence.")
        else:
            raise TypeError("flip_axis must be an integer or a 1D sequence of integers.")

        normalized = []
        for axis in axes:
            if isinstance(axis, (bool, np.bool_)) or not isinstance(
                axis, (Integral, np.integer)
            ):
                raise TypeError("flip_axis must contain only integer axis indices.")
            axis = int(axis)
            if not -ndim <= axis < ndim:
                raise ValueError(
                    f"flip_axis index {axis} is out of range for {ndim}D data."
                )
            axis %= ndim
            if axis in normalized:
                raise ValueError(f"flip_axis contains axis {axis} more than once.")
            normalized.append(axis)
        return tuple(normalized)


    @property
    def is_polar(self):
        """Return True when the last two axes represent polar ``(r, theta)``."""
        return self.polar_metadata is not None

    @property
    def is_cepstral(self):
        """Whether the pattern axes are cepstral rather than diffraction axes."""
        return self.cepstral_metadata is not None

    @staticmethod
    def _validate_scale(units, conv_factor, label):
        """Validate a units-per-pixel calibration pair."""
        if units is None or conv_factor is None:
            raise ValueError(
                f"'{label}_units' and '{label}_conv_factor' must both be provided."
            )
        if not isinstance(units, str) or not units.strip():
            raise ValueError(f"'{label}_units' must be a non-empty string.")
        if label == 'real':
            return units.strip(), _normalize_real_spacing(conv_factor)
        if (isinstance(conv_factor, bool) or not isinstance(conv_factor, Real)
                or not np.isfinite(float(conv_factor)) or conv_factor <= 0):
            raise ValueError(f"'{label}_conv_factor' must be a positive finite scalar.")
        return units.strip(), float(conv_factor)

    @property
    def rq_calibration(self):
        """Optional immutable real-to-detector orientation calibration."""
        return self._rq_calibration

    @rq_calibration.setter
    def rq_calibration(self, value):
        self._check_calibration_edit()
        self._rq_calibration = _coerce_rq_calibration(value)
        if hasattr(self, '_history'):
            self._record_change('set_rq_calibration', self._rq_calibration.to_dict()
                                if self._rq_calibration is not None else {'calibration': None})

    def _check_calibration_edit(self, *, detector=False):
        """Prevent a later fold from silently reverting an explicit calibration."""
        if 'restore_geometry' in (getattr(self, 'unfold_metadata', None) or {}):
            raise ValueError('Use unfold(undo=True) before changing calibration.')
        if detector and (self.is_polar or self.is_cepstral):
            raise ValueError('Reciprocal calibration requires Cartesian diffraction axes.')

    def set_rq_calibration(self, rotation_deg=None, mirror_axis=None, *, calibration=None):
        """Store real-to-detector orientation without changing array values.

        Parameters
        ----------
        rotation_deg : float or None, optional
            Counterclockwise real-to-detector angle in Cartesian image axes
            (x right, y up). None defaults to zero when no calibration is given.
        mirror_axis : {None, 'x', 'y'}, optional
            Reflect about this real-frame axis before the rotation. Reflection
            about x negates the y component; reflection about y negates x.
        calibration : RQCalibration or dict, optional
            Reuse a calibration or its saved dictionary instead of supplying
            an angle/reflection. For example, ``calibration=viewer.calibration``.

        Returns
        -------
        HyperData
            This object, with updated metadata. Assign ``rq_calibration=None``
            to clear it. Save/load and copy preserve the calibration.
        """
        if calibration is not None:
            if rotation_deg is not None or mirror_axis is not None:
                raise ValueError("Supply calibration or rotation_deg/mirror_axis, not both.")
            self.rq_calibration = calibration
        else:
            self.rq_calibration = RQCalibration(
                0.0 if rotation_deg is None else rotation_deg, mirror_axis,
            )
        return self

    def compare_rq(self, real_image, reciprocal_image, *, layout='overlay',
                   real_alpha=0.7, reciprocal_alpha=0.7, interactive=True,
                   scale=None, translation=(0.0, 0.0), real_show_kwargs=None,
                   reciprocal_show_kwargs=None, figsize=(12, 8), show=True,
                   export_path='rq_alignment.png'):
        """Compare a fixed real-space image with a movable diffraction image.

        This manual calibration viewer is useful with a virtual STEM image and
        a corresponding defocused shadow image. Only the two 2D inputs are
        copied. Original images and the full dataset are never resampled.
        Use an interactive Matplotlib backend (``%matplotlib widget`` with
        ipympl in Jupyter, or Qt in Spyder) for the sliders and buttons.

        Parameters
        ----------
        real_image : RealSpace or 2D ndarray
            Fixed reference. An array matching the dataset's 2D scan shape
            inherits its real-space calibration; other arrays use pixels.
        reciprocal_image : ReciprocalSpace or 2D ndarray
            Cartesian diffraction/shadow image. Its own beam metadata takes
            precedence. A plain array matching ``pattern_shape`` inherits this
            dataset's reciprocal calibration and beam metadata. The pivot is
            ``center_px``, then ``mean_fit_center_px``, then a calibrated center
            converted to pixels, or finally ``((Ky-1)/2, (Kx-1)/2)``. Stale or
            malformed center metadata raises an error rather than being used.
        layout : {'overlay', 'side_by_side'}, optional
            Overlay both images or show the fixed reference and transformed
            diffraction image on separate axes in the same reference frame.
        real_alpha, reciprocal_alpha : float, optional
            Independent image opacities in [0, 1]. GUI sliders control both.
        interactive : bool, optional
            Show rotation, opacity, scale, shift, mirror, reset, apply and
            export controls. Noninteractive viewers can still be updated
            programmatically with ``viewer.set_parameters(...)``.
        scale : positive float or None, optional
            Real horizontal pixels per diffraction pixel. None fits the image
            inside the reference field. This registration scale does not change
            either object's physical calibration. Unequal scan spacings are
            respected when rotating, even when tick labels use pixels.
        translation : (float, float), optional
            ``(dy, dx)`` real-image pixels relative to its geometric midpoint.
            The diffraction pivot is placed at that midpoint plus this shift.
        real_show_kwargs, reciprocal_show_kwargs : dict or None, optional
            Display options: ``cmap``, ``vmin``, ``vmax``, ``power``, ``logScale``,
            ``percentiles``, ``symmetric``, ``title`` and ``interpolation``.
            Diffraction display defaults to logScale=True; real display is
            linear. The real options additionally accept ``axis_units``,
            ``axes``, ``grid``, ``scale_bar``, ``scale_bar_color``, and
            ``scale_bar_label`` for the shared reference frame.
        figsize : (float, float), optional
            Figure size in inches.
        show : bool, optional
            Call Matplotlib show. Set False for scripted composition/testing.
        export_path : path-like, optional
            Initial filename in the GUI's editable export box.

        Returns
        -------
        RQComparison
            Retain this object as ``viewer``. Its ``calibration`` is the inverse
            of the displayed diffraction correction, with reflection included.
            Apply calibration stores that orientation on this dataset. Scale,
            shift and opacity remain preview settings; ``data.save(...)``
            persists the applied orientation along with the other metadata.

        Examples
        --------
        >>> viewer = data.compare_rq(virtual_image, shadow_image)
        >>> viewer.set_parameters(rotation_deg=12.5, real_alpha=0.6)
        >>> calibration = viewer.apply()
        """
        from weakref import ref

        if not isinstance(real_image, RealSpace):
            array = np.asarray(real_image)
            real_image = (
                self._spawn_real(array) if array.shape == self.real_shape
                else RealSpace(array)
            )
        if not isinstance(reciprocal_image, ReciprocalSpace):
            array = np.asarray(reciprocal_image)
            reciprocal_image = (
                self._spawn_reciprocal(array) if array.shape == self.pattern_shape
                else ReciprocalSpace(array)
            )
        owner_ref = ref(self)

        def apply_calibration(calibration):
            owner = owner_ref()
            if owner is None:
                raise RuntimeError("The source HyperData no longer exists; use viewer.calibration.")
            owner.set_rq_calibration(calibration=calibration)

        return RQComparison(
            real_image, reciprocal_image, calibration=self.rq_calibration,
            on_apply=apply_calibration, layout=layout,
            real_alpha=real_alpha, reciprocal_alpha=reciprocal_alpha,
            interactive=interactive, scale=scale, translation=translation,
            real_show_kwargs=real_show_kwargs, reciprocal_show_kwargs=reciprocal_show_kwargs,
            figsize=figsize, show=show, export_path=export_path,
        )

    def set_real_scale(self, units: str, conv_factor, *, real_origin=None):
        """
        Attach scalar or ``(y, x)`` real-space units per pixel.

        Signed steps preserve physical coordinates when a scan axis is flipped.
        The first scan position is converted between recognized length units.
        Pass ``real_origin=(y, x)`` to reset it in the new units instead.
        """
        self._check_calibration_edit()
        units, conv_factor = self._validate_scale(units, conv_factor, 'real')
        self.real_origin = _recalibrated_origin(self.real_origin, self.real_units, units, real_origin)
        self.real_units = units
        self.real_conv_factor = conv_factor
        self._record_change('set_real_scale', dict(units=units, conv_factor=conv_factor, real_origin=self.real_origin))
        return self

    def set_real_origin(self, origin):
        """Set the physical ``(y, x)`` coordinate of scan pixel ``(0, 0)``."""
        self._check_calibration_edit()
        self.real_origin = _normalize_real_origin(origin)
        self._record_change('set_real_origin', dict(origin=self.real_origin))
        return self

    def set_reciprocal_scale(self, units: str, conv_factor: float):
        """Recalibrate Cartesian pixels and beam labels without moving the beam."""
        self._check_calibration_edit(detector=True)
        units, conv_factor = self._validate_scale(
            units, conv_factor, 'reciprocal'
        )
        self.center_beam_metadata = _recalibrated_beam(
            self.center_beam_metadata, self.pattern_shape, self.reciprocal_conv_factor,
            units, conv_factor,
        )
        self.reciprocal_units = units
        self.reciprocal_conv_factor = conv_factor
        self._record_change('set_reciprocal_scale', dict(units=units, conv_factor=conv_factor))
        return self

    def clear_real_scale(self):
        """Remove the stored real-space calibration."""
        self._check_calibration_edit()
        self.real_units = None
        self.real_conv_factor = None
        self.real_origin = (0.0, 0.0)
        self._record_change('clear_real_scale', {})
        return self

    def clear_reciprocal_scale(self):
        """Clear Cartesian calibration, retaining beam geometry in pixels."""
        self._check_calibration_edit(detector=True)
        self.center_beam_metadata = _recalibrated_beam(
            self.center_beam_metadata, self.pattern_shape, self.reciprocal_conv_factor, None, None,
        )
        self.reciprocal_units = None
        self.reciprocal_conv_factor = None
        self._record_change('clear_reciprocal_scale', {})
        return self

    @classmethod
    def inspect(cls, filename, hdf5_dataset=None, *, print_info=False, **options):
        """Inspect geometry and calibration without loading detector pixels.

        Parameters
        ----------
        filename : str or pathlib.Path
            Any file supported by ``open``, or a classic MATLAB file.
        hdf5_dataset : str, optional
            Select an HDF5 path. Without a unique candidate the returned
            dictionary lists ``candidates`` rather than choosing by size.
        print_info : bool, default False
            Print a summary in addition to returning it.
        **options
            Same selection, calibration and reader options as ``open``.
            Classic MAT headers identify a MATLAB class, not complex storage;
            their byte count is an estimate for real-valued data.

        Returns
        -------
        dict
            Stored and effective geometry, data size in bytes, detector and
            scan calibration, center and R/Q provenance, and lazy support.
            Native readers inspect headers, axes and metadata only. Optional
            plugins control their own header reads. No scan or undo payload
            is materialized by 4Denoise.

        Examples
        --------
        >>> info = HyperData.inspect("scan.h5", print_info=True)
        >>> info["effective_axes"]
        ('Ry', 'Rx', 'Ky', 'Kx')
        """
        if not isinstance(print_info, (bool, np.bool_)):
            raise TypeError('print_info must be boolean.')
        with _open_diffraction_source(
            filename, cls, ReciprocalSpace, real_type=RealSpace,
            hdf5_dataset=hdf5_dataset, header_only=True, **options,
        ) as report:
            if print_info:
                for key, value in report.items():
                    if value is not None:
                        print(f"{key}: {value}")
            return report

    @property
    def axis_names(self):
        """Current dimensions, distinct from original acquisition labels."""
        if self.unfold_metadata is not None:
            return _unfolded_axis_names(self.unfold_metadata, self.ndim)
        return _axis_names(self.ndim, polar=self.is_polar, cepstral=self.is_cepstral)

    @classmethod
    @contextmanager
    def open(cls, filename, hdf5_dataset=None, *, real_units=None,
             real_conv_factor=None, reciprocal_units=None,
             reciprocal_conv_factor=None, real_origin=None,
             backend='auto', reader=None, dataset=None,
             axis_order=None, reader_kwargs=None, raw_shape=None,
             raw_dtype=np.float32, raw_order='C', raw_trim_meta=None,
             raw_trim_dims=(128, 128), metadata_path='auto', mat_variable=None):
        """Open disk-backed data without loading the complete array into RAM.

        Returns a context manager yielding a read-only :class:`DiffractionSource`.
        Supports nonempty 3D stacks and 4D scans in ``.npy``, ``.h5``,
        ``.hdf5``, ``.hdf``, tagged py4DSTEM ``.emd``, MATLAB v7.3
        and saved ``.4denoise`` files. NumPy and raw arrays are mapped
        read-only. For ``.raw`` specify ``raw_shape``, ``raw_dtype``,
        ``raw_order`` and optional ``raw_trim_meta``/``raw_trim_dims``
        as in the constructor. ``metadata_path`` selects an EMPAD sidecar
        for raw files. For v7.3 use ``mat_variable`` to select the dataset.
        Other formats use the optional RosettaSciIO backend when a curated lazy reader is
        available. Object arrays and NumPy archives are not supported.

        ``backend='auto'`` prefers native NumPy/HDF5 readers for their formats.
        Set ``backend='rosetta'`` or specify ``reader`` to use RosettaSciIO
        explicitly, including vendor-specific HDF5 formats. ``reader`` accepts
        a registered plugin name, alias or module suffix, e.g. ``'emd'``.
        Unsupported lazy readers never fall back to loading the full array.
        Install the optional backend with ``pip install -e ".[rosetta]"``.

        ``dataset`` selects a Rosetta result by zero-based index or unique
        title when several numeric 3D/4D arrays are returned. Other dimensions,
        including thumbnail images, are not selected automatically.
        ``axis_order`` is a permutation of original array indices, ordered
        as ``(Ry, Rx, Ky, Kx)`` or ``(N, Ky, Kx)``. Default None infers that
        order only from unambiguous labels/navigation metadata; ambiguous
        axes raise an error rather than guessing. ``reader_kwargs`` forwards
        plugin-specific options, excluding managed ``filename`` and ``lazy``.
        Writable ``mode``/``mmap_mode`` values are rejected before opening.

        Uniform compatible real-space calibration and isotropic detector
        pixel-size magnitudes are imported. Unsupported/nonuniform calibration
        warns and retains pixel units; all original axes and metadata are
        archived in acquisition metadata. Detector offsets/signs do not define
        a beam center or R/Q calibration. ``source.reader_metadata`` decodes
        the archive; :func:`unpack_reader_metadata` works after a full load or
        saved-file reload, even without RosettaSciIO installed.

        Lazy Rosetta slices are computed synchronously, reserving the largest
        declared reader chunk before budgeting managed buffers. Inspect
        ``source.reader_chunk_nbytes``. A small returned selection may still
        read a whole upstream chunk; task graphs, codecs/caches and library
        overhead are not a process-RAM guarantee. Smaller plugin ``chunks``
        can be supplied in ``reader_kwargs`` when supported.

        ``hdf5_dataset`` selects one array when generic HDF5 has several.
        Saved HyperData files restore calibration and acquisition/geometry
        metadata automatically. Tagged native py4DSTEM DataCubes import
        explicit calibration and reorder recognized axes. Native unlabeled
        data retain storage order. An explicit ``axis_order`` overrides inferred
        HDF5 or NumPy axes, not the geometry of a saved HyperData file.
        Other generic HDF5 and NumPy files have no assumed
        calibration. Supply both units and conversion factor for each domain
        to set or override its calibration, and optionally ``real_origin``.
        These overrides affect returned objects, never the source file.
        Reciprocal overrides update Cartesian beam calibration but are rejected
        for saved polar/cepstral data, whose transformed axes have separate
        coordinate metadata; omit overrides to preserve that metadata.

        Inspect ``source.shape``, ``dtype``, ``nbytes`` and ``metadata`` without
        reading pixels. Use ``get_dp`` for patterns or bounded mean/std/min/max
        reductions, ``iter_chunks`` for independent HyperData blocks, or
        ``load`` to explicitly create a complete in-memory HyperData object.
        Large unfolding undo payloads are deferred until a full ``load``.
        Every returned pattern/block/full object remains usable after closing
        the source. Reads after closure fail rather than accessing dead handles.

        This API does not promise lazy execution of arbitrary HyperData methods.
        In particular, global tensor denoising still needs an explicit full
        load. ``HyperData(filename)`` retains its existing eager behavior.

        Examples
        --------
        >>> with HyperData.open('experiment.npy') as source:
        ...     mean_dp = source.get_dp(operation='mean', working_memory_mb=64)
        ...     for scan_slices, block in source.iter_chunks((8, 8)):
        ...         process(block)
        >>> with HyperData.open('saved.4denoise') as source:
        ...     data = source.load(max_memory_mb=4096)
        """
        with _open_diffraction_source(
            filename, cls, ReciprocalSpace, real_type=RealSpace,
            hdf5_dataset=hdf5_dataset,
            real_units=real_units, real_conv_factor=real_conv_factor,
            reciprocal_units=reciprocal_units,
            reciprocal_conv_factor=reciprocal_conv_factor, real_origin=real_origin,
            backend=backend, reader=reader, dataset=dataset,
            axis_order=axis_order, reader_kwargs=reader_kwargs,
            raw_shape=raw_shape, raw_dtype=raw_dtype, raw_order=raw_order,
            raw_trim_meta=raw_trim_meta, raw_trim_dims=raw_trim_dims,
            metadata_path=metadata_path, mat_variable=mat_variable,
        ) as source:
            yield source

    @classmethod
    @contextmanager
    def open_hdf5(cls, filename, hdf5_dataset=None, *, axis_order=None):
        """Open an HDF5 diffraction source using the shared disk-backed reader.

        Accepts ``.h5``, ``.hdf5``, ``.hdf`` and ``.4denoise`` paths. This
        format-specific entry point uses the same :class:`DiffractionSource`
        as :meth:`open`; use that method for NumPy files or explicit calibration
        overrides. Existing HDF5 streaming workflows continue to use this API.
        """
        if Path(filename).suffix.lower() not in {'.h5', '.hdf5', '.hdf', '.4denoise', '.emd'}:
            raise ValueError('open_hdf5 requires an HDF5 file path.')
        with cls.open(filename, hdf5_dataset=hdf5_dataset, axis_order=axis_order, backend='native') as source:
            yield source

    @classmethod
    def to_polar_hdf5(cls, source, destination, *, hdf5_dataset=None,
                      chunk_shape=8, working_memory_mb=None, center=None, r_max=None,
                      output_shape=None, order=1, fill_value=0.0,
                      clip=False, compression='gzip', compression_opts=4,
                      overwrite=False, atomic=True, progress=True):
        """Transform HDF5 diffraction data to polar coordinates without a full output array.

        Read scan blocks through :meth:`open_hdf5`, apply the same numerical
        transform as :meth:`to_polar`, and write each result directly into a
        chunked HyperData HDF5 file. ``chunk_shape`` bounds the number of scan
        positions held in memory; it is a scalar or one value per scan axis.
        ``working_memory_mb`` further bounds numerical interpolation workspace
        (default 256 MiB). For NumPy/Rosetta sources and explicit calibration,
        open a source with ``HyperData.open(...)`` and call
        ``source.to_polar(destination=...)`` inside the with block.
        The saved result can be opened with ``HyperData.open_hdf5`` for later
        bounded-memory access or loaded fully with ``HyperData(destination)``.
        The destination must differ from the source. Atomic output is the
        default so an incomplete transform is never published.

        Parameters shared with :meth:`to_polar` have the same pixel-coordinate
        and interpolation meanings. ``hdf5_dataset`` selects an array from a
        generic HDF5 file; saved HyperData files use ``/array`` automatically.
        """
        with cls.open_hdf5(source, hdf5_dataset=hdf5_dataset) as reader:
            return reader.to_polar(
                center=center, r_max=r_max, output_shape=output_shape, order=order,
                fill_value=fill_value, clip=clip, destination=destination,
                working_memory_mb=working_memory_mb, chunk_shape=chunk_shape,
                compression=compression, compression_opts=compression_opts,
                overwrite=overwrite, atomic=atomic, progress=progress,
            )

    @classmethod
    def resize_hdf5(cls, source, destination, shape, domain, method='area', *,
                    hdf5_dataset=None, working_memory_mb=None,
                    compression='gzip', compression_opts=4,
                    overwrite=False, atomic=True, progress=True):
        """Resize HDF5 data directly to a metadata-preserving disk destination.

        Parameters
        ----------
        source, destination : str or pathlib.Path
            Input HDF5 file and distinct output file (.4denoise/.h5/.hdf5/.hdf).
            A destination without a suffix receives .4denoise. Generic HDF5
            inputs have no assumed calibration; saved HyperData inputs retain
            their metadata with the same geometry updates as resize.
        shape, domain, method
            Same selected-axis output sizes and numerical meanings as resize.
            Real-space fractional bins span global scan coordinates even when
            their source regions cross processing-block boundaries.
        hdf5_dataset : str or None, optional
            Dataset path for generic multi-dataset inputs.
        working_memory_mb : float or None, optional
            Temporary-buffer budget in MiB (default 256). Source and output
            remain on disk. Allocator overhead and HDF5 caches are excluded.
        compression : str or None, optional
            HDF5 compression filter, default gzip.
        compression_opts : int or None, optional
            Compression options, default gzip level 4.
        overwrite : bool, optional
            Permit replacement of an existing destination, default False.
        atomic : bool, optional
            Default True writes a temporary sibling file and publishes only
            after completion. Failed atomic writes leave an existing output
            untouched. False explicitly permits a partial output on failure.
        progress : bool, optional
            Display one output-pixel progress bar, default True.

        Returns
        -------
        str
            Saved path. Use open_hdf5 for bounded access; HyperData(path)
            explicitly loads the entire output into RAM.
        """
        with cls.open_hdf5(source, hdf5_dataset=hdf5_dataset) as reader:
            return reader.resize(
                shape, domain, method, destination=destination,
                working_memory_mb=working_memory_mb, compression=compression,
                compression_opts=compression_opts, overwrite=overwrite,
                atomic=atomic, progress=progress,
            )

    @classmethod
    def to_cartesian_hdf5(cls, source, destination, *, hdf5_dataset=None,
                          output_shape=None, center=None, order=1, fill_value=0.0,
                          clip=False, working_memory_mb=None, compression='gzip',
                          compression_opts=4, overwrite=False, atomic=True, progress=True):
        """Convert saved polar data to Cartesian patterns without a full RAM output.

        Shape, center, interpolation and fill meanings match to_cartesian.
        None uses (2*n_r, 2*n_r); 'original' uses the stored Cartesian canvas.
        Only current scan blocks and per-pattern coordinate workspaces are
        allocated. working_memory_mb budgets explicit temporary arrays in MiB
        (default 256); allocator overhead, metadata, HDF5 caches and the
        caller's data are excluded. An insufficient one-pattern budget fails
        before transforming a probe. Saved calibration, scan origin and R/Q
        metadata are preserved; polar identity is removed from the result.

        Returns the output path, not an eager HyperData object. The source
        must have saved polar metadata. Writes are atomic by default; replacing
        an existing destination requires overwrite=True. Source and destination
        must differ. Set progress=False to suppress the single outer bar.
        """
        with cls.open_hdf5(source, hdf5_dataset=hdf5_dataset) as reader:
            return reader.to_cartesian(
                output_shape=output_shape, center=center, order=order,
                fill_value=fill_value, clip=clip, destination=destination,
                working_memory_mb=working_memory_mb, compression=compression,
                compression_opts=compression_opts, overwrite=overwrite,
                atomic=atomic, progress=progress,
            )

    @classmethod
    def remove_bg_hdf5(cls, source, destination, background, *, hdf5_dataset=None,
                       bg_frac=1, a_min=1, a_max=None, working_memory_mb=None,
                       compression='gzip', compression_opts=4,
                       overwrite=False, atomic=True, progress=True):
        """Subtract a fixed 2D diffraction background into a bounded HDF5 output.

        bg_frac and clipping limits match remove_bg. Background must be one
        ndarray or ReciprocalSpace with the source diffraction shape; it is
        not a scan-shaped stack. Global background estimation and residual
        peak inference are intentionally not chunked here: estimate the
        background explicitly first. This path acts independently per pattern
        and does not approximate global denoising or change fitting semantics.

        working_memory_mb is a temporary-array MiB budget (default 256), not a
        process-RAM limit; caller-owned background, metadata and HDF5 caches
        are excluded. Current scan blocks are read, transformed, and discarded.
        All coordinate metadata is retained. Returns a saved path. Atomic
        publication is the default; overwrite=True permits replacement, and
        source/destination must differ. One optional outer progress bar is used.
        """
        with cls.open_hdf5(source, hdf5_dataset=hdf5_dataset) as reader:
            return reader.remove_bg(
                background, bg_frac=bg_frac, a_min=a_min, a_max=a_max,
                destination=destination, working_memory_mb=working_memory_mb,
                compression=compression, compression_opts=compression_opts,
                overwrite=overwrite, atomic=atomic, progress=progress,
            )

    def save(self, filename, overwrite=False, compression='gzip',
             compression_opts=4, atomic=True):
        """
        Save this HyperData object with its metadata.

        The saved file can be loaded directly with ``HyperData(filename)``.
        The recommended extension is ``.4denoise``; ``.h5`` and ``.hdf5`` are
        also accepted.

        Parameters
        ----------
        filename : str or pathlib.Path
            Output filename. If no extension is supplied, ``.4denoise`` is
            appended.
        overwrite : bool, optional
            If False, raise an error when the output file already exists.
        compression : str or None, optional
            HDF5 compression filter for array-like datasets. Default is
            ``'gzip'``. Use ``None`` to save without compression.
        compression_opts : int or None, optional
            Compression level/options passed to HDF5. For gzip, values usually
            range from 0 to 9.
        atomic : bool, optional
            Write to a temporary file in the destination directory and publish
            it only after a complete save. This protects an existing file from
            partial writes, but temporarily requires space for both copies
            when overwriting. Set False to write directly as before.

        Returns
        -------
        str
            The saved file path.

        Examples
        --------
        >>> data.save('experiment.4denoise')
        >>> loaded = HyperData('experiment.4denoise')
        """
        path = Path(filename).expanduser()
        if path.suffix == '':
            path = path.with_suffix('.4denoise')

        valid_suffixes = {'.4denoise', '.h5', '.hdf5'}
        if path.suffix.lower() not in valid_suffixes:
            raise ValueError(
                "HyperData.save supports '.4denoise', '.h5', and '.hdf5' "
                f"files; got '{path.suffix}'."
            )
        if not isinstance(overwrite, (bool, np.bool_)):
            raise ValueError("overwrite must be a boolean.")
        if not isinstance(atomic, (bool, np.bool_)):
            raise ValueError("atomic must be a boolean.")
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"'{path}' already exists. Use overwrite=True to replace it."
            )
        if path.parent and not path.parent.exists():
            raise FileNotFoundError(
                f"Output directory '{path.parent}' does not exist."
            )
        if compression is not None and not isinstance(compression, str):
            raise ValueError("compression must be a string or None.")

        metadata = {
            'acquisition_metadata': self.acquisition_metadata,
            'processing_history': _encode_history(self._history),
            'real_units': self.real_units,
            'real_conv_factor': self.real_conv_factor,
            'real_origin': self.real_origin,
            'reciprocal_units': self.reciprocal_units,
            'reciprocal_conv_factor': self.reciprocal_conv_factor,
            'polar_metadata': self.polar_metadata,
            'cepstral_metadata': self.cepstral_metadata,
            'unfold_metadata': self.unfold_metadata,
            'center_beam_metadata': self.center_beam_metadata,
            'rq_calibration': (
                self.rq_calibration.to_dict() if self.rq_calibration is not None else None
            ),
        }

        def _write_file(target):
            with h5py.File(target, 'w') as file:
                file.attrs['fourdenoise_format'] = _HYPERDATA_HDF5_FORMAT
                file.attrs['format_version'] = _HYPERDATA_HDF5_VERSION
                file.attrs['saved_class'] = 'HyperData'
                file.attrs['array_ndim'] = self.ndim
                file.attrs['array_dtype'] = str(self.dtype)

                file.create_dataset(
                    'array',
                    data=self.array,
                    **_hdf5_dataset_kwargs(
                        self.array,
                        compression,
                        compression_opts,
                    ),
                )
                metadata_group = file.create_group('metadata')
                metadata_group.attrs['kind'] = 'dict'
                for key, value in metadata.items():
                    _write_hdf5_value(
                        metadata_group,
                        key,
                        value,
                        compression=compression,
                        compression_opts=compression_opts,
                    )

        if not atomic:
            _write_file(path)
            return str(path)

        descriptor, temp_name = tempfile.mkstemp(
            prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent,
        )
        os.close(descriptor)
        temp_path = Path(temp_name)
        try:
            _write_file(temp_path)
            if overwrite:
                os.replace(temp_path, path)
            else:
                # Linking publishes the finished file without a race that
                # could overwrite a destination created by another process.
                os.link(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

        return str(path)

    def _spawn(self, data,
               real_units=_SCALE_UNSET,
               real_conv_factor=_SCALE_UNSET,
               reciprocal_units=_SCALE_UNSET,
               reciprocal_conv_factor=_SCALE_UNSET,
               polar_metadata=_SCALE_UNSET,
               center_beam_metadata=_SCALE_UNSET,
               real_origin=_SCALE_UNSET,
               rq_calibration=_SCALE_UNSET,
               cepstral_metadata=_SCALE_UNSET,
               preserve_unfold=False, operation=None, parameters=None):
        """Create an object; retain unfolding only for shape-preserving values."""
        if real_units is _SCALE_UNSET:
            real_units = self.real_units
        if real_conv_factor is _SCALE_UNSET:
            real_conv_factor = self.real_conv_factor
        if reciprocal_units is _SCALE_UNSET:
            reciprocal_units = self.reciprocal_units
        if reciprocal_conv_factor is _SCALE_UNSET:
            reciprocal_conv_factor = self.reciprocal_conv_factor
        if polar_metadata is _SCALE_UNSET:
            polar_metadata = self.polar_metadata
        if cepstral_metadata is _SCALE_UNSET:
            cepstral_metadata = (
                self.cepstral_metadata if tuple(data.shape[-2:]) == self.pattern_shape else None
            )
        if center_beam_metadata is _SCALE_UNSET:
            center_beam_metadata = (
                self.center_beam_metadata
                if tuple(data.shape[-2:]) == self.k_shape else None
            )
        if real_origin is _SCALE_UNSET:
            real_origin = self.real_origin
        if rq_calibration is _SCALE_UNSET:
            rq_calibration = self.rq_calibration

        result = HyperData(
            data,
            real_units=real_units,
            real_conv_factor=real_conv_factor,
            reciprocal_units=reciprocal_units,
            reciprocal_conv_factor=reciprocal_conv_factor,
            polar_metadata=deepcopy(polar_metadata) if polar_metadata is not None else None,
            cepstral_metadata=cepstral_metadata,
            center_beam_metadata=(
                deepcopy(center_beam_metadata)
                if center_beam_metadata is not None
                else None
            ),
            real_origin=real_origin,
            rq_calibration=rq_calibration,
            acquisition_metadata=self.acquisition_metadata,
        )
        if preserve_unfold and result.shape == self.shape:
            result.unfold_metadata = _clone_unfold_metadata(
                self.unfold_metadata, share_payload=True,
            )
        result._history = self._history
        if operation:
            result._record_change(operation, parameters or {})
        return result

    def _spawn_reciprocal(self, data, units=_SCALE_UNSET,
                          conv_factor=_SCALE_UNSET,
                          polar_metadata=_SCALE_UNSET,
                          center_beam_metadata=_SCALE_UNSET):
        """Create a ReciprocalSpace object using this dataset's calibration."""
        if units is _SCALE_UNSET:
            units = self.reciprocal_units
        if conv_factor is _SCALE_UNSET:
            conv_factor = self.reciprocal_conv_factor
        if polar_metadata is _SCALE_UNSET:
            polar_metadata = self.polar_metadata
        if center_beam_metadata is _SCALE_UNSET:
            center_beam_metadata = self.center_beam_metadata
        return ReciprocalSpace(
            data,
            units=units,
            conv_factor=conv_factor,
            polar_metadata=deepcopy(polar_metadata) if polar_metadata is not None else None,
            cepstral_metadata=self.cepstral_metadata,
            center_beam_metadata=(
                deepcopy(center_beam_metadata)
                if center_beam_metadata is not None
                else None
            ),
        )

    def _spawn_real(self, data, units=_SCALE_UNSET, conv_factor=_SCALE_UNSET,
                    origin=_SCALE_UNSET, quantity='Intensity', value_units=None):
        """Create a RealSpace object using this dataset's calibration."""
        if units is _SCALE_UNSET:
            units = self.real_units
        if conv_factor is _SCALE_UNSET:
            conv_factor = self.real_conv_factor
        if origin is _SCALE_UNSET:
            origin = self.real_origin
        return RealSpace(
            data, units=units, conv_factor=conv_factor, origin=origin,
            quantity=quantity, value_units=value_units,
        )

    def copy(self):
        """
        Return an independent copy of this HyperData object.

        The numerical array is copied, and metadata such as calibration,
        polar-transform metadata, and unfolding metadata are copied so changes
        to the returned object do not mutate this object.
        """
        copied = self._spawn(np.array(self.array, copy=True))
        copied.unfold_metadata = _clone_unfold_metadata(self.unfold_metadata)
        return copied

    def _resolve_real_selection_units(self, selection_units):
        """Resolve how real-space selections passed to get_dp are interpreted."""
        return _resolve_unit_mode(
            selection_units,
            self.real_units,
            self.real_conv_factor,
            label='selection_units',
        )

    @property
    def available_denoising_methods(self):
        """Return denoising method names available through :meth:`denoise`."""
        return tuple(self._denoise_engine.available_methods)


    def denoising_method_info(self, method=None, include_doc=True, print_info=True):
        """
        Show the method-specific inputs accepted by a denoising method.

        Parameters
        ----------
        method : str or None, optional
            Name of the denoising method. If None, return the available method
            names and a contract summary for each one.
        include_doc : bool, optional
            If True, include the selected method's docstring in the returned
            dictionary.
        print_info : bool, optional
            If True, print a compact, notebook-friendly summary.

        Returns
        -------
        dict
            Signature, input dimensionality, 4D routing options, and output
            contract. The data array input is supplied by :meth:`denoise`, so
            it is reported separately from user-provided keyword arguments.
        """
        return self._denoise_engine.method_info(
            method_name=method,
            include_doc=include_doc,
            print_info=print_info,
        )


    def denoise_info(self, method=None, include_doc=True, print_info=True):
        """Alias for :meth:`denoising_method_info`."""
        return self.denoising_method_info(
            method=method,
            include_doc=include_doc,
            print_info=print_info,
        )

    def _finalize_denoise_result(self, result, method, return_array=False,
                                 allow_auxiliary=False, expected_shape=None,
                                 spawn_kwargs=None):
        """
        Validate and wrap a denoised reconstruction using this object's metadata.

        Opt-in decomposition payloads retain their existing method-specific
        return types. Every default reconstruction must preserve its expected
        shape before it can inherit dataset metadata.
        """
        if allow_auxiliary and isinstance(result, (tuple, list)):
            return result

        result = _DenoiseEngine.require_reconstruction(
            result, expected_shape or self.shape, method=method,
            hyperdata_type=HyperData,
        )
        if return_array:
            return result

        return self._spawn(
            result, preserve_unfold=True, **(spawn_kwargs or {}),
        )

    @staticmethod
    def _normalize_scalar_rank(rank):
        """Return a positive numeric rank from a scalar."""
        if isinstance(rank, np.generic):
            rank = rank.item()

        if isinstance(rank, Integral):
            rank_value = int(rank)
        elif np.isscalar(rank):
            try:
                rank_value = float(rank)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Rank values must be positive numeric values; got {rank!r}."
                ) from exc
            if rank_value.is_integer():
                rank_value = int(rank_value)
        else:
            raise ValueError(
                "Each rank entry must be numeric or a 1D numeric sequence."
            )

        if not np.isfinite(rank_value) or rank_value <= 0:
            raise ValueError(
                f"Rank values must be positive finite numbers; got {rank_value}."
            )
        return rank_value

    @classmethod
    def _normalize_rank_value(cls, rank):
        """Normalize one scalar rank or one tuple/list/array rank value."""
        if isinstance(rank, np.ndarray):
            if rank.ndim == 0:
                return cls._normalize_scalar_rank(rank.item())
            if rank.ndim == 1:
                return tuple(cls._normalize_scalar_rank(value) for value in rank)
            raise ValueError(
                "Each rank entry must be scalar or a 1D numeric sequence."
            )

        if isinstance(rank, (list, tuple)):
            if len(rank) == 0:
                raise ValueError("Rank sequences cannot be empty.")
            return tuple(cls._normalize_scalar_rank(value) for value in rank)

        return cls._normalize_scalar_rank(rank)

    @classmethod
    def _normalize_rank_sweep(cls, ranks):
        """Normalize an arbitrary rank iterable into rank values."""
        if ranks is None:
            raise ValueError("ranks must be a non-empty iterable of ranks.")

        if isinstance(ranks, np.ndarray):
            if ranks.ndim == 0:
                raw_ranks = [ranks.item()]
            elif ranks.ndim == 1:
                raw_ranks = ranks.tolist()
            else:
                raw_ranks = [row for row in ranks]
        elif np.isscalar(ranks):
            raw_ranks = [ranks]
        else:
            try:
                raw_ranks = list(ranks)
            except TypeError as exc:
                raise ValueError(
                    "ranks must be a scalar rank or an iterable of ranks."
                ) from exc

        if len(raw_ranks) == 0:
            raise ValueError("ranks must contain at least one rank value.")

        return tuple(cls._normalize_rank_value(rank) for rank in raw_ranks)

    @staticmethod
    def _rank_label(rank):
        """Return a compact plot/table label for one rank value."""
        if isinstance(rank, tuple):
            return "(" + ", ".join(str(value) for value in rank) + ")"
        return str(rank)

    @staticmethod
    def _rank_scree_y_values(metric, relative_errors, residual_norms, fits):
        """Return plotted y-values and axis label for a rank scree metric."""
        metric = metric.lower()
        if metric in ('relative_error', 'error', 'rel_error'):
            return relative_errors, 'Relative reconstruction error'
        if metric in ('residual_norm', 'residual'):
            return residual_norms, 'Residual norm'
        if metric == 'fit':
            return fits, 'Fit = 1 - relative error'
        raise ValueError(
            "metric must be 'relative_error', 'residual_norm', or 'fit'."
        )

    @staticmethod
    def _rank_scree_block_norm(array, other=None, block_elements=1_000_000):
        """Compute an array or residual norm without a full-size temporary."""
        operands = (np.asarray(array),) if other is None else (
            np.asarray(array), np.asarray(other),
        )
        working_dtype = np.result_type(
            *(operand.dtype for operand in operands), np.float64,
        )
        chunks = np.nditer(
            operands,
            flags=['external_loop', 'buffered', 'zerosize_ok'],
            op_flags=[['readonly']] * len(operands),
            order='C',
            buffersize=block_elements,
        )
        norm = 0.0
        for chunk in chunks:
            if other is None:
                values = np.asarray(chunk, dtype=working_dtype)
            else:
                values = np.subtract(
                    chunk[0], chunk[1], dtype=working_dtype,
                )
            norm = hypot(norm, float(np.linalg.norm(values)))
        return norm

    @staticmethod
    def _apply_unfolded_denoiser(engine, method, expected_shape, kwargs):
        """Apply one method to an unfolding and retain requested errors."""
        result = engine.denoise(method, **kwargs)
        return_errors = bool(kwargs.get('return_errors', False))
        if return_errors:
            result, errors = engine.split_reconstruction_errors(result, method)
        reconstruction = engine.require_reconstruction(
            result, expected_shape, method=method,
            context='automatic unfold-denoise-refold',
            hyperdata_type=HyperData,
        )
        return (reconstruction, errors) if return_errors else reconstruction

    def _unfold_restore_geometry(self, metadata, working):
        """Record geometry for the shape actually returned by undo, never pixel values."""
        strategy = metadata.get('curve_shape_strategy')
        if strategy == 'resize' and not metadata.get('preserve_original'):
            geometry = working._coordinate_metadata()
        else:
            geometry = self._coordinate_metadata()
        if strategy == 'center_crop' and not metadata.get('preserve_excess'):
            domain = metadata['domain']

            def bounds(space):
                if domain not in (space, 'both'):
                    return None
                crop = metadata[f'{space}_crop_slices' if domain == 'both' else 'crop_slices']
                return crop['y'], crop['x']

            geometry = _transform_geometry(
                geometry, self.shape, _crop_restore_shape(metadata), 'crop',
                real_bounds=bounds('real'), reciprocal_bounds=bounds('reciprocal'),
            )
        geometry['rq_calibration'] = self.rq_calibration.to_dict() if self.rq_calibration else None
        return deepcopy(geometry)

    @staticmethod
    def _expected_denoised_refold_shape(metadata):
        """Return the documented undo geometry for one unfolding."""
        strategy = metadata.get('curve_shape_strategy')
        if strategy == 'center_crop' and not metadata.get('preserve_excess', False):
            return _crop_restore_shape(metadata)
        if strategy == 'resize' and not metadata.get('preserve_original', False):
            return tuple(metadata['working_shape'])
        return tuple(metadata['original_shape'])

    @staticmethod
    def _validate_processing_unfold_options(method, options):
        """Reject undo options that would discard a processed resize result."""
        traversal = _normalize_traversal_method(method)
        strategy = options.get('curve_shape_strategy', 'center_crop')
        if (
            traversal in _CURVE_TRAVERSAL_METHODS
            and isinstance(strategy, str)
            and strategy.lower() == 'resize'
            and options.get('preserve_original', False)
        ):
            raise ValueError(
                "unfold_kwargs cannot combine curve_shape_strategy='resize' "
                "with preserve_original=True during denoising or rank_scree: "
                "undo would return the saved original and discard the "
                "processed tensor. Use preserve_original=False to obtain "
                "the denoised resized tensor."
            )

    def rank_scree(self, method, ranks, domain='reciprocal',
                   unfold_domain=None, unfold_method='row_major',
                   unfold_kwargs=None, metric='relative_error',
                   plot=True, ax=None, log_y=False, show=True,
                   progress=True, return_reconstructions=False,
                   error_chunk_elements=1_000_000, **kwargs):
        """
        Run a rank sweep and plot final reconstruction quality for each rank.

        This method performs one complete denoising/decomposition run per rank.
        It is therefore much more expensive than a convergence plot from one
        denoise call. ``ranks`` may be a ``range``, tuple, list, NumPy array, or
        any iterable of positive numeric rank values. Nested rank values, such as
        ``[(2, 2, 2), (4, 4, 4)]`` for Tucker-style rank specifications, are
        also accepted. When unfolding is requested, the input is unfolded once
        for the whole sweep. For reversible traversals, errors are measured in
        unfolded order without constructing full refolded arrays unless
        ``return_reconstructions=True``. For a cropped or resized traversal,
        fit quality is measured on the tensor actually denoised, not on
        untouched excess pixels or the original pre-resize tensor.

        Parameters
        ----------
        method : str
            Name of a denoising method that accepts a ``rank`` argument.
        ranks : iterable
            Rank values to evaluate. Examples: ``range(1, 31)``,
            ``[1, 2, 4, 8]``, ``np.array([5, 10, 20])``.
        domain : {'real', 'reciprocal'} or None, optional
            Passed to :meth:`denoise`.
        unfold_domain : {'real', 'reciprocal', 'both'} or None, optional
            Passed to :meth:`denoise`.
        unfold_method : str, optional
            Passed to :meth:`denoise`.
        unfold_kwargs : dict or None, optional
            Additional unfolding arguments passed to :meth:`denoise`.
            Resize traversals must use ``preserve_original=False`` so undo
            returns the processed resized tensor rather than the saved input.
        metric : {'relative_error', 'residual_norm', 'fit'}, optional
            Quantity to plot on the y-axis.
        plot : bool, optional
            If True, create a Matplotlib scree/elbow plot.
        ax : matplotlib.axes.Axes or None, optional
            Existing axes for plotting. If None, a new figure is created.
        log_y : bool, optional
            If True, use a logarithmic y-axis.
        show : bool, optional
            If True, call ``plt.show()`` after plotting.
        progress : bool, optional
            If True, show a progress bar over ranks.
        return_reconstructions : bool, optional
            If True, include each reconstructed array in the returned results.
            This intentionally retains one full array per rank in memory.
        error_chunk_elements : int, optional
            Maximum elements per block when computing reconstruction norms.
            Defaults to one million; lower this to reduce temporary memory.
        **kwargs
            Keyword arguments passed to :meth:`denoise` for every rank.

        Returns
        -------
        dict
            Dictionary containing ranks, residual norms, relative errors, fit,
            and plotting objects.
        """
        if not isinstance(method, str) or not method:
            raise ValueError("method must be a non-empty string.")

        reserved = {
            'rank',
            'return_array',
            'return_decomposition',
            'return_errors',
        }
        conflicts = reserved.intersection(kwargs)
        if conflicts:
            conflict_text = ', '.join(sorted(conflicts))
            raise ValueError(
                f"Do not pass {conflict_text} to rank_scree. "
                "rank_scree controls these internally."
            )

        method_obj = getattr(self._denoise_engine.methods, method, None)
        if method_obj is None or method.startswith('_'):
            raise ValueError(
                f"No such denoising method '{method}'. Available methods are: "
                f"{', '.join(self.available_denoising_methods)}"
            )
        if 'rank' not in inspect.signature(method_obj).parameters:
            raise ValueError(
                f"Method '{method}' does not expose a rank parameter."
            )
        if (
            isinstance(error_chunk_elements, (bool, np.bool_))
            or not isinstance(error_chunk_elements, (Integral, np.integer))
            or error_chunk_elements <= 0
        ):
            raise ValueError("error_chunk_elements must be a positive integer.")
        error_chunk_elements = int(error_chunk_elements)

        rank_values = self._normalize_rank_sweep(ranks)
        rank_labels = tuple(self._rank_label(rank) for rank in rank_values)
        original = np.asarray(self.array)

        unfolded = None
        unfold_metadata = None
        unfolded_engine = None
        if unfold_domain is not None:
            if self.ndim != 4:
                raise ValueError(
                    "unfold_domain can only be used with 4D HyperData. "
                    "For 2D or 3D data, denoise applies the method directly."
                )
            if unfold_kwargs is None:
                unfold_kwargs = {}
            if not isinstance(unfold_kwargs, dict):
                raise ValueError("unfold_kwargs must be a dictionary or None.")
            self._validate_processing_unfold_options(
                unfold_method, unfold_kwargs,
            )
            unfolded, unfold_metadata = self.unfold(
                domain=unfold_domain,
                method=unfold_method,
                return_metadata=True,
                **unfold_kwargs,
            )
            unfolded_engine = _DenoiseEngine(unfolded.array, hyperdata_type=HyperData)

        comparison_input = original if unfolded is None else unfolded.array
        comparison_norm = self._rank_scree_block_norm(
            comparison_input, block_elements=error_chunk_elements,
        )
        if comparison_norm == 0:
            comparison_norm = np.nan

        iterator = rank_values
        if progress and len(rank_values) > 1:
            iterator = tqdm(rank_values, desc=f"{method} rank sweep")

        residual_norms = []
        relative_errors = []
        fits = []
        reconstructions = []

        for rank in iterator:
            reconstruction = None
            if unfolded is None:
                reconstruction = self.denoise(
                    method=method,
                    rank=rank,
                    domain=domain,
                    return_array=True,
                    **kwargs,
                )
                reconstruction = np.asarray(reconstruction)
                if reconstruction.shape != original.shape:
                    raise ValueError(
                        f"Rank {rank!r} returned shape {reconstruction.shape}, "
                        f"but expected {original.shape}. rank_scree requires "
                        "shape-preserving denoising."
                    )
                residual_norm = self._rank_scree_block_norm(
                    original, reconstruction,
                    block_elements=error_chunk_elements,
                )
            else:
                denoised_unfolded = self._apply_unfolded_denoiser(
                    unfolded_engine,
                    method,
                    unfolded.array.shape,
                    dict(kwargs, rank=rank),
                )
                residual_norm = self._rank_scree_block_norm(
                    unfolded.array,
                    denoised_unfolded,
                    block_elements=error_chunk_elements,
                )
                if return_reconstructions:
                    reconstruction = _unfold_array(
                        denoised_unfolded,
                        undo=True,
                        metadata=unfold_metadata,
                    )
            relative_error = residual_norm / comparison_norm
            fit = 1 - relative_error

            residual_norms.append(residual_norm)
            relative_errors.append(relative_error)
            fits.append(fit)
            if return_reconstructions:
                reconstructions.append(reconstruction)
            del reconstruction

        residual_norms = np.asarray(residual_norms, dtype=float)
        relative_errors = np.asarray(relative_errors, dtype=float)
        fits = np.asarray(fits, dtype=float)
        y_values, y_label = self._rank_scree_y_values(
            metric,
            relative_errors,
            residual_norms,
            fits,
        )

        if all(np.isscalar(rank) for rank in rank_values):
            x_values = np.asarray(rank_values, dtype=float)
            if np.all(np.equal(x_values, np.round(x_values))):
                x_values = x_values.astype(int)
            x_label = 'Rank'
            use_rank_tick_labels = False
        else:
            x_values = np.arange(1, len(rank_values) + 1)
            x_label = 'Rank configuration'
            use_rank_tick_labels = True

        figure = None
        if plot:
            if ax is None:
                figure, ax = plt.subplots(figsize=(7, 4))
            else:
                figure = ax.figure

            ax.plot(x_values, y_values, '-o')
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.set_title(f"{method} rank scree")
            ax.grid(True, alpha=0.3)
            if log_y:
                ax.set_yscale('log')
            if use_rank_tick_labels:
                ax.set_xticks(x_values)
                ax.set_xticklabels(rank_labels, rotation=45, ha='right')
            if show:
                plt.show()

        results = {
            'method': method,
            'ranks': rank_values,
            'rank_labels': rank_labels,
            'residual_norm': residual_norms,
            'relative_error': relative_errors,
            'errors': relative_errors,
            'fit': fits,
            'metric': metric,
            'comparison_shape': tuple(comparison_input.shape),
            'x': x_values,
            'y': y_values,
            'figure': figure,
            'ax': ax,
        }
        if return_reconstructions:
            results['reconstructions'] = tuple(reconstructions)

        return results


    @staticmethod
    def _plot_denoise_convergence(errors, method, ax=None, show=True):
        """Plot the history reported by one denoising run."""
        values = np.asarray(errors, dtype=float)
        if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError(
                f"Method '{method}' must return a nonempty, finite 1D error "
                "history for convergence plotting."
            )

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))
        # Tensor-Ring callbacks include the initial, pre-iteration error.
        first_iteration = 0 if method.startswith('tensor_ring_als') else 1
        iterations = np.arange(first_iteration, first_iteration + values.size)
        ax.plot(iterations, values, '-o', markersize=3)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Reported error')
        ax.set_title(f'{method} convergence')
        ax.grid(True, alpha=0.3)
        if show:
            plt.show()
        return ax

    def denoise(self, method, domain='reciprocal', unfold_domain=None,
                unfold_method='row_major', unfold_kwargs=None,
                return_array=False, convergence_plot=False,
                convergence_ax=None, convergence_show=True, **kwargs):
        """
        Denoise this dataset and return a new :class:`HyperData` object.

        Parameters
        ----------
        method : str
            Name of a method available in ``available_denoising_methods``.
        domain : {'real', 'reciprocal'} or None, optional
            Coordinate domain used for denoising 4D data. ``'real'`` selects
            axes 0 and 1, while ``'reciprocal'`` selects axes 2 and 3.
            Axis-aware methods such as ``median`` operate on those axes in one
            whole-array call; methods that require individual 2D images remain
            slice-wise. Use ``domain=None`` to apply a method directly to the
            whole array.
            For 2D and 3D data, methods are applied directly to the whole
            array regardless of domain.
        unfold_domain : {'real', 'reciprocal', 'both'} or None, optional
            Domain to unfold before denoising. If provided for 4D data, the
            data are unfolded, denoised as a whole lower-dimensional array, and
            then refolded automatically.
        unfold_method : str, optional
            Traversal method passed to :meth:`unfold` during generic
            unfold-denoise-refold routing. A 3D volume filter treats the
            traversal index as one spatial axis, which cannot preserve every
            neighbor relationship of the original 2D coordinate grid.
        unfold_kwargs : dict or None, optional
            Additional keyword arguments passed to :meth:`unfold`, such as
            ``curve_shape_strategy`` or ``preserve_excess``.
            A non-preserving crop or resize may return a smaller or resized
            4D dataset; its calibration is updated for that geometry.
            ``preserve_original=True`` is not supported with resize here,
            because undo would discard the denoising result.
        return_array : bool, optional
            If True, return the denoised ``ndarray`` instead of wrapping it in a
            new ``HyperData`` object.
        convergence_plot : bool, optional
            Plot the method's reported per-iteration errors from this same
            denoising run. Requires a method with ``return_errors`` support.
            Plotting does not change the default reconstruction-only return.
        convergence_ax : matplotlib.axes.Axes or None, optional
            Existing axes for the convergence plot. Only used when
            ``convergence_plot=True``.
        convergence_show : bool, optional
            Call ``plt.show()`` for the convergence plot. Set False to compose
            or save the figure yourself through ``convergence_ax``.
        **kwargs
            Keyword arguments passed to the selected denoising method.
            ``return_decomposition=True`` retains the method's existing
            auxiliary return type for direct denoising. It is not supported
            with slice-wise 4D routing or automatic unfolding.
            For methods supporting ``return_errors=True``, return
            ``(reconstruction, convergence_errors)``. Use ``domain=None``
            or ``unfold_domain`` for 4D data; separate 2D slices do not have
            one shared convergence history.
            The plotted history is the selected method's reported error,
            not a separately calculated residual; its definition may differ
            between methods. Tensor-Ring histories include iteration zero.

        Returns
        -------
        HyperData or ndarray, or tuple
            Denoised data. By default this is a new ``HyperData`` object that
            preserves this object's calibration metadata. With
            ``return_errors=True``, the first tuple element is the same
            reconstruction and the second is TensorLy's error sequence.

        Examples
        --------
        >>> denoised = my_dataset.denoise(
        ...     method='median',
        ...     domain='reciprocal',
        ...     window_size=3,
        ... )
        >>> denoised = my_dataset.denoise(
        ...     method='some_3d_method',
        ...     unfold_domain='real',
        ...     unfold_method='meander-4',
        ... )
        >>> denoised = my_dataset.denoise(
        ...     method='some_whole_array_method',
        ...     domain=None,
        ... )
        >>> denoised, errors = my_dataset.denoise(
        ...     method='parafac', rank=5, return_errors=True,
        ... )
        >>> denoised = my_dataset.denoise(
        ...     method='parafac', rank=5, convergence_plot=True,
        ... )
        """
        if not isinstance(method, str) or not method:
            raise ValueError("method must be a non-empty string.")

        requested_errors = bool(kwargs.get('return_errors', False)) and not bool(
            kwargs.get('return_decomposition', False)
        )
        settings = dict(method=method, domain=domain, options=kwargs)
        if unfold_domain is not None:
            settings.update(unfold_domain=unfold_domain, unfold_method=unfold_method,
                            unfold_kwargs=unfold_kwargs)
        if convergence_ax is not None and not convergence_plot:
            raise ValueError("convergence_ax requires convergence_plot=True.")
        if convergence_plot:
            if kwargs.get('return_decomposition', False):
                raise ValueError(
                    "convergence_plot requires return_decomposition=False."
                )
            numerical_method = _DenoiseEngine(self.array, hyperdata_type=HyperData)._resolve_method(method)
            if 'return_errors' not in inspect.signature(numerical_method).parameters:
                raise ValueError(
                    f"Method '{method}' does not report per-iteration errors; "
                    "convergence_plot is unavailable."
                )
            kwargs = {**kwargs, 'return_errors': True}

        if unfold_domain is not None:
            if self.ndim != 4:
                raise ValueError(
                    "unfold_domain can only be used with 4D HyperData. "
                    "For 2D or 3D data, denoise applies the method directly."
                )
            if unfold_kwargs is None:
                unfold_kwargs = {}
            if not isinstance(unfold_kwargs, dict):
                raise ValueError("unfold_kwargs must be a dictionary or None.")
            self._validate_processing_unfold_options(
                unfold_method, unfold_kwargs,
            )
            if kwargs.get('return_decomposition', False):
                raise ValueError(
                    "Automatic unfold-denoise-refold requires a single "
                    "reconstruction; use return_decomposition=False."
                )

            unfolded, unfold_metadata = self.unfold(
                domain=unfold_domain,
                method=unfold_method,
                return_metadata=True,
                **unfold_kwargs,
            )

            if kwargs.get('mask') is not None:
                mask = np.asarray(kwargs['mask'])
                if mask.shape == self.shape:
                    mask_options = dict(unfold_kwargs)
                    mask_options['preserve_excess'] = False
                    mask_options['preserve_original'] = False
                    mask_options['plot_traversal'] = False
                    mask_options['warn_on_crop'] = False
                    if mask_options.get('curve_shape_strategy') == 'resize':
                        mask_options['resize_method'] = 'nearest'
                        if mask.dtype == np.dtype('bool'):
                            mask = mask.astype(np.uint8)
                    mask = HyperData(mask).unfold(
                        domain=unfold_domain, method=unfold_method,
                        **mask_options,
                    ).array
                elif mask.shape != unfolded.shape:
                    raise ValueError(
                        "mask must match the original 4D data or the "
                        f"unfolded shape {unfolded.shape}; got {mask.shape}."
                    )
                kwargs = {**kwargs, 'mask': mask}

            denoised_unfolded = self._apply_unfolded_denoiser(
                _DenoiseEngine(unfolded.array, hyperdata_type=HyperData),
                method,
                unfolded.array.shape,
                kwargs,
            )
            return_errors = bool(kwargs.get('return_errors', False))
            if return_errors:
                denoised_unfolded, errors = denoised_unfolded
            refolded = _unfold_array(
                denoised_unfolded,
                undo=True,
                metadata=unfold_metadata,
            )
            result = self._finalize_denoise_result(
                refolded,
                method=method,
                return_array=return_array,
                expected_shape=self._expected_denoised_refold_shape(
                    unfold_metadata,
                ),
                spawn_kwargs=dict(unfold_metadata['restore_geometry'], operation='denoise',
                                  parameters=dict(settings, unfolded_shape=unfolded.shape)),
            )
            if convergence_plot:
                self._plot_denoise_convergence(
                    errors, method, ax=convergence_ax, show=convergence_show,
                )
            return (result, errors) if requested_errors else result

        engine = _DenoiseEngine(self.array, hyperdata_type=HyperData)
        denoised = engine.apply(
            method=method,
            domain=domain,
            **kwargs,
        )
        return_errors = bool(kwargs.get('return_errors', False)) and not bool(
            kwargs.get('return_decomposition', False)
        )
        if return_errors:
            denoised, errors = engine.split_reconstruction_errors(denoised, method)
        result = self._finalize_denoise_result(
            denoised,
            method=method,
            return_array=return_array,
            allow_auxiliary=bool(kwargs.get('return_decomposition', False)),
            spawn_kwargs=dict(operation='denoise', parameters=settings),
        )
        if convergence_plot:
            self._plot_denoise_convergence(
                errors, method, ax=convergence_ax, show=convergence_show,
            )
        return (result, errors) if requested_errors else result


    @staticmethod
    def _center_crop_notice(metadata):
        """Describe coordinates excluded from a center-crop unfolding."""
        if metadata.get('curve_shape_strategy') != 'center_crop':
            return None

        domain = metadata['domain']
        domains = ('real', 'reciprocal') if domain == 'both' else (domain,)
        coverage = []
        has_excess = False
        for selected_domain in domains:
            prefix = f'{selected_domain}_' if domain == 'both' else ''
            grid = metadata[f'{prefix}traversal_shape']
            crop = metadata[f'{prefix}crop_slices']
            included = len(metadata[f'{prefix}kept_indices'])
            excluded = len(metadata[f'{prefix}excess_indices'])
            has_excess |= excluded > 0
            coverage.append(
                f"{selected_domain}-space: {included}/{grid[0] * grid[1]} "
                f"coordinates included (centered y[{crop['y'][0]}:{crop['y'][1]}], "
                f"x[{crop['x'][0]}:{crop['x'][1]}]); {excluded} excluded"
            )

        if not has_excess:
            return None
        if metadata['preserve_excess']:
            outcome = (
                "Excluded values are saved in metadata and restored unchanged "
                "by undo=True; operations on the unfolded tensor do not "
                "affect them."
            )
        else:
            outcome = (
                "preserve_excess=False does not save excluded values; "
                "undo=True returns only the cropped tensor."
            )
        return (
            f"Center-crop unfolding with method='{metadata['method']}' excludes "
            "coordinates from the unfolded tensor: "
            f"{'; '.join(coverage)}. {outcome}"
        )

    def unfold(self, domain='real', method='row_major',
               curve_shape_strategy='center_crop', preserve_excess=True,
               resize_side=None, resize_side_mode='nearest',
               resize_method='linear', preserve_original=False,
               undo=False, metadata=None, original_shape=None,
               return_metadata=False, plot_traversal=False, plot_kwargs=None,
               warn_on_crop=True):
        """
        Unfold or restore a 4D-STEM tensor using explicit domain/method choices.

        The tensor convention is ``(Ry, Rx, Ky, Kx)``. ``domain`` controls which
        coordinate grid is unfolded, while ``method`` controls the coordinate
        traversal or axis alignment strategy.

        Parameters
        ----------
        domain : {'real', 'reciprocal', 'both'}, optional
            Coordinate domain to unfold. ``'real'`` produces a stack of
            diffraction patterns, ``'reciprocal'`` produces a stack of
            real-space images along the last axis, and ``'both'`` produces a
            2D matrix.
        method : str, optional
            Traversal or axis-alignment method. Supported traversal methods are
            ``'row_major'``, ``'serpentine'``, ``'spiral'``,
            ``'diagonal_zigzag'``, ``'hilbert'``, ``'morton'``/``'z_order'``,
            ``'peano'``, ``'peano_meander'``, ``'meander-4'``, and
            ``'meander-5'``. ``'moore'`` is reserved and currently raises
            ``NotImplementedError``. ``coordinate_aligned`` is supported for
            ``domain='real'`` and ``domain='reciprocal'`` only.
        curve_shape_strategy : {'center_crop', 'resize'}, optional
            How compatible curve/block methods handle incompatible shapes.
            ``'center_crop'`` unfolds the centered compatible square or
            block-meander rectangle.
            ``'resize'`` first resizes the selected traversal domain to a
            compatible square. ``meander-4`` and ``meander-5`` currently support
            center-crop only.
        preserve_excess : bool, optional
            For center-crop curve methods, store cropped-out values in metadata
            so undo can reconstruct the original full tensor exactly. This
            consumes space proportional to the excluded data. Value-only
            operations on an unfolded object leave excluded values unchanged.
        warn_on_crop : bool, optional
            Warn when center-cropping excludes coordinates from the unfolded
            tensor. The warning reports the selected region and whether undo
            can restore the excluded values. Set False for an intentional crop.
        resize_side : int or None, optional
            Explicit compatible side length for resize mode. Hilbert, Morton,
            Z-order, and Moore require powers of 2; Peano requires powers of 3.
            ``meander-4`` and ``meander-5`` do not use this parameter.
        resize_side_mode : {'nearest', 'downsample', 'upsample'}, optional
            How to choose a compatible side when ``resize_side`` is omitted.
        resize_method : {'linear', 'nearest', 'area'}, optional
            Method passed to :meth:`resize` in resize mode.
        preserve_original : bool, optional
            For resize mode, store the original tensor in metadata so undo can
            reconstruct it exactly. This requires one full-tensor copy;
            otherwise undo returns the resized tensor. Shape-preserving
            operations share the stored read-only values rather than copying
            them again. ``metadata['preserved_values_nbytes']`` reports their
            total size.
        undo : bool, optional
            If True, restore an unfolded object using ``metadata`` or this
            object's attached ``unfold_metadata``. If no metadata is available,
            row-major undo is supported using ``original_shape`` or square-grid
            inference.
        metadata : dict or None, optional
            Metadata returned by a previous unfolding. Required for undo unless
            this object already has attached metadata, or the requested undo can
            be handled as row-major using ``original_shape``.
        original_shape : tuple or None, optional
            Shape used for metadata-less row-major undo. The full
            ``(Ry, Rx, Ky, Kx)`` shape is always accepted. For 3D
            ``domain='real'`` stacks, ``(Ry, Rx)`` is also accepted and
            ``(Ky, Kx)`` is taken from the stack. For 3D
            ``domain='reciprocal'`` stacks, ``(Ky, Kx)`` is also accepted and
            ``(Ry, Rx)`` is taken from the stack.
        return_metadata : bool, optional
            If True, return ``(result, metadata)``.
        plot_traversal : bool, optional
            Plot the selected traversal when unfolding. For ``domain='both'``,
            show separate real- and reciprocal-space paths. Not available for
            ``undo=True`` or ``method='coordinate_aligned'``.
        plot_kwargs : dict or None, optional
            Options passed to :func:`plot_traversals`, except ``method``, which
            always matches this unfolding. By default ``grid_shape`` is the
            actual traversal grid (after any resize). Set ``grid_shape`` for a
            smaller preview; that figure may differ from the exact path used
            on the data. Other options include ``cmap``, ``linewidth``,
            ``show_grid``, ``mark_endpoints``, ``ncols``, and ``show``.
            ``show=False`` leaves the figure open without displaying it.

        Returns
        -------
        HyperData or tuple[HyperData, dict]
            New object containing the unfolded or restored data. The original
            object is not modified. Undo restores the beam center, axis
            calibration, R/Q relationship and transformed coordinates for
            the returned shape. For non-preserved crops or resizes these
            describe the smaller or resampled data, not the original grid.

        Examples
        --------
        >>> original = np.arange(2*3*4*5).reshape(2, 3, 4, 5)
        >>> hd = HyperData(original)
        >>> unfolded, meta = hd.unfold(domain='real',
        ...                            method='hilbert',
        ...                            preserve_excess=True,
        ...                            return_metadata=True)
        >>> restored = unfolded.unfold(undo=True)
        >>> np.array_equal(restored.array, original)
        True
        >>> restored = HyperData(unfolded.array).unfold(undo=True, metadata=meta)
        >>> np.array_equal(restored.array, original)
        True
        >>> restored = HyperData(unfolded.array).unfold(
        ...     undo=True,
        ...     domain='real',
        ...     original_shape=original.shape,
        ... )
        >>> preview = hd.unfold(
        ...     method='hilbert', plot_traversal=True,
        ...     plot_kwargs={'grid_shape': (16, 16), 'cmap': 'viridis'},
        ... )
        """
        if not isinstance(plot_traversal, (bool, np.bool_)):
            raise TypeError("plot_traversal must be a boolean.")
        if not isinstance(warn_on_crop, (bool, np.bool_)):
            raise TypeError("warn_on_crop must be a boolean.")
        if plot_kwargs is not None and not isinstance(plot_kwargs, dict):
            raise TypeError("plot_kwargs must be a dictionary or None.")
        if plot_kwargs and not plot_traversal:
            raise ValueError("Set plot_traversal=True to use plot_kwargs.")
        if plot_traversal and undo:
            raise ValueError("plot_traversal is only available when unfolding, not undoing.")

        plot_options = dict(plot_kwargs or {})
        if plot_traversal:
            if 'method' in plot_options:
                raise ValueError("plot_kwargs cannot override the unfolding method.")
            valid_plot_options = {
                'grid_shape', 'ncols', 'cmap', 'linewidth',
                'show_grid', 'mark_endpoints', 'show',
            }
            unknown_options = set(plot_options) - valid_plot_options
            if unknown_options:
                raise TypeError(
                    f"Unknown plot_kwargs: {', '.join(sorted(unknown_options))}."
                )

        if undo:
            if metadata is None:
                metadata = getattr(self, 'unfold_metadata', None)

            restored, metadata = _unfold_array(
                self.array,
                domain=domain,
                method=method,
                undo=True,
                metadata=metadata,
                original_shape=original_shape,
                return_metadata=True,
            )
            result = self._spawn(
                restored, **metadata.get('restore_geometry', {}), operation='unfold',
                parameters=dict(undo=True, domain=metadata.get('domain'), method=metadata.get('method')),
            )
            result.unfold_metadata = None

            if return_metadata:
                return result, metadata
            return result

        domain, method = _normalize_unfold_request(domain=domain, method=method)
        if plot_traversal and method == 'coordinate_aligned':
            raise ValueError(
                "coordinate_aligned rearranges axes, so it has no 2D traversal to plot."
            )
        if not isinstance(curve_shape_strategy, str):
            raise ValueError("curve_shape_strategy must be a string.")
        curve_shape_strategy = curve_shape_strategy.lower()
        working = self
        original_values = None

        if method in _CURVE_TRAVERSAL_METHODS and curve_shape_strategy == 'resize':
            if domain == 'both':
                real_side = _select_resize_side(
                    self.shape[:2],
                    method,
                    resize_side=resize_side,
                    resize_side_mode=resize_side_mode,
                )
                reciprocal_side = _select_resize_side(
                    self.shape[2:4],
                    method,
                    resize_side=resize_side,
                    resize_side_mode=resize_side_mode,
                )
                working = working.resize(
                    (real_side, real_side),
                    domain='real',
                    method=resize_method,
                )
                working = working.resize(
                    (reciprocal_side, reciprocal_side),
                    domain='reciprocal',
                    method=resize_method,
                )
            elif domain == 'real':
                side = _select_resize_side(
                    self.shape[:2],
                    method,
                    resize_side=resize_side,
                    resize_side_mode=resize_side_mode,
                )
                working = working.resize(
                    (side, side),
                    domain='real',
                    method=resize_method,
                )
            elif domain == 'reciprocal':
                side = _select_resize_side(
                    self.shape[2:4],
                    method,
                    resize_side=resize_side,
                    resize_side_mode=resize_side_mode,
                )
                working = working.resize(
                    (side, side),
                    domain='reciprocal',
                    method=resize_method,
                )

            if preserve_original:
                original_values = self.array

        unfolded, metadata = _unfold_array(
            working.array,
            domain=domain,
            method=method,
            curve_shape_strategy=curve_shape_strategy,
            preserve_excess=preserve_excess,
            resize_side=resize_side,
            resize_side_mode=resize_side_mode,
            resize_method=resize_method,
            preserve_original=preserve_original,
            original_shape=self.shape,
            original_values=original_values,
            return_metadata=True,
        )
        metadata['detector_axes'] = self.axis_names[-2:]
        metadata['restore_geometry'] = self._unfold_restore_geometry(metadata, working)
        # Only a real-space traversal leaves full diffraction patterns on the last axes.
        if metadata['representation'] == 'real_stack':
            result = working._spawn(unfolded)
        else:
            result = working._spawn(unfolded, polar_metadata=None, cepstral_metadata=None,
                                    center_beam_metadata=None)
        result.unfold_metadata = metadata
        result._history = self._history
        result._record_change('unfold', {key: metadata[key] for key in (
            'domain', 'method', 'curve_shape_strategy', 'preserve_excess',
            'preserve_original', 'resized_shape', 'resize_method', 'crop_slices',
        ) if key in metadata})

        if warn_on_crop:
            notice = self._center_crop_notice(metadata)
            if notice is not None:
                warnings.warn(notice, UserWarning, stacklevel=2)

        if plot_traversal:
            preview_shape = plot_options.pop('grid_shape', None)
            show_plot = plot_options.pop('show', True)
            domains_to_plot = ('real', 'reciprocal') if domain == 'both' else (domain,)
            for plotted_domain in domains_to_plot:
                axis_slice = slice(0, 2) if plotted_domain == 'real' else slice(2, 4)
                grid_shape = tuple(working.shape[axis_slice])
                plotted_shape = grid_shape if preview_shape is None else preview_shape
                fig, _ = plot_traversals(
                    method, grid_shape=plotted_shape, show=False, **plot_options,
                )
                title = f"{plotted_domain.capitalize()}-space traversal"
                if preview_shape is not None:
                    title += f" preview (data grid {grid_shape[0]}x{grid_shape[1]})"
                else:
                    original_grid = tuple(self.shape[axis_slice])
                    if original_grid != grid_shape:
                        title += (
                            f" (resized from {original_grid[0]}x{original_grid[1]}"
                            f" to {grid_shape[0]}x{grid_shape[1]})"
                        )
                fig.suptitle(title)
            if show_plot:
                plt.show()

        if return_metadata:
            return result, metadata
        return result


    def reshape(self, *shape, order='C', return_array=False):
        """
        Reshape the array in NumPy order, preserving only compatible geometry.

        Use this for a known row-major scan layout. Use ``unfold(undo=True)``
        for stored traversals instead: a reshape does not undo permutations.
        Changing the last two dimensions discards detector calibration and
        any beam, R/Q, polar or cepstral geometry. Changing one 2D scan grid
        to another clears its spacing and origin. The result can share memory
        with the input; use ``copy()`` for an independent buffer.

        Parameters
        ----------
        *shape : int or tuple
            Target shape, either as separate dimensions or as one tuple. NumPy's
            ``-1`` inference is supported.
        order : {'C', 'F', 'A'}, optional
            Reshape order passed to ``numpy.reshape``. The default ``'C'`` is
            Python/NumPy row-major order.
        return_array : bool, optional
            If True, return the reshaped ndarray instead of a ``HyperData``.

        Examples
        --------
        >>> folded = HyperData(stack).reshape(Ry, Rx, Ky, Kx)
        >>> stack = HyperData(folded.array).reshape(Ry * Rx, Ky, Kx)
        """
        if len(shape) == 1 and isinstance(shape[0], (tuple, list, np.ndarray)):
            shape = tuple(shape[0])
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in shape):
            raise TypeError("HyperData.reshape requires integer dimensions.")
        new_shape = tuple(map(int, shape))

        if len(new_shape) < 2:
            raise ValueError("HyperData.reshape requires at least 2 dimensions.")
        if not isinstance(order, str):
            raise ValueError("order must be a string accepted by numpy.reshape.")

        try:
            reshaped = np.reshape(self.array, new_shape, order=order)
        except ValueError as exc:
            raise ValueError(
                f"Cannot reshape HyperData from {self.shape} to {new_shape}: {exc}"
            ) from exc

        if return_array:
            return reshaped
        if reshaped.shape == self.shape:
            return self._spawn(reshaped, preserve_unfold=True, operation='reshape', parameters=dict(order=order))
        if self.unfold_metadata is not None:
            raise ValueError(
                "Use unfold(undo=True) before reshaping a stored traversal, "
                "or return_array=True for raw NumPy order."
            )
        geometry = {}
        if reshaped.shape[-2:] != self.pattern_shape:
            geometry.update(reciprocal_units=None, reciprocal_conv_factor=None,
                            center_beam_metadata=None, polar_metadata=None,
                            cepstral_metadata=None, rq_calibration=None)
        if self.ndim == reshaped.ndim == 4 and reshaped.shape[:2] != self.real_shape:
            geometry.update(real_units=None, real_conv_factor=None, real_origin=(0., 0.),
                            rq_calibration=None)
        return self._spawn(reshaped, **geometry, operation='reshape', parameters=dict(order=order))

    def swap_domains(self):
        """Return a transposed Cartesian scan with the two axis pairs exchanged.

        The result is a ``HyperData`` view, not a Fourier transform. Domain
        calibrations are exchanged where representable, R/Q is inverted,
        and the old scan origin and beam are not reused on the new axes.
        """
        if self.ndim != 4 or self.is_polar or self.is_cepstral:
            raise ValueError("swap_domains requires a Cartesian 4D scan.")
        swapped_data = self.array.transpose(2, 3, 0, 1)
        reciprocal_factor = self.real_conv_factor
        reciprocal_units = self.real_units
        if reciprocal_factor is not None:
            y_step, x_step = _real_spacing_pair(reciprocal_factor)
            if y_step > 0 and np.isclose(y_step, x_step, atol=0, rtol=1e-12):
                reciprocal_factor = y_step
            else:
                reciprocal_factor = None
                reciprocal_units = None
                warnings.warn(
                    "swap_domains cleared signed or anisotropic real-space "
                    "calibration because reciprocal-space calibration is "
                    "positive scalar-only.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return self._spawn(
            swapped_data,
            operation='swap_domains',
            real_units=self.reciprocal_units,
            real_conv_factor=self.reciprocal_conv_factor,
            real_origin=(0.0, 0.0),
            reciprocal_units=reciprocal_units,
            reciprocal_conv_factor=reciprocal_factor,
            center_beam_metadata=None,
            rq_calibration=(
                RQCalibration.from_matrix(self.rq_calibration.inverse_matrix, source='domain_swap')
                if self.rq_calibration is not None else None
            ),
        )
    
    
    def preview_alignment(self, *, n_samples=25, working_memory_mb=None, **alignment_options):
        """Inspect candidate beam fits before processing a complete scan.

        Sample up to ``n_samples`` positions across the scan or stack. Accepts
        the same fit and rejection options as :meth:`alignment`. The default
        is COM. Use ``method='disk', radius_range=(2, 10)`` for a radius
        search. The reference reduction uses only the sampled patterns;
        pass the same ``radius_reference_dp`` to both methods to fix it.
        No interpolation or refinement iterations are performed. The memory
        budget is in MiB and includes the stored sample.

        Returns
        -------
        AlignmentPreview
            Use ``preview.show()`` for overlays. The estimated crop may shrink
            on the full scan if it contains more extreme displacements.
        """
        _require_pattern_axes(self.axis_names, 'preview_alignment')
        return _preview_alignment(
            self.array, self._coordinate_metadata(), n_samples=n_samples,
            working_memory_mb=working_memory_mb, **alignment_options,
        )

    def alignment(self, r_center=5, iterations=1,
                  center=None, method='com', search_radius=None,
                  enforce_square=False, fit_radius=False, radius_range=None,
                  radius_step=1, radius_operation='mean',
                  radius_reference_dp=None, template='disk',
                  trench_width=1.0, kernel_amp=1.0, trench_amp=-0.5,
                  gaussian_sigma=None, *, progress=True, return_diagnostics=False,
                  reject_outliers=False, outlier_sigma=5.0, min_score=None, refinement='auto'):
        """
        Align a 3D stack or 4D scan using the direct beam in each pattern.

        Parameters
        ----------
        r_center : float
            Radius of the central peak or disk in pixels.
        iterations : int
            Number of alignment refinement passes. For ``method='disk'`` or
            ``method='template'``, the first pass crops and aligns to a common
            output shape; additional passes re-fit the center on the aligned
            stack and apply residual subpixel shifts.
        center : (Ky, Kx), 'midpoint' or None
            Reference center in pixels. Defaults to the current beam center
            or the geometric midpoint. ``'midpoint'`` ignores stored metadata. When
            ``fit_radius=True`` or ``radius_range`` is provided, this center is
            refined on the representative diffraction pattern before aligning
            individual diffraction patterns.
        method : {'com', 'disk', 'template'}
            ``'com'`` uses the original center-of-mass workflow. ``'disk'`` or
            ``'template'`` uses circular template matching, centered cropping,
            and a final affine subpixel shift.
        template : {'disk', 'negative_trench', 'gaussian'}
            Template used by the template-matching workflow. ``'disk'`` is the
            historical behavior: a filled circular disk, mean-subtracted and
            normalized. ``'negative_trench'`` uses a positive disk surrounded
            by a negative ring. ``'gaussian'`` uses a centered 2D Gaussian.
        search_radius : float or None
            Maximum disk-center translation, in pixels, around the current
            reference center. During reference fitting, the search is centered
            on ``center``. After the representative disk center is found, the
            same radius is centered on that fitted reference center for all
            per-pattern template matching. If None, the full diffraction
            pattern is searched. This is a translation search radius, not a
            radius-range search for the disk size.
        enforce_square : bool
            If True, force the disk-template output to satisfy ``ky == kx``.
        fit_radius : bool
            If True, estimate the best disk-template radius from a
            representative diffraction pattern before aligning all diffraction
            patterns.
        radius_range : tuple or sequence or None
            Providing candidate radii enables radius fitting. Two values are
            interpreted as ``(r_min, r_max)`` and sampled by ``radius_step``
            (up to 100,000 candidates).
            A longer sequence is used directly as the candidate radii. If None,
            a local radius search around ``r_center`` is used.
        radius_step : float
            Step size for two-value ``radius_range`` searches.
        radius_operation : str
            Operation passed to ``get_dp(operation=...)`` to build the
            representative diffraction pattern used for radius fitting when
            ``radius_reference_dp`` is not provided.
        radius_reference_dp : array-like or data object, optional
            Direct 2D diffraction pattern used as the representative pattern
            for disk-radius fitting. This can be a plain ``ndarray`` or an
            object with an ``.array`` attribute, such as ``ReciprocalSpace``.
            The shape must match the reciprocal-space shape ``(ky, kx)``.
            Providing this parameter implies radius fitting and bypasses
            ``radius_operation`` for the reference pattern.
        trench_width : float
            Width of the negative ring used by ``template='negative_trench'``.
        kernel_amp : float
            Amplitude of the positive disk for ``template='negative_trench'``.
        trench_amp : float
            Amplitude of the surrounding trench for
            ``template='negative_trench'``. Negative values are usually useful.
        gaussian_sigma : float or None
            Standard deviation for ``template='gaussian'``. If None, defaults
            to half the candidate radius. A fixed sigma requires a fixed
            radius: otherwise every Gaussian template would be identical.
        progress : bool, optional
            Show progress during alignment. Set False for batch processing.
        return_diagnostics : bool
            Return ``(aligned, diagnostics)``. Use ``diagnostics.show()`` to
            inspect displacements, match quality, flags and the common crop.
        reject_outliers : bool
            Exclude unusual fitted positions from the crop and center
            statistics. Default False: real motion may be unusual. Rejected
            patterns are retained, shifted using the median accepted center
            and not refined. A poor fit cannot be recovered this way.
        outlier_sigma : float
            For at least four usable fits, flag distances from the coordinate
            median above median distance plus ``max(1, 1.4826 * sigma * MAD)``
            pixels. MAD is the median absolute deviation of the distances.
        min_score : float or None
            Optional normalized correlation threshold in [-1, 1] for disk
            templates. Lower scores are excluded before outlier detection
            even when ``reject_outliers=False``. Not applicable to COM.
        refinement : {'auto', 'quadratic', 'centroid'}
            Subpixel location of a template-correlation maximum. The default
            uses a weighted centroid below radius 3 px and a local quadratic
            otherwise. Choose ``'quadratic'`` to try a surface fit even for
            small smooth peaks, or ``'centroid'`` for a weighted centroid
            at every radius. Invalid quadratic maxima fall back to centroid.
            Applies to the reference and every pattern, including refits.
            This is independent of ``iterations``. COM uses neither choice.

        Returns
        -------
        HyperData or (HyperData, AlignmentDiagnostics)
            A new aligned dataset with the same scan axes and updated beam
            metadata. Missing fits do not restrict the common crop. Such
            patterns use the reference location, are excluded from center
            statistics and counted in ``center_beam_metadata['missing_fit_count']``.
            Rejected measurements are counted separately. If no beam can be
            used, alignment raises ValueError. See also :meth:`preview_alignment`.

        Notes
        -----
        ``method='com'`` is useful when the center beam is compact, bright,
        roughly isolated, and its center of mass is a stable estimate. Gaussian
        template matching is useful when the central beam is more peak-like or
        blobby than disk-like. Negative trench template matching is better when
        the central beam is disk-like with a clear edge, especially when the
        local background is sloped or slowly varying.

        Normalized correlation scores the best integer position, before
        subpixel refinement. Check ``diagnostics.quadratic_mask`` to see
        which initial fits used the quadratic solver. The fitted radius
        describes the best sampled template, not an independently calibrated
        physical beam edge. Both center refinement and correlation are local
        when ``search_radius`` is specified.

        Neighboring equal maxima in one 2-by-2 pixel area are refined
        together. For tied maxima farther apart, prefer the closest to
        the search center and break remaining ties in row-major order.
        Check ``diagnostics.ambiguous_mask`` and ``reference_ambiguous``:
        these warn about numerical ties, not all competing diffraction spots.

        When fitting the radius, check ``center_beam_metadata`` for
        ``radius_sample_bounds_px`` and ``radius_fit_position``. The latter
        is ``'lower'``, ``'upper'``, ``'interior'`` or ``'single'`` for one
        distinct sampled radius. An endpoint is a reason to inspect the
        reference and radius range, not to expand the translation search:
        a different bright spot can also match the template.
        """

        _require_pattern_axes(self.axis_names, 'alignment')
        if not isinstance(progress, (bool, np.bool_)):
            raise TypeError('progress must be boolean.')
        plan = _Alignment(
            self.shape, self.dtype, self._coordinate_metadata(),
            r_center=r_center, iterations=iterations, center=center, method=method,
            search_radius=search_radius, enforce_square=enforce_square,
            fit_radius=fit_radius, radius_range=radius_range, radius_step=radius_step,
            radius_operation=radius_operation, radius_reference_dp=radius_reference_dp,
            template=template, trench_width=trench_width, kernel_amp=kernel_amp,
            trench_amp=trench_amp, gaussian_sigma=gaussian_sigma,
            return_diagnostics=return_diagnostics, reject_outliers=reject_outliers,
            outlier_sigma=outlier_sigma, min_score=min_score, refinement=refinement,
        )
        plan.configure(lambda operation: self.get_dp(operation=operation))
        centers = None
        if plan.method == 'disk' or plan.collect:
            centers = plan.measure(self.array)
            plan.plan_crop()
        aligned = plan.apply(self.array, centers, progress=progress)
        return plan.result(self._spawn(aligned, center_beam_metadata=plan.metadata(),
                                       operation='alignment', parameters=plan.parameters()))

    def rotate_dps(self, angle, units='deg', order=3, *, center=None,
                   reshape=True, progress=True):
        """
        Rotate every diffraction pattern by a common angle.

        Cartesian diffraction patterns are spatially rotated on their last two
        axes. Polar patterns are rotated by periodically shifting the angular
        axis, so values crossing either edge re-enter at the opposite edge
        according to the 0/360-degree periodic boundary.

        Positive angles follow the SciPy convention and rotate Cartesian
        patterns counterclockwise. The polar transform stores increasing theta
        clockwise along the last array axis, so the equivalent positive
        rotation shifts polar columns toward lower indices.

        Parameters
        ----------
        angle : float
            Rotation angle shared by all diffraction patterns.
        units : {'deg', 'rad'}, optional
            Units of ``angle``. Common degree/radian name variants are accepted.
        order : int, optional
            Spline interpolation order from 0 to 5. This is used by Cartesian
            rotation and by non-integer polar column shifts. Integer polar
            shifts use an exact periodic roll and do not interpolate. For
            interpolated rotations, integer input is promoted to floating
            point so fractional intensities are not rounded away.
        center : (Ky, Kx), 'midpoint' or None
            Pivot in absolute pixels. None chooses the current beam or the
            subpixel image midpoint. ``'midpoint'`` ignores the beam. Polar
            data always rotate about the origin selected in ``to_polar``.
        reshape : bool, default True
            Expand the Cartesian canvas to accommodate the rotated pattern.
            False keeps the original shape and pixel pivot, trimming corners.
            Polar arrays retain their shape in either case.
        progress : bool, default True
            Show a single progress bar for interpolated patterns.

        Returns
        -------
        HyperData
            Rotated data with calibration and polar metadata preserved.
        """
        if self.ndim not in (3, 4):
            raise ValueError(
                "'rotate_dps' only supports 3D stacks of diffraction patterns "
                "or 4D-STEM datasets."
            )
        _require_pattern_axes(self.axis_names, 'rotate_dps')
        degrees, shape, matrix, offset = _rotation_plan(
            self.pattern_shape, self._coordinate_metadata(), angle, units,
            order, center, reshape,
        )
        if self.is_polar and (isinstance(offset, int) or order == 0):
            # Nearest sampling at a half sample chooses the larger source index.
            shift = -int(np.floor(-offset + .5))
            new_data = np.roll(self.array, shift=shift, axis=-1)
        elif order == 0:
            y, x = np.ogrid[:shape[0], :shape[1]]
            coords = np.stack([row[0] * y + row[1] * x + displacement
                               for row, displacement in zip(matrix, offset)])
            new_data = _resample_patterns(
                self.array, coords, order=0, fill_value=0, clip=False, progress=progress,
                description='Rotating diffraction patterns',
            )
        else:
            dtype = np.result_type(self.dtype, np.float32)
            new_data = np.empty(self.scan_shape + shape, dtype=dtype)
            indices = np.ndindex(self.scan_shape)
            if progress:
                indices = tqdm(indices, total=prod(self.scan_shape), desc='Rotating diffraction patterns')
            for index in indices:
                pattern = self.array[index].astype(dtype, copy=False)
                if self.is_polar:
                    ndimage.shift(pattern, (0, offset), output=new_data[index],
                                  order=int(order), mode='grid-wrap', prefilter=order > 1)
                else:
                    affine_transform(pattern, matrix, offset=offset, output=new_data[index],
                                     order=int(order), mode='constant', prefilter=order > 1)
        geometry = _transform_geometry(
            dict(self._coordinate_metadata(), rq_calibration=self.rq_calibration),
            self.shape, new_data.shape, 'rotation', angle_degrees=degrees,
            inverse_matrix=matrix, offset=offset,
        )
        return self._spawn(new_data, **geometry, operation='rotate_dps',
                           parameters=dict(angle=angle, units=units, order=order, center=center, reshape=reshape))

    def _normalization_input(self, method, operation):
        """Validate intensity data and promote it before computing the EWPC."""
        arr = np.asarray(self.array)
        _validate_intensity(arr, method, operation)
        return arr.astype(np.result_type(arr.dtype, np.float32), copy=False), (
            None if method == 'global' else (-2, -1)
        )

    def standardize(self, method='local'):
        """Center intensities and scale by the population standard deviation.

        Parameters
        ----------
        method : {'local', 'global'}, default 'local'
            Use ``'local'`` to standardize each image over the last two axes
            independently. These are ``(Ky, Kx)`` for a Cartesian scan or
            stack. Use ``'global'`` for one mean and deviation over all values.

        Returns
        -------
        HyperData
            New dataset with zero mean and unit variance, either globally or
            locally. Constant arrays/patterns become zeros. Integer input is
            promoted to floating point; output has at least float32 precision.
            Calibration and unfolding metadata are preserved. The input is
            not modified.
    
        Raises
        ------
        ValueError
            If an invalid method is specified, the data is empty, non-real,
            or contains NaN/infinity, or local standardization is applied to
            data with fewer than 2 dimensions.
        """
        return self._spawn(
            _rescale_intensity(self.array, method, 'standardize'), preserve_unfold=True,
            operation='standardize', parameters=dict(method=method),
        )

    def normalize(self, method='global'):
        """Rescale intensities to [0, 1] by subtracting the minimum and dividing by the range.

        Parameters
        ----------
        method : {'global', 'local'}, default 'global'
            Use ``'global'`` for a single minimum and range over all values.
            Use ``'local'`` to normalize each image independently over the
            last two axes, ``(Ky, Kx)`` for a Cartesian scan or stack.

        Returns
        -------
        HyperData
            New HyperData instance containing values in [0, 1], up to
            numerical precision. Constant arrays/patterns become zeros.
            Integer input is promoted before subtraction to avoid overflow;
            output has at least float32 precision. Calibration and unfolding
            metadata are preserved. The input is not modified.

        Raises
        ------
        ValueError
            If an invalid method is specified, the data is empty, non-real,
            or contains NaN/infinity, or local normalization is applied to
            data with fewer than 2 dimensions.
        """
        return self._spawn(
            _rescale_intensity(self.array, method, 'normalize'), preserve_unfold=True,
            operation='normalize', parameters=dict(method=method),
        )

    def clip(self, a_min=1, a_max=None, mask=None):
        """
        Clip all or selected data values to the interval [a_min, a_max].
    
        Values smaller than `a_min` are set to `a_min`; values larger than `a_max`
        are set to `a_max`. If `a_min` or `a_max` is None, clipping on that side
        is skipped. When ``mask`` is provided, values outside the mask are
        copied without modification.
    
        Parameters
        ----------
        a_min : float or None, optional
            Lower bound for clipping. If None, no lower clipping is applied.
            Default is 1.
        a_max : float or None, optional
            Upper bound for clipping. If None, no upper clipping is applied.
            Default is None.
        mask : array-like of bool or data object, optional
            Region where clipping is applied. A full-shape mask selects
            individual values. For 4D data, a ``(Ry, Rx)`` mask selects whole
            diffraction patterns and a ``(Ky, Kx)`` mask selects reciprocal
            pixels across every pattern. For 3D data, a ``(N,)`` mask selects
            complete patterns. Explicitly broadcastable masks are also
            accepted. If omitted, the complete array is clipped.
    
        Returns
        -------
        HyperData
            New HyperData instance with clipped data and preserved metadata.

        Examples
        --------
        Clip the complete dataset:

        >>> clipped = data.clip(a_min=0, a_max=100)

        Clip only selected scan positions in a 4D dataset:

        >>> scan_mask = np.zeros(data.shape[:2], dtype=bool)
        >>> scan_mask[10:20, 15:25] = True
        >>> clipped = data.clip(a_min=1, mask=scan_mask)

        Clip selected reciprocal-space pixels in every diffraction pattern:

        >>> k_mask = np.zeros(data.shape[-2:], dtype=bool)
        >>> k_mask[30:90, 30:90] = True
        >>> clipped = data.clip(a_max=500, mask=k_mask)

        Notes
        -----
        This method does not mutate ``self.array``.
        """
        if mask is None:
            return self._spawn(
                clip_values(self.array, a_min, a_max), preserve_unfold=True,
                operation='clip', parameters=dict(a_min=a_min, a_max=a_max),
            )

        resolved_mask = _clip_mask(self.shape, mask)
        # Probe with an empty array to respect NumPy's scalar promotion rules.
        dtype = clip_values(np.empty(0, self.dtype), a_min, a_max).dtype
        clipped = self.array.astype(dtype, copy=True)
        np.clip(clipped, a_min, a_max, out=clipped, where=resolved_mask)
        return self._spawn(clipped, preserve_unfold=True, operation='clip',
                           parameters=dict(a_min=a_min, a_max=a_max, mask=mask))

    def block_direct_beam(self, radius=None, center=None, beam_units='auto',
                          fill_value=1, return_mask=False):
        """
        Block the central/direct beam in every diffraction pattern.

        This method masks a circular disk on the last two reciprocal-space
        axes and replaces the selected direct-beam pixels with ``fill_value``.
        It supports 3D stacks ``(N, Ky, Kx)`` and 4D-STEM datasets
        ``(Ry, Rx, Ky, Kx)``. The operation never mutates ``self.array``.

        Parameters
        ----------
        radius : float or None, optional
            Direct-beam radius. Explicit values take precedence over stored
            ``center_beam_metadata``. If omitted, the method uses
            ``center_beam_metadata['radius_px']`` from alignment.
        center : (Ky, Kx), 'midpoint' or None, optional
            Direct-beam center or ``'midpoint'``. Explicit values take precedence
            over metadata. If omitted, the method uses metadata when available
            and otherwise falls back to the geometric diffraction-pattern
            center.
        beam_units : {'auto', 'pixels', 'calibrated'}, optional
            Unit system for explicit ``radius`` and ``center``. ``'auto'``
            uses reciprocal-space calibration when available and otherwise
            falls back to pixels. Calibrated centers are reciprocal coordinates
            relative to the diffraction origin, with positive ``ky`` upward
            and positive ``kx`` to the right.
        fill_value : scalar, optional
            Value assigned to blocked direct-beam pixels. Defaults to 1.
        return_mask : bool, optional
            If True, return ``(blocked_data, beam_mask)`` where
            ``beam_mask`` is True for blocked pixels.

        Returns
        -------
        HyperData or tuple
            New HyperData object with direct-beam pixels blocked, optionally
            followed by the 2D beam mask.

        Notes
        -----
        ``block_direct_beam`` is the preferred name. ``remove_center_beam`` is
        kept as an alias for older notebook wording.
        """
        if self.ndim not in (3, 4):
            raise ValueError(
                "block_direct_beam requires a 3D stack of diffraction "
                "patterns or a 4D-STEM dataset."
            )
        _require_pattern_axes(self.axis_names, 'block_direct_beam')
        if self.is_polar or self.is_cepstral:
            raise ValueError(
                "block_direct_beam currently expects Cartesian reciprocal "
                "axes. Apply it before to_polar(), or use an explicit polar "
                "mask on polar data."
            )
        if not np.isscalar(fill_value):
            raise ValueError("fill_value must be a scalar.")

        ky, kx = self.shape[-2:]
        center_px, radius_px, resolved_metadata = _resolve_center_beam_parameters(
            (ky, kx),
            metadata=self.center_beam_metadata,
            radius=radius,
            center=center,
            units=self.reciprocal_units,
            conv_factor=self.reciprocal_conv_factor,
            beam_units=beam_units,
        )
        beam_mask = make_mask(center_px, radius_px, mask_dim=(ky, kx))
        if not np.any(beam_mask):
            raise ValueError(
                "The resolved direct-beam mask selects no pixels. Check "
                "radius, center, and beam_units."
            )

        output_dtype = _fill_dtype(self.array.dtype, fill_value)
        blocked = self.array.astype(output_dtype, copy=True)
        blocked[..., beam_mask] = fill_value

        result = self._spawn(
            blocked, preserve_unfold=True, operation='block_direct_beam',
            parameters=dict(radius_px=resolved_metadata['radius_px'],
                            center_px=resolved_metadata['center_px'], fill_value=fill_value),
        )
        resolved_metadata.update({
            'source': 'block_direct_beam',
            'fill_value': fill_value,
            'previous_metadata': deepcopy(self.center_beam_metadata),
        })
        result.center_beam_metadata = resolved_metadata

        if return_mask:
            return result, beam_mask
        return result

    remove_center_beam = block_direct_beam

    
    def crop(self, ylim=None, xlim=None, kylim=None, kxlim=None,
             kshape=None, rshape=None, real_limit_units='auto',
             reciprocal_limit_units='auto'):
        """
        Crop a 4D dataset either in the real or the reciprocal domain,
        with optional subpixel cropping and enforced resizing in both
        k-space (kshape) and real space (rshape).
    
        Parameters
        ----------
        ylim : int or tuple, optional
            Real-space vertical limits. Interpreted according to
            ``real_limit_units``.
        xlim : int or tuple, optional
            Real-space horizontal limits. Interpreted according to
            ``real_limit_units``.
        kylim : int or tuple of (float or int), optional
            Reciprocal-space vertical limits. Interpreted according to
            ``reciprocal_limit_units``. Pixel-space values can be floats for
            subpixel cropping. Calibrated reciprocal limits use coordinates
            relative to the diffraction origin, with positive ky upward.
        kxlim : int or tuple of (float or int), optional
            Reciprocal-space horizontal limits. Interpreted according to
            ``reciprocal_limit_units``. Pixel-space values can be floats for
            subpixel cropping. Calibrated reciprocal limits use coordinates
            relative to the diffraction origin, with positive kx to the right.
        kshape : tuple of (int, int), optional
            Shape (A, B) to resize cropped diffraction patterns to.
            If not provided, each requested window extent is rounded to the
            nearest integer, with a minimum of one pixel, rather than using
            the enclosing integer slice. Limits are half-open pixel-index
            bounds: output pixel j samples
            ``start + (j + 0.5) * (stop - start) / output_size - 0.5``.
            For example, a four-pixel window (1.2, 5.2) samples
            1.2, 2.2, 3.2, 4.2 along that axis. Downsampling is anti-aliased.
            Interpolating integer data returns floating-point output so detector
            counts retain their original range and subpixel values.
        rshape : tuple of (int, int), optional
            Shape (Ny_out, Nx_out) for real-space resizing (generalized binning).
            When ``rshape`` divides the current real-space shape, block
            averaging is used. Otherwise, the scan axes are interpolated.
            Resampling integer data produces floating-point output so fractional
            counts are not truncated.
        real_limit_units : {'auto', 'pixels', 'calibrated'}, optional
            Unit system used for ``ylim`` and ``xlim``. ``'auto'`` uses stored
            real-space calibration when available and otherwise falls back to
            pixels. Calibrated limits account for the image's real-space origin.
        reciprocal_limit_units : {'auto', 'pixels', 'calibrated'}, optional
            Unit system used for ``kylim`` and ``kxlim``. ``'auto'`` uses
            stored reciprocal-space calibration when available and otherwise
            falls back to pixels.
            For polar data, limits are radial/angular array indices; use
            ``'pixels'`` or ``'auto'``. Crops update polar sample ranges and
            support; an angular sector is no longer a full periodic circle.

        Examples
        --------
        Crop with pixel limits:

        >>> cropped = data.crop(
        ...     ylim=(10, 40),
        ...     xlim=(20, 60),
        ...     kylim=(30, 90),
        ...     kxlim=(28, 92),
        ...     real_limit_units='pixels',
        ...     reciprocal_limit_units='pixels',
        ... )

        Crop using stored calibrated units:

        >>> cropped = data.crop(
        ...     ylim=(0.0, 5.0),
        ...     xlim=(0.0, 5.0),
        ...     kylim=(-0.6, 0.6),
        ...     kxlim=(-0.6, 0.6),
        ...     real_limit_units='calibrated',
        ...     reciprocal_limit_units='calibrated',
        ... )
        """

        if self.ndim != 4:
            raise ValueError("crop currently requires a 4D HyperData object.")
        if self.is_polar and _normalize_unit_mode(reciprocal_limit_units) == 'calibrated':
            raise ValueError(
                "Polar cropping uses radial/angular pixel-index limits; use "
                "reciprocal_limit_units='pixels' or 'auto'."
            )

        _, real_factor, real_mode = _resolve_unit_mode(
            real_limit_units,
            self.real_units,
            self.real_conv_factor,
            label='real_limit_units',
        )
        _, reciprocal_factor, reciprocal_mode = _resolve_unit_mode(
            reciprocal_limit_units,
            self.reciprocal_units,
            self.reciprocal_conv_factor,
            label='reciprocal_limit_units',
        )
    
        Ny, Nx, Ky, Kx = self.shape
    
        # --- Real-space limits ---
        ylim_range = _parse_real_selection(
            ylim,
            Ny,
            'ylim',
            real_mode,
            _real_spacing_pair(real_factor)[0],
            self.real_origin[0],
        )[:2]
        xlim_range = _parse_real_selection(
            xlim,
            Nx,
            'xlim',
            real_mode,
            _real_spacing_pair(real_factor)[1],
            self.real_origin[1],
        )[:2]
    
        # Fast path: only real-space crop, no k-space crop or resizing, no r-resize
        if kylim is None and kxlim is None and kshape is None and rshape is None:
            y0r, y1r = ylim_range
            x0r, x1r = xlim_range
            real_step = _real_spacing_pair(self.real_conv_factor)
            new_origin = (
                self.real_origin[0] + y0r * real_step[0],
                self.real_origin[1] + x0r * real_step[1],
            )
            return self._spawn(
                self.array[y0r:y1r, x0r:x1r], real_origin=new_origin,
                operation='crop', parameters=dict(real_bounds_px=(ylim_range, xlim_range)),
            )
    
        # --- Reciprocal-space limits (allow floats for subpixel cropping) ---
        kylim_range = _parse_reciprocal_crop_limits(
            kylim,
            Ky,
            name="kylim",
            mode=reciprocal_mode,
            conv_factor=reciprocal_factor,
            axis=0,
        )
        kxlim_range = _parse_reciprocal_crop_limits(
            kxlim,
            Kx,
            name="kxlim",
            mode=reciprocal_mode,
            conv_factor=reciprocal_factor,
            axis=1,
        )
    
        # Integer boundaries for actual array slicing (pad around subpixel ROI)
        y0 = int(np.floor(kylim_range[0]))
        y1 = int(np.ceil(kylim_range[1]))
        x0 = int(np.floor(kxlim_range[0]))
        x1 = int(np.ceil(kxlim_range[1]))
    
        if y0 < 0 or y1 > Ky or x0 < 0 or x1 > Kx:
            raise ValueError(
                f"Reciprocal-space crop out of bounds: "
                f"y in [{y0}, {y1}), x in [{x0}, {x1}), shape ({Ky}, {Kx})"
            )
    
        kshape = _reciprocal_crop_shape(kylim_range, kxlim_range, kshape)
    
        # --- Crop in real space first ---
        y0r, y1r = ylim_range
        x0r, x1r = xlim_range
        subarray = self.array[y0r:y1r, x0r:x1r]
    
        # The shared sampler uses actual fractional bounds, never a resized slice.
        cropped = _resample_reciprocal_crop(
            subarray, kylim_range, kxlim_range, kshape,
        )
    
        # --- Real-space resize (rshape) ---
        if rshape is not None:
            if len(rshape) != 2:
                raise ValueError("rshape must be a tuple (Ny_out, Nx_out)")
    
            Ny_out, Nx_out = int(rshape[0]), int(rshape[1])
            if Ny_out <= 0 or Nx_out <= 0:
                raise ValueError("rshape must contain positive integers")
    
            Ny_c, Nx_c, Ky_c, Kx_c = cropped.shape
    
            # If already at requested size, nothing to do
            if (Ny_out, Nx_out) != (Ny_c, Nx_c):
    
                # Case 1: exact divisors -> block-averaging / binning
                if Ny_c % Ny_out == 0 and Nx_c % Nx_out == 0:
                    by = Ny_c // Ny_out
                    bx = Nx_c // Nx_out
                    # Reshape and average over bin axes
                    reshaped = cropped.reshape(
                        Ny_out, by,
                        Nx_out, bx,
                        Ky_c, Kx_c
                    )
                    # Average over the binning dimensions (1 and 3)
                    binned = reshaped.mean(axis=(1, 3))
                    cropped = binned
    
                else:
                    # Case 2: non-divisors -> interpolation along real-space axes
                    # Treat each diffraction pattern (Ky*Kx) as "channels"
                    channels = Ky_c * Kx_c
                    tmp = cropped.reshape(Ny_c, Nx_c, channels)
    
                    resized = transform.resize(
                        tmp.astype(np.result_type(tmp.dtype, np.float32), copy=False),
                        (Ny_out, Nx_out, channels),
                        order=1,          # bilinear in real space
                        mode="reflect",
                        anti_aliasing=True,
                        preserve_range=True,
                    )
                    cropped = resized.reshape(Ny_out, Nx_out, Ky_c, Kx_c)

        geometry = _transform_geometry(
            self._coordinate_metadata(), self.shape, cropped.shape, 'crop',
            real_bounds=(ylim_range, xlim_range),
            reciprocal_bounds=(kylim_range, kxlim_range),
        )
        return self._spawn(cropped, **geometry, operation='crop',
                           parameters=dict(real_bounds_px=(ylim_range, xlim_range),
                                           reciprocal_bounds_px=(kylim_range, kxlim_range)))

    # Private method: helper function for the 'alignment' method
    def _quickCOM(self, r_mask=5, center=None):
        """Return masked (Ky, Kx) moments; empty regions retain the historical zero."""
        location, _ = _beam_center_pixels(
            self.pattern_shape, self.center_beam_metadata, self.reciprocal_conv_factor,
            center=center,
        )
        centers = _com_centers(self.array, location, r_mask, missing=0)
        return centers[..., 0], centers[..., 1]
    
    def fix_elliptical_distortions(self, r=None, R=None, interp_method='linear', 
                                   show_ellipse=False, return_fix=True, **kwargs):
        """
        Corrects elliptical distortions across all diffraction patterns in the dataset.
    
        This function computes the average diffraction pattern, fits an ellipse to this average,
        and applies an affine transformation to each diffraction pattern (by transforming the 
        ellipse into a circle) to correct the elliptical distortion.
        
        Parameters
        ----------
        r : int, optional
            Inner radius of the annular mask in pixels. Defaults to one fifth
            of the smaller diffraction dimension.
        R : int, optional
            Outer radius in pixels. Defaults to two fifths of the smaller
            diffraction dimension. Limits must satisfy ``0 <= r < R``.
        interp_method : str, optional
            Interpolation method to use during affine transformations. Can be 'linear' or 'cubic'.
        show_ellipse : bool, optional
            Plots the mean diffraction pattern in the dataset with an overlaid ring of inner radius r and outer radius R. If return_fix 
            is False, it plots the ring in the non-corrected pattern. Otherwise, it plots it in the corrected pattern.
        return_fix : bool, optional
            If False, fit/optionally display the original annulus and return
            an independent unchanged copy without applying the warp.
        
        Returns
        -------
        HyperData
            A new instance of HyperData containing the corrected data.
    
        Notes
        -----
        This method must be applied after applying the 'alignment' method for better accuracy.
        The stored direct-beam center is used when available; otherwise the
        subpixel detector midpoint is used. Interpolation uses floating point
        to retain fractional counts. Real-space calibration, origin and
        acquisition records are preserved. An anisotropic correction clears
        scalar reciprocal calibration, circular-beam metadata and R/Q
        calibration, which no longer describe the warped detector. Identity
        corrections retain them. Both 3D stacks and 4D scans are supported.
        """
        
        if self.ndim not in (3, 4) or self.is_polar or self.is_cepstral:
            raise ValueError('Elliptical correction requires Cartesian 3D/4D diffraction data.')
        if interp_method not in ('linear', 'cubic'):
            raise ValueError("interp_method must be 'linear' or 'cubic'.")
        C, D = self.pattern_shape
        r = min(C, D) / 5 if r is None else float(r)
        R = 2 * min(C, D) / 5 if R is None else float(R)
        if not np.all(np.isfinite((r, R))) or not 0 <= r < R:
            raise ValueError('Annular limits must satisfy finite 0 <= r < R.')
        mean_dp = self.get_dp('mean')
        mean_pattern = mean_dp.array
        center, _ = _rq_center(mean_dp.shape, mean_dp.center_beam_metadata, mean_dp.conv_factor)
        params = self._extract_ellipse(mean_pattern, *center, r, R)
        output_dtype = np.result_type(self.dtype, np.float32)
        
        Ang, a, b = params 
        print("Elliptical statistics before correction:")
        print(f"Ellipse rotation = {np.degrees(Ang)} degrees \nMajor axis 'a' = {a} px \nMinor axis 'b' = {b} px \n")
        
        if show_ellipse:
            self._plot_with_ring(np.log(np.maximum(mean_pattern, 1)), r, R, center=center, **kwargs)

        if not return_fix:
            return self.copy()

        corrected_data = np.empty(self.shape, dtype=output_dtype)
        
        # Perform Correction
        for index in tqdm(np.ndindex(self.scan_shape), total=prod(self.scan_shape), desc="Fixing elliptical distortions"):
            corrected_data[index] = self._apply_affine_transformation(
                self.array[index], *params, interp_method, center=center,
            )

        identity = np.isclose(a, b, rtol=0, atol=1e-12)
        corrected_data = self._spawn(
            corrected_data,
            operation='fix_elliptical_distortions',
            parameters=dict(r=r, R=R, interp_method=interp_method, fitted_ellipse=params),
            reciprocal_units=self.reciprocal_units if identity else None,
            reciprocal_conv_factor=self.reciprocal_conv_factor if identity else None,
            center_beam_metadata=self.center_beam_metadata if identity else None,
            rq_calibration=self.rq_calibration if identity else None,
        )
        
        mean_pattern = corrected_data.get_dp('mean').array
        params = corrected_data._extract_ellipse(mean_pattern, *center, r, R)
        
        Ang, a, b = params 
        print("Elliptical statistics after correction:")
        print(f"Ellipse rotation = {np.degrees(Ang)} degrees \nMajor axis 'a' = {a} px \nMinor axis 'b' = {b} px \n")
        
        if show_ellipse:
            self._plot_with_ring(np.log(np.maximum(mean_pattern, 1)), r, R, center=center, **kwargs)
        
        return corrected_data

    #TODO: verify that the cost function is good
    def _extract_ellipse(self, image, cy, cx, r, R):
        """
        Fit an ellipse to an annular region of an image (diffraction pattern).
    
        The function calculates parameters for the ellipse that best fits the specified annular region
        of the mean diffraction pattern. These parameters are optimized to minimize the defined cost function.
    
        Parameters
        ----------
        image : numpy.ndarray
            The mean diffraction pattern as a 2D numpy array.
        cy : int
            The y-coordinate of the center of the diffraction pattern.
        cx : int
            The x-coordinate of the center of the diffraction pattern.
        r : int
            Inner radius for the annular mask.
        R : int
            Outer radius for the annular mask.
    
        Returns
        -------
        tuple
            A tuple of fitted ellipse parameters (A, a, b), where A is the rotation angle,
            a is the length of the major axis, and b is the length of the minor axis.

        Raises
        ------
        ValueError
            If the annulus contains no finite positive intensity.
        RuntimeError
            If the bounded ellipse optimization does not converge.
        """
        y, x = np.indices(image.shape)  # Get array indices for the entire image
        mask = ((x - cx)**2 + (y - cy)**2 >= r**2) & ((x - cx)**2 + (y - cy)**2 <= R**2)
        x_vals, y_vals = x[mask], y[mask]  # Get the coordinates within the mask
        intensities = np.maximum(np.asarray(image, dtype=np.float64)[mask], 0)
        if intensities.size == 0 or not np.all(np.isfinite(intensities)) or intensities.max() <= 0:
            raise ValueError('Ellipse fitting requires finite positive intensity in the annulus.')
        weights = (intensities / intensities.max()) ** 4

        def ellipse_cost(params):
            A, a, b = params
            cost = weights * (((x_vals - cx) * np.cos(A) + (y_vals - cy) * np.sin(A))**2 / a**2 +
                                  ((y_vals - cy) * np.cos(A) - (x_vals - cx) * np.sin(A))**2 / b**2 - 1)**2
            return np.sum(cost)

        # A circular initial guess has zero angular gradient, even for an
        # ellipse at 45 degrees. Weighted moments give a nondegenerate seed.
        offsets = np.column_stack((x_vals - cx, y_vals - cy))
        moment = (offsets.T * weights) @ offsets / weights.sum()
        eigenvalues, eigenvectors = np.linalg.eigh(moment)
        major_direction = eigenvectors[:, -1]
        axes = np.clip(np.sqrt(np.maximum(2 * eigenvalues[::-1], 0)), (R + r) / 20, 2 * R)
        initial_guess = [np.arctan2(major_direction[1], major_direction[0]), *axes]
        result = minimize(
            ellipse_cost, initial_guess, method='L-BFGS-B',
            bounds=((None, None), (1e-6, 2 * R), (1e-6, 2 * R)),
        )
        if not result.success or not np.all(np.isfinite(result.x)):
            raise RuntimeError(f'Ellipse fitting failed: {result.message}')
        return result.x


    def _apply_affine_transformation(self, image, A, a, b, interp_method, center=None):
        """
        Apply an affine transformation to make the fitted ellipse a circle.

        Parameters
        ----------
        image : numpy.ndarray
            The 2D diffraction pattern to correct.
        A : float
            The angle of rotation of the ellipse.
        a : float
            The length of the major axis.
        b : float
            The length of the minor axis.

        Returns
        -------
        numpy.ndarray
            The corrected diffraction pattern.
        """
        # NumPy shape is (rows, cols); OpenCV points/sizes use (x, y)/(width, height).
        rows, cols = image.shape
        if interp_method not in ('linear', 'cubic') or not np.all(np.isfinite((A, a, b))) or min(a, b) <= 0:
            raise ValueError('Affine correction requires positive finite axes and linear/cubic interpolation.')
        cy, cx = ((rows - 1) / 2, (cols - 1) / 2) if center is None else center
        image = image.astype(np.result_type(image.dtype, np.float32), copy=False)
        
        # Points in the original image
        p1 = np.float32([
            [a * np.cos(A) + cx, a * np.sin(A) + cy],
            [-a * np.cos(A) + cx, -a * np.sin(A) + cy],
            [b * np.sin(A) + cx, -b * np.cos(A) + cy]
        ])
        
        # Depending on whether a or b is larger, set the corresponding points in the corrected image
        # This ensures that the affine transformation results in expansion rather than shrinkage of the
        # transformed diffraction pattern.
        if a < b:
            p2 = np.float32([
                [b * np.cos(A) + cx, b * np.sin(A) + cy],
                [-b * np.cos(A) + cx, -b * np.sin(A) + cy],
                [b * np.sin(A) + cx, -b * np.cos(A) + cy]
            ])
        else:
            p2 = np.float32([
                [a * np.cos(A) + cx, a * np.sin(A) + cy],
                [-a * np.cos(A) + cx, -a * np.sin(A) + cy],
                [a * np.sin(A) + cx, -a * np.cos(A) + cy]
            ])
            
        M = cv2.getAffineTransform(p1, p2)
        
        if interp_method == 'cubic':
            transformed_image = cv2.warpAffine(image, M, (cols, rows), flags=cv2.INTER_CUBIC)
            
        if interp_method == 'linear':
            transformed_image = cv2.warpAffine(image, M, (cols, rows), flags=cv2.INTER_LINEAR)

        return transformed_image
    
    
    def _plot_with_ring(self, data, inner_radius, outer_radius, center=None, **kwargs):
        """
        Plots a 2D array with an overlaid red ring directly on the same figure.
        
        Parameters
        ----------
        data : numpy.ndarray
            The 2D array to plot.
        inner_radius : float
            The inner radius of the ring.
        outer_radius : float
            The outer radius of the ring.
        """
        # Create a figure and axis
        fig, ax = plt.subplots()
        
        # Generate a grid of points
        y, x = np.indices(data.shape)
        center_y, center_x = tuple((size - 1) / 2 for size in data.shape) if center is None else center
        
        # Calculate the radius for each point in the grid
        radius = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        
        # Create a mask for the ring
        ring_mask = (radius >= inner_radius) & (radius <= outer_radius)
        
        # Create a colored overlay where the ring is red
        ring_overlay = np.zeros(data.shape + (4,), dtype=np.float32)  # Adding a new dimension for RGBA
        ring_overlay[..., 0] = 1  # Red channel
        ring_overlay[..., 3] = ring_mask * 1.0  # Alpha channel only set where the ring is
        
        # Display the image
        ax.imshow(data, **kwargs)
        ax.imshow(ring_overlay, cmap='hot', alpha=0.5) 
        
        # Set plot details
        ax.set_title('Mean diffraciton with annular overlay')
        ax.axis('off')
        
        plt.show()
    
    def centerBeam_Stats(self, square_side=8):
        """
        Analyze diffraction patterns to find the mean and standard deviation of 
        the center of mass.
    
        Parameters:
        data (numpy.ndarray): 4D dataset of shape (A, B, C, D).
        square_side (int): Side length of the square used to calculate the 
        center of mass.
    
        Returns:
        tuple: Mean and standard deviation of the center of mass coordinates.
        """
        A, B, C, D = self.shape
        com_coordinates = []
    
        # Define the region for center of mass calculation
        half_side = square_side // 2
        center = C//2
        min_coord, max_coord = center - half_side, center + half_side
    
        # Calculate center of mass for each BxB image
        for i in range(A):
            for j in range(B):
                region = self.array[i, j, min_coord:max_coord, min_coord:max_coord]
                com = center_of_mass(region)
                com_coordinates.append((com[0] + min_coord, com[1] + min_coord))
    
        # Convert to numpy array for ease of calculation
        com_coordinates = np.array(com_coordinates)
    
        # Calculate mean and standard deviation
        mean_com = np.mean(com_coordinates, axis=0)
        std_dev_com = np.std(com_coordinates, axis=0)
    
        print(f"Mean CoM Coordinate (ky, kx): {mean_com}")
        print(f"Standard Deviation of CoM Coordinates (ky, kx): {std_dev_com} px")
    
        return mean_com, std_dev_com
    
    def get_ewpc(self, a_min=1):
        """Return the magnitude of the FFT of log-intensity (EWPC).

        Parameters
        ----------
        a_min : positive float, optional
            Floor applied before taking the logarithm; defaults to 1 as in
            the original method. The source array is not modified.

        Returns
        -------
        HyperData
            Same scan geometry, with ``is_cepstral=True`` and pattern axes
            ``(cy, cx)`` in Fourier-conjugate pixel indices. The FFT zero is
            recorded in ``cepstral_metadata`` and used by ``get_dp().show()``.
            Detector units, direct-beam metadata and R/Q calibration are
            cleared: they do not describe cepstral coordinates. No physical
            length calibration is inferred, especially for rectangular grids
            or angle-calibrated detectors. Identity survives copy/save/load.

        Raises
        ------
        ValueError
            For polar/already-cepstral input, invalid flooring, or nonfinite,
            empty or non-real intensity data. Convert polar data to Cartesian
            first; an FFT over radius and angle is not Cartesian EWPC.
        """
        _require_pattern_axes(self.axis_names, 'get_ewpc')
        if self.is_polar or self.is_cepstral:
            raise ValueError('EWPC requires Cartesian diffraction data, not polar or cepstral data.')
        if (
            isinstance(a_min, (bool, np.bool_)) or not np.isscalar(a_min)
            or not isinstance(a_min, (int, float, np.integer, np.floating))
            or not np.isfinite(a_min) or a_min <= 0
        ):
            raise ValueError('a_min must be positive and finite for the EWPC logarithm.')
        array, _ = self._normalization_input('global', 'get_ewpc')
        cepstrum = np.abs(fftshift(fft2(np.log(np.maximum(array, a_min)), axes=(-2, -1)), axes=(-2, -1)))
        return self._spawn(
            cepstrum, reciprocal_units=None, reciprocal_conv_factor=None,
            operation='get_ewpc', parameters=dict(a_min=a_min),
            polar_metadata=None, center_beam_metadata=None, rq_calibration=None,
            cepstral_metadata={
                'transform': 'ewpc',
                'axis_order': ('cy', 'cx'),
                'shape': self.pattern_shape,
                'center_px': tuple(size // 2 for size in self.pattern_shape),
                'axis_units': 'pixels',
                'source_reciprocal_units': self.reciprocal_units,
                'source_reciprocal_conv_factor': self.reciprocal_conv_factor,
                'log_floor': float(a_min),
            },
        )
    
    
    def get_stdDev(self, domain='reciprocal'):
        """
        Calculate a 2D standard-deviation image over the other coordinate grid.

        Parameters:
        domain (string): the domain for which the standard deviation will be
        computer for each position.

        Returns
        -------
        RealSpace or ReciprocalSpace
            Calibrated 2D image for the requested domain.
        """
        # Validate the shape of the data
        if len(self.array.shape) != 4:
            raise ValueError("Data must be a 4D array")
                
        if domain == 'reciprocal':
            # Calculate the standard deviation for each pixel across all diffraction patterns
            std_dev = np.std(self.array, axis=(0, 1))
            return self._spawn_reciprocal(std_dev)
        elif domain == 'real':
            # Calculate the standard deviation for each pixel across all scanning positions
            std_dev = np.std(self.array, axis=(2, 3))
            return self._spawn_real(std_dev, quantity='Standard deviation')
        else:
            raise ValueError("'domain' must be 'reciprocal' or 'real'")
    
    def visualize(self, grid_shape=None, padding=2, reduction='mean',
                  power=1, title='Diffraction-Pattern Montage',
                  log_scale=True, axes=True, vmin=None, vmax=None,
                  figsize=None, aspect=None, cmap='turbo',
                  axis_units='auto'):
        """
        Display a reduced 4D dataset as a two-dimensional diffraction montage.

        Neighboring scan positions are combined into ``grid_shape`` real-space
        bins. Each resulting diffraction pattern is placed at the corresponding
        scan position in one image, separated by white padding. A shared
        intensity scale is used so brightness remains comparable across tiles.

        Parameters
        ----------
        grid_shape : tuple of int or None, optional
            Number of diffraction patterns to display as ``(Ny, Nx)``. Values
            cannot exceed the corresponding real-space dimensions. By default,
            each dimension is 10 percent of its original size, rounded down,
            with a minimum of 1 and a maximum of 25.
        padding : int, optional
            Number of white display pixels between adjacent patterns.
        reduction : {'mean', 'sum'}, optional
            How scan positions contributing to each displayed tile are
            combined. ``'mean'`` uses area-weighted averaging. ``'sum'``
            approximates an integrated diffraction pattern for each bin.
        power : float, optional
            Display parameter matching :meth:`ReciprocalSpace.show`. With
            logarithmic scaling the values are ``power * log(intensity)``;
            otherwise they are ``intensity ** power``.
        title : str, optional
            Figure title.
        log_scale : bool, optional
            Apply logarithmic intensity scaling.
        axes : bool, optional
            Show real-space scan-position axes and a shared colorbar.
        vmin, vmax : float or None, optional
            Shared display limits after the intensity transformation.
        figsize : tuple or None, optional
            Matplotlib figure size. It is inferred from the montage if omitted.
        aspect : float, str, or None, optional
            Aspect ratio forwarded to the montage axes.
        cmap : str, optional
            Matplotlib colormap used for every diffraction pattern.
        axis_units : {'auto', 'pixels', 'calibrated'}, optional
            Unit system used for the displayed real-space scan axes and the
            per-tile reciprocal-space calibration note. ``'auto'`` uses stored
            calibration when available and otherwise falls back to pixels.

        Returns
        -------
        tuple
            ``(fig, ax)`` for further customization or saving.

        Notes
        -----
        The outer axes describe real-space scan position. Reciprocal-space axes
        repeat inside every tile and cannot be represented by one continuous
        montage axis, so their calibration is reported in the title.
        """
        if self.ndim != 4:
            raise ValueError(
                "visualize requires 4D data with shape (Ry, Rx, Ky, Kx)."
            )

        ry, rx, ky, kx = self.shape
        if grid_shape is None:
            grid_shape = (
                min(25, max(1, int(np.floor(0.1 * ry)))),
                min(25, max(1, int(np.floor(0.1 * rx)))),
            )
        elif isinstance(grid_shape, np.ndarray):
            grid_shape = grid_shape.tolist()

        grid_shape = _normalize_resize_shape(
            grid_shape, 2, 'grid_shape'
        )
        ny, nx = grid_shape
        if ny > ry or nx > rx:
            raise ValueError(
                "grid_shape cannot exceed the real-space shape "
                f"{(ry, rx)}; received {grid_shape}."
            )

        if not isinstance(padding, (Integral, np.integer)) or padding < 0:
            raise ValueError("padding must be a non-negative integer.")
        padding = int(padding)

        if not isinstance(reduction, str):
            raise ValueError("reduction must be 'mean' or 'sum'.")
        reduction = reduction.lower()
        if reduction not in ('mean', 'sum'):
            raise ValueError("reduction must be 'mean' or 'sum'.")

        if not np.isscalar(power) or not np.isfinite(power):
            raise ValueError("power must be a finite scalar.")
        if not isinstance(log_scale, (bool, np.bool_)):
            raise ValueError("log_scale must be a boolean.")

        reduced = self.resize(
            grid_shape,
            domain='real',
            method='area',
        ).array
        if reduction == 'sum':
            reduced = reduced * ((ry / ny) * (rx / nx))

        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            if log_scale:
                displayed = power * np.log(reduced)
            else:
                displayed = reduced ** power

        montage_shape = (
            ny * ky + (ny - 1) * padding,
            nx * kx + (nx - 1) * padding,
        )
        montage = np.ma.masked_all(
            montage_shape,
            dtype=np.result_type(displayed.dtype, np.float32),
        )
        for y_idx in range(ny):
            y_start = y_idx * (ky + padding)
            for x_idx in range(nx):
                x_start = x_idx * (kx + padding)
                tile = np.ma.masked_invalid(displayed[y_idx, x_idx])
                montage[
                    y_start:y_start + ky,
                    x_start:x_start + kx,
                ] = tile

        finite_values = montage.compressed()
        if finite_values.size == 0:
            raise ValueError(
                "No finite values remain after applying the display transform."
            )
        if vmin is None:
            vmin = float(np.min(finite_values))
        if vmax is None:
            vmax = float(np.max(finite_values))
        if vmin > vmax:
            raise ValueError("vmin must be less than or equal to vmax.")

        if figsize is None:
            ratio = montage_shape[1] / montage_shape[0]
            if ratio >= 1:
                figsize = (min(16, 10 * ratio), 10)
            else:
                figsize = (10, min(16, 10 / ratio))

        cmap_object = deepcopy(plt.get_cmap(cmap))
        cmap_object.set_bad('white')

        fig, ax = plt.subplots(figsize=figsize)
        image = ax.imshow(
            montage,
            cmap=cmap_object,
            vmin=vmin,
            vmax=vmax,
            interpolation='nearest',
            origin='upper',
        )
        if aspect is not None:
            ax.set_aspect(aspect)

        representative_dp = self._spawn_reciprocal(reduced[0, 0])
        if representative_dp.is_polar:
            _, theta_units, radius_units, _, _ = representative_dp._polar_axis_info(
                axis_units=axis_units
            )
            tile_description = (
                f"Each tile: {ky} radial x {kx} angular samples "
                f"({radius_units}, {theta_units})"
            )
        else:
            reciprocal_units, reciprocal_factor, _ = (
                _resolve_unit_mode(
                    axis_units,
                    representative_dp.units,
                    representative_dp.conv_factor,
                    label='axis_units',
                )
            )
            unit_text = representative_dp._format_unit_text(reciprocal_units)
            if reciprocal_factor is None:
                tile_description = f"Each tile: {ky} x {kx} reciprocal pixels"
            else:
                tile_description = (
                    f"Each tile: {ky} x {kx} pixels; "
                    f"{reciprocal_factor:g} {unit_text}/pixel"
                )

        if axes:
            max_ticks = 8

            def _scan_ticks(count, tile_size, source_size):
                indices = np.unique(
                    np.rint(
                        np.linspace(0, count - 1, min(count, max_ticks))
                    ).astype(int)
                )
                positions = (
                    indices * (tile_size + padding)
                    + (tile_size - 1) / 2
                )
                source_centers = (
                    (indices + 0.5) * source_size / count - 0.5
                )
                return positions, source_centers

            x_positions, x_centers = _scan_ticks(nx, kx, rx)
            y_positions, y_centers = _scan_ticks(ny, ky, ry)

            real_units, real_scale, _ = _resolve_unit_mode(
                axis_units,
                self.real_units,
                self.real_conv_factor,
                label='axis_units',
            )
            real_scale = 1.0 if real_scale is None else real_scale
            y_scale, x_scale = _real_spacing_pair(real_scale)
            x_origin = self.real_origin[1] if real_units is not None else 0.0
            y_origin = self.real_origin[0] if real_units is not None else 0.0
            x_labels = x_origin + x_centers * x_scale
            y_labels = y_origin + y_centers * y_scale
            real_units = (
                'scan px' if real_units is None
                else self._spawn_real(
                    np.empty((1, 1))
                )._format_unit_text(real_units)
            )

            def _format_axis_tick(value):
                label = f"{value:.1f}"
                if label in {"-0.0", "+0.0"}:
                    label = "0.0"
                if label.endswith(".0"):
                    return label[:-2]
                return label

            ax.set_xticks(x_positions)
            ax.set_yticks(y_positions)
            ax.set_xticklabels([_format_axis_tick(value) for value in x_labels])
            ax.set_yticklabels([_format_axis_tick(value) for value in y_labels])
            ax.set_xlabel(f"Real-space x ({real_units})", fontsize=14)
            ax.set_ylabel(f"Real-space y ({real_units})", fontsize=14)
            ax.set_title(f"{title}\n{tile_description}", fontsize=16)

            divider = make_axes_locatable(ax)
            colorbar_axis = divider.append_axes("right", size="3%", pad=0.08)
            colorbar = fig.colorbar(image, cax=colorbar_axis)
            if log_scale:
                colorbar_label = (
                    "log(Intensity)"
                    if power == 1
                    else f"log(Intensity) (Power = {power:g})"
                )
            else:
                colorbar_label = (
                    "Intensity"
                    if power == 1
                    else f"Intensity (Power = {power:g})"
                )
            colorbar.set_label(colorbar_label, fontsize=12)
        else:
            ax.set_axis_off()

        fig.tight_layout()
        plt.show()
        return fig, ax

    def get_dp(self, y=None, x=None, mask=None, operation=None,
               selection_units='pixels', *, working_memory_mb=None):
        """Select a diffraction pattern or reduce a 3D stack/4D scan.

        Parameters
        ----------
        y, x : number, length-2 range, or None, optional
            Scan selections for 4D data. Ranges are half-open; omitted axes
            select the complete axis. Two scalar indices return one pattern
            directly. For a 3D stack, pass its integer index as y or x.
            ``get_dp('mean')`` is shorthand for ``operation='mean'``.
        mask : array-like of bool, optional
            Boolean scan mask of shape ``(Ry, Rx)`` for 4D data. Selects the
            patterns included in the reduction; takes precedence over y/x.
            Empty selections and non-Boolean masks are rejected.
        operation : {'mean', 'std', 'min', 'max', 'median', 'random'}, optional
            Defaults to mean. Mean/std/min/max process bounded scan blocks.
            Std is the population standard deviation (ddof=0). Median remains
            exact but may copy the full selected stack; it is not memory-bounded.
            Random selects one pattern within the selection.
        selection_units : {'pixels', 'calibrated', 'auto'}, optional
            Units for y/x on a 4D scan. Defaults to pixels even when calibration
            exists, so ``get_dp(i, j)`` continues to select scan indices.
        working_memory_mb : positive float or None, keyword-only, optional
            Temporary-array budget in MiB (1024**2 bytes) for mean/std/min/max;
            None uses 256 MiB automatically. Accounts conservatively for block
            reads, masked copies, dtype conversion and reduction buffers. The
            resident source, input mask, Python/NumPy overhead and file caches
            are not included: this is not a total-process RAM limit. A budget
            too small for one pattern and its buffers raises a clear error.
            Explicit budgets are unsupported for median/random. Single-pattern
            index selections avoid aggregation and do not allocate these buffers.

        Returns
        -------
        ReciprocalSpace
            Pattern with preserved detector units, direct-beam information and
            polar/cepstral geometry. No source values or metadata are modified.

        Notes
        -----
        Mean and variance accumulate using at least float64 precision, while
        floating input retains its output dtype. Integer means/stds return
        float64 and min/max retain the input dtype. NaN/Inf propagation follows
        NumPy, not nan-aware filtering. Block summation can differ in the final
        floating-point digits from one whole-array reduction.

        Raises
        ------
        TypeError
            For unexpected keywords or a non-Boolean mask. The scan-mask
            argument is ``mask``, not ``real_mask``.
        ValueError
            For invalid operations, selections or working-memory budgets.

        Examples
        --------
        >>> mean_dp = data.get_dp(mask=cluster_mask, working_memory_mb=64)
        >>> std_dp = data.get_dp(operation='std', working_memory_mb=64)
        """
        _require_pattern_axes(self.axis_names, 'get_dp')
        result = _get_dp_array(
            self.array, y, x, mask, operation, selection_units=selection_units,
            real_units=self.real_units, real_conv_factor=self.real_conv_factor,
            real_origin=self.real_origin, working_memory_mb=working_memory_mb,
        )
        return self._spawn_reciprocal(result)


    def resize(self, shape, domain, method='area', *, working_memory_mb=None):
        """Resize selected axes using memory-budgeted output tiles.

        Parameters
        ----------
        shape : int or sequence of int
            Desired domain shape. A 4D scan uses a (y, x) pair in either
            domain; a 3D stack uses an integer for real-space stack length.
        domain : {'real', 'reciprocal'}
            Axes to resize, without mixing the other domain.
        method : {'area', 'linear', 'nearest'}, optional
            Area-weighted averaging supports downsampling. Linear and nearest
            also support upsampling. Fractional bins and interpolation halos
            are defined globally, not separately inside each tile.
        working_memory_mb : float or None, optional
            Temporary-buffer budget in MiB; None selects 256 MiB. Includes
            source reads, conversion, interpolation/filtering and tile buffers.
            Resident input and the complete returned output, allocator overhead
            and file caches are excluded. Too-small budgets raise ValueError.
            Use resize_hdf5 for outputs too large to keep in RAM.

        Returns
        -------
        HyperData
            Independently stored data with updated coordinate metadata.

        Notes
        -----
        Floating/complex output retains the source dtype, with at least
        float64 accumulator precision. Integer/Boolean averaging or linear
        interpolation produces float64; nearest retains the original dtype.
        A completely unchanged resize makes one same-dtype independent output,
        without interpolating or promoting its values.

        Real-space pixel spacing and pixel-center origin are updated. Polar
        interpolation preserves radial endpoints and full-circle periodicity;
        area averaging records shifted sample centers. Beam/cepstral geometry
        is updated, or invalidated when its shape no longer represents it.
        Resizing changes geometry and does not retain unfolding undo metadata.
        """
        _require_pattern_axes(self.axis_names, 'resize')
        axes, output_shape = _resize_spec(self.shape, shape, domain)
        method = method.lower() if isinstance(method, str) else method
        resized = _resize_array(
            self.array, output_shape, axes, method,
            working_memory_mb=working_memory_mb,
            polar_metadata=self.polar_metadata if domain.lower() == 'reciprocal' else None,
        )
        metadata = _transform_geometry(
            self._coordinate_metadata(), self.shape, output_shape, 'resize', domain=domain.lower(), method=method,
        )
        return self._spawn(resized, **metadata, operation='resize',
                           parameters=dict(domain=domain.lower(), shape=shape, method=method))

    def _coordinate_metadata(self):
        """Collect current geometry without copying or describing array values."""
        return {key: getattr(self, key) for key in (
            'real_units', 'real_conv_factor', 'real_origin',
            'reciprocal_units', 'reciprocal_conv_factor',
            'polar_metadata', 'cepstral_metadata', 'center_beam_metadata',
        )}

    def bin_data(self, domain=None, iterations=1, *, bin_domain=None):
        """
        Bin data by powers of two through :meth:`resize`.

        ``domain`` must be provided explicitly as ``'real'`` or
        ``'reciprocal'``. ``bin_domain`` is accepted as a backwards-compatible
        keyword alias.
        """
        if domain is None:
            domain = bin_domain
        elif bin_domain is not None and domain != bin_domain:
            raise ValueError("domain and bin_domain refer to different domains.")
        if domain is None:
            raise ValueError("domain must be provided as 'real' or 'reciprocal'.")
        if not isinstance(iterations, (Integral, np.integer)) or iterations < 1:
            raise ValueError("iterations must be an integer >= 1.")
        if not isinstance(domain, str):
            raise ValueError("domain must be 'real' or 'reciprocal'.")

        domain = domain.lower()
        if domain not in ('real', 'reciprocal'):
            raise ValueError("domain must be 'real' or 'reciprocal'.")

        bin_factor = 2 ** int(iterations)

        if self.ndim == 4 and domain == 'real':
            output_shape = (
                self.shape[0] // bin_factor,
                self.shape[1] // bin_factor,
            )
        elif self.ndim == 4 and domain == 'reciprocal':
            output_shape = (
                self.shape[2] // bin_factor,
                self.shape[3] // bin_factor,
            )
        elif self.ndim == 3 and domain == 'real':
            output_shape = self.shape[0] // bin_factor
        elif self.ndim == 3 and domain == 'reciprocal':
            output_shape = (
                self.shape[1] // bin_factor,
                self.shape[2] // bin_factor,
            )
        else:
            raise ValueError("bin_data currently supports 3D or 4D datasets.")

        if isinstance(output_shape, tuple):
            too_small = any(v < 1 for v in output_shape)
        else:
            too_small = output_shape < 1
        if too_small:
            raise ValueError("iterations are too large for the selected domain.")

        return self.resize(output_shape, domain=domain, method='area')
    
    def virtual_image(self, annulus=None, *, radius=None, centers=None,
                      center=None, include_outer=False, polar_weighting='samples',
                      mask=None, theta_range=None, detector_units='auto',
                      axis_units='auto', vmin=None, vmax=None,
                      grid=True, num_div=10, plot_mask=False,
                      grid_color='black', axes=True,
                      return_detector=False, title='Virtual Detector Image',
                      units='auto', mask_cmap='turbo', mask_vmin=None,
                      mask_vmax=None, mask_power=1, mask_log_scale=True,
                      mask_show_kwargs=None, ring_color='green',
                      ring_alpha=0.3, show=True, working_memory_mb=None):
        """
        Form a real-space virtual image using a reciprocal-space detector.

        Products and sums are evaluated blockwise in at least float64 precision
        without allocating a complete weighted tensor. ``working_memory_mb``
        bounds the numerical workspace (default 256 MiB); it excludes the
        returned scan image, detector construction, metadata, caches and plots.
        The source is never mutated, and NaN/Inf propagate as in NumPy sums.
        A mean detector is computed only for plot_mask or return_detector.
        Complex amplitudes are rejected; supply real-valued intensities.

        The detector type is inferred from exactly one of these specifications:

        - ``annulus=(inner_radius, outer_radius)`` for a centered annulus.
        - ``radius`` and ``centers`` for one or more Cartesian disks.
        - ``mask`` for an arbitrary Boolean or weighted detector.

        Parameters
        ----------
        annulus : array-like of two floats or None, optional
            Inner and outer radii in ``detector_units``. Selects
            ``inner <= r < outer``, including on a polar grid.
        center : (Ky, Kx), 'midpoint' or None, optional
            Origin of a Cartesian annulus, always in absolute pixel coordinates.
            None uses the current beam center, then the subpixel midpoint.
            Use ``'midpoint'`` to explicitly ignore beam metadata. For polar data
            choose the origin in ``to_polar``, not here.
        include_outer : bool, default False
            Include samples exactly on the outer radius (legacy behavior).
            Boundaries have zero area for area-weighted integration.
        polar_weighting : {'samples', 'area'}, default 'samples'
            For a polar annulus, sum selected samples or integrate each
            sample's intersected cell area in original Cartesian pixel units.
            Area weighting accounts for angular oversampling near the origin;
            interpolation means it is not an exact inverse of ``to_polar``.
        radius : float or array-like of floats or None, optional
            Radius of each Cartesian circular detector. Interpreted according
            to ``detector_units``. A scalar is applied to every center;
            otherwise provide one radius per center.
        centers : array-like or None, optional
            One ``(ky, kx)`` center or an ``(N, 2)`` array of centers. Multiple
            circles are combined as a union. Pixel centers are array
            coordinates. Calibrated centers are reciprocal coordinates relative
            to the diffraction origin, with positive ``ky`` upward and positive
            ``kx`` to the right. Only valid for Cartesian data.
        mask : ndarray or None, optional
            Arbitrary detector with shape matching the last two data axes.
            Boolean masks select pixels. Numeric masks act as detector weights
            and may contain positive, negative, or fractional values.
        theta_range : array-like of two floats or None, optional
            Angular interval in degrees for a polar annular detector. A wrapped
            interval such as ``(330, 30)`` is supported. This parameter is only
            valid with ``annulus`` on polar data.
        detector_units : {'auto', 'pixels', 'calibrated'}, optional
            Unit system used for ``annulus``, ``radius``, and ``centers``.
            ``'auto'`` uses reciprocal calibration when available and otherwise
            falls back to pixels.
        axis_units : {'auto', 'pixels', 'calibrated'}, optional
            Unit system used for the displayed real-space virtual image axes.
            ``'auto'`` uses real-space calibration when available and otherwise
            falls back to pixels.
        vmin, vmax : float or None, optional
            Display range passed to the real-space visualization.
        title : str, optional
            Title of the real-space virtual image.
        grid : bool, optional
            Whether to overlay a scan grid on the virtual image.
        num_div : int or tuple, optional
            Number of grid divisions along each real-space axis.
        plot_mask : bool, optional
            If True, show the unmasked mean diffraction pattern with the
            detector region overlaid. For ``annulus``, the overlay is a ring.
        units : {'auto', 'pixels', 'calibrated'}, optional
            Axis units for the diffraction pattern shown by ``plot_mask``.
            ``'auto'`` uses the stored reciprocal-space calibration.
        mask_cmap : str, optional
            Diffraction-pattern colormap used by ``plot_mask``.
        mask_vmin, mask_vmax : float or None, optional
            Display limits for the diffraction pattern shown by ``plot_mask``.
            These are independent of the virtual image's ``vmin`` and ``vmax``.
        mask_power : float, optional
            Intensity power passed to ``ReciprocalSpace.show``.
        mask_log_scale : bool, optional
            Whether the mean diffraction pattern uses logarithmic display.
        mask_show_kwargs : dict or None, optional
            Additional ``ReciprocalSpace.show`` options for the diffraction
            pattern, such as ``figsize``, ``aspect``, and ``axes``.
        ring_color : matplotlib color, optional
            Color of the detector overlay. Defaults to green.
        ring_alpha : float, optional
            Overlay opacity between 0 and 1. The default 0.3 is 70% transparent.
        grid_color : str, optional
            Grid color for the real-space visualization.
        axes : bool, optional
            Whether to show axes in the real-space visualization.
        return_detector : bool, optional
            If True, also return the masked mean diffraction pattern.
        show : bool, optional
            Display the virtual image when True. Set False to return a
            ``RealSpace`` image without creating its figure.

        Returns
        -------
        RealSpace or tuple
            The virtual image, optionally followed by the detector image. The
            detector image is ``ReciprocalSpace`` for Cartesian data and
            ``HyperData`` with polar metadata for polar data.

        Examples
        --------
        >>> image = data.virtual_image(annulus=(10, 35), detector_units='pixels')
        >>> image = data.virtual_image(radius=5, centers=(62, 74), detector_units='pixels')
        >>> image = data.virtual_image(
        ...     radius=[4, 5],
        ...     centers=[(62, 74), (51, 43)],
        ... )
        >>> image = data.virtual_image(mask=detector_weights)
        """
        _require_pattern_axes(self.axis_names, 'virtual_image')
        return _virtual_image(
            self.array, annulus, radius=radius, centers=centers, mask=mask,
            center=center, include_outer=include_outer, polar_weighting=polar_weighting,
            theta_range=theta_range, detector_units=detector_units,
            axis_units=axis_units, vmin=vmin, vmax=vmax, grid=grid,
            num_div=num_div, plot_mask=plot_mask, grid_color=grid_color,
            axes=axes, return_detector=return_detector, title=title, units=units,
            mask_cmap=mask_cmap, mask_vmin=mask_vmin, mask_vmax=mask_vmax,
            mask_power=mask_power, mask_log_scale=mask_log_scale,
            mask_show_kwargs=mask_show_kwargs, ring_color=ring_color,
            ring_alpha=ring_alpha, show=show, working_memory_mb=working_memory_mb,
            geometry={
                'reciprocal_units': self.reciprocal_units,
                'reciprocal_conv_factor': self.reciprocal_conv_factor,
                'polar_metadata': self.polar_metadata,
                'center_beam_metadata': self.center_beam_metadata,
                'cepstral_metadata': self.cepstral_metadata,
            },
            real_factory=lambda array: self._spawn_real(
                array, quantity='Virtual detector signal',
            ),
            reciprocal_factory=self._spawn_reciprocal,
            polar_factory=lambda array: HyperData(
                array, polar_metadata=deepcopy(self.polar_metadata),
            ),
        )


    def get_braggness(self, annulus=(18.0, 50.0), *, center=None, sigma=2.0,
                      top_pixels=50, denominator_floor=1.0, scan_mask=None,
                      nonfinite='raise', progress=False, include_outer=False,
                      working_memory_mb=None):
        """Measure concentrated sharp diffraction contrast, one pattern at a time.

        Gaussian-filter each *complete* diffraction pattern D, then form
        ``R = maximum(D - Gaussian(D), 0)``. Sum the largest ``top_pixels``
        values of R inside the annulus and divide by
        ``max(sum(D inside the annulus), denominator_floor)``. The Gaussian
        uses SciPy ``mode='reflect'`` and ``truncate=4.0`` and never mixes scan
        positions. This is not an FFT or a count of detected Bragg peaks.

        Parameters
        ----------
        annulus : pair of float, default (18, 50)
            Inner and outer radii in Cartesian detector **pixels**, selecting
            ``inner <= radius < outer``. Inner must be nonnegative and outer
            strictly greater.
        include_outer : bool, default False
            Also include pixels exactly on the outer radius, as in ``virtual_image``.
        center : pair of float, 'midpoint' or None
            Explicit pixel coordinates ``(Ky, Kx)`` or ``'midpoint'`` override metadata.
            None uses ``center_beam_metadata['center_px']`` from alignment,
            then ``mean_fit_center_px``, then ``center_calibrated`` converted
            to pixels using its stored or current reciprocal calibration.
            Without a stored center, use the subpixel image center
            ``((Ky-1)/2, (Kx-1)/2)``. Stale/malformed metadata raises an error.
            Set ``center=(64, 64)`` explicitly to reproduce the 128x128 raw
            4D-TOMO notebook calculation (not the image center 63.5).
        sigma : float, default 2
            Positive finite Gaussian width in detector pixels.
        top_pixels : int, default 50
            Positive count, no greater than the selected annulus pixel count.
        denominator_floor : float, default 1
            Positive finite lower bound on integrated annulus intensity.
        scan_mask : boolean array or None
            Shape must equal ``scan_shape``. True means evaluate; False yields
            NaN and invalid status without reading/checking that pattern.
            For one 2D pattern, a scalar boolean has the required shape ``()``.
        nonfinite : {'raise', 'omit'}, default 'raise'
            Raise with the scan index if any pixel in an evaluated pattern is
            nonfinite; omit invalidates the entire pattern. Numerical overflow
            during calculation follows the same policy. No values are repaired.
        progress : bool, default False
            Display one progress bar over selected scan positions.
        working_memory_mb : float or None
            Temporary workspace in MiB (default 256), excluding the source,
            output score/validity arrays, and library caches.

        Returns
        -------
        BraggnessResult
            Float32 score and boolean validity arrays of shape ``scan_shape``;
            small metadata records settings, center source, dtype policy, and
            diagnostic counts.
            For 4D data, ``result.as_real_space()`` retains scan calibration.

        Notes
        -----
        Supports real numeric 2D, 3D, and 4D Cartesian arrays. Complex, boolean,
        object, and polar data are rejected. Float16 is promoted to float32;
        float32 filtering/subtraction remains float32. Integer and other float
        inputs use float64; extended precision is reduced to float64. Both sums
        accumulate in float64, and output scores are float32. Integer values
        above float64's exact-integer range may lose precision on conversion.

        The current supplied array is used without flipping, aligning, clipping,
        repairing, or mutating it or its metadata/backing file. Only per-pattern
        temporaries and a detector-sized mask are allocated, even for trimmed or
        flipped noncontiguous memmaps. The reference 4D-TOMO calculation uses
        stored, unflipped, unaligned intensities; aligned/flipped input is a
        different measurement, particularly for an off-subpixel center.

        Noise can increase sharp contrast. Counts, denominator flooring, annulus
        geometry, Gaussian width, and selected-pixel count affect comparability.
        This dimensionless index is not necessarily restricted to [0, 1] and
        does not establish phase, crystalline volume fraction, or orientation
        confidence. Use additional evidence for those interpretations.
        """
        _require_pattern_axes(self.axis_names, 'get_braggness')
        return _get_braggness(
            self.array, self._coordinate_metadata(), BraggnessResult, annulus,
            center=center, sigma=sigma, top_pixels=top_pixels,
            denominator_floor=denominator_floor, scan_mask=scan_mask,
            nonfinite=nonfinite, progress=progress, include_outer=include_outer,
            working_memory_mb=working_memory_mb,
        )

    def get_peaks(self,
                  radius: float,
                  min_distance: int,
                  trench_width: float = 1.0,
                  kernel_amp: float = 1.0,
                  trench_amp: float = -0.5,
                  threshold_abs: float = 1.0,
                  threshold_rel: float = None,
                  r_range: tuple = None,
                  n_fold: int | None = None,
                  sym_mode: str = 'none',
                  sym_tolerance_px: float = 2.0,
                  center_tolerance_px: float = 2.0,
                  orbit_min_fraction: float = 0.5,
                  reorder: bool = False,
                  real_mask=None,
                  center=None,
                  return_details: bool = False, *, return_scan=False,
                  intensity_radius=None, coords_units='pixels', progress=True):
        """Detect peaks independently in every diffraction pattern.

        This dataset-level method applies :meth:`ReciprocalSpace.get_peaks`
        to each diffraction pattern without requiring reference coordinates.
        Because the number of detected peaks may differ between patterns, the
        result is returned as a ragged collection of ``(n_peaks, 2)`` arrays.

        Parameters
        ----------
        radius : float
            Radius, in reciprocal-space pixels, of the positive disk in the
            peak-detection template.
        min_distance : int
            Minimum pixel separation between detected peaks.
        trench_width : float, optional
            Width of the negative ring surrounding the positive template.
        kernel_amp : float, optional
            Amplitude of the positive disk in the template.
        trench_amp : float, optional
            Amplitude of the negative surrounding trench.
        threshold_abs : float or None, optional
            Absolute correlation threshold. Set to None to use
            ``threshold_rel`` instead.
        threshold_rel : float or None, optional
            Correlation threshold relative to the maximum correlation.
        r_range : tuple or None, optional
            Radial search interval ``(r_min, r_max)`` in pixels.
        n_fold : int or None, optional
            Rotational-symmetry order used by the underlying peak detector.
        sym_mode : {'none', 'repair', 'prune', 'both'}, optional
            Rotational-symmetry handling mode.
        sym_tolerance_px : float, optional
            Matching tolerance for symmetry-related peaks, in pixels.
        center_tolerance_px : float, optional
            Radius used to identify central peaks, in pixels.
        orbit_min_fraction : float, optional
            Minimum detected fraction required for a symmetry orbit.
        reorder : bool, optional
            If True, reorder detected peaks into symmetry-related shells when
            supported by ``n_fold``.
        real_mask : ndarray of bool or None, optional
            For 4D data, only detect peaks where this ``(Ry, Rx)`` mask is
            True. Masked-out positions contain empty ``(0, 2)`` arrays. This
            parameter is not supported for 3D data.
        center : (ky, kx) or None, optional
            Reciprocal-space search center in pixels. If omitted, use valid
            center-beam metadata and then the pattern midpoint. This center
            controls both the radial search and symmetry grouping.
        return_details : bool, optional
            If True, return :class:`PeakDetectionResult` entries with
            correlation scores and measured/synthetic provenance.
        return_scan : bool, optional
            If True, return one :class:`PeakScanResult` with scan-shaped
            ragged arrays, detector settings and diagnostics. Includes scores
            and provenance; do not combine with ``return_details=True``.
            The scan format describes Cartesian diffraction coordinates (Ky, Kx),
            not cepstral (EWPC) coordinates.
        intensity_radius : float or None
            With ``return_scan=True``, integrate raw circular windows about
            measured peaks using this radius in pixels. Repaired entries
            have NaN scores and intensities.
        coords_units : {'pixels', 'auto', 'calibrated'}
            Output units for ``return_scan=True``. Pixel coordinates are
            array indices; calibrated coordinates are Ky-up and Kx-right
            about the detector midpoint. Detection parameters stay in pixels.
        progress : bool
            Show a single scan-wide progress bar.

        Returns
        -------
        peaks : list or PeakScanResult
            For 4D data, a nested list shaped ``[Ry][Rx]``. For 3D data, a
            list shaped ``[N]``. Every entry is an integer array with shape
            ``(n_peaks, 2)`` containing ``(y, x)`` peak coordinates, or a
            :class:`PeakDetectionResult` when ``return_details=True``.
            ``return_scan=True`` instead returns the same structured result
            as :meth:`DiffractionSource.get_peaks` without a destination.

        Notes
        -----
        Use :meth:`get_centers` afterward when the detected coordinates should
        be refined independently within each diffraction pattern.
        """
        if self.ndim not in (3, 4):
            raise ValueError("HyperData.get_peaks requires a 3D or 4D dataset.")
        _require_pattern_axes(self.axis_names, 'get_peaks')
        if self.is_polar:
            raise ValueError(
                "get_peaks requires Cartesian diffraction patterns; "
                "use to_cartesian() before peak detection."
            )

        for name, value in (('return_scan', return_scan), ('return_details', return_details),
                            ('progress', progress)):
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f'{name} must be boolean.')
        if return_scan and return_details:
            raise ValueError('Choose return_scan for a collection or return_details for per-pattern entries.')
        if return_scan and self.is_cepstral:
            raise ValueError('return_scan=True requires Cartesian diffraction coordinates, not EWPC. '
                             'Use return_details=True for individual cepstral peak detections.')
        if self.dtype.kind not in 'biuf':
            raise TypeError('get_peaks requires real-valued diffraction intensities.')
        if not return_scan and (intensity_radius is not None or coords_units != 'pixels'):
            raise ValueError('intensity_radius and coords_units require return_scan=True.')
        if intensity_radius is not None:
            intensity_radius = _finite_peak_scalar(intensity_radius, 'intensity_radius', positive=True)
        shape = self.shape[:-2]
        if real_mask is not None:
            if self.ndim != 4:
                raise ValueError("real_mask is only supported for 4D datasets.")
            real_mask = np.asarray(real_mask)
            if real_mask.shape != shape:
                raise ValueError(f"real_mask must have shape {shape}, got {real_mask.shape}.")
            if real_mask.dtype.kind != 'b':
                raise TypeError("real_mask must be a boolean array.")

        options = _validate_peak_options(
            radius, min_distance, trench_width, kernel_amp, trench_amp,
            threshold_abs, threshold_rel, r_range, n_fold, sym_mode,
            sym_tolerance_px, center_tolerance_px, orbit_min_fraction,
            reorder, return_details or return_scan,
        )
        detector = self._spawn_reciprocal(np.broadcast_to(np.zeros((), self.dtype), self.pattern_shape))
        options = _peak_scan_options(detector, center, options)
        if return_scan:
            units, scale, mode = _resolve_unit_mode(
                coords_units, self.reciprocal_units, self.reciprocal_conv_factor, label='coords_units',
            )
            geometry = dict(self._coordinate_metadata(), acquisition_metadata=self.acquisition_metadata,
                            rq_calibration=self.rq_calibration)
            metadata = _peak_scan_metadata(
                self.shape, self.dtype, deepcopy(geometry), options, options['center'],
                intensity_radius, mode, units, history=self.history(),
            )
            result = _new_peak_scan(metadata)
        else:
            entries = np.empty(shape, dtype=object)
        for index in tqdm(np.ndindex(shape), total=int(np.prod(shape)),
                          desc='Detecting peaks', disable=not progress):
            processed = real_mask is None or bool(real_mask[index])
            if processed:
                detected = _detect_scan_peaks(detector, options, self.array[index], index)
            else:
                detected = np.empty((0, 2), dtype=int)
                if return_details or return_scan:
                    detected = PeakDetectionResult(
                        detected, np.empty(0, dtype=float), np.empty(0, dtype=bool), np.empty(0, dtype=int),
                    )
            if return_scan:
                entry = _peak_entry(detected, self.array[index], detector, scale, intensity_radius)
                for field, values in entry.items():
                    getattr(result, field)[index] = values
                result.processed_mask[index] = processed
            else:
                entries[index] = detected
        return result if return_scan else entries.tolist()

    def get_centers(self, r, ref_coords, method='CoM', real_mask=None, *, progress=True,
                    return_details=False, iterations=1, max_shift=None, min_snr=None,
                    noise_sigma=None, template=None, min_fit_score=None, min_support=None,
                    overlap='independent', max_group_size=4, disk_radius=None):
        """Refine a shared or per-pattern set of Bragg peak coordinates.

        Parameters
        ----------
        r : float or sequence of floats
            Window radius in detector pixels, or one radius per peak.
        ref_coords : array-like or nested list
            Absolute ``(Ky, Kx)`` pixels, as one ``(n_peaks, 2)`` table shared
            across the scan or one table per scan position. Dense arrays
            have shape ``(Ry, Rx, n_peaks, 2)`` or ``(N, n_peaks, 2)``.
            Nested lists and scan-shaped object arrays such as
            ``PeakScanResult.coords`` (in pixels) can have different counts.
            Pass a pixel-space ``PeakScanResult`` or ``PeakDetectionResult``
            directly to exclude synthetic rows and preserve skipped patterns.
        method : str, default 'CoM'
            ``'CoM'`` uses raw counts. ``'background_com'`` uses signed
            excess over an annular median. ``'gaussian_background'`` fits
            a positive axis-aligned Gaussian, two widths and a local plane
            on real disk pixels. ``'template'`` fits the continuous shift,
            amplitude and background plane of a supplied patch.
            ``'disk_edge'`` fits the circular edge of an isolated Bragg disk
            with a local background plane and smoothly varying interior.
            Use this when the brightest part of a disk is off center.
            A strongly noncircular rim can return ``'noncircular_edge'``.
            Do not use this fit on overlapping or partly obscured disks.
            The original ``'gaussian'``
            and ``'elliptical_gaussian'`` masked fits remain available.
        real_mask : ndarray of bool, optional
            Only for 4D scans. False entries skip refinement and yield zeros
            with the original peak count, not measured coordinates.
        progress : bool, default True
            Show a single scan progress bar.
        return_details : bool, default False
            Return a :class:`PeakMeasurements` table with physical measurements,
            status and conditional center errors. Failed or masked coordinates
            are NaN. Ordinary array calls retain zeros for masked positions.
        iterations : int, default 1
            Maximum number of refinement passes. Recenter on the previous
            estimate until movement is below 0.001 px. Signal diagnostics
            always use the original seed, not a brighter displaced aperture.
        max_shift : float, optional
            Bound total displacement in pixels. The upper limit is always
            the original radius; use a smaller bound for close neighbors.
        min_snr : float, optional
            Reject disk-to-ring contrast below this SNR and reject unknown noise.
            No SNR cutoff by default. A positive uniform disk is never a peak.
        noise_sigma : float, optional
            Known positive per-pixel noise SD in intensity units. Otherwise
            use sample SD in the ring. A constant ring means unknown noise.
        min_fit_score : float, optional
            Minimum fraction (0 to 1) of variation beyond a background plane
            explained by ``'gaussian_background'``, ``'template'`` or ``'disk_edge'``.
        min_support : int, optional
            Minimum number of 8-connected pixels at half prominence around
            the brightest pixel. Use 2 to reject isolated detector spikes
            only if true spots span multiple pixels.
        template : array-like, optional
            Required only for ``method='template'``. A finite odd-by-odd
            patch whose midpoint is the feature origin. Use a clean border.
        disk_radius : float, optional
            For ``method='disk_edge'`` only, approximate disk radius in
            detector pixels, at least 1.5 and smaller than every ``r``.
            This is a shared starting estimate, not a fixed radius. The
            fit allows up to 25 percent variation within the window.
            If omitted, initialize at 0.7 times each fitting radius.
            Include a few pixels of margin beyond the rim. Inspect
            ``result.disk_radius_px`` and ``result.plot_spot(...)`` with
            ``return_details=True``. Use a peak model for unresolved spots.
        overlap : {'independent', 'joint'}, optional
            Default: fit each seed independently. With ``'joint'`` and
            ``method='gaussian_background'`` or ``'template'``, fit connected
            groups of overlapping seed disks simultaneously. Uses one fixed
            union of measured pixels (``iterations=1``), one background
            plane, and separate amplitudes, centers and (for Gaussians)
            widths. Isolated seeds keep the ordinary single-spot fit.
            Supply one seed per expected reflection. No new seeds are
            generated. Fitted neighbors are subtracted for local photometry.
            A group can be rejected if its members cannot be distinguished.
            A strong residual suggesting the wrong template width gives
            ``'template_mismatch'``, not an automatic template rescaling.
        max_group_size : int, default 4
            Limit the number of components per joint fit. Larger connected
            groups receive ``'group_too_large'`` rather than being split
            into overlapping subproblems. Reduce radii or raise the limit
            only after inspecting the affected windows.

        Returns
        -------
        ndarray, list or PeakMeasurements
            Per-pattern tables in the input order. Arrays use ``(Ky, Kx)``
            detector pixels; ragged coordinate-only returns are nested lists.

        Notes
        -----
        Details, quality options and new estimators require finite disk pixels
        and positive net signal. The background ring extends from ``r`` to
        ``r + max(2, r/2)`` and needs eight finite pixels. If SNR is low,
        noise alone can pass a positivity test. Verify thresholds on controls.
        If two accepted rows converge within 0.001 pixel, both are marked
        ``'coincident'`` rather than double counting the same measurement.
        """
        self._check_peak_axes('get_centers')
        return _refine_centers(
            self.array, r, ref_coords, method, real_mask=real_mask, progress=progress,
            return_details=return_details, iterations=iterations, max_shift=max_shift,
            min_snr=min_snr, noise_sigma=noise_sigma, template=template, min_fit_score=min_fit_score,
            min_support=min_support, overlap=overlap, max_group_size=max_group_size,
            disk_radius=disk_radius,
            real_units=self.real_units, real_conv_factor=self.real_conv_factor,
            real_origin=self.real_origin,
        )

    def compare_localization(self, r, ref_coords, methods=('CoM', 'background_com', 'gaussian_background'),
                             *, real_mask=None, iterations=1, template=None, disk_radius=None,
                             max_shift=None, min_snr=None, min_support=None, noise_sigma=None,
                             workers=1, progress=True):
        """Compare independent Bragg spot fits using the same seeds and detector pixels.

        Parameters
        ----------
        r, ref_coords
            As in :meth:`get_centers`: window radius in pixels and absolute
            (Ky, Kx) seeds. A shared table, dense indexed scan, ragged tables
            or pixel-space peak results are accepted. A row must describe
            the same candidate across methods, not necessarily across scans.
        methods : sequence of str
            Two or more distinct :meth:`get_centers` methods, in display
            order. Include 'disk_edge' for well-sampled, isolated circular
            disks. Include 'template' only with an explicit centered patch.
        real_mask, iterations, max_shift, min_snr, min_support, noise_sigma
            Common refinement settings; see :meth:`get_centers`. No implicit
            per-method filtering or extra recentering. Only independent fits
            are compared, not joint fits to unresolved neighbors.
        template, disk_radius
            A finite odd-sized reference patch, required only for 'template',
            and optional radius guess in pixels only for 'disk_edge'.
        workers : int, default 1
            Positive number of processes. Use more than one for expensive
            fits, not small inputs. Workers receive bounded batches, not a
            copy of the full scan. In scripts use a main guard for spawning.
        progress : bool, default True
            Display one progress bar over scan positions.

        Returns
        -------
        LocalizationComparison
            Contains one :class:`PeakMeasurements` per method. Index the result
            by name or call ``summary()``, ``show()`` or ``plot_spot()``. Distances
            are agreement, not error against a known center. Diagnostic
            arrays scale with peaks times methods; use a representative
            subset or :meth:`DiffractionSource.iter_localization` for large scans.
        """
        self._check_peak_axes('compare_localization')
        synthetic = None
        if isinstance(ref_coords, PeakDetectionResult):
            synthetic = np.broadcast_to(ref_coords.synthetic_mask,
                                        (*self.shape[:-2], len(ref_coords.coords)))
            ref_coords = ref_coords.coords
        plan = self._localization_plan(
            methods, r, iterations=iterations, template=template, disk_radius=disk_radius,
            max_shift=max_shift, min_snr=min_snr, min_support=min_support, noise_sigma=noise_sigma,
        )
        with _comparison_pool(workers, int(np.prod(self.shape[:-2]))) as pool:
            return _compare_localization(
                self, r, ref_coords, plan, synthetic_mask=synthetic, real_mask=real_mask,
                progress=progress, workers=workers, pool=pool,
            )

    @staticmethod
    def _localization_plan(methods, r, **options):
        """Bind the original spot fitter for both eager and streaming comparisons."""
        return _comparison_plan(methods, r, _spot_center_from_array, **options)

    def _check_peak_axes(self, operation):
        """Keep scan images and polar strips out of circular peak windows."""
        if self.ndim not in (3, 4):
            raise ValueError(f'{operation} requires a 3D stack or 4D scan.')
        _require_pattern_axes(self.axis_names, operation)
        if self.is_polar:
            raise ValueError(f'{operation} requires Cartesian coordinates; call to_cartesian() first.')


    def get_intensities(self,
                        r=6,
                        centers=None,
                        ref_coords=None,
                        method='CoM',
                        compute_resBg=False,
                        residual_frac=0.9,
                        real_mask=None,
                        *, progress=True, **resBg_kwargs):
        """Sum intensities inside circular windows, optionally refining peaks first.

        Parameters
        ----------
        r : float or sequence of floats, default 6
            Radius in pixels, or one radius per peak in each pattern.
        centers : array-like, nested list or PeakMeasurements, optional
            Absolute pixel coordinates in ``(Ky, Kx)`` order. Use a shared
            ``(n_peaks, 2)`` table, dense scan array, nested list or a
            scan-shaped object array of individual tables. For structured
            measurements, integrate around the refined centers (not the
            background-corrected seed windows in ``measurements.intensity``).
        ref_coords : array-like or nested list, optional
            If ``centers`` is omitted, refine these approximate coordinates
            before integration, without allocating a second scan of centers.
        method : str, optional
            Method for refining ``ref_coords``. For template or quality
            options first call ``get_centers`` and supply its result.
        compute_resBg : bool, default False
            Subtract residual background using the area of each clipped window.
        residual_frac : float, default 0.9
            Fraction of the estimated background per pixel to subtract.
        real_mask : ndarray of bool, optional
            Only for 4D scans. Skipped positions have zeros with the original
            peak count.
        progress : bool, default True
            Show a single scan progress bar.
        **resBg_kwargs
            Options for ``ReciprocalSpace.get_residualBg`` such as ``r_spots``.

        Returns
        -------
        ndarray or list
            One intensity per peak, preserving the scan and peak order, as
            a dense array or matching nested list of per-pattern arrays.
        """
        self._check_peak_axes('get_intensities')
        if isinstance(centers, PeakMeasurements):
            centers = centers._checked_centers(self.scan_shape, self.pattern_shape)
        infer = centers is None
        if infer and ref_coords is None:
            raise ValueError("ref_coords is required when centers is None.")

        def integrate(pattern, coords):
            if infer:
                coords = _refine_centers(pattern, r, coords, method)
            if compute_resBg:
                return self._spawn_reciprocal(pattern).get_intensities(
                    r=r, centers=coords, compute_resBg=True,
                    residual_frac=residual_frac, **resBg_kwargs,
                )
            return _peak_intensities_from_array(pattern, r, coords)

        return _map_peak_tables(
            self.array, ref_coords if infer else centers,
            'ref_coords' if infer else 'centers', integrate, refine=False,
            real_mask=real_mask, progress=progress, description='Integrating peaks',
        )

    
    def get_residualBg(self, r=6, centers=None, ref_coords=None,
                       method='CoM', **resBg_kwargs):
        """Measure residual Bragg backgrounds for a 3D stack or 4D scan.

        ``centers`` may be a shared ``(n_peaks, 2)`` coordinate array, a
        scan-shaped array, or a ragged list following the scan layout. If it
        is omitted, ``ref_coords`` is required for center refinement.

        ``bg_method='rings'`` returns one value per peak: a scan-shaped
        ndarray when counts agree, or a nested list when they differ.
        ``'rings_mean'`` and ``'grimms_ring'`` return one scalar per pattern,
        with shape ``(N,)`` or ``(Ry, Rx)`` respectively.
        Additional keyword arguments go to ``ReciprocalSpace.get_residualBg``.
        """
        self._check_peak_axes('get_residualBg')
        if isinstance(centers, PeakMeasurements):
            centers = centers._checked_centers(self.scan_shape, self.pattern_shape)
        if centers is None:
            if ref_coords is None:
                raise ValueError("Provide centers or ref_coords for background estimation.")
            centers = self.get_centers(r, ref_coords=ref_coords, method=method)

        bg_method = resBg_kwargs.get('bg_method', 'rings')
        if bg_method not in ('rings', 'rings_mean', 'grimms_ring'):
            raise ValueError(
                "bg_method must be 'rings', 'rings_mean', or 'grimms_ring'."
            )
        scan_shape = self.shape[:-2]
        center_array, layout = _peak_layout(centers, 'centers', scan_shape)

        backgrounds = np.empty(scan_shape, dtype=object if bg_method == 'rings' else float)
        for index in tqdm(
            np.ndindex(*scan_shape), total=int(np.prod(scan_shape)),
            desc='Computing residual backgrounds',
        ):
            local_centers = np.asarray(center_array[index] if layout else center_array, dtype=float)
            if not local_centers.size:
                local_centers = np.empty((0, 2))
            if local_centers.ndim != 2 or local_centers.shape[1] != 2:
                raise ValueError(
                    f"centers at scan index {index} must have shape (n_peaks, 2)."
                )
            value = self._spawn_reciprocal(self.array[index]).get_residualBg(
                centers=local_centers, **resBg_kwargs,
            )
            backgrounds[index] = np.asarray(value, dtype=float) if bg_method == 'rings' else float(value)

        if bg_method != 'rings':
            return backgrounds
        if backgrounds.size == 0:
            return np.empty(scan_shape + (0,), dtype=float)
        vectors = list(backgrounds.flat)
        if all(vector.shape == vectors[0].shape for vector in vectors):
            return np.stack(vectors).reshape(scan_shape + vectors[0].shape)
        return backgrounds.tolist()

    def get_strain_reference(self, centers, mask=None, *, method='mean', min_observations=1,
                             peak_units='pixels', min_snr=None, min_fit_score=None,
                             min_support=None, center_se=None, weights=None):
        """Estimate a shared strain reference from indexed diffraction peaks.

        Parameters
        ----------
        centers : array-like or PeakMeasurements
            Dense ``(*scan_shape, peaks, 2)`` coordinates in (Ky, Kx) order.
            Each row must denote the same reflection across patterns. Use
            NaN for missing rows. Do not average independently detected lists.
        mask : array-like of bool, optional
            Reference positions (Ry, Rx) or (N,). Defaults to all processed
            positions. Independent of the real_mask used for strain reporting.
        method : {'mean', 'median', 'robust_mean', 'weighted_mean'}
            Arithmetic mean, componentwise median, iteratively reweighted
            radial Huber mean or precision-weighted mean. The robust method
            starts at the coordinate median and fixes its clipping distance at
            1.5 times the median radial residual (with a roundoff floor).
        min_observations : int
            Minimum usable patterns per reflection. Unsupported rows remain
            in place as NaN. A single pattern cannot estimate spatial spread.
        peak_units : {'pixels', 'calibrated'}
            Coordinates, spread and standard errors use these units.
            PeakMeasurements always use pixels.
        min_snr, min_fit_score, min_support : optional
            Apply the same per-observation cuts as get_strains. These options
            require PeakMeasurements. Failed fits cannot be reinstated.
        center_se : scalar or array-like, optional
            Coordinate localization standard errors: one scalar, (Ky, Kx)
            pair, (peaks, 2) table, or same shape as centers. Defaults to
            measured center_se_px when available. NaN means unknown. Only
            the selected positions are stored. For Monte Carlo using plain
            arrays, provide center_se to get_strains for the full scan.
        weights : array-like, optional
            For weighted_mean only: nonnegative ``(*scan_shape, peaks)`` weights.
            Zero or NaN excludes an observation. Otherwise use inverse mean
            coordinate variance from positive localization errors.

        Returns
        -------
        StrainReference
            Snapshot with the reference coordinates, contributing positions,
            counts, spread and estimated sampling errors. Pass directly as
            ref_centers to get_strains. A consistent reference is not proof
            of an undeformed crystal.
        """
        return _build_reference(
            self, centers, mask, method=method, min_observations=min_observations,
            peak_units=peak_units, min_snr=min_snr, min_fit_score=min_fit_score,
            min_support=min_support, center_se=center_se, weights=weights,
        )

    def reference_sensitivity(self, centers, reference_masks, *, method='mean',
                              reference_options=None, **fit_options):
        """Refit the same scan relative to several regions, first as baseline.

        Supply dense indexed centers and two or more Boolean reference_masks.
        Each fit receives the same get_strains keywords, including any
        real_mask. Measurement thresholds, peak_units and center_se also
        apply during reference estimation unless overridden in the optional
        reference_options dictionary. Use method for the reference estimator.

        Returns a ReferenceSensitivity object. Its compare method separates
        a common offset from spatial changes and counts sign reversals
        only on positions fitted in every run. Fits may choose different
        assignments; use match_peaks='ordered' for known correspondence.
        """
        return _reference_sensitivity(self, centers, reference_masks, method,
                                      reference_options, fit_options)

    def get_strains(self, centers=None, ref_centers=None, ang=0, g_vector=None,
                    r_CoM=None, r_inner=None, r_outer=None, intensity_array=None,
                    intensity_percentile=None, intensity_clip='both',
                    real_mask=None, ewpc=False, match_peaks='auto',
                    fit_translation=False, min_peak_pairs=2,
                    return_transform=False, center=None, peak_units='pixels',
                    max_condition_number=1e8,
                    reject_peak_outliers=False, outlier_threshold=3.5,
                    outlier_min_peak_pairs=None, outlier_min_peak_fraction=None,
                    outlier_max_iterations=2,
                    outlier_space='radial_angular',
                    outlier_method='auto_mixture',
                    outlier_bic_delta=0.0, *, output_frame='reciprocal',
                    match_radius=None, initial_rotation=None, initial_transform=None,
                    initial_translation=None, ambiguity_ratio=None,
                    matching_iterations=5, progress=True, uncertainty=None,
                    min_snr=None, min_fit_score=None, min_support=None, weighting=None,
                    prediction_tolerance=None, weight_cap=None,
                    n_samples=None, random_state=None, center_se=None,
                    reference_se=None, reference_noise='auto', return_samples=False,
                    bootstrap_groups=None):
        """
        Calculate strain and rotation maps from Bragg peak centers.

        This method fits the best 2D linear transform from reference peak
        coordinates to measured peak coordinates at each diffraction pattern,
        then extracts strain from the polar stretch matrix. Peak sets are not
        required to have the same size or order. By default, reference and
        measured peaks are paired by a one-to-one, neighborhood-gated spatial
        assignment before fitting. Unrelated peaks may remain unmatched;
        centroids of unequal peak sets are not assumed to be comparable.

        Peak coordinates and diagnostic fitted matrices use ``(Ky, Kx)``
        order. For default reciprocal output at ``ang=0``, the stretch matrix
        ``U`` gives ``eyy = 1 - U[0, 0]`` and ``exx = 1 - U[1, 1]``.
        Map indices retain the input scan order ``(Ry, Rx)``. The named
        result components (and tuple unpacking order) remain ``exx, eyy,
        exy, erot``. Real-frame output converts the fitted transform using
        stored R/Q calibration before extracting the Cartesian tensor.

        Matching options
        ----------------
        ``match_radius`` bounds pair distances in the supplied peak units;
        None uses 45% of the median nearest-reference-peak separation.
        ``initial_rotation`` is a Cartesian counterclockwise angle in degrees,
        scalar or scan-shaped. ``initial_transform`` instead accepts a global
        or scan-shaped (2, 2) reference-to-measured matrix in (ky, kx) order.
        These mutually exclusive guesses select candidates only; fitting
        estimates the full transform and retains its rotation. Optional
        ``initial_translation`` uses (ky, kx) units and requires
        ``fit_translation=True``. Without it, translation consensus is sought
        without relying on peak-set centroids. ``ambiguity_ratio`` between
        zero and one optionally rejects pairs whose distance is too close to
        that of a competing candidate (smaller is stricter). The default
        retains pairs while reporting their geometric confidence margins.
        Explicit ``match_peaks='hungarian'`` allows unrestricted assignment
        if no match_radius is supplied; ``'ordered'`` trusts supplied pairing.
        ``'auto'`` and ``'nearest'`` use the neighborhood gate.

        Parameters
        ----------
        centers : ndarray, nested list or PeakMeasurements, optional
            Measured peak centers in ``(Ky, Kx)`` order. Use
            ``(Ry, Rx, n_peaks, 2)`` for scans or ``(N, n_peaks, 2)``
            for stacks. A nested list or scan-shaped object array, e.g.
            ``PeakScanResult.coords``, may hold different peak counts.
            Pass :class:`PeakMeasurements` directly to honor failed rows
            and skipped positions before matching. This requires the original
            scan and detector shapes and ``peak_units='pixels'``.
        ref_centers : StrainReference, ndarray or nested list, optional
            Pass a result from get_strain_reference to use its coordinates
            and retain the reference in the returned StrainResult. Otherwise:
            Global ``(n_ref_peaks, 2)`` coordinates or local references
            matching the scan layout of ``centers``. If omitted, only dense
            centers with corresponding peak rows can be averaged. The
            reference is the mean of the brightest 5% of scan positions by
            integrated annular intensity, intersected with ``real_mask``.
            Brightness is a heuristic, not evidence of zero strain.
        r_inner, r_outer : float, optional
            Pixel radii of the reference-selection annulus (inner edge included,
            outer edge excluded). Supply both or neither. Defaults to 60% and
            80% of the mean detector half-width, respectively.
        ang : float, optional
            In-plane angle in degrees used to rotate the reporting basis of
            the fitted strain tensor, not the scan image. At the default 0,
            ``exx`` follows kx and ``eyy`` follows ky; these directions need
            not coincide with the real-space scan axes. A 90-degree basis
            rotation exchanges ``exx`` and ``eyy`` and reverses ``exy`` without
            moving scan pixels or changing the fitted local rotation.
            Determine this angle from the acquisition's coordinate frames;
            it is not inferred from the strain map. This manual correction
            applies only to ``output_frame='reciprocal'``. A nonzero value
            with real-frame output raises an error to prevent two corrections.
        output_frame : {'reciprocal', 'real'}, keyword-only, optional
            Reporting directions for the strain tensor. The default
            ``'reciprocal'`` reports in detector directions and ignores
            stored R/Q calibration. Both outputs account for the opposite
            vertical signs of pixel and calibrated peaks. ``'real'`` requires
            ``self.rq_calibration`` and automatically uses its rotation and
            optional reflection. R/Q directions are Cartesian (x right,
            y up); pixel peaks (y down) and calibrated peaks (ky up) are
            converted accordingly. Real-frame components form ``I - U``;
            ``erot`` is positive counterclockwise and reflections are handled
            through the full basis matrix. Map pixels and peak-fit diagnostics
            remain in their original coordinates. Recorded acquisition scan
            rotation is not used as a substitute for R/Q calibration.
        g_vector : optional
            Retained for compatibility with older calls. The least-squares
            implementation uses all matched peaks rather than selecting a
            hexagonal g-vector pair.
        r_CoM : float, optional
            Radius passed to ``get_centers`` when measured centers are not
            supplied.
        min_snr : float, optional
            With ``PeakMeasurements`` only. Exclude rows below this contrast
            SNR or with unknown noise. This cannot reinstate a failed peak.
        min_fit_score : float, optional
            Exclude Gaussian-background, disk-edge or template fits below
            this explained fraction (0 to 1). Requires ``PeakMeasurements``.
        min_support : int, optional
            Minimum connected pixels at half prominence. Requires ``PeakMeasurements``.
        weighting : {None, 'intensity', 'inverse_variance'}, optional
            With ``PeakMeasurements`` only. Default equal weights unless
            ``intensity_array`` is supplied. Use positive net intensity, or
            ``2 / (se_Ky**2 + se_Kx**2)`` with 'background_com',
            'gaussian_background', 'disk_edge' or 'template'. Excludes unavailable weights
            instead of falling back to equal weights. These weights are for
            the measured centers only, assuming a fixed reference and one
            scalar precision per peak. They are not a correction for bias
            or a substitute for ``uncertainty='jackknife'``. Do not combine
            with ``intensity_array``.
        weight_cap : float, optional
            Limit any positive fit weight to this multiple (at least 1)
            of the median among retained pairs. Applies to ``weighting``
            or ``intensity_array``, after matching and rejection. The
            jackknife keeps these weights fixed. Without a cap the original
            weights are used. Capping is not an outlier test.
        intensity_array : ndarray or nested list, optional
            Optional peak weights. If supplied, weights are matched to measured
            peaks and used in the least-squares fit. Each local weight vector
            must match either all measured peaks or their finite subset.
        intensity_percentile : float or None, optional
            If supplied with ``intensity_array``, discard measured peaks with
            local outlier intensities before matching and fitting. With the
            default ``intensity_clip='both'``, the percentile is split evenly
            between tails, so ``intensity_percentile=10`` removes the lowest
            5% and highest 5% of finite measured peaks in each diffraction
            pattern.
        intensity_clip : {'both', 'lower', 'upper'}, optional
            Which intensity tail(s) to clip when ``intensity_percentile`` is
            supplied. ``'lower'`` clips only weak peaks, ``'upper'`` clips only
            bright outliers, and ``'both'`` clips both tails.
        real_mask : ndarray[bool] or None, optional
            Only used for 4D scan-shaped centers. Boolean mask of shape
            ``(Ry, Rx)`` defining which real-space positions should have strain
            computed. Masked-out positions remain NaN in strain/transform maps
            and have zero match counts.
        ewpc : bool, optional
            If True, invert the fitted reciprocal-space transform before
            extracting strain.
        match_peaks : {'auto', 'iterative', 'ordered', 'nearest', 'hungarian'}, optional
            ``'auto'`` (default) and ``'nearest'`` use one-to-one spatial
            neighborhood-gated assignment regardless of count or input order.
            ``'iterative'`` repeats assignment after each fitted transform.
            ``'hungarian'`` is unrestricted unless match_radius is supplied.
            Use ``'ordered'`` only when corresponding peaks are already at
            matching indices in both inputs, including after intensity filtering.
        matching_iterations : int, default 5
            Maximum fits for ``'iterative'`` including the first. Stops on
            stable pairs, a cycle, or failure. Retains the solution with the
            largest sum of positive ``1 - (residual / match_radius)**2``
            over retained pairs, then the most inliers and lowest RMSE.
            With predictive rejection, use adjusted held-out errors instead
            of residuals when all are estimable. Search again for each
            retained peak using its held-out position if within one gate
            radius of the fitted prediction. Use the fitted transform for
            all other rows. This prevents a bright candidate from steering
            its own search. Diagnostic-only prediction does not move gates.
            This local refinement does not resolve unknown crystal symmetries.
        match_radius : float or None
            Maximum distance from predicted to measured peaks in the supplied
            peak units. Default: 45% of the median nearest-neighbor spacing of
            the predicted reference (fixed on the first pass for iterative fits).
        initial_rotation : float or scan-shaped array, optional
            Cartesian counterclockwise degrees for the first assignment. The
            final fit includes the full rotation, not just its correction.
        initial_transform : (2, 2) or scan-shaped array of matrices, optional
            Initial reference-to-measured matrix in (Ky, Kx) order instead of
            initial_rotation. Applied about the resolved center.
        initial_translation : (2,) or scan-shaped array of pairs, optional
            Initial (Ky, Kx) shift, in peak units. Requires fit_translation.
        ambiguity_ratio : float in (0, 1), optional
            Reject pairs whose distance relative to the nearest alternative
            exceeds this ratio. None disables ambiguity filtering.
        progress : bool, default True
            Show a scan progress bar.
        fit_translation : bool, optional
            If True, fit and remove an additional translation term after
            subtracting ``center`` so detector shifts are not interpreted as
            strain.
        min_peak_pairs : int, optional
            Minimum number of matched peak pairs required to fit a transform.
            With ``fit_translation=True``, at least three non-collinear pairs
            are required even if this value is smaller.
        return_transform : bool, optional
            If True, attach transforms, row indices, per-peak coordinates,
            residuals, and iteration histories for ``result.plot_matches``.
            These snapshots use additional memory. The diagnostics dictionary
            remains the fifth item when unpacking or indexing the result.
        uncertainty : {None, 'jackknife', 'monte_carlo'}, optional
            The jackknife leaves one contributing pair out and refits the remaining
            pairs with the same weights, translation policy and reporting
            frame. The selected matches and outlier decisions stay fixed.
            Requires at least three contributing pairs (four for translation)
            and a valid fit for every omission. Estimates are conditional
            sensitivity indicators, not full experimental error bars. Adds
            one solve per contributing pair and extra result maps. With
            ``return_transform=True``, ``matching_information`` also stores
            ``leave_one_out_changes`` in inlier row order with columns
            (exx, eyy, exy, erot), as omitted fit minus full fit.
            Monte Carlo instead repeats the transform after perturbing
            measured coordinates and optionally the reference. Matches,
            weights, rejection, chosen origin and reporting frame stay fixed.
            Both return conditional standard errors in the four ``*_se`` fields.
            Invalid draws invalidate the local SE, not the nominal fit.
        n_samples, random_state : int, optional
            Monte Carlo only: at least two draws (default 500) and a
            nonnegative seed. None generates a seed stored on the result.
        center_se : scalar or array-like, optional
            Independent Gaussian coordinate standard errors in peak units.
            Scalar, (Ky, Kx) pair, (peaks, 2) or dense centers shape. The
            default uses PeakMeasurements.center_se_px. For ragged data
            supply one scalar, one pair or PeakMeasurements. Unknown errors
            yield missing estimates. A zero explicitly fixes a coordinate.
            Joint-fit errors are marginal: covariance is not inferred.
        reference_noise : {'auto', 'shared', 'fixed', 'independent', 'bootstrap'}
            For Monte Carlo, auto uses shared noise for a StrainReference
            built from the same indexed centers (also for inferred means),
            fixed for plain coordinate tables and independent if reference_se
            is given. Shared means each contributing measurement is perturbed
            once per draw, with its error reused in its reference and its fit.
            Fixed perturbs measured coordinates only. Independent uses a
            single noisy global table per draw, assuming independent rows.
            Bootstrap instead resamples whole contributing scan positions
            with replacement, holding measurements fixed. It estimates only
            sensitivity to reference sampling, not combined measurement error.
            Invalid or missing replicates are not dropped.
        bootstrap_groups : integer array, optional
            Only for ``reference_noise='bootstrap'``. Give each position in
            the reference scan an acquisition group label, e.g. a scan line
            when errors are correlated within but independent between lines.
            All integer labels are valid, including zero. Unused positions
            are ignored. Draw whole groups with replacement, retaining all
            observations and their weights within each selected group.
            Each fitted reflection needs two or more contributing groups.
            Many independent groups are needed for meaningful intervals.
            Omit for ordinary position resampling. This affects only the
            simulation, not the reference object's marginal center errors.
        reference_se : scalar or array-like, optional
            Independent reference coordinate errors, same conventions as
            center_se for one global table. In independent mode this defaults
            to StrainReference.center_se. Do not assume independence for a
            reference derived from the measured positions.
        return_samples : bool, default False
            Retain all Monte Carlo realizations for paired contrasts. Costs
            32 bytes per position per draw, in addition to the result maps.
        center : (Ky, Kx), 'midpoint', 'centroid' or None, optional
            Peak-coordinate origin. None uses current beam metadata and then
            the detector midpoint (zero in calibrated units). A cepstral
            dataset uses its stored zero-frequency pixel. ``'midpoint'``
            ignores stored centers. ``'centroid'`` explicitly selects the
            legacy mean of finite reference peaks, or measured peaks when
            no reference is supplied; incomplete peak sets can bias it.
        peak_units : {'pixels', 'calibrated'}, optional
            Units of supplied ``centers``, ``ref_centers``, and explicit
            ``center``. Pixel ``(Ky, Kx)`` coordinates are the default.
            Calibrated reciprocal ``(Ky, Kx)`` coordinates use positive Ky
            upward and require stored reciprocal calibration. If the beam
            center comes from pixel metadata, it is converted automatically.
            Automatic center finding is pixel-only.
        max_condition_number : float, optional
            Reject peak configurations whose weighted reference design matrix
            exceeds this condition number. Such patterns remain NaN in the
            strain maps rather than producing unstable strain estimates.
            A fitted reflection is also invalid (``reflected_transform``).
            Align the handedness of reference and measured peaks first. A
            mirrored R/Q calibration is a valid change of reporting basis.
        reject_peak_outliers : bool, optional
            If True, reject matched measured peaks that are poorly explained
            by the fitted strain transform. Rejection is performed after an
            initial transform fit and before the final strain fit.
        outlier_threshold : float, optional
            Robust z-score threshold used only when
            ``outlier_method='robust_zscore'``. With
            ``outlier_space='radial_angular'``, radial and angular residual
            z-scores are combined as a Euclidean score.
        outlier_min_peak_pairs : int or None, optional
            Minimum number of matched peak pairs required to attempt outlier
            rejection and the minimum number of pairs that must remain after
            rejection. If rejecting a candidate set would leave fewer pairs,
            only the most extreme candidates are rejected. The default of 4
            lets a six-peak pattern drop up to two outlier peaks while keeping
            enough peaks for a stable 2D transform fit. Mutually exclusive
            with ``outlier_min_peak_fraction``.
        outlier_min_peak_fraction : float or None, optional
            Alternative to ``outlier_min_peak_pairs``. If supplied, the local
            outlier minimum is ``ceil(fraction * n_reference_peaks)`` for each
            diffraction pattern, with a floor of 2 pairs. For example, ``0.5``
            requires half the local reference peak count to remain.
        outlier_max_iterations : int, optional
            Maximum number of initial-fit/reject cycles before the final fit.
        outlier_space : {'radial_angular', 'cartesian', 'distance'}, optional
            Residual coordinate system used for robust z-score outlier
            detection. The
            ``'radial_angular'`` mode resolves residuals into radial and
            tangential components relative to ``center`` and normalizes by
            peak radius.
        outlier_method : {'auto_mixture', 'robust_zscore', 'predictive'}, optional
            Peak-rejection strategy. ``'auto_mixture'`` fits the strain
            transform first, models the post-fit residual distances as either
            one population or two populations using BIC, and rejects the
            high-residual population only when the two-population model is
            preferred. ``'robust_zscore'`` uses ``outlier_threshold``.
            ``'predictive'`` predicts each position from all other matched
            pairs with equal weight, including any fitted translation.
            By default this only records distances. For rejection, also
            specify ``reject_peak_outliers=True`` and ``prediction_tolerance``.
            The final strain fit uses the requested weights. With predictive
            screening or a weight cap, nonpositive and nonfinite supplied
            weights are excluded before matching, not treated as evidence.
        prediction_tolerance : float, optional
            Positive maximum adjusted prediction error, in ``peak_units``,
            required only for predictive rejection. Choose from known-good
            patterns, not from a universal cutoff. The score is Euclidean
            prediction error times ``sqrt(1 - leverage)``, correcting for
            extrapolation under equal independent noise. It is not a
            probability or a noise-normalized z-score. On each pass remove the
            unique worst pair above tolerance and recompute. Respect the
            configured minimum and retain at least 3 pairs (4 with fitted
            translation). Stop on a tie or an unsolvable deletion. A valid
            fit may still exceed the tolerance: use ``quality_mask`` with
            ``max_prediction_score`` to exclude unresolved fits.

            With ``return_transform=True``, each successful pattern's
            ``matching_information`` contains a ``prediction`` dictionary:
            ``initial_errors`` and ``initial_predictions`` use all assigned
            pairs, ``errors`` and ``predictions`` use the retained set
            (or the decision pass for rejected pairs). ``initial_scores``
            and ``scores`` are the adjusted distances. These follow
            ``matched_measured_indices`` order. ``removed_measured_indices``
            and ``removed_reference_indices`` give the original rows in
            rejection order. ``fit_weights`` follows the final inlier order.
        outlier_bic_delta : float, optional
            Extra BIC margin required before the automatic mixture method
            accepts a two-population residual model. The default ``0`` uses
            the standard BIC preference. Larger values make automatic
            rejection more conservative.

        Returns
        -------
        StrainResult
            Named strain and rotation maps, fit-quality maps, optional
            diagnostics, real-space scan calibration, and reporting-frame
            metadata. ``result.rq_calibration`` is the calibration used for
            real output, and ``result.output_basis_matrix`` records the basis
            transform. Diagnostic transforms and translations remain in the
            supplied peak-coordinate frame. Strains are
            dimensionless; rotation is in radians. The result also supports
            four-value unpacking and indexed access used by older notebooks.

        Examples
        --------
        >>> result = data.get_strains(centers=measured, ref_centers=reference)
        >>> exx_image = result.as_real_space('exx')
        >>> fit_error = result.relative_fit_rmse
        >>> exx, eyy, exy, erot = result
        >>> real_result = data.get_strains(
        ...     centers=measured, ref_centers=reference, output_frame='real',
        ... )  # Requires data.set_rq_calibration(...) first.
        """
        _require_pattern_axes(self.axis_names, 'get_strains')
        n_samples = _simulation_options(uncertainty, n_samples, random_state, center_se,
                                        reference_se, reference_noise, return_samples, bootstrap_groups)
        if self.is_polar:
            raise ValueError('get_strains requires Cartesian peak coordinates, not a polar dataset.')
        if not isinstance(progress, (bool, np.bool_)):
            raise TypeError('progress must be boolean.')
        if (isinstance(matching_iterations, bool) or not isinstance(matching_iterations, Integral)
                or matching_iterations < 1):
            raise ValueError('matching_iterations must be a positive integer.')
        if isinstance(min_peak_pairs, bool) or not isinstance(min_peak_pairs, Integral) or min_peak_pairs < 2:
            raise ValueError('min_peak_pairs must be an integer of at least 2.')
        min_peak_pairs = max(int(min_peak_pairs), 3 if fit_translation else 2)
        if not isinstance(output_frame, str):
            raise ValueError("output_frame must be 'reciprocal' or 'real'.")
        output_frame = output_frame.strip().lower()
        if output_frame not in ('reciprocal', 'real'):
            raise ValueError("output_frame must be 'reciprocal' or 'real'.")
        if isinstance(ang, (bool, np.bool_)) or not np.isscalar(ang):
            raise ValueError('ang must be a finite scalar angle in degrees.')
        try:
            ang = float(ang)
        except (TypeError, ValueError) as exc:
            raise ValueError('ang must be a finite scalar angle in degrees.') from exc
        if not np.isfinite(ang):
            raise ValueError('ang must be a finite scalar angle in degrees.')
        used_rq_calibration = None
        if output_frame == 'real':
            if ang != 0:
                raise ValueError(
                    "output_frame='real' uses rq_calibration; leave ang=0. "
                    "Use output_frame='reciprocal' for a manual basis angle."
                )
            used_rq_calibration = self.rq_calibration
            if used_rq_calibration is None:
                raise ValueError(
                    "output_frame='real' requires stored rq_calibration. "
                    "Use set_rq_calibration(...) or apply a compare_rq(...) "
                    "calibration before calculating real-frame strain."
                )

        def _validate_strain_center(center_value):
            center_array = np.asarray(center_value, dtype=float)
            if center_array.shape != (2,) or not np.isfinite(center_array).all():
                raise ValueError("center must be a finite coordinate pair (ky, kx).")
            return center_array

        measurements = _strain_measurements(
            centers, self.scan_shape, self.pattern_shape, peak_units,
            min_snr, min_fit_score, min_support, weighting, intensity_array,
        )
        if measurements is not None:
            centers = measurements.result.centers
        reference = ref_centers if isinstance(ref_centers, StrainReference) else None
        if reference is not None:
            reference._validate_for(self, peak_units)
            ref_centers = reference.centers
        ref_centers_was_none = ref_centers is None
        if ref_centers is None and centers is None:
            raise ValueError("Either 'ref_centers' or 'centers' must be defined.")

        if peak_units not in ('pixels', 'calibrated'):
            raise ValueError("peak_units must be 'pixels' or 'calibrated'.")
        if peak_units == 'calibrated':
            if self.reciprocal_units is None or self.reciprocal_conv_factor is None:
                raise ValueError(
                    "peak_units='calibrated' requires reciprocal_units and "
                    "reciprocal_conv_factor."
                )
            if centers is None:
                raise ValueError(
                    "peak_units='calibrated' requires supplied centers; "
                    "automatic get_centers returns pixel coordinates."
                )
        try:
            max_condition_number = float(max_condition_number)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_condition_number must be finite and > 1.") from exc
        if not np.isfinite(max_condition_number) or max_condition_number <= 1:
            raise ValueError("max_condition_number must be finite and > 1.")

        if intensity_percentile is not None:
            if intensity_array is None and weighting != 'intensity':
                raise ValueError("intensity_percentile requires intensity_array or weighting='intensity'.")
            try:
                intensity_percentile = float(intensity_percentile)
            except (TypeError, ValueError):
                raise ValueError("intensity_percentile must be a number.")
            if not 0 <= intensity_percentile <= 100:
                raise ValueError("intensity_percentile must be between 0 and 100.")

        if not isinstance(intensity_clip, str):
            raise ValueError("intensity_clip must be 'both', 'lower', or 'upper'.")
        intensity_clip = intensity_clip.strip().lower()
        if intensity_clip not in ('both', 'lower', 'upper'):
            raise ValueError("intensity_clip must be 'both', 'lower', or 'upper'.")

        if weight_cap is not None:
            if (isinstance(weight_cap, (bool, np.bool_)) or not isinstance(weight_cap, Real)
                    or not np.isfinite(weight_cap) or weight_cap < 1):
                raise ValueError("weight_cap must be a finite number >= 1.")
            if weighting is None and intensity_array is None:
                raise ValueError("weight_cap requires weighting or intensity_array.")
        reject_peak_outliers = bool(reject_peak_outliers)
        if not isinstance(outlier_method, str):
            raise ValueError(
                "outlier_method must be 'auto_mixture', 'robust_zscore' or 'predictive'."
            )
        outlier_method = outlier_method.strip().lower().replace('-', '_')
        if outlier_method in ('mixture', 'gmm', 'auto_gmm'):
            outlier_method = 'auto_mixture'
        if outlier_method in ('zscore', 'z_score', 'robust_z_score'):
            outlier_method = 'robust_zscore'
        if outlier_method not in ('auto_mixture', 'robust_zscore', 'predictive'):
            raise ValueError(
                "outlier_method must be 'auto_mixture', 'robust_zscore' or 'predictive'."
            )
        predictive = outlier_method == 'predictive'
        if predictive and reject_peak_outliers:
            if (isinstance(prediction_tolerance, (bool, np.bool_))
                    or not isinstance(prediction_tolerance, Real)
                    or not np.isfinite(prediction_tolerance) or prediction_tolerance <= 0):
                raise ValueError("predictive rejection requires a finite positive prediction_tolerance "
                                 "in peak coordinate units.")
        elif prediction_tolerance is not None:
            raise ValueError("prediction_tolerance requires outlier_method='predictive' "
                             "and reject_peak_outliers=True.")

        try:
            outlier_bic_delta = float(outlier_bic_delta)
        except (TypeError, ValueError):
            raise ValueError("outlier_bic_delta must be a number.")
        if not np.isfinite(outlier_bic_delta) or outlier_bic_delta < 0:
            raise ValueError("outlier_bic_delta must be non-negative and finite.")

        if outlier_method == 'robust_zscore':
            try:
                outlier_threshold = float(outlier_threshold)
            except (TypeError, ValueError):
                raise ValueError("outlier_threshold must be a number.")
            if not np.isfinite(outlier_threshold) or outlier_threshold <= 0:
                raise ValueError("outlier_threshold must be positive and finite.")

        if (
            outlier_min_peak_pairs is not None
            and outlier_min_peak_fraction is not None
        ):
            raise ValueError(
                "Define either outlier_min_peak_pairs or "
                "outlier_min_peak_fraction, not both."
            )

        if outlier_min_peak_fraction is not None:
            try:
                outlier_min_peak_fraction = float(outlier_min_peak_fraction)
            except (TypeError, ValueError):
                raise ValueError("outlier_min_peak_fraction must be a number.")
            if not 0 < outlier_min_peak_fraction <= 1:
                raise ValueError(
                    "outlier_min_peak_fraction must be greater than 0 and "
                    "less than or equal to 1."
                )
            outlier_min_peak_mode = 'fraction'
        else:
            if outlier_min_peak_pairs is None:
                outlier_min_peak_pairs = 4
            outlier_min_peak_pairs = int(outlier_min_peak_pairs)
            if outlier_min_peak_pairs < 2:
                raise ValueError("outlier_min_peak_pairs must be at least 2.")
            outlier_min_peak_mode = 'absolute'

        outlier_max_iterations = int(outlier_max_iterations)
        if outlier_max_iterations < 0:
            raise ValueError("outlier_max_iterations must be non-negative.")

        if not isinstance(outlier_space, str):
            raise ValueError(
                "outlier_space must be 'radial_angular', 'cartesian', or 'distance'."
            )
        outlier_space = outlier_space.strip().lower().replace('-', '_')
        if outlier_space not in ('radial_angular', 'cartesian', 'distance'):
            raise ValueError(
                "outlier_space must be 'radial_angular', 'cartesian', or 'distance'."
            )

        fitter = _StrainFitEngine(
            fit_translation=fit_translation, max_condition_number=max_condition_number,
            min_peak_pairs=min_peak_pairs, reject_peak_outliers=reject_peak_outliers,
            outlier_threshold=outlier_threshold, outlier_min_peak_pairs=outlier_min_peak_pairs,
            outlier_min_peak_fraction=outlier_min_peak_fraction,
            outlier_max_iterations=outlier_max_iterations, outlier_space=outlier_space,
            outlier_method=outlier_method, outlier_bic_delta=outlier_bic_delta,
            prediction_tolerance=prediction_tolerance, weight_cap=weight_cap,
        )
        modes = ('auto', 'iterative', 'nearest', 'hungarian', 'ordered')
        if not isinstance(match_peaks, str) or match_peaks.lower() not in modes:
            raise ValueError(f'match_peaks must be one of {modes}.')
        match_peaks = match_peaks.lower()
        match_radius, ambiguity_ratio = _validate_matching_parameters(match_radius, ambiguity_ratio)
        if initial_rotation is not None and initial_transform is not None:
            raise ValueError('Specify initial_rotation or initial_transform, not both.')
        if initial_translation is not None and not fit_translation:
            raise ValueError('initial_translation requires fit_translation=True.')

        if centers is None:
            centers = self.get_centers(
                r=r_CoM, ref_coords=ref_centers, method='CoM',
                real_mask=real_mask, progress=progress,
            )
        centers, output_shape = _peak_layout(centers, 'centers', allow_shared=False)
        squeezed_scan = len(output_shape) == 1
        ydim, xdim = (output_shape[0], 1) if squeezed_scan else output_shape
        reference_shape = weight_shape = ()
        if ref_centers is not None:
            ref_centers, reference_shape = _peak_layout(ref_centers, 'ref_centers', output_shape)
            if not reference_shape:
                ref_centers = np.asarray(ref_centers, dtype=float)
        if intensity_array is not None:
            intensity_array, weight_shape = _peak_layout(intensity_array, 'intensity_array', output_shape)
        if real_mask is not None:
            if self.ndim != 4 or squeezed_scan:
                raise ValueError(
                    "real_mask is only supported for 4D scan-shaped centers."
                )
            real_mask = np.asarray(real_mask)
            if real_mask.shape != (ydim, xdim):
                raise ValueError(
                    f"real_mask must have shape (Ry, Rx) = {(ydim, xdim)}, "
                    f"got {real_mask.shape}."
                )
            if real_mask.dtype.kind != 'b':
                raise TypeError('real_mask must be Boolean.')
        if measurements is not None:
            processed = measurements.result.processed_mask
            real_mask = processed if real_mask is None else real_mask & processed

        if isinstance(center, str) and center == 'centroid':
            center_source = 'centers' if ref_centers_was_none else 'ref_centers'
            center_data = centers if ref_centers_was_none else ref_centers
            center = _mean_peak_coordinate(
                center_data, output_shape if ref_centers_was_none else reference_shape, real_mask,
                measurement_selection=measurements if ref_centers_was_none else None,
            )
        elif center is None and self.is_cepstral:
            center = self.cepstral_metadata['center_px']
            center_source = 'cepstral_metadata.center_px'
        elif center is None or isinstance(center, str):
            center, key = _beam_center_pixels(
                self.pattern_shape, self.center_beam_metadata, self.reciprocal_conv_factor, center=center,
            )
            center_source = key if key == 'image midpoint' else f'center_beam_metadata.{key}'
            if peak_units == 'calibrated':
                center = _center_to_calibrated(center, self.pattern_shape, self.reciprocal_conv_factor)
        else:
            center_source = 'user'
        center = _validate_strain_center(center)

        if ref_centers is None:
            if centers.dtype == object:
                raise ValueError("ref_centers cannot be inferred from ragged centers. "
                                 "Provide a global or local reference peak set.")
            if output_shape != self.scan_shape or self.is_cepstral:
                raise ValueError("Reference inference requires centers matching the Cartesian scan shape.")
            if (r_inner is None) != (r_outer is None):
                raise ValueError('Supply both r_inner and r_outer, or neither.')
            if r_inner is None:
                r = sum(self.pattern_shape) / 4
                r_inner, r_outer = 0.6 * r, 0.8 * r
            beam, _ = _beam_center_pixels(self.pattern_shape, self.center_beam_metadata,
                                          self.reciprocal_conv_factor)
            annulus = _cartesian_annulus(self.pattern_shape, beam, (r_inner, r_outer))
            if not annulus.any():
                raise ValueError('The reference annulus contains no detector pixels.')
            # Only a scan-sized score map is needed, not a masked 4D copy.
            intensity = np.sum(self.array, axis=(-2, -1), where=annulus, dtype=np.float64)
            reference_mask = intensity >= np.percentile(intensity, 95)
            if real_mask is not None:
                reference_mask &= real_mask
            if not np.any(reference_mask):
                raise ValueError(
                    "No real-space positions remain for reference-center "
                    "inference after applying real_mask."
                )
            if measurements is not None:
                ref_centers = measurements.mean_reference(reference_mask)
            else:
                ref_centers = np.mean(centers, where=reference_mask[..., None, None],
                                      axis=tuple(range(len(output_shape))), dtype=float)
            if uncertainty == 'monte_carlo' and np.isfinite(ref_centers).all(axis=-1).any():
                # Preserve the exact nominal mean and the original selection,
                # including missing rows and rejected measurement weights.
                reference = _build_reference(
                    self, centers, reference_mask, method='mean', peak_units=peak_units,
                    min_observations=1 if measurements is not None else int(reference_mask.sum()),
                    min_snr=None, min_fit_score=None, min_support=None,
                    center_se=center_se, weights=None, selection=measurements,
                )

        def _prepare_hint(value, trailing_shape, name):
            if value is None:
                return None
            array = np.asarray(value, dtype=float)
            if array.shape not in (trailing_shape, output_shape + trailing_shape) or not np.isfinite(array).all():
                raise ValueError(f'{name} must be finite with shape {trailing_shape} or {output_shape + trailing_shape}.')
            if name == 'initial_transform' and np.any(np.abs(np.linalg.det(array)) < 1e-12):
                raise ValueError('initial_transform must be nonsingular.')
            return array

        initial_rotation = _prepare_hint(initial_rotation, (), 'initial_rotation')
        initial_transform = _prepare_hint(initial_transform, (2, 2), 'initial_transform')
        initial_translation = _prepare_hint(initial_translation, (2,), 'initial_translation')

        def _local_hint(value, out_index, trailing_ndim):
            return value if value is None or value.ndim == trailing_ndim else value[out_index]

        if output_frame == 'real':
            # R/Q matrices use Cartesian xy; input pixel rows point downward.
            peak_to_cartesian = np.array([
                [0.0, 1.0],
                [-1.0 if peak_units == 'pixels' else 1.0, 0.0],
            ])
            output_basis = used_rq_calibration.inverse_matrix @ peak_to_cartesian
        else:
            ang_rad = np.radians(ang)
            output_basis = np.array([
                [np.cos(ang_rad), np.sin(ang_rad)],
                [-np.sin(ang_rad), np.cos(ang_rad)],
            ])
            if peak_units == 'calibrated':
                # The detector formulas below operate on (down, right).
                # Convert upward Ky before any manual change of basis.
                output_basis[:, 0] *= -1

        exx = np.full(output_shape, np.nan)
        eyy = np.full(output_shape, np.nan)
        exy = np.full(output_shape, np.nan)
        erot = np.full(output_shape, np.nan)
        fit_rmse = np.full(output_shape, np.nan)
        relative_fit_rmse = np.full(output_shape, np.nan)
        transforms = np.full(output_shape + (2, 2), np.nan) if return_transform else None
        translations = np.full(output_shape + (2,), np.nan) if return_transform else None
        matching_steps = np.zeros(output_shape, dtype=int)
        match_counts = np.zeros(output_shape, dtype=int)
        reference_counts = np.zeros(output_shape, dtype=int)
        matched_fraction = np.full(output_shape, np.nan)
        angular_coverage = np.full(output_shape, np.nan)
        directional_balance = np.full(output_shape, np.nan)
        prediction_error = np.full(output_shape, np.nan) if predictive else None
        prediction_score = np.full(output_shape, np.nan) if predictive else None
        prediction_status = np.full(output_shape, 'masked', dtype='U24') if predictive else None
        uncertainty_maps = {}
        simulation = None
        if uncertainty == 'monte_carlo':
            simulation = _StrainSimulation(
                centers=centers, measurements=measurements, reference=reference,
                ref_centers=ref_centers, reference_shape=reference_shape, output_shape=output_shape,
                center_se=center_se, reference_se=reference_se, reference_noise=reference_noise,
                n_samples=n_samples, random_state=random_state, return_samples=return_samples,
                bootstrap_groups=bootstrap_groups,
            )
        if uncertainty is not None:
            uncertainty_maps = {key: np.full(output_shape, np.nan)
                                for key in ('exx_se', 'eyy_se', 'exy_se', 'erot_se')}
            if uncertainty == 'jackknife':
                uncertainty_maps['max_strain_change'] = np.full(output_shape, np.nan)
            uncertainty_maps['uncertainty_status'] = np.full(output_shape, 'masked', dtype='U20')
        initial_match_counts = np.zeros(output_shape, dtype=int)
        outlier_counts = np.zeros(output_shape, dtype=int)
        resolved_outlier_min_peak_counts = np.zeros(output_shape, dtype=int)
        fit_status = np.full(output_shape, 'masked', dtype='U32')
        condition_numbers = np.full(output_shape, np.nan)
        matching_information = np.empty(output_shape, dtype=object) if return_transform else None
        if matching_information is not None:
            matching_information.fill(None)
        peak_outlier_masks = None
        outlier_ref_indices = None
        outlier_measured_indices = None
        peak_residuals = None
        outlier_probabilities = None
        outlier_model_info = None
        if return_transform and reject_peak_outliers:
            peak_outlier_masks = np.empty(output_shape, dtype=object)
            outlier_ref_indices = np.empty(output_shape, dtype=object)
            outlier_measured_indices = np.empty(output_shape, dtype=object)
            peak_residuals = np.empty(output_shape, dtype=object)
            outlier_probabilities = np.empty(output_shape, dtype=object)
            outlier_model_info = np.empty(output_shape, dtype=object)
            peak_outlier_masks.fill(None)
            outlier_ref_indices.fill(None)
            outlier_measured_indices.fill(None)
            peak_residuals.fill(None)
            outlier_probabilities.fill(None)
            outlier_model_info.fill(None)

        rows = tqdm(range(ydim), desc='Computing strain matrices') if progress else range(ydim)
        for i in rows:
            for j in range(xdim):
                out_idx = i if squeezed_scan else (i, j)
                if real_mask is not None and not real_mask[out_idx]:
                    continue
                measured = centers[out_idx]
                local_weights = intensity_array[out_idx] if weight_shape else intensity_array
                if measurements is not None:
                    measured, weights, selection_info = measurements.at(out_idx, details=return_transform)
                    if weights is not None:
                        local_weights = weights
                peaks = _PeakSelection.prepare(
                    ref_centers[out_idx] if reference_shape else ref_centers,
                    measured, local_weights,
                    ordered=match_peaks == 'ordered', percentile=intensity_percentile,
                    clip=intensity_clip,
                    require_positive=predictive or weight_cap is not None,
                )
                fit, status, initial, condition, steps, info = fitter.fit_pattern(
                    peaks, center, mode=match_peaks, iterations=matching_iterations,
                    radius=match_radius, rotation=_local_hint(initial_rotation, out_idx, 0),
                    transform=_local_hint(initial_transform, out_idx, 2),
                    translation=_local_hint(initial_translation, out_idx, 1),
                    peak_units=peak_units, ambiguity_ratio=ambiguity_ratio, details=return_transform,
                    keep_indices=simulation is not None,
                )
                if return_transform:
                    if measurements is not None:
                        info.update(selection_info)
                    matching_information[out_idx] = info
                fit_status[out_idx] = status
                initial_match_counts[out_idx] = initial
                condition_numbers[out_idx] = condition
                matching_steps[out_idx] = steps
                reference_counts[out_idx] = peaks.reference_count
                if peaks.reference_count:
                    matched_fraction[out_idx] = 0.
                if fit is None:
                    if predictive:
                        prediction_status[out_idx] = 'no_fit'
                    if uncertainty_maps:
                        uncertainty_maps['uncertainty_status'][out_idx] = 'no_fit'
                    continue
                resolved_outlier_min_peak_counts[out_idx] = fitter._resolve_outlier_min_peak_pairs(
                    peaks.reference_count,
                )
                components = _strain_components(fit.matrix, output_basis, output_frame == 'real', ewpc)
                exx[out_idx], eyy[out_idx], exy[out_idx], erot[out_idx] = components
                fit_rmse[out_idx] = fit.rmse
                relative_fit_rmse[out_idx] = fit.relative_rmse
                match_counts[out_idx] = np.count_nonzero(fit.keep)
                outlier_counts[out_idx] = len(fit.keep) - match_counts[out_idx]
                matched_fraction[out_idx] = match_counts[out_idx] / peaks.reference_count
                angular_coverage[out_idx], directional_balance[out_idx] = _directional_support(fit, center)
                if predictive:
                    prediction_status[out_idx] = fit.outlier_info['status']
                    prediction_error[out_idx] = np.max(fit.outlier_info['errors'][fit.keep])
                    prediction_score[out_idx] = np.max(fit.outlier_info['scores'][fit.keep])
                if uncertainty_maps:
                    if simulation is None:
                        errors, changes, state = _jackknife_fit(
                            fitter, fit, center, output_basis, output_frame == 'real', ewpc, components,
                        )
                        if state == 'success':
                            uncertainty_maps['max_strain_change'][out_idx] = np.nanmax(np.abs(changes[:, :3]))
                        if return_transform:
                            info['leave_one_out_changes'] = changes
                    else:
                        errors, state = simulation.evaluate(
                            out_idx, fitter, peaks, fit, center, output_basis, output_frame == 'real',
                            ewpc, components,
                        )
                    uncertainty_maps['uncertainty_status'][out_idx] = state
                    for name, value in zip(('exx_se', 'eyy_se', 'exy_se', 'erot_se'), errors):
                        uncertainty_maps[name][out_idx] = value
                if return_transform:
                    transforms[out_idx] = fit.matrix
                    translations[out_idx] = fit.shift
                    if reject_peak_outliers:
                        peak_outlier_masks[out_idx] = ~fit.keep
                        outlier_ref_indices[out_idx] = info['rejected_reference_indices']
                        outlier_measured_indices[out_idx] = info['rejected_measured_indices']
                        peak_residuals[out_idx] = fit.residuals
                        outlier_probabilities[out_idx] = fit.probabilities
                        outlier_model_info[out_idx] = fit.outlier_info

        diagnostics = None
        if return_transform:
            diagnostics = {
                'transforms': transforms,
                'translations': translations,
                'match_counts': match_counts,
                'initial_match_counts': initial_match_counts,
                'kept_peak_counts': match_counts,
                'outlier_counts': outlier_counts,
                'fit_rmse': fit_rmse,
                'relative_fit_rmse': relative_fit_rmse,
                'reference_counts': reference_counts,
                'matched_fraction': matched_fraction,
                'angular_coverage': angular_coverage,
                'directional_balance': directional_balance,
                'uncertainty': uncertainty,
                'n_samples': n_samples,
                'reference_noise': simulation.mode if simulation else None,
                'bootstrap_groups': simulation.groups if simulation else None,
                'random_state': simulation.seed if simulation else None,
                **uncertainty_maps,
                'match_peaks': match_peaks,
                'matching_iterations': matching_iterations if match_peaks == 'iterative' else 1,
                'matching_steps': matching_steps,
                'matching_information': matching_information,
                'measurement_method': measurements.result.method if measurements is not None else None,
                'min_snr': min_snr,
                'min_fit_score': min_fit_score,
                'min_support': min_support,
                'weighting': weighting,
                'weight_cap': weight_cap,
                'prediction_tolerance': prediction_tolerance,
                'max_prediction_error': prediction_error,
                'max_prediction_score': prediction_score,
                'prediction_status': prediction_status,
                'fit_status': fit_status,
                'condition_numbers': condition_numbers,
                'match_radius': match_radius,
                'initial_rotation': initial_rotation,
                'initial_transform': initial_transform,
                'initial_translation': initial_translation,
                'ambiguity_ratio': ambiguity_ratio,
                'fit_translation': fit_translation,
                'center': np.array(center, copy=True),
                'center_source': center_source,
                'peak_units': peak_units,
                'max_condition_number': max_condition_number,
                'min_peak_pairs': min_peak_pairs,
                'intensity_percentile': intensity_percentile,
                'intensity_clip': intensity_clip,
                'reject_peak_outliers': reject_peak_outliers,
                'outlier_threshold': outlier_threshold,
                'outlier_min_peak_pairs': outlier_min_peak_pairs,
                'outlier_min_peak_fraction': outlier_min_peak_fraction,
                'outlier_min_peak_mode': outlier_min_peak_mode,
                'resolved_outlier_min_peak_counts': resolved_outlier_min_peak_counts,
                'outlier_max_iterations': outlier_max_iterations,
                'outlier_space': outlier_space,
                'outlier_method': outlier_method,
                'outlier_bic_delta': outlier_bic_delta,
                'peak_outlier_masks': peak_outlier_masks,
                'outlier_ref_indices': outlier_ref_indices,
                'outlier_measured_indices': outlier_measured_indices,
                'peak_residuals': peak_residuals,
                'outlier_probabilities': outlier_probabilities,
                'outlier_model_info': outlier_model_info,
                'real_mask': (
                    np.array(real_mask, copy=True)
                    if real_mask is not None
                    else None
                ),
                'g_vector': g_vector,
                'output_frame': output_frame,
                'basis_angle_deg': ang,
                'output_basis_matrix': output_basis.copy(),
                'rq_calibration': (
                    used_rq_calibration.to_dict()
                    if used_rq_calibration is not None else None
                ),
            }

        calibrated_scan = self.real_shape == output_shape
        return StrainResult(
            exx=exx,
            eyy=eyy,
            exy=exy,
            erot=erot,
            fit_rmse=fit_rmse,
            relative_fit_rmse=relative_fit_rmse,
            match_counts=match_counts,
            initial_match_counts=initial_match_counts,
            outlier_counts=outlier_counts,
            peak_origin=tuple(float(value) for value in center),
            peak_origin_source=center_source,
            basis_angle_deg=float(ang),
            ewpc=bool(ewpc),
            peak_units=(
                self.reciprocal_units if peak_units == 'calibrated' else 'pixels'
            ),
            real_units=self.real_units if calibrated_scan else None,
            real_conv_factor=(
                self.real_conv_factor if calibrated_scan else None
            ),
            real_origin=(
                self.real_origin if calibrated_scan else (0.0, 0.0)
            ),
            diagnostics=diagnostics,
            output_frame=output_frame,
            rq_calibration=used_rq_calibration,
            output_basis_matrix=output_basis.copy(),
            fit_status=fit_status,
            condition_numbers=condition_numbers,
            matching_steps=matching_steps,
            reference_counts=reference_counts,
            matched_fraction=matched_fraction,
            angular_coverage=angular_coverage,
            directional_balance=directional_balance,
            max_prediction_error=prediction_error,
            max_prediction_score=prediction_score,
            prediction_status=prediction_status,
            reference=reference,
            uncertainty=uncertainty,
            n_samples=n_samples,
            random_state=simulation.seed if simulation else None,
            reference_noise=simulation.mode if simulation else None,
            bootstrap_groups=simulation.groups if simulation else None,
            samples=simulation.samples if simulation else None,
            **uncertainty_maps,
        )
        
        
    def apply_mask(self, r_inner=None, r_outer=None, mask=None, domain=None, *,
                   center=None, include_outer=False):
        """
        Apply either a real-space selection mask or a reciprocal-space mask.

        Parameters
        ----------
        r_inner : float or None, optional
            Inner radius in pixels. If ``r_outer`` is omitted, ``r_inner``
            defines a filled disk (inclusive). Otherwise defines an annulus.
        r_outer : float or None, optional
            Outer radius of an annular reciprocal-space mask.
        mask : ndarray of bool, optional
            Explicit mask to apply. For ``domain='real'`` this must match the
            real-space scan shape ``(Ny, Nx)`` of a 4D dataset and the selected
            scan positions are returned as a 3D stack. For
            ``domain='reciprocal'`` this must match the diffraction-pattern
            shape ``(ky, kx)`` and is broadcast across all scan positions.
        domain : {'real', 'reciprocal'} or None, optional
            Domain of an explicit ``mask``. Ignored when using radial masks.
        center : (Ky, Kx), 'midpoint' or None
            Pixel origin of a radial mask. Defaults to the current beam,
            falling back to the subpixel midpoint.
        include_outer : bool, default False
            Include the outer radius of an annulus in addition to its inner edge.

        Returns
        -------
        HyperData
            A new ``HyperData`` instance containing the masked data. Real-space
            masking returns only the selected diffraction patterns, while
            reciprocal-space masking preserves the input dimensionality.

        Notes
        -----
        This method never mutates ``self.array`` in place.
        """

        _require_pattern_axes(self.axis_names, 'apply_mask')
        if self.ndim not in (3, 4):
            raise ValueError("apply_mask requires a 3D stack or 4D scan.")

        data = self.array
        ky, kx = self.shape[-2], self.shape[-1]

        if mask is not None:
            if center is not None or include_outer:
                raise ValueError('center and include_outer are only for radial masks.')
            mask = np.asarray(mask, dtype=bool)

            if domain == 'real':
                if self.ndim != 4:
                    raise ValueError("Real-space masking requires a 4D dataset.")

                expected_shape = self.shape[:2]
                if mask.shape != expected_shape:
                    raise ValueError(
                        f"Real-space mask must have shape {expected_shape}, "
                        f"got {mask.shape}."
                    )
                if not np.any(mask):
                    raise ValueError("Real-space mask contains no True pixels.")

                return self._spawn(
                    data[mask],
                    operation='apply_mask', parameters=dict(domain=domain, mask=mask),
                    real_units=None,
                    real_conv_factor=None,
                )

            if domain == 'reciprocal':
                expected_shape = (ky, kx)
                if mask.shape != expected_shape:
                    raise ValueError(
                        f"Reciprocal-space mask must have shape {expected_shape}, "
                        f"got {mask.shape}."
                    )

                return self._spawn(data * mask, preserve_unfold=True, operation='apply_mask',
                                   parameters=dict(domain=domain, mask=mask))

            raise ValueError(
                "When 'mask' is provided, 'domain' must be either 'real' or "
                "'reciprocal'."
            )

        if self.is_polar or self.is_cepstral:
            raise ValueError('Radial masks require Cartesian diffraction data; supply an explicit mask.')
        center, _ = _beam_center_pixels(
            (ky, kx), self.center_beam_metadata, self.reciprocal_conv_factor, center=center,
        )
        if r_inner is None:
            raise ValueError("Provide either an explicit 'mask' or a radius via 'r_inner'.")
        if r_outer is not None:
            bool_mask = _cartesian_annulus((ky, kx), center, (r_inner, r_outer), include_outer)
        else:
            if not np.isscalar(r_inner) or not np.isfinite(r_inner) or r_inner < 0:
                raise ValueError('r_inner must be a nonnegative finite radius.')
            bool_mask = make_mask(center, r_inner, mask_dim=(ky, kx))

        return self._spawn(data * bool_mask, preserve_unfold=True, operation='apply_mask',
                           parameters=dict(domain='reciprocal', r_inner=r_inner, r_outer=r_outer,
                                           center=center, include_outer=include_outer))
    
    @staticmethod
    def _majority_filter_labels(labels, size):
        """Smooth categorical labels without treating their IDs as ordered values."""
        kernel = np.ones((size, size), dtype=np.int32)
        result = labels.copy()
        best_count = np.full(labels.shape, -1, dtype=np.int32)
        for label_value in np.unique(labels):
            counts = ndimage.convolve(
                (labels == label_value).astype(np.int32), kernel, mode='reflect',
            )
            # Preserve the original label at a tied pixel; otherwise use the
            # smallest label for a deterministic tie break.
            replace = (counts > best_count) | (
                (counts == best_count) & (labels == label_value)
            )
            result[replace] = label_value
            best_count[replace] = counts[replace]
        return result

    def get_clusters(self, n_PCAcomponents=None, n_clusters=None, r_centerBeam=None,
                     std_Threshold=0.2, power=1, clustering_method="k-means",
                     plotStdMask=False, plotScree=False, plotClusterMap=False,
                     plot3dClusterMap=False, filter_size=None, cluster_cmap=None,
                     filter_iterations=1, outer_ring=None, polar=None,
                     split_disconnected=False, *, detector_units='pixels',
                     detector_mask=None, center=None, include_outer=False, intensity_transform='log',
                     normalize='none', pca_fit_samples=None, random_state=0,
                     batch_size=None, return_diagnostics=False,
                     include_mean_dps=False, split_connectivity=2,
                     max_plot_points=10000, n_components=None, fit_samples=None,
                     reduction_method='pca', feature_weighting='hard',
                     soft_weight_scale=None, gmm_covariance_type='diag',
                     hdbscan_min_cluster_size=20, hdbscan_min_samples=None,
                     nmf_epochs=3):
        """Cluster a 4D scan from weighted detector pixels and reduced features.

        The return value is a ``(Ry, Rx)`` integer label array. Set
        ``return_diagnostics=True`` for ``(labels, details)``. No intermediate
        arrays or model are retained on this object.

        Parameters
        ----------
        n_components : int or None
            Number of PCA or NMF components. Use this name for new calls;
            ``n_PCAcomponents`` remains accepted by existing notebooks.
        n_clusters : int or None
            Requested cluster count. Must be None for HDBSCAN, which selects
            its own number of clusters and may label outliers as -1.
        r_centerBeam, outer_ring : float or None
            Select ``r_centerBeam <= radius < outer_ring`` in ``detector_units``.
            None omits the corresponding limit.
        center : (Ky, Kx), 'midpoint' or None
            Absolute pixel origin for Cartesian radial selection. Defaults to
            the stored beam center, then the image midpoint. Use ``'midpoint'``
            to ignore beam metadata. Polar data already has a fixed origin.
        include_outer : bool
            Include pixels exactly on the outer limit, as in ``virtual_image``.
        detector_units : {'pixels', 'auto', 'calibrated'}
            Units for both radii. Pixels remain the default for existing
            notebook calls. On polar data, pixels mean *source Cartesian*
            diffraction pixels, not radial row indices.
        detector_mask : ndarray of bool or None
            Optional ``(Ky, Kx)`` or ``(Kr, Ktheta)`` mask intersected with
            the radial selection.
        std_Threshold : float
            With ``feature_weighting='hard'``, keep pixels whose transformed-
            data standard deviation is at least this fraction of the maximum.
        feature_weighting : {'hard', 'soft', 'none'}
            Hard uses the previous Boolean threshold. Soft retains every
            varying pixel in the detector selection and assigns weight
            ``std / (std + soft_weight_scale)``. None retains all selected
            pixels with unit weight. Physical exclusions still use the hard
            ``detector_mask`` and radial limits.
        soft_weight_scale : positive float or None
            Scale in transformed-data standard-deviation units. None uses the
            75th percentile of positive pixel deviations, avoiding dependence
            on a single unusually variable detector pixel. Only for soft mode.
        intensity_transform : {'log', 'log1p', 'sqrt', 'raw'}
            Transform nonnegative detector intensities before feature selection
            and decomposition. ``'log'`` uses ``log(max(I, 1))``; ``'raw'`` leaves
            intensities unchanged. Negative inputs are clipped to zero.
        power : positive float
            Exponent applied *after* ``intensity_transform``. Thus ``power=2``
            genuinely emphasizes higher transformed intensities. Use
            ``intensity_transform='raw', power=2`` for squared raw counts.
        normalize : {'none', 'total'}
            ``'total'`` divides each pattern by its mean nonnegative signal
            over the radial detector region before transforming it. This
            removes overall brightness variation but preserves relative spots.
        reduction_method : {'pca', 'nmf'}
            PCA uses incremental fitting. NMF uses mini-batch nonnegative
            factorization and can expose its detector components in diagnostics.
            ``plotScree`` applies only to PCA.
        nmf_epochs : positive int
            Number of shuffled training passes for NMF. More passes may
            improve the factorization but read the data more times.
        clustering_method : {'k-means', 'mini-batch-k-means', 'hierarchical',
                             'gaussian-mixture', 'hdbscan'}
            Mini-batch k-means is useful for large scans. Hierarchical
            clustering remains limited to 5000 patterns due to quadratic RAM.
            Gaussian mixtures provide probabilistic assignments; HDBSCAN
            finds variable-density groups but may take longer on large scans.
        gmm_covariance_type : {'diag', 'spherical', 'tied', 'full'}
            Gaussian-mixture covariance model. Diagonal is the less costly
            default for high-dimensional PCA or NMF scores.
        hdbscan_min_cluster_size, hdbscan_min_samples : int or None
            HDBSCAN density controls. The former defaults to 20; None for the
            latter lets HDBSCAN use its own default.
        fit_samples : int, float in (0, 1], or None
            Number or fraction of randomly sampled patterns used to fit the
            reducer. ``pca_fit_samples`` is accepted for existing notebooks.
            Every pattern is still transformed and clustered. None fits all.
        random_state : int or None
            Seed for sampling, NMF, and clustering; 0 is reproducible.
        batch_size : int or None
            Patterns per data batch. None chooses a bounded size automatically.
        filter_size : odd positive int or None
            Opt-in categorical majority-filter window; None disables smoothing.
        filter_iterations : nonnegative int
            Number of majority-filter passes when ``filter_size`` is set.
        split_disconnected : bool
            Give disconnected islands distinct labels after smoothing.
        split_connectivity : {1, 2}
            4- or 8-connected neighborhoods for splitting; 8 is the default.
        plotStdMask, plotScree, plotClusterMap, plot3dClusterMap : bool
            Optional plots, disabled by default to avoid accumulating notebook
            outputs. ``max_plot_points`` caps the 3D scatter size.
        cluster_cmap : str or None
            Cluster-map colormap; defaults to ``'gnuplot'``.
        polar : bool or None
            Optional consistency check for existing calls. Geometry always
            follows ``self.is_polar`` and its metadata.
        return_diagnostics : bool
            Also return selected detector pixels, feature weights, cluster
            sizes, and method settings. NMF components are in weighted feature
            space. Gaussian-mixture confidence is before spatial filtering.
        include_mean_dps : bool
            With diagnostics, also compute raw mean diffraction patterns for
            the final clusters. This requires another pass over the 4D data.

        Notes
        -----
        Soft weights multiply detector intensities by ``sqrt(weight)`` before
        decomposition, so squared Euclidean distances weight each pixel by
        ``weight``. PCA and k-means remain the defaults for existing calls.
        """
        from sklearn.cluster import HDBSCAN, KMeans, MiniBatchKMeans
        from sklearn.decomposition import IncrementalPCA, MiniBatchNMF
        from sklearn.mixture import GaussianMixture
        from threadpoolctl import threadpool_limits

        if self.ndim != 4:
            raise ValueError("get_clusters requires a 4D dataset.")
        if n_PCAcomponents is not None and n_components is not None:
            raise ValueError("Specify only one of n_components and n_PCAcomponents.")
        n_components = n_PCAcomponents if n_components is None else n_components
        if isinstance(n_components, (bool, np.bool_)) or not isinstance(
            n_components, Integral
        ) or n_components < 1:
            raise ValueError("n_components must be a positive integer.")
        if clustering_method not in (
            'k-means', 'mini-batch-k-means', 'hierarchical',
            'gaussian-mixture', 'hdbscan',
        ):
            raise ValueError("Unsupported clustering_method.")
        if clustering_method == 'hdbscan':
            if n_clusters is not None:
                raise ValueError("n_clusters must be None for HDBSCAN.")
        elif isinstance(n_clusters, (bool, np.bool_)) or not isinstance(
            n_clusters, Integral
        ) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer.")
        if reduction_method not in ('pca', 'nmf'):
            raise ValueError("reduction_method must be 'pca' or 'nmf'.")
        if isinstance(nmf_epochs, (bool, np.bool_)) or not isinstance(
            nmf_epochs, Integral
        ) or nmf_epochs < 1:
            raise ValueError("nmf_epochs must be a positive integer.")
        if feature_weighting not in ('hard', 'soft', 'none'):
            raise ValueError("feature_weighting must be 'hard', 'soft', or 'none'.")
        if soft_weight_scale is not None and (
            feature_weighting != 'soft' or not np.isfinite(soft_weight_scale)
            or soft_weight_scale <= 0
        ):
            raise ValueError("soft_weight_scale requires soft weighting and must be positive.")
        if gmm_covariance_type not in ('diag', 'spherical', 'tied', 'full'):
            raise ValueError("Unsupported gmm_covariance_type.")
        if isinstance(hdbscan_min_cluster_size, (bool, np.bool_)) or not isinstance(
            hdbscan_min_cluster_size, Integral
        ) or hdbscan_min_cluster_size < 2:
            raise ValueError("hdbscan_min_cluster_size must be an integer >= 2.")
        if hdbscan_min_samples is not None and (
            isinstance(hdbscan_min_samples, (bool, np.bool_))
            or not isinstance(hdbscan_min_samples, Integral)
            or hdbscan_min_samples < 1
        ):
            raise ValueError("hdbscan_min_samples must be a positive integer or None.")
        if plotScree and reduction_method != 'pca':
            raise ValueError("plotScree is only defined for PCA.")
        if not np.isfinite(power) or power <= 0:
            raise ValueError("power must be a positive finite number.")
        if not np.isfinite(std_Threshold) or not 0 <= std_Threshold <= 1:
            raise ValueError("std_Threshold must be between 0 and 1.")
        if r_centerBeam is not None and (
            not np.isfinite(r_centerBeam) or r_centerBeam < 0
        ):
            raise ValueError("r_centerBeam must be nonnegative and finite.")
        if outer_ring is not None and (
            not np.isfinite(outer_ring)
            or outer_ring <= (0 if r_centerBeam is None else r_centerBeam)
        ):
            raise ValueError("outer_ring must be greater than r_centerBeam.")
        if polar is not None and (
            not isinstance(polar, (bool, np.bool_)) or polar != self.is_polar
        ):
            raise ValueError(
                "polar must agree with the object's polar metadata. "
                "The radial geometry is inferred from self.is_polar."
            )
        if intensity_transform not in ('log', 'log1p', 'sqrt', 'raw'):
            raise ValueError("intensity_transform must be 'log', 'log1p', 'sqrt', or 'raw'.")
        if normalize not in ('none', 'total'):
            raise ValueError("normalize must be 'none' or 'total'.")
        if filter_size is not None and (
            isinstance(filter_size, (bool, np.bool_))
            or not isinstance(filter_size, Integral)
            or filter_size < 1 or filter_size % 2 != 1
        ):
            raise ValueError("filter_size must be an odd positive integer or None.")
        if isinstance(filter_iterations, (bool, np.bool_)) or not isinstance(
            filter_iterations, Integral
        ) or filter_iterations < 0:
            raise ValueError("filter_iterations must be a nonnegative integer.")
        if split_connectivity not in (1, 2):
            raise ValueError("split_connectivity must be 1 (4-way) or 2 (8-way).")
        if include_mean_dps and not return_diagnostics:
            raise ValueError("include_mean_dps requires return_diagnostics=True.")
        if isinstance(max_plot_points, (bool, np.bool_)) or not isinstance(
            max_plot_points, Integral
        ) or max_plot_points < 1:
            raise ValueError("max_plot_points must be a positive integer.")

        A, B, C, D = self.shape
        n_patterns = A * B
        if n_components > n_patterns:
            raise ValueError("n_components exceeds the number of patterns.")
        if n_clusters is not None and n_clusters > n_patterns:
            raise ValueError("n_clusters exceeds the number of patterns.")
        if clustering_method == 'hdbscan' and hdbscan_min_cluster_size > n_patterns:
            raise ValueError("hdbscan_min_cluster_size exceeds the number of patterns.")
        if plot3dClusterMap and n_components < 3:
            raise ValueError("plot3dClusterMap requires at least 3 components.")
        if clustering_method == 'hierarchical' and n_patterns > 5000:
            raise ValueError(
                "Hierarchical clustering uses quadratic memory and is limited "
                "to 5000 patterns. Use 'k-means' or 'mini-batch-k-means'."
            )
        if isinstance(random_state, (bool, np.bool_)) or (
            random_state is not None and not isinstance(random_state, Integral)
        ):
            raise ValueError("random_state must be an integer or None.")
        rng = np.random.default_rng(random_state)

        if pca_fit_samples is not None and fit_samples is not None:
            raise ValueError("Specify only one of fit_samples and pca_fit_samples.")
        fit_samples = pca_fit_samples if fit_samples is None else fit_samples
        if fit_samples is None:
            n_fit_patterns = n_patterns
        elif isinstance(fit_samples, (bool, np.bool_)):
            raise ValueError("fit_samples must be an integer count or fraction.")
        elif isinstance(fit_samples, Integral):
            n_fit_patterns = int(fit_samples)
        elif isinstance(fit_samples, (float, np.floating)) and (
            np.isfinite(fit_samples) and 0 < fit_samples <= 1
        ):
            n_fit_patterns = int(np.ceil(n_patterns * fit_samples))
        else:
            raise ValueError("fit_samples must be an integer count or fraction in (0, 1].")
        if not n_components <= n_fit_patterns <= n_patterns:
            raise ValueError(
                "fit_samples must select between n_components and "
                "the total number of patterns."
            )

        _, detector_factor, detector_mode = _detector_scale(detector_units, self._coordinate_metadata())
        radial_selection = r_centerBeam is not None or outer_ring is not None
        if center is not None and (not radial_selection or self.is_polar):
            raise ValueError("center requires Cartesian radial selection; set the polar origin in to_polar.")
        if not isinstance(include_outer, (bool, np.bool_)):
            raise TypeError("include_outer must be boolean.")
        if include_outer and outer_ring is None:
            raise ValueError("include_outer requires outer_ring.")
        detector_selection = np.ones((C, D), dtype=bool)
        detector_center = None
        if radial_selection:
            if self.is_cepstral:
                raise ValueError("Use detector_mask instead of radial diffraction limits for a cepstrum.")
            if self.is_polar:
                radius, _, _, dr, _, _ = _polar_grid(self.polar_metadata, (C, D))
                radial_values = (radius[0] + np.arange(C) * dr)[:, None]
                detector_center = self.polar_metadata.get('center')
            else:
                detector_center, _ = _beam_center_pixels(
                    (C, D), self.center_beam_metadata, self.reciprocal_conv_factor, center=center,
                )
                yy, xx = np.ogrid[:C, :D]
                radial_values = np.hypot(yy - detector_center[0], xx - detector_center[1])
            factor = detector_factor if detector_mode == 'calibrated' else 1.0
            inner = 0.0 if r_centerBeam is None else float(_snap_pixel_indices(r_centerBeam / factor))
            outer = np.inf if outer_ring is None else float(_snap_pixel_indices(outer_ring / factor))
            detector_selection &= _annulus_mask(radial_values, inner, outer, include_outer)
        if detector_mask is not None:
            input_mask = np.asarray(detector_mask)
            if input_mask.shape != (C, D) or input_mask.dtype != np.bool_:
                raise ValueError(f"detector_mask must be Boolean with shape {(C, D)}.")
            detector_selection &= input_mask

        candidate_y, candidate_x = np.nonzero(detector_selection)
        n_candidate_features = len(candidate_y)
        if n_candidate_features == 0:
            raise ValueError("The detector selection contains no pixels.")
        if n_candidate_features < n_components:
            raise ValueError("Fewer detector pixels than components were selected.")

        batch_target_bytes = 32 * 1024 * 1024
        if batch_size is None:
            batch_size = max(
                n_components,
                min(512, max(1, batch_target_bytes // (4 * n_candidate_features))),
            )
        elif isinstance(batch_size, (bool, np.bool_)) or not isinstance(
            batch_size, Integral
        ) or batch_size < n_components:
            raise ValueError("batch_size must be an integer >= n_components.")

        def batch_edges(count, require_component_size=False):
            n_batches = max(1, int(np.ceil(count / batch_size)))
            if require_component_size:
                n_batches = min(n_batches, count // n_components)
            return np.linspace(0, count, n_batches + 1, dtype=int)

        def load_batch(scan_indices, kept_columns=None, feature_scales=None):
            # Only selected detector pixels are copied; normalization always
            # uses the same candidate region on every processing pass.
            batch = np.asarray(
                self.array[
                    (scan_indices // B)[:, None],
                    (scan_indices % B)[:, None],
                    candidate_y[None, :],
                    candidate_x[None, :],
                ],
                dtype=np.float32,
            )
            if not np.all(np.isfinite(batch)):
                raise ValueError("Clustering data contains nonfinite values.")
            np.maximum(batch, 0, out=batch)
            if normalize == 'total':
                mean_intensity = batch.sum(axis=1, keepdims=True, dtype=np.float64)
                mean_intensity /= n_candidate_features
                mean_intensity[mean_intensity == 0] = 1
                batch /= mean_intensity.astype(np.float32)
            if intensity_transform == 'log':
                np.maximum(batch, 1, out=batch)
                np.log(batch, out=batch)
            elif intensity_transform == 'log1p':
                np.log1p(batch, out=batch)
            elif intensity_transform == 'sqrt':
                np.sqrt(batch, out=batch)
            if power != 1:
                np.power(batch, power, out=batch)
            if not np.all(np.isfinite(batch)):
                raise ValueError("The chosen transform produced nonfinite values.")
            if kept_columns is None:
                return batch
            batch = batch[:, kept_columns]
            if feature_scales is not None:
                batch *= feature_scales
            return batch

        sums = np.zeros(n_candidate_features, dtype=np.float64)
        squared_sums = np.zeros(n_candidate_features, dtype=np.float64)
        all_edges = batch_edges(n_patterns)
        for start, stop in zip(all_edges[:-1], all_edges[1:]):
            batch = load_batch(np.arange(start, stop))
            sums += batch.sum(axis=0, dtype=np.float64)
            squared_sums += np.einsum('ij,ij->j', batch, batch, dtype=np.float64)

        means = sums / n_patterns
        variances = np.maximum(squared_sums / n_patterns - means**2, 0)
        deviations = np.sqrt(variances)
        resolved_weight_scale = None
        if feature_weighting == 'hard':
            keep_features = (deviations > 0) & (
                deviations >= std_Threshold * deviations.max()
            )
            selected_weights = np.ones(int(keep_features.sum()), dtype=np.float32)
        elif feature_weighting == 'soft':
            keep_features = deviations > 0
            if not np.any(keep_features):
                raise ValueError("No varying detector pixels remain for soft weighting.")
            resolved_weight_scale = (
                float(np.percentile(deviations[keep_features], 75))
                if soft_weight_scale is None else float(soft_weight_scale)
            )
            selected_deviations = deviations[keep_features]
            selected_weights = (
                selected_deviations / (selected_deviations + resolved_weight_scale)
            ).astype(np.float32)
        else:
            keep_features = np.ones(n_candidate_features, dtype=bool)
            selected_weights = np.ones(n_candidate_features, dtype=np.float32)

        feature_mask = np.zeros((C, D), dtype=bool)
        feature_mask[candidate_y[keep_features], candidate_x[keep_features]] = True
        feature_weights = np.zeros((C, D), dtype=np.float32)
        feature_weights[feature_mask] = selected_weights
        feature_scales = np.sqrt(selected_weights)
        n_features = int(keep_features.sum())
        if n_features < n_components:
            raise ValueError(
                f"Only {n_features} detector pixels remain; "
                f"n_components={n_components} is too large."
            )
        if plotStdMask:
            fig, ax = plt.subplots()
            ax.imshow(feature_weights, vmin=0, vmax=1)
            ax.set_title(f'Detector feature weights ({feature_weighting})')
            ax.set_axis_off()
            plt.show()
            plt.close(fig)

        fit_indices = (
            np.arange(n_patterns)
            if n_fit_patterns == n_patterns
            else np.sort(rng.choice(n_patterns, n_fit_patterns, replace=False))
        )
        if reduction_method == 'nmf':
            reducer = MiniBatchNMF(
                n_components=n_components, init='nndsvda',
                batch_size=batch_size, random_state=random_state,
            )
        else:
            reducer = IncrementalPCA(n_components=n_components)
        fit_edges = batch_edges(n_fit_patterns, require_component_size=True)
        n_fit_passes = nmf_epochs if reduction_method == 'nmf' else 1
        for _ in range(n_fit_passes):
            pass_indices = (
                rng.permutation(fit_indices)
                if reduction_method == 'nmf' else fit_indices
            )
            for start, stop in zip(fit_edges[:-1], fit_edges[1:]):
                batch = load_batch(
                    pass_indices[start:stop], keep_features, feature_scales,
                )
                reducer.partial_fit(batch)

        data_reduced = np.empty((n_patterns, n_components), dtype=np.float32)
        for start, stop in zip(all_edges[:-1], all_edges[1:]):
            batch = load_batch(
                np.arange(start, stop), keep_features, feature_scales,
            )
            data_reduced[start:stop] = reducer.transform(batch)

        if plotScree:
            fig, ax = plt.subplots()
            ax.plot(
                range(1, n_components + 1),
                reducer.explained_variance_ratio_, marker='o',
            )
            ax.set_title("Scree Plot")
            ax.set_xlabel("Principal Component")
            ax.set_ylabel("Variance Explained")
            plt.show()
            plt.close(fig)
    
        if clustering_method == "k-means":
            clustering_model = KMeans(n_clusters=n_clusters, random_state=random_state)
            with threadpool_limits(limits=1, user_api='openmp'):
                clusters = clustering_model.fit_predict(data_reduced)
        elif clustering_method == 'mini-batch-k-means':
            clustering_model = MiniBatchKMeans(
                n_clusters=n_clusters, random_state=random_state,
                batch_size=max(1024, 3 * n_clusters),
            )
            with threadpool_limits(limits=1, user_api='openmp'):
                clusters = clustering_model.fit_predict(data_reduced)
        elif clustering_method == 'gaussian-mixture':
            clustering_model = GaussianMixture(
                n_components=n_clusters, covariance_type=gmm_covariance_type,
                random_state=random_state,
            )
            with threadpool_limits(limits=1, user_api='openmp'):
                clusters = clustering_model.fit_predict(data_reduced)
        elif clustering_method == 'hdbscan':
            clustering_model = HDBSCAN(
                min_cluster_size=hdbscan_min_cluster_size,
                min_samples=hdbscan_min_samples,
            )
            clusters = clustering_model.fit_predict(data_reduced)
        else:
            from scipy.cluster.hierarchy import linkage, fcluster
            linkage_matrix = linkage(data_reduced, method='ward')
            clusters = fcluster(linkage_matrix, n_clusters, criterion='maxclust') - 1
            clustering_model = None

        if plot3dClusterMap:
            plotted = (
                np.arange(n_patterns) if n_patterns <= max_plot_points
                else np.sort(rng.choice(n_patterns, max_plot_points, replace=False))
            )
            plotted_labels = np.unique(clusters)
            colormap = plt.get_cmap(cluster_cmap or 'gnuplot', len(plotted_labels))
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            for i, label_value in enumerate(plotted_labels):
                chosen = plotted[clusters[plotted] == label_value]
                if chosen.size == 0:
                    continue
                ax.scatter(
                    data_reduced[chosen, 0], data_reduced[chosen, 1],
                    data_reduced[chosen, 2],
                    c=['0.35' if label_value == -1 else colormap(i)],
                    label='Noise' if label_value == -1 else f'Cluster {label_value + 1}',
                    s=2, alpha=0.5,
                )
            plt.show()
            plt.close(fig)

        cluster_map = clusters.reshape(A, B)
        if filter_size is not None:
            for _ in range(filter_iterations):
                cluster_map = self._majority_filter_labels(cluster_map, filter_size)

        mapping = None
        if split_disconnected:
            cluster_map, mapping = split_disconnected_clusters(
                cluster_map, connectivity=split_connectivity, background=-1,
            )

        cluster_labels, cluster_sizes = np.unique(cluster_map, return_counts=True)
        if plotClusterMap:
            colormap = plt.get_cmap(cluster_cmap or 'gnuplot', len(cluster_labels))
            palette = (colormap(np.arange(len(cluster_labels)))[:, :3] * 255).astype(np.uint8)
            palette[cluster_labels == -1] = (80, 80, 80)
            cluster_map_colored = palette[np.searchsorted(cluster_labels, cluster_map)]
            fig, ax = plt.subplots()
            ax.imshow(cluster_map_colored)
            n_found_clusters = int(np.count_nonzero(cluster_labels != -1))
            ax.set_title(f"Cluster Map ({A}x{B}) with {n_found_clusters} Clusters")
            ax.set_axis_off()
            plt.show()
            plt.close(fig)

        if not return_diagnostics:
            return cluster_map

        diagnostics = {
            'detector_mask': detector_selection,
            'feature_mask': feature_mask,
            'feature_weights': feature_weights,
            'feature_count': n_features,
            'feature_weighting': feature_weighting,
            'soft_weight_scale': resolved_weight_scale,
            'reduction_method': reduction_method,
            'n_components': n_components,
            'nmf_epochs': nmf_epochs if reduction_method == 'nmf' else None,
            'explained_variance_ratio': (
                reducer.explained_variance_ratio_.copy()
                if reduction_method == 'pca' else None
            ),
            'reduction_fit_patterns': n_fit_patterns,
            'pca_fit_patterns': n_fit_patterns,
            'cluster_labels': cluster_labels,
            'cluster_sizes': cluster_sizes,
            'clustering_method': clustering_method,
            'intensity_transform': intensity_transform,
            'normalize': normalize,
            'power': power,
            'detector_units': detector_units,
            'center_px': detector_center,
            'include_outer': include_outer,
            'r_centerBeam': r_centerBeam,
            'outer_ring': outer_ring,
            'inertia': (
                float(clustering_model.inertia_)
                if hasattr(clustering_model, 'inertia_') else None
            ),
        }
        if reduction_method == 'nmf':
            diagnostics['component_vectors'] = reducer.components_.astype(
                np.float32, copy=True,
            )
        if clustering_method == 'gaussian-mixture':
            confidence = np.empty(n_patterns, dtype=np.float32)
            for start, stop in zip(all_edges[:-1], all_edges[1:]):
                confidence[start:stop] = clustering_model.predict_proba(
                    data_reduced[start:stop]
                ).max(axis=1)
            diagnostics['model_confidence'] = confidence.reshape(A, B)
            diagnostics['gmm_covariance_type'] = gmm_covariance_type
        if clustering_method == 'hdbscan':
            diagnostics['noise_count'] = int(np.count_nonzero(clusters == -1))
        if mapping is not None:
            diagnostics['split_mapping'] = mapping

        if include_mean_dps:
            required_bytes = len(cluster_labels) * C * D * np.dtype(np.float64).itemsize
            if required_bytes > 512 * 1024 * 1024:
                raise ValueError(
                    "Mean diffraction patterns would require over 512 MiB. "
                    "Use fewer clusters or omit include_mean_dps."
                )
            raw_sums = np.zeros((len(cluster_labels), C, D), dtype=np.float64)
            final_labels = cluster_map.ravel()
            full_pattern_bytes = max(1, self.array.dtype.itemsize * C * D)
            mean_batch_size = max(
                1, min(batch_size, batch_target_bytes // full_pattern_bytes),
            )
            for start in range(0, n_patterns, mean_batch_size):
                stop = min(start + mean_batch_size, n_patterns)
                scan_indices = np.arange(start, stop)
                batch = self.array[scan_indices // B, scan_indices % B]
                batch_labels = final_labels[start:stop]
                for row, label_value in enumerate(cluster_labels):
                    chosen = batch_labels == label_value
                    if np.any(chosen):
                        raw_sums[row] += batch[chosen].sum(axis=0, dtype=np.float64)
            diagnostics['mean_diffraction_patterns'] = (
                raw_sums / cluster_sizes[:, None, None]
            )

        return cluster_map, diagnostics


    #TODO: add option to automatically remove the per-cluster backgrounds by adding 
    #      a parameter `cluster_map` that will have the same shape as the real-space 
    def remove_bg(self, background, bg_frac=1, residual_bg_frac=0,
                  a_min=1, a_max=None, **resBg_kwargs):
        """
        Subtract a diffraction background and clip the resulting dataset.
        
        Parameters
        ----------
        background : ndarray or ReciprocalSpace
            Background diffraction pattern matching the last two data axes.
        bg_frac : float, optional
            The fraction of the background to be subtracted from the dataset.
            Must be between 0 and 1 (inclusive).
        residual_bg_frac : float, optional
            Fraction of the per-pattern residual background to subtract.
        a_min, a_max : float or None, optional
            Lower and upper clipping limits after subtraction. ``a_min=1``
            matches ``clip()``; set ``a_min=None`` to leave values unclipped.
        **resBg_kwargs
            Options passed to ``get_residualBg`` when residual subtraction is used.
        
        Returns
        -------
        HyperData
            A new instance of HyperData with the background subtracted.
        
        Raises
        ------
        ValueError
            If 'bg_frac' is not within the required range [0, 1] or 'background' is 
            not of the same shape as the diffraction patterns.
        """
        _require_pattern_axes(self.axis_names, 'remove_bg')
        if not (0 <= bg_frac <= 1):
            raise ValueError("'bg_frac' must be between 0 and 1, inclusive.")
        
        if not (0 <= residual_bg_frac <= 1):
            raise ValueError("'residual_bg_frac' must be between 0 and 1, inclusive.")
        
        background_array = np.asarray(
            background.array if isinstance(background, ReciprocalSpace)
            else background
        )
        if background_array.shape != self.array.shape[-2:]:
            raise ValueError(
                "'background' must match the last two dimensions of the "
                f"dataset, {self.array.shape[-2:]}."
            )
        if a_min is not None and a_max is not None and a_min > a_max:
            raise ValueError("a_min must be less than or equal to a_max.")

        working_dtype = np.result_type(
            self.array.dtype, background_array.dtype, np.float32
        )
        result = np.asarray(self.array, dtype=working_dtype) - (
            np.asarray(background_array, dtype=working_dtype) * bg_frac
        )
        if residual_bg_frac > 0:
            residual_bg = self.get_residualBg(**resBg_kwargs)
            if not isinstance(residual_bg, np.ndarray) or residual_bg.shape != self.shape[:-2]:
                raise ValueError(
                    "remove_bg requires one residual background per diffraction "
                    "pattern; use bg_method='rings_mean' or 'grimms_ring'."
                )
            result -= residual_bg[..., None, None] * residual_bg_frac

        if a_min is not None or a_max is not None:
            np.clip(result, a_min, a_max, out=result)
        return self._spawn(result, preserve_unfold=True, operation='remove_bg',
                           parameters=dict(background=background, bg_frac=bg_frac,
                                           residual_bg_frac=residual_bg_frac, a_min=a_min,
                                           a_max=a_max, options=resBg_kwargs))

    def to_polar(self,
                 center: Tuple[float, float] | str | None = None,
                 r_max: float = None,
                 output_shape: Tuple[int, int] = None,
                 order: int = 1,
                 fill_value: float = 0.0,
                 clip: bool = False,
                 progress: bool = True
                 ) -> "HyperData":
        """
        Remap each diffraction pattern from Cartesian ``(Ky, Kx)`` to polar
        ``(radius, angle)`` coordinates.

        The default output samples the largest centered circle that fits inside
        the diffraction pattern. The radial size is ``ceil(r_max)`` and the
        angular size is ``ceil(2*pi*r_max)``, so angular sampling roughly
        matches the outer circumference. The returned object stores
        ``polar_metadata`` so downstream methods know that the last two axes
        are ``kr`` and ``ktheta``. ``ktheta`` is displayed from 0 to 360
        degrees, while ``kr`` is displayed in the original reciprocal units
        when calibration is available.

        Parameters
        ----------
        center : (Ky, Kx), 'midpoint' or None, optional
            Origin in Cartesian pixels. None uses the stored beam center
            or the subpixel image midpoint. ``'midpoint'`` ignores metadata.
        r_max : float, optional
            Maximum sampled radius in pixels. Defaults to the largest centered
            circle that fits inside the diffraction pattern. If a larger radius
            is requested, out-of-bounds samples are filled with ``fill_value``.
        output_shape : tuple (n_r, n_theta), optional
            Number of radial and angular samples. By default, use
            ``(max(1, ceil(r_max)), max(4, ceil(2*pi*r_max)))``.
        order : int, default=1
            Spline order from 0 to 5 (0=nearest, 1=bilinear, 3=cubic).
            Interpolation promotes integer input to floating point. Nearest
            preserves the input dtype if the fill value is representable.
        fill_value : float, optional
            Value assigned to out-of-bounds samples after any clipping.
            If needed, a wider output dtype is selected. For nearest sampling
            of 64-bit counts, use a representable integer fill.
        clip : bool, optional
            If True, apply :func:`clip_values` to each transformed pattern.
            Defaults to False to preserve zeros and sub-unit intensities.
        progress : bool, optional
            If True, display a progress bar.

        Returns
        -------
        HyperData
            New object with shape ``(B, n_r, n_theta)`` for 3D data or
            ``(Ry, Rx, n_r, n_theta)`` for 4D data.
        """
        _require_pattern_axes(self.axis_names, 'to_polar')
        if self.is_polar or self.is_cepstral:
            raise ValueError('to_polar requires Cartesian diffraction data.')
        if self.ndim not in (3, 4):
            raise ValueError("to_polar requires a 3D stack or a 4D scan.")
        height, width = self.pattern_shape
        _interpolation_dtype(self.dtype, order, clip, fill_value)

        (cy, cx), r_max_used, (n_r, n_theta) = _polar_spec(
            (height, width), center, r_max, output_shape,
            beam_metadata=self.center_beam_metadata, conv_factor=self.reciprocal_conv_factor,
        )

        # Increasing theta is clockwise in row-first array coordinates.
        # Broadcast vectors rather than materializing two auxiliary meshes.
        radial = np.linspace(0, r_max_used, n_r)[:, None]
        angles = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        coords = np.empty((2, n_r, n_theta))
        coords[0] = cy + radial * np.sin(angles)
        coords[1] = cx + radial * np.cos(angles)
        out_arr = _resample_patterns(
            self.array, coords, order=order, fill_value=fill_value, clip=clip,
            progress=progress, description='Diffraction patterns',
        )

        # The last two axes now describe radius and angle, not Cartesian pixels.
        polar_hd = self._spawn(
            out_arr,
            operation='to_polar', parameters=dict(center=(cy, cx), r_max=r_max_used, order=order,
                                                   fill_value=fill_value, clip=clip),
            reciprocal_units=None,
            reciprocal_conv_factor=None,
            center_beam_metadata=None,
        )
        radius_step_pixels = r_max_used / n_r
        radius_sample_step_pixels = r_max_used / (n_r - 1) if n_r > 1 else 0.0
        radius_unit_scale = (
            self.reciprocal_conv_factor
            if self.reciprocal_conv_factor is not None
            else 1.0
        )
        radius_units = (
            self.reciprocal_units
            if self.reciprocal_units is not None
            else 'pixels'
        )
        polar_hd.polar_metadata = {
            'is_polar': True,
            'center': (cy, cx),
            'r_max': r_max_used,
            'output_shape': (n_r, n_theta),
            'cartesian_shape': (height, width),
            'cartesian_center': (cy, cx),
            'cartesian_origin_beam': _polar_origin_beam(
                (height, width), (cy, cx), self.center_beam_metadata, self.reciprocal_conv_factor,
            ),
            'cartesian_reciprocal_units': self.reciprocal_units,
            'cartesian_reciprocal_conv_factor': self.reciprocal_conv_factor,
            'axis_order': ('radius', 'theta'),
            'radius_range': (0.0, r_max_used),
            'radius_range_pixels': (0.0, r_max_used),
            'radius_support_range_pixels': (0.0, r_max_used),
            'radius_display_range': (
                0.0,
                r_max_used * radius_unit_scale,
            ),
            'radius_units': radius_units,
            'radius_conv_factor': radius_unit_scale,
            'radius_step_pixels': radius_step_pixels,
            'radius_step': radius_step_pixels * radius_unit_scale,
            'radius_sample_step_pixels': radius_sample_step_pixels,
            'radius_sample_step': radius_sample_step_pixels * radius_unit_scale,
            'theta_range': (0.0, 360.0),
            'theta_sample_start': 0.0,
            'theta_units': 'deg',
            'theta_step': 360.0 / n_theta,
            'order': order,
            'fill_value': fill_value,
        }
        return polar_hd

    def to_cartesian(self,
                     output_shape: Union[Tuple[int, int], str] = None,
                     center: Tuple[float, float] = None,
                     order: int = 1,
                     fill_value: float = 0.0,
                     clip: bool = False,
                     progress: bool = True
                     ) -> "HyperData":
        """
        Resample polar diffraction data back onto a Cartesian ``(ky, kx)`` grid.

        This is an inverse resampling operation, not an exact undo of
        :meth:`to_polar`. Any Cartesian pixels outside the sampled polar
        support are filled with ``fill_value``. After cropping, this includes
        missing inner radii and angular sectors. Stored sample origins and
        steps are used; a cropped sector is never treated as a full circle.

        Parameters
        ----------
        output_shape : tuple(int, int), 'original', or None, optional
            Cartesian diffraction shape ``(Ky, Kx)`` to reconstruct. If None,
            use ``(2*n_r, 2*n_r)``, where ``n_r`` is the polar radial axis
            size. This makes the polar ``kr_max`` map to a circle whose
            diameter is the output image width/height. Use ``'original'`` to
            reconstruct on the Cartesian shape stored by :meth:`to_polar`.
        center : tuple(float, float) or None, optional
            Cartesian center ``(cy, cx)`` in the output image. If None, use the
            output midpoint. With ``output_shape='original'``, use the stored
            original Cartesian center when available.
        order : int, optional
            Spline interpolation order (0 through 5). Interpolation promotes
            integer input to floating point. Nearest preserves its dtype
            if the fill value is representable.
        fill_value : float, optional
            Value assigned outside the polar support after clipping. Use a
            representable integer for nearest sampling of 64-bit counts.
        clip : bool, optional
            If True, apply :func:`clip_values` to each reconstructed pattern.
            Defaults to False to preserve zeros and sub-unit intensities.
        progress : bool, optional
            If True, display a progress bar.

        Returns
        -------
        HyperData
            New Cartesian HyperData object. The returned object is not marked
            polar. Its reciprocal calibration is computed from the polar
            ``kr_max`` and the selected Cartesian output radius, so the
            displayed ``Kx``/``Ky`` scale matches the polar radial scale.
            If the polar origin was a recorded direct beam, full-circle
            support reaching zero restores its center. A complete retained
            disk also restores its scaled radius, not its historical fits.
        """
        if not self.is_polar:
            raise ValueError(
                "to_cartesian can only be called on HyperData produced by "
                "to_polar, or on an object with polar_metadata."
            )

        if self.ndim not in (3, 4):
            raise ValueError("to_cartesian requires a 3D polar stack or a 4D scan.")
        n_r, n_theta = self.pattern_shape
        _interpolation_dtype(self.dtype, order, clip, fill_value)

        metadata = self.polar_metadata or {}
        radius, radial_support, theta_support, radial_step, theta_start, theta_step = _polar_grid(
            metadata, (n_r, n_theta),
        )
        use_original_canvas = False
        if output_shape is None:
            output_shape = (2 * n_r, 2 * n_r)
        elif isinstance(output_shape, str):
            if output_shape.lower() != 'original':
                raise ValueError("output_shape must be a tuple, None, or 'original'.")
            output_shape = metadata.get('cartesian_shape')
            if output_shape is None:
                raise ValueError(
                    "output_shape is required because polar_metadata does not "
                    "contain 'cartesian_shape'."
                )
            use_original_canvas = True
        height, width = _reciprocal_crop_shape((0, n_r), (0, n_theta), output_shape)

        if center is None:
            if use_original_canvas:
                center = metadata.get(
                    'cartesian_center',
                    metadata.get(
                        'center',
                        ((height - 1) / 2.0, (width - 1) / 2.0),
                    ),
                )
            else:
                center = ((height - 1) / 2.0, (width - 1) / 2.0)
        cy, cx = center
        cy = float(cy)
        cx = float(cx)
        if not np.all(np.isfinite((cy, cx))):
            raise ValueError('center must contain finite (y, x) coordinates.')

        r_max = float(radial_support[1])
        if not np.isfinite(r_max) or r_max <= 0:
            raise ValueError("polar_metadata must define a positive finite r_max.")

        if use_original_canvas:
            output_radius_pixels = r_max
        else:
            output_radius_pixels = min(height, width) / 2.0
        if not np.isfinite(output_radius_pixels) or output_radius_pixels <= 0:
            raise ValueError("The output Cartesian radius must be positive.")

        y_grid, x_grid = np.ogrid[:height, :width]
        dy, dx = y_grid - cy, x_grid - cx
        source_radius = np.hypot(dy, dx) * (r_max / output_radius_pixels)
        radius_coord = (
            (source_radius - radius[0]) / radial_step if radial_step > 0
            else np.zeros_like(source_radius)
        )
        theta_degrees = np.degrees(np.arctan2(dy, dx))
        theta_unwrapped = theta_support[0] + np.mod(theta_degrees - theta_support[0], 360.0)
        theta_coord = (theta_unwrapped - theta_start) / theta_step
        periodic = _full_turn(theta_support)
        if periodic:
            theta_coord %= n_theta
        # A cropped annulus or sector cannot provide data outside its support.
        outside_support = (source_radius < radial_support[0]) | (source_radius > radial_support[1])
        if not periodic:
            outside_support |= theta_unwrapped >= theta_support[1]
        out_arr = _resample_patterns(
            self.array, (radius_coord, theta_coord), order=order, fill_value=fill_value,
            clip=clip, progress=progress, description='Cartesian diffraction patterns',
            periodic=periodic, outside=outside_support,
        )

        radius_factor = metadata.get('radius_conv_factor')
        if radius_factor is None:
            radius_factor = metadata.get('cartesian_reciprocal_conv_factor')
        if radius_factor is None:
            radius_factor = metadata.get('radius_display_range', (0.0, r_max))[1] / r_max
        if not np.isscalar(radius_factor) or not np.isfinite(radius_factor) or radius_factor <= 0:
            raise ValueError('Polar radial conversion factor must be positive and finite.')
        reciprocal_units = metadata.get(
            'radius_units',
            metadata.get('cartesian_reciprocal_units'),
        )
        reciprocal_conv_factor = r_max * radius_factor / output_radius_pixels
        if reciprocal_units is None or (
                reciprocal_units == 'pixels' and metadata.get('cartesian_reciprocal_units') is None):
            # Do not turn an uncalibrated input into a calibrated detector:
            # "auto" and "calibrated" should still refer to the actual units.
            reciprocal_units = reciprocal_conv_factor = None
        beam = _reconstructed_beam(
            metadata, (height, width), (cy, cx), radial_support,
            output_radius_pixels, reciprocal_units, reciprocal_conv_factor,
        )

        return self._spawn(
            out_arr,
            operation='to_cartesian', parameters=dict(center=(cy, cx), order=order,
                                                       fill_value=fill_value, clip=clip),
            reciprocal_units=reciprocal_units,
            reciprocal_conv_factor=reciprocal_conv_factor,
            polar_metadata=None,
            center_beam_metadata=beam,
        )

    def get_average_clusters(self,
                             cluster_map: np.ndarray,
                             domain: str = 'real',
                             plot_averages: bool = True,
                             vmin: float = 4,
                             vmax: float = 14,
                             cmap: str = 'turbo',
                             logScale: bool = True) -> "HyperData":
        """
        Average over clusters defined in either the real (scan) domain or
        the reciprocal (diffraction) domain.

        Parameters
        ----------
        cluster_map : 2D array of ints
            If domain=='real', shape must equal (A, B).
            If domain=='reciprocal', shape must equal (C, D).
        domain : {'real', 'reciprocal'}
            Which axes of `self.array` the cluster_map indexes:
              - 'real'      → cluster_map shape = (A, B)
              - 'reciprocal'→ cluster_map shape = (C, D)
        plot_averages : bool
            If True, show each cluster’s average as an image.
        vmin, vmax, cmap : passed to plt.imshow
        logScale : bool
            If True, plot np.log(average + 1) instead of raw average.

        Returns
        -------
        HyperData
            Holds an array of shape
              - (n_clusters, C, D) for domain='real'
              - (n_clusters, A, B) for domain='reciprocal'
        """
        arr = self.array
        shp = arr.shape

        # must be 4D
        if arr.ndim != 4:
            raise ValueError("`get_average_clusters` only supports 4D HyperData")

        A, B, C, D = shp
        E, F = cluster_map.shape

        # pick domain
        if domain == 'real':
            if (E, F) != (A, B):
                raise ValueError(f"cluster_map shape {cluster_map.shape} ≠ data real‐domain {(A,B)}")
            # cluster labels and counts
            labels = np.unique(cluster_map)
            n_clusters = labels.size
            # output: average diffraction per real‐domain cluster
            avg = np.zeros((n_clusters, C, D), dtype=arr.dtype)

            for idx, lbl in enumerate(labels):
                mask = (cluster_map == lbl)
                # arr[mask, :, :] shapes to (#pixels_in_cluster, C, D)
                avg[idx] = arr[mask, :, :].mean(axis=0)

        elif domain == 'reciprocal':
            if (E, F) != (C, D):
                raise ValueError(f"cluster_map shape {cluster_map.shape} ≠ data reciprocal‐domain {(C,D)}")
            labels = np.unique(cluster_map)
            n_clusters = labels.size
            # output: average real‐space image per reciprocal‐domain cluster
            avg = np.zeros((n_clusters, A, B), dtype=arr.dtype)

            for idx, lbl in enumerate(labels):
                mask = (cluster_map == lbl)
                # arr[:, :, mask] → shape (A, B, #pixels)
                avg[idx] = arr[:, :, mask].mean(axis=2)

        else:
            raise ValueError("`domain` must be 'real' or 'reciprocal'")

        # plotting
        if plot_averages:
            for i in range(n_clusters):
                data = avg[i] + 1
                if logScale:
                    disp = np.log(data)
                else:
                    disp = data

                plt.figure(dpi=150)
                plt.imshow(disp, vmin=vmin, vmax=vmax, cmap=cmap,)
                plt.axis('off')
                plt.title(f"Cluster {i} ({domain})")
                plt.show()

        if domain == 'real':
            return self._spawn(
                avg,
                operation='get_average_clusters', parameters=dict(domain=domain, cluster_map=cluster_map),
                real_units=None,
                real_conv_factor=None,
            )

        return self._spawn(
            avg,
            operation='get_average_clusters', parameters=dict(domain=domain, cluster_map=cluster_map),
            reciprocal_units=None,
            reciprocal_conv_factor=None,
        )

    def get_stdev_clusters(self,
                           cluster_map: np.ndarray,
                           threshold: float     = None,
                           r_min: float         = 0.0,
                           r_max: float         = None,
                           logScale: bool       = False,
                           power: float         = None
                          ) -> "HyperData":
        """
        Compute per‐cluster standard deviations in the diffraction domain
        (real‐space clustering only), with optional preprocessing
        (power‐law or log transform), and optional thresholding
        between radii [r_min, r_max].

        Parameters
        ----------
        cluster_map : 2D int array, shape (A, B)
            Real‐space cluster labels.
        threshold : float in [0,1], optional
            If None, returns raw std‐dev arrays.
            If set, returns boolean masks where
              std >= threshold * max(std within [r_min,r_max]).
        r_min : float, default=0.0
            Inner radius (px) to exclude (previously `r_center`).
        r_max : float, optional
            Outer radius (px) to exclude beyond this in thresholding.
            Defaults to `min(cy, cx)` (the largest fully‐inside radius).
        logScale : bool, default=False
            If True, apply np.log(data + 1) before computing std‐dev.
        power : float, optional
            If provided, raise each pattern to this power before any log.

        Returns
        -------
        HyperData
            If `threshold is None`:  `.array` shape = (n_clusters, C, D) of float std‐devs.
            If `threshold` set:      `.array` shape = (n_clusters, C, D) of bool masks.
        """
        arr = self.array
        if arr.ndim != 4:
            raise ValueError("get_stdev_clusters only supports 4D HyperData")
        A, B, C, D = arr.shape

        if cluster_map.shape != (A, B):
            raise ValueError(f"cluster_map shape {cluster_map.shape} ≠ (A,B)=({A},{B})")

        # 1) compute raw std‐dev per cluster
        labels = np.unique(cluster_map)
        n_clusters = labels.size
        stdev_arr = np.zeros((n_clusters, C, D), dtype=float)

        for i, lbl in enumerate(labels):
            sel = (cluster_map == lbl)
            data = arr[sel]  # shape = (#pixels_in_cluster, C, D)
            if power is not None:
                data = data ** power
            if logScale:
                data = np.log(data + 1)
            stdev_arr[i] = data.std(axis=0) if data.size else 0.0

        # 2) if no threshold → return the raw std‐dev map
        if threshold is None:
            return self._spawn(
                stdev_arr,
                operation='get_stdev_clusters', parameters=dict(cluster_map=cluster_map, logScale=logScale, power=power),
                real_units=None,
                real_conv_factor=None,
            )

        # 3) validate threshold
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("`threshold` must be between 0 and 1")

        # 4) build radial masks
        y, x = np.indices((C, D))
        cy, cx = (C - 1) / 2.0, (D - 1) / 2.0
        dist = np.hypot(y - cy, x - cx)

        # default r_max → largest fully‐inside radius
        r_max_used = r_max if r_max is not None else min(cy, cx)

        # we only consider pixels with r_min ≤ r ≤ r_max_used
        region = (dist >= r_min) & (dist <= r_max_used)

        # 5) build boolean mask per cluster
        bool_arr = np.zeros_like(stdev_arr, dtype=bool)
        for i in range(n_clusters):
            sd = stdev_arr[i]
            valid = region
            max_sd = sd[valid].max() if np.any(valid) else 0.0
            thresh_val = threshold * max_sd
            bool_arr[i] = (sd >= thresh_val) & region

        return self._spawn(
            bool_arr,
            operation='get_stdev_clusters', parameters=dict(cluster_map=cluster_map, threshold=threshold,
                                                           r_min=r_min, r_max=r_max, logScale=logScale, power=power),
            real_units=None,
            real_conv_factor=None,
        )
    
#%%

class ReciprocalSpace:
    """
    Container for a single 2D reciprocal-space image or diffraction pattern.

    Parameters
    ----------
    data : np.ndarray
        Two-dimensional reciprocal-space data.
    units : str or None, optional
        Physical units associated with the reciprocal-space pixel spacing
        (for example ``'mrad'`` or ``'A^-1'``).
    conv_factor : float or None, optional
        Conversion factor from pixels to physical units, expressed as
        ``units / pixel``. When omitted, plots default to pixel units.
    polar_metadata : dict or None, optional
        Description of a ``(kr, ktheta)`` image produced by a polar transform.
    center_beam_metadata : dict or None, optional
        Direct-beam center and radius information, when available.
    """

    def __init__(self, data, units: str = None, conv_factor: float = None,
                 polar_metadata: dict = None,
                 center_beam_metadata: dict = None,
                 cepstral_metadata: dict = None):
        """Store the image and copy optional polar and direct-beam metadata."""
        self.array = data
        self.shape = data.shape
        self._denoise_engine = _DenoiseEngine(data, hyperdata_type=HyperData)
        self.units = None
        self.conv_factor = None
        self.polar_metadata = deepcopy(polar_metadata) if polar_metadata is not None else None
        self.cepstral_metadata = deepcopy(cepstral_metadata) if cepstral_metadata is not None else None
        if self.polar_metadata is not None and self.cepstral_metadata is not None:
            raise ValueError('Cepstral and polar coordinate metadata cannot be combined.')
        self.center_beam_metadata = (
            deepcopy(center_beam_metadata)
            if center_beam_metadata is not None
            else None
        )

        if units is not None or conv_factor is not None:
            self.units, self.conv_factor = HyperData._validate_scale(units, conv_factor, 'reciprocal')

    @property
    def is_polar(self):
        """Return True when this 2D image is in polar ``(kr, ktheta)`` space."""
        return self.polar_metadata is not None

    @property
    def is_cepstral(self):
        """Return True for EWPC/Fourier-conjugate pattern axes."""
        return self.cepstral_metadata is not None

    def set_scale(self, units: str, conv_factor: float):
        """
        Attach a reciprocal-space calibration to the diffraction pattern.

        Parameters
        ----------
        units : str
            Physical reciprocal-space units, for example ``'mrad'`` or
            ``'A^-1'``.
        conv_factor : float
            Conversion factor in ``units / pixel``.

        Returns
        -------
        ReciprocalSpace
            The current object, updated in place. The direct beam stays at the
            same pixels. Recalibrate Cartesian data before converting coordinates.
        """
        units, factor = HyperData._validate_scale(units, conv_factor, 'reciprocal')
        return self._update_scale(units, factor)

    def clear_scale(self):
        """Remove Cartesian calibration while retaining beam geometry in pixels."""
        return self._update_scale(None, None)

    def _update_scale(self, units, factor):
        if self.is_polar or self.is_cepstral:
            raise ValueError('Reciprocal calibration requires Cartesian diffraction axes.')
        self.center_beam_metadata = _recalibrated_beam(
            self.center_beam_metadata, self.shape, self.conv_factor, units, factor,
        )
        self.units, self.conv_factor = units, factor
        return self

    def _resolve_scale(self, units=None, conv_factor=None):
        """Resolve plot calibration from explicit inputs or stored metadata."""
        resolved_units = self.units if units is None else units
        resolved_factor = self.conv_factor if conv_factor is None else conv_factor

        if resolved_units is None and resolved_factor is None:
            return None, None
        if resolved_units is None or resolved_factor is None:
            raise ValueError(
                "'units' and 'conv_factor' must be defined together, either "
                "on the object or in the method call."
            )
        if not np.isscalar(resolved_factor) or resolved_factor <= 0:
            raise ValueError("'conv_factor' must be a positive scalar.")

        return str(resolved_units).strip(), float(resolved_factor)

    def _format_unit_text(self, units):
        """Return a display-friendly unit label."""
        return _format_reciprocal_unit_text(units)

    def _axis_extent(self, conv_factor=None):
        """
        Return imshow-compatible axis limits centered at the diffraction origin.
        """
        ky, kx = self.shape
        scale = 1.0 if conv_factor is None else conv_factor
        center_y, center_x = self._display_center()
        # With imshow's upper origin, array row 0 belongs at positive ky.
        return (
            (-center_x - 0.5) * scale, (kx - center_x - 0.5) * scale,
            (center_y - ky + 0.5) * scale, (center_y + 0.5) * scale,
        )

    def _display_center(self):
        """Return the FFT zero for cepstral data, otherwise the image midpoint."""
        if self.is_cepstral:
            return tuple(self.cepstral_metadata['center_px'])
        return tuple((size - 1) / 2 for size in self.shape)

    def _polar_axis_info(self, axis_units='auto'):
        """Return imshow extent and labels for polar ``(kr, ktheta)`` data."""
        metadata = self.polar_metadata or {}
        n_r, n_theta = self.shape
        mode = _normalize_unit_mode(axis_units, label='axis_units')
        radius_range_pixels = metadata.get(
            'radius_range_pixels',
            (0.0, float(n_r - 1)),
        )
        source_units = metadata.get('cartesian_reciprocal_units')
        source_factor = metadata.get('cartesian_reciprocal_conv_factor')

        if mode == 'pixels':
            radius_min, radius_max = radius_range_pixels
            radius_units = 'pixels'
            radius_sample_step = metadata.get(
                'radius_sample_step_pixels',
                metadata.get('radius_step_pixels', 1.0),
            )
        elif source_units is None or source_factor is None:
            if mode == 'calibrated':
                raise ValueError(
                    "axis_units='calibrated' requires polar metadata with "
                    "the original reciprocal-space calibration."
                )
            radius_min, radius_max = radius_range_pixels
            radius_units = 'pixels'
            radius_sample_step = metadata.get(
                'radius_sample_step_pixels',
                metadata.get('radius_step_pixels', 1.0),
            )
        else:
            if not np.isscalar(source_factor) or source_factor <= 0:
                raise ValueError(
                    "polar_metadata['cartesian_reciprocal_conv_factor'] must "
                    "be a positive scalar."
                )
            radius_min, radius_max = metadata.get(
                'radius_display_range',
                (
                    radius_range_pixels[0] * source_factor,
                    radius_range_pixels[1] * source_factor,
                ),
            )
            radius_units = source_units
            radius_sample_step = metadata.get(
                'radius_sample_step',
                metadata.get('radius_step', source_factor),
            )

        theta_min, theta_max = metadata.get('theta_range', (0.0, 360.0))
        theta_units = metadata.get('theta_units', 'deg')

        radius_unit_text = self._format_unit_text(radius_units)
        theta_unit_text = self._format_unit_text(theta_units)
        radius_sample_start = radius_min
        if radius_min == radius_max:
            support = metadata.get('radius_support_range_pixels', (radius_min, radius_max))
            display_scale = source_factor if mode != 'pixels' and source_factor is not None else 1.0
            radius_min, radius_max = np.asarray(support) * display_scale
        extent = (theta_min, theta_max, radius_max, radius_min)
        return extent, theta_unit_text, radius_unit_text, radius_sample_start, radius_sample_step

    def _spawn(self, data, units=_SCALE_UNSET, conv_factor=_SCALE_UNSET,
               polar_metadata=_SCALE_UNSET,
               center_beam_metadata=_SCALE_UNSET,
               cepstral_metadata=_SCALE_UNSET):
        """Create a new ReciprocalSpace object while preserving calibration."""
        if units is _SCALE_UNSET:
            units = self.units
        if conv_factor is _SCALE_UNSET:
            conv_factor = self.conv_factor
        if polar_metadata is _SCALE_UNSET:
            polar_metadata = self.polar_metadata
        if center_beam_metadata is _SCALE_UNSET:
            center_beam_metadata = self.center_beam_metadata
        if cepstral_metadata is _SCALE_UNSET:
            cepstral_metadata = self.cepstral_metadata if tuple(data.shape) == tuple(self.shape) else None
        return ReciprocalSpace(
            data,
            units=units,
            conv_factor=conv_factor,
            polar_metadata=deepcopy(polar_metadata) if polar_metadata is not None else None,
            cepstral_metadata=cepstral_metadata,
            center_beam_metadata=(
                deepcopy(center_beam_metadata)
                if center_beam_metadata is not None
                else None
            ),
        )

    def copy(self):
        """
        Return an independent copy of this ReciprocalSpace object.

        The image array, calibration, and polar metadata are copied so the
        returned object can be edited without changing this object.
        """
        return self._spawn(np.array(self.array, copy=True))

    @staticmethod
    def _plot_tick_count(value, name, minimum=1):
        """Validate a requested number of displayed tick marks."""
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (Integral, np.integer)
        ) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
        return int(value)

    @staticmethod
    def _draw_scale_bar(ax, length, unit_text, color, position, label,
                        mode, *, extent=None, radius_max=None):
        """Draw a reciprocal-length bar without changing image coordinates."""
        margin = 0.06
        if mode == 'polar':
            span = 2 * radius_max
            bar_width = length / span
            # Keep the bar inside the lower chord of the circular image.
            y_position = 0.15
            chord_half_width = np.sqrt(0.25 - (y_position - 0.5) ** 2)
            x_min = 0.5 - chord_half_width + 0.02
            x_max = 0.5 + chord_half_width - 0.02
            if bar_width > x_max - x_min:
                raise ValueError("scale_bar is too long for the polar plot.")
            cap_height = 0.012
            transform = ax.transAxes
        else:
            span = extent[1] - extent[0]
            bar_width = length
            if bar_width > (1 - 2 * margin) * span:
                raise ValueError("scale_bar is too long for the displayed image.")
            y_position = extent[2] + 0.07 * (extent[3] - extent[2])
            cap_height = 0.012 * (extent[3] - extent[2])
            transform = ax.transData

        if position == 'left':
            x_start = x_min if mode == 'polar' else extent[0] + margin * span
        elif position == 'right':
            x_start = (x_max - bar_width) if mode == 'polar' else (
                extent[1] - margin * span - bar_width
            )
        else:
            x_start = (1 - bar_width) / 2 if mode == 'polar' else (
                (extent[0] + extent[1] - bar_width) / 2
            )
        x_end = x_start + bar_width
        outline = [
            path_effects.Stroke(linewidth=5, foreground='black'),
            path_effects.Normal(),
        ]
        ax.plot(
            [x_start, x_end], [y_position, y_position],
            color=color, linewidth=3, transform=transform,
            solid_capstyle='butt', clip_on=False, zorder=5,
            path_effects=outline,
        )
        for x_position in (x_start, x_end):
            ax.plot(
                [x_position, x_position],
                [y_position - cap_height, y_position + cap_height],
                color=color, linewidth=2, transform=transform,
                clip_on=False, zorder=5, path_effects=outline,
            )
        if label:
            ax.text(
                (x_start + x_end) / 2,
                y_position + 1.8 * cap_height,
                f"{length:g} {unit_text}",
                color=color, ha='center', va='bottom',
                transform=transform, clip_on=False, zorder=5,
                path_effects=outline,
            )
    
    def show(self,
             power: float = 1,
             title: str = 'Diffraction Pattern',
             logScale: bool = True,
             axes: bool = True,
             vmin=None,
             vmax=None,
             figsize=(10, 10),
             aspect=None,
             cmap: str = 'turbo',
             coords: np.ndarray | None = None,
             axis_units='auto',
             y=None,
             x=None,
             overlay_mask=None,
             overlay_color='green',
             overlay_alpha=0.3,
             mode='cartesian',
             grid=False,
             grid_ticks=None,
             radial_ticks=None,
             angular_ticks=None,
             grid_color='white',
             grid_alpha=0.35,
             scale_bar=None,
             scale_bar_position=None,
             scale_bar_color='white',
             scale_bar_label=True,
             center=None,
             **scatter_kwargs):
        """
        Visualize the diffraction pattern stored in this ReciprocalSpace object.
    
        The diffraction pattern is displayed with optional log-scaling and
        intensity exponentiation. Optionally, a set of (y, x) peak coordinates
        can be overlaid as a scatter plot on top of the image. ``mode='polar'``
        draws a circular plot. Cartesian input is sampled within its largest
        centered circle for this display only; the stored array is unchanged.
        Angles increase clockwise from the right, matching array row order.
    
        Parameters
        ----------
        power : float, optional
            Intensity exponent. If `logScale` is True, the displayed image is
            `power * log(self.array)`. If `logScale` is False, the displayed
            image is `self.array ** power`. Default is 1.
        title : str, optional
            Title for the diffraction pattern (used on the axes when `axes=True`).
        logScale : bool, optional
            If True, use a logarithmic transform (`log`) of the data before
            exponentiation. If False, use a pure power-law transform.
        axes : bool, optional
            If True, show axes, ticks, and a colorbar. If False, hide these;
            a requested grid or scale bar still appears.
        vmin : float or None, optional
            Minimum intensity for color scaling. If None, it is inferred from
            the transformed data.
        vmax : float or None, optional
            Maximum intensity for color scaling. If None, it is inferred from
            the transformed data.
        figsize : tuple, optional
            Figure size passed to `plt.figure(figsize=...)`.
        aspect : float, str, or None, optional
            Aspect ratio for the displayed image. If not None, passed to
            `ax.set_aspect(aspect)` in rectangular mode. Circular polar mode
            keeps an equal aspect ratio.
        cmap : str, optional
            Matplotlib colormap name for the image. Default is 'turbo'.
        coords : array-like of shape (N, 2), optional
            Optional array of peak coordinates to overlay as scatter points.
            Each row should be `[y, x]`. When provided, points are plotted at
            `x = coords[:, 1]` and `y = coords[:, 0]` on top of the image.
        y, x : scalar or array-like, optional
            Alternative pixel coordinates for scatter points. Supply both,
            with the same number of values. Do not combine with ``coords``.
        overlay_mask : ndarray of bool or None, optional
            A detector region to tint over the diffraction pattern. Must have
            the same shape as the image.
        overlay_color : matplotlib color, optional
            Color used for ``overlay_mask``.
        overlay_alpha : float, optional
            Opacity of ``overlay_mask`` between 0 and 1.
        axis_units : {'auto', 'pixels', 'calibrated'}, optional
            Unit system used for the displayed axes. ``'auto'`` uses stored
            reciprocal-space calibration when available and otherwise falls
            back to pixels. For polar data, calibrated display uses ``kr`` in
            the source reciprocal units and ``ktheta`` in degrees.
            EWPC data uses cepstral ``cy/cx`` pixel axes and the recorded FFT
            zero, not diffraction units or the geometric image midpoint.
        mode : {'cartesian', 'polar'}, optional
            ``'cartesian'`` preserves the current rectangular display,
            including an angle-versus-radius view for stored polar data.
            ``'polar'`` displays a circular radius/angle projection.
        center : (Ky, Kx), 'midpoint' or None, optional
            For the circular preview of Cartesian diffraction data, center the
            image, mask and scatter overlay on an absolute pixel pair. Defaults
            to the current beam center or, if unavailable, the image midpoint.
            Stored polar and cepstral data already have a defined origin.
        grid : bool, optional
            Draw coordinate grid lines. The grid also appears with ``axes=False``.
        grid_ticks : int or (int, int), optional
            Number of Cartesian/rectangular grid ticks, ``(y, x)``, including
            endpoints. A scalar applies to both axes. Defaults to 6 when
            ``grid=True``. Not used in circular polar mode.
        radial_ticks, angular_ticks : int or None, optional
            Number of radial rings and angular spokes in circular polar mode.
            Defaults to 5 and 12 when ``grid=True``. Not used in Cartesian mode.
        grid_color : matplotlib color, optional
            Grid-line color; defaults to white.
        grid_alpha : float, optional
            Grid-line opacity between 0 and 1.
        scale_bar : positive float or None, optional
            Scale-bar length in the displayed horizontal units for rectangular
            mode, or radial units for circular polar mode. Thus a rectangular
            view of stored polar data uses degrees. If None, no bar is drawn.
        scale_bar_position : {'left', 'center', 'right'} or None, optional
            Horizontal placement. Defaults to left for rectangular mode and
            center for circular polar mode.
        scale_bar_color : matplotlib color, optional
            Scale-bar and label color; defaults to white.
        scale_bar_label : bool, optional
            If False, omit the numeric length and unit text.
        **scatter_kwargs :
            Additional keyword arguments forwarded to `plt.scatter(...)` for
            the overlay points (e.g., `c='r'`, `s=20`, `marker='x'`, etc.).
    
        Notes
        -----
        - The method assumes `self.array` is a 2D diffraction pattern.
        - For `logScale=True`, non-positive values in `self.array` will produce
          `-inf` or `nan` in the log; it is recommended to use background-
          subtracted and strictly positive data when using log scaling.
        """
        return _show_reciprocal_space(
            self,
            power=power,
            title=title,
            logScale=logScale,
            axes=axes,
            vmin=vmin,
            vmax=vmax,
            figsize=figsize,
            aspect=aspect,
            cmap=cmap,
            coords=coords,
            axis_units=axis_units,
            y=y,
            x=x,
            overlay_mask=overlay_mask,
            overlay_color=overlay_color,
            overlay_alpha=overlay_alpha,
            mode=mode,
            grid=grid,
            grid_ticks=grid_ticks,
            radial_ticks=radial_ticks,
            angular_ticks=angular_ticks,
            grid_color=grid_color,
            grid_alpha=grid_alpha,
            scale_bar=scale_bar,
            scale_bar_position=scale_bar_position,
            scale_bar_color=scale_bar_color,
            scale_bar_label=scale_bar_label,
            center=center,
            **scatter_kwargs,
        )
    
    def block_direct_beam(self, radius=None, center=None, beam_units='auto',
                          fill_value=1, return_mask=False):
        """
        Block the central/direct beam in this diffraction pattern.

        The selected circular beam region is replaced with ``fill_value``.
        Explicit ``radius`` and ``center`` values take precedence over stored
        ``center_beam_metadata`` from alignment. If ``radius`` is omitted, the
        method uses metadata and raises a helpful error if no stored direct-
        beam radius is available.

        Parameters
        ----------
        radius : float or None, optional
            Direct-beam radius. Interpreted according to ``beam_units`` when
            provided explicitly.
        center : (Ky, Kx), 'midpoint' or None, optional
            Beam center or ``'midpoint'``. Pixel centers are array
            coordinates. Calibrated centers are reciprocal coordinates
            relative to the diffraction origin, with positive ``ky`` upward
            and positive ``kx`` to the right.
        beam_units : {'auto', 'pixels', 'calibrated'}, optional
            Unit system for explicit ``radius`` and ``center``. ``'auto'``
            uses this object's calibration when available and otherwise falls
            back to pixels.
        fill_value : scalar, optional
            Value assigned to blocked direct-beam pixels. Defaults to 1.
        return_mask : bool, optional
            If True, return ``(blocked_pattern, beam_mask)`` where
            ``beam_mask`` is True for blocked pixels.

        Returns
        -------
        ReciprocalSpace or tuple
            New diffraction-pattern object with the direct beam blocked,
            optionally followed by the 2D beam mask.

        Notes
        -----
        ``block_direct_beam`` is the preferred name. ``remove_center_beam`` is
        kept as an alias for older notebook wording.
        """
        if self.array.ndim != 2:
            raise ValueError(
                "ReciprocalSpace.block_direct_beam requires a single 2D "
                "diffraction pattern."
            )
        if self.is_polar or self.is_cepstral:
            raise ValueError(
                "block_direct_beam currently expects Cartesian reciprocal "
                "axes. Apply it before converting to polar coordinates, or "
                "use an explicit polar mask."
            )
        if not np.isscalar(fill_value):
            raise ValueError("fill_value must be a scalar.")

        ky, kx = self.shape
        center_px, radius_px, resolved_metadata = _resolve_center_beam_parameters(
            (ky, kx),
            metadata=self.center_beam_metadata,
            radius=radius,
            center=center,
            units=self.units,
            conv_factor=self.conv_factor,
            beam_units=beam_units,
        )
        beam_mask = make_mask(center_px, radius_px, mask_dim=(ky, kx))
        if not np.any(beam_mask):
            raise ValueError(
                "The resolved direct-beam mask selects no pixels. Check "
                "radius, center, and beam_units."
            )

        output_dtype = _fill_dtype(self.array.dtype, fill_value)
        blocked = self.array.astype(output_dtype, copy=True)
        blocked[beam_mask] = fill_value

        result = self._spawn(blocked)
        resolved_metadata.update({
            'source': 'block_direct_beam',
            'fill_value': fill_value,
            'previous_metadata': deepcopy(self.center_beam_metadata),
        })
        result.center_beam_metadata = resolved_metadata

        if return_mask:
            return result, beam_mask
        return result

    remove_center_beam = block_direct_beam
    
    def crop(self, kylim=None, kxlim=None, kshape=None):
        """
        Crop a diffraction pattern (ReciprocalSpace object) with optional
        subpixel precision and enforced resizing.
    
        Parameters
        ----------
        kylim : int, float, or tuple, optional
            Vertical half-open limits in pixel units. Floating-point bounds
            retain their actual subpixel offsets. A scalar selects a
            one-pixel-wide window starting at that coordinate.
        kxlim : int, float, or tuple, optional
            Horizontal half-open limits in pixel units, with the same
            coordinate convention as ``kylim``.
        kshape : tuple of (int, int), optional
            Output shape (A, B) for resizing the cropped pattern.
            Defaults to the rounded requested extent on each axis, with a
            minimum of one pixel. Output pixel j samples
            ``start + (j + 0.5) * (stop - start) / output_size - 0.5``.
            A four-pixel window (1.2, 5.2) therefore samples
            1.2, 2.2, 3.2, 4.2. Downsampling is anti-aliased.
            Interpolating integer data returns floating-point output. A crop
            that needs no interpolation retains the original dtype.
            Polar crops update their sampled radii/angles and support. Partial
            angular sectors cannot be periodically rotated as full circles.
    
        Returns
        -------
        ReciprocalSpace
            New object containing the cropped (and optionally resized) diffraction pattern.
        """
    
        # --- Parse reciprocal-space limits ---
        ky, kx = self.shape
        kylim_range = _parse_reciprocal_crop_limits(
            kylim, ky, name='kylim', allow_fractional_index=True,
        )
        kxlim_range = _parse_reciprocal_crop_limits(
            kxlim, kx, name='kxlim', axis=1, allow_fractional_index=True,
        )
    
        kshape = _reciprocal_crop_shape(kylim_range, kxlim_range, kshape)
    
        cropped = _resample_reciprocal_crop(
            self.array, kylim_range, kxlim_range, kshape,
        )
        geometry = _transform_geometry(
            {'reciprocal_units': self.units, 'reciprocal_conv_factor': self.conv_factor,
             'polar_metadata': self.polar_metadata, 'cepstral_metadata': self.cepstral_metadata,
             'center_beam_metadata': self.center_beam_metadata},
            self.shape, cropped.shape, 'crop',
            reciprocal_bounds=(kylim_range, kxlim_range),
        )
        return self._spawn(
            cropped, units=geometry['reciprocal_units'],
            conv_factor=geometry['reciprocal_conv_factor'],
            center_beam_metadata=geometry['center_beam_metadata'],
            polar_metadata=geometry['polar_metadata'],
            cepstral_metadata=geometry['cepstral_metadata'],
        )
    
    def get_spotCenter(self, ky, kx, r, method='CoM', plotSpot=False,):
        """
        Refine a diffraction-spot center inside a local circular window.

        Missing pixels near detector edges are treated as zero, as with a
        zero-padded diffraction pattern, without padding the whole image.
        """
        if self.array.ndim != 2 or self.is_polar:
            raise ValueError("get_spotCenter requires a 2D Cartesian pattern.")
        radius = _peak_radii(r, 1)[0]
        return _spot_center_from_array(
            self.array, ky, kx, radius, method=method, plotSpot=plotSpot
        )
    
    def get_centers(self, r, ref_coords, show=False, method='CoM', *, return_details=False,
                    iterations=1, max_shift=None, min_snr=None, noise_sigma=None, template=None,
                    min_fit_score=None, min_support=None, overlap='independent', max_group_size=4,
                    disk_radius=None):
        """Refine one Cartesian diffraction pattern in ``(Ky, Kx)`` pixels.

        See :meth:`HyperData.get_centers` for radii, methods, background,
        iterations, shift and SNR limits, template conventions,
        ``method='disk_edge'`` with optional ``disk_radius`` in pixels and
        ``overlap='joint'`` fitting of supplied neighbors. With
        ``return_details=True`` return a :class:`PeakMeasurements` table
        without scan axes. ``show=True`` displays the refined spots.
        """
        if self.array.ndim != 2 or self.is_polar:
            raise ValueError("get_centers requires a 2D Cartesian pattern.")
        return _refine_centers(
            self.array, r, ref_coords, method, show=show, return_details=return_details,
            iterations=iterations, max_shift=max_shift, min_snr=min_snr,
            noise_sigma=noise_sigma, template=template, min_fit_score=min_fit_score,
            min_support=min_support, overlap=overlap, max_group_size=max_group_size,
            disk_radius=disk_radius,
        )

    #TODO: enable functionality for 4-fold symmetry as well
    #TODO: automatically find the number of peaks on each order by looking at the 
    #      distance from center beam (frequency)
    def masked_DPs(self, mask_radius, centers=None, ref_coords=None, order=None, title=None, 
                   return_mask=False, plot=True, method='CoM'):
        """ 
        Generate masked diffraction plots for each order.
        Order = 1,2,3,4; Last option plots all.
        """
        
        if centers is None and ref_coords is None:
            raise ValueError("Either 'centers' is None or 'ref_coords' is None but not both.")
        
        A,B = self.shape
        compound_mask = np.zeros((A, B))
        
        if centers is None:
            centers = self.get_centers(r=mask_radius, ref_coords=ref_coords, method=method)
    
        for mask_center in centers:
                    
            mask_spot = make_mask(mask_center, mask_radius, mask_dim=(A,B))
            compound_mask = compound_mask + mask_spot     
        
        # Apply compound mask
        masked_data = self.array*compound_mask
        
        if plot: 
            
            plt.figure(figsize=(10, 10))
            base_cmap = plt.cm.turbo
        
            # Create a new colormap from the existing colormap
            # np.concatenate combines the arrays. The first array is just [1, 1, 1, 1] which corresponds to white in RGBA.
            # We take the colormap 'turbo', convert it to an array, and exclude the first color to make room for white.
            custom_cmap = ListedColormap(np.concatenate(([np.array([1, 1, 1, 1])], 
                                                         base_cmap(np.linspace(0, 1, 2**12))[1:]), axis=0))
        
            # Plotting 
            im1 = plt.imshow(masked_data, cmap=custom_cmap)
            ax = plt.gca()
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            
            # Title settings based on 'spots_order'
            if title:
                assert type(title) == str, "The title of the plot must be a string."
                ax.set_title(title, fontsize=18)
            else:
                ax.set_title('Masked Diffraction Pattern', fontsize=18)
            
            # Colorbar settings
            cb = plt.colorbar(im1, cax=cax)
            cb.ax.tick_params(labelsize=15)
            plt.title("Intensity", fontsize=14, pad=20)  # Adjusted to avoid overlapping with the main title
        
            plt.show()
        
        if return_mask:
            return compound_mask
        
    def get_intensities(self,
                        r,
                        centers=None,  
                        ref_coords=None, 
                        method='CoM',
                        compute_resBg=False,
                        residual_frac=0.9,
                        *, _array=None,
                        **resBg_kwargs):
        """
        Integrate Bragg intensities in circular windows around peak centers.

        ``r`` may be one radius or one radius per peak. Windows are clipped
        to the detector boundaries; no pixels wrap around an image edge. When
        subtracting residual background, the correction uses the number of
        pixels actually included in each integration window.
        The private _array fast path requires supplied centers and does not
        support residual-background inference; it never changes this object's
        array, calibration or detector state.
        """
    
        if self.is_polar or self.array.ndim != 2:
            raise ValueError("get_intensities requires a 2D Cartesian pattern.")
        if isinstance(centers, PeakMeasurements):
            centers = centers._checked_centers((), self.shape)
        array = self.array if _array is None else np.asarray(_array)
        if _array is not None:
            if array.shape != self.shape or array.ndim != 2 or array.dtype.kind not in 'biuf':
                raise ValueError('_array must be a real-valued pattern matching the detector shape.')
            if centers is None or compute_resBg:
                raise ValueError('_array requires explicit centers and compute_resBg=False.')
        if centers is None:
            centers = self.get_centers(r, ref_coords=ref_coords, method=method)
    
        if compute_resBg:
            ints, pixel_counts = _peak_intensities_from_array(
                array, r, centers, return_pixel_counts=True
            )
            res_bg = self.get_residualBg(centers=centers, **resBg_kwargs)
            correction = np.zeros_like(ints)
            np.multiply(
                res_bg, pixel_counts, out=correction, where=pixel_counts > 0
            )
            ints -= correction * residual_frac
        else:
            ints = _peak_intensities_from_array(array, r, centers)
                
        return ints
    
    
    def get_residualBg(self, centers, r_spots, bg_method='rings', t_ring=None, show=False, **kwargs):
        """
        Calculate the residual background value around Bragg peaks.
    
        The function supports three methods to calculate the background:
        
        - The 'rings' method masks the immediate annular region around each Bragg peak 
          at the positions in 'centers' and returns the mean background value 
          surrounding each Bragg peak.
        - The 'rings_mean' method creates a ring around each Bragg peak and returns 
          the average background value per pixel for all the rings combined.
        - The 'grimms_ring' method creates a large annular mask that ideally passes 
          through the Bragg peaks located at 'centers'. It hollows out the circular 
          regions enclosing the Bragg peaks, so only the space between the peaks is 
          masked. This method assumes that the Bragg peaks at positions 'centers' fall 
          within a common annular region.
    
        Parameters
        ----------
        centers : array-like
            An array of shape (N, 2) containing the (ky, kx) positions of the Bragg peaks.
        r_spots : float or tuple of floats
            Radius of the spots to mask. If a tuple (inner_radius, outer_radius) 
            is provided, an annular mask is created.
        bg_method : str, optional
            Method to use for calculating the background. Options are 'rings', 
            'rings_mean', and 'grimms_ring'. Default is 'rings'.
        t_ring : float, optional
            Thickness of the ring for the 'grimms_ring' method. If not specified, 
            it is set to 1.5 times the radius of the spots.
        show : bool, optional
            If True, display the masked data. Default is False.
        **kwargs : dict
            Additional keyword arguments to pass to the display function if `show` is True.
    
        Returns
        -------
        res_bgs : np.ndarray
            The mean background value surrounding each Bragg peak (for 'rings' 
            method) or the average background value per pixel (for 'rings_mean' 
            and 'grimms_ring' methods).
        """
        
        if self.is_polar or self.array.ndim != 2:
            raise ValueError("get_residualBg requires a 2D Cartesian pattern.")
        if isinstance(centers, PeakMeasurements):
            centers = centers._checked_centers((), self.shape)
        if bg_method not in ('rings', 'rings_mean', 'grimms_ring'):
            raise ValueError("bg_method must be 'rings', 'rings_mean', or 'grimms_ring'.")
        centers = _peak_pixels(centers)
        valid = np.isfinite(centers).all(axis=1)
        if bg_method in ('rings', 'rings_mean'):
            if (not isinstance(r_spots, tuple) or len(r_spots) != 2
                    or not np.isfinite(r_spots).all() or not 0 <= r_spots[0] < r_spots[1]):
                raise ValueError("r_spots must be an (inner, outer) tuple with 0 <= inner < outer.")
        A, B = self.shape
        if bg_method == 'rings':
            res_bgs = np.full(len(centers), np.nan)
            dp_mask = np.zeros_like(self.array, dtype=bool) if show else None
            for c_idx in np.flatnonzero(valid):
                cy, cx = centers[c_idx]
                extent = r_spots[1]
                y0 = max(0, int(np.floor(cy - extent)))
                y1 = min(A, int(np.ceil(cy + extent)) + 1)
                x0 = max(0, int(np.floor(cx - extent)))
                x1 = min(B, int(np.ceil(cx + extent)) + 1)
                if y0 >= y1 or x0 >= x1:
                    res_bgs[c_idx] = np.nan
                    continue
                local_mask = make_mask(
                    (cy - y0, cx - x0), r_spots,
                    mask_dim=(y1 - y0, x1 - x0),
                )
                values = self.array[y0:y1, x0:x1][local_mask]
                res_bgs[c_idx] = values.mean() if values.size else np.nan
                if show:
                    dp_mask[y0:y1, x0:x1] |= local_mask
            if show:
                self._spawn(self.array * dp_mask).show(**kwargs)
            return res_bgs
     
        if not np.any(valid):
            return np.nan
        centers = centers[valid]
        if bg_method == 'rings_mean':
            bool_mask = make_mask(centers, r_spots, mask_dim=self.shape)
        else:
            dp_center = self._peak_search_center(None)
            if isinstance(r_spots, tuple):
                raise ValueError("grimms_ring requires spot radii, not an (inner, outer) tuple.")
            r_mean = _peak_radii(r_spots, len(valid))[valid].mean()
            if t_ring is None:
                t_ring = 1.5*r_mean
            elif not isinstance(t_ring, (int, float)):
                raise ValueError("'t_ring' must be an integer or float.")
            elif t_ring > 3*r_mean or t_ring < 1.5:
                raise ValueError("""The input parameter t_ring must be within the 
                                    range [1.5, 3*r_spots]""")
            
            # We automatically define the mean radius of the ring based on Bragg peak positions
            distances = np.sqrt((centers[:, 0] - dp_center[0]) ** 2 + (centers[:, 1] - dp_center[1]) ** 2)
            r_ring = np.mean(distances)
            
            # We combine the masks enclosing the Bragg peaks and the annular region covering them
            spots_mask = make_mask(centers, r_mean, mask_dim=(A,B), invert=True)
            annular_mask = make_mask(
                dp_center, (max(0, r_ring - t_ring / 2), r_ring + t_ring / 2),
                mask_dim=self.shape,
            )
            bool_mask = np.logical_and(spots_mask, annular_mask)

        if show:
            self._spawn(self.array * bool_mask).show(**kwargs)
        if not bool_mask.any():
            return np.nan
        return np.mean(self.array, where=bool_mask, dtype=np.float64)
    
    @staticmethod
    @lru_cache(maxsize=32)
    def _peak_template(radius, trench_width, kernel_amp, trench_amp):
        """Build a zero-sum disk/trench template for background-neutral matching."""
        size = 2 * int(np.ceil(radius + trench_width)) + 1
        yy, xx = np.indices((size, size))
        distance = np.hypot(yy - size // 2, xx - size // 2)
        disk = distance <= radius
        trench = (distance > radius) & (distance <= radius + trench_width)
        if not np.any(trench):
            raise ValueError(
                "trench_width is too small to cover any pixels at this radius."
            )

        kernel = np.zeros((size, size), dtype=float)
        kernel[disk] = kernel_amp
        kernel[trench] = trench_amp
        support = disk | trench
        kernel[support] -= np.mean(kernel[support])
        kernel.flags.writeable = False
        return kernel

    @staticmethod
    @lru_cache(maxsize=64)
    def _peak_search_geometry(shape, center, r_range, halo):
        """Cache an annular search mask and a kernel-padded correlation ROI."""
        height, width = shape
        cy, cx = center
        if r_range is None:
            y0, y1, x0, x1 = 0, height, 0, width
            valid = np.ones(shape, dtype=bool)
        else:
            r_min, r_max = r_range
            # The halo ensures correlation at every valid center sees exactly
            # the same input pixels as full-image convolution.
            y0 = max(0, int(np.ceil(cy - r_max)) - halo)
            y1 = min(height, int(np.floor(cy + r_max)) + halo + 1)
            x0 = max(0, int(np.ceil(cx - r_max)) - halo)
            x1 = min(width, int(np.floor(cx + r_max)) + halo + 1)
            if y0 >= y1 or x0 >= x1:
                raise ValueError("r_range selects no diffraction-pattern pixels.")
            yy, xx = np.ogrid[y0:y1, x0:x1]
            distance = np.hypot(yy - cy, xx - cx)
            valid = (distance >= r_min) & (distance <= r_max)
            if not np.any(valid):
                raise ValueError("r_range selects no diffraction-pattern pixels.")
        valid.flags.writeable = False
        return (y0, y1, x0, x1), valid

    def _peak_search_center(self, center):
        """Resolve a pixel center from an explicit value or current beam metadata."""
        return _beam_center_pixels(
            self.shape, self.center_beam_metadata, self.conv_factor, center=center,
        )[0]

    def get_peaks(self,
                  radius: float,
                  min_distance: int,
                  trench_width: float = 1.0,
                  kernel_amp: float = 1.0,
                  trench_amp: float = -0.5,
                  threshold_abs: float = 1.0,
                  threshold_rel: float = None,
                  r_range: tuple = None,
                  n_fold: int | None = None,
                  sym_mode: str = "none",
                  sym_tolerance_px: float = 2.0,
                  center_tolerance_px: float = 2.0,
                  orbit_min_fraction: float = 0.5,
                  reorder: bool = False,
                  center=None,
                  return_details: bool = False,
                  *, _array=None) -> np.ndarray | PeakDetectionResult:
        """
        Detect peaks in a 2D diffraction pattern via template matching with a
        disk and a negative "trench" kernel, optionally restricted to an
        annular region [r_min, r_max] (to exclude, for example, the central
        beam and far-away, low-signal peaks).
    
        Optionally, enforce n-fold rotational symmetry about the search center
        over the full Bragg peak array (recommended for centrosymmetric
        diffraction patterns with approximate n-fold symmetry).
    
        Notes
        -----
        - It is recommended to use background-subtracted data and to have all
          diffraction patterns center-beam aligned.
        - When using n_fold symmetry, it is generally recommended to have a
          reasonably clean peak detection (thresholds, min_distance) so that
          orbits can be reliably inferred.
        - The template is mean-centered on its disk and trench. Non-finite
          pixels are replaced by the finite-image median for the FFT, and
          candidate centers whose template touches them are excluded.
          A pattern with no finite pixels raises ``ValueError``.
    
        Parameters
        ----------
        radius : float
            Radius of the positive disk (in pixels).
        trench_width : float, optional
            Width of the negative surround ring (in pixels).
        kernel_amp : float, optional
            Disk weight before the template is mean-centered.
        trench_amp : float, optional
            Trench weight before mean-centering. Must be less than
            ``kernel_amp``.
        threshold_abs : float, optional
            Absolute correlation threshold for peak detection.
        threshold_rel : float, optional
            Relative threshold in [0, 1], as a fraction of the maximum valid
            correlation. If both thresholds are supplied, the stricter one
            applies. With ``r_range``, the maximum is measured in the annulus.
        min_distance : int, optional
            Minimum number of pixels separating peaks (for suppression).
        r_range : tuple (r_min, r_max), optional
            If provided, only search for peaks whose radial distance from the
            search center lies within [r_min, r_max] (in pixels).
        center : (ky, kx) or None, optional
            Search center in pixels for the radial range and symmetry. Uses
            ``center_beam_metadata['center_px']`` when available, otherwise
            the geometric midpoint. Explicit input takes precedence.
        n_fold : int or None, optional
            Order of rotational symmetry to enforce (e.g., 4 for 4-fold, 6 for
            6-fold). If None or < 2, no symmetry enforcement is applied.
        sym_mode : {"none", "repair", "prune", "both"}, optional
            How to enforce ``n_fold`` symmetry. ``none`` leaves detected peaks
            unchanged; ``repair`` adds missing peaks in sufficiently complete
            orbits; ``prune`` keeps only sufficiently complete orbits; and
            ``both`` prunes incomplete orbits and repairs retained ones.
        sym_tolerance_px : float, optional
            Maximum Euclidean distance (in pixels) between a detected peak and
            its ideal symmetric position for them to be considered the same.
            Repaired peaks closer than this to a measured or previously
            repaired peak are not added.
        center_tolerance_px : float, optional
            Radial tolerance (in pixels) used to classify peaks as belonging
            to the central beam region, which is excluded from symmetry
            grouping and passed through unchanged (after de-duplication).
        orbit_min_fraction : float, optional
            Minimum fraction of the n_fold orbit that must be present in the
            detected peaks for that orbit to be considered "real". Orbits
            below this fraction are treated as noise and ignored in "prune"
            and "both" modes (and will not be repaired in "repair" mode).
        return_details : bool, optional
            Return a :class:`PeakDetectionResult` containing correlation
            scores and measured/synthetic labels instead of coordinates alone.

        Returns
        -------
        coords : (M, 2) np.ndarray
            Array of (y, x) coordinates of detected peaks (possibly augmented
            and/or pruned by symmetry enforcement). If ``return_details`` is
            True, return a :class:`PeakDetectionResult` instead.
    
        by Adan J. Mireles
        Applied Physics Graduate Program, Rice University
    
        July 2025
        """

        if self.is_polar:
            raise ValueError(
                "get_peaks requires a Cartesian diffraction pattern; "
                "convert polar data to Cartesian coordinates first."
            )
        dp = np.asarray(self.array if _array is None else _array)
        if dp.ndim != 2 or dp.dtype.kind not in 'biuf' or np.iscomplexobj(dp):
            raise TypeError("get_peaks requires a real-valued 2D numeric pattern.")
        if dp.shape != self.shape:
            raise ValueError("Peak detector pattern shape differs from its search geometry.")
        parameters = _validate_peak_options(
            radius, min_distance, trench_width, kernel_amp, trench_amp,
            threshold_abs, threshold_rel, r_range, n_fold, sym_mode,
            sym_tolerance_px, center_tolerance_px, orbit_min_fraction,
            reorder, return_details,
        )
        radius = parameters['radius']
        min_distance = parameters['min_distance']
        trench_width = parameters['trench_width']
        kernel_amp, trench_amp = parameters['kernel_amp'], parameters['trench_amp']
        threshold_abs, threshold_rel = parameters['threshold_abs'], parameters['threshold_rel']
        r_range, n_fold = parameters['r_range'], parameters['n_fold']
        sym_tolerance_px = parameters['sym_tolerance_px']
        center_tolerance_px = parameters['center_tolerance_px']
        orbit_min_fraction = parameters['orbit_min_fraction']
        if r_range is not None:
            r_min, r_max = r_range
        Cy, Cx = self._peak_search_center(center)

        def _enforce_nfold_symmetry(coords, is_valid):
            """Select disjoint measured orbits, then fill only valid missing slots."""
            radii = np.hypot(coords[:, 0] - Cy, coords[:, 1] - Cx)
            center_mask = radii <= center_tolerance_px
            ring_global = np.flatnonzero(~center_mask)
            ring = coords[ring_global].astype(float)
            ring_radii = radii[ring_global]
            orbit_ids = np.full(len(coords), -1, dtype=int)
            if not len(ring):
                return coords, np.zeros(len(coords), dtype=bool), orbit_ids

            angles = np.arange(n_fold) * (2.0 * np.pi / n_fold)
            cosines, sines = np.cos(angles), np.sin(angles)
            tolerance2 = sym_tolerance_px ** 2
            candidates = []
            for seed, (y, x) in enumerate(ring):
                dy, dx = y - Cy, x - Cx
                expected = np.column_stack((
                    Cy + cosines * dy - sines * dx,
                    Cx + sines * dy + cosines * dx,
                ))
                # Match each orbit slot to a distinct measured peak. Dummy
                # columns let the assignment represent genuinely missing slots.
                nearby = np.flatnonzero(
                    np.abs(ring_radii - ring_radii[seed]) <= sym_tolerance_px
                )
                nearby = nearby[nearby != seed]
                observed = {seed}
                missing = []
                residual = 0.0
                if n_fold > 1:
                    distances2 = np.sum(
                        (expected[1:, None, :] - ring[nearby][None, :, :]) ** 2,
                        axis=2,
                    )
                    dummy_cost = tolerance2 + 1.0
                    costs = np.full((n_fold - 1, len(nearby) + n_fold - 1), dummy_cost)
                    costs[:, :len(nearby)] = np.where(
                        distances2 <= tolerance2, distances2, dummy_cost + 1.0,
                    )
                    rows, columns = linear_sum_assignment(costs)
                    for row, column in zip(rows, columns):
                        if column < len(nearby) and distances2[row, column] <= tolerance2:
                            observed.add(int(nearby[column]))
                            residual += float(distances2[row, column])
                        else:
                            missing.append(expected[row + 1])
                if len(observed) / n_fold >= orbit_min_fraction:
                    candidates.append((
                        -len(observed), residual, seed, observed, missing,
                    ))

            used = set()
            synthetic = []
            synthetic_ids = []
            orbit_number = 0
            for _, _, _, observed, missing in sorted(candidates, key=lambda c: c[:3]):
                if not used.isdisjoint(observed):
                    continue
                used.update(observed)
                orbit_ids[ring_global[list(observed)]] = orbit_number
                if sym_mode in ('repair', 'both'):
                    for position in missing:
                        pixel = np.rint(position).astype(int)
                        if not is_valid(pixel[0], pixel[1]):
                            continue
                        if np.any(np.sum((coords - pixel) ** 2, axis=1) <= tolerance2):
                            continue
                        if synthetic and np.any(
                            np.sum((np.asarray(synthetic) - pixel) ** 2, axis=1)
                            <= tolerance2
                        ):
                            continue
                        synthetic.append(pixel)
                        synthetic_ids.append(orbit_number)
                orbit_number += 1

            if sym_mode == 'repair':
                keep = np.ones(len(coords), dtype=bool)
            else:
                keep = center_mask | (orbit_ids >= 0)
            kept = coords[keep]
            kept_ids = orbit_ids[keep]
            if synthetic:
                kept = np.vstack((kept, np.asarray(synthetic, dtype=int)))
                kept_ids = np.concatenate((kept_ids, synthetic_ids))
            synthetic_mask = np.r_[
                np.zeros(np.count_nonzero(keep), dtype=bool),
                np.ones(len(synthetic), dtype=bool),
            ]
            return kept, synthetic_mask, kept_ids
        
        def _reorder_peaks(coords: np.ndarray,
                           Cy: float,
                           Cx: float,
                           n_fold: int,
                           center_tolerance_px: float,
                           sym_tolerance_px: float) -> np.ndarray:
            """
            Reorder peaks in shells (orbits) of size n_fold.
        
            Strategy
            --------
            - Separate central peaks (within center_tolerance_px) from the rest.
            - On off-center peaks:
                * Work in polar coordinates (radius, angle).
                * For each unused seed peak (starting from smallest radius), build an
                  n_fold rotational orbit by rotating its position by k * (2π / n_fold)
                  around the center and matching the nearest unused peaks within a
                  distance sym_tolerance_px.
                * If a full orbit of size n_fold is found, commit that orbit as one
                  "shell" and mark its peaks as used.
            - After all possible orbits are built:
                * Sort shells by increasing mean radius.
                * Within each shell, sort by increasing angle in [0, 2π).
                * Append any remaining unassigned peaks at the end, sorted by radius.
        
            Coordinates are returned in cartesian form (y, x) with their original
            floating-point values preserved (no rounding to int).
            """
            if coords.size == 0:
                return coords
        
            coords_f = np.asarray(coords, float)
            ys = coords_f[:, 0]
            xs = coords_f[:, 1]
        
            dy = ys - Cy
            dx = xs - Cx
            radii = np.hypot(dx, dy)
        
            # Separate central peaks
            center_mask = radii <= center_tolerance_px
            center_coords = coords_f[center_mask]
            ring_coords = coords_f[~center_mask]
        
            # Optionally sort central peaks by radius (they should all be ~0)
            if center_coords.size > 0:
                cy = center_coords[:, 0]
                cx = center_coords[:, 1]
                cr = np.hypot(cx - Cx, cy - Cy)
                center_order = np.argsort(cr)
                center_coords = center_coords[center_order]
        
            # If no off-center peaks, just return central peaks (floats)
            if ring_coords.size == 0:
                return center_coords
        
            # Polar coordinates for off-center peaks
            ys_r = ring_coords[:, 0]
            xs_r = ring_coords[:, 1]
            dy_r = ys_r - Cy
            dx_r = xs_r - Cx
            radii_r = np.hypot(dx_r, dy_r)
            angles_r = np.arctan2(dy_r, dx_r)
            angles_r = np.mod(angles_r, 2.0 * np.pi)  # map to [0, 2π)
        
            Nr = len(ring_coords)
            used = np.zeros(Nr, dtype=bool)
            tried = np.zeros(Nr, dtype=bool)
        
            # Seed order: increasing radius
            seed_order = np.argsort(radii_r)
        
            theta = 2.0 * np.pi / float(n_fold)
            tol2 = sym_tolerance_px ** 2
        
            def rotate_point(y, x, k):
                """Rotate (y, x) by k * theta about (Cy, Cx)."""
                dy_ = y - Cy
                dx_ = x - Cx
                ang = k * theta
                ca = np.cos(ang)
                sa = np.sin(ang)
                dy_r_ = ca * dy_ - sa * dx_
                dx_r_ = sa * dy_ + ca * dx_
                return Cy + dy_r_, Cx + dx_r_
        
            groups_idx = []
        
            # Build rotational orbits
            for i in seed_order:
                if used[i] or tried[i]:
                    continue
        
                tried[i] = True
                y0 = ring_coords[i, 0]
                x0 = ring_coords[i, 1]
        
                local_indices = []
                local_used = set()
        
                for k in range(n_fold):
                    yk, xk = rotate_point(y0, x0, k)
        
                    best_j = None
                    best_d2 = tol2
        
                    # Find nearest unused peak to the expected rotated position
                    for j in range(Nr):
                        if used[j] or (j in local_used):
                            continue
                        dy_ = ring_coords[j, 0] - yk
                        dx_ = ring_coords[j, 1] - xk
                        d2 = dy_ * dy_ + dx_ * dx_
                        if d2 <= best_d2:
                            best_d2 = d2
                            best_j = j
        
                    if best_j is None:
                        # This seed cannot form a complete n_fold orbit under tolerance
                        local_indices = []
                        break
        
                    local_indices.append(best_j)
                    local_used.add(best_j)
        
                # Commit only full orbits
                if len(local_indices) == n_fold:
                    for j in local_indices:
                        used[j] = True
                    groups_idx.append(local_indices)
        
            # Sort groups (orbits) by mean radius
            group_radii = [np.mean(radii_r[idxs]) for idxs in groups_idx]
            group_order = np.argsort(group_radii)
        
            ordered_ring_list = []
        
            for g in group_order:
                idxs = np.array(groups_idx[g], dtype=int)
                # Sort within group by angle
                ang_g = angles_r[idxs]
                order_g = np.argsort(ang_g)
                ordered_ring_list.append(ring_coords[idxs[order_g]])
        
            if ordered_ring_list:
                ordered_ring = np.vstack(ordered_ring_list)
            else:
                ordered_ring = ring_coords[:0]
        
            # Append any remaining unused peaks (no complete orbit) at the end
            unused_idx = np.where(~used)[0]
            if unused_idx.size > 0:
                # Sort leftover by radius before appending
                order_unused = np.argsort(radii_r[unused_idx])
                remainder = ring_coords[unused_idx[order_unused]]
                if ordered_ring.size > 0:
                    ordered_ring = np.vstack([ordered_ring, remainder])
                else:
                    ordered_ring = remainder
        
            # Combine central and ring peaks (all as float coordinates)
            if center_coords.size > 0:
                combined = np.vstack([center_coords, ordered_ring])
            else:
                combined = ordered_ring
        
            return combined

        
        # -------------------------------------------------------------------------
        # Template-matching peak detection
        # -------------------------------------------------------------------------
    
        kernel = self._peak_template(
            radius, trench_width, kernel_amp, trench_amp,
        )
        (y0, y1, x0, x1), base_valid = self._peak_search_geometry(
            tuple(dp.shape), (Cy, Cx),
            None if r_range is None else (r_min, r_max),
            kernel.shape[0] // 2,
        )
        dp_work = np.array(dp[y0:y1, x0:x1], dtype=float, copy=True)
        local_finite = np.isfinite(dp_work)
        if not np.any(local_finite):
            if not np.any(np.isfinite(dp)):
                raise ValueError("Diffraction pattern contains no finite values.")
            empty = np.empty((0, 2), dtype=int)
            if return_details:
                return PeakDetectionResult(
                    empty, np.empty(0), np.empty(0, dtype=bool),
                    np.empty(0, dtype=int),
                )
            return empty
        if (
            r_range is not None and np.all(local_finite)
            and y0 > 0 and y1 < dp.shape[0]
            and x0 > 0 and x1 < dp.shape[1]
        ):
            # The zero-sum kernel cancels a constant baseline at every valid
            # center when the padded ROI stays inside the detector.
            baseline = float(np.median(dp_work))
        else:
            finite = np.isfinite(dp)
            baseline = float(np.median(dp[finite]))
        dp_work[~local_finite] = baseline
        dp_work -= baseline
        corr = fftconvolve(dp_work, kernel[::-1, ::-1], mode='same')

        H, W = dp.shape
        valid_centers = base_valid.copy()

        if not np.all(local_finite):
            invalid_footprint = ndimage.binary_dilation(
                ~local_finite, structure=(kernel != 0), border_value=0,
            )
            valid_centers &= ~invalid_footprint
        if not np.any(valid_centers):
            empty = np.empty((0, 2), dtype=int)
            if return_details:
                return PeakDetectionResult(
                    empty, np.empty(0), np.empty(0, dtype=bool),
                    np.empty(0, dtype=int),
                )
            return empty

        if threshold_rel is not None:
            peak_response = float(np.max(corr[valid_centers]))
            if peak_response <= 0:
                empty = np.empty((0, 2), dtype=int)
                if return_details:
                    return PeakDetectionResult(
                        empty, np.empty(0), np.empty(0, dtype=bool),
                        np.empty(0, dtype=int),
                    )
                return empty
            relative_threshold = np.nextafter(
                threshold_rel * peak_response, -np.inf,
            )
            threshold_abs = (
                relative_threshold if threshold_abs is None
                else max(threshold_abs, relative_threshold)
            )

        if not np.all(valid_centers):
            corr = corr.copy()
            corr[~valid_centers] = -np.inf

        # Local maxima in correlation map
        coords = peak_local_max(
            corr,
            min_distance=min_distance,
            threshold_abs=threshold_abs,
            exclude_border=False,
        )
    
        if coords.size:
            coords = coords[valid_centers[coords[:, 0], coords[:, 1]]]
        score_lookup = {
            (int(y + y0), int(x + x0)): float(corr[y, x])
            for y, x in coords
        }
        coords = coords + np.array((y0, x0), dtype=int)
        synthetic_mask = np.zeros(len(coords), dtype=bool)
        orbit_ids = np.full(len(coords), -1, dtype=int)

        def is_valid(y, x):
            return (
                0 <= y < H and 0 <= x < W
                and y0 <= y < y1 and x0 <= x < x1
                and bool(valid_centers[y - y0, x - x0])
            )
    
        # Optional n-fold symmetry enforcement on the full peak array
        if (
            n_fold is not None
            and n_fold >= 2
            and coords.size > 0
            and sym_mode != "none"
        ):
            coords, synthetic_mask, orbit_ids = _enforce_nfold_symmetry(
                coords, is_valid,
            )
        
        # Optional reordering into shells of size n_fold
        if (reorder
            and n_fold is not None
            and n_fold >= 2
            and coords.size > 0
        ):
            details_by_coord = {
                tuple(map(int, point)): (is_synthetic, orbit)
                for point, is_synthetic, orbit in zip(
                    coords, synthetic_mask, orbit_ids,
                )
            }
            coords = _reorder_peaks(
                coords=coords,
                Cy=Cy,
                Cx=Cx,
                n_fold=n_fold,
                center_tolerance_px=center_tolerance_px,
                sym_tolerance_px=sym_tolerance_px
            )
            synthetic_mask = np.array([
                details_by_coord[tuple(map(int, point))][0]
                for point in coords
            ], dtype=bool)
            orbit_ids = np.array([
                details_by_coord[tuple(map(int, point))][1]
                for point in coords
            ], dtype=int)

        if coords.size:
            pixel_coords = np.rint(coords).astype(int)
            within_image = (
                (pixel_coords[:, 0] >= 0) & (pixel_coords[:, 0] < H)
                & (pixel_coords[:, 1] >= 0) & (pixel_coords[:, 1] < W)
            )
            coords = coords[within_image]
            synthetic_mask = synthetic_mask[within_image]
            orbit_ids = orbit_ids[within_image]
            pixel_coords = pixel_coords[within_image]
            valid = np.array([
                is_valid(y, x) for y, x in pixel_coords
            ], dtype=bool)
            coords = coords[valid]
            synthetic_mask = synthetic_mask[valid]
            orbit_ids = orbit_ids[valid]

        coords = np.rint(coords).astype(int).reshape(-1, 2)
        if not return_details:
            return coords
        scores = np.array([
            np.nan if synthetic else score_lookup[tuple(point)]
            for point, synthetic in zip(coords, synthetic_mask)
        ], dtype=float)
        return PeakDetectionResult(coords, scores, synthetic_mask, orbit_ids)

    def clip(self, a_min=1, a_max=None):
        """
        Clip diffraction-pattern intensities to a specified range.

        Values below ``a_min`` are set to ``a_min`` and values above
        ``a_max`` are set to ``a_max``. If either bound is ``None``, clipping
        on that side is skipped. The original object is not modified.

        Parameters
        ----------
        a_min : float or None, optional
            Lower clipping bound. Defaults to 1. Use ``None`` to disable lower
            clipping.
        a_max : float or None, optional
            Upper clipping bound. Defaults to None, meaning no upper clipping
            is applied.

        Returns
        -------
        ReciprocalSpace
            New diffraction-pattern object with clipped intensities and
            preserved calibration/metadata.
        """
        
        return self._spawn(clip_values(self.array, a_min, a_max))
    
    def inpaint_background(self, centers=None, radius=6, mask=None,
                           method='biharmonic', split_into_regions=False):
        """
        Estimate a local background by inpainting selected diffraction spots.

        Circular regions centered at ``centers`` with radius ``radius`` are
        treated as spots to remove. An explicit Boolean ``mask`` can also be
        provided, and is combined with any circular regions. The missing
        regions are filled by ``inpaint_background`` to produce a smooth
        background estimate. The original diffraction pattern is not modified.

        Parameters
        ----------
        centers : array-like or None, optional
            One ``(ky, kx)`` center or a sequence of centers identifying spots
            to inpaint. Required when ``mask`` is not provided.
        radius : float or array-like of floats, optional
            Radius, in pixels, around each center to inpaint. Defaults to 6.
        mask : ndarray of bool or None, optional
            Explicit inpainting mask with the same shape as this diffraction
            pattern. True-valued pixels are inpainted.
        method : {'biharmonic'}, optional
            Inpainting method. Currently only ``'biharmonic'`` is implemented.
        split_into_regions : bool, optional
            Passed to ``skimage.restoration.inpaint_biharmonic``.

        Returns
        -------
        ReciprocalSpace
            New diffraction-pattern object containing the estimated
            background and preserved calibration/metadata.
        """

        return self._spawn(
            inpaint_background(
                self.array,
                centers=centers,
                radius=radius,
                mask=mask,
                method=method,
                split_into_regions=split_into_regions,
            )
        )

    def remove_bg(self, background, bg_frac=1, a_min=1):
    
        """
        Subtracts a fraction of the background from the dataset and clips the 
        result to handle underflows.
        
        Parameters
        ----------
        background : ndarray
            The background data array which must be of the same shape as self.array.
        bg_frac : float, optional
            The fraction of the background to be subtracted from the dataset. 
            Must be between 0 and 1 (inclusive).
        
        Returns
        -------
        ReciprocalSpace
            A new instance of ReciprocalSpace with the background subtracted 
            diffraction pattern.
        
        Raises
        ------
        ValueError
            If bg_frac is not within the required range [0, 1] or 
        """
        if not (0 <= bg_frac <= 1):
            raise ValueError("'bg_frac' must be between 0 and 1, inclusive.")
        
        if background.shape != self.shape:
            raise ValueError("""'background' must match the shape of the diffraction pattern.""")
        
        if type(background) != np.ndarray:
            background = background.array
        
        return self._spawn(self.array - background*bg_frac).clip(a_min=a_min)


    def get_radialProfile(self,
                          r_min: float = 0,
                          r_max: float = None,
                          plot: bool = False,
                          mask: np.ndarray = None,
                          centers: Union[Sequence[Tuple[float, float]], np.ndarray] = None,
                          r: float = None,
                          title: str = None,
                          return_radialProfile: bool = True,
                          return_integral: bool = False,
                          units: str = None,
                          conv_factor: float = None,
                          **plot_kwargs):
        """
        Compute the mean radial intensity profile (and optionally its integral)
        of this 2D diffraction pattern.

        Parameters
        ----------
        r_min : float
            Minimum radius (in pixels) to include. Defaults to 0.
        r_max : float
            Maximum radius to include. Defaults to distance from center to corner.
        plot : bool
            If True, plot log(Intensity) vs. r (or converted units).
        mask : 2D bool array
            If provided, only True pixels are used.
        centers : array-like of shape (N,2) or (2,N)
            If provided, disks of radius `r` around these (ky,kx) coords are excluded.
        r : float
            Radius of exclusion disks around `centers`. Required if `centers` is not None.
        title : str
            Custom plot title.
        return_radialProfile : bool
            If True, return the 1D radial profile.
        return_integral : bool
            If True, return the integral under the radial profile.
        units : str, optional
            Physical units for the radial axis. Accepts any of:
              - inverse Å⁻¹: "inv_ang", "inv_Ang", "invAng", "invang", "a-1", "A-1"
              - milliradians: "mrad"
              - degrees: "deg", "degree"
            If provided, `conv_factor` must also be given.
        conv_factor : float, optional
            Multiply raw pixel–radii by this to get the chosen `units`.
        **plot_kwargs : dict
            Forwarded to plt.plot(), e.g. color, linestyle, linewidth, marker.

        Returns
        -------
        radial_profile : np.ndarray, shape (M,)
            Mean intensity for radii from r_min up to r_max.
        integral : float
            (Optional) Integral under the radial_profile curve
            (in the same units as the x-axis).
        """

        ky, kx = self.shape
        cy, cx = (ky - 1) / 2.0, (kx - 1) / 2.0

        # default outer radius
        if r_max is None:
            r_max = np.hypot(cy, cx)

        # build distance map
        Y, X = np.indices(self.shape)
        distances = np.hypot(Y - cy, X - cx)

        # initial valid‐pixel mask
        valid = np.ones(self.shape, dtype=bool)
        if mask is not None:
            if mask.shape != self.shape:
                raise ValueError("`mask` must have same shape as data")
            valid &= mask

        # exclude disks around centers if requested
        if centers is not None:
            if r is None:
                raise ValueError("`r` must be provided when `centers` is not None")
            centers_arr = np.asarray(centers)
            # handle shape (2,N)
            if centers_arr.ndim == 2 and centers_arr.shape[0] == 2:
                centers_arr = centers_arr.T
            for (cy_i, cx_i) in centers_arr:
                valid &= (np.hypot(Y - cy_i, X - cx_i) > r)

        # bin into integer radii
        max_bin = int(np.floor(r_max)) + 1
        bin_idx = distances.astype(int)

        # sum and count per bin
        sums   = np.bincount(bin_idx[valid].ravel(),
                             weights=self.array[valid].ravel(),
                             minlength=max_bin)
        counts = np.bincount(bin_idx[valid].ravel(),
                             minlength=max_bin)

        # avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            profile = sums / counts

        # trim to [r_min, r_max]
        # make radii match the profile length exactly
        radii = np.arange(profile.size)
        sel   = (radii >= r_min) & (radii <= r_max)
        raw_profile = profile[sel]
        raw_radii   = radii[sel]

        # units + conversion
        units, conv_factor = self._resolve_scale(units=units, conv_factor=conv_factor)
        if units is not None:
            phys_r = raw_radii * conv_factor
            unit_text = self._format_unit_text(units)
            normalized = units.lower().replace(" ", "")
            if normalized in {'inv_ang', 'invang', 'a-1', 'a^-1', 'å^-1', 'å-1', 'ang^-1', 'ang-1'}:
                xlabel = rf"Frequency ({unit_text})"
            elif normalized in {'mrad', 'mrads'}:
                xlabel = f"Scattering angle ({unit_text})"
            elif normalized in {'deg', 'degree', 'degrees'}:
                xlabel = f"Scattering angle ({unit_text})"
            else:
                xlabel = f"r ({unit_text})"
        else:
            phys_r = raw_radii
            xlabel = "r (px)"

        if plot:
            plt.figure()
            plt.plot(phys_r, np.log(raw_profile), **plot_kwargs)
            plt.xlabel(xlabel)
            plt.ylabel('log(Intensity)')
            plt.title(title if title else 'Radial Profile')
            plt.xlim(phys_r.min(), phys_r.max())
            plt.show()

        outs = []
        if return_radialProfile:
            outs.append(raw_profile)
        if return_integral:
            integral = np.trapz(raw_profile, phys_r)
            outs.append(integral)

        if not outs:
            return None
        if len(outs) == 1:
            return outs[0]
        return tuple(outs)
    
    def select_peaks(self,
              n_points=None,
              **imshow_kwargs):
        """
        Manually select peaks on this 2D diffraction pattern.
    
        Parameters
        ----------
        n_points : int or None
            Maximum number of points to select with mouse clicks.
            If None, selection continues until the user presses Enter.
        **imshow_kwargs : dict
            Passed directly to ax.imshow(); e.g. vmin=…, vmax=…, cmap='inferno', origin='lower', etc.
    
        Returns
        -------
        coords : np.ndarray, shape (N, 2)
            Array of (y, x) locations (in pixel coords) of the selected points.
        """
    
        fig, ax = plt.subplots()
        # show log of intensity
        img = ax.imshow(np.log(self.array), **imshow_kwargs)
        fig.colorbar(img, ax=ax)
        ax.set_title(
            "Click to select peaks.\n"
            + ("Select up to %d points." % n_points if n_points else "Press Enter when done.")
        )
        # n=n_points if int, else n=0 for unlimited until Enter
        ginput_n = n_points if isinstance(n_points, int) else 0
        pts = plt.ginput(n=ginput_n, timeout=0)
        plt.close(fig)
    
        if len(pts) == 0:
            return np.empty((0, 2), float)
    
        # ginput returns list of (x, y) in data coords; convert to (y, x)
        arr = np.array(pts)
        coords = np.column_stack((arr[:, 1], arr[:, 0]))
        return coords

#%% Real-space Class

class RealSpace:
    """
    Container for a single 2D real-space image.

    Parameters
    ----------
    data : np.ndarray
        Two-dimensional real-space data.
    units : str or None, optional
        Physical units associated with the real-space pixel spacing
        (for example ``'nm'`` or ``'Å'``).
    conv_factor : float or (float, float) or None, optional
        Physical units per pixel. A scalar means equal ``(y, x)`` spacing;
        a pair supports rectangular scan pixels.
    origin : (float, float), optional
        Physical ``(y, x)`` coordinate of pixel center ``(0, 0)``. Defaults
        to ``(0, 0)`` and is preserved through crop and resize.
    quantity, value_units : str or None, optional
        Meaning and units of pixel values, used to label the colorbar.
    """

    def __init__(self, data, units: str = None, conv_factor=None,
                 origin=(0.0, 0.0), quantity='Intensity', value_units=None):
        """Validate a 2D image and attach its optional spatial calibration."""
        array = np.asarray(data)
        if array.ndim != 2:
            raise ValueError("RealSpace requires a 2D image.")
        if not (
            np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.bool_)
        ) or np.iscomplexobj(array):
            raise TypeError("RealSpace requires a real-valued numeric or Boolean image.")
        if not isinstance(quantity, str) or not quantity.strip():
            raise ValueError("quantity must be a non-empty string.")
        if value_units is not None and (
            not isinstance(value_units, str) or not value_units.strip()
        ):
            raise ValueError("value_units must be a non-empty string or None.")

        self.array = array
        self.shape = array.shape
        self.units = None
        self.conv_factor = None
        self.origin = _normalize_real_origin(origin)
        self.quantity = quantity.strip()
        self.value_units = value_units.strip() if value_units is not None else None

        if units is not None or conv_factor is not None:
            self.set_scale(units=units, conv_factor=conv_factor)

    @property
    def pixel_size(self):
        """Return calibrated ``(y, x)`` pixel spacing, or None."""
        return None if self.conv_factor is None else _real_spacing_pair(self.conv_factor)

    def set_scale(self, units: str, conv_factor, *, origin=None):
        """Set scalar or ``(y, x)`` spacing, converting the old scan origin.

        For an explicit first pixel position, pass ``origin=(y, x)`` in the
        new units. Otherwise known length units preserve the physical origin.
        """
        if units is None or conv_factor is None:
            raise ValueError("'units' and 'conv_factor' must both be provided.")
        if not isinstance(units, str) or not units.strip():
            raise ValueError("'units' must be a non-empty string.")

        factor = _normalize_real_spacing(conv_factor)
        self.origin = _recalibrated_origin(self.origin, self.units, units.strip(), origin)
        self.units = units.strip()
        self.conv_factor = factor
        return self

    def set_origin(self, origin):
        """Set the physical ``(y, x)`` coordinate of pixel ``(0, 0)``."""
        self.origin = _normalize_real_origin(origin)
        return self

    def clear_scale(self):
        """Remove any stored real-space calibration."""
        self.units = None
        self.conv_factor = None
        self.origin = (0.0, 0.0)
        return self

    def _format_unit_text(self, units):
        """Return a display-friendly unit label."""
        return _format_real_unit_text(units)

    def _axis_extent(self, conv_factor=None):
        """Return image-edge limits for a top-left row-zero convention."""
        ny, nx = self.shape
        sy, sx = _real_spacing_pair(conv_factor)
        oy, ox = self.origin if conv_factor is not None else (0.0, 0.0)
        return (
            ox - 0.5 * sx, ox + (nx - 0.5) * sx,
            oy + (ny - 0.5) * sy, oy - 0.5 * sy,
        )

    def _spawn(self, data, units=_SCALE_UNSET, conv_factor=_SCALE_UNSET,
               origin=_SCALE_UNSET, quantity=_SCALE_UNSET,
               value_units=_SCALE_UNSET):
        """Create a RealSpace image while preserving metadata."""
        if units is _SCALE_UNSET:
            units = self.units
        if conv_factor is _SCALE_UNSET:
            conv_factor = self.conv_factor
        if origin is _SCALE_UNSET:
            origin = self.origin
        if quantity is _SCALE_UNSET:
            quantity = self.quantity
        if value_units is _SCALE_UNSET:
            value_units = self.value_units
        return RealSpace(
            data, units=units, conv_factor=conv_factor, origin=origin,
            quantity=quantity, value_units=value_units,
        )

    def copy(self):
        """
        Return an independent copy of this RealSpace object.

        The image array and calibration metadata are copied so the returned
        object can be edited without changing this object.
        """
        return self._spawn(np.array(self.array, copy=True))

    def crop(self, ylim=None, xlim=None, selection_units='pixels'):
        """Return a cropped image while retaining its physical origin.

        ``ylim`` and ``xlim`` are indices or half-open ``(start, stop)``
        ranges. Use ``selection_units='calibrated'`` for physical coordinates.
        Pixel selections are the default, even on calibrated images.
        """
        _, factor, mode = _resolve_unit_mode(
            selection_units, self.units, self.conv_factor,
            label='selection_units',
        )
        sy, sx = _real_spacing_pair(factor)
        y0, y1, _ = _parse_real_selection(
            ylim, self.shape[0], 'ylim', mode, sy, self.origin[0],
        )
        x0, x1, _ = _parse_real_selection(
            xlim, self.shape[1], 'xlim', mode, sx, self.origin[1],
        )
        source_sy, source_sx = _real_spacing_pair(self.conv_factor)
        new_origin = (
            self.origin[0] + y0 * source_sy,
            self.origin[1] + x0 * source_sx,
        )
        return self._spawn(self.array[y0:y1, x0:x1], origin=new_origin)

    def resize(self, shape, method='area', *, working_memory_mb=None):
        """Resize the image and update pixel spacing and pixel-center origin.

        ``method='area'`` computes area-weighted downsampling. ``'linear'``
        and ``'nearest'`` also support upsampling. Pixel values are preserved
        in their original range; integer data may become floating point.
        Floating output retains its dtype. ``working_memory_mb`` budgets
        temporary buffers (default 256 MiB), excluding the source and full
        returned output. The same numerical engine is used by HyperData.
        """
        values = np.asarray(shape, dtype=object)
        if values.shape != (2,) or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (Integral, np.integer)) or value < 1
            for value in values
        ):
            raise ValueError("shape must be a positive integer (y, x) pair.")
        output_shape = tuple(int(value) for value in values)
        if method not in ('area', 'linear', 'nearest'):
            raise ValueError("method must be 'area', 'linear', or 'nearest'.")
        resized = _resize_array(
            self.array, output_shape, (0, 1), method,
            working_memory_mb=working_memory_mb,
        )

        factors = tuple(old / new for old, new in zip(self.shape, output_shape))
        sy, sx = _real_spacing_pair(self.conv_factor)
        new_origin = (
            self.origin[0] + 0.5 * (factors[0] - 1) * sy,
            self.origin[1] + 0.5 * (factors[1] - 1) * sx,
        )
        new_factor = (
            None if self.conv_factor is None
            else _scaled_real_spacing(self.conv_factor, factors)
        )
        return self._spawn(resized, conv_factor=new_factor, origin=new_origin)

    @staticmethod
    def _draw_scale_bar(ax, length, unit_text, color, position, label, extent):
        """Draw a real-space bar in displayed coordinate units."""
        left, right, bottom, top = extent
        width = abs(right - left)
        height = abs(bottom - top)
        margin = 0.06 * width
        if length > width - 2 * margin:
            raise ValueError("scale_bar is too long for the displayed image.")
        x_direction = np.sign(right - left)
        if position == 'left':
            x0 = left + x_direction * margin
        elif position == 'right':
            x0 = right - x_direction * (margin + length)
        else:
            x0 = left + x_direction * (width - length) / 2
        x1 = x0 + x_direction * length
        direction = np.sign(bottom - top)
        y0 = bottom - 0.08 * height * direction
        cap = 0.012 * height
        outline = [
            path_effects.Stroke(linewidth=5, foreground='black'),
            path_effects.Normal(),
        ]
        ax.plot(
            [x0, x1], [y0, y0], color=color, linewidth=3,
            zorder=5, path_effects=outline,
        )
        for xpos in (x0, x1):
            ax.plot(
                [xpos, xpos], [y0 - cap, y0 + cap],
                color=color, linewidth=2, zorder=5, path_effects=outline,
            )
        if label:
            ax.text(
                (x0 + x1) / 2, y0 - 2 * cap * direction,
                f"{length:g} {unit_text}", color=color,
                ha='center', va='bottom', zorder=5, path_effects=outline,
            )

    def show(self,
             title: str = 'Real-Space Image',
             axes: bool = True,
             grid: bool = False,
             num_div=10,
             gridColor: str = 'black',
             vmin=None,
             vmax=None,
             figsize=(8, 8),
             aspect=None,
             cmap: str = 'gray',
             coords: np.ndarray | None = None,
             axis_units='auto',
             *, ax=None, show=True, colorbar=None, colorbar_label=None,
             grid_color=None, grid_ticks=None,
             scale_bar=None, scale_bar_position='left',
             scale_bar_color='white', scale_bar_label=True,
             coords_units='pixels', y=None, x=None,
             percentiles=None, symmetric=False, mask=None,
             **scatter_kwargs):
        """Display the image on new or existing Matplotlib axes.

        Parameters
        ----------
        axis_units : {'auto', 'pixels', 'calibrated'}, optional
            Axis and scale-bar units. ``'auto'`` uses calibration if available.
        ax : matplotlib.axes.Axes or None, optional
            Existing axes for a subplot. If None, create a new figure.
        show : bool, optional
            Call ``plt.show()`` when True. Set False when composing figures.
        colorbar : bool or None, optional
            Draw a colorbar. None follows ``axes``; an explicit value is
            independent of whether image axes are visible.
        colorbar_label : str or None, optional
            Override the label from ``quantity`` and ``value_units``.
        coords, y, x : array-like, optional
            Scatter positions, with ``coords`` in ``(y, x)`` order. Supply
            either ``coords`` or both ``y`` and ``x``. The default input is
            pixel indices even when displayed axes are calibrated.
        coords_units : {'pixels', 'calibrated'}, optional
            Input coordinate system for scatter positions.
        grid_color, grid_ticks : optional
            Grid color and tick count (scalar or ``(y, x)``). ``num_div`` and
            ``gridColor`` remain accepted for existing plotting calls.
        scale_bar : positive float or None, optional
            Length in the displayed axis units. Its location, color, and
            numeric label are controlled by the ``scale_bar_*`` arguments.
        percentiles : (float, float) or None, optional
            Use these finite-data percentiles when ``vmin`` or ``vmax`` is
            omitted. Explicit limits take priority.
        symmetric : bool, optional
            Use color limits symmetric around zero, useful for strain maps.
        mask : 2D Boolean array or None
            Show only True pixels. False pixels are masked for display and
            excluded from color scaling. The source image remains unchanged.

        Returns
        -------
        tuple[Figure, Axes]
            The figure and image axes. The image is not modified.
        """
        return _show_real_space(
            self,
            title=title,
            axes=axes,
            grid=grid,
            num_div=num_div,
            gridColor=gridColor,
            vmin=vmin,
            vmax=vmax,
            figsize=figsize,
            aspect=aspect,
            cmap=cmap,
            coords=coords,
            axis_units=axis_units,
            ax=ax,
            show=show,
            colorbar=colorbar,
            colorbar_label=colorbar_label,
            grid_color=grid_color,
            grid_ticks=grid_ticks,
            scale_bar=scale_bar,
            scale_bar_position=scale_bar_position,
            scale_bar_color=scale_bar_color,
            scale_bar_label=scale_bar_label,
            coords_units=coords_units,
            y=y,
            x=x,
            percentiles=percentiles,
            symmetric=symmetric,
            mask=mask,
            **scatter_kwargs,
        )
