"""Calibration and dataset selection for py4DSTEM EMD DataCube files."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fourdenoise as fd


class Py4DSTEMLoadingTests(unittest.TestCase):
    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix='.hdf5', delete=False) as fixture:
            self.path = Path(fixture.name)
        self.addCleanup(self.path.unlink, missing_ok=True)
        self.values = (np.arange(2 * 3 * 4 * 5, dtype=np.float32) - 20).reshape(2, 3, 4, 5)
        self.data_path = '/specimen/diffraction/data'
        self.aux_path = '/specimen/diffraction/Dark reference/data'
        self.axis_names = ('Rx', 'Ry', 'Qx', 'Qy')
        self.canonical = self.values.transpose(1, 0, 3, 2)
        with h5py.File(self.path, 'w') as file:
            file.attrs.update(emd_group_type='file', authoring_program='emdfile',
                              version_major=1, version_minor=0)
            root = file.create_group('specimen')
            root.attrs.update(emd_group_type='root', python_class='Root')
            cube = root.create_group('diffraction')
            cube.attrs.update(emd_group_type='array', python_class='DataCube')
            cube.create_dataset('data', data=self.values)
            for index, (name, step, units) in enumerate(zip(self.axis_names, (1.3, 1.3, 0.32, 0.32),
                                                             ('A', 'A', 'mrad', 'mrad'))):
                # EMD compresses a regularly spaced axis to its first two coordinates.
                dim = cube.create_dataset(f'dim{index}', data=[0., step])
                dim.attrs.update(name=name, units=units)
            dark = cube.create_group('Dark reference')
            dark.attrs.update(emd_group_type='array', python_class='VirtualImage')
            dark.create_dataset('data', data=self.values[0])
            bundle = root.create_group('metadatabundle')
            bundle.attrs['emd_group_type'] = 'metadatabundle'
            calibration = bundle.create_group('calibration')
            calibration.attrs.update(emd_group_type='metadata', python_class='Calibration')
            for name, value in [('R_pixel_size', 1.3), ('Q_pixel_size', 0.32),
                                ('R_pixel_units', 'A'), ('Q_pixel_units', 'mrad'),
                                ('convergence_semiangle_mrad', 0.75)]:
                field = calibration.create_dataset(name, data=value)
                field.attrs['type'] = 'string' if isinstance(value, str) else 'number'
            calibration.create_dataset('_root_treepath', data='')
            targets = calibration.create_group('_target_paths')
            targets.attrs.update(type='list_of_strings', length=1)
            targets.create_dataset('0', data='/diffraction')

    def test_eager_and_lazy_recover_the_cube_calibration_and_axis_order(self):
        eager = fd.HyperData(self.path)
        with fd.HyperData.open(self.path) as source:
            self.assertEqual(source.dataset_path, self.data_path)
            lazy = source.load()
            actual_roi = source.get_dp(y=(1, 3), x=(0, 2), selection_units='pixels').array
        for scan in (eager, lazy):
            np.testing.assert_array_equal(scan.array, self.canonical)
            self.assertEqual(scan.axis_names, ('Ry', 'Rx', 'Ky', 'Kx'))
            self.assertEqual(scan.acquisition_metadata['axis_order'], (1, 0, 3, 2))
            self.assertEqual(scan.acquisition_metadata['source_shape'], self.values.shape)
            self.assertEqual(scan.acquisition_metadata['scan_shape'], (3, 2))
            self.assertEqual(scan.real_units, 'A')
            np.testing.assert_allclose(scan.real_conv_factor, 1.3)
            self.assertEqual(scan.reciprocal_units, 'mrad')
            self.assertAlmostEqual(scan.reciprocal_conv_factor, 0.32)
            self.assertEqual(scan.acquisition_metadata['dataset_path'], self.data_path)
            self.assertEqual(tuple(scan.acquisition_metadata['axis_names']), self.axis_names)
            self.assertAlmostEqual(scan.acquisition_metadata['convergence_semiangle_mrad'], 0.75)
            self.assertIsNone(scan.center_beam_metadata)
        np.testing.assert_array_equal(actual_roi, self.canonical[1:3, :].mean(axis=(0, 1)))
        np.testing.assert_array_equal(fd.read_4D(self.path), self.canonical)

    def test_open_reads_header_without_loading_pixels(self):
        getitem = h5py.Dataset.__getitem__

        def guard(dataset, selection):
            if dataset.name in (self.data_path, self.aux_path):
                raise AssertionError(f'Opening the EMD header read pixel data from {dataset.name}.')
            return getitem(dataset, selection)

        with patch.object(h5py.Dataset, '__getitem__', guard), fd.HyperData.open(self.path) as source:
            self.assertEqual(source.shape, self.canonical.shape)
            info = fd.HyperData.inspect(self.path)
            self.assertEqual(info['shape'], self.canonical.shape)
            self.assertEqual(info['stored_axes'], self.axis_names)
            self.assertEqual(info['effective_axes'], ('Ry', 'Rx', 'Ky', 'Kx'))
            self.assertEqual(info['format'], 'py4DSTEM')
            self.assertEqual(info['nbytes'], self.values.nbytes)
            self.assertIsNone(info['rq_calibration'])
            self.assertEqual(info['center_source'], 'image midpoint')
            self.assertAlmostEqual(source.metadata['acquisition_metadata']['convergence_semiangle_mrad'], 0.75)

    def test_storage_order_reads_preserve_scan_coordinates_and_saved_metadata(self):
        reads = []
        getitem = h5py.Dataset.__getitem__

        def record(dataset, selection):
            if dataset.name == self.data_path:
                reads.append(selection[:2])
            return getitem(dataset, selection)

        def coverage():
            visited = np.zeros(self.values.shape[:2], dtype=int)
            for selection in reads:
                visited[selection] += 1
            reads.clear()
            return visited.T

        with tempfile.TemporaryDirectory() as folder, fd.HyperData.open(self.path) as source:
            with patch.object(h5py.Dataset, '__getitem__', record):
                loaded = source.load(working_memory_mb=320 / 2**20)
                self.assertEqual(reads[0], (slice(0, 1), slice(0, 2)))
                np.testing.assert_array_equal(coverage(), 1)
                np.testing.assert_array_equal(loaded.array, self.canonical)

                image = source.virtual_image((0, 9), detector_units='pixels', show=False,
                                             working_memory_mb=752 / 2**20)
                self.assertEqual(reads[0], (slice(0, 1), slice(0, 2)))
                np.testing.assert_array_equal(coverage(), 1)
                np.testing.assert_array_equal(image.array, self.canonical.sum(axis=(-2, -1)))

                mask = np.array([[True, False], [False, True], [True, True]])
                options = dict(annulus=(0, 9), scan_mask=mask, top_pixels=4)
                bragg = source.get_braggness(**options)
                np.testing.assert_array_equal(coverage(), mask)
                np.testing.assert_allclose(bragg.score, loaded.get_braggness(**options).score)

                saved = source.clip(5, 76, destination=Path(folder) / 'clipped.4denoise',
                                    chunk_shape=(2, 1), progress=False)
                np.testing.assert_array_equal(coverage(), 1)
            restored = fd.HyperData(saved)
            np.testing.assert_array_equal(restored.array, self.canonical.clip(5, 76))
            self.assertEqual(restored.axis_names, ('Ry', 'Rx', 'Ky', 'Kx'))
            self.assertEqual(restored.acquisition_metadata['axis_order'], (1, 0, 3, 2))
            self.assertEqual(restored.real_units, 'A')
            self.assertAlmostEqual(restored.reciprocal_conv_factor, 0.32)

    def test_permuted_steps_offsets_and_native_emd_extension(self):
        with h5py.File(self.path, 'a') as file:
            file['specimen/diffraction/dim0'][:] = [12, 14]
            file['specimen/diffraction/dim1'][:] = [-1, -4]
        path = self.path.with_suffix('.emd')
        self.path.rename(path)
        self.addCleanup(path.unlink, missing_ok=True)
        eager = fd.HyperData(path)
        self.assertEqual(eager.real_conv_factor, (-3, 2))
        self.assertEqual(eager.real_origin, (-1, 12))
        with fd.HyperData.open(path) as source:
            self.assertEqual(source.real_conv_factor, eager.real_conv_factor)
            self.assertEqual(source.real_origin, eager.real_origin)
            self.assertEqual(source.axis_names, eager.axis_names)
            np.testing.assert_array_equal(source.get_dp(2, 0).array, self.canonical[2, 0])
            np.testing.assert_array_equal(source.load().array, self.canonical)
        self.assertEqual(fd.HyperData.inspect(path)['real_origin'], (-1, 12))

    def test_changing_real_units_converts_nonzero_scan_origin(self):
        with h5py.File(self.path, 'a') as file:
            file['specimen/diffraction/dim0'][:] = [12, 14]
            file['specimen/diffraction/dim1'][:] = [-1, -4]
        settings = dict(real_units='nm', real_conv_factor=(-0.3, 0.2))
        data = fd.HyperData(self.path, **settings)
        with fd.HyperData.open(self.path, **settings) as source:
            loaded = source.load()
        for result in (data, loaded):
            np.testing.assert_allclose(result.real_origin, (-0.1, 1.2))
            np.testing.assert_allclose(result.acquisition_metadata['real_axis_offsets'], (-1, 12))
        info = fd.HyperData.inspect(self.path, **settings)
        np.testing.assert_allclose(info['real_origin'], (-0.1, 1.2))
        data = fd.HyperData(self.path, **settings, real_origin=(0, 0))
        self.assertEqual(data.real_origin, (0, 0))

    def test_float32_vector_roundoff_is_not_nonlinearity(self):
        with h5py.File(self.path, 'a') as file:
            cube = file['specimen/diffraction']
            del cube['dim3'], cube['data']
            cube.create_dataset('data', shape=(2, 3, 4, 256), dtype='u2')
            coords = np.arange(256, dtype=np.float32) * 0.32
            cube.create_dataset('dim3', data=coords).attrs.update(name='Qy', units='mrad')
        info = fd.HyperData.inspect(self.path)
        self.assertAlmostEqual(info['reciprocal_conv_factor'], 0.32)
        with h5py.File(self.path, 'a') as file:
            file['specimen/diffraction/dim3'][128] += 0.02
        nonlinear = fd.HyperData.inspect(self.path)
        self.assertIsNone(nonlinear['reciprocal_conv_factor'])
        self.assertIn('nonuniform', ' '.join(nonlinear['calibration_notes']))

    def test_invalid_labels_require_explicit_override_and_original_order_is_available(self):
        with h5py.File(self.path, 'a') as file:
            file['specimen/diffraction/dim0'].attrs['name'] = 'Ry'
        with self.assertRaisesRegex(ValueError, 'axis_order'):
            fd.HyperData(self.path)
        with self.assertRaisesRegex(ValueError, 'axis_order'):
            fd.HyperData.inspect(self.path)
        for order, expected in [((0, 1, 2, 3), self.values), ((1, 0, 3, 2), self.canonical)]:
            np.testing.assert_array_equal(fd.HyperData(self.path, axis_order=order).array, expected)
            with fd.HyperData.open(self.path, axis_order=order) as source:
                np.testing.assert_array_equal(source.load().array, expected)
            self.assertEqual(fd.HyperData.inspect(self.path, axis_order=order)['axis_order_source'], 'explicit')

    def test_explicit_calibration_wins_but_acquisition_record_is_preserved(self):
        override = dict(real_units='nm', real_conv_factor=0.13,
                        reciprocal_units='1/A', reciprocal_conv_factor=0.02)
        eager = fd.HyperData(self.path, **override)
        with fd.HyperData.open(self.path, **override) as source:
            lazy = source.load()
        for scan in (eager, lazy):
            self.assertEqual(scan.real_units, 'nm')
            np.testing.assert_allclose(scan.real_conv_factor, 0.13)
            self.assertEqual(scan.reciprocal_units, '1/A')
            self.assertAlmostEqual(scan.reciprocal_conv_factor, 0.02)
            self.assertAlmostEqual(scan.acquisition_metadata['convergence_semiangle_mrad'], 0.75)

    def test_multiple_cubes_require_selection_and_honor_calibration_targets(self):
        with h5py.File(self.path, 'a') as file:
            cube = file['specimen'].create_group('other_scan')
            cube.attrs.update(emd_group_type='array', python_class='DataCube')
            cube.create_dataset('data', data=-self.values)
        with self.assertRaises(ValueError):
            fd.HyperData(self.path)
        report = fd.HyperData.inspect(self.path)
        self.assertEqual({d['path'] for d in report['candidates']},
                         {self.data_path, '/specimen/other_scan/data'})
        with self.assertRaises(ValueError), fd.HyperData.open(self.path):
            pass
        eager = fd.HyperData(self.path, hdf5_dataset='/specimen/other_scan/data')
        with fd.HyperData.open(self.path, hdf5_dataset='/specimen/other_scan/data') as source:
            lazy = source.load()
        for scan in (eager, lazy):
            np.testing.assert_array_equal(scan.array, -self.values)
            self.assertIsNone(scan.real_conv_factor)
            self.assertIsNone(scan.reciprocal_conv_factor)
            self.assertNotIn('convergence_semiangle_mrad', scan.acquisition_metadata or {})

    def test_an_explicit_auxiliary_array_does_not_inherit_the_cube_calibration(self):
        eager = fd.HyperData(self.path, hdf5_dataset=self.aux_path)
        with fd.HyperData.open(self.path, hdf5_dataset=self.aux_path) as source:
            lazy = source.load()
        for scan in (eager, lazy):
            np.testing.assert_array_equal(scan.array, self.values[0])
            self.assertIsNone(scan.real_conv_factor)
            self.assertIsNone(scan.reciprocal_conv_factor)
            self.assertNotIn('convergence_semiangle_mrad', scan.acquisition_metadata or {})

    def test_dimension_coordinates_work_when_the_calibration_bundle_is_missing(self):
        with h5py.File(self.path, 'a') as file:
            del file['specimen/metadatabundle/calibration']
        eager = fd.HyperData(self.path)
        with fd.HyperData.open(self.path) as source:
            lazy = source.load()
        for scan in (eager, lazy):
            self.assertEqual(scan.real_units, 'A')
            np.testing.assert_allclose(scan.real_conv_factor, 1.3)
            self.assertEqual(scan.reciprocal_units, 'mrad')
            self.assertAlmostEqual(scan.reciprocal_conv_factor, 0.32)
            self.assertNotIn('convergence_semiangle_mrad', scan.acquisition_metadata or {})

    def test_generic_hdf5_with_lookalike_paths_keeps_existing_selection_rules(self):
        with h5py.File(self.path, 'a') as file:
            del file.attrs['emd_group_type']
        with self.assertRaisesRegex(ValueError, 'hdf5_dataset'):
            fd.HyperData(self.path)
        with self.assertRaisesRegex(ValueError, 'hdf5_dataset'), fd.HyperData.open(self.path):
            pass
        with fd.HyperData.open(self.path, hdf5_dataset=self.data_path) as source:
            self.assertIsNone(source.real_conv_factor)
            self.assertIsNone(source.reciprocal_conv_factor)

    def test_string_vector_group_type_keeps_generic_hdf5_behavior(self):
        with h5py.File(self.path, 'a') as file:
            file.attrs['emd_group_type'] = np.array([b'file', b'other'])
            del file[self.aux_path]
        eager = fd.HyperData(self.path)
        np.testing.assert_array_equal(eager.array, self.values)
        self.assertIsNone(eager.real_conv_factor)
        with fd.HyperData.open(self.path) as source:
            self.assertEqual(source.dataset_path, self.data_path)
            self.assertIsNone(source.reciprocal_conv_factor)


if __name__ == '__main__':
    unittest.main()

