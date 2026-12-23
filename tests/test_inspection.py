"""Header reads, storage permutations and native file-backed parity."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from scipy.io import savemat

from fourdenoise import HyperData


class InspectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = np.arange(2 * 3 * 5 * 7, dtype=np.int16).reshape(2, 3, 5, 7)

    def test_hdf5_dim_labels_basic_slices_and_explicit_override(self):
        path = self.root / 'scan.h5'
        with h5py.File(path, 'w') as h5:
            array = h5.create_dataset('data', data=self.data.transpose(3, 0, 2, 1))
            for axis, name in zip(array.dims, ('Kx', 'Ry', 'Ky', 'Rx')):
                axis.label = name
        with patch.object(h5py.Dataset, '__getitem__', side_effect=AssertionError('pixel I/O')):
            info = HyperData.inspect(path)
            self.assertEqual(info['axis_order'], (1, 3, 2, 0))
            self.assertEqual(info['effective_axes'], ('Ry', 'Rx', 'Ky', 'Kx'))
            self.assertEqual(info['stored_shape'], (7, 2, 5, 3))
        np.testing.assert_array_equal(HyperData(path).array, self.data)
        with HyperData.open(path) as src:
            np.testing.assert_array_equal(src.get_dp(1, 2).array, self.data[1, 2])
            np.testing.assert_array_equal(src.load().array, self.data)
            for scan, part in src.iter_chunks(1):
                np.testing.assert_array_equal(part.array, self.data[scan])
        stored = HyperData(path, axis_order=(0, 1, 2, 3))
        np.testing.assert_array_equal(stored.array, self.data.transpose(3, 0, 2, 1))

    def test_all_labeled_storage_orders_resolve_to_the_same_scan(self):
        path = self.root / 'permuted.h5'
        names = ('Ry', 'Rx', 'Qy', 'Qx')
        data = self.data
        with h5py.File(path, 'w') as h5:
            for i, order in enumerate(permutations(range(4))):
                dataset = h5.create_dataset(str(i), data=data.transpose(order))
                for dim, axis in zip(dataset.dims, order):
                    dim.label = names[axis]
        # A single pattern drops both scan axes. Block reads retain them.
        for i, order in enumerate(permutations(range(4))):
            with self.subTest(order=order):
                selection = dict(hdf5_dataset=str(i))
                info = HyperData.inspect(path, **selection)
                self.assertEqual(info['axis_order'], tuple(np.argsort(order)))
                self.assertEqual(info['effective_axes'], ('Ry', 'Rx', 'Ky', 'Kx'))
                np.testing.assert_array_equal(HyperData(path, **selection).array, data)
                with HyperData.open(path, **selection) as source:
                    np.testing.assert_array_equal(source.get_dp(1, 2).array, data[1, 2])
                    np.testing.assert_array_equal(source.load().array, data)

    def test_numpy_stored_permutation_print_and_partial_calibration(self):
        path = self.root / 'scan.npy'
        np.save(path, self.data.transpose(1, 0, 3, 2))
        opts = dict(axis_order=(1, 0, 3, 2), real_units='nm', real_conv_factor=(2, -3))
        with redirect_stdout(StringIO()) as out:
            info = HyperData.inspect(path, print_info=True, **opts)
        self.assertIn('Ky', out.getvalue())
        self.assertEqual(info['nbytes'], self.data.nbytes)
        self.assertTrue(info['lazy_supported'])
        self.assertEqual(info['calibration_sources']['real'], 'explicit')
        self.assertEqual(info['calibration_sources']['reciprocal'], 'uncalibrated')
        eager = HyperData(path, **opts)
        with HyperData.open(path, **opts) as src:
            np.testing.assert_array_equal(src.load().array, self.data)
            self.assertEqual(eager.acquisition_metadata, src.metadata['acquisition_metadata'])
        np.testing.assert_array_equal(eager.array, self.data)
        for order in ((1, 0, 3, 3), (False, 1, 2, 3), (0, 1, 2)):
            with self.assertRaisesRegex(ValueError, 'axis_order'):
                HyperData.inspect(path, axis_order=order)

    def test_raw_memmap_trim_endianness_and_fortran_order(self):
        path = self.root / 'scan.raw'
        for order in ('C', 'F'):
            self.data.astype('>u2').ravel(order=order).tofile(path)
            opts = dict(raw_shape=self.data.shape, raw_order=order, raw_dtype='>u2',
                        raw_trim_meta=True, raw_trim_dims=(4, 6))
            with patch.object(np, 'fromfile', side_effect=AssertionError('no eager read')):
                info = HyperData.inspect(path, **opts)
                self.assertEqual(info['shape'], (2, 3, 4, 6))
                self.assertEqual(info['stored_shape'], self.data.shape)
                with HyperData.open(path, **opts) as src:
                    self.assertEqual(src.backend, 'raw')
                    np.testing.assert_array_equal(src.get_dp(1, 2).array, self.data[1, 2, :4, :6])
                    copy = src.load()
            np.testing.assert_array_equal(copy.array, HyperData(path, **opts).array)
            self.assertEqual(copy.dtype, np.dtype('>u2'))
        with self.assertRaisesRegex(ValueError, 'bytes'):
            HyperData.inspect(path, raw_shape=(1, 2, 5, 7))

    def test_matlab_headers_and_v73_reads(self):
        classic, v73 = self.root / 'old.mat', self.root / 'new.mat'
        savemat(classic, {'scan': self.data})
        with h5py.File(v73, 'w') as h5:
            h5['#refs#/ignored'] = self.data[0]
            h5['scan'] = self.data
        with patch('scipy.io.loadmat', side_effect=AssertionError('no full MAT load')):
            for path, lazy in [(classic, False), (v73, True)]:
                info = HyperData.inspect(path, mat_variable='scan')
                self.assertEqual(info['lazy_supported'], lazy)
                self.assertEqual(info['shape'], self.data.shape)
                self.assertEqual(info['nbytes'], self.data.nbytes)
        with self.assertRaisesRegex(ValueError, 'v7.3'), HyperData.open(classic):
            pass
        with HyperData.open(v73) as src:
            np.testing.assert_array_equal(src.load().array, self.data)

    def test_unfold_header_never_reads_undo_payloads(self):
        path = self.root / 'unfolded.4denoise'
        data = HyperData(self.data).unfold('reciprocal', method='hilbert')
        data.save(path)
        getitem = h5py.Dataset.__getitem__

        def guard(ds, key):
            if ds.name == '/array' or 'excess_values' in ds.name or 'traversal_indices' in ds.name:
                raise AssertionError(ds.name)
            return getitem(ds, key)

        with patch.object(h5py.Dataset, '__getitem__', guard):
            info = HyperData.inspect(path)
            self.assertTrue(info['has_unfold_metadata'])
            self.assertEqual(info['effective_axes'], ('Ky*Kx', 'Ry', 'Rx'))
            with HyperData.open(path) as src:
                self.assertEqual(src.axis_names, data.axis_names)
        with self.assertRaisesRegex(ValueError, 'axis_order'):
            HyperData.inspect(path, axis_order=(0, 1, 2))

    def test_saved_header_describes_current_not_historical_axes(self):
        path = self.root / 'scan.4denoise'
        scan = HyperData(self.data, acquisition_metadata={
            'format': 'py4DSTEM', 'axis_names': ('Rx', 'Ry', 'Qx', 'Qy'),
            'axis_order': (1, 0, 3, 2), 'source_shape': (3, 2, 7, 5),
        })
        scan.set_rq_calibration(25, 'x')
        scan.to_polar(progress=False).save(path)
        info = HyperData.inspect(path)
        self.assertEqual(info['format'], '4Denoise')
        self.assertEqual(info['effective_axes'], ('Ry', 'Rx', 'Kr', 'Ktheta'))
        self.assertEqual(info['axis_order'], (0, 1, 2, 3))
        self.assertEqual(info['acquisition']['axis_order'], (1, 0, 3, 2))
        self.assertEqual(info['rq_calibration']['rotation_deg'], 25)

    def test_multiple_arrays_and_single_2d(self):
        path = self.root / 'scan.h5'
        with h5py.File(path, 'w') as h5:
            h5['scan'] = self.data
            h5['preview'] = self.data[0, 0]
        info = HyperData.inspect(path)
        self.assertEqual({d['path'] for d in info['candidates']}, {'/scan', '/preview'})
        preview = HyperData.inspect(path, 'preview')
        self.assertFalse(preview['lazy_supported'])
        self.assertEqual(preview['effective_axes'], ('Ky', 'Kx'))


if __name__ == '__main__':
    unittest.main()
