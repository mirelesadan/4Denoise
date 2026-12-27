"""History records data lineage, not how a file happened to be tiled or displayed."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from fourdenoise import HyperData


class HistoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'experiment.4denoise'
        self.output = Path(folder.name) / 'aligned.4denoise'
        self.values = np.arange(4 * 6 * 9 * 9, dtype='uint16').reshape(4, 6, 9, 9)
        self.data = HyperData(self.values)

    def names(self, data):
        return [step['operation'] for step in data.history()]

    def test_copy_branching_and_small_snapshots(self):
        mask = self.values % 2 == 0
        clipped = self.data.clip(a_min=5, mask=mask)
        first = clipped.copy().set_real_scale('nm', (.5, .75))
        second = clipped.set_reciprocal_scale('mrad', .1).normalize()
        self.assertEqual(self.names(self.data), ['create'])
        self.assertEqual(self.names(first), ['create', 'clip', 'set_real_scale'])
        self.assertEqual(self.names(second), ['create', 'clip', 'set_reciprocal_scale', 'normalize'])
        self.assertEqual(first.history()[1]['parameters']['mask'], dict(shape=[4, 6, 9, 9], dtype='bool'))
        steps = first.history()
        steps[0]['output_shape'][0] = 42
        steps[1]['parameters']['mask']['shape'].clear()
        self.assertNotEqual(first.history(), steps)
        self.assertLess(len(json.dumps(first.history(), allow_nan=False)), 1300)
        with self.assertRaises(ValueError):
            first.set_real_scale('nm', 0)
        self.assertEqual(len(first.history()), 3)
        summary = StringIO()
        with redirect_stdout(summary):
            shown = first.history(print_info=True)
        self.assertEqual(shown, first.history())
        self.assertIn('set_real_scale', summary.getvalue())
        self.assertIn('4 x 6 x 9 x 9', summary.getvalue())

    def test_labeled_and_explicit_storage_order_are_not_lost(self):
        for suffix in ('.h5', '.npy'):
            path = self.path.with_suffix(suffix)
            if suffix == '.h5':
                with h5py.File(path, 'w') as f:
                    ds = f.create_dataset('frames', data=self.values)
                    for axis, name in zip(ds.dims, ('Rx', 'Ry', 'Qx', 'Qy')):
                        axis.label = name
                options = {}
            else:
                np.save(path, self.values)
                options = dict(axis_order=(1, 0, 3, 2))
            data = HyperData(path, **options)
            with HyperData.open(path, **options) as source:
                self.assertEqual(source.history(), data.history())
                for loaded in (data, source, source.load()):
                    params = loaded.history()[0]['parameters']
                    self.assertEqual(params['axis_order'], [1, 0, 3, 2])
                    self.assertEqual(params['axis_order_source'], 'explicit' if options else 'axis labels')
                    self.assertEqual(params['source_shape'], list(self.values.shape))
                    self.assertEqual(params['effective_axes'], ['Ry', 'Rx', 'Ky', 'Kx'])
                    self.assertNotIn(path.name, json.dumps(params))
            flipped = HyperData(path, real_units='nm', real_conv_factor=(2, 3),
                                reciprocal_units='1/nm', reciprocal_conv_factor=.25,
                                flip_axis=0, **options)
            self.assertEqual(self.names(flipped), ['load', 'flip'])
            initial = flipped.history()[0]['parameters']
            self.assertEqual(initial['real_origin'], [0, 0])
            self.assertEqual(initial['real_conv_factor'], [2, 3])
            self.assertEqual(initial['reciprocal_units'], '1/nm')
            self.assertEqual(flipped.real_origin, (10, 0))
            self.assertEqual(flipped.real_conv_factor, (-2, 3))

    def test_unlabeled_storage_order_is_a_read_assumption(self):
        for suffix in ('.h5', '.hdf5', '.hdf', '.npy'):
            path = self.path.with_suffix(suffix)
            if suffix != '.npy':
                with h5py.File(path, 'w') as f:
                    f.create_dataset('frames', data=self.values)
            else:
                np.save(path, self.values)
            with HyperData.open(path) as source:
                self.assertEqual(source.history(), HyperData(path).history())
                for obj in (source, HyperData(path), source.load()):
                    params = obj.history()[0]['parameters']
                    self.assertEqual(params['backend'], 'numpy' if suffix == '.npy' else 'hdf5')
                    self.assertFalse(params['clip_on_load'])
                    self.assertFalse(params['repair_nans'])
                    self.assertEqual(params['axis_order'], [0, 1, 2, 3])
                    self.assertEqual(params['effective_axes'], ['Ry', 'Rx', 'Ky', 'Kx'])
                    self.assertEqual(params['axis_order_source'], 'assumed storage order')

    def test_matlab_v73_source_uses_mat_history_not_generic_hdf5_axes(self):
        path = self.path.with_suffix('.mat')
        with h5py.File(path, 'w') as f:
            f.create_dataset('scan', data=self.values)
        data = HyperData(path, mat_variable='scan')
        with HyperData.open(path, mat_variable='scan') as source:
            self.assertEqual(source.history(), data.history())
            params = source.history()[0]['parameters']
            self.assertEqual(params['backend'], 'mat')
            self.assertEqual(params['mat_variable'], 'scan')
            self.assertNotIn('axis_order_source', params)

    def test_raw_memory_order_is_tracked_for_source_and_eager_input(self):
        path = self.path.with_suffix('.raw')
        self.values.ravel(order='F').tofile(path)
        path.with_suffix('.xml').write_text(
            f'<root><raw_file filename="{path.name}"/><iom_measurements/><scan_parameters/></root>',
            encoding='utf-8',
        )
        raw = dict(raw_shape=self.values.shape, raw_dtype='uint16', raw_order='F')
        with HyperData.open(path, **raw) as source:
            self.assertEqual(source.history(), HyperData(path, **raw).history())
            for data in (HyperData(path, **raw), source.load()):
                np.testing.assert_array_equal(data.array, self.values)
                settings = data.history()[0]['parameters']
                self.assertEqual(settings['format'], 'empad_xml')
                self.assertNotIn(path.name, json.dumps(settings))
                self.assertEqual(settings['raw_shape'], list(self.values.shape))
                self.assertEqual(settings['raw_dtype'], raw['raw_dtype'])
                self.assertEqual(settings['raw_order'], 'F')

    def test_calibration_transforms_unfold_and_array_replacement(self):
        self.data.set_rq_calibration(30, mirror_axis='x')
        cropped = self.data.crop(xlim=(0, 4))
        resized = cropped.resize((3, 4), domain='real')
        folded = resized.unfold(method='serpentine').standardize().unfold(undo=True)
        self.assertEqual(self.names(folded), ['create', 'set_rq_calibration', 'crop', 'resize',
                                             'unfold', 'standardize', 'unfold'])
        self.assertEqual(folded.history()[3]['input_shape'], [4, 4, 9, 9])
        self.assertEqual(folded.history()[-1]['parameters']['method'], 'serpentine')
        self.assertTrue(folded.history()[-1]['parameters']['undo'])
        self.assertEqual(folded.history()[-1]['output_shape'], list(folded.shape))
        self.assertEqual(folded.history()[-1]['output_dtype'], str(folded.dtype))
        folded.array = self.values
        self.assertEqual(self.names(folded)[-1], 'replace_array')
        self.assertEqual(folded.history()[-1]['output_shape'], list(self.values.shape))
        self.assertEqual(folded.history()[-1]['input_shape'], [3, 4, 9, 9])

    def test_nested_processing_does_not_log_temporary_operations(self):
        values = self.data.denoise('median', window_size=(1, 3, 3), unfold_domain='real',
                                   unfold_method='serpentine')
        self.assertEqual(self.names(values), ['create', 'denoise'])
        settings = values.history()[-1]['parameters']
        self.assertEqual(settings['unfolded_shape'], [24, 9, 9])
        self.assertEqual(settings['options']['window_size'], [1, 3, 3])
        self.assertEqual(settings['method'], 'median')
        self.assertEqual(settings['unfold_method'], 'serpentine')
        self.assertEqual(self.names(self.data), ['create'])
        self.assertEqual(self.names(self.data.bin_data('real')), ['create', 'resize'])

    def test_saved_roundtrip_old_file_and_explicit_overrides(self):
        self.data.set_real_scale('nm', 1)
        processed = self.data.to_polar(output_shape=(5, 20), progress=False).rotate_dps(12, progress=False)
        processed.save(self.path)
        self.assertEqual(HyperData(self.path).history(), processed.history())
        with HyperData.open(self.path) as source:
            self.assertEqual(source.history(), processed.history())
            self.assertEqual(source.load().history(), processed.history())
            slices, block = next(source.iter_chunks(chunk_shape=2))
            self.assertEqual(self.names(block)[-1], 'select_block')
            self.assertEqual(block.history()[-1]['parameters']['bounds'], [[s.start, s.stop] for s in slices])
            self.assertEqual(block.history()[-1]['output_shape'], list(block.shape))
        override = dict(real_units='nm', real_conv_factor=2, real_origin=(4, 5))
        updated = HyperData(self.path, **override)
        self.assertEqual(self.names(updated)[-1], 'override_calibration')
        with HyperData.open(self.path, **override) as source:
            self.assertEqual(source.history(), updated.history())
        with h5py.File(self.path, 'a') as f:
            del f['metadata/processing_history']
        original = HyperData(self.path)
        self.assertEqual(self.names(original), ['load'])
        with HyperData.open(self.path) as source:
            self.assertEqual(source.history(), original.history())
        updated = HyperData(self.path, **override)
        self.assertEqual(self.names(updated), ['load', 'override_calibration'])
        self.assertEqual(updated.history()[:1], original.history())
        self.assertEqual(updated.history()[1]['parameters']['real_origin'], [4, 5])
        self.assertEqual(updated.history()[1]['parameters']['real_conv_factor'], 2)
        with HyperData.open(self.path, **override) as source:
            self.assertEqual(source.history(), updated.history())
            self.assertEqual(source.load().history(), updated.history())

    def test_streamed_history_survives_file_chain_and_does_not_include_tile_steps(self):
        raw = self.path.with_suffix('.npy')
        np.save(raw, self.values)
        with HyperData.open(raw) as source:
            source.clip(5, destination=self.path, chunk_shape=1, progress=False)
            self.assertEqual(self.names(source), ['load'])
            self.assertNotIn(str(raw), json.dumps(source.history()))
        with HyperData.open(self.path) as source:
            source.resize((3, 5), 'real', destination=self.output, progress=False)
        with HyperData.open(self.output) as source:
            source.normalize(destination=self.path, chunk_shape=2, overwrite=True, progress=False)
        with HyperData.open(self.path) as source:
            source.alignment(r_center=3, destination=self.output, chunk_shape=1, overwrite=True,
                             return_diagnostics=True, progress=False)
        with HyperData.open(self.output) as source:
            source.to_polar(output_shape=(4, 16), destination=self.path, overwrite=True, progress=False)
        result = HyperData(self.path)
        self.assertEqual(self.names(result), ['load', 'clip', 'resize', 'normalize', 'alignment', 'to_polar'])
        self.assertTrue(all(s['streamed'] for s in result.history()[1:]))
        self.assertEqual(result.history()[-1]['input_shape'], [3, 5, 9, 9])
        self.assertEqual(result.history()[-1]['output_shape'], [3, 5, 4, 16])
        self.assertEqual(result.history()[-2]['parameters']['r_center'], 3)
        self.assertNotIn(str(self.path), json.dumps(result.history()))

    def test_one_pass_alignment_history_counts_last_block(self):
        values = np.zeros((2, 3, 11, 13))
        values[..., 5, 6] = 1
        values[-1, -1] = 0
        data = HyperData(values)
        data.save(self.path)
        with HyperData.open(self.path) as source:
            source.alignment(r_center=3, destination=self.output, chunk_shape=1, progress=False)
        readback = HyperData(self.output)
        settings = readback.history()[-1]['parameters']
        self.assertEqual(settings, data.alignment(r_center=3, progress=False).history()[-1]['parameters'])
        self.assertEqual(settings['initial_missing_fit_count'], 1)
        self.assertEqual(settings['missing_fit_count'], 1)
        self.assertEqual(settings['valid_fit_count'], 5)

    def test_invalid_saved_history_is_not_silently_fabricated(self):
        self.data.save(self.path)
        for corrupt in ('bad data', '{"version":1,"steps":[]}', '{"version":2}'):
            with h5py.File(self.path, 'a') as f:
                f['metadata/processing_history'][()] = corrupt
            with self.assertRaisesRegex(ValueError, 'processing_history'):
                HyperData(self.path)
            with self.assertRaisesRegex(ValueError, 'processing_history'), HyperData.open(self.path):
                self.fail('Source accepted invalid history.')
