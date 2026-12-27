"""Exact undo without unnecessary copies of preserved tensor values."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fourdenoise as fd


class UnfoldMemoryTests(unittest.TestCase):
    def setUp(self):
        self.original = np.arange(5 * 7 * 4 * 6, dtype=np.int16).reshape(5, 7, 4, 6)
        self.data = fd.HyperData(self.original)

    def test_changes_to_saved_calibration_require_folding_first(self):
        stack = self.data.unfold('real')
        with self.assertRaisesRegex(ValueError, 'undo=True'):
            stack.set_rq_calibration(43)
        with self.assertRaisesRegex(ValueError, 'undo=True'):
            stack.set_reciprocal_scale('mrad', 1)
        with self.assertRaisesRegex(ValueError, 'undo=True'):
            stack.set_real_scale('nm', 2)
        with tempfile.TemporaryDirectory() as temp:
            saved = Path(temp) / 'stack.4denoise'
            stack.save(saved)
            for load in (fd.HyperData, fd.HyperData.inspect):
                with self.assertRaisesRegex(ValueError, 'undo=True'):
                    load(saved, real_units='nm', real_conv_factor=2)
            with self.assertRaisesRegex(ValueError, 'undo=True'):
                with fd.HyperData.open(saved, real_units='nm', real_conv_factor=2):
                    self.fail("Overriding unfolded calibration should fail before reading.")
        np.testing.assert_array_equal(stack.unfold(undo=True).array, self.original)

    def test_unfolded_scan_images_do_not_masquerade_as_detector_frames(self):
        images = self.data.unfold('reciprocal')
        background = np.zeros(images.shape[-2:])
        with self.assertRaisesRegex(ValueError, 'unfold'):
            images.remove_bg(background)
        with self.assertRaisesRegex(ValueError, 'unfold'):
            images.resize((2, 2), domain='reciprocal')
        with tempfile.TemporaryDirectory() as temp:
            saved, out = Path(temp) / 'images.4denoise', Path(temp) / 'out.4denoise'
            images.save(saved)
            with fd.HyperData.open(saved) as source:
                self.assertEqual(source.axis_names, ('Ky*Kx', 'Ry', 'Rx'))
                with self.assertRaisesRegex(ValueError, 'unfold'):
                    next(source.iter_chunks(2))
                with self.assertRaisesRegex(ValueError, 'unfold'):
                    source.resize((2, 2), 'reciprocal', destination=out)
                with self.assertRaisesRegex(ValueError, 'unfold'):
                    source.remove_bg(background, destination=out)
                self.assertFalse(out.exists())
                source.clip(a_min=10, destination=out, progress=False)
            restored = fd.HyperData(out).unfold(undo=True)
            np.testing.assert_array_equal(restored.array, np.maximum(self.original, 10))

    def test_roundtrip_restores_detector_geometry_for_all_layouts(self):
        beam = fd._center_beam_metadata_from_pixels(1, (1.2, 3.1), (4, 6))
        data = fd.HyperData(self.original, real_units='nm', real_conv_factor=(2, -3),
                            real_origin=(5, 6), center_beam_metadata=beam)
        data.set_rq_calibration(17, 'x')
        for domain, method in [('real', 'hilbert'), ('reciprocal', 'morton'),
                               ('both', 'morton'), ('real', 'coordinate_aligned')]:
            with self.subTest(domain=domain, method=method):
                unfolded = data.unfold(domain, method, warn_on_crop=False)
                restored = unfolded.unfold(undo=True)
                np.testing.assert_array_equal(restored.array, self.original)
                self.assertEqual(restored.center_beam_metadata, beam)
                self.assertEqual(restored.real_origin, data.real_origin)
                self.assertEqual(restored.rq_calibration.to_dict(), data.rq_calibration.to_dict())
                if unfolded.axis_names[-2:] != ('Ky', 'Kx'):
                    self.assertIsNone(unfolded.center_beam_metadata)
                    with self.assertRaisesRegex(ValueError, 'unfold'):
                        unfolded.get_dp()
                    with self.assertRaisesRegex(ValueError, 'unfold'):
                        unfolded.get_ewpc()

    def test_nonpreserving_crop_uses_actual_origin_and_detector_center(self):
        beam = fd._center_beam_metadata_from_pixels(1, (1.2, 3.1), (4, 6))
        data = fd.HyperData(self.original, real_units='nm', real_conv_factor=(2, -3),
                            real_origin=(5, 6), center_beam_metadata=beam)
        actual = data.unfold('both', 'morton', preserve_excess=False, warn_on_crop=False).unfold(undo=True)
        expected = data.crop(ylim=(0, 4), xlim=(1, 5), kylim=(0, 4), kxlim=(1, 5),
                             real_limit_units='pixels')
        np.testing.assert_array_equal(actual.array, expected.array)
        self.assertEqual(actual.real_origin, (5, 3))
        self.assertEqual(actual.center_beam_metadata, expected.center_beam_metadata)

    def test_resize_restores_original_or_resampled_calibration_as_requested(self):
        data = fd.HyperData(self.original[:, :, :4, :4], reciprocal_units='mrad',
                            reciprocal_conv_factor=0.2)
        for keep in (True, False):
            unfolded = data.unfold('reciprocal', 'morton', curve_shape_strategy='resize',
                                   resize_side=8, preserve_original=keep)
            restored = unfolded.unfold(undo=True)
            self.assertEqual(restored.shape[-2:], (4, 4) if keep else (8, 8))
            self.assertAlmostEqual(restored.reciprocal_conv_factor, 0.2 if keep else 0.1)

    def test_unfolded_transformed_axes_persist_on_disk_and_in_headers(self):
        for transformed, names in [(self.data.to_polar(progress=False), ('Kr', 'Ktheta')),
                                   (self.data.get_ewpc(), ('Cy', 'Cx'))]:
            for domain in ('real', 'reciprocal'):
                axes = ('Ry*Rx', *names) if domain == 'real' else ('*'.join(names), 'Ry', 'Rx')
                unfolded = transformed.unfold(domain)
                self.assertEqual(unfolded.axis_names, axes)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'stack.4denoise'
                    unfolded.save(path)
                    self.assertEqual(fd.HyperData.inspect(path)['effective_axes'], axes)
                    with fd.HyperData.open(path) as source:
                        self.assertEqual(source.axis_names, axes)
                        if domain == 'reciprocal':
                            with self.assertRaisesRegex(ValueError, 'unfold'):
                                source.get_dp()
                        restored = source.load().unfold(undo=True)
                np.testing.assert_array_equal(restored.array, transformed.array)
                self.assertEqual(restored.axis_names, transformed.axis_names)
                self.assertEqual(restored.polar_metadata, transformed.polar_metadata)
                self.assertEqual(restored.cepstral_metadata, transformed.cepstral_metadata)

    def test_both_domain_crop_preserves_only_excluded_values(self):
        unfolded, meta = self.data.unfold(
            domain='both', method='morton', return_metadata=True,
        )
        self.assertEqual(meta['excess_values_encoding'], 'separated_domains')
        self.assertIsInstance(meta['excess_values'], dict)
        self.assertLess(meta['preserved_values_nbytes'], self.original.nbytes)
        self.assertEqual(
            meta['preserved_values_nbytes'] + unfolded.array.nbytes,
            self.original.nbytes,
        )
        np.testing.assert_array_equal(unfolded.unfold(undo=True).array, self.original)

    def test_compatible_square_needs_no_excess_values(self):
        data = fd.HyperData(np.arange(4 ** 4).reshape((4,) * 4))
        unfolded, meta = data.unfold(
            domain='both', method='morton', return_metadata=True,
        )
        self.assertEqual(meta['preserved_values_nbytes'], 0)
        np.testing.assert_array_equal(unfolded.unfold(undo=True).array, data.array)

    def test_shape_preserving_results_share_read_only_payload(self):
        unfolded = self.data.unfold(method='hilbert')
        clipped = unfolded.clip(a_min=10)
        self.assertIsNot(clipped.unfold_metadata, unfolded.unfold_metadata)
        original_values = unfolded.unfold_metadata['excess_values']
        clipped_values = clipped.unfold_metadata['excess_values']
        self.assertTrue(np.shares_memory(original_values, clipped_values))
        self.assertFalse(clipped_values.flags.writeable)
        with self.assertRaises(ValueError):
            clipped_values[0, 0, 0] = 0
        np.testing.assert_array_equal(
            clipped.unfold(undo=True).array[0, 0],
            self.original[0, 0],
        )

        independent = unfolded.copy()
        self.assertFalse(np.shares_memory(
            independent.unfold_metadata['excess_values'], original_values,
        ))

    def test_legacy_full_tensor_metadata_can_still_be_undone(self):
        unfolded, meta = self.data.unfold(
            domain='both', method='morton', return_metadata=True,
        )
        legacy = deepcopy(meta)
        legacy['excess_values'] = self.original.copy()
        legacy['excess_values_encoding'] = 'full_tensor'
        np.testing.assert_array_equal(
            unfolded.unfold(undo=True, metadata=legacy).array, self.original,
        )

    def test_v1_full_tensor_saved_metadata_migrates(self):
        unfolded, meta = self.data.unfold(
            domain='both', method='morton', return_metadata=True,
        )
        legacy = deepcopy(meta)
        legacy['excess_values'] = self.original.copy()
        legacy['excess_values_encoding'] = 'full_tensor'
        legacy.pop('preserved_values_nbytes')
        unfolded.unfold_metadata = legacy
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'v1.4denoise'
            unfolded.save(path)
            with h5py.File(path, 'r+') as file:
                file.attrs['format_version'] = '1.0'
            loaded = fd.HyperData(path)
        self.assertEqual(
            loaded.unfold_metadata['preserved_values_nbytes'],
            self.original.nbytes,
        )
        np.testing.assert_array_equal(loaded.unfold(undo=True).array, self.original)

    def test_separated_excess_survives_save_and_load(self):
        unfolded = self.data.unfold(domain='both', method='morton')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'unfolded.4denoise'
            unfolded.save(path)
            loaded = fd.HyperData(path)
        self.assertEqual(
            loaded.unfold_metadata['excess_values_encoding'],
            'separated_domains',
        )
        np.testing.assert_array_equal(loaded.unfold(undo=True).array, self.original)

    def test_preserve_original_is_explicit_and_shared_only_in_derived_results(self):
        unfolded, meta = self.data.unfold(
            method='hilbert', curve_shape_strategy='resize',
            preserve_original=True, return_metadata=True,
        )
        self.assertEqual(meta['preserved_values_nbytes'], self.original.nbytes)
        self.assertFalse(np.shares_memory(meta['original_values'], self.original))
        self.assertFalse(meta['original_values'].flags.writeable)
        clipped = unfolded.clip(a_min=10)
        self.assertTrue(np.shares_memory(
            clipped.unfold_metadata['original_values'], meta['original_values'],
        ))
        np.testing.assert_array_equal(unfolded.unfold(undo=True).array, self.original)


if __name__ == '__main__':
    unittest.main()
