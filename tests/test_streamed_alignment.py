"""Scan-wide alignment must not depend on the storage layout or tile boundaries."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import fourdenoise as fd
import fourdenoise_alignment as alignment
from fourdenoise_streaming import _stream_transform_plan


class StreamedAlignmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'input.4denoise'
        self.output = self.path.with_name('aligned.4denoise')
        y, x = np.indices((25, 31))
        locations = [(12, 15), (11, 13), (13, 16), (12, 15), (14, 15), (10, 19)]
        self.disks = np.stack([10 + 50 * ((y - cy)**2 + (x - cx)**2 <= 3**2)
                               for cy, cx in locations]).reshape(2, 3, 25, 31).astype(np.uint16)

    def prepare(self, values):
        data = fd.HyperData(values, real_units='nm', real_conv_factor=(1.5, -0.25),
                            real_origin=(3, 4), reciprocal_units='mrad', reciprocal_conv_factor=0.2)
        data.set_rq_calibration(rotation_deg=37, mirror_axis='x')
        data.save(self.path, overwrite=True)
        return data

    def compare(self, data, memory=1, **kwargs):
        reference = data.alignment(progress=False, **kwargs)
        with fd.HyperData.open(self.path) as source:
            with patch.object(source, 'load', side_effect=AssertionError('No eager source')):
                output = source.alignment(destination=self.output, working_memory_mb=memory,
                                          chunk_shape=1, overwrite=True, progress=False, **kwargs)
            self.assertFalse(source.closed)
        actual = fd.HyperData(output)
        np.testing.assert_allclose(actual.array, reference.array, atol=1e-7)
        self.assertEqual(reference.dtype, actual.dtype)
        self.assertEqual(actual.real_origin, data.real_origin)
        np.testing.assert_array_equal(actual.rq_calibration.matrix, data.rq_calibration.matrix)
        beam = actual.center_beam_metadata
        self.assertEqual(beam.keys(), reference.center_beam_metadata.keys())
        for key, value in reference.center_beam_metadata.items():
            if isinstance(value, str):
                self.assertEqual(beam[key], value)
            else:
                np.testing.assert_allclose(beam[key], value, atol=1e-10, err_msg=key)
        np.testing.assert_array_equal(data.array, fd.HyperData(self.path).array)
        return actual

    def test_disk_common_crop_includes_displacement_in_last_tile(self):
        data = self.prepare(self.disks)
        actual = self.compare(data, method='disk', r_center=3, search_radius=5, iterations=2)
        # The last disk is close to the permitted search boundary. The
        # neighborhood for its subpixel fit must not be truncated by that gate.
        self.assertEqual(actual.pattern_shape, (21, 23))
        np.testing.assert_allclose(actual.center_beam_metadata['center_px'], (10, 11), atol=0.1)
        self.assertEqual(actual.center_beam_metadata['valid_fit_count'], 6)
        for pattern in actual.array.reshape(-1, 21, 23):
            np.testing.assert_allclose(pattern, actual.array[0, 0], atol=1e-5)

    def test_labeled_file_to_rotated_annular_image_stays_in_scan_order(self):
        raw = self.path.with_name('microscope.h5')
        y, x = np.indices((25, 31))
        weights = np.array([[2, 4, 6], [14, 12, 10]])
        values = np.zeros((2, 3, 25, 31), dtype=np.float32)
        for iy, ix in np.ndindex(weights.shape):
            cy, cx = 12 + iy, 14 + ix
            values[iy, ix] = 100 * ((y - cy)**2 + (x - cx)**2 <= 2**2)
            values[iy, ix, cy, cx + 6] = weights[iy, ix]
        with h5py.File(raw, 'w') as h5:
            dataset = h5.create_dataset('scan', data=values.transpose(1, 0, 3, 2))
            for axis, name in zip(dataset.dims, ('Rx', 'Ry', 'Qx', 'Qy')):
                axis.label = name
        scale = dict(real_units='nm', real_conv_factor=(0.5, 2), real_origin=(5, 6),
                     reciprocal_units='mrad', reciprocal_conv_factor=0.2)
        steps = [
            ('alignment', dict(method='disk', r_center=2, search_radius=2)),
            ('to_polar', dict(r_max=10, output_shape=(11, 72))),
            ('resize', dict(domain='reciprocal', shape=(21, 144), method='linear')),
            ('rotate_dps', dict(angle=90, order=1)),
            ('to_cartesian', dict(output_shape='original')),
        ]
        reference = fd.HyperData(values, **scale)
        last = raw
        for i, (operation, kwargs) in enumerate(steps):
            if operation != 'resize':
                kwargs['progress'] = False
            reference = getattr(reference, operation)(**kwargs)
            with fd.HyperData.open(last, **(scale if i == 0 else {})) as source:
                with patch.object(source, 'load', side_effect=AssertionError('eager read')):
                    last = getattr(source, operation)(
                        destination=raw.with_name(f'{operation}.4denoise'), working_memory_mb=2,
                        **dict(kwargs, progress=False),
                    )
            info = fd.HyperData.inspect(last)
            self.assertEqual(info['effective_axes'], reference.axis_names)
        actual = fd.HyperData(last)
        np.testing.assert_allclose(actual.array, reference.array, atol=1e-5)
        self.assertEqual(actual.axis_names, ('Ry', 'Rx', 'Ky', 'Kx'))
        self.assertEqual(actual.real_origin, (5, 6))
        self.assertEqual(actual.real_conv_factor, (.5, 2))
        self.assertAlmostEqual(actual.reciprocal_conv_factor, .2)
        self.assertAlmostEqual(actual.center_beam_metadata['radius_calibrated'], .4)
        # This independent point check catches a shared transposition or sign error.
        cy, cx = np.rint(actual.center_beam_metadata['center_px']).astype(int)
        np.testing.assert_allclose(actual.array[..., cy - 6, cx], weights, atol=1e-4)
        with fd.HyperData.open(last) as source:
            image = source.virtual_image((1.1, 1.3), show=False, working_memory_mb=2)
        np.testing.assert_allclose(image.array, reference.virtual_image((1.1, 1.3), show=False).array)
        self.assertEqual(image.origin, (5, 6))
        np.testing.assert_allclose(image.array / image.array[0, 0], weights / 2, atol=1e-5)

    def test_scan_wide_radius_fit_once_and_explicit_reference(self):
        data = self.prepare(self.disks.reshape(6, 25, 31))
        for template, ref in [('negative_trench', data.array[0]), ('disk', None), ('gaussian', None)]:
            with self.subTest(template=template):
                actual = self.compare(data, method='disk', fit_radius=True, search_radius=5,
                                      radius_range=(2.5, 3.5), radius_step=0.5, template=template,
                                      radius_reference_dp=ref, enforce_square=True)
                self.assertEqual(actual.shape[1], actual.shape[2])
                self.assertTrue(actual.center_beam_metadata['radius_fit_requested'])
                if ref is not None:
                    self.assertEqual(actual.center_beam_metadata['radius_px'], 3)

    def test_radius_diagnostics_use_actual_samples_on_both_backends(self):
        data = self.prepare(self.disks)
        for radii, step, bounds, position in [
                ((3, 4), 1, (3, 4), 'lower'),
                ((2, 3.5), 1, (2, 3), 'upper'),
                ([4, 2, 3], 1, (2, 4), 'interior'),
                ((3, 3.2), 1, (3, 3), 'single')]:
            with self.subTest(radii=radii):
                aligned = self.compare(
                    data, method='disk', radius_reference_dp=self.disks[0, 0],
                    search_radius=5, radius_range=radii, radius_step=step,
                )
                beam = aligned.center_beam_metadata
                self.assertEqual(beam['radius_px'], 3)
                self.assertEqual(beam['radius_fit_position'], position)
                np.testing.assert_array_equal(beam['radius_sample_bounds_px'], bounds)
        fixed = data.alignment(method='disk', r_center=3, progress=False)
        self.assertNotIn('radius_fit_position', fixed.center_beam_metadata)

    def test_subpixel_template_centers_with_high_constant_background(self):
        y, x = np.ogrid[:45, :52]
        location = (21.35, 26.7)
        r = np.hypot(y - location[0], x - location[1])
        for template in ('disk', 'negative_trench', 'gaussian'):
            with self.subTest(template=template):
                if template == 'gaussian':
                    image = np.exp(-0.5 * (r / 2.5)**2)
                else:
                    image = 0.5 * (1.0 + np.tanh((5.0 - r) / 0.65))
                data = self.prepare(np.stack((image, image + 1e9)))
                actual = self.compare(
                    data, method='disk', template=template, center=(22, 25.5), search_radius=4,
                    fit_radius=True, radius_range=(4, 6), radius_step=0.5,
                    radius_reference_dp=image + 1e9, memory=4,
                )
                info = actual.center_beam_metadata
                np.testing.assert_allclose(info['reference_center_px'], location, atol=0.08)
                np.testing.assert_allclose(info['initial_mean_fit_center_px'], location, atol=0.08)
                np.testing.assert_allclose(info['initial_std_fit_center_px'], 0, atol=1e-6)
                self.assertEqual(info['valid_fit_count'], 2)

    def test_quadratic_refinement_rejects_saddles_plateaus_and_bad_neighbors(self):
        y, x = np.mgrid[-1:2, -1:2]
        patch = 1.0 - 0.2*(y-0.3)**2 - 0.3*(x+0.4)**2 - 0.1*(y-0.3)*(x+0.4)
        np.testing.assert_allclose(alignment._quadratic_peak(patch), (0.3, -0.4), atol=1e-12)
        for bad in (x**2 - y**2, np.ones((3, 3)), np.full((3, 3), np.nan),
                    -(x - 2.0)**2 - y**2, np.ones((2, 3))):
            self.assertIsNone(alignment._quadratic_peak(bad))

    def test_disk_remeasures_when_center_cache_would_exceed_budget(self):
        data = self.prepare(self.disks)
        plan = _stream_transform_plan(data.shape, data.dtype, data.pattern_shape, 1,
                                      extra_bytes_per_pixel=128)
        workspace = 96 * (25 + 7) * (31 + 7)
        memory = (plan['fixed_bytes'] + plan['pattern_bytes'] + workspace + 1) / 1024**2
        original = alignment._DiskMatcher.fit
        with patch.object(alignment._DiskMatcher, 'fit', autospec=True, side_effect=original) as fit:
            self.compare(data, memory=memory, method='disk', r_center=3, search_radius=5)
            # Two eager fits per pattern (initial, final), three on disk.
            self.assertEqual(fit.call_count, 5 * 6)

    def test_com_keeps_target_across_local_subpixel_refinements(self):
        y, x = np.indices((25, 31))
        centers = [(10.56, 14.3), (12.15, 13.8), (11.1, 16.4)]
        array = np.stack([np.exp(-((y - cy)**2 + (x - cx)**2) / 2) for cy, cx in centers])
        data = self.prepare(array.astype(np.float32))
        data.center_beam_metadata = dict(center_px=(11.25, 14.75), shape=(25, 31))
        data.save(self.path, overwrite=True)
        actual = self.compare(data, method='com', r_center=7, iterations=2)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual.center_beam_metadata['center_px'], (11.25, 14.75))
        np.testing.assert_allclose(actual.center_beam_metadata['mean_fit_center_px'], (11.25, 14.75),
                                   atol=1e-4)

    def test_missing_beam_is_not_a_corner_and_invalid_scans_are_not_published(self):
        self.disks[0, 0] = 0
        data = self.prepare(self.disks)
        for method in ('disk', 'com'):
            actual = self.compare(data, method=method, r_center=6 if method == 'com' else 3)
            self.assertEqual(actual.center_beam_metadata['missing_fit_count'], 1)
            self.assertEqual(actual.center_beam_metadata['valid_fit_count'], 5)
            self.assertGreater(min(actual.pattern_shape), 15)
            np.testing.assert_array_equal(actual.array[0, 0], 0)
        self.prepare(np.zeros_like(self.disks))
        self.output.write_bytes(b'prior result')
        with fd.HyperData.open(self.path) as source:
            for method in ('com', 'disk'):
                with self.assertRaisesRegex(ValueError, 'valid beam'):
                    source.alignment(method=method, destination=self.output, overwrite=True, progress=False)
                self.assertEqual(self.output.read_bytes(), b'prior result')

    def test_invalid_arguments_before_sampling(self):
        data = self.prepare(self.disks)
        for options in (dict(r_center=-1), dict(iterations=1.2), dict(center=(3, 31)),
                        dict(search_radius=np.nan), dict(method='com', fit_radius=True),
                        dict(method='disk', radius_step=1e-12, radius_range=(2, 6)),
                        dict(method='disk', template='gaussian', gaussian_sigma=1, fit_radius=True)):
            with self.assertRaises(ValueError):
                data.alignment(progress=False, **options)
        with fd.HyperData.open(self.path) as source:
            with self.assertRaisesRegex(ValueError, 'too small'):
                source.alignment(method='disk', working_memory_mb=.0001, destination=self.output)
            with self.assertRaisesRegex(ValueError, 'radius_operation'):
                source.alignment(method='disk', fit_radius=True, radius_operation='median',
                                 destination=self.output, progress=False)
            self.assertFalse(self.output.exists())
