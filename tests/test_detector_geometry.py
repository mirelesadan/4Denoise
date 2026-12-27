"""Analytic checks on beam geometry, pixel pivots and annular integration."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from matplotlib import pyplot as plt
import numpy as np
from scipy import ndimage

from fourdenoise import HyperData, RQCalibration, makeFourierCoords


class DetectorGeometryTests(unittest.TestCase):
    def setUp(self):
        values = np.zeros((2, 3, 33, 33), dtype=np.uint16)
        values[..., 16, 24] = 100
        self.data = HyperData(
            values, reciprocal_units='mrad', reciprocal_conv_factor=0.25,
            center_beam_metadata=dict(center_px=(16, 18), shape=(33, 33), radius_px=1),
        )

    def test_displaced_beam_and_explicit_midpoint(self):
        for center, expected, signal in [(None, (16, 18), 100),
                                         ('midpoint', (16, 16), 0),
                                         ((16, 19), (16, 19), 100)]:
            with self.subTest(center=center):
                image = self.data.virtual_image((1.25, 1.75), center=center, show=False)
                np.testing.assert_array_equal(image.array, signal)
                masked = self.data.apply_mask(5, 7, center=center)
                np.testing.assert_array_equal(masked.array.sum(axis=(-2, -1)), signal)
                score = self.data.get_braggness((5, 7), center=center, top_pixels=1)
                self.assertEqual(tuple(score.metadata['center']), expected)
                self.assertEqual(self.data.get_dp(0, 0)._peak_search_center(center), expected)
                polar = self.data.to_polar(center=center, progress=False)
                self.assertEqual(polar.polar_metadata['center'], expected)

    def test_polar_reconstruction_recovers_only_supported_beam_geometry(self):
        options = dict(output_shape=(13, 72), r_max=12, progress=False)
        polar = self.data.to_polar(**options)
        self.assertIsNone(polar.center_beam_metadata)
        rotated = polar.rotate_dps(90, order=1, progress=False)
        restored = rotated.to_cartesian(output_shape='original', progress=False)
        beam = restored.center_beam_metadata
        self.assertEqual(beam['center_px'], (16, 18))
        self.assertEqual(beam['radius_px'], 1)
        self.assertEqual(beam['radius_calibrated'], .25)
        self.assertEqual(beam['source'], 'polar_reconstruction')
        np.testing.assert_allclose(restored.array[..., 10, 18], 100, atol=1e-5)
        scaled = rotated.to_cartesian(output_shape=(48, 56), progress=False)
        self.assertEqual(scaled.center_beam_metadata['center_px'], (23.5, 27.5))
        self.assertEqual(scaled.center_beam_metadata['radius_px'], 2)
        self.assertEqual(scaled.center_beam_metadata['radius_calibrated'], .25)
        edge = polar.to_cartesian(center=(0, 0), progress=False)
        self.assertEqual(edge.center_beam_metadata['center_px'], (0, 0))
        self.assertNotIn('radius_px', edge.center_beam_metadata)
        sector = polar.crop(kxlim=(0, 71.9999), reciprocal_limit_units='pixels')
        with self.assertRaisesRegex(ValueError, '360'):
            sector.rotate_dps(90, progress=False)
        for partial in (sector, polar.crop(kylim=(2, 12), reciprocal_limit_units='pixels'),
                        self.data.to_polar(center='midpoint', **options)):
            self.assertIsNone(partial.to_cartesian(progress=False).center_beam_metadata)

    def test_polar_roundtrip_does_not_invent_calibration_or_a_beam(self):
        data = HyperData(self.data.array)
        result = data.to_polar(progress=False).to_cartesian(progress=False)
        self.assertIsNone(result.reciprocal_units)
        self.assertIsNone(result.reciprocal_conv_factor)
        self.assertIsNone(result.center_beam_metadata)
        with self.assertRaisesRegex(ValueError, 'calibr'):
            result.virtual_image((2, 6), detector_units='calibrated', show=False)

    def test_annuli_do_not_double_count_boundaries(self):
        data = self.data
        below = data.virtual_image((0, 6), detector_units='pixels', show=False)
        above = data.virtual_image((6, 7), detector_units='pixels', show=False)
        np.testing.assert_array_equal(below.array + above.array, 100)
        for inclusive, expected in [(False, 0), (True, 100)]:
            image = data.virtual_image((0, 6), detector_units='pixels', show=False,
                                       include_outer=inclusive)
            np.testing.assert_array_equal(image.array, expected)
            np.testing.assert_array_equal(data.apply_mask(0, 6, include_outer=inclusive)
                                          .array[..., 16, 24], expected)
            score = data.get_braggness((0, 6), top_pixels=1, include_outer=inclusive)
            np.testing.assert_array_equal(score.score > 0, inclusive)

    def test_decimal_radii_select_the_same_rim_as_integer_pixels(self):
        data = self.data.set_reciprocal_scale('mrad', 0.1)
        for radius, expected in ((0.6, 100), (0.599999, 0)):
            image = data.virtual_image((0, radius), include_outer=True, show=False)
            np.testing.assert_array_equal(image.array, expected)
            disk = data.virtual_image(centers=(0, 0.2), radius=radius, show=False)
            np.testing.assert_array_equal(disk.array, expected)
            _, beam_mask = data.block_direct_beam(radius=radius, return_mask=True)
            self.assertEqual(beam_mask[16, 24], bool(expected))
        data.center_beam_metadata = dict(center_px=(16, 18), radius_calibrated=0.6)
        _, beam_mask = data.block_direct_beam(beam_units='pixels', return_mask=True)
        self.assertTrue(beam_mask[16, 24])

    def test_calibrated_centers_and_pixel_centers_match(self):
        data = self.data
        data.center_beam_metadata = dict(center_calibrated=(0, 0.5), radius_px=1)
        self.assertEqual(data.get_dp(0, 0)._peak_search_center(None), (16, 18))
        np.testing.assert_array_equal(data.virtual_image((1.25, 1.75), show=False).array, 100)
        np.testing.assert_array_equal(
            data.virtual_image(centers=(0, 2), radius=0.1, show=False).array, 100,
        )
        _, mask = data.block_direct_beam(return_mask=True)
        self.assertTrue(mask[16, 18])
        _, mask = data.block_direct_beam(center='midpoint', return_mask=True)
        self.assertTrue(mask[16, 16])
        self.assertFalse(mask[16, 18])

    def test_recalibration_preserves_pixel_centers_and_radii(self):
        data = self.data
        data.center_beam_metadata = dict(
            center_calibrated=(0.25, 0.5), radius_calibrated=1.0, shape=(33, 33),
        )
        options = dict(reciprocal_units='new', reciprocal_conv_factor=0.5)
        with tempfile.TemporaryDirectory() as temp:
            saved = Path(temp) / 'calibration.4denoise'
            data.save(saved)
            eager = HyperData(saved, **options)
            with HyperData.open(saved, **options) as source:
                loaded = source.load()
            self.assertEqual(HyperData.inspect(saved, **options)['center_px'], (15, 18))
            self.assertEqual(eager.center_beam_metadata, loaded.center_beam_metadata)

        dp = data.get_dp(0, 1).set_scale('new', 0.5)
        self.assertNotIn('center_px', data.center_beam_metadata)
        data.set_reciprocal_scale('new', 0.5)
        for value in (data, dp, eager, loaded):
            beam = value.center_beam_metadata
            self.assertEqual(beam['center_px'], (15, 18))
            self.assertEqual(beam['radius_px'], 4)
            self.assertEqual(beam['center_calibrated'], (0.5, 1))
            self.assertEqual(beam['radius_calibrated'], 2)
            self.assertEqual(beam['calibrated_units'], 'new')
        dp.clear_scale()
        data.clear_reciprocal_scale()
        self.assertEqual(dp.center_beam_metadata, data.center_beam_metadata)
        self.assertEqual(dp.center_beam_metadata, dict(
            center_px=(15, 18), radius_px=4, shape=(33, 33),
        ))

    def test_flip_changes_locations_but_not_spreads(self):
        beam = dict(center_px=(11.2, 13), mean_fit_center_px=(11, 13.4),
                    std_fit_center_px=(0.2, 0.3))
        flipped = HyperData(self.data.array, center_beam_metadata=beam, flip_axis=(2, 3))
        info = flipped.center_beam_metadata
        np.testing.assert_allclose(info['center_px'], (20.8, 19))
        np.testing.assert_allclose(info['mean_fit_center_px'], (21, 18.6))
        self.assertEqual(info['std_fit_center_px'], (0.2, 0.3))
        self.assertEqual(beam['center_px'], (11.2, 13))

    def test_prevent_invalid_or_transformed_scale_overrides(self):
        dp = self.data.get_dp(0, 0)
        for bad in (True, np.bool_(True), '3', np.inf, np.nan, 0, -1):
            with self.assertRaises(ValueError):
                dp.set_scale('mrad', bad)
        self.assertEqual(dp.conv_factor, 0.25)
        polar = self.data.to_polar(progress=False)
        with self.assertRaisesRegex(ValueError, 'Cartesian'):
            polar.set_reciprocal_scale('mrad', 4)
        with self.assertRaisesRegex(ValueError, 'Cartesian'):
            polar.get_dp(0, 0).clear_scale()

    def test_stale_metadata_is_not_a_silent_fallback(self):
        data = self.data
        data.center_beam_metadata['shape'] = (45, 37)
        for op in (lambda c: data.virtual_image((1, 3), center=c, show=False),
                   lambda c: data.to_polar(center=c, progress=False),
                   lambda c: data.apply_mask(4, center=c),
                   lambda c: data.get_dp(0, 0)._peak_search_center(c)):
            with self.assertRaisesRegex(ValueError, 'stale'):
                op(None)
            op('midpoint')
            with self.assertRaisesRegex(ValueError, 'center'):
                op('other')

    def test_eager_and_file_backed_share_the_displaced_origin(self):
        with tempfile.TemporaryDirectory() as temp:
            path, out = Path(temp) / 'scan.4denoise', Path(temp) / 'polar.4denoise'
            self.data.save(path)
            with HyperData.open(path) as source:
                np.testing.assert_array_equal(source.virtual_image((1.25, 1.75), show=False).array, 100)
                source.to_polar(destination=out, chunk_shape=(1, 1), progress=False)
            polar = HyperData(out)
            self.assertEqual(polar.polar_metadata['center'], (16, 18))
            np.testing.assert_allclose(polar.array, self.data.to_polar(progress=False).array)
            with HyperData.open(out) as source:
                opts = dict(annulus=(1.25, 1.75), theta_range=(320, 30),
                            polar_weighting='area', show=False)
                np.testing.assert_allclose(source.virtual_image(**opts).array,
                                           polar.virtual_image(**opts).array)

    def test_uniform_disk_and_partial_sector_area_do_not_depend_on_sampling(self):
        data = HyperData(np.ones((1, 1, 39, 43)))
        for shape in ((6, 7), (11, 32), (33, 77)):
            polar = data.to_polar(output_shape=shape, r_max=16, progress=False)
            for angles, fraction in [(None, 1), ((0, 360), 1), ((335, 35), 1 / 6),
                                     ((60, 240), 0.5)]:
                with self.subTest(shape=shape, angles=angles):
                    image = polar.virtual_image((3.25, 8.5), polar_weighting='area',
                                                 theta_range=angles, show=False)
                    expected = np.pi * (8.5 ** 2 - 3.25 ** 2) * fraction
                    np.testing.assert_allclose(image.array, expected, atol=1e-10)
            np.testing.assert_allclose(polar.virtual_image(
                (0, 16), polar_weighting='area', show=False).array, np.pi * 16 ** 2)
            np.testing.assert_array_equal(polar.virtual_image(
                (0, 17), show=False).array, np.prod(shape))

    def test_cropped_polar_area_never_extends_beyond_saved_support(self):
        polar = HyperData(np.ones((1, 1, 33, 33))).to_polar(
            output_shape=(17, 36), r_max=16, progress=False,
        ).crop(kylim=(2, 10), kxlim=(3, 12))
        # Samples at 30..110 degrees cover the cropped support [30, 120).
        options = dict(annulus=(0, 16), polar_weighting='area', show=False)
        for angles, width in [((20, 40), 10), ((117, 149), 3),
                              ((115, 45), 20), ((0, 360), 90)]:
            result = polar.virtual_image(theta_range=angles, **options)
            np.testing.assert_allclose(result.array, np.pi * (9.5**2 - 1.5**2) * width / 360)
        with self.assertRaisesRegex(ValueError, 'no reciprocal'):
            polar.virtual_image(theta_range=(20, 29), **options)

    def test_polar_preview_scatter_and_mask_use_same_subpixel_origin(self):
        dp = self.data.get_dp(0, 0)
        dp.array[16, 18] = 9
        dp.array[16, 19] = 10
        with patch.object(plt, 'show'):
            for center, radius, peak, intensity in [
                    (None, 14, 6, 9), ('midpoint', 16, 8, 0), ((16, 18.5), 13.5, 5.5, 9.5)]:
                dp.show(mode='polar', center=center, coords=[(16, 24)], logScale=False,
                        overlay_mask=dp.array > 0, axes=False)
                fig = plt.gcf()
                try:
                    ax = fig.axes[0]
                    self.assertAlmostEqual(ax.get_rmax(), radius * 0.25)
                    grid = ax.collections[0].get_coordinates()
                    image, overlay = [np.asarray(m.get_array()).reshape(
                        grid.shape[0] - 1, grid.shape[1] - 1) for m in ax.collections[:2]]
                    np.testing.assert_allclose(image[0], intensity)
                    np.testing.assert_allclose(overlay[0], int(intensity > 0))
                    np.testing.assert_allclose(ax.collections[2].get_offsets(), [[0, peak * 0.25]])
                finally:
                    plt.close(fig)
        self.assertEqual(dp.array.dtype, np.uint16)
        with self.assertRaisesRegex(ValueError, 'center'):
            dp.show(center=(16, 18))

    def test_stored_polar_preview_uses_support_and_never_recenters(self):
        dp = self.data.to_polar(output_shape=(15, 36), progress=False).crop(
            kylim=(2, 10), kxlim=(3, 12),
        ).get_dp(0, 0)
        with patch.object(plt, 'show'):
            dp.show(mode='polar', logScale=False, axes=False)
            fig = plt.gcf()
            try:
                grid = fig.axes[0].collections[0].get_coordinates()
                np.testing.assert_allclose(np.rad2deg(grid[0, [0, -1], 0]), [30, 120])
                np.testing.assert_allclose(grid[[0, -1], 0, 1], np.array([1.5, 9.5]) * 0.25)
            finally:
                plt.close(fig)
            with self.assertRaisesRegex(ValueError, 'center'):
                dp.show(mode='polar', center='midpoint')

    def test_invalid_detector_combinations(self):
        for opts in (dict(annulus=(0, 1), polar_weighting='area'),
                     dict(mask=np.ones((33, 33)), center='midpoint'),
                     dict(annulus=(0, 1), polar_weighting='unknown'),
                     dict(annulus=(0, 1), include_outer=1)):
            with self.assertRaises((TypeError, ValueError)):
                self.data.virtual_image(show=False, **opts)

    def test_cartesian_rotation_uses_actual_pivot(self):
        self.data.set_rq_calibration(rotation_deg=20)
        for reshape in (True, False):
            result = self.data.rotate_dps(90, order=0, reshape=reshape, progress=False)
            cy, cx = result.center_beam_metadata['center_px']
            np.testing.assert_array_equal(result.array[..., int(cy - 6), int(cx)], 100)
            np.testing.assert_array_equal(result.array.sum(axis=(-2, -1)), 100)
            if not reshape:
                self.assertEqual((cy, cx), (16, 18))
            np.testing.assert_allclose(result.rq_calibration.matrix, RQCalibration(110).matrix)
        np.testing.assert_array_equal(self.data.array[..., 16, 24], 100)

    def test_midpoint_rotation_matches_scipy_on_non_square_images(self):
        frame = np.arange(9 * 12, dtype=np.float32).reshape(9, 12)
        data = HyperData(frame[None])
        for angle in (-24, 0, 90, 180, 221.3):
            for reshape in (True, False):
                actual = data.rotate_dps(angle, order=1, reshape=reshape, progress=False)
                expected = ndimage.rotate(frame, angle, reshape=reshape, order=1)
                np.testing.assert_allclose(actual.array[0], expected, atol=1e-5)

    def test_frequency_grids_follow_y_x_array_order(self):
        ky, kx = makeFourierCoords((5, 7), 0.25)
        np.testing.assert_allclose(ky[:, 2], np.fft.fftfreq(5, 0.25))
        np.testing.assert_allclose(kx[3], np.fft.fftfreq(7, 0.25))


if __name__ == '__main__':
    unittest.main()
