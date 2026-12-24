"""Regression tests for reference-driven, pixel-space spot measurements."""

import unittest
from unittest.mock import patch

import numpy as np

import fourdenoise as fd


SEEDS = np.array([[9., 14.], [14., 8.], [20., 12.], [23., 19.], [18., 25.], [12., 23.]])


class TestFlatWindows(unittest.TestCase):
    def test_uniform_positive_pattern_cannot_produce_zero_strain(self):
        data = fd.HyperData(np.full((1, 2, 33, 35), 17, dtype=np.uint16))
        centers = data.get_centers(3, SEEDS, progress=False)
        self.assertTrue(np.isnan(centers).all())
        for measured in (centers, None):
            result = data.get_strains(
                centers=measured, r_CoM=3, ref_centers=SEEDS, progress=False,
                match_peaks='ordered', uncertainty='jackknife',
            )
            self.assertTrue(np.isnan(result.exx).all())
            np.testing.assert_array_equal(result.fit_status, 'insufficient_peaks')
            np.testing.assert_array_equal(result.match_counts, 0)
            np.testing.assert_array_equal(result.uncertainty_status, 'no_fit')

    def test_no_artificial_contrast_from_padding_or_other_spots(self):
        image = np.full((19, 27), 4., dtype=float)
        image[8, 13] = 25
        dp = fd.ReciprocalSpace(image)
        for method in ('CoM', 'gaussian', 'elliptical_gaussian'):
            for seed in ((0, 0), (18, 26), (5.2, 6.4)):
                with self.subTest(method=method, seed=seed):
                    self.assertTrue(np.isnan(dp.get_spotCenter(*seed, 3, method=method)).all())
                    self.assertTrue(np.isnan(dp.get_centers(3, [seed], method=method)).all())
        np.testing.assert_allclose(dp.get_centers(3, [[8, 13]]), [[8, 13]])
        result = dp.get_intensities(3, ref_coords=[[0, 0], [8, 13]])
        self.assertTrue(np.isnan(result[0]))
        self.assertGreater(result[1], 25)



def _spot(height=35., width=(1.15, .95), center=(12.4, 15.2), background=11., slope=(0., 0.)):
    y, x = np.mgrid[:27, :35]
    return (background + (y - 12)*slope[0] + (x - 15)*slope[1] +
            height * np.exp(-.5 * (((y - center[0])/width[0])**2 +
                                    ((x - center[1])/width[1])**2)))


class TestMeasurementWindows(unittest.TestCase):
    def test_disk_ring_contrast_and_statistics_use_actual_pixels(self):
        # At detector corner, disk of radius 2 contains six pixels, not 13.
        y, x = np.mgrid[:17, :21]
        image = np.full((17, 21), 7., dtype=float)
        image[0, 0], image[0, 1], image[2, 0] = 13, 12, 6
        image[0, 3] = 9
        image[3, 0] = np.nan
        before = image.copy()
        mask = x*x + y*y <= 4
        ring = image[(~mask) & (x*x + y*y <= 16) & np.isfinite(image)]
        rows = fd.ReciprocalSpace(image).get_centers(2, [[0, 0]], return_details=True)
        self.assertIsInstance(rows, fd.PeakMeasurements)
        np.testing.assert_equal(rows.scan_shape, ())
        self.assertEqual(rows.pattern_shape, image.shape)
        self.assertEqual(rows.background[0], 7)
        self.assertEqual(rows.intensity[0], 10)
        self.assertEqual(rows.prominence[0], 6)
        self.assertAlmostEqual(rows.noise_sigma[0], np.std(ring, ddof=1))
        contrast = image[mask].mean() - ring.mean()
        self.assertAlmostEqual(rows.snr[0], contrast / np.std(ring, ddof=1) /
                               np.sqrt(1/mask.sum() + 1/len(ring)))
        self.assertAlmostEqual(rows.width_px[0], np.sqrt((5*6)/(11**2*2)))
        np.testing.assert_allclose(rows.centers, rows.displacement_px)
        np.testing.assert_array_equal(image, before)

    def test_dark_ring_is_not_infinite_precision(self):
        image = np.zeros((23, 21), dtype=np.uint16)
        image[12, 10] = 70
        dp = fd.ReciprocalSpace(image)
        with np.errstate(all='raise'):
            for sigma, gate, expected in ((None, None, 'success'), (None, 1., 'noise_unknown'),
                                          (1., 30., 'low_snr'), (1., 2., 'success')):
                rows = dp.get_centers(3, [[12, 10]], method='background_com', min_snr=gate,
                                      noise_sigma=sigma, return_details=True)
                self.assertEqual(rows.status.item(), expected)
                self.assertEqual(np.isfinite(rows.snr).all(), sigma is not None)
                self.assertEqual(np.isfinite(rows.center_se_px).all(), sigma is not None and expected == 'success')
                if expected == 'success':
                    np.testing.assert_equal(rows.centers, [[12., 10.]])
                else:
                    self.assertTrue(np.isnan(rows.centers).all())
                self.assertEqual(rows.intensity[0], 70.)

    def test_unknown_missing_outside_truncated_and_background_only(self):
        image = np.full((27, 33), 3.)
        image[21, 20] = np.nan
        image[5, 20] = 1
        seeds = [[np.nan, 1.], [0., -1.], [50., 5.], [3., 3.], [21., 21.], [5., 20.]]
        with np.errstate(all='raise'):
            dp = fd.ReciprocalSpace(image)
            r = dp.get_centers(3.5, seeds, return_details=True)
            np.testing.assert_array_equal(r.status, ['invalid_seed', 'outside', 'outside',
                                                      'flat', 'nonfinite', 'no_signal'])
            self.assertFalse(r.valid_mask.any())
            self.assertTrue(np.isnan(r.centers).all())
            tiny = fd.ReciprocalSpace(np.ones((3, 3)))
            self.assertEqual(tiny.get_centers(4, [[1, 1]], return_details=True).status[0],
                             'insufficient_ring')
            self.assertEqual(dp.get_centers(.1, [[5.5, 7.5]], return_details=True).status[0],
                             'empty_aperture')

    def test_sparse_background_does_not_masquerade_as_signal(self):
        image = np.ones((21, 21))
        image[10, 10] = 30
        image[10, 15:17] = 40
        result = fd.ReciprocalSpace(image).get_centers(4, [[10, 10]], return_details=True)
        self.assertGreater(result.intensity[0], 0)
        self.assertLess(result.snr[0], 0)
        self.assertEqual(result.status[0], 'no_signal')

    def test_synthetic_peaks_are_not_refined_and_masks_are_combined(self):
        image = _spot()
        detector = fd.ReciprocalSpace(image)
        peaks = fd.PeakDetectionResult(np.array([[12, 15], [12, 16]]), np.array([4., np.nan]),
                                       np.array([False, True]), np.array([1, 1]))
        single = detector.get_centers(4, peaks, return_details=True)
        np.testing.assert_equal(single.status, ['success', 'synthetic'])
        scan = fd.HyperData(np.tile(image, (2, 2, 1, 1)))
        shared = scan.get_centers(4, peaks, return_details=True, progress=False)
        self.assertTrue(np.isnan(shared.centers[..., 1, :]).all())
        self.assertTrue(np.isfinite(shared.centers[..., 0, :]).all())
        detections = scan.get_peaks(radius=2, min_distance=3, threshold_abs=None, threshold_rel=.5,
                                    real_mask=[[True, True], [True, False]], progress=False, return_scan=True)
        masked = scan.get_centers(4, detections, real_mask=[[True, True], [False, True]],
                                  return_details=True, progress=False)
        np.testing.assert_equal(masked.processed_mask, [[True, True], [False, False]])
        np.testing.assert_equal(masked.status[1, 0], ['masked'])
        self.assertEqual(masked.status[1, 1].size, 0)
        self.assertTrue(masked.valid_mask[0, 0].all())
        detections.metadata['coordinate_unit_mode'] = 'calibrated'
        with self.assertRaisesRegex(ValueError, 'pixels'):
            scan.get_centers(4, detections, progress=False)
        with self.assertRaisesRegex(ValueError, 'shapes'):
            fd.HyperData(scan.array[:, :, :-1]).get_centers(4, detections, progress=False)

    def test_legacy_and_detailed_coordinates_agree_for_good_spots(self):
        image = _spot()
        dp = fd.ReciprocalSpace(image)
        seed = np.array([[12.55, 15.37]])
        for method in ('CoM', 'gaussian', 'elliptical_gaussian', 'background_com',
                       'gaussian_background', 'template'):
            kw = dict(method=method, template=_spot(center=(13., 17.)) if method == 'template' else None)
            plain = dp.get_centers(4, seed, **kw)
            detailed = dp.get_centers(4, seed, return_details=True, **kw)
            self.assertTrue(detailed.valid_mask.all())
            np.testing.assert_array_equal(plain, detailed.centers)
            np.testing.assert_allclose(detailed.displacement_px, plain - seed)
            wrapped = fd.HyperData(image[None]).get_centers([4], seed, return_details=True,
                                                            progress=False, **kw)
            np.testing.assert_array_equal(wrapped.centers[0], plain)
            if method in ('CoM', 'gaussian', 'elliptical_gaussian'):
                self.assertTrue(np.isnan(wrapped.center_se_px).all())

    def test_ragged_scan_and_empty_tables_have_stable_shapes(self):
        data = fd.HyperData(np.tile(_spot(), (1, 3, 1, 1)))
        tables = np.empty((1, 3), dtype=object)
        tables[0, 0] = [[12, 15]]
        tables[0, 1] = np.empty((0, 2))
        tables[0, 2] = [[np.nan, 15], [12, 15]]
        rows = data.get_centers(4, tables, method='background_com', return_details=True, progress=False)
        self.assertEqual(rows.centers.shape, (1, 3))
        self.assertEqual(rows.snr[0, 1].shape, (0,))
        self.assertEqual(rows.centers[0, 1].shape, (0, 2))
        np.testing.assert_array_equal(rows.valid_mask[0, 2], [False, True])
        self.assertEqual(rows.status[0, 2][0], 'invalid_seed')
        plain = data.get_centers(4, tables, method='background_com', progress=False)
        self.assertIsInstance(plain, list)
        np.testing.assert_allclose(plain[0][2], rows.centers[0, 2])
        dense = data.get_centers(4, np.empty((0, 2)), return_details=True, progress=False)
        self.assertEqual(dense.centers.shape, (1, 3, 0, 2))


    def test_raw_integration_with_measurements_reuses_refined_pixels_not_seed_sums(self):
        image = _spot()
        data = fd.HyperData(np.tile(image, (1, 2, 1, 1)))
        coords = [[12, 15], [np.nan, 4]]
        kw = dict(method='background_com', progress=False)
        rows = data.get_centers(4, coords, return_details=True, **kw)
        actual = data.get_intensities(4, centers=rows, progress=False)
        expected = data.get_intensities(4, centers=rows.centers, progress=False)
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(actual, data.get_intensities(4, ref_coords=coords, **kw))
        self.assertGreater(actual[0, 0, 0], rows.intensity[0, 0, 0])
        self.assertTrue(np.isnan(actual[..., 1]).all())
        dp = fd.ReciprocalSpace(image)
        local = dp.get_centers(4, coords, method='background_com', return_details=True)
        np.testing.assert_allclose(actual[0, 0], dp.get_intensities(4, centers=local))
        np.testing.assert_allclose(dp.get_residualBg(local, r_spots=(4, 6)),
                                   dp.get_residualBg(local.centers, r_spots=(4, 6)))
        with self.assertRaisesRegex(ValueError, 'shapes'):
            data.get_intensities(4, centers=local, progress=False)

    def test_half_height_support_keeps_disconnected_events_separate(self):
        image = np.full((25, 27), 3.)
        image[12, 10] = 140
        image[14, 11] = 136
        seed = [[12, 10]]
        dp = fd.ReciprocalSpace(image)
        args = dict(return_details=True, min_snr=5, min_support=2, noise_sigma=1.)
        rows = dp.get_centers(4, seed, **args)
        self.assertGreater(rows.snr.item(), 5)
        self.assertEqual(rows.bright_regions.item(), 2)
        self.assertEqual(rows.support_pixels.item(), 1)
        self.assertEqual(rows.status.item(), 'low_support')
        image[11, 9] = 112  # Diagonal connectivity counts.
        accepted = dp.get_centers(4, seed, **args)
        self.assertEqual(accepted.support_pixels.item(), 2)
        self.assertTrue(accepted.valid_mask.item())


class TestLocalizationModels(unittest.TestCase):
    def test_one_bad_fit_does_not_abort_the_pattern(self):
        from scipy.optimize import OptimizeWarning

        dp = fd.ReciprocalSpace(_spot())
        seeds = [[12, 15], [12, 15], [12, 15]]
        with patch.object(fd, 'fit_gaussian_2d',
                          side_effect=[OptimizeWarning('covariance'), RuntimeError('failed'), (4., 4.)]):
            rows = dp.get_centers(4, seeds, method='gaussian', return_details=True)
        np.testing.assert_array_equal(rows.status, ['singular_fit', 'fit_failed', 'success'])
        self.assertTrue(np.isnan(rows.centers[:2]).all())
        np.testing.assert_array_equal(rows.centers[2], [12, 15])

    def test_a_local_plane_is_not_a_spot(self):
        y, x = np.mgrid[:25, :35]
        gradient = fd.ReciprocalSpace(50. + y + .25*x)
        for method in ('gaussian_background', 'template'):
            rows = gradient.get_centers(4.5, [[12.45, 16.65]], method=method, return_details=True,
                                        template=_spot() if method == 'template' else None)
            self.assertEqual(rows.status.item(), 'no_signal')
            self.assertTrue(np.isnan(rows.centers).all())

    def test_fractional_shift_amplitude_and_fitted_background(self):
        truth = [12.31, 16.73]
        seed = [[12.1, 16.8]]
        image = _spot(center=truth, background=89., height=83., slope=(.5, -.85))
        template = _spot(center=(13., 17.), height=9., background=1.5)
        saved = template.copy()
        dp = fd.ReciprocalSpace(image)
        for method, tol in (('gaussian_background', 1e-6), ('template', .012)):
            kw = dict(template=template) if method == 'template' else {}
            result = dp.get_centers(5., seed, method=method, noise_sigma=.6,
                                    min_fit_score=.98, return_details=True, **kw)
            np.testing.assert_allclose(result.centers[0], truth, atol=tol)
            self.assertGreater(result.fit_score[0], .999)
            self.assertTrue(np.all((result.center_se_px > 0.) & (result.center_se_px < .05)))
            self.assertGreater(result.center_se_px[0, 0], result.center_se_px[0, 1])
        np.testing.assert_array_equal(template, saved)

    def test_template_represents_a_non_gaussian_motif(self):
        # A translated asymmetric double spot should follow its specified
        # template origin, not the brightest pixel or centroid.
        from scipy.ndimage import shift
        shape = _spot(height=20., center=(13., 16.), background=0.)
        shape += _spot(height=14., center=(14.2, 19.1), width=(.9, .8), background=0.)
        image = shift(shape, (.38, -.45), mode='constant', order=3)*2.5 + 41.
        row = fd.ReciprocalSpace(image).get_centers(5, [[13, 17]], method='template',
                                                     template=shape, return_details=True)
        np.testing.assert_allclose(row.centers, [[13.38, 16.55]], atol=2e-4)
        self.assertGreater(row.fit_score.item(), .99999)

    def test_iterative_aperture_uses_fixed_seed_statistics_and_bounded_total_motion(self):
        dp = fd.ReciprocalSpace(_spot(center=(13.87, 15.1)))
        settings = dict(method='background_com', return_details=True, noise_sigma=.5)
        first = dp.get_centers(3.5, [[12, 15]], iterations=1, **settings)
        many = dp.get_centers(3.5, [[12, 15]], iterations=4, **settings)
        self.assertGreater(abs(first.centers[0, 0] - 13.87), .1)
        self.assertLess(abs(many.centers[0, 0] - 13.87), .04)
        for key in ('seeds', 'intensity', 'background', 'snr', 'width_px', 'support_pixels'):
            np.testing.assert_equal(getattr(first, key), getattr(many, key))
        rejected = dp.get_centers(3.5, [[12, 15]], iterations=4, max_shift=1.72, **settings)
        self.assertEqual(rejected.status.item(), 'shift_limit')
        self.assertTrue(np.isnan(rejected.centers).all())
        self.assertGreater(np.linalg.norm(rejected.displacement_px), 1.72)

    def test_noise_scaling_and_uncertainty_without_input_mutation(self):
        image = _spot()
        dp = fd.ReciprocalSpace(image)
        original = image.copy()
        seeds = np.array([[12, 15]])
        for method in ('background_com', 'gaussian_background', 'template'):
            kw = dict(template=_spot(center=(13, 17))) if method == 'template' else {}
            a, b = [dp.get_centers(5, seeds, method=method, return_details=True,
                                   noise_sigma=s, **kw) for s in (.7, 1.4)]
            np.testing.assert_allclose(a.centers, b.centers)
            np.testing.assert_allclose(a.center_se_px*2, b.center_se_px)
            np.testing.assert_allclose(a.snr, b.snr*2)
            self.assertEqual(a.settings['noise_sigma'], .7)
        seeds[:] = 0
        np.testing.assert_array_equal(b.seeds, [[12, 15]])
        np.testing.assert_array_equal(image, original)

    def test_invalid_refinement_options_raise_before_empty_scan(self):
        data = fd.HyperData(_spot()[None])
        for kw, text in (
            ({'method': 'other'}, 'method'), ({'iterations': True}, 'iterations'),
            ({'iterations': 0}, 'iterations'), ({'iterations': .5}, 'iterations'),
            ({'max_shift': -1}, 'max_shift'), ({'min_snr': -2}, 'min_snr'),
            ({'min_support': True}, 'min_support'), ({'min_support': 2.4}, 'min_support'),
            ({'noise_sigma': np.inf}, 'noise_sigma'), ({'noise_sigma': 0}, 'noise_sigma'),
            ({'min_fit_score': .5}, 'min_fit_score'),
            ({'min_fit_score': 2, 'method': 'gaussian_background'}, 'min_fit_score'),
            ({'method': 'template'}, 'template'), ({'template': np.eye(3)}, 'template'),
            ({'method': 'template', 'template': np.ones((5, 5))}, 'template'),
            ({'method': 'template', 'template': np.ones((4, 7))}, 'template'),
            ({'method': 'template', 'template': np.full((3, 3), np.nan)}, 'template'),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, text):
                data.get_centers(4, np.empty((0, 2)), progress=False, return_details=True, **kw)

    def test_seeded_noise_precision_covers_planted_centers(self):
        # Broad bounds to detect swapped axes or a lost noise/amplitude factor,
        # not a universal guarantee of Gaussian coverage on detector counts.
        base = _spot(center=(12.35, 15.22), height=40.)
        noise = np.random.default_rng(401).normal(0., 1., size=(96, *base.shape))
        data = fd.HyperData(base + noise)
        for method in ('background_com', 'gaussian_background', 'template'):
            kw = dict(template=_spot(center=(13, 17))) if method == 'template' else {}
            rows = data.get_centers(5, [[12, 15]], method=method, noise_sigma=1.,
                                    return_details=True, progress=False, **kw)
            self.assertTrue(rows.valid_mask.all())
            z = (rows.centers[:, 0] - [12.35, 15.22])/rows.center_se_px[:, 0]
            self.assertTrue(np.all((z.std(axis=0) > .55) & (z.std(axis=0) < 1.45)))
            self.assertGreater((np.abs(z) < 1.96).mean(), .87)
