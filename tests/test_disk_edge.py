"""Circular edge fits on synthetic detector images and small scans."""
import unittest

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

from fourdenoise import HyperData, ReciprocalSpace


def _disk(center=(25.32, 30.57), size=7.3, gradient=(.55, -.42), shape=(51, 63)):
    y, x = np.indices(shape) - np.asarray(center)[:, None, None]
    profile = 1 + (gradient[0]*y + gradient[1]*x)/size
    return 80*ndtr((size - np.hypot(y, x))/.65)*profile


class DiskEdgeTests(unittest.TestCase):
    def setUp(self):
        self.center = np.array([25.32, 30.57])
        self.seeds = np.array([[26., 29.]])
        self.kw = dict(method='disk_edge', return_details=True, noise_sigma=1.)
        y, x = np.indices((51, 63))
        self.image = _disk() + 40 + .2*y - .3*x
        self.dp = ReciprocalSpace(self.image)

    def test_center_follows_the_rim_when_bright_side_changes(self):
        y, x = np.indices(self.image.shape)
        reversed_image = _disk(gradient=(-.55, .42)) + 15 - .2*y + .4*x
        data = HyperData(np.stack([self.image, reversed_image]))
        before = data.array.copy()
        centers = data.get_centers(11, self.seeds, method='CoM', progress=False)
        self.assertGreater(np.linalg.norm(centers[0] - centers[1]), 1.)
        for hint in (None, 6.7, 7.9):
            m = data.get_centers(11, self.seeds, disk_radius=hint, progress=False, **self.kw)
            self.assertTrue(m.valid_mask.all(), m.status)
            np.testing.assert_allclose(m.centers[:, 0], [self.center]*2, atol=.002)
            np.testing.assert_allclose(m.disk_radius_px, 7.3, atol=.002)
            np.testing.assert_equal(m.radii_px, 11.)
            self.assertTrue((m.fit_score > .999).all())
            self.assertTrue((m.center_se_px > 0).all())
            self.assertEqual(m.settings['disk_radius'], hint)
        np.testing.assert_array_equal(before, data.array)
        np.testing.assert_array_equal(self.seeds, [[26., 29.]])

    def test_small_rim_with_and_without_an_interior_gradient(self):
        for gradient in ((0., 0.), (.65, -.2)):
            img = 15 + _disk(size=2.6, gradient=gradient)
            m = ReciprocalSpace(img).get_centers(5, [[25, 31]], **self.kw)
            self.assertTrue(m.valid_mask[0], m.status)
            np.testing.assert_allclose(m.centers[0], self.center, atol=.002)
            self.assertAlmostEqual(m.disk_radius_px[0], 2.6, delta=.002)

    def test_flat_trend_and_noise_do_not_create_centers(self):
        y, x = np.indices((51, 63))
        noise = np.random.default_rng(881).normal(size=(12, 51, 63))
        frames = np.concatenate([(3.+x+.5*y)[None], noise])
        m = HyperData(frames).get_centers(7, [[25, 31]], progress=False, **self.kw)
        self.assertFalse(m.valid_mask.any(), m.status)
        self.assertTrue(np.isnan(m.centers).all())
        self.assertTrue(np.isnan(m.disk_radius_px).all())

    def test_hard_pixelated_disk_and_shifted_seed(self):
        y, x = np.indices(self.image.shape)
        hard = ((y - 23)**2 + (x - 34)**2 <= 7**2).astype(float)
        dp = ReciprocalSpace(np.rint(1000*gaussian_filter(hard, .7)).astype(np.uint16))
        m = dp.get_centers(12, self.seeds, iterations=2, disk_radius=7, **self.kw)
        np.testing.assert_allclose(m.centers, [[23., 34.]], atol=.02)
        self.assertAlmostEqual(m.disk_radius_px[0], 7., delta=.35)

    def test_plot_reports_measured_size_and_ky_kx(self):
        stack = HyperData(self.image[None])
        for obj, index in ((self.dp, None), (stack, 0)):
            opts = {} if index is None else dict(progress=False)
            m = obj.get_centers(11, self.seeds, **self.kw, **opts)
            plain = obj.get_centers(11, self.seeds, method='disk_edge', **opts)
            np.testing.assert_allclose(plain, m.centers)
            fig, ax = m.plot_spot(obj, 0, index=index, show=False)
            try:
                ring = ax.patches[-1]
                np.testing.assert_allclose(ring.center, self.center[::-1], atol=.002)
                self.assertAlmostEqual(ring.radius, 7.3, delta=.002)
            finally:
                plt.close(fig)
        self.assertIsNone(self.dp.get_centers(11, self.seeds, return_details=True).disk_radius_px)

    def test_quality_limits_retain_seed_diagnostics_not_failed_sizes(self):
        one = self.dp.get_centers(11, self.seeds, **self.kw)
        multi = self.dp.get_centers(11, self.seeds, iterations=2, **self.kw)
        np.testing.assert_array_equal(one.intensity, multi.intensity)
        for options, reason in ((dict(max_shift=.25, iterations=2), 'shift_limit'),
                                (dict(min_snr=1.e8), 'low_snr'), (dict(min_support=500), 'low_support')):
            m = self.dp.get_centers(11, self.seeds, **options, **self.kw)
            self.assertEqual(m.status.item(), reason)
            self.assertTrue(np.isnan(m.disk_radius_px).all())
            self.assertTrue(np.isnan(m.centers).all())
        bad = ReciprocalSpace(self.image + np.random.default_rng(10).normal(size=self.image.shape))
        self.assertEqual(bad.get_centers(11, self.seeds, min_fit_score=1, **self.kw).status[0],
                         'poor_fit')

    def test_dense_ragged_mask_and_multiple_window_sizes(self):
        data = HyperData(np.tile(self.image, (1, 3, 1, 1)))
        tables = np.empty((1, 3), object)
        tables[0, 0] = [[26., 29.], [np.nan, 3.]]
        tables[0, 1] = []
        tables[0, 2] = self.seeds
        m = data.get_centers(11, tables, real_mask=[[True, True, False]], progress=False, **self.kw)
        self.assertEqual(m.disk_radius_px.shape, (1, 3))
        self.assertTrue(np.isfinite(m.disk_radius_px[0, 0][0]))
        self.assertTrue(np.isnan(m.disk_radius_px[0, 0][1]))
        self.assertEqual(m.disk_radius_px[0, 1].shape, (0,))
        self.assertEqual(m.status[0, 2][0], 'masked')
        self.assertTrue(np.isnan(m.disk_radius_px[0, 2]).all())
        plain = data.get_centers(11, tables, method='disk_edge', progress=False)
        self.assertIsInstance(plain, list)
        np.testing.assert_allclose(plain[0][0][0], self.center, atol=.002)
        dense = data.get_centers([11, 10], [[26, 29], [25, 31]], progress=False, **self.kw)
        np.testing.assert_array_equal(dense.status, 'coincident')
        self.assertTrue(np.isnan(dense.disk_radius_px).all())

    def test_not_a_disk_or_outside(self):
        a = np.ones((41, 43))
        spike = a.copy()
        spike[20, 19] = 9999
        invalid = a.copy()
        invalid[22, 19] = np.nan
        tiny = _disk((20, 19), 1., shape=a.shape)
        clipped = _disk((20, 3), 6., shape=a.shape)
        for frame, seed, reason in ((a, [20, 19], 'flat'), (invalid, [20, 19], 'nonfinite'),
                                    (clipped, [20, 3], 'clipped_edge'), (a, [-1, 8], 'outside'),
                                    (spike, [20, 19], None), (tiny, [20, 19], None)):
            m = ReciprocalSpace(frame).get_centers(10, [seed], **self.kw)
            if reason:
                self.assertEqual(m.status[0], reason)
            self.assertFalse(m.valid_mask[0])
            self.assertTrue(np.isnan(m.disk_radius_px[0]))
        self.assertEqual(self.dp.get_centers(2, self.seeds, **self.kw).status[0], 'too_few_pixels')

    def test_elliptical_and_obscured_rims_are_not_reported_as_circles(self):
        y, x = np.indices((43, 45)) - np.array([21.26, 22.08])[:, None, None]
        ellipse = ndtr((6. - np.hypot(y/1.16, x/.84))/.63)
        half = ndtr((4. - np.hypot(y, x))/.68) * (x > 0.)
        for image, r in ((ellipse, 9), (half, 6.5)):
            result = ReciprocalSpace(10. + 80*image).get_centers(r, [[21, 22]], **self.kw)
            self.assertEqual(result.status.item(), 'noncircular_edge')
            self.assertTrue(np.isnan(result.centers).all())
            self.assertTrue(np.isnan(result.disk_radius_px).all())

    def test_radius_options_and_unsupported_joint_fit(self):
        for bad in (0, 1, -2, np.inf, np.nan, 11, 13, True, [7]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'disk_radius'):
                self.dp.get_centers(11, self.seeds, disk_radius=bad, **self.kw)
        for opts, message in ((dict(disk_radius=7), 'disk_radius'),
                              (dict(method='disk_edge', template=np.eye(7)), 'template'),
                              (dict(method='disk_edge', overlap='joint'), 'joint')):
            with self.assertRaisesRegex(ValueError, message):
                self.dp.get_centers(11, self.seeds, **opts)

    def test_weighted_strain_and_coordinate_uncertainty(self):
        seeds = np.array([[18, 19], [18, 50], [18, 81], [48, 19], [48, 50], [48, 81]])
        moved = (seeds - [33, 50]) * [1.018, .991] + [33, 50]
        patterns = np.stack([sum(_disk(p, 5.8, g, (70, 101)) for p in positions)
                             for g, positions in [((.6, .1), seeds), ((-.6, -.1), moved)]])
        data = HyperData(patterns)
        m = data.get_centers(9, seeds, progress=False, **self.kw)
        self.assertTrue(m.valid_mask.all(), m.status)
        np.testing.assert_allclose(m.centers[1], moved, atol=1.e-5)
        result = data.get_strains(m, m.centers[0], match_peaks='ordered', progress=False,
                                  fit_translation=True, weighting='inverse_variance', min_fit_score=.98,
                                  uncertainty='monte_carlo', n_samples=20, random_state=42)
        np.testing.assert_allclose(result.exx, [0., .009], atol=1.e-5)
        np.testing.assert_allclose(result.eyy, [0., -.018], atol=1.e-5)
        self.assertTrue((result.eyy_se > 0.).all())
