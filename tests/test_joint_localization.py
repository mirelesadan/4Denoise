"""Known-center recovery and safeguards for small groups of overlapping peaks."""
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import fourdenoise as fd

SEEDS = np.array([[14., 17.], [14., 20.]])
TRUTH = np.array([[13.79, 17.24], [14.28, 20.14]])
Y, X = np.mgrid[:31, :43]
TEMPLATE = np.exp(-.5 * (((Y - 15) / 1.1)**2 + ((X - 21) / 1.2)**2))


def scene(centers=TRUTH, amplitudes=(40, 26)):
    image = 20 + .3 * X - .15 * Y
    for (ky, kx), amplitude in zip(centers, amplitudes):
        image += amplitude * np.exp(-.5 * (((Y - ky) / 1.1)**2 + ((X - kx) / 1.2)**2))
    return image


def measure(data, seeds=SEEDS, **kwargs):
    opts = dict(method='gaussian_background', return_details=True, noise_sigma=.4, overlap='joint')
    opts.update(kwargs)
    return data.get_centers(opts.pop('r', 5), seeds, **opts)


class TestJointLocalization(unittest.TestCase):
    def test_two_spots_and_deblended_apertures(self):
        image = scene()
        before = image.copy()
        dp = fd.ReciprocalSpace(image)
        rows = measure(dp)
        np.testing.assert_array_equal(rows.status, 'success')
        np.testing.assert_array_equal(rows.group_id, [0, 0])
        np.testing.assert_array_equal(rows.group_size, 2)
        np.testing.assert_allclose(rows.centers, TRUTH, atol=1e-7)
        np.testing.assert_allclose(rows.fit_score, 1., atol=1e-10)
        self.assertTrue(np.all(rows.delta_bic > 0))
        self.assertTrue(np.all(rows.center_se_px > 0))
        for i, amplitude in enumerate([40, 26]):
            single = fd.ReciprocalSpace(scene(TRUTH[[i]], [amplitude]))
            one = measure(single, SEEDS[[i]])
            for key in ('intensity', 'background', 'prominence', 'width_px', 'snr', 'support_pixels'):
                np.testing.assert_allclose(getattr(rows, key)[i], getattr(one, key)[0], atol=1e-6)
        np.testing.assert_allclose(measure(dp, return_details=False), TRUTH, atol=1e-7)
        np.testing.assert_array_equal(image, before)

    def test_order_is_input_order_and_unknown_noise_is_not_invented(self):
        dp = fd.ReciprocalSpace(scene())
        original = measure(dp, r=[4., 5.])
        reverse = measure(dp, SEEDS[::-1], r=[5., 4.])
        np.testing.assert_allclose(original.centers, reverse.centers[::-1], atol=1.e-8)
        np.testing.assert_allclose(original.center_se_px, reverse.center_se_px[::-1], atol=1.e-8)
        again = measure(dp, noise_sigma=.8, r=[4., 5.])
        np.testing.assert_allclose(again.center_se_px, original.center_se_px * 2, atol=1.e-7)
        shifted = measure(dp, max_shift=.1)
        np.testing.assert_array_equal(shifted.status, 'shift_limit')
        self.assertTrue(np.isnan(shifted.centers).all())

    def test_exact_fit_does_not_override_a_noisy_surrounding_ring(self):
        image = scene()
        outside = np.logical_and.reduce([(Y - y)**2 + (X - x)**2 > 25 for y, x in SEEDS])
        image[outside] += np.random.default_rng(812).normal(0, 1., outside.sum())
        dp = fd.ReciprocalSpace(image)
        automatic = measure(dp, noise_sigma=None)
        unit = measure(dp, noise_sigma=1.)
        np.testing.assert_array_equal(automatic.status, 'success')
        np.testing.assert_allclose(automatic.center_se_px,
                                   unit.center_se_px * automatic.noise_sigma[:, None], rtol=1.e-6)
        self.assertTrue(np.all(automatic.center_se_px > .001))

    def test_wrong_template_width_can_explain_two_centers_but_is_not_a_valid_fit(self):
        image = scene(amplitudes=(40, 26)) + np.random.default_rng(381).normal(0, .5, Y.shape)
        dp = fd.ReciprocalSpace(image)
        control = measure(dp, method='template', template=TEMPLATE, noise_sigma=.5)
        np.testing.assert_array_equal(control.status, 'success')
        for ky, kx in ((.8, .8), (1.2, 1.2), (.8, 1.2)):
            template = np.exp(-.5 * (((Y - 15) / (1.1 * ky))**2 + ((X - 21) / (1.2 * kx))**2))
            for noise in (.5, None):
                with self.subTest(ky=ky, kx=kx, noise=noise):
                    fit = measure(dp, method='template', template=template, noise_sigma=noise)
                    np.testing.assert_array_equal(fit.status, 'template_mismatch')
                    self.assertTrue(np.isnan(fit.centers).all())

    def test_mismatched_weak_neighbor_does_not_steal_seed_identity(self):
        image = scene(amplitudes=(40, 8)) + np.random.default_rng(381).normal(0, .5, Y.shape)
        dp = fd.ReciprocalSpace(image)
        wrong = np.exp(-.5 * (((Y - 15) / .88)**2 + ((X - 21) / 1.44)**2))
        fit = measure(dp, method='template', template=wrong, noise_sigma=.5)
        self.assertTrue(set(fit.status).issubset({'ambiguous_group', 'template_mismatch'}))
        self.assertTrue(np.isnan(fit.centers).all())

    def test_template_and_joint_connected_chain_with_variable_radii(self):
        seeds = np.array([[11., 7.], [11., 12.], [11., 18.], [19., 36.]])
        q = seeds + np.array([[.07, -.19], [-.16, .29], [.15, .12], [.21, .24]])
        dp = fd.ReciprocalSpace(scene(q, [40, 37, 33, 23]))
        rows = measure(dp, seeds, method='template', template=TEMPLATE, r=[3., 4., 3., 4.])
        np.testing.assert_array_equal(rows.group_id, [0, 0, 0, 3])
        np.testing.assert_array_equal(rows.group_size, [3, 3, 3, 1])
        np.testing.assert_array_equal(rows.status, 'success')
        self.assertTrue(np.isnan(rows.delta_bic[-1]))
        np.testing.assert_allclose(rows.centers, q, atol=.03)
        blocked = measure(dp, seeds, r=[3., 4., 3., 4.], max_group_size=2)
        np.testing.assert_array_equal(blocked.status, ['group_too_large']*3 + ['success'])
        self.assertTrue(np.isnan(blocked.centers[:3]).all())

    def test_two_narrow_templates_must_also_beat_one_broad_gaussian(self):
        image = 20 + 42 * np.exp(-.5 * (((Y - 14) / 1.1)**2 + ((X - 18.5) / 1.45)**2))
        fit = measure(fd.ReciprocalSpace(image), method='template', template=TEMPLATE, noise_sigma=.5)
        np.testing.assert_array_equal(fit.status, 'unresolved_group')
        self.assertTrue(np.isnan(fit.centers).all())

    def test_single_spot_does_not_become_two_and_invalid_inputs_do_not_join(self):
        q = np.array([[14., 18.]])
        dp = fd.ReciprocalSpace(scene(q, [37.]))
        for kwargs in ({}, {'method': 'template', 'template': TEMPLATE}):
            repeated = measure(dp, np.repeat(q, 2, axis=0), **kwargs)
            np.testing.assert_array_equal(repeated.status, 'coincident')
            ghost = measure(dp, **kwargs)
            self.assertFalse(ghost.valid_mask.any(), ghost.status)
        seeds = np.vstack((q, [np.nan, 18.], [-1, 18.], [14., 46.]))
        rows = measure(dp, seeds)
        np.testing.assert_array_equal(rows.status, ['success', 'invalid_seed', 'outside', 'outside'])
        np.testing.assert_array_equal(rows.group_size, [1, 0, 0, 0])
        detected = fd.PeakDetectionResult(np.vstack((q, q)), np.array([11., np.nan]),
                                          np.array([False, True]), np.array([1, 1]))
        rows = measure(dp, detected)
        np.testing.assert_array_equal(rows.status, ['success', 'synthetic'])
        np.testing.assert_array_equal(rows.group_id, [0, -1])

    def test_detect_invalid_regions_and_truncated_pixels(self):
        image = scene()
        image[14, 16] = np.nan
        with np.errstate(all='raise'):
            for source, expected in ((image, 'nonfinite'), (np.ones_like(image), 'flat'),
                                     (Y + .25 * X, 'no_signal')):
                rows = measure(fd.ReciprocalSpace(source))
                np.testing.assert_array_equal(rows.status, expected)
        q = TRUTH - [13., 16.]
        edge = measure(fd.ReciprocalSpace(scene(q)), SEEDS - [13, 16])
        np.testing.assert_allclose(edge.centers, q, atol=1e-6)
        small = measure(fd.ReciprocalSpace(image), [[5, 5], [5, 6]], r=.8)
        np.testing.assert_array_equal(small.status, 'too_few_pixels')

    def test_isolated_results_are_identical_and_default_does_not_allocate_group_maps(self):
        dp = fd.ReciprocalSpace(scene())
        independent = measure(dp, SEEDS[:1], overlap='independent')
        self.assertIsNone(independent.group_id)
        self.assertIsNone(independent.delta_bic)
        joint = measure(dp, SEEDS[:1])
        for key in ('centers', 'status', 'snr', 'center_se_px', 'intensity'):
            np.testing.assert_array_equal(getattr(joint, key), getattr(independent, key))

    def test_ragged_masks_and_plot(self):
        data = fd.HyperData(np.tile(scene(), (2, 2, 1, 1)))
        seeds = [[SEEDS, []], [SEEDS, SEEDS[::-1]]]
        mask = np.array([[True, True], [False, True]])
        result = measure(data, seeds, real_mask=mask, progress=False)
        np.testing.assert_allclose(result.centers[0, 0], TRUTH, atol=1e-6)
        np.testing.assert_allclose(result.centers[1, 1], TRUTH[::-1], atol=1e-6)
        np.testing.assert_array_equal(result.group_id[1, 0], [-1, -1])
        np.testing.assert_array_equal(result.status[1, 0], 'masked')
        self.assertEqual(result.group_size[0, 1].size, 0)
        self.assertEqual(result.settings['overlap'], 'joint')
        fig, ax = result.plot_spot(data, 0, index=(0, 0), show=False)
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        ids = [c for c in ax.collections if c.get_label() == 'Joint centers']
        self.assertEqual(len(ids), 1)
        np.testing.assert_allclose(ids[0].get_offsets(), TRUTH[[1], ::-1], atol=1e-6)

    def test_seed_identity_for_strain_and_intensities(self):
        q = np.vstack((TRUTH, [7, 30], [23, 8], [22, 32], [6, 7]))
        seeds = np.rint(q)
        image = scene(q, np.arange(6) + 36.)
        data = fd.HyperData(image[None])
        rows = measure(data, seeds, r=4.5, progress=False)
        np.testing.assert_array_equal(rows.group_size, [[2, 2, 1, 1, 1, 1]])
        fit = data.get_strains(rows, q, match_peaks='ordered', outlier_method='predictive',
                               weighting='inverse_variance', progress=False, min_snr=5.)
        self.assertTrue(fit.valid_mask[0])
        self.assertEqual(fit.match_counts[0], 6)
        self.assertLess(fit.max_prediction_error[0], .01)
        np.testing.assert_allclose(fit.exx, 0, atol=1e-5)

    def test_invalid_options_even_for_empty_scan(self):
        data = fd.HyperData(scene()[None])
        for opts, text in (({'method': 'CoM'}, 'gaussian_background'),
                           ({'overlap': 'unknown'}, 'overlap'), ({'iterations': 2}, 'iterations'),
                           ({'max_group_size': 1}, 'max_group_size'),
                           ({'max_group_size': 2.5}, 'max_group_size')):
            with self.assertRaisesRegex(ValueError, text):
                measure(data, np.empty((0, 2)), progress=False, **opts)
