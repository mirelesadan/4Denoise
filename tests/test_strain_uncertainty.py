"""Conditional Monte Carlo checks: dependence, row identity and physical frames."""

from unittest import TestCase

import matplotlib.pyplot as plt
import numpy as np

from fourdenoise import HyperData
from fourdenoise_strain import _strain_components
from fourdenoise_uncertainty import _noise_seed


class ConditionalMonteCarloTests(TestCase):
    def setUp(self):
        self.shape = (2, 3)
        self.scan = HyperData(np.zeros(self.shape + (41, 51)), real_units='nm', real_conv_factor=(.5, .7),
                              real_origin=(1., 2.), reciprocal_units='mrad', reciprocal_conv_factor=.1)
        self.origin = np.array([20., 25.])
        self.xy = np.array([[-12., 0], [-6, 10], [6, 10], [12., 0], [6, -10], [-6, -10]])
        self.ref = self.origin + self.xy
        self.centers = np.tile(self.ref, self.shape + (1, 1))
        self.mask = np.indices(self.shape)[0] == 0
        self.kw = dict(progress=False, uncertainty='monte_carlo', n_samples=80, random_state=173,
                       match_peaks='ordered', center_se=.05)

    def run_fit(self, ref=None, **kw):
        return self.scan.get_strains(self.centers, self.ref if ref is None else ref, **(self.kw | kw))

    def test_shared_errors_cancel_at_a_self_reference(self):
        single = np.zeros(self.shape, bool)
        single[0, 2] = True
        for method in ('mean', 'median', 'robust_mean', 'weighted_mean'):
            ref = self.scan.get_strain_reference(self.centers, single, method=method, center_se=.05)
            shared = self.run_fit(ref, return_samples=True)
            self.assertEqual(shared.reference_noise, 'shared')
            self.assertLess(shared.exx_se[0, 2], 1e-13)
            np.testing.assert_allclose(shared.samples[:, 0, 2], 0., atol=2e-14)
            self.assertGreater(shared.exx_se[1, 1], .001)
            self.assertEqual(len(shared), 4)
            fixed = self.run_fit(ref, reference_noise='fixed')
            self.assertGreater(fixed.exx_se[0, 2], .001)
            self.assertIsNone(fixed.samples)
            self.assertIsNone(fixed.max_strain_change)

    def test_shared_reference_covariance_inside_and_outside(self):
        # For the mean of three identical independent measurements,
        # Var(x_i - mean) is 2/3 sigma^2 inside, 4/3 outside. Two outside
        # positions have a covariance of 1/3 sigma^2. Check on exx.
        ref = self.scan.get_strain_reference(self.centers, self.mask)
        result = self.run_fit(ref, return_samples=True, n_samples=5000, center_se=.01)
        samples = result.samples[..., 0]
        scale = .01 ** 2 / np.sum(self.xy[:, 1]**2)
        self.assertAlmostEqual(np.var(samples[:, 0, 1]) / scale, 2/3, delta=.05)
        self.assertAlmostEqual(np.var(samples[:, 1, 2]) / scale, 4/3, delta=.08)
        self.assertAlmostEqual(np.cov(samples[:, 1, 1], samples[:, 1, 2])[0, 1] / scale, 1/3, delta=.06)
        self.assertAlmostEqual(np.var(samples[:, 1, 1] - samples[:, 1, 2]) / scale, 2., delta=.12)
        self.assertAlmostEqual(np.cov(samples[:, 0, 0], samples[:, 0, 1])[0, 1] / scale, -1/3, delta=.05)

    def test_independent_reference_is_one_draw_per_scan(self):
        result = self.run_fit(center_se=0, reference_se=.08, return_samples=True)
        self.assertEqual(result.reference_noise, 'independent')
        self.assertGreater(result.exx_se.min(), .001)
        np.testing.assert_array_equal(result.samples[:, 0, 1], result.samples[:, 1, 2])
        np.testing.assert_allclose(result.samples[..., 2].std(axis=0, ddof=1), result.exy_se)
        self.assertIn('Monte Carlo', result.as_real_space('exx_se').quantity)
        self.assertTrue(result.quality_mask(max_strain_se=.1).all())
        self.assertFalse(result.quality_mask(max_rotation_se=1e-9).any())
        with self.assertRaisesRegex(ValueError, 'jackknife'):
            result.quality_mask(max_strain_change=.1)

    def test_mask_and_details_do_not_change_draws_or_nominal_fit(self):
        self.centers[1, 0, 2] += [.3, -.2]
        ref = self.scan.get_strain_reference(self.centers, self.mask, method='robust_mean')
        all_scan = self.run_fit(ref, return_samples=True, match_peaks='iterative')
        subset = self.run_fit(ref, return_samples=True, match_peaks='iterative', real_mask=~self.mask,
                              return_transform=True)
        self.assertEqual(subset.samples.shape, (80, 2, 3, 4))
        np.testing.assert_array_equal(all_scan.samples[:, 1], subset.samples[:, 1])
        np.testing.assert_array_equal(subset.uncertainty_status[0], 'masked')
        self.assertTrue(np.isnan(subset.samples[:, 0]).all())
        nominal = self.scan.get_strains(self.centers, ref, match_peaks='iterative', progress=False)
        for a, b in zip(nominal, all_scan):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(subset.diagnostics['random_state'], 173)
        self.assertEqual(subset.diagnostics['reference_noise'], 'shared')

    def test_weighted_reference_reuses_same_noise_after_missing_and_rejected_rows(self):
        self.centers[0, 1, 3] = np.nan
        self.centers[1, 0, 1] += [2., -.5]
        weight = np.arange(36.).reshape(2, 3, 6)
        ref = self.scan.get_strain_reference(self.centers, self.mask, method='weighted_mean', weights=weight)
        result = self.run_fit(ref, return_samples=True, n_samples=12, outlier_method='predictive',
                              reject_peak_outliers=True, prediction_tolerance=.4, return_transform=True)
        info = result.diagnostics['matching_information'][1, 0]
        indices = info['inlier_measured_indices']
        self.assertNotIn(1, indices)
        all_points = []
        for i in range(4):
            rng = _noise_seed(173, i)
            all_points.append(self.centers.reshape(-1, 6, 2)[i] + .05 * rng.standard_normal((12, 6, 2)))
        draws = np.stack(all_points, axis=1)
        for j in range(12):
            mask = np.isfinite(draws[j, :3]).all(axis=-1)
            w = np.where(mask, weight[0], 0.)
            r = (w[..., None] * np.nan_to_num(draws[j, :3])).sum(axis=0) / w.sum(axis=0)[:, None]
            one = self.scan.get_strains(draws[j, 3, indices][None], r[indices], match_peaks='ordered',
                                        progress=False)
            np.testing.assert_allclose(result.samples[j, 1, 0], np.ravel(tuple(one)), atol=1e-13)

    def test_inferred_reference_preserves_nominal_rows(self):
        self.centers[1, 1, 0] = np.nan
        exact = self.scan.get_strains(self.centers, progress=False, match_peaks='ordered')
        simulated = self.scan.get_strains(self.centers, **self.kw)
        for a, b in zip(exact, simulated):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(exact.match_counts, simulated.match_counts)
        self.assertEqual(simulated.reference_noise, 'shared')
        self.assertEqual(simulated.reference.counts[0], 5)
        self.assertFalse(simulated.reference.valid_mask[0])

    def test_mixed_frames_translation_and_reordered_rows_match_scalar_solver(self):
        self.scan.set_rq_calibration(rotation_deg=27, mirror_axis='x')
        matrix = np.array([[1.01, .03], [-.004, .97]])
        centers = self.origin + self.xy @ matrix.T + [1., -.8]
        order = np.array([5, 2, 3, 0, 4, 1])
        self.centers[:] = centers[order]
        weights = np.array([1, 3, 4, 1, 2, 0.])
        sigma = np.random.default_rng(7).uniform(.01, .06, (6, 2))
        for options in (dict(ang=19), dict(output_frame='real'), dict(ewpc=True),
                        dict(peak_units='calibrated', center=self.origin)):
            fit = self.run_fit(**options, center_se=sigma, return_samples=True, n_samples=10,
                               fit_translation=True, intensity_array=weights, match_peaks='auto',
                               return_transform=True)
            ids = fit.diagnostics['matching_information'][0, 0]
            ref = self.ref[ids['inlier_reference_indices']]
            selected = ids['inlier_measured_indices']
            rng = _noise_seed(173, 0)
            samples = centers[order] + sigma * rng.standard_normal((10, 6, 2))
            control = self.scan.get_strains(samples[:, selected], ref, progress=False, **options,
                                            intensity_array=weights[selected], fit_translation=True,
                                            match_peaks='ordered')
            np.testing.assert_allclose(fit.samples[:, 0, 0], np.stack(tuple(control), axis=1), atol=1e-13)

    def test_batched_polar_agrees_with_scalar_fits_across_angle_cut(self):
        matrices = []
        for a in (-np.pi, -np.pi + 1e-10, -.9, 0., 1.1, np.pi - 1e-10, np.pi):
            c, s = np.cos(a), np.sin(a)
            matrices.append(np.array([[c, -s], [s, c]]) @ np.array([[.99, .07], [.07, 1.2]]))
        for real, basis in ((False, np.eye(2)), (True, np.array([[.8, .6], [.6, -.8]]))):
            for ewpc in (True, False):
                batch = _strain_components(np.stack(matrices), basis, real, ewpc)
                scalar = np.stack([_strain_components(m, basis, real, ewpc) for m in matrices])
                error = batch - scalar
                error[:, 3] = np.arctan2(np.sin(error[:, 3]), np.cos(error[:, 3]))
                np.testing.assert_allclose(error, 0., atol=1e-14)

    def test_shared_design_changes_with_indices_and_weights(self):
        self.centers[0, 0, 1] = np.nan
        self.centers[0, 1:, 3] = np.nan
        # Same support size, different rows, followed by only a weight change.
        weights = np.ones(self.shape + (6,))
        weights[0, 2, 4] = 5.
        ref = self.scan.get_strain_reference(self.centers, ~self.mask)
        args = dict(intensity_array=weights, fit_translation=True, return_samples=True)
        full = self.run_fit(ref, **args)
        for j in (1, 2):
            mask = np.zeros(self.shape, bool)
            mask[0, j] = True
            one = self.run_fit(ref, **args, real_mask=mask)
            self.assertEqual(one.uncertainty_status[0, j], 'success')
            np.testing.assert_array_equal(full.samples[:, 0, j], one.samples[:, 0, j])

    def test_chunk_boundary_preserves_shared_noise_and_prefix(self):
        ref = self.scan.get_strain_reference(self.centers, self.mask)
        args = dict(return_samples=True, real_mask=~self.mask)
        short = self.run_fit(ref, **args)
        long = self.run_fit(ref, n_samples=11000, **args)
        self.assertTrue(np.isfinite(long.samples[:, 1]).all())
        np.testing.assert_allclose(long.samples[:80, 1], short.samples[:, 1], atol=1e-14)

    def test_missing_errors_do_not_enter_as_perfect_scores(self):
        errors = np.full_like(self.centers, .05)
        errors[1, 2, 1] = np.nan
        self.centers[1, 0] = np.nan
        result = self.run_fit(center_se=errors)
        self.assertTrue(result.valid_mask[1, 2])
        self.assertEqual(result.uncertainty_status[1, 2], 'missing_center_se')
        self.assertEqual(result.uncertainty_status[1, 0], 'no_fit')
        self.assertTrue(np.isnan(result.exx_se[1, 2]))
        # Missing SE is harmless on an unused row.
        self.centers[1, 2, 1] = np.nan
        self.assertEqual(self.run_fit(center_se=errors).uncertainty_status[1, 2], 'success')
        ref = self.scan.get_strain_reference(self.centers, self.mask)
        errors[0, 0, 0] = np.nan
        result = self.run_fit(ref, center_se=errors)
        self.assertEqual(result.uncertainty_status[1, 1], 'missing_reference')

    def test_unstable_replicates_fail_closed_and_rotation_wraps(self):
        unstable = self.run_fit(center_se=100., return_samples=True)
        self.assertTrue(unstable.valid_mask.all())
        self.assertTrue(np.isnan(unstable.samples).all())
        np.testing.assert_array_equal(unstable.uncertainty_status, 'invalid_refit')
        self.centers[:] = self.origin - self.xy
        wrapped = self.run_fit(return_samples=True)
        self.assertTrue((wrapped.erot_se < .01).all())
        self.assertTrue((np.abs(wrapped.samples[..., 3] - wrapped.erot) < .1).all())

    def test_bootstrap_keeps_reflection_correlations_and_handles_sparse_support(self):
        self.centers[0, 0] -= self.xy * .035
        self.centers[0, 2] += self.xy * .035
        ref = self.scan.get_strain_reference(self.centers, self.mask)
        options = dict(reference_noise='bootstrap', return_samples=True, center_se=None)
        draws = self.run_fit(ref, **options)
        self.assertTrue((draws.exx_se > .001).all())
        np.testing.assert_allclose(draws.samples[..., 0], draws.samples[..., 1], atol=1e-14)
        np.testing.assert_array_equal(draws.samples[:, 1, 0], draws.samples[:, 1, 1])
        self.centers[0, 1:, 2] = np.nan
        sparse = self.scan.get_strain_reference(self.centers, self.mask)
        self.assertEqual(self.run_fit(sparse, **options).uncertainty_status[1, 1], 'missing_reference')
        self.assertEqual(self.run_fit(sparse, **options).uncertainty_status[0, 1], 'success')

    def test_incomplete_bootstrap_draw_invalidates_only_fits_using_missing_row(self):
        mask = np.ones(self.shape, bool)
        mask[1, 2] = False
        self.centers[0, 2, 1] = np.nan
        self.centers[1, :2, 1] = np.nan
        ref = self.scan.get_strain_reference(self.centers, mask, min_observations=2)
        self.assertEqual(ref.counts[1], 2)
        self.assertTrue(ref.valid_mask.all())
        result = self.run_fit(ref, reference_noise='bootstrap', n_samples=400,
                              center_se=None, return_samples=True)
        affected = np.isfinite(self.centers[..., 1, 0])
        self.assertTrue(result.valid_mask.all())
        np.testing.assert_array_equal(result.uncertainty_status[affected], 'missing_reference')
        np.testing.assert_array_equal(result.uncertainty_status[~affected], 'success')
        self.assertTrue(np.isnan(result.samples[:, affected]).all())
        self.assertTrue(np.isfinite(result.samples[:, ~affected]).all())
        np.testing.assert_allclose(result.exx, 0., atol=1e-14)

    def test_grouped_bootstrap_preserves_whole_unequal_groups_and_weights(self):
        labels = np.array([[5, 5, 0], [18, 18, 0]])
        mask = labels != 18
        mask[1, 2] = False
        weights = np.broadcast_to(np.arange(1., 7.).reshape(self.shape + (1,)), self.centers.shape[:-1])
        self.centers[0, 0] -= .02 * self.xy
        self.centers[0, 2] += .04 * self.xy
        ref = self.scan.get_strain_reference(self.centers, mask, method='weighted_mean', weights=weights)
        result = self.run_fit(ref, reference_noise='bootstrap', bootstrap_groups=labels,
                              return_samples=True, center_se=None, return_transform=True)
        # Group 5 has two contributors at scales .98 and 1, with weights
        # 1 and 2. Group 0 has one at scale 1.04 with weight 3.
        selected = _noise_seed(173, -1).integers(2, size=(80, 2))
        scale = np.array([1.04, (.98 + 2.) / 3.])[selected].mean(axis=1)
        np.testing.assert_allclose(result.samples[:, 1, 1, 0], 1. - 1. / scale, atol=1e-13)
        self.assertEqual(np.unique(scale).size, 3)
        labels[:] = 10
        self.assertEqual(result.bootstrap_groups[0, 0], 5)
        self.assertIs(result.bootstrap_groups, result.diagnostics['bootstrap_groups'])
        self.assertFalse(result.bootstrap_groups.flags.writeable)
        fig, _ = result.show(uncertainty=True, show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('grouped bootstrap', fig._suptitle.get_text())

    def test_bootstrap_support_is_number_of_independent_groups(self):
        labels = np.indices(self.shape)[0]
        self.centers[1, :, 2] = np.nan
        ref = self.scan.get_strain_reference(self.centers)
        self.assertEqual(ref.counts[2], 3)
        options = dict(reference_noise='bootstrap', center_se=None, n_samples=2)
        result = self.run_fit(ref, bootstrap_groups=labels, **options)
        np.testing.assert_array_equal(result.uncertainty_status[0], 'missing_reference')
        np.testing.assert_array_equal(result.uncertainty_status[1], 'success')
        for invalid in (self.mask, labels[0], labels * .5):
            with self.assertRaisesRegex(ValueError, 'integer labels'):
                self.run_fit(ref, **options, bootstrap_groups=invalid)
        with self.assertRaisesRegex(ValueError, 'two contributing groups'):
            self.run_fit(self.scan.get_strain_reference(self.centers, self.mask),
                         **options, bootstrap_groups=labels)
        with self.assertRaisesRegex(ValueError, 'requires'):
            self.run_fit(ref, bootstrap_groups=labels)

    def test_one_pattern_per_group_replays_the_position_bootstrap(self):
        labels = np.arange(6).reshape(self.shape)
        self.centers += np.random.default_rng(233).normal(0., .03, size=self.centers.shape)
        for method in ('mean', 'median', 'robust_mean', 'weighted_mean'):
            ref = self.scan.get_strain_reference(self.centers, method=method, center_se=.08)
            options = dict(reference_noise='bootstrap', center_se=None, n_samples=8, return_samples=True)
            positions = self.run_fit(ref, **options)
            grouped = self.run_fit(ref, bootstrap_groups=labels, **options)
            np.testing.assert_allclose(positions.samples, grouped.samples, atol=1e-12)
            self.assertTrue(np.isfinite(grouped.samples).all())

    def test_single_seed_replay_and_ragged_center_tables(self):
        self.centers = np.array([self.ref, self.ref[:4]], dtype=object)
        result = self.run_fit(random_state=None, return_samples=True)
        again = self.run_fit(random_state=result.random_state, return_samples=True)
        np.testing.assert_array_equal(again.samples, result.samples)
        np.testing.assert_array_equal(result.match_counts, [6, 4])
        self.assertTrue(np.isfinite(result.erot_se).all())
        fig, axes = result.show('erot', uncertainty=True, show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes[0].get_xlabel(), 'Pattern index')
        fig.canvas.draw()

    def test_show_masks_undefined_zeros_and_interval_bounds(self):
        self.centers[0, 0] += self.xy * [.01, .05]
        self.centers[0, 2] -= self.xy * .05
        result = self.run_fit()
        lower, upper = result.confidence_interval('exx', .95)
        np.testing.assert_allclose(lower, result.exx - 1.95996398454 * result.exx_se)
        np.testing.assert_allclose(upper, result.exx + 1.95996398454 * result.exx_se)
        original = result.exx.copy()
        fig, axes = result.show(component='exx', uncertainty=True, mask=self.mask, vmin=-.1, vmax=.2,
                                confidence_level=.95, cmap='coolwarm', show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes[0].images[0].get_clim(), (-.1, .2))
        np.testing.assert_array_equal(axes[2].images[0].get_array()[0], [-1, 0, 1])
        np.testing.assert_array_equal(axes[2].images[0].colorbar.get_ticks(), [-1, 0, 1])
        self.assertEqual(axes[2].images[0].colorbar.ax.get_ylim(), (-1.5, 1.5))
        self.assertTrue(np.ma.getmaskarray(axes[2].images[0].get_array())[1].all())
        np.testing.assert_array_equal(original, result.exx)
        fig.canvas.draw()
        fig, ax = result.show('exy', axis_units='pixels', show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(ax.get_xlabel(), 'Rx (px)')
        fig, axes = result.plot_reliability(show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('monte_carlo', axes[1, 2].get_title())
        for bad in (0, True, 1, np.nan):
            with self.assertRaisesRegex(ValueError, 'confidence_level'):
                result.confidence_interval('exx', bad)
        ref = self.scan.get_strain_reference(self.centers, np.arange(6).reshape(2, 3) == 0)
        shared = self.run_fit(ref)
        self.assertEqual(shared.exx_se[0, 0], 0.)
        fig, axes = shared.show(uncertainty=True, show=False)
        self.addCleanup(plt.close, fig)
        self.assertTrue(np.ma.getmaskarray(axes[2].images[0].get_array())[0, 0])
        with self.assertRaisesRegex(ValueError, 'uncertainty'):
            self.scan.get_strains(self.centers, self.ref, progress=False).show(uncertainty=True, show=False)

    def test_option_contracts(self):
        for kw in (dict(center_se=None), dict(random_state=-1), dict(random_state=True),
                   dict(n_samples=1), dict(n_samples=3.2), dict(center_se=-.1),
                   dict(center_se=[.1]*3), dict(uncertainty=None), dict(reference_noise='shared'),
                   dict(reference_noise='independent'), dict(reference_noise='bad'),
                   dict(reference_noise='bootstrap'), dict(reference_se=.2, reference_noise='fixed')):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.run_fit(**kw)
        ref = self.scan.get_strain_reference(self.centers, self.mask)
        self.centers[0, 0, 0, 0] += 1.
        with self.assertRaisesRegex(ValueError, 'contributors'):
            self.run_fit(ref)
        self.assertEqual(self.run_fit(ref, reference_noise='independent').reference_noise, 'independent')
