"""Reference identity, support, units and sensitivity to baseline choice."""

import unittest

import matplotlib.pyplot as plt
import numpy as np

from fourdenoise import HyperData, ReferenceSensitivity, StrainReference


class StrainReferenceTests(unittest.TestCase):
    def setUp(self):
        self.data = HyperData(np.zeros((3, 4, 51, 61)), real_units='nm',
                              real_conv_factor=(.8, .6), real_origin=(2, 4),
                              reciprocal_units='mrad', reciprocal_conv_factor=.05)
        self.origin = np.array([25., 30.])
        self.rows = np.array([[-14., 0.], [-9, 11], [9, 11], [14, 0], [9, -11], [-9, -11]])
        self.peaks = np.tile(self.rows + self.origin, (3, 4, 1, 1))
        self.first = np.indices((3, 4))[1] == 0
        self.second = np.indices((3, 4))[1] == 1
        self.options = dict(progress=False, match_peaks='ordered')

    def test_reference_is_independent_of_report_mask_and_inputs(self):
        self.peaks[:, 0, :, 1] += np.array([-1, 0., 1])[:, None]
        self.peaks[:, 1, :, 1] -= .025 * self.rows[:, 1]
        ref = self.data.get_strain_reference(self.peaks, mask=self.first)
        self.assertIsInstance(ref, StrainReference)
        np.testing.assert_array_equal(ref.centers, self.rows + self.origin)
        np.testing.assert_array_equal(ref.spread[:, 1], 1.)
        np.testing.assert_allclose(ref.center_se[:, 1], 1 / np.sqrt(3))
        np.testing.assert_array_equal(ref.indices, [[0, 0], [1, 0], [2, 0]])
        result = self.data.get_strains(self.peaks, ref, real_mask=self.second, **self.options)
        np.testing.assert_array_equal(result.valid_mask, self.second)
        np.testing.assert_allclose(result.exx[self.second], .025)
        self.assertIs(result.reference, ref)
        self.assertEqual(len(result), 4)
        self.first[:] = False
        self.peaks[:] = 100
        self.assertEqual(ref.contributing_mask.sum(), 3)
        self.assertEqual(ref.mask.sum(), 3)
        np.testing.assert_array_equal(ref.observations[1], self.rows + self.origin)
        with self.assertRaises(ValueError):
            ref.centers[0] = 0.

    def test_missing_pairs_preserve_original_indices(self):
        self.peaks[0, 0, :, 0] = np.nan
        self.peaks[1, 0, 2, 1] = np.inf
        self.peaks[:, 0, 4] = np.nan
        ref = self.data.get_strain_reference(self.peaks, self.first, min_observations=2)
        np.testing.assert_array_equal(ref.counts, [2, 2, 1, 2, 0, 2])
        np.testing.assert_array_equal(ref.valid_mask, [1, 1, 0, 1, 0, 1])
        self.assertEqual(ref.contributing_mask.sum(), 2)
        self.assertTrue(np.isnan(ref.centers[[2, 4]]).all())
        result = self.data.get_strains(self.peaks, ref, return_transform=True, **self.options)
        info = result.diagnostics['matching_information'][1, 1]
        np.testing.assert_array_equal(info['inlier_measured_indices'], [0, 1, 3, 5])
        self.assertLess(abs(result.exy[1, 1]), 1e-13)

    def test_robust_and_median_control_one_contaminating_pattern(self):
        self.peaks[-1, -1] += [5., -10.]
        clean = self.rows + self.origin
        mean = self.data.get_strain_reference(self.peaks)
        self.assertGreater(np.linalg.norm(mean.centers - clean), 1.)
        for method in ('robust_mean', 'median'):
            ref = self.data.get_strain_reference(self.peaks, method=method)
            np.testing.assert_allclose(ref.centers, clean, atol=1e-12)
            self.assertTrue(np.isfinite(ref.center_se).all())
            self.assertTrue(np.all(ref.spread > 1))
            again = self.data.get_strain_reference(self.peaks, method=method)
            np.testing.assert_array_equal(ref.center_se, again.center_se)

    def test_precision_weights_and_explicit_weights(self):
        self.peaks[1, 0, :, 1] += 1.
        self.peaks[2, 0, :, 1] += 3.
        se = np.ones_like(self.peaks)
        se[1, 0] = .5
        se[2, 0] = np.nan
        w = 1. / np.mean(se**2, axis=-1)
        for options in (dict(center_se=se), dict(weights=w)):
            ref = self.data.get_strain_reference(self.peaks, self.first, method='weighted_mean', **options)
            np.testing.assert_allclose(ref.centers, self.rows + self.origin + [0, .8])
            np.testing.assert_allclose(ref.center_se[:, 1], .5)
            np.testing.assert_array_equal(ref.counts, 2)
            self.assertEqual(ref.contributing_mask.sum(), 2)
        self.assertTrue(np.isnan(w[2, 0]).all())

    def test_measurement_selection_and_reference_options(self):
        y, x = np.mgrid[:51, :61]
        image = np.full_like(y, 4., dtype=float)
        for j, (ky, kx) in enumerate(self.peaks[0, 0]):
            image += (1 if j == 0 else 100) * np.exp(-((y-ky)**2+(x-kx)**2)/2)
        self.data.array[:] = image
        measured = self.data.get_centers(4, self.peaks[0, 0], method='gaussian_background',
                                        noise_sigma=1., return_details=True, progress=False)
        measured.status[1, 0, 2] = 'masked'
        measured.processed_mask[0, 0] = False
        ref = self.data.get_strain_reference(measured, self.first, min_snr=5, method='weighted_mean')
        np.testing.assert_array_equal(ref.counts, [0, 2, 1, 2, 2, 2])
        self.assertTrue(np.isfinite(ref.observation_se[:, 1]).all())
        self.assertTrue(np.isnan(ref.center_se[2]).all())
        compare = self.data.reference_sensitivity(measured, [self.first, self.second],
                                                 reference_options={'min_observations': 2},
                                                 min_snr=5, **self.options)
        np.testing.assert_array_equal(compare.references[0].valid_mask, [0, 1, 0, 1, 1, 1])
        self.assertFalse(compare.common_mask[0, 0])

    def test_calibration_and_stack(self):
        stack = HyperData(np.zeros((3, 51, 61)), reciprocal_units='mrad', reciprocal_conv_factor=.05)
        values = (self.peaks[:, 0] - self.origin) * [-.05, .05]
        ref = stack.get_strain_reference(values, [True, True, False], peak_units='calibrated')
        result = stack.get_strains(values, ref, peak_units='calibrated', **self.options)
        np.testing.assert_allclose(result.eyy, 0, atol=1e-13)
        with self.assertRaisesRegex(ValueError, 'peak_units'):
            stack.get_strains(values, ref, **self.options)
        other = HyperData(stack.array, reciprocal_units='1/nm', reciprocal_conv_factor=1.)
        with self.assertRaisesRegex(ValueError, 'units'):
            other.get_strains(values, ref, peak_units='calibrated', **self.options)
        pixels = self.data.get_strain_reference(self.peaks)
        with self.assertRaisesRegex(ValueError, 'shape'):
            HyperData(np.ones((3, 50, 60))).get_strains(self.peaks[:, 0], pixels, **self.options)

    def test_pixel_reference_checks_detector_calibration_not_scan_shape(self):
        stack = HyperData(self.data.array[:, 0], reciprocal_units='mrad', reciprocal_conv_factor=.05)
        pixels = stack.get_strain_reference(self.peaks[:, 0])
        for units, factor in (('1/nm', .05), ('mrad', .04)):
            other = HyperData(self.data.array, reciprocal_units=units, reciprocal_conv_factor=factor)
            with self.assertRaisesRegex(ValueError, 'pixel calibration'):
                other.get_strains(self.peaks, pixels, **self.options)
        compatible = HyperData(self.data.array, reciprocal_units='mrad', reciprocal_conv_factor=.05)
        fitted = compatible.get_strains(self.peaks, pixels, **self.options)
        self.assertTrue(fitted.valid_mask.all())
        self.assertEqual(fitted.exx.shape, self.data.scan_shape)

    def test_sensitivity_preserves_offsets_and_counts_signs(self):
        self.peaks[:, 1, :, 1] += .04 * self.rows[:, 1]
        self.peaks[:, 2:, :, 1] += .02 * self.rows[:, 1]
        self.peaks[1, 3] = np.nan
        comparison = self.data.reference_sensitivity(self.peaks, [self.first, self.second], **self.options)
        self.assertIsInstance(comparison, ReferenceSensitivity)
        self.assertEqual(comparison.common_mask.sum(), 11)
        summary = comparison.compare('exx', zero_tolerance=.001)
        self.assertEqual(summary['sign_change_count'][1], 5)
        expected = np.array([1., 1.04, 1.02]) * (1. - 1. / 1.04)
        np.testing.assert_allclose(summary['difference'][1, 0, :3], expected)
        self.assertAlmostEqual(summary['offset'][1], np.average(expected, weights=[3, 3, 5]))
        self.assertAlmostEqual(np.nanmean(summary['centered_difference'][1]), 0.)
        self.assertTrue(np.isnan(summary['difference'][:, 1, 3]).all())
        self.assertFalse(summary['sign_changed'][:, 1, 3].any())
        self.assertEqual(comparison.compare('exx', zero_tolerance=.03)['sign_change_count'].sum(), 0)
        self.assertLess(comparison.compare('eyy')['spatial_rms'][1], 1e-13)

    def test_rotation_sensitivity_uses_short_arc(self):
        comparison = self.data.reference_sensitivity(self.peaks, [self.first, self.second], **self.options)
        comparison.results[0].erot[:] = np.pi - .02
        comparison.results[1].erot[:] = -np.pi + .03
        changes = comparison.compare('erot')
        self.assertAlmostEqual(changes['offset'][1], .05)
        self.assertFalse(changes['sign_changed'].any())
        self.assertFalse(changes['sign_disagreement'].any())
        np.testing.assert_allclose(changes['span'], .05)

    def test_alternative_sign_disagreement_even_when_baseline_is_zero(self):
        self.peaks[:, 1] += self.rows * .02
        self.peaks[:, 2] -= self.rows * .02
        self.peaks[0, 3] = np.nan
        masks = [self.first, self.second, np.indices(self.first.shape)[1] == 2]
        study = self.data.reference_sensitivity(self.peaks, masks, **self.options)
        summary = study.compare('exx', zero_tolerance=.001)
        self.assertFalse(summary['sign_changed'][:, :, 0].any())
        self.assertTrue(summary['sign_disagreement'][:, 0].all())
        self.assertFalse(summary['sign_disagreement'][0, 3])
        self.assertTrue(np.isnan(summary['span'][0, 3]))
        self.assertEqual(summary['sign_disagreement_count'], 5)
        np.testing.assert_allclose(summary['span'][:, 0], 1. / .98 - 1. / 1.02)
        permuted = self.data.reference_sensitivity(self.peaks, masks[::-1], **self.options)
        other = permuted.compare('exx', zero_tolerance=.001)
        np.testing.assert_array_equal(summary['span'], other['span'])
        np.testing.assert_array_equal(summary['sign_disagreement'], other['sign_disagreement'])
        self.assertEqual(study.compare(zero_tolerance=.03)['sign_disagreement_count'], 0)
        fig, axes = study.show(candidate='all', show=False, zero_tolerance=.001)
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        self.assertEqual(axes.shape, (3,))
        self.assertIn('5 / 11', axes[2].get_title())
        for result, angle in zip(study.results, (np.pi - .02, -np.pi + .03, np.pi - .09)):
            result.erot[:] = angle
        rotation = study.compare('erot')
        self.assertEqual(rotation['sign_disagreement_count'], 0)
        np.testing.assert_allclose(rotation['span'][summary['common_mask']], .12)

    def test_display_scan_calibration_sign_and_figure_ownership(self):
        self.peaks[:, 1] += self.rows * .02
        comparison = self.data.reference_sensitivity(self.peaks, [self.first, self.second], **self.options)
        self.assertEqual(comparison.compare()['sign_change_count'].sum(), 0)
        fig, axes = comparison.show(show=False)
        self.addCleanup(plt.close, fig)
        np.testing.assert_allclose(axes[0, 0].images[0].get_extent(), [3.7, 6.1, 4., 1.6])
        self.assertEqual(axes[0, 0].images[0].get_clim(), axes[0, 1].images[0].get_clim())
        fig.canvas.draw()
        ref = comparison.references[0]
        fig, axes = ref.show(axis_units='pixels', show=False)
        self.addCleanup(plt.close, fig)
        self.assertTrue(axes[1].yaxis_inverted())
        self.assertEqual(len(axes[1].texts), 6)
        fig.canvas.draw()
        for kwargs in (dict(candidate=0), dict(component='ex'), dict(zero_tolerance=-.2)):
            with self.assertRaises(ValueError):
                comparison.show(show=False, **kwargs)
        comparison.results[1].exx[:] = np.nan
        with self.assertRaisesRegex(ValueError, 'No common'):
            comparison.compare()

    def test_stack_plots_and_reproducible_reference_bootstrap(self):
        stack = HyperData(self.data.array[0], reciprocal_units='mrad', reciprocal_conv_factor=.2)
        centers = self.peaks[0].copy() - self.origin
        centers[:2] += self.rows * .01
        masks = [np.arange(4) < 2, np.arange(4) >= 2]
        compare = stack.reference_sensitivity(
            centers, masks, method='median', peak_units='calibrated', **self.options,
        )
        for obj in (compare, compare.references[1]):
            fig, axes = obj.show(show=False)
            self.addCleanup(plt.close, fig)
            self.assertEqual(axes.flat[0].get_xlabel(), 'Pattern index')
            fig.canvas.draw()
        self.assertFalse(axes[1].yaxis_inverted())

    def test_validation(self):
        for options in (dict(mask=self.first.astype(float)), dict(mask=np.zeros_like(self.first)),
                        dict(mask=[True]), dict(min_observations=True), dict(min_observations=13),
                        dict(method='guess'), dict(weights=[1]), dict(center_se=-1),
                        dict(center_se=[1, 2, 3]), dict(method='weighted_mean'),
                        dict(method='weighted_mean', weights=-np.ones(self.peaks.shape[:-1]))):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.data.get_strain_reference(self.peaks, **options)
        ragged = np.empty((3, 4), object)
        for i in np.ndindex(ragged.shape):
            ragged[i] = self.peaks[i][:i[0]+2]
        with self.assertRaisesRegex(ValueError, 'indexed'):
            self.data.get_strain_reference(ragged)
        with self.assertRaisesRegex(ValueError, 'two'):
            self.data.reference_sensitivity(self.peaks, [self.first])
        with self.assertRaisesRegex(ValueError, 'ref_centers'):
            self.data.reference_sensitivity(self.peaks, [self.first, self.second], ref_centers=self.rows)
        with self.assertRaisesRegex(ValueError, 'Cartesian'):
            self.data.to_polar(progress=False).get_strain_reference(self.peaks)
