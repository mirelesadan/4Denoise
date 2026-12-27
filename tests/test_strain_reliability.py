"""Check actual reporting frames, missing data and conditional uncertainty."""

import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from fourdenoise import HyperData, RealSpace


class StrainReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.data = HyperData(np.zeros((2, 2, 31, 31)), real_units='nm', real_conv_factor=.25,
                              reciprocal_units='mrad', reciprocal_conv_factor=.02)
        self.data.set_rq_calibration(rotation_deg=37., mirror_axis='x')
        angles = np.arange(6) * (np.pi / 3)
        self.ref = 10 * np.column_stack((np.sin(angles), np.cos(angles)))
        self.measured = np.tile(self.ref, (2, 2, 1, 1))
        self.options = dict(center=(0, 0), match_peaks='ordered', progress=False)

    def test_reference_fraction_support_mask_and_plot(self):
        self.measured[0, 1, 1] = np.nan
        self.measured[1, 0, 1:] = np.nan
        mask = np.array([[True, True], [True, False]])
        result = self.data.get_strains(self.measured, self.ref, real_mask=mask,
                                       uncertainty='jackknife', **self.options)
        np.testing.assert_array_equal(result.reference_counts, [[6, 6], [6, 0]])
        np.testing.assert_allclose(result.matched_fraction, [[1, 5 / 6], [0, np.nan]])
        np.testing.assert_allclose(result.angular_coverage, [[5 / 6, 4 / 6], [np.nan, np.nan]])
        np.testing.assert_allclose(result.directional_balance, [[1, .8], [np.nan, np.nan]])
        np.testing.assert_array_equal(result.uncertainty_status, [['success', 'success'], ['no_fit', 'masked']])
        np.testing.assert_array_equal(result.quality_mask(), [[True, True], [False, False]])
        np.testing.assert_array_equal(result.quality_mask(min_matches=6, max_relative_rmse=.03,
                                                        min_matched_fraction=.6),
                                      [[True, False], [False, False]])
        for criterion in (dict(min_directional_balance=.9), dict(min_angular_coverage=.75),
                          dict(min_matched_fraction=.95)):
            self.assertEqual(result.quality_mask(**criterion).sum(), 1)
        np.testing.assert_array_equal(result.quality_mask(max_strain_se=1e-9, max_rotation_se=1e-9,
                                                         max_condition_number=2, max_strain_change=1e-9),
                                      result.valid_mask)
        for name in ('erot_se', 'matched_fraction', 'max_strain_change', 'angular_coverage'):
            self.assertEqual(result.as_real_space(name).units, 'nm')
        self.assertEqual(result.as_real_space('erot_se').value_units, 'rad')
        fig, axes = result.plot_reliability(show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('jackknife', axes[1, 2].get_title())

    def test_fixed_assignment_jackknife_matches_independent_refits(self):
        # Unequal weights, fitted offset, held-out zero-weight row and a
        # different reporting basis. No sampling or matching changes.
        values = self.ref @ np.array(((1.02, .025), (-.013, .98))) + (2, -1)
        values[3] += [.18, -.036]
        weights = np.array([1., 0, 1, 3, 4, 1.5])
        for options in (dict(output_frame='real'), dict(ang=21), dict(ewpc=True),
                        dict(output_frame='real', peak_units='calibrated')):
            common = dict(**self.options, **options, fit_translation=True)
            result = self.data.get_strains(values[None], self.ref, intensity_array=weights,
                                           return_transform=True, uncertainty='jackknife', **common)
            expected_rows = []
            for i in np.flatnonzero(weights):
                keep = (weights > 0) & (np.arange(6) != i)
                sub = self.data.get_strains(values[None, keep], self.ref[keep],
                                            intensity_array=weights[keep], **common)
                expected_rows.append([part[0] for part in sub])
            rows = np.asarray(expected_rows)
            errors = rows.std(axis=0) * np.sqrt(len(rows) - 1)
            actual = [field[0] for field in (result.exx_se, result.eyy_se, result.exy_se, result.erot_se)]
            np.testing.assert_allclose(actual, errors, atol=1e-13)
            changes = result.diagnostics['matching_information'][0]['leave_one_out_changes']
            self.assertTrue(np.isnan(changes[1]).all())
            np.testing.assert_allclose(changes[weights > 0], rows - np.array(result[:4]).T, atol=1e-13)
            self.assertAlmostEqual(result.max_strain_change[0], np.nanmax(np.abs(changes[:, :3])))
            self.assertFalse(result.quality_mask(max_strain_se=1e-7).any())
            self.assertEqual(len(result), 5)

    def test_jackknife_uses_retained_pairs_after_gating(self):
        measured = self.ref[[5, 1, 3, 2, 0]] + [.02, -.03]
        measured = np.vstack([measured, [2, -2]])
        result = self.data.get_strains(measured[None], self.ref, center=(0, 0), progress=False,
                                       match_peaks='iterative', match_radius=.8,
                                       uncertainty='jackknife', return_transform=True)
        self.assertAlmostEqual(result.matched_fraction[0], 5 / 6)
        self.assertEqual(result.uncertainty_status[0], 'success')
        info = result.diagnostics['matching_information'][0]
        self.assertEqual(info['leave_one_out_changes'].shape, (5, 4))
        np.testing.assert_array_equal(info['unmatched_measured_indices'], [5])
        fig, ax = result.plot_matches(0, show_influence=True, show=False)
        self.addCleanup(plt.close, fig)
        labels = ax.get_legend_handles_labels()[1]
        i = np.nanargmax(np.abs(info['leave_one_out_changes'][:, :3])) // 3
        m, r = info['inlier_measured_indices'][i], info['inlier_reference_indices'][i]
        self.assertTrue(any(f'Omit measured {m}, ref {r}' in label for label in labels))
        fig.canvas.draw()
        box = fig.legends[0].get_window_extent()
        self.assertLessEqual(box.x1, fig.bbox.x1)
        self.assertGreaterEqual(box.x0, ax.get_window_extent().x1)
        marker = next(obj for obj in ax.collections if obj.get_label().startswith('Omit'))
        np.testing.assert_allclose(marker.get_offsets(), measured[[m], ::-1])

    def test_influence_plot_requires_complete_refits(self):
        for method, reason in ((None, 'uncertainty'), ('jackknife', 'insufficient_pairs')):
            fit = self.data.get_strains(self.ref[None, :2], self.ref[:2], uncertainty=method,
                                        return_transform=True, **self.options)
            with self.assertRaisesRegex(ValueError, reason):
                fit.plot_matches(0, show_influence=True, show=False)

    def test_batched_deletions_and_scalar_fallback_agree(self):
        rng = np.random.default_rng(109)
        for n in (4, 18, 65):
            ref = rng.normal(size=(n, 2)) * 8
            measured = ref @ np.array([[1., -.08], [.11, .97]]) + rng.normal(size=(n, 2)) * .02
            options = dict(**self.options, fit_translation=True, uncertainty='jackknife',
                           return_transform=True, intensity_array=rng.uniform(.2, 2, n))
            actual = self.data.get_strains(measured[None], ref, **options)
            with patch('fourdenoise_strain._deletion_transforms', side_effect=np.linalg.LinAlgError):
                checked = self.data.get_strains(measured[None], ref, **options)
            for result in [actual, checked]:
                self.assertEqual(result.uncertainty_status[0], 'success')
            key = 'leave_one_out_changes'
            np.testing.assert_allclose(actual.diagnostics['matching_information'][0][key],
                                       checked.diagnostics['matching_information'][0][key], atol=1e-13)

    def test_deletions_respect_user_condition_limit(self):
        ref = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        result = self.data.get_strains(ref[None], ref, max_condition_number=1.2,
                                       uncertainty='jackknife', **self.options)
        self.assertTrue(result.valid_mask[0])
        self.assertEqual(result.uncertainty_status[0], 'invalid_refit')
        self.assertTrue(np.isnan(result.max_strain_change[0]))

    def test_ill_posed_deletions_are_not_averaged_away(self):
        for reference, state in (
                (np.array([[1., 0], [0, 1]]), 'insufficient_pairs'),
                (np.array([[1., 0], [-1, 0], [0, 1]]), 'invalid_refit')):
            result = self.data.get_strains(reference[None], reference, uncertainty='jackknife', **self.options)
            self.assertEqual(result.uncertainty_status[0], state)
            self.assertTrue(result.valid_mask[0])
            self.assertFalse(result.quality_mask(max_strain_change=.99)[0])
            self.assertTrue(np.isnan(result.exx_se[0]))

    def test_rotation_crosses_branch_cut_and_stays_local(self):
        positions = -self.ref.copy()
        positions[0, 0] += .02
        positions[3, 0] += .019
        result = self.data.get_strains(positions[None], self.ref, return_transform=True,
                                       uncertainty='jackknife', **self.options)
        self.assertLess(result.erot_se[0], .01)
        self.assertGreater(result.erot_se[0], 1e-6)
        shifts = result.diagnostics['matching_information'][0]['leave_one_out_changes'][:, -1]
        self.assertLess(max(np.abs(shifts)), .01)
        self.assertGreater(np.max(np.abs(result.erot[0] + shifts)), np.pi)

    def test_quality_validation_and_default_cost(self):
        result = self.data.get_strains(self.measured, self.ref, **self.options)
        self.assertIsNone(result.exx_se)
        self.assertIsNone(result.diagnostics)
        self.assertEqual(len(result), 4)
        with self.assertRaisesRegex(ValueError, 'jackknife'):
            result.quality_mask(max_strain_se=.05)
        for options in (dict(min_matches=1.1), dict(min_matches=True), dict(min_matched_fraction=-1),
                        dict(min_angular_coverage=1.1), dict(max_relative_rmse=np.nan),
                        dict(min_directional_balance='no'), dict(max_condition_number=np.inf)):
            with self.assertRaises(ValueError):
                result.quality_mask(**options)
        with self.assertRaisesRegex(ValueError, 'uncertainty'):
            self.data.get_strains(self.measured, self.ref, uncertainty='std', **self.options)
        fig, axes = result.plot_reliability(show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('Condition', axes[1, 2].get_title())

    def test_display_mask_controls_limits_without_mutation(self):
        values = np.array([[1., -2], [4., 1e5]])
        display = RealSpace(values)
        visible = np.array([[True, True], [False, False]])
        fig, ax = display.show(mask=visible, symmetric=True, percentiles=(0, 100), show=False)
        self.addCleanup(plt.close, fig)
        np.testing.assert_array_equal(ax.images[0].get_array().mask, ~visible)
        self.assertEqual(ax.images[0].get_clim(), (-2, 2))
        np.testing.assert_array_equal(display.array, [[1., -2], [4., 1e5]])
        for bad in (np.zeros_like(visible), np.ones((2, 1), bool), np.ones((2, 2))):
            with self.assertRaises(ValueError):
                display.show(mask=bad, show=False)
