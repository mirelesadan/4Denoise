"""Recover known transforms and inspect assignment decisions without re-fitting."""
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

import fourdenoise as fd


class IterativeStrainTests(unittest.TestCase):
    def setUp(self):
        self.data = fd.HyperData(
            np.zeros((2, 3, 60, 84)), real_units='nm', real_conv_factor=(1.5, -0.5),
            real_origin=(10, 7), reciprocal_units='mrad', reciprocal_conv_factor=0.1,
        )
        self.origin = np.array([29.5, 41.5])
        self.offsets = np.array([
            [0, 10], [0, -10], [10, 0], [-10, 0], [8, 9], [8, -9], [-8, 9],
            [-8, -9], [0, 12], [0, -12], [0, 17], [20, -2],
        ], float)
        self.matrix = np.array([[1.04, 0.0], [0.0, 0.96]])
        self.ref = self.offsets + self.origin
        self.measured = self.offsets @ self.matrix.T + self.origin
        self.measured = np.vstack([self.measured, self.ref[-2] + [0, -0.05], [2, 2]])
        self.mask = np.array([[True, True, False], [True, False, True]])

    def fit(self, **options):
        defaults = dict(centers=np.broadcast_to(self.measured, (2, 3) + self.measured.shape),
                        ref_centers=self.ref, real_mask=self.mask, match_peaks='iterative',
                        return_transform=True, match_radius=0.75, progress=False)
        defaults.update(options)
        return self.data.get_strains(**defaults)

    def test_recovers_distractor_and_gains_out_of_gate_peak(self):
        once = self.fit(match_peaks='auto')
        result = self.fit()
        np.testing.assert_array_equal(result.initial_match_counts, once.match_counts)
        self.assertGreater(once.fit_rmse[0, 0], 0.1)
        self.assertGreater(result.match_counts[0, 0], once.match_counts[0, 0])
        self.assertEqual(result.match_counts[0, 0], len(self.ref))
        self.assertEqual(result.peak_origin, tuple(self.origin))
        self.assertEqual(result.peak_origin_source, 'image midpoint')
        self.assertEqual(result.matching_steps[0, 0], 2)
        self.assertEqual(result.matching_steps[0, 2], 0)
        np.testing.assert_array_equal(result.valid_mask, self.mask)
        np.testing.assert_allclose(result.diagnostics['transforms'][0, 0], self.matrix, atol=1e-13)
        np.testing.assert_allclose(result.exx[self.mask], 0.04, atol=1e-13)
        np.testing.assert_allclose(result.eyy[self.mask], -0.04, atol=1e-13)
        np.testing.assert_allclose(result.fit_rmse[self.mask], 0, atol=1e-13)
        info = result.diagnostics['matching_information'][0, 0]
        self.assertEqual(info['stop_reason'], 'stable_pairs')
        self.assertEqual(info['selected_iteration'], 2)
        self.assertLess(info['history'][-1]['rmse'], info['history'][0]['rmse'])
        np.testing.assert_array_equal(info['unmatched_measured_indices'], [12, 13])
        np.testing.assert_array_equal(info['inlier_measured_indices'], np.arange(12))
        np.testing.assert_array_equal(info['initial_transform'], np.eye(2))
        self.assertIsNone(result.diagnostics['matching_information'][0, 2])
        self.assertAlmostEqual(result.condition_numbers[0, 0], np.linalg.cond(self.offsets))

    def test_one_pass_is_auto_and_default_is_lightweight(self):
        auto = self.fit(match_peaks='auto', return_transform=False)
        once = self.fit(matching_iterations=1)
        np.testing.assert_array_equal(once.fit_rmse, auto.fit_rmse)
        self.assertIsNone(auto.diagnostics)
        self.assertEqual(len(auto), 4)
        self.assertEqual(len(once), 5)
        with self.assertRaisesRegex(ValueError, 'return_transform'):
            auto.plot_matches((0, 0))
        for key in ('matching_steps', 'condition_numbers'):
            view = auto.as_real_space(key)
            self.assertEqual(view.units, 'nm')
            self.assertEqual(view.origin, (10, 7))

    def test_reflection_is_not_reported_as_a_deformation_rotation(self):
        reflected = np.broadcast_to(self.origin + self.offsets * [-1, 1], (2, 3) + self.ref.shape)
        result = self.fit(centers=reflected, match_peaks='ordered')
        self.assertFalse(result.valid_mask.any())
        np.testing.assert_array_equal(result.fit_status[self.mask], 'reflected_transform')
        self.assertTrue(np.isnan(result.erot).all())
        self.assertTrue(np.isnan(result.exx).all())
        self.assertEqual(result.diagnostics['matching_information'][0, 0]['stop_reason'],
                         'reflected_transform')

    def test_compact_and_detailed_fits_agree_for_all_assignment_modes(self):
        for mode in ('auto', 'iterative', 'ordered', 'nearest', 'hungarian'):
            with self.subTest(mode=mode):
                detailed = self.fit(match_peaks=mode)
                compact = self.fit(match_peaks=mode, return_transform=False)
                for name in ('exx', 'eyy', 'exy', 'erot', 'fit_rmse',
                             'match_counts', 'fit_status', 'matching_steps'):
                    np.testing.assert_array_equal(getattr(detailed, name), getattr(compact, name))
        with patch('fourdenoise_strain.cdist', side_effect=AssertionError("unneeded assignment")):
            self.fit(match_peaks='ordered', fit_translation=True, return_transform=False)

    def test_known_rotation_weighted_translation_and_mirrored_frame(self):
        self.data.set_rq_calibration(32, mirror_axis='x')
        theta = np.deg2rad(27)
        matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        shift = np.array([2.1, -3.6])
        new = self.origin + self.offsets @ matrix.T + shift
        permutation = np.arange(len(new) - 1, -1, -1)
        new = np.vstack(([np.nan, np.nan], new[permutation], [1, 1]))
        weights = np.r_[1., np.linspace(1, 4, len(self.ref)), 0]
        result = self.fit(
            centers=np.broadcast_to(new, (2, 3) + new.shape),
            intensity_array=weights, intensity_percentile=2, intensity_clip='lower',
            fit_translation=True, initial_rotation=26, output_frame='real',
            reject_peak_outliers=True,
        )
        for key in ('exx', 'eyy', 'exy'):
            np.testing.assert_allclose(getattr(result, key)[self.mask], 0, atol=1e-13)
        np.testing.assert_allclose(result.erot[self.mask], -theta, atol=1e-13)
        np.testing.assert_allclose(result.diagnostics['translations'][0, 0], shift, atol=1e-13)
        info = result.diagnostics['matching_information'][0, 0]
        np.testing.assert_array_equal(info['invalid_measured_indices'], [0])
        np.testing.assert_array_equal(info['intensity_filtered_indices'], [13])
        np.testing.assert_array_equal(info['inlier_measured_indices'], permutation + 1)
        np.testing.assert_array_equal(info['rejected_measured_indices'], [])
        self.assertEqual(result.outlier_counts[0, 0], 0)

    def test_final_inlier_residuals_and_rejection_indices(self):
        measured = self.measured[:12].copy()
        measured[2] += [1.5, -1.1]
        # Its distance from the initial prediction is ~2.2 pixels. A
        # smaller gate never pairs it; a larger gate tests fit rejection.
        outside = self.fit(centers=np.broadcast_to(measured, (2, 3) + measured.shape),
                           match_radius=1.75, reject_peak_outliers=True)
        unmatched = outside.diagnostics['matching_information'][0, 0]
        self.assertIn(2, unmatched['unmatched_measured_indices'])
        self.assertEqual(outside.outlier_counts[0, 0], 0)
        result = self.fit(
            centers=np.broadcast_to(measured, (2, 3) + measured.shape),
            match_radius=2.5, reject_peak_outliers=True, outlier_method='robust_zscore',
            outlier_space='cartesian', outlier_max_iterations=1,
        )
        info = result.diagnostics['matching_information'][0, 0]
        self.assertIn(2, info['rejected_measured_indices'])
        self.assertEqual(result.outlier_counts[0, 0], 1)
        np.testing.assert_allclose(result.diagnostics['transforms'][0, 0], self.matrix, atol=1e-12)
        np.testing.assert_allclose(info['residual_distances'][info['inlier_mask']], 0, atol=1e-12)
        self.assertAlmostEqual(info['residual_distances'][2], np.hypot(1.5, 1.1))
        fig, ax = result.plot_matches((0, 0), show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('Rejected measured', ax.get_legend_handles_labels()[1])
        self.assertEqual(sum(isinstance(c, LineCollection) for c in ax.collections), 2)

    def test_origin_rules_and_explicit_centroid(self):
        self.data.center_beam_metadata = dict(shape=self.data.pattern_shape, center_px=(25.5, 46))
        result = self.fit(peak_units='calibrated')
        np.testing.assert_allclose(result.peak_origin, [0.4, 0.45])
        self.assertEqual(self.fit(center='midpoint').peak_origin, tuple(self.origin))
        self.assertEqual(self.fit(center='centroid').peak_origin, tuple(self.ref.mean(axis=0)))
        self.assertEqual(self.fit(center=(1, 9)).peak_origin, (1, 9))
        self.data.center_beam_metadata = None
        self.assertEqual(self.fit(peak_units='calibrated').peak_origin, (0, 0))

    def test_plot_coordinates_status_no_refit_and_equal_aspect(self):
        result = self.fit()
        original_reference = self.ref.copy()
        self.ref.fill(-1)
        self.measured.fill(-1)
        fig, ax = result.plot_matches((0, 0), show=False)
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        self.assertTrue(ax.yaxis_inverted())
        self.assertEqual(ax.get_aspect(), 1)
        self.assertIn('Kx', ax.get_xlabel())
        self.assertIn('Ky', ax.get_ylabel())
        expected = (original_reference - self.origin) @ self.matrix.T + self.origin
        np.testing.assert_allclose(ax.collections[1].get_offsets(), expected[:, ::-1])
        self.assertIn('Unmatched measured', ax.get_legend_handles_labels()[1])
        fig2, axes = result.plot_diagnostics(show=False)
        self.addCleanup(plt.close, fig2)
        fig2.canvas.draw()
        self.assertEqual(axes.shape, (2, 3))
        self.assertIn('nm', axes[0, 0].get_xlabel())
        self.assertTrue(axes[0, 1].images[0].get_array().mask[0, 2])
        self.assertFalse(axes[0, 1].images[0].get_array().mask[0, 0])
        self.assertEqual(len(axes[-1, -1].patches), 2)
        with self.assertRaisesRegex(ValueError, 'masked'):
            result.plot_matches((0, 2))
        for index in (3, (2, 0), (1, -1), ('x', 1), None):
            with self.assertRaisesRegex(ValueError, 'index'):
                result.plot_matches(index, show=False)

    def test_stack_plot_uses_calibrated_ky_up_and_integer_index(self):
        calibrated = np.array([[0.1, 0.6], [1, 0], [-0.5, 0.2]])
        result = self.data.get_strains(centers=calibrated[None], ref_centers=calibrated,
                                       peak_units='calibrated', return_transform=True, progress=False)
        fig, ax = result.plot_matches(0, show=False, show_unmatched=False, show_residuals=False)
        self.addCleanup(plt.close, fig)
        self.assertFalse(ax.yaxis_inverted())
        self.assertEqual(ax.get_ylabel(), 'Ky (mrad)')
        self.assertFalse(any(isinstance(c, LineCollection) for c in ax.collections))
        fig, axes = result.plot_diagnostics(show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes[0, 0].get_xlabel(), 'Pattern index')

    def test_invalid_inputs_and_failed_match_status(self):
        for options in (dict(matching_iterations=0), dict(matching_iterations=2.5),
                        dict(matching_iterations=True), dict(match_peaks='bad'),
                        dict(min_peak_pairs=1), dict(centers=[[np.zeros((2, 3))]], real_mask=None)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.fit(**options)
        with self.assertRaisesRegex(TypeError, 'Boolean'):
            self.fit(real_mask=self.mask.astype(int))
        result = self.fit(match_radius=1e-4)
        self.assertFalse(result.valid_mask.any())
        self.assertEqual(result.fit_status[0, 0], 'no_candidates')
        fig, _ = result.plot_diagnostics(show=False)
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()

    def test_ragged_object_arrays_and_python_lists_have_the_same_meaning(self):
        centers, reference, intensity = (np.empty(self.mask.shape, object) for _ in range(3))
        for i, j in np.ndindex(self.mask.shape):
            n = 0 if (i, j) == (1, 0) else len(self.ref) - i - j
            centers[i, j] = self.measured[:n].copy()
            reference[i, j] = self.ref[:n].copy()
            intensity[i, j] = np.arange(n) + 1
        for as_lists in (False, True):
            def entries(array):
                return array.tolist() if as_lists else array

            result = self.fit(centers=entries(centers), ref_centers=entries(reference),
                              intensity_array=entries(intensity), match_radius=2)
            self.assertEqual(result.fit_status[1, 0], 'insufficient_peaks')
            self.assertEqual(result.fit_status[1, 1], 'masked')
            np.testing.assert_allclose(result.diagnostics['transforms'][0, 1], self.matrix, atol=1e-12)
            self.assertEqual(result.match_counts[1, 2], len(self.ref) - 3)

    def test_shared_list_reference_and_weights_do_not_add_scan_axes(self):
        measured = np.broadcast_to(self.measured, self.mask.shape + self.measured.shape)
        expected = self.fit(centers=measured, intensity_array=np.ones(len(self.measured)))
        result = self.fit(centers=measured.tolist(), ref_centers=self.ref.tolist(),
                          intensity_array=[1] * len(self.measured))
        np.testing.assert_allclose(result.exx, expected.exx)
        np.testing.assert_allclose(result.eyy, expected.eyy)
        with self.assertRaisesRegex(ValueError, 'scan shape'):
            self.fit(intensity_array=np.ones((2, 2, len(self.measured))))
        with self.assertRaisesRegex(ValueError, 'scan shape'):
            self.fit(ref_centers=self.ref[None])

    def test_centroid_is_computed_from_finite_unmasked_rows(self):
        reference = np.broadcast_to(self.ref, self.mask.shape + self.ref.shape).copy()
        reference[~self.mask] += 1000
        reference[0, 0, 0] = np.nan
        expected = np.nanmean(reference[self.mask].reshape(-1, 2), axis=0)
        result = self.fit(ref_centers=reference, center='centroid')
        np.testing.assert_allclose(result.peak_origin, expected)

    def test_reference_uses_only_annular_intensity_not_the_direct_beam(self):
        data = self.data.copy()
        data.array[1, 2, 30, 42] = 500
        data.array[0, 1, 30, 51] = 100
        coords = np.broadcast_to(self.ref, self.mask.shape + self.ref.shape).astype('float32')
        coords[0, 1] = self.measured[:len(self.ref)]
        result = data.get_strains(centers=coords, r_inner=8, r_outer=12, progress=False)
        expected = data.get_strains(centers=coords, ref_centers=coords[0, 1], progress=False)
        np.testing.assert_allclose(result.exx, expected.exx, atol=1e-14)
        np.testing.assert_allclose(result.eyy, expected.eyy, atol=1e-14)
        with self.assertRaisesRegex(ValueError, 'both r_inner and r_outer'):
            data.get_strains(centers=coords, r_inner=8, progress=False)
