"""Check predictive screening against independent refits of known spot pairs."""
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fourdenoise import HyperData

ORIGIN = np.array([26., 39.])
OFFSETS = np.array([[-18., -12.], [-19., 6.], [-12., 19.], [0., 26.],
                    [16., 21.], [19., 0.], [16., -19.], [0., -25.]])
F = np.array([[1.012, -.013], [.009, .986]])
REF = OFFSETS + ORIGIN
TRUE = OFFSETS @ F.T + ORIGIN
BAD = 3


def held_out(reference, measured, origin, translate):
    """Do not share the package's solver, centering or vectorization."""
    design = reference - origin
    if translate:
        design = np.column_stack((design, np.ones(len(design))))
    result = []
    for i, row in enumerate(design):
        train = np.arange(len(design)) != i
        matrix = np.linalg.lstsq(design[train], measured[train] - origin, rcond=None)[0]
        result.append(row @ matrix + origin)
    return np.asarray(result)


class TestPredictiveStrain(unittest.TestCase):
    def setUp(self):
        self.data = HyperData(np.zeros((1, 53, 79)), reciprocal_units='mrad',
                              reciprocal_conv_factor=.25)
        self.measured = TRUE.copy()
        self.measured[BAD] += [.48, -.64]
        self.weights = np.arange(1, 9, dtype=float)
        self.weights[BAD] = 1.e6

    def fit(self, **options):
        defaults = dict(centers=self.measured[None], ref_centers=REF, match_peaks='ordered',
                        return_transform=True, progress=False, outlier_method='predictive')
        defaults.update(options)
        return self.data.get_strains(**defaults)

    def reject(self, **options):
        defaults = dict(reject_peak_outliers=True, prediction_tolerance=.45)
        defaults.update(options)
        return self.fit(**defaults)

    def test_diagnostic_only_keeps_all_pairs_and_uses_unweighted_excluded_means(self):
        for translate in (False, True):
            with self.subTest(translate=translate):
                measured = self.measured + ([1., -2.] if translate else [0., 0.])
                opt = dict(centers=measured[None], intensity_array=self.weights,
                           fit_translation=translate)
                result = self.fit(**opt)
                ordinary = self.fit(outlier_method='auto_mixture', **opt)
                np.testing.assert_array_equal(result.exx, ordinary.exx)
                self.assertEqual(result.prediction_status[0], 'diagnostic')
                self.assertFalse(result.quality_mask(max_prediction_error=.45)[0])
                expected = held_out(REF, measured, ORIGIN, translate)
                pred = result.diagnostics['matching_information'][0]['prediction']
                np.testing.assert_allclose(pred['initial_predictions'], expected, atol=1.e-12)
                np.testing.assert_allclose(pred['errors'], np.linalg.norm(measured - expected, axis=1))
                self.assertAlmostEqual(result.max_prediction_error[0], .8)
                self.assertEqual(result.outlier_counts[0], 0)
                self.assertIsNone(ordinary.max_prediction_error)
                with self.assertRaisesRegex(ValueError, 'predictive'):
                    ordinary.quality_mask(max_prediction_error=1.)

    def test_reject_high_weight_wrong_peak_and_refit_propagates_to_jackknife(self):
        opt = dict(intensity_array=self.weights, uncertainty='jackknife')
        for translate in (False, True):
            before = self.measured.copy()
            fit = self.reject(fit_translation=translate, **opt)
            info = fit.diagnostics['matching_information'][0]
            p = info['prediction']
            self.assertEqual(p['status'], 'within_tolerance')
            self.assertEqual(fit.match_counts[0], 7)
            self.assertEqual(fit.outlier_counts[0], 1)
            np.testing.assert_array_equal(p['removed_measured_indices'], [BAD])
            np.testing.assert_array_equal(info['rejected_reference_indices'], [BAD])
            np.testing.assert_allclose(fit.diagnostics['transforms'][0], F, atol=1.e-12)
            self.assertAlmostEqual(p['errors'][BAD], .8)
            self.assertLess(fit.max_prediction_error[0], 1.e-12)
            self.assertTrue(fit.quality_mask(max_prediction_error=.001)[0])
            self.assertLess(fit.max_strain_change[0], 1.e-12)
            self.assertEqual(info['leave_one_out_changes'].shape, (7, 4))
            np.testing.assert_array_equal(self.measured, before)
            fast = self.reject(fit_translation=translate, return_transform=False, **opt)
            self.assertIsNone(fast.diagnostics)
            for field in ('match_counts', 'exx', 'eyy', 'exy', 'max_prediction_error',
                          'max_strain_change', 'prediction_status'):
                np.testing.assert_array_equal(getattr(fit, field), getattr(fast, field))

    def test_calibrated_distance_gate_and_origin(self):
        scale = np.array([-.25, .25])
        result = self.reject(centers=((self.measured - ORIGIN) * scale)[None],
                             ref_centers=OFFSETS * scale, peak_units='calibrated',
                             prediction_tolerance=.11, center=(0, 0))
        d = result.diagnostics['matching_information'][0]
        self.assertAlmostEqual(d['prediction']['initial_errors'][BAD], .2)
        self.assertEqual(result.peak_units, 'mrad')
        self.assertEqual(result.match_counts[0], 7)
        self.assertEqual(self.reject(prediction_tolerance=1.).outlier_counts[0], 0)

    def test_ids_survive_ragged_scans_and_permuted_reassignment(self):
        measured = np.vstack(([0., 0.], self.measured[[6, 7, 3, 1, 5, 2, 4]], [np.nan, 2.]))
        refs = np.vstack(([np.nan, 3.], REF))
        result = self.reject(centers=[measured], ref_centers=refs, match_peaks='iterative',
                             match_radius=3, intensity_array=[np.arange(len(measured)) + 2.])
        info = result.diagnostics['matching_information'][0]
        pred = info['prediction']
        np.testing.assert_array_equal(pred['removed_measured_indices'], [3])
        np.testing.assert_array_equal(pred['removed_reference_indices'], [BAD + 1])
        np.testing.assert_array_equal(info['rejected_measured_indices'], [3])
        np.testing.assert_array_equal(info['rejected_reference_indices'], [BAD + 1])
        np.testing.assert_allclose(result.diagnostics['transforms'][0], F, atol=1.e-12)
        self.assertEqual(result.match_counts[0], 6)

    def test_cap_applies_after_rejection_and_tracks_each_pair(self):
        weights = np.array([1, 2, 3, 1000, 500, 6, 7, 8.])
        result = self.reject(intensity_array=weights, weight_cap=2.)
        np.testing.assert_array_equal(result.diagnostics['matching_information'][0]['fit_weights'],
                                      [1, 2, 3, 12, 6, 7, 8])
        capped = self.fit(intensity_array=weights, weight_cap=2., outlier_method='auto_mixture')
        expected = self.fit(outlier_method='auto_mixture', intensity_array=np.minimum(weights, 13.))
        np.testing.assert_allclose(capped.diagnostics['transforms'], expected.diagnostics['transforms'])
        weights[[1, 2, 4]] = [0., np.nan, -2.]
        result = self.fit(intensity_array=weights, weight_cap=1.)
        info = result.diagnostics['matching_information'][0]
        np.testing.assert_array_equal(info['intensity_filtered_indices'], [1, 2, 4])
        np.testing.assert_array_equal(info['matched_measured_indices'], [0, 3, 5, 6, 7])
        self.assertFalse(self.reject(intensity_array=np.zeros(8)).valid_mask[0])

    def test_minimum_iteration_limit_and_zero_pass(self):
        two = self.measured.copy()
        two[0] += [1.6, -.8]
        for settings in ({'outlier_min_peak_pairs': 7}, {'outlier_min_peak_fraction': .85}):
            fit = self.reject(centers=two[None], **settings)
            self.assertEqual(fit.prediction_status[0], 'minimum_pairs')
            self.assertEqual(fit.match_counts[0], 7)
            self.assertFalse(fit.quality_mask(max_prediction_error=.45)[0])
        for limit in [0, 1, 2]:
            fit = self.reject(centers=two[None], outlier_max_iterations=limit)
            self.assertEqual(fit.outlier_counts[0], limit)
            self.assertEqual(fit.prediction_status[0], 'within_tolerance' if limit == 2 else 'iteration_limit')
        np.testing.assert_allclose(fit.diagnostics['transforms'][0], F, atol=1.e-12)

    def test_leave_one_out_underidentified_and_ambiguous_are_not_dropped(self):
        fragile = ORIGIN + np.array([[1., 0], [2, 0], [3, 0], [4, 0], [0, 1]])
        measured = fragile.copy()
        measured[0, 1] += 2
        result = self.reject(centers=measured[None], ref_centers=fragile)
        self.assertTrue(result.valid_mask[0])
        self.assertEqual(result.prediction_status[0], 'invalid_refit')
        self.assertEqual(result.match_counts[0], 5)
        self.assertFalse(result.quality_mask(max_prediction_error=10)[0])
        small = self.reject(centers=TRUE[None, :2], ref_centers=REF[:2])
        self.assertEqual(small.prediction_status[0], 'insufficient_pairs')
        self.assertTrue(np.isnan(small.max_prediction_error[0]))
        ref = ORIGIN + np.array([[10, 0], [-10, 0], [0, 8], [0, 9], [0, 10], [0, 11]])
        q = ref.copy()
        q[0, 0] += 1
        ambiguous = self.reject(centers=q[None], ref_centers=ref)
        self.assertEqual(ambiguous.prediction_status[0], 'ambiguous_worst')
        self.assertEqual(ambiguous.outlier_counts[0], 0)

    def test_large_pattern_rank_one_refit_matches_independent_solution(self):
        rng = np.random.default_rng(104)
        x = rng.uniform(-20, 20, (72, 2))
        q = x @ F.T + [1.3, -.8] + rng.normal(0, .08, x.shape)
        fit = self.fit(centers=q[None], ref_centers=x, center=(0, 0), fit_translation=True)
        info = fit.diagnostics['matching_information'][0]
        np.testing.assert_allclose(info['prediction']['predictions'],
                                   held_out(x, q, np.zeros(2), True), atol=1.e-12)

    def test_scan_maps_plot_and_masked_positions(self):
        data = HyperData(np.zeros((2, 2, 53, 79)), real_units='nm', real_conv_factor=.3)
        mask = np.array([[True, False], [True, True]])
        measured = np.broadcast_to(self.measured, (2, 2, 8, 2)).copy()
        measured[1, 0] = np.nan
        result = data.get_strains(
            measured, REF, match_peaks='ordered', real_mask=mask, progress=False,
            outlier_method='predictive', return_transform=True, uncertainty='jackknife',
            reject_peak_outliers=True, prediction_tolerance=.45,
        )
        np.testing.assert_array_equal(result.prediction_status,
                                      [['within_tolerance', 'masked'], ['no_fit', 'within_tolerance']])
        np.testing.assert_array_equal(np.isfinite(result.max_prediction_error), result.valid_mask)
        view = result.as_real_space('max_prediction_error')
        self.assertEqual(view.units, 'nm')
        np.testing.assert_array_equal(view.array, result.max_prediction_error)
        fig, ax = result.plot_matches((0, 0), show_prediction=True, show_influence=True, show=False)
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        self.assertEqual(ax.get_aspect(), 1.)
        hit = [c for c in ax.collections if 'Predict measured 3' in c.get_label()]
        self.assertEqual(len(hit), 1)
        np.testing.assert_allclose(hit[0].get_offsets(), TRUE[[BAD], ::-1], atol=1.e-12)
        with self.assertRaisesRegex(ValueError, 'predictive'):
            self.fit(outlier_method='auto_mixture').plot_matches(0, show_prediction=True, show=False)

    def test_invalid_options_do_not_silently_disable_rejection(self):
        for value in (None, -.1, 0, np.inf, np.nan, True, '0.4', [.2]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'prediction_tolerance'):
                    self.reject(prediction_tolerance=value)
        for value in (False, .9, np.nan, float('inf'), '3'):
            with self.assertRaisesRegex(ValueError, 'weight_cap'):
                self.fit(weight_cap=value, intensity_array=self.weights)
        with self.assertRaisesRegex(ValueError, 'weight_cap'):
            self.fit(weight_cap=5)
        with self.assertRaisesRegex(ValueError, 'reject_peak_outliers'):
            self.fit(prediction_tolerance=.45)
        with self.assertRaisesRegex(ValueError, 'predictive'):
            self.reject(outlier_method='robust_zscore')
        with self.assertRaisesRegex(TypeError, 'show_prediction'):
            self.fit().plot_matches(0, show_prediction=2, show=False)

    def test_nearby_distractor_is_reassigned_instead_of_losing_the_row(self):
        # A wrong point closer to the initial prediction should not determine
        # the transform used to match the next iteration.
        target = TRUE.copy()
        target[:, 1] += OFFSETS[:, 1] * -.07
        raw = np.vstack((target, REF[BAD] + [.04, .02]))
        fit = self.reject(centers=raw[None], match_peaks='iterative', match_radius=3.,
                          intensity_array=np.r_[np.ones(8), 1.e6])
        info = fit.diagnostics['matching_information'][0]
        self.assertEqual(fit.match_counts[0], 8)
        self.assertGreater(fit.matching_steps[0], 1)
        np.testing.assert_array_equal(info['inlier_measured_indices'], np.arange(8))
        self.assertLess(fit.max_prediction_error[0], 1.e-10)

    def test_scores_agree_with_explicit_leave_one_out_extrapolation_noise(self):
        # Independent derivation based solely on the remaining design.
        for translate in (False, True):
            fit = self.fit(fit_translation=translate)
            X = np.column_stack((OFFSETS, np.ones(len(OFFSETS)))) if translate else OFFSETS
            errors = held_out(REF, self.measured, ORIGIN, translate) - self.measured
            scores = []
            for i, x in enumerate(X):
                train = np.delete(X, i, axis=0)
                coefficients = x @ np.linalg.pinv(train)
                scores.append(np.linalg.norm(errors[i]) / np.sqrt(1 + coefficients @ coefficients))
            info = fit.diagnostics['matching_information'][0]
            np.testing.assert_allclose(info['prediction']['scores'], scores, atol=1.e-12)
            self.assertAlmostEqual(fit.max_prediction_score[0], max(scores))
            self.assertFalse(fit.quality_mask(max_prediction_score=.1)[0])
            self.assertTrue(fit.quality_mask(max_prediction_score=.8)[0])

    def test_off_axis_anchor_is_not_rejected_for_poor_extrapolation(self):
        offsets = np.array([[-18, 1], [-12, 0], [-6, 0], [6, 1], [12, -1], [18, 1], [3, 20]])
        ref = offsets + ORIGIN
        observed = ref.astype(float)
        observed[3, 1] += .15
        result = self.reject(centers=observed[None], ref_centers=ref)
        self.assertGreater(result.max_prediction_error[0], .45)
        self.assertLess(result.max_prediction_score[0], .45)
        self.assertEqual(result.outlier_counts[0], 0)
        self.assertEqual(result.prediction_status[0], 'within_tolerance')

    def test_held_out_reassignment_does_not_let_a_bright_competitor_center_its_gate(self):
        # A high threshold precludes outright rejection. The second pass
        # needs an independent prediction to recover the true measured row.
        raw = np.vstack((TRUE, REF[BAD] + [.01, .02]))
        args = dict(centers=raw[None], match_peaks='iterative', match_radius=2.,
                    intensity_array=np.r_[np.ones(8), 1.e6])
        audit = self.fit(**args)
        plain = self.fit(**args, outlier_method='auto_mixture')
        np.testing.assert_array_equal(audit.exx, plain.exx)
        self.assertIn(8, audit.diagnostics['matching_information'][0]['inlier_measured_indices'])
        fit = self.reject(**args, prediction_tolerance=1.)
        info = fit.diagnostics['matching_information'][0]
        np.testing.assert_array_equal(info['inlier_measured_indices'], np.arange(8))
        np.testing.assert_array_equal(info['held_out_reference_indices'], np.arange(8))
        np.testing.assert_allclose(info['held_out_positions'][BAD], TRUE[BAD], atol=1.e-12)
        np.testing.assert_allclose(info['pair_distances'],
                                   np.linalg.norm(info['held_out_positions'] - TRUE, axis=1), atol=1.e-12)
        self.assertEqual(fit.outlier_counts[0], 0)
        no_details = self.reject(**args, prediction_tolerance=1., return_transform=False)
        np.testing.assert_array_equal(fit.exx, no_details.exx)
        disabled = self.reject(**args, prediction_tolerance=1., outlier_max_iterations=0)
        np.testing.assert_array_equal(disabled.exx, plain.exx)

    def test_no_gate_jump_when_a_held_out_position_extrapolates_far(self):
        from fourdenoise_strain import _match_peak_candidates

        guesses = REF.copy()
        guesses[BAD] += [0., 5.]
        competing = np.vstack([REF, guesses[BAD]])
        rows, columns, info = _match_peak_candidates(
            REF, competing, ORIGIN, radius=1., held_out=(np.arange(8), guesses),
        )
        np.testing.assert_array_equal(rows, columns)
        self.assertNotIn(BAD, info['held_out_reference_indices'])
        np.testing.assert_allclose(info['pair_distances'], 0.)

    def test_deletion_updates_match_individual_refits_and_fall_back_when_unstable(self):
        from fourdenoise_strain import _deletion_transforms, _individual_deletions, _StrainFitEngine

        rng = np.random.default_rng(775)
        for size in (15, 16, 257):
            ref = ORIGIN + rng.normal(size=(size, 2)) * 10.
            q = (ref - ORIGIN) @ F.T + ORIGIN + rng.normal(0, .06, ref.shape)
            for translated in (True, False):
                engine = _StrainFitEngine(fit_translation=translated)
                for w in (None, rng.uniform(.2, 2., size)):
                    args = engine, ref, q, w, ORIGIN
                    actual = _deletion_transforms(*args)
                    self.assertIsNotNone(actual)
                    np.testing.assert_allclose(actual, _individual_deletions(*args),
                                               atol=1.e-13, rtol=1.e-13)
        ref = ORIGIN + np.column_stack([np.arange(32), np.zeros(32)])
        ref[0, 1] += 10
        self.assertIsNone(_deletion_transforms(engine, ref, ref, None, ORIGIN))
        pattern = self.reject(centers=ref[None], ref_centers=ref, uncertainty='jackknife')
        self.assertEqual(pattern.prediction_status[0], 'invalid_refit')
        self.assertEqual(pattern.uncertainty_status[0], 'invalid_refit')
        self.assertTrue(np.isnan(pattern.max_prediction_score[0]))
