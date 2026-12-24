"""Measurement selection, row correspondence and uncertainty in strain fitting."""

import unittest

import numpy as np

from fourdenoise import HyperData, ReciprocalSpace


ORIGIN = np.array([26., 36.])
REFERENCE = ORIGIN + [[-13., 4.], [-8., -15.], [6., -18.],
                      [15., -2.], [8., 18.], [-8., 17.]]


def pattern(matrix, shifts, amplitudes):
    y, x = np.mgrid[:53, :73]
    image = np.full_like(y, 7., dtype=float)
    truth = (REFERENCE - ORIGIN) @ matrix.T + shifts + ORIGIN
    for (ky, kx), height in zip(truth, amplitudes):
        image += height * np.exp(-.5 * (((y - ky) / 1.15)**2 + ((x - kx) / .9)**2))
    return image, truth


class TestMeasuredStrain(unittest.TestCase):
    def test_one_spot_cannot_be_counted_as_two_independent_measurements(self):
        y, x = np.mgrid[:51, :61]
        image = (1. + 50.*np.exp(-.5*((y-13.2)**2 + (x-18.7)**2))
                 + 40.*np.exp(-.5*((y-35.)**2 + (x-16.)**2)))
        data = HyperData(image[None])
        for reference in ([[12, 19], [15, 19], [35, 16]], [[15, 19], [12, 19], [35, 16]]):
            rows = data.get_centers(5, reference, method='gaussian_background', noise_sigma=1.,
                                    return_details=True, progress=False)
            np.testing.assert_array_equal(rows.status[0], ['coincident', 'coincident', 'success'])
            self.assertTrue(np.isnan(rows.centers[0, :2]).all())
            result = data.get_strains(rows, reference, match_peaks='ordered', progress=False)
            self.assertFalse(result.valid_mask[0])

    def setUp(self):
        self.matrix = np.array([[.981, .007], [-.012, 1.011]])
        shifts = np.zeros_like(REFERENCE)
        shifts[2] = [-1., 1.5]
        shifts[4] = [.45, .15]
        image, self.truth = pattern(self.matrix, shifts, [50, 30, 2, 70, 12, 35])
        self.data = HyperData(image[None], reciprocal_units='mrad', reciprocal_conv_factor=2.)
        self.peaks = self.data.get_centers(4, REFERENCE, method='gaussian_background',
                                           noise_sigma=1., return_details=True, progress=False)
        self.options = dict(progress=False, return_transform=True, match_peaks='ordered',
                            uncertainty='jackknife', min_snr=5, weighting='inverse_variance')

    def test_weighted_solution_preserves_rows_and_reports_skipped_interior_peak(self):
        rows = self.peaks
        np.testing.assert_array_equal(rows.status, 'success')
        np.testing.assert_allclose(rows.centers[0], self.truth, atol=1e-5)
        keep = rows.snr[0] >= 5
        np.testing.assert_array_equal(np.where(~keep)[0], [2])
        before = rows.centers.copy()
        weights = 2. / np.sum(rows.center_se_px[0, keep]**2, axis=1)
        for translate in (False, True):
            result = self.data.get_strains(rows, REFERENCE, fit_translation=translate, **self.options)
            measured = rows.centers[0, keep] - ORIGIN
            reference = REFERENCE[keep] - ORIGIN
            if translate:
                reference = np.column_stack((reference, np.ones(len(reference))))
            expected = np.linalg.solve(reference.T @ (weights[:, None] * reference),
                                       reference.T @ (weights[:, None] * measured))
            d = result.diagnostics
            np.testing.assert_allclose(d['transforms'][0], expected[:2].T, atol=1e-12)
            self.assertEqual(d['weighting'], 'inverse_variance')
            m = d['matching_information'][0]
            self.assertEqual(m['measurement_status'][2], 'low_snr')
            np.testing.assert_array_equal(m['measurement_rejected_indices'], [2])
            for key in ('matched_reference_indices', 'matched_measured_indices'):
                np.testing.assert_array_equal(m[key], np.flatnonzero(keep))
            np.testing.assert_allclose(m['measurement_weights'][keep], weights)
            self.assertTrue(np.isnan(m['measurement_weights'][2]))
            self.assertEqual(result.match_counts[0], 5)
            self.assertAlmostEqual(result.matched_fraction[0], 5/6)
            self.assertEqual(result.uncertainty_status[0], 'success')
            self.assertTrue(np.isfinite(result.exx_se[0]))
        np.testing.assert_array_equal(rows.centers, before)
        np.testing.assert_array_equal(rows.status, 'success')

    def test_uncertainty_and_native_intensity_weighting_follow_assigned_measurement(self):
        for weighting in ('intensity', 'inverse_variance'):
            opts = dict(self.options, weighting=weighting, match_peaks='auto')
            reordered_ref = REFERENCE[[3, 1, 0, 5, 2, 4]]
            result = self.data.get_strains(self.peaks, reordered_ref, **opts)
            plain = self.peaks.centers.copy()
            plain[:, 2] = np.nan
            weights = (self.peaks.intensity if weighting == 'intensity'
                       else 1 / (self.peaks.center_se_px**2).mean(axis=-1))
            expected = self.data.get_strains(
                plain, reordered_ref, progress=False, intensity_array=weights, uncertainty='jackknife',
            )
            for name in ('exx', 'eyy', 'exy', 'erot', 'exx_se', 'fit_rmse', 'match_counts'):
                np.testing.assert_allclose(getattr(result, name), getattr(expected, name))

    def test_unavailable_errors_or_low_snr_never_fall_back_to_equal_weights(self):
        for cause in ('snr', 'weight'):
            rows = self.peaks
            if cause == 'snr':
                rows.snr[:] = np.nan
            else:
                rows.snr[:] = 10
                rows.center_se_px[:] = np.nan
            result = self.data.get_strains(rows, REFERENCE, **self.options)
            self.assertFalse(result.valid_mask[0])
            self.assertEqual(result.match_counts[0], 0)
            self.assertEqual(result.uncertainty_status[0], 'no_fit')
            info = result.diagnostics['matching_information'][0]
            np.testing.assert_array_equal(info['measurement_rejected_indices'], np.arange(6))
            np.testing.assert_array_equal(info['measurement_status'],
                                          'noise_unknown' if cause == 'snr' else 'invalid_weight')

    def test_masked_measurements_cannot_be_restored_by_strain_mask(self):
        data = HyperData(np.tile(self.data.array, (2, 2, 1, 1)))
        rows = data.get_centers(4, REFERENCE, method='background_com', noise_sigma=1.,
                                real_mask=[[False, True], [True, True]], return_details=True,
                                progress=False)
        result = data.get_strains(rows, REFERENCE, real_mask=[[True, True], [True, False]],
                                  **self.options)
        np.testing.assert_array_equal(result.fit_status, [['masked', 'success'], ['success', 'masked']])
        np.testing.assert_array_equal(result.match_counts, [[0, 5], [5, 0]])
        self.assertTrue(np.isnan(result.exx[0, 0]))

    def test_ragged_and_empty_patterns_keep_local_snr_and_weights(self):
        data = HyperData(np.repeat(self.data.array, 3, axis=0))
        seeds = [REFERENCE, REFERENCE[:4], []]
        rows = data.get_centers(4, seeds, method='background_com', noise_sigma=1.,
                                return_details=True, progress=False)
        result = data.get_strains(rows, seeds, **self.options)
        np.testing.assert_array_equal(result.match_counts, [5, 3, 0])
        np.testing.assert_array_equal(result.fit_status, ['success', 'success', 'insufficient_peaks'])
        self.assertTrue(np.isnan(result.exx[2]))
        with self.assertRaisesRegex(ValueError, 'ragged'):
            data.get_strains(rows, **self.options)

    def test_reference_average_excludes_bad_rows_without_poisoning_valid_ones(self):
        data = HyperData(np.repeat(self.data.array, 2, axis=0))
        rows = data.get_centers(4, REFERENCE, method='background_com', noise_sigma=1.,
                                return_details=True, progress=False)
        rows.centers[0, 1] += 2.
        rows.snr[0, 1] = 0
        rows.snr[:, 2] = 0
        result = data.get_strains(rows, center='centroid', **self.options)
        info = result.diagnostics['matching_information'][0]
        np.testing.assert_allclose(info['reference'][1], rows.centers[1, 1])
        self.assertTrue(np.isnan(info['reference'][2]).all())
        np.testing.assert_allclose(result.exx, 0, atol=1e-12)
        np.testing.assert_array_equal(result.reference_counts, 5)

    def test_invalid_units_and_weight_requests_are_actionable(self):
        raw = self.data.get_centers(4, REFERENCE, return_details=True, progress=False)
        dp = ReciprocalSpace(self.data.array[0]).get_centers(4, REFERENCE, return_details=True)
        for rows, kwargs, error in (
            (raw, {'weighting': 'inverse_variance'}, 'gaussian_background'),
            (self.peaks.centers, {'min_snr': 5}, 'return_details'),
            (self.peaks, {'weighting': 'bad'}, 'weighting'),
            (self.peaks, {'peak_units': 'calibrated'}, 'pixels'),
            (self.peaks, {'weighting': 'intensity', 'intensity_array': np.ones(6)}, 'not both'),
            (self.peaks, {'weighting': 'inverse_variance', 'intensity_percentile': 5}, 'intensity_array'),
            (self.peaks, {'min_snr': np.nan}, 'min_snr'),
            (self.peaks, {'min_snr': -1}, 'min_snr'),
            (dp, {}, 'shapes'),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.data.get_strains(rows, REFERENCE, progress=False, **kwargs)
        with self.assertRaisesRegex(ValueError, 'shapes'):
            HyperData(self.data.array[:, :-1]).get_strains(self.peaks, REFERENCE)


    def test_optional_filters_can_be_swept_without_refitting(self):
        # Deliberately degrade one spot's shape but keep it bright.
        image = self.data.array.copy()
        image[0, 17, 19] += 22.
        data = HyperData(image)
        common = dict(method='gaussian_background', noise_sigma=1., return_details=True, progress=False)
        rows = data.get_centers(4, REFERENCE, **common)
        cut = dict(min_fit_score=.995, min_snr=5, min_support=2)
        screened = data.get_centers(4, REFERENCE, **cut, **common)
        self.assertIn('poor_fit', screened.status[0])
        early = data.get_strains(screened, REFERENCE, **self.options)
        late = data.get_strains(rows, REFERENCE, **dict(self.options, **cut))
        index = late.diagnostics['matching_information'][0]
        np.testing.assert_array_equal(index['measurement_status'], screened.status[0])
        np.testing.assert_array_equal(index['measurement_rejected_indices'],
                                      np.flatnonzero(~screened.valid_mask[0]))
        np.testing.assert_allclose(early.exx, late.exx)
        np.testing.assert_allclose(early.eyy_se, late.eyy_se)
        self.assertTrue(early.valid_mask[0])

    def test_native_intensity_filter_respects_original_indices(self):
        result = self.data.get_strains(
            self.peaks, REFERENCE, weighting='intensity', intensity_percentile=20.,
            intensity_clip='lower', match_peaks='ordered', progress=False, return_transform=True,
        )
        info = result.diagnostics['matching_information'][0]
        np.testing.assert_array_equal(info['intensity_filtered_indices'], [2])
        np.testing.assert_array_equal(info['matched_measured_indices'], [0, 1, 3, 4, 5])

    def test_known_deformation_and_heterogeneous_brightness(self):
        # Fixed detector positions have deliberately unequal precision.
        rng = np.random.default_rng(365)
        amplitudes = np.array([48., 10., 45., 9., 47., 10.])
        image, _ = pattern(self.matrix, np.zeros_like(REFERENCE), amplitudes)
        scan = HyperData(image + rng.normal(size=(4, 6, *image.shape)))
        rows = scan.get_centers(4, REFERENCE, method='gaussian_background', return_details=True,
                                progress=False, noise_sigma=1.)
        opts = dict(return_transform=True, match_peaks='ordered', progress=False)
        plain = scan.get_strains(rows, REFERENCE, **opts)
        weighted = scan.get_strains(rows, REFERENCE, weighting='inverse_variance', **opts)
        np.testing.assert_array_equal(plain.match_counts, weighted.match_counts)
        np.testing.assert_array_equal(weighted.match_counts, 6)
        errors = [np.mean((r.diagnostics['transforms'] - self.matrix)**2) for r in (plain, weighted)]
        self.assertLess(errors[1], .5*errors[0])
