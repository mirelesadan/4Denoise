"""Identical row identity, support, calibration and measurements across fitters."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from fourdenoise import HyperData, LocalizationComparison, PeakDetectionResult
import fourdenoise_localization as local


class LocalizationComparisonTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[10, 10], [26, 30], [10, 30], [26, 10]])
        y, x = np.indices((37, 43))
        frame = 5 + 0.01*x + .02*y
        for cy, cx in self.points:
            frame += 100 * np.exp(-((y-cy+.2)**2 + (x-cx-.3)**2) / 3.)
        self.data = HyperData(np.tile(frame, (2, 3, 1, 1)), real_units='nm',
                              real_conv_factor=(.5, .25), real_origin=(1., 2.))
        self.data.array[1, 1] = 7
        self.mask = np.array([[True, False, True], [False, True, True]])
        self.names = ('CoM', 'background_com', 'gaussian_background', 'template', 'disk_edge')
        sy, sx = np.mgrid[-6:7, -6:7]
        self.template = np.exp(-(sy**2 + sx**2) / 3)

    def test_identical_to_independent_measurements(self):
        raw = self.data.array.copy()
        extra = dict(real_mask=self.mask, noise_sigma=1., iterations=2, min_snr=2.,
                     min_support=2, max_shift=3, progress=False)
        results = self.data.compare_localization(
            5, self.points, self.names, template=self.template, disk_radius=2.5, **extra,
        )
        self.assertIsInstance(results, LocalizationComparison)
        self.assertEqual(results.methods, self.names)
        for method in self.names:
            other = dict(template=self.template) if method == 'template' else {}
            if method == 'disk_edge':
                other = dict(disk_radius=2.5)
            expected = self.data.get_centers(5, self.points, method=method, return_details=True,
                                             **extra, **other)
            actual = results[method]
            for key in expected.__dataclass_fields__:
                np.testing.assert_equal(getattr(actual, key), getattr(expected, key),
                                        err_msg=f'{method}: {key}')
        np.testing.assert_array_equal(self.data.array, raw)
        self.assertTrue(np.isnan(results['CoM'].fit_score).all())
        self.assertTrue(np.isfinite(results['template'].fit_score).any())
        self.assertEqual(results['CoM'].real_origin, (1., 2.))

    def test_results_do_not_depend_on_method_order(self):
        kwargs = dict(template=self.template, progress=False, iterations=2)
        first = self.data.compare_localization(5, self.points, self.names, **kwargs)
        last = self.data.compare_localization(5, self.points, reversed(self.names), **kwargs)
        self.assertEqual(last.methods, self.names[::-1])
        for method in first.methods:
            for key in first[method].__dataclass_fields__:
                np.testing.assert_equal(getattr(first[method], key), getattr(last[method], key),
                                        err_msg=f'{method}: {key}')

    def test_empty_dense_seed_table_is_not_a_measurement(self):
        result = self.data.compare_localization(5, np.empty((0, 2)), progress=False)
        self.assertEqual(result.common_mask.shape, (2, 3, 0))
        self.assertTrue(np.isnan(result.summary()['CoM']['coverage']))
        fig, axes = result.show(show=False)
        self.addCleanup(plt.close, fig)
        self.assertTrue(axes[0, 0].texts)
        self.assertTrue(axes[1, 1].texts)

    def test_shared_initial_aperture_is_used_just_once_per_seed(self):
        with patch.object(local, '_aperture', wraps=local._aperture) as aperture:
            m = self.data.compare_localization([4, 5, 4, 4], self.points, self.names[:3],
                                               real_mask=self.mask, progress=False)
        self.assertEqual(aperture.call_count, self.mask.sum()*len(self.points))
        self.assertEqual(m.summary()['CoM']['attempted'], 16)
        self.assertEqual(m.summary()['CoM']['accepted'], 12)
        self.assertAlmostEqual(m.summary()['CoM']['coverage'], .75)
        self.assertEqual(m.summary()['CoM']['median_distance_px'], 0.)
        self.assertEqual(m.summary()['CoM']['paired'], 12)
        self.assertFalse(np.shares_memory(m['CoM'].centers, m['background_com'].centers))
        self.assertFalse(np.shares_memory(m['CoM'].processed_mask, m['background_com'].processed_mask))

    def test_common_rows_use_seed_id_not_compressed_position(self):
        r = self.data.compare_localization(4, self.points, progress=False)
        r['CoM'].centers[0, 0, 1] = np.nan
        r['CoM'].status[0, 0, 1] = 'no_signal'
        r['background_com'].centers[0, 0, 2] = np.nan
        r['background_com'].status[0, 0, 2] = 'no_signal'
        r['gaussian_background'].centers[0, 0, 3] = np.nan
        r['gaussian_background'].status[0, 0, 3] = 'no_signal'
        np.testing.assert_array_equal(r.common_mask[0, 0], [True, False, False, False])
        delta = r.distance_px('background_com', 'CoM')
        np.testing.assert_array_equal(np.isfinite(delta[0, 0]), [True, False, False, True])
        strict = r.distance_px('background_com', 'CoM', common_only=True)
        np.testing.assert_array_equal(np.isfinite(strict), r.common_mask)
        self.assertEqual(r.summary()['background_com']['paired'], 18)
        self.assertEqual(r.summary(common_only=True)['background_com']['paired'], 17)
        self.assertEqual(r.summary('background_com')['CoM']['paired'], 18)
        self.assertGreater(r.summary('CoM')['background_com']['median_distance_px'], 0.)
        a = r.common_centers('CoM')
        np.testing.assert_array_equal(np.isfinite(a[..., 0]), r.common_mask)
        a[0, 0, 0] = 0
        self.assertGreater(r['CoM'].centers[0, 0, 0, 0], 1)

    def test_indexed_strain_and_real_mask(self):
        p = np.broadcast_to(self.points, (2, 3, 4, 2))
        r = self.data.compare_localization(4, p, real_mask=self.mask, progress=False)
        shared = r.common_centers('gaussian_background')
        reference = self.data.get_strain_reference(shared, self.mask)
        fit = self.data.get_strains(shared, ref_centers=reference,
                                    match_peaks='ordered', progress=False)
        np.testing.assert_array_equal(fit.valid_mask, self.mask & (np.arange(6).reshape(2, 3) != 4))
        np.testing.assert_allclose(fit.exx[fit.valid_mask], 0., atol=1e-10)

    def test_ragged_stack_including_empty_pattern(self):
        scan = HyperData(self.data.array[0])
        p = [self.points[:2].tolist(), [], self.points.tolist()]
        r = scan.compare_localization(4, p, progress=False)
        self.assertEqual(r.common_mask.dtype, object)
        self.assertEqual(r.summary()['CoM']['attempted'], 6)
        self.assertEqual(r.common_centers('CoM')[1].shape, (0, 2))
        self.assertEqual(r.distance_px('CoM', 'background_com', common_only=True)[1].size, 0)
        for i in range(3):
            np.testing.assert_array_equal(r.common_mask[i], np.ones(len(p[i]), bool))
        fig, axes = r.show('background_com', common_only=True, show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes[0, 0].get_xlabel(), 'Pattern index')
        fig, ax = r.plot_spot(scan, 1, index=0, show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(ax.get_aspect(), 1.)
        self.assertGreaterEqual(len(ax.lines), 4)

    def test_skipped_and_symmetry_generated_rows_are_not_trials(self):
        p = PeakDetectionResult(self.points, np.ones(4), np.array([True, False, True, False]),
                                np.arange(4))
        r = self.data.compare_localization(4, p, real_mask=self.mask, progress=False)
        self.assertEqual(r.summary()['CoM']['attempted'], 8)
        self.assertEqual(r.summary()['CoM']['accepted'], 6)
        self.assertTrue((r['CoM'].status[self.mask][:, 0] == 'synthetic').all())
        self.assertFalse(r.common_mask[..., 0].any())

    def test_no_fits_is_not_perfect_agreement(self):
        result = self.data.compare_localization(4, self.points, progress=False,
                                                real_mask=np.zeros_like(self.mask))
        for item in result.summary().values():
            self.assertEqual(item['attempted'], 0)
            self.assertEqual(item['paired'], 0)
            self.assertTrue(np.isnan(item['coverage']))
            self.assertTrue(np.isnan(item['median_distance_px']))
        fig, axes = result.show(show=False)
        self.addCleanup(plt.close, fig)
        self.assertTrue(axes[1, 1].texts)
        fig, ax = result.plot_spot(self.data, 0, index=(0, 0), show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('masked', ax.get_legend().get_texts()[-1].get_text())

    def test_plot_uses_shared_scale_and_calibration(self):
        r = self.data.compare_localization(4, self.points, progress=False)
        fig, axes = r.show(vmax=.4, show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes.shape, (3, 2))
        self.assertIn('nm', axes[0, 0].get_xlabel())
        for ax in axes[1:, 1]:
            self.assertEqual(ax.images[0].get_clim(), (0., .4))
        with self.assertRaises(ValueError):
            r.plot_spot(self.data, 0, index=1, show=False)
        with self.assertRaises(ValueError):
            r.show(vmax=-1, show=False)

    def test_invalid_settings_fail_before_refining(self):
        for keywords in [
                {'methods': 'CoM'}, {'methods': ['CoM']}, {'methods': ('CoM', 'CoM')},
                {'methods': ('CoM', 'unknown')}, {'methods': ('CoM', 'template')},
                {'template': self.template}, {'workers': False}, {'workers': 0},
                {'workers': 1.5}, {'iterations': -1}, {'disk_radius': 3},
                {'real_mask': np.ones((2, 3))}, {'noise_sigma': -1}]:
            with self.subTest(keywords=keywords), self.assertRaises((ValueError, TypeError)):
                self.data.compare_localization(5, self.points, progress=False, **keywords)
        stack = HyperData(self.data.array[0])
        with self.assertRaises(ValueError):
            stack.compare_localization(5, self.points, real_mask=self.mask, progress=False)

    def test_streamed_blocks_equal_eager_including_calibrated_origin(self):
        expected = self.data.compare_localization(5, self.points, real_mask=self.mask, progress=False)
        with TemporaryDirectory() as folder:
            dest = Path(folder) / 'scan.npy'
            np.save(dest, self.data.array)
            with HyperData.open(dest, real_units='nm', real_conv_factor=(.5, .25),
                                real_origin=(1., 2.)) as source:
                pieces = list(source.iter_localization(5, self.points, chunk_shape=(1, 2),
                                                       real_mask=self.mask))
                with self.assertRaises(ValueError):
                    list(source.iter_localization(5, self.points, real_mask=np.ones(2)))
                self.assertFalse(source.closed)
        self.assertEqual(len(pieces), 4)
        for (a, b), block in pieces:
            self.assertEqual(block['CoM'].real_origin, (1.+.5*a.start, 2.+.25*b.start))
            for method in expected.methods:
                np.testing.assert_equal(block[method].centers, expected[method].centers[a, b])
                np.testing.assert_equal(block[method].status, expected[method].status[a, b])

    def test_stream_skips_detector_reads_without_dropping_masked_blocks(self):
        from unittest.mock import MagicMock

        mask = np.zeros(self.data.real_shape, dtype=bool)
        mask[1, 2] = True
        with TemporaryDirectory() as folder:
            dest = Path(folder) / 'scan.npy'
            np.save(dest, self.data.array)
            with HyperData.open(dest) as source:
                reader = MagicMock()
                reader.__getitem__.side_effect = source._dataset.__getitem__
                with patch.object(source, '_dataset', reader):
                    pieces = list(source.iter_localization(
                        4, self.points, chunk_shape=(1, 2), real_mask=mask,
                    ))
                reader.__getitem__.assert_called_once_with(
                    (slice(1, 2), slice(2, 3), slice(None), slice(None)),
                )
                self.assertEqual(len(pieces), 4)
                for selection, part in pieces:
                    for name in part.methods:
                        result = part[name]
                        np.testing.assert_equal(result.processed_mask, mask[selection])
                        np.testing.assert_equal(result.seeds[0, 0], self.points)
                        self.assertTrue(np.all(result.radii_px == 4))
                        self.assertTrue(np.all(result.status[~mask[selection]] == 'masked'))
                        self.assertTrue(np.isnan(result.centers[~mask[selection]]).all())

    def test_stream_reuses_one_pool_and_template_across_chunks(self):
        from concurrent.futures import ProcessPoolExecutor

        expected = self.data.compare_localization(
            5, self.points, self.names, template=self.template, real_mask=self.mask, progress=False,
        )
        with TemporaryDirectory() as folder:
            dest = Path(folder) / 'scan.npy'
            np.save(dest, self.data.array)
            with HyperData.open(dest) as source, patch(
                    'fourdenoise_comparison.ProcessPoolExecutor', wraps=ProcessPoolExecutor,
            ) as pool, patch.object(
                    local, '_template_coefficients', wraps=local._template_coefficients,
            ) as coefficients:
                for key, result in source.iter_localization(
                        5, self.points, self.names, template=self.template, real_mask=self.mask,
                        chunk_shape=(1, 2), workers=2):
                    np.testing.assert_equal(result.common_mask, expected.common_mask[key])
                    for method in expected.methods:
                        np.testing.assert_equal(result[method].centers, expected[method].centers[key])
                        np.testing.assert_equal(result[method].status, expected[method].status[key])
                self.assertEqual(pool.call_count, 1)
                self.assertEqual(coefficients.call_count, 1)

    def test_masked_diagnostics_distinguish_missing_data_from_failed_fits(self):
        r = self.data.compare_localization(4, self.points, real_mask=self.mask, progress=False)
        fig, axes = r.show(common_only=True, show=False)
        self.addCleanup(plt.close, fig)
        coverage = np.ma.filled(axes[0, 0].images[0].get_array(), np.nan)
        np.testing.assert_equal(coverage, [[1., np.nan, 1.], [np.nan, 0., 1.]])
        delta = r.distance_px('background_com', 'CoM', common_only=True)
        separation = np.ma.filled(axes[1, 1].images[0].get_array(), np.nan)
        np.testing.assert_equal(np.isfinite(separation), np.isfinite(delta).any(axis=-1))
        self.assertAlmostEqual(separation[0, 0], np.median(delta[0, 0]))

    def test_multiple_processes_do_not_reorder_or_mutate(self):
        stack = HyperData(np.tile(self.data.array[0], (7, 1, 1)))
        stack.array[3] = 1.
        one = stack.compare_localization(4, self.points, self.names[:2], progress=False)
        two = stack.compare_localization(4, self.points, self.names[:2], workers=2, progress=False)
        for method in one.methods:
            np.testing.assert_equal(one[method].centers, two[method].centers)
            np.testing.assert_equal(one[method].status, two[method].status)


if __name__ == '__main__':
    unittest.main()
