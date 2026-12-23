"""Raw beam fits, opt-in screening and sample previews share one alignment plan."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates

import fourdenoise as fd
from fourdenoise_alignment import _sample_positions


def disk(y=32, x=32, radius=5):
    ky, kx = np.indices((65, 65))
    return (((ky - y)**2 + (kx - x)**2) <= radius**2).astype(np.float32)


class AlignmentQualityTests(unittest.TestCase):
    def setUp(self):
        self.array = np.tile(disk(), (5, 7, 1, 1))
        self.array[4, 6] = disk(x=51)
        self.data = fd.HyperData(self.array, real_units='nm', real_conv_factor=(2, -.5),
                                 real_origin=(1, 2))
        self.options = dict(method='disk', search_radius=22, r_center=5)

    def test_strong_wrong_location_does_not_have_to_destroy_the_crop(self):
        original = self.array.copy()
        regular = self.data.alignment(**self.options, progress=False)
        default, info = self.data.alignment(**self.options, progress=False, return_diagnostics=True)
        np.testing.assert_array_equal(regular.array, default.array)
        self.assertEqual(default.pattern_shape, (65, 27))
        self.assertIsInstance(info, fd.AlignmentDiagnostics)
        self.assertEqual(info.outlier_mask.sum(), 1)
        self.assertFalse(info.rejected_mask.any())
        np.testing.assert_allclose(info.scores, 1, atol=1e-7)
        np.testing.assert_allclose(info.displacement_px[4, 6], (0, 19), atol=1e-8)
        self.assertAlmostEqual(info.magnitude_px[4, 6], 19)
        self.assertAlmostEqual(info.retained_fraction, 27 / 65)
        fixed, inspected = self.data.alignment(**self.options, progress=False, return_diagnostics=True,
                                               reject_outliers=True, iterations=2)
        self.assertEqual(fixed.shape, self.array.shape)
        self.assertEqual(inspected.retained_fraction, 1)
        self.assertTrue(inspected.rejected_mask[4, 6])
        self.assertEqual(inspected.accepted_mask.sum(), 34)
        np.testing.assert_array_equal(inspected.valid_mask, inspected.accepted_mask)
        self.assertTrue(np.isnan(inspected.residual_px[4, 6]).all())
        np.testing.assert_allclose(inspected.residual_px[inspected.accepted_mask], 0, atol=1e-6)
        np.testing.assert_allclose(fixed.array[4, 6], disk(x=51), atol=1e-8)
        self.assertEqual(fixed.center_beam_metadata['rejected_fit_count'], 1)
        self.assertEqual(fixed.center_beam_metadata['valid_fit_count'], 34)
        self.assertEqual(fixed.center_beam_metadata['missing_fit_count'], 0)
        np.testing.assert_array_equal(self.array, original)
        np.testing.assert_allclose(info.reference_image, self.array.mean(axis=(0, 1)))
        self.assertFalse(np.shares_memory(inspected.reference_image, self.array))
        fig, axes = inspected.show(show=False)
        self.addCleanup(plt.close, fig)
        np.testing.assert_allclose(axes[0, 0].images[0].get_extent(), (2.25, -1.25, 10, 0))
        self.assertEqual(axes[1, 2].patches[0].get_width(), 65)

    def test_disk_interpolation_computes_at_output_precision(self):
        ky, kx = np.indices((65, 65))
        frame = (8e6 * np.exp(-((ky - 31.73)**2 + (kx - 30.64)**2) / 4)).astype(np.float32)
        aligned, info = fd.HyperData(frame[None]).alignment(
            method='disk', template='gaussian', r_center=3, search_radius=6,
            return_diagnostics=True, progress=False,
        )
        center = info.centers_px[0]
        target = np.array(info.target_center_px)
        start = np.rint(center).astype(int) - target.astype(int)
        h, w = aligned.pattern_shape
        cropped = frame[start[0]:start[0]+h, start[1]:start[1]+w].astype(float)
        coordinates = np.indices((h, w)) + (center - start - target)[:, None, None]
        expected = map_coordinates(cropped, coordinates, order=1, mode='grid-constant')
        np.testing.assert_allclose(aligned.array[0], expected, atol=1e-8, rtol=1e-13)

    def test_display_power_only_scales_pattern_colors(self):
        preview = self.data.preview_alignment(method='disk', n_samples=8)
        before = preview.patterns.copy()
        fits = preview.diagnostics
        centers = fits.centers_px.copy()
        fig, axes = preview.show(n=2, power=.5, vmin=0, vmax=16, show=False)
        self.addCleanup(plt.close, fig)
        for ax in [axes[0, 0], axes[1, 0], axes[1, 1]]:
            self.assertAlmostEqual(ax.images[0].norm(4.), .5)
        fig, axes = fits.show(cmap='magma', power=.25, vmin=1e6, show=False)
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        self.assertEqual(axes[1, 2].images[0].get_cmap().name, 'magma')
        self.assertEqual(axes[1, 2].images[0].norm(1.), 0)
        fig, axes = fits.show(power=.25, vmax=-1, show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes[1, 2].images[0].norm(0.), 1)
        np.testing.assert_array_equal(preview.patterns, before)
        np.testing.assert_allclose(fits.centers_px, centers)
        for kwargs in [dict(power=0), dict(power=np.nan), dict(power=True), dict(vmin=5, vmax=4)]:
            with self.assertRaises(ValueError):
                preview.show(show=False, **kwargs)

    def test_search_boundary_and_radius_endpoint_are_visible(self):
        preview = self.data.preview_alignment(method='disk', search_radius=19, n_samples=35,
                                              radius_reference_dp=disk(), radius_range=(5, 7))
        self.assertEqual(preview.diagnostics.radius_fit_position, 'lower')
        self.assertTrue(preview.diagnostics.search_boundary_mask[-1])
        self.assertFalse(preview.diagnostics.reference_at_boundary)
        fig, axes = preview.show(n=2, zoom=24, show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('lower limit', axes[0, 1].get_title())
        self.assertIn('near search limit', axes[0, 2].get_title())
        self.assertIn('Search (32, 32)', axes[0, 0].get_xlabel())
        self.assertIn('Fit (32.00, 32.00)', axes[0, 0].get_xlabel())
        np.testing.assert_array_equal(preview.diagnostics.valid_mask, preview.diagnostics.accepted_mask)
        self.assertAlmostEqual(np.diff(axes[1, 0].get_xlim())[0], 48)
        with self.assertRaisesRegex(ValueError, 'zoom'):
            preview.show(zoom=0)

    def test_exact_correlation_cutoff_is_independent_of_fft_size(self):
        for radius, search in [(1, 6), (2, 16), (3, None), (7, 30)]:
            with self.subTest(radius=radius, search=search):
                exact = disk(radius=radius)
                altered = exact.copy()
                altered[32, 32] -= .001
                data = fd.HyperData(np.stack([exact, altered]))
                info = data.preview_alignment(
                    method='disk', search_radius=search, r_center=radius, min_score=1,
                ).diagnostics
                self.assertEqual(info.scores[0], 1.)
                self.assertLess(info.scores[1], 1.)
                np.testing.assert_array_equal(info.accepted_mask, [True, False])

    def test_low_scores_missing_and_small_scans_are_distinct(self):
        values = np.stack((disk(), disk(x=51), disk(radius=2), disk() * 0))
        data = fd.HyperData(values)
        _, info = data.alignment(**self.options, min_score=.95, return_diagnostics=True,
                                 reject_outliers=True, progress=False)
        self.assertIsNone(info.outlier_limit_px)
        self.assertFalse(info.outlier_mask.any())
        np.testing.assert_array_equal(info.low_score_mask, [False, False, True, False])
        np.testing.assert_array_equal(info.missing_mask, [False, False, False, True])
        self.assertTrue(np.isnan(info.scores[-1]))
        self.assertTrue(np.isfinite(info.scores[-2]))
        with self.assertRaisesRegex(ValueError, 'No valid beam'):
            fd.HyperData(values[2:]).alignment(**self.options, min_score=.95, progress=False)
        fig, axes = info.show(show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes[0, 0].get_xlabel(), 'Pattern index')

    def test_com_has_no_correlation_and_does_not_crop(self):
        data = fd.HyperData(np.stack([disk(y=30), disk(), disk() * 0, disk(x=34)]))
        aligned, info = data.alignment(method='com', r_center=12, return_diagnostics=True, progress=False)
        self.assertEqual(data.shape, aligned.shape)
        np.testing.assert_allclose(info.displacement_px[0], (-2, 0))
        np.testing.assert_allclose(info.displacement_px[3], (0, 2))
        self.assertTrue(info.missing_mask[2])
        self.assertTrue(np.isnan(info.scores).all())
        fig, axes = info.show(show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('Residual', axes[1, 0].get_title())
        np.testing.assert_allclose(info.residual_px[info.accepted_mask], 0, atol=1e-7)

    def test_preview_uses_only_initial_fits_and_no_warp(self):
        options = dict(method='disk', radius_range=(3, 8), search_radius=22)
        with patch('fourdenoise_alignment._translate', side_effect=AssertionError('No warp')):
            preview = self.data.preview_alignment(n_samples=999, **options)
        self.assertIsInstance(preview, fd.AlignmentPreview)
        self.assertIsNone(preview.diagnostics.residual_px)
        self.assertEqual(preview.radius_px, 5)
        self.assertEqual(preview.patterns.shape, (35, 65, 65))
        self.assertFalse(np.shares_memory(preview.patterns, self.array))
        self.assertEqual(len(preview.diagnostics.radius_scores), 6)
        actual, info = self.data.alignment(**options, progress=False, return_diagnostics=True)
        self.assertEqual(preview.output_shape, actual.pattern_shape)
        np.testing.assert_allclose(preview.diagnostics.centers_px, info.centers_px.reshape(-1, 2))
        np.testing.assert_allclose(preview.diagnostics.radius_scores, info.radius_scores)
        fig, axes = preview.show(n=2, show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('flagged', axes[1, 1].get_title())
        self.assertAlmostEqual(axes[1, 1].patches[0].get_radius(), 5)
        self.assertAlmostEqual(preview.retained_fraction, info.retained_fraction)

    def test_sample_indices_spread_and_validation(self):
        for shape in ((2, 83), (11, 3), (7,), (1, 1), (3, 3), (19, 23)):
            for n in (1, 2, 5, 9, 25, 250):
                indices = _sample_positions(shape, n)
                self.assertEqual(indices.shape, (min(n, np.prod(shape)), len(shape)))
                self.assertEqual(len(np.unique(indices, axis=0)), len(indices))
                self.assertTrue(((indices >= 0) & (indices < shape)).all())
        for options in (dict(n_samples=True), dict(n_samples=0), dict(n_samples=1.5),
                        dict(working_memory_mb=.001), dict(outlier_sigma=-1),
                        dict(return_diagnostics=True), dict(iterations=2),
                        dict(reject_outliers='yes'), dict(min_score=.7), dict(method='disk', min_score=1.1)):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                self.data.preview_alignment(**options)

    def test_subpixel_refinement_is_shared_by_reference_preview_and_stream(self):
        ky, kx = np.indices((25, 27))
        y, x = np.mgrid[-2:3, -3:4]
        truth = np.stack((12 + .18*y, 13 + .12*x), axis=-1)
        radius = 2.5
        yy, xx = np.moveaxis(truth, -1, 0)[..., None, None]
        patterns = np.exp(-((ky - yy)**2 + (kx - xx)**2) / (2 * 1.25**2))
        patterns[0, 0] = 0
        data = fd.HyperData(patterns)
        settings = dict(method='disk', template='gaussian', radius_range=[radius],
                        radius_reference_dp=patterns[1, 1], search_radius=3)
        default = data.preview_alignment(n_samples=35, **settings).diagnostics
        centroid = data.preview_alignment(n_samples=35, refinement='centroid', **settings).diagnostics
        self.assertFalse(default.quadratic_mask.any())
        np.testing.assert_array_equal(default.centers_px, centroid.centers_px)
        with patch('fourdenoise_alignment._quadratic_peak', return_value=None):
            fallback = data.preview_alignment(n_samples=35, refinement='quadratic', **settings).diagnostics
        self.assertFalse(fallback.quadratic_mask.any())
        np.testing.assert_array_equal(fallback.centers_px, centroid.centers_px)

        settings['refinement'] = 'quadratic'
        preview = data.preview_alignment(n_samples=35, **settings)
        sample = preview.diagnostics
        sampled_truth = truth[tuple(preview.indices.T)]
        def error(d):
            return np.nanmean(np.linalg.norm(d.centers_px - sampled_truth, axis=-1))

        self.assertLess(error(sample), error(centroid))
        np.testing.assert_allclose(sample.reference_center_px, truth[1, 1], atol=.05)
        self.assertEqual(sample.quadratic_mask.sum(), 34)
        self.assertEqual(sample.missing_mask.sum(), 1)

        settings.update(iterations=2, return_diagnostics=True, progress=False)
        aligned, fits = data.alignment(**settings)
        np.testing.assert_array_equal(sample.centers_px, fits.centers_px[tuple(preview.indices.T)])
        np.testing.assert_array_equal(sample.quadratic_mask, fits.quadratic_mask[tuple(preview.indices.T)])
        self.assertEqual(fits.refinement, 'quadratic')
        with tempfile.TemporaryDirectory() as folder:
            with fd.HyperData.open(data.save(Path(folder) / 'original.4denoise')) as source:
                path, streamed = source.alignment(destination=Path(folder) / 'aligned.4denoise',
                                                  chunk_shape=(2, 3), **settings)
            restored = fd.HyperData(path)
            self.assertEqual(restored.center_beam_metadata['refinement'], 'quadratic')
            self.assertEqual(restored.history(print_info=False)[-1]['parameters']['refinement'], 'quadratic')
            np.testing.assert_array_equal(streamed.quadratic_mask, fits.quadratic_mask)
            np.testing.assert_allclose(streamed.final_centers_px, fits.final_centers_px)
            np.testing.assert_allclose(restored.array, aligned.array)

    def test_subpixel_refinement_requires_a_template(self):
        for method, policy in (('com', 'quadratic'), ('disk', None), ('disk', 'invalid')):
            with self.subTest(method=method, policy=policy), self.assertRaisesRegex(ValueError, 'refinement'):
                self.data.alignment(method=method, refinement=policy, progress=False)
        com = self.data.preview_alignment(method='com').diagnostics
        self.assertIsNone(com.refinement)
        self.assertIsNone(com.quadratic_mask)
        self.assertIsNone(com.ambiguous_mask)

    def test_half_pixel_plateau_is_one_local_match_not_a_competing_spot(self):
        frames = np.stack([disk(y=32.5, x=31.5), disk(y=32.5, x=32),
                           disk(y=32, x=31.5)]).astype(float)
        expected = np.array([[32.5, 31.5], [32.5, 32], [32, 31.5]])
        for refinement in ('centroid', 'quadratic'):
            for dtype in (np.float32, np.float64):
                with self.subTest(refinement=refinement, dtype=dtype):
                    preview = fd.HyperData(frames.astype(dtype)).preview_alignment(
                        method='disk', r_center=5, search_radius=4, refinement=refinement)
                    self.assertFalse(preview.diagnostics.ambiguous_mask.any())
                    np.testing.assert_array_equal(preview.diagnostics.centers_px, expected)

    def test_tied_spots_choose_nearest_with_row_major_final_tiebreak(self):
        both = disk(x=18) + disk(x=46)
        noisy_left = both.copy()
        noisy_left[32, 18] = .7
        stack = fd.HyperData(np.stack([both, noisy_left, disk(x=46)]))
        settings = dict(method='disk', r_center=5, search_radius=20)
        for x, chosen in ((32, 18), (32.1, 46), (31, 18)):
            with self.subTest(x=x):
                preview = stack.preview_alignment(**settings, center=(32, x))
                diag = preview.diagnostics
                np.testing.assert_array_equal(diag.ambiguous_mask, [True, False, False])
                self.assertFalse(diag.rejected_mask.any())
                np.testing.assert_allclose(diag.centers_px[:, 1], (chosen, 46, 46), atol=1e-12)
        fig, axes = preview.show(n=1, show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('tied', axes[1, 0].get_title())
        fig, axes = diag.show(show=False)
        self.addCleanup(plt.close, fig)
        self.assertIn('Tied, used', [label.get_text() for label in axes[1, 1].get_yticklabels()])

        sample = fd.HyperData(np.tile(both, (2, 3, 1, 1)))
        opts = dict(method='disk', radius_range=[5], search_radius=32, center=(32, 33),
                    radius_reference_dp=both, return_diagnostics=True, progress=False)
        aligned, reference = sample.alignment(**opts)
        self.assertTrue(reference.reference_ambiguous)
        np.testing.assert_allclose(reference.reference_center_px, (32, 46), atol=1e-12)
        self.assertEqual(reference.ambiguous_mask.sum(), 6)
        self.assertEqual(aligned.history()[-1]['parameters']['ambiguous_fit_count'], 6)
        self.assertTrue(aligned.center_beam_metadata['reference_ambiguous'])
        with tempfile.TemporaryDirectory() as folder:
            name = sample.save(Path(folder) / 'input.4denoise')
            with fd.HyperData.open(name) as source:
                target, streamed = source.alignment(destination=Path(folder) / 'output.4denoise',
                                                    chunk_shape=(1, 2), **opts)
            np.testing.assert_array_equal(streamed.ambiguous_mask, reference.ambiguous_mask)
            np.testing.assert_array_equal(fd.HyperData(target).array, aligned.array)

    def test_streamed_preview_fits_only_sample_and_screening_is_scan_wide(self):
        self.array[1, 0] = 0
        self.array[0, 2] = disk(radius=2)
        with tempfile.TemporaryDirectory() as folder:
            source_file = self.data.save(Path(folder) / 'input.4denoise')
            target = Path(folder) / 'aligned.4denoise'
            with fd.HyperData.open(source_file) as source:
                with patch.object(source, 'load', side_effect=AssertionError('No full read')):
                    reader = source._dataset
                    proxy = MagicMock(shape=reader.shape, dtype=reader.dtype)
                    proxy.__getitem__.side_effect = reader.__getitem__
                    with patch.object(source, '_dataset', proxy):
                        read = proxy.__getitem__
                        preview = source.preview_alignment(n_samples=9, **self.options)
                        self.assertEqual(read.call_count, 9)
                        for call in read.call_args_list:
                            self.assertTrue(all(s.stop - s.start == 1 for s in call.args[0][:2]))
                        read.reset_mock()
                        with self.assertRaisesRegex(ValueError, 'working_memory_mb'):
                            source.preview_alignment(n_samples=9, working_memory_mb=.001, **self.options)
                        self.assertEqual(read.call_count, 0)
                    for kwargs in (self.options, dict(method='com', r_center=24)):
                        common = dict(**kwargs, return_diagnostics=True, reject_outliers=True, progress=False)
                        expected, a = self.data.alignment(**common)
                        for tile in (1, (3, 2)):
                            path, b = source.alignment(destination=target, overwrite=True,
                                                       chunk_shape=tile, **common)
                            actual = fd.HyperData(path)
                            np.testing.assert_allclose(expected.array, actual.array, atol=1e-8)
                            for name in ('centers_px', 'scores', 'reference_image', 'rejected_mask',
                                         'missing_mask', 'final_centers_px'):
                                np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-8)
                            self.assertEqual(actual.center_beam_metadata['rejected_fit_count'],
                                             int(a.rejected_mask.sum()))
            self.assertEqual(preview.patterns.shape, (9, 65, 65))
            np.testing.assert_array_equal(preview.patterns, self.array[tuple(preview.indices.T)])
            fig, _ = preview.show(show=False)
            self.addCleanup(plt.close, fig)
