"""Check peak provenance, calibrated overlays and consistent eager/source results."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import matplotlib.pyplot as plt
import numpy as np

from fourdenoise import HyperData, PeakDiagnostics, PeakScanResult


class PeakDiagnosticTests(unittest.TestCase):
    def setUp(self):
        ky, kx = np.indices((33, 39))
        frame = np.full((33, 39), 5., dtype=np.float32)
        frame[(ky - 8)**2 + (kx - 19)**2 <= 4] += 50
        frame[(ky - 16)**2 + (kx - 27)**2 <= 4] += 50
        frame[(ky - 24)**2 + (kx - 19)**2 <= 4] += 50
        values = np.tile(frame, (2, 2, 1, 1))
        values[0, 1] = 0
        self.data = HyperData(values, real_units='nm', real_conv_factor=(1, -2), real_origin=(5, 6),
                              reciprocal_units='mrad', reciprocal_conv_factor=.25)
        self.options = dict(radius=2, min_distance=3, real_mask=np.array([[1, 1], [0, 1]], bool),
                            intensity_radius=2, n_fold=4, sym_mode='repair', progress=False)

    def test_repaired_rows_do_not_create_intensity(self):
        result = self.data.get_peaks(**self.options, return_scan=True)
        self.assertIsInstance(result, PeakScanResult)
        self.assertEqual(result.coords[0, 0].shape, (4, 2))
        self.assertTrue(np.isnan(result.intensities[0, 0][result.synthetic_mask[0, 0]]).all())
        fields = result.diagnostics()
        np.testing.assert_array_equal(fields['status'], [['measured', 'empty'], ['skipped', 'measured']])
        np.testing.assert_allclose(fields['observed_counts'], [[3, 0], [np.nan, 3]])
        np.testing.assert_allclose(fields['repair_fraction'], [[.25, np.nan], [np.nan, .25]])
        np.testing.assert_allclose(fields['total_intensity'], [[3 * 13 * 55, 0], [np.nan, 3 * 13 * 55]])
        self.assertAlmostEqual(fields['median_score'][0, 0], np.nanmedian(result.scores[0, 0]))
        fig, axes = result.plot_diagnostics(show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes[0, 0].get_xlabel(), 'Rx (nm)')
        np.testing.assert_allclose(axes[0, 0].images[0].get_extent(), (7, 3, 6.5, 4.5))

    def test_calibrated_overlay_from_pixel_and_calibrated_coordinates(self):
        for mode in ('pixels', 'calibrated'):
            result = self.data.get_peaks(**self.options, return_scan=True, coords_units=mode)
            for display, scale in (('calibrated', .25), ('pixels', 1.)):
                fig, axes = result.plot_examples(data=self.data, indices=[(0, 0), (1, 0)],
                                                 axis_units=display, show=False)
                self.addCleanup(plt.close, fig)
                ax = axes[0, 0]
                np.testing.assert_allclose(ax.images[0].get_extent(), np.array([-19.5, 19.5, -16.5, 16.5]) * scale)
                measured, generated = ax.collections
                self.assertEqual(set(map(tuple, measured.get_offsets().data)),
                                 {(0, 8 * scale), (8 * scale, 0), (0, -8 * scale)})
                np.testing.assert_array_equal(generated.get_offsets(), [[-8 * scale, 0]])
                self.assertEqual(ax.get_aspect(), 1)
                self.assertIn('skipped', axes[0, 1].get_title())
                np.testing.assert_array_equal(ax.images[0].get_array(), self.data.array[0, 0])

    def test_automatic_panels_span_scan_interior_and_use_view_units(self):
        array = np.tile(self.data.array[0, 0], (5, 5, 1, 1))
        data = HyperData(array, real_units='A', real_conv_factor=2.,
                         reciprocal_units='A^-1', reciprocal_conv_factor=.05)
        result = data.get_peaks(2, 3, return_scan=True, progress=False)
        fig, axes = result.plot_examples(n=6, show=False)
        self.addCleanup(plt.close, fig)
        titles = [ax.get_title().split(']')[0] for ax in axes.flat]
        self.assertEqual(len(set(titles)), 6)
        self.assertIn('[2, 2', titles)
        self.assertIn('[0, 0', titles)
        self.assertIn('[4, 4', titles)
        self.assertEqual(axes[0, 0].get_xlabel(), 'Kx (\u00c5$^{-1}$)')
        fig, axes = result.plot_diagnostics(show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes[0, 0].get_ylabel(), 'Ry (\u00c5)')

    def test_loaded_peaks_no_source_dependency_or_implicit_load(self):
        eager = self.data.get_peaks(**self.options, return_scan=True, coords_units='auto')
        with tempfile.TemporaryDirectory() as folder:
            saved = self.data.save(Path(folder) / 'scan.4denoise')
            with HyperData.open(saved) as source:
                path = source.get_peaks(**self.options, destination=Path(folder) / 'peaks.h5',
                                        coords_units='auto', chunk_size=1)
                restored = PeakScanResult.load(path)
                with patch.object(source, 'load', side_effect=AssertionError('No load')), \
                        patch.object(source, 'get_dp', wraps=source.get_dp) as fetch:
                    fig, axes = restored.plot_examples(data=source, n=2, show=False)
                    self.addCleanup(plt.close, fig)
                    self.assertEqual(fetch.call_count, 2)
                    self.assertEqual(len(axes[0, 0].images), 1)
            for name, values in eager.diagnostics().items():
                np.testing.assert_array_equal(restored.diagnostics()[name], values)
            with self.assertRaisesRegex(ValueError, 'closed'):
                restored.plot_examples(data=source)
        fig, axes = restored.plot_examples(n=1, show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(len(axes[0, 0].images), 0)

    def test_small_summaries_do_not_load_coordinates_or_require_the_source(self):
        with tempfile.TemporaryDirectory() as folder:
            saved = self.data.save(Path(folder) / 'scan.4denoise')
            with HyperData.open(saved) as source:
                path = source.get_peaks(**self.options, destination=Path(folder) / 'peaks.h5',
                                        coords_units='auto', chunk_size=1)
            full = PeakScanResult.load(path).diagnostics()
            reads = []
            getitem = h5py.Dataset.__getitem__

            def monitor(dataset, key):
                self.assertNotIn(dataset.name, ('/coords', '/orbit_ids'))
                self.assertNotIn('/metadata/source_metadata/reciprocal_conv_factor', dataset.name)
                if dataset.name == '/scores':
                    reads.append(key)
                return getitem(dataset, key)

            with patch.object(h5py.Dataset, '__getitem__', monitor):
                maps = PeakDiagnostics.load(path, working_memory_mb=.0008)
            self.assertEqual(reads, [slice(0, 4), slice(4, 8)])
            with self.assertRaisesRegex(ValueError, 'one pattern'):
                PeakDiagnostics.load(path, working_memory_mb=.0005)
            with self.assertRaisesRegex(ValueError, 'scan index'):
                PeakDiagnostics.load(path, working_memory_mb=.0001)
        for name, expected in full.items():
            np.testing.assert_array_equal(maps[name], expected)
        self.assertEqual(maps.metadata['source_history'], self.data.history())
        self.assertEqual(maps.metadata['detector_options']['radius'], self.options['radius'])
        self.assertEqual(maps.metadata['intensity_radius_pixels'], self.options['intensity_radius'])
        self.assertIs(maps['observed_counts'], maps.observed_counts)
        with self.assertRaises(KeyError):
            _ = maps['metadata']
        fig, axes = maps.show(show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes[0, 0].get_xlabel(), 'Rx (nm)')
        np.testing.assert_allclose(axes[0, 0].images[0].get_extent(), (7, 3, 6.5, 4.5))

    def test_peak_tables_retain_processing_context_without_fabricating_legacy_steps(self):
        processed = self.data.clip(0).denoise('median', window_size=3)
        eager = processed.get_peaks(return_scan=True, **self.options)
        with tempfile.TemporaryDirectory() as folder:
            saved = processed.save(Path(folder) / 'scan.4denoise')
            with HyperData.open(saved) as source:
                path = source.get_peaks(**self.options, destination=Path(folder) / 'peaks.h5')
            for obj in (eager, eager.diagnostics(), PeakScanResult.load(path), PeakDiagnostics.load(path)):
                self.assertEqual(obj.metadata['source_history'], processed.history())
                obj.metadata['source_history'].clear()
            self.assertEqual(processed.history()[-1]['operation'], 'denoise')
            with h5py.File(path, 'r+') as file:
                del file['metadata/source_history']
            for loader in (PeakScanResult.load, PeakDiagnostics.load):
                self.assertNotIn('source_history', loader(path).metadata)

    def test_file_diagnostics_follow_starts_not_scan_order(self):
        with tempfile.TemporaryDirectory() as folder:
            saved = self.data.save(Path(folder) / 'scan.4denoise')
            with HyperData.open(saved) as source:
                path = source.get_peaks(**self.options, destination=Path(folder) / 'peaks.h5')
            with h5py.File(path, 'r+') as file:
                file['starts'][0, 0], file['starts'][1, 1] = 4, 0
                file['synthetic_mask'][:4] = True
                file['intensities'][:4] = np.nan
                file['scores'][:4] = np.nan
            actual = PeakDiagnostics.load(path)
            self.assertEqual(actual.status[1, 1], 'repaired_only')
            self.assertEqual(actual.repair_fraction[1, 1], 1.)
            self.assertTrue(np.isnan(actual.median_score[1, 1]))
            self.assertEqual(actual.total_intensity[1, 1], 0.)
            for name, expected in PeakScanResult.load(path).diagnostics().items():
                np.testing.assert_array_equal(actual[name], expected)
            with h5py.File(path, 'r+') as file:
                file['starts'][0, 0] = 1
            for loader in (PeakScanResult.load, PeakDiagnostics.load):
                with self.assertRaisesRegex(ValueError, 'overlapping'):
                    loader(path)

    def test_scan_coordinates_and_indexed_errors(self):
        cepstrum = self.data.get_ewpc()
        with self.assertRaisesRegex(ValueError, 'EWPC'):
            cepstrum.get_peaks(2, 3, return_scan=True, progress=False)
        details = cepstrum.get_peaks(2, 3, return_details=True, progress=False)
        self.assertEqual(details[0][0].coords.shape[1], 2)
        peaks = self.data.get_peaks(return_scan=True, **self.options)
        with self.assertRaisesRegex(ValueError, 'Cartesian'):
            peaks.plot_examples(data=cepstrum, show=False)
        empty = dict(self.options, real_mask=np.zeros((2, 2), bool))
        with self.assertRaisesRegex(ValueError, 'r_range'):
            self.data.get_peaks(return_scan=True, r_range=(50, 60), **empty)
        self.data.array[1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, r'scan index \(1, 1\).*no finite'):
            self.data.get_peaks(return_scan=True, **self.options)

    def test_lists_are_still_default_and_invalid_arguments_are_explicit(self):
        stack = HyperData(self.data.array[0])
        entries = stack.get_peaks(2, 3, progress=False)
        self.assertIsInstance(entries, list)
        peak_scan = stack.get_peaks(2, 3, return_scan=True, progress=False)
        self.assertIsNone(peak_scan.diagnostics()['total_intensity'])
        np.testing.assert_array_equal(peak_scan.coords[0], entries[0])
        fig, axes = peak_scan.plot_diagnostics(show=False)
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes[0, 0].get_xlabel(), 'Pattern index')
        fig, axes = peak_scan.plot_examples(indices=[0, 1], data=stack.array, show=False,
                                            power=.5, vmin=0, vmax=100)
        self.addCleanup(plt.close, fig)
        self.assertAlmostEqual(axes[0, 0].images[0].norm(25.), .5)
        self.assertEqual(axes[0, 1].images[0].get_clim(), (0, 100))
        self.assertIn('no detections', axes[0, 1].get_title())
        for options in (dict(return_scan=True, return_details=True), dict(return_scan='yes'),
                        dict(intensity_radius=1), dict(return_scan=True, intensity_radius=-1)):
            with self.assertRaises((ValueError, TypeError)):
                stack.get_peaks(2, 3, **options)
        for options in (dict(indices=[-1]), dict(indices=[9]), dict(data=self.data), dict(n=0),
                        dict(axis_units='calibrated')):
            with self.assertRaises(ValueError):
                peak_scan.plot_examples(**options)
