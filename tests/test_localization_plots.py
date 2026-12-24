"""The local plots must respect detector pixels, physical scan axes and masks."""

import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from fourdenoise import HyperData, ReciprocalSpace


class TestMeasurementPlots(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:27, :35]
        self.image = 3. + 41*np.exp(-.5*((y-8.2)**2 + (x-19.4)**2))
        self.dp = ReciprocalSpace(self.image)
        self.scan = HyperData(np.tile(self.image, (2, 3, 1, 1)), real_units='nm',
                              real_conv_factor=(.6, .3), real_origin=(1., -2.))
        self.opts = dict(r=4, ref_coords=[[8, 19]], return_details=True, method='background_com',
                         noise_sigma=1.)
        self.rows = self.scan.get_centers(**self.opts, real_mask=[[True, True, True], [False, True, True]],
                                          progress=False)
        self.initial = set(plt.get_fignums())

    def tearDown(self):
        for n in set(plt.get_fignums()) - self.initial:
            plt.close(n)

    def test_summary_preserves_anisotropic_extents_and_missing_patterns(self):
        with patch.object(plt, 'show') as show:
            fig, axes = self.rows.plot_diagnostics(show=False)
            self.assertEqual(axes.shape, (2, 3))
            im = axes[0,0].images[0]
            np.testing.assert_allclose(im.get_extent(), [-2.15, -1.25, 1.9, .7])
            self.assertTrue(np.ma.getmaskarray(im.get_array())[1,0])
            self.assertEqual(im.get_array()[0,1], 1)
            self.assertIn('nm', axes[0,0].get_xlabel())
            self.assertIn('5', [t.get_text() for t in axes[1,2].texts])
            fig.canvas.draw()
            show.assert_not_called()

    def test_single_pattern_stack_and_empty_are_distinct(self):
        single = self.dp.get_centers(**self.opts)
        _, axes = single.plot_diagnostics(show=False)
        self.assertEqual(axes[0,0].get_xlabel(), 'Peak index')
        stack = HyperData(np.stack((self.image,self.image)))
        rows = stack.get_centers(4, [[[8,19]], []], return_details=True, progress=False)
        _, axes = rows.plot_diagnostics(show=False)
        self.assertEqual(axes[0,0].get_xlabel(), 'Pattern index')
        np.testing.assert_equal(axes[0,0].lines[0].get_ydata(), [1,0])
        self.assertIn('No center SE for CoM', axes[1,1].texts[0].get_text())
        empty = self.dp.get_centers(4, np.empty((0, 2)), return_details=True)
        _, axes = empty.plot_diagnostics(show=False)
        self.assertEqual(axes[1,2].texts[0].get_text(), 'No seeds')

    def test_spot_overlay_displays_one_window_without_transposition(self):
        with patch.object(plt, 'show') as show:
            fig, ax = self.rows.plot_spot(self.scan, 0, index=(1, 2), show=False)
            self.assertEqual(ax.get_aspect(), 1.)
            self.assertEqual(len(ax.patches), 2)
            self.assertEqual([c.radius for c in ax.patches], [4., 6.])
            self.assertEqual(tuple(ax.patches[0].center), (19.,8.))
            np.testing.assert_allclose(ax.collections[1].get_offsets(), self.rows.centers[1,2,:,::-1])
            self.assertLess(ax.images[0].get_array().size, self.image.size)
            self.assertIn('Kx', ax.get_xlabel())
            self.assertIn('Ky', ax.get_ylabel())
            fig.canvas.draw()
            _, skipped = self.rows.plot_spot(self.scan, 0, index=(1, 0), show=False)
            self.assertEqual(len(skipped.collections), 1)
            self.assertIn('masked', skipped.get_title())
            show.assert_not_called()
        single = self.dp.get_centers(**self.opts)
        _, ax = single.plot_spot(self.dp, 0, show=False)
        self.assertIn('success', ax.get_title())

    def test_invalid_overlays_fail_before_opening_a_figure(self):
        for index, peak in ((None,0), ((0,3),0), ((1,2),1), ((1,1),True)):
            with self.assertRaises(ValueError):
                self.rows.plot_spot(self.scan,peak,index=index,show=False)
        with self.assertRaisesRegex(ValueError,'dimensions'):
            self.rows.plot_spot(self.dp,0,index=(1,2),show=False)
        self.assertEqual(set(plt.get_fignums()),self.initial)
