import unittest

import numpy as np
from arc_families import Fan, Study
from engrave import path_length
from PIL import Image, ImageDraw


class FamilyTests(unittest.TestCase):
    def setUp(self):
        self.src = Image.new("L", (120, 90), 10)
        ImageDraw.Draw(self.src).ellipse((12, 8, 105, 75), fill=220)

    def test_shared_center_and_spacing(self):
        fan = Fan(60, 42, 0.3, 30, 1.6, 3, 5, 0.9, 0.4)
        x, y = fan.traces(101)
        cx = 60 - 30 * np.cos(0.3)
        cy = 42 - 30 * np.sin(0.3)
        np.testing.assert_allclose(
            np.hypot(x - cx, y - cy),
            np.broadcast_to(np.arange(24, 37, 3)[:, None], x.shape),
        )
        self.assertAlmostEqual(x[2, 50], 60)
        self.assertAlmostEqual(y[2, 50], 42)

    def test_overlap_and_exact_rollback(self):
        study = Study(self.src)
        p = np.array([[50.0, 50.0], [51.0, 51.0], [52.0, 52.0]])
        s = study.foot([p], 25)
        self.assertAlmostEqual(s.ink.sum() * study.grid**2, study.pen * path_length(p))
        before = study.loss()
        study.apply(s, 1)
        once = study.loss()
        study.apply(s, 1)
        self.assertLess(once - study.loss(), before - once)
        study.apply(s, -1)
        study.apply(s, -1)
        self.assertEqual(study.loss(), before)
        self.assertEqual(study.travel, 0)

    def test_search_replay_and_budgets(self):
        results = []
        for _ in range(2):
            study = Study(self.src, width=180, pen=0.8, cap=14, meters=0.72, seed=9)
            contour = np.array([[25.0, 35.0], [60.0, 48.0]])
            paths = study.run([contour], trials=45, passes=3)
            self.assertTrue(1 < len(paths) <= 14)
            self.assertEqual(len(paths), 1 + sum(f.count for f in study.rings))
            self.assertAlmostEqual(study.travel, sum(map(path_length, paths)))
            self.assertLessEqual(study.travel, 720)
            self.assertTrue(np.all(np.diff(study.history) <= 1e-10))
            for p in paths:
                self.assertTrue(np.all((p >= 0.4) & (p <= study.shape - 0.4)))
                np.testing.assert_array_equal(p, p.round(2))
            results.append([p.tobytes() for p in paths])
        self.assertEqual(*results)

    def test_blank_and_exhausted(self):
        self.assertEqual(Study(Image.new("L", (90, 60), 123)).run([]), [])
        self.assertEqual(Study(self.src, meters=0.001).run([]), [])
