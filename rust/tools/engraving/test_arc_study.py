import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import arc_study as arc
import numpy as np
from PIL import Image, ImageDraw


class ArcStudyTests(unittest.TestCase):
    def test_continuous_seam(self):
        runs = list(arc.intervals(np.array([True, True, False, False, True])))
        self.assertEqual(len(runs), 1)
        np.testing.assert_array_equal(runs[0], [4, 0, 1])
        self.assertEqual(list(arc.intervals(np.zeros(5, bool))), [])
        np.testing.assert_array_equal(
            next(arc.intervals(np.ones(4, bool))), [0, 1, 2, 3, 0]
        )

    def test_arc_conflicts_and_length(self):
        def segment(x):
            return np.array([[x, 1.0], [x + 10.0, 1.0], [x + 20.0, 1.0]])

        bank = [
            (segment(x), np.ones(3), 0, np.arange(x // 10, x // 10 + 3))
            for x in [0, 10, 50]
        ]
        for limit, count in [(41, 2), (21, 1), (10, 0)]:
            paths, _ = arc.evolve_arcs(
                bank, [90, 50], 10, 3, limit, np.random.default_rng(1)
            )
            self.assertEqual(len(paths), count)
            if count == 2:
                self.assertTrue(any(p[0, 0] == 50 for p in paths))

    def test_blank_and_invalid(self):
        src = Image.new("L", (30, 40), 120)
        self.assertEqual(arc.draw(src)[1], [])
        for kw in [
            {"pen": 0},
            {"width": 0},
            {"center": (-1, 0)},
            {"meters": -1},
            {"marks": 0},
        ]:
            with self.assertRaises(ValueError):
                arc.draw(src, **kw)

    def test_physical_svg_replay(self):
        img = Image.new("L", (104, 82), 12)
        draw = ImageDraw.Draw(img)
        draw.ellipse((20, 7, 84, 75), fill=210)
        draw.ellipse((35, 23, 57, 46), fill=44)
        with TemporaryDirectory() as tmp:
            files = []
            for _ in range(2):
                height, paths, _ = arc.draw(img, 180, 0.8, 16, 0.65)
                out = Path(tmp) / "proof.svg"
                arc.write_svg(
                    out, 180, height, 0.8, "black", [arc.Layer("ink", "white", paths)]
                )
                files.append(out.read_bytes())
                doc = ET.parse(out).getroot()
                self.assertEqual(len(doc), 1)
                layer = doc[0]
                self.assertEqual(layer.get("stroke-width"), "0.8")
                self.assertEqual(layer.get("fill"), "none")
                self.assertTrue(0 < len(layer) <= 16)
                length = 0
                for node in layer:
                    d = node.get("d")
                    self.assertEqual(d.count("M"), 1)
                    pts = np.array(
                        [p.split(",") for p in d[1:].rstrip("Z").split()], float
                    )
                    self.assertTrue(
                        np.all((pts >= 0.4) & (pts <= [179.6, height - 0.4]))
                    )
                    if d.endswith("Z"):
                        pts = np.vstack((pts, pts[0]))
                    length += arc.path_length(pts)
                self.assertLessEqual(length, 650)
            self.assertEqual(*files)
