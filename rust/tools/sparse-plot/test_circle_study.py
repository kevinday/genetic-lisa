import math
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from circle_study import CircleStudy, Ring, plot_proof
from PIL import Image, ImageDraw


class PaperTests(unittest.TestCase):
    def setUp(self):
        self.src = Image.new("L", (52, 60), 10)
        ImageDraw.Draw(self.src).ellipse((14, 8, 37, 33), fill=235)

    def test_cap_document_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "proof.svg"
            copies = []
            for _ in range(2):
                study = CircleStudy(self.src, 80, 8, "dark", 0.52, 7)
                study.evolve(5, 28)
                meta = study.write(path)
                doc = ET.parse(path).getroot()
                self.assertTrue(0 < len(doc) <= 5)
                self.assertEqual(len(doc), meta["marks"])
                travel = 0
                for elem in doc:
                    self.assertEqual(elem.tag.split("}")[-1], "circle")
                    x, y, r, tip = map(
                        float,
                        (
                            elem.get("cx"),
                            elem.get("cy"),
                            elem.get("r"),
                            elem.get("stroke-width"),
                        ),
                    )
                    self.assertGreaterEqual(
                        min(x, y, study.width - x, study.height - y), r + tip / 2
                    )
                    travel += 2 * math.pi * r
                self.assertAlmostEqual(travel, meta["travel_mm"], places=1)
                self.assertLess(meta["loss"], meta["blank_loss"])
                copies.append(path.read_bytes())
                study.evolve(5, 3)
                self.assertLessEqual(len(study.rings), 5)
            self.assertEqual(*copies)

    def test_overlap_and_ring_center(self):
        study = CircleStudy(self.src, 80, 8, "dark", 0.5)
        for r, filled in [(2.0, True), (14.0, False)]:
            ring = Ring(study.x[35], study.y[40], r, 0, 0)
            img = study.empty.copy()
            mask = study.footprint(ring)
            study.deposit(img, 0, mask)
            once = img[40, 35]
            study.deposit(img, 0, mask)
            if filled:
                self.assertGreater(once, study.empty[40, 35])
                self.assertAlmostEqual(
                    img[40, 35], once + 0.5 * (study.colors[0] - once), places=5
                )
            else:
                self.assertEqual(img[40, 35], study.empty[40, 35])

    def test_flat_stock_and_bad_physical_size(self):
        study = CircleStudy(Image.new("L", (30, 40), 80), 100, 12)
        study.evolve(4, 10)
        self.assertFalse(study.rings)
        with self.assertRaises(ValueError):
            CircleStudy(self.src, 65, 40)
        self.assertTrue(np.isfinite(study.loss(study.canvas)))

    def test_exported_proof_deposits_ink_at_small_loop_centers(self):
        s = CircleStudy(self.src, 80, 8, "light", 0.5)
        s.rings = [Ring(20, 20, 2, 0, 0), Ring(40, 20, 2, 0, 0), Ring(40, 20, 2, 0, 0)]
        with tempfile.TemporaryDirectory() as folder:
            svg = Path(folder) / "print.svg"
            s.write(svg)
            p = plot_proof(svg, side=600)
        samples = [
            np.asarray(
                p.getpixel(
                    (round(x * p.width / s.width), round(20 * p.height / s.height))
                )
            )
            for x in (5, 20, 40)
        ]
        np.testing.assert_allclose(
            samples, [(238, 230, 216), (139, 134, 128), (90, 86, 83)], atol=1
        )
