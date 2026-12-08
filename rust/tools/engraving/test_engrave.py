import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

import engrave


class EngravingTests(unittest.TestCase):
    def setUp(self):
        self.small = patch.object(engrave, "ANALYSIS_SIDE", 112)
        self.small.start()
        self.addCleanup(self.small.stop)
        self.image = Image.new("L", (72, 54), 8)
        draw = ImageDraw.Draw(self.image)
        draw.ellipse((9, 5, 54, 48), fill=190)
        draw.ellipse((30, 15, 58, 40), fill=244)
        draw.line((12, 33, 47, 25), fill=15, width=3)

    def test_uniform_geodesic_has_distance_in_mm(self):
        cost = np.full((21, 24), 0.5)
        phase = engrave.travel_time(cost, [(4, 7), (16, 18)], np.array([0.8, 1.3]))
        for y, x in ((4, 7), (9, 10), (12, 14), (20, 23)):
            expected = min(np.hypot((x - sx) * 0.8, (y - sy) * 1.3) * 0.5
                           for sy, sx in ((4, 7), (16, 18)))
            self.assertAlmostEqual(phase[y, x], expected, delta=0.07)

    def test_shadow_gap_across_closed_seam(self):
        points = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.], [0., 0.]])
        visible = engrave.visible_segments(points, np.array([1., 0., 0., 1., 1.]), .5)
        self.assertEqual(len(visible), 1)
        np.testing.assert_allclose(visible[0], [[1, 2], [0, 2], [0, 0], [1, 0]])

    def test_blank_auto_stock_both_polarities_and_styles(self):
        for tone, stock in ((0, "black"), (255, "white")):
            for style in ("orbit", "relief"):
                with self.subTest(tone=tone, style=style):
                    _, swatch, layers = engrave.engraving(Image.new("L", (64, 56), tone), style=style)
                    self.assertEqual(swatch, engrave.PALETTES[stock][0])
                    self.assertFalse(any(layer.paths for layer in layers))

    def test_drawable_paths_and_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "plot.svg"
            for style in ("orbit", "relief"):
                for pens in (1, 2):
                    with self.subTest(style=style, pens=pens):
                        height, stock, layers = engrave.engraving(
                            self.image, self.image, width_mm=95, pen_mm=0.65, style=style, pens=pens)
                        stats = engrave.write_svg(out, 95, height, 0.65, stock, layers)
                        root = ET.parse(out).getroot()
                        self.assertEqual(root.get("width"), "95.000mm")
                        self.assertEqual(len(root), pens)
                        self.assertEqual({node.tag.split("}")[-1] for node in root.iter()},
                                         {"svg", "g", "path"})
                        for group, receipt in zip(root, stats):
                            self.assertEqual(group.get("fill"), "none")
                            self.assertEqual(group.get("stroke-width"), "0.65")
                            self.assertEqual(len(group), receipt["paths"])
                            self.assertGreater(len(group), 0)
                            travel = 0
                            for geom in group:
                                path = geom.attrib["d"]
                                coords = np.array([v.split(",") for v in path[1:].rstrip("Z").split()],
                                                  dtype=float)
                                self.assertTrue(np.all(coords >= 0.325))
                                self.assertTrue(np.all(coords <= np.array([95, height]) - 0.325))
                                if path.endswith("Z"):
                                    coords = np.vstack((coords, coords[0]))
                                travel += engrave.path_length(coords)
                            self.assertAlmostEqual(travel / 1000, receipt["pen_down_m"], places=3)

    def test_mismatched_aspect_ratio_and_bad_dimensions(self):
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            engrave.engraving(self.image, self.image.transpose(Image.Transpose.ROTATE_90))
        for width, pen in ((100, 0), (float("nan"), 1), (1, 2), (1e8, 0.1)):
            with self.assertRaises(ValueError):
                engrave.engraving(self.image, width_mm=width, pen_mm=pen)

    @unittest.skipUnless(shutil.which("rsvg-convert"), "preview needs librsvg")
    def test_cli_proof_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            src, svg, png = [Path(folder) / f for f in ("image.png", "print.svg", "proof.png")]
            self.image.save(src)
            cli = ["engrave.py", str(src), str(svg), "--preview", str(png), "--width-mm", "95"]
            with patch.object(sys, "argv", cli), contextlib.redirect_stdout(io.StringIO()) as log:
                engrave.main()
                first = svg.read_bytes()
                engrave.main()
                self.assertEqual(first, svg.read_bytes())
            report = json.loads(log.getvalue().splitlines()[0])
            with Image.open(png) as proof:
                self.assertEqual(max(proof.size), 1800)
                self.assertGreater(np.asarray(proof.convert("L")).std(), 20)
                self.assertEqual(proof.convert("RGB").getpixel((0, 0)), (10, 12, 14))
            self.assertEqual(report["style"], "orbit")
            with patch.object(sys, "argv", ["engrave.py", str(src), str(src)]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                engrave.main()
            self.assertTrue(src.read_bytes().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
