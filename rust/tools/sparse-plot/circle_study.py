"""Evolve a budget of physical circular pen motions against a distance-view target."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageColor, ImageOps
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class Ring:
    x: float
    y: float
    radius: float
    nib: int
    ink: int


PAPERS = {"dark": "#232323", "light": "#eee6d8", "tone": "#ab9b86"}
INKS = {"dark": ("#f7efdc",), "light": ("#282627",), "tone": ("#302b29", "#f7efdc")}


def grey(color):
    return (
        sum(
            w * int(color[k : k + 2], 16)
            for k, w in zip((1, 3, 5), (0.299, 0.587, 0.114))
        )
        / 255
    )


def nib_mask(x, y, pixel, cx, cy, r, tip, opacity):
    ext = r + tip / 2 + pixel
    xs = slice(*np.searchsorted(x, [cx - ext, cx + ext]))
    ys = slice(*np.searchsorted(y, [cy - ext, cy + ext]))
    dist = np.hypot(x[xs] - cx, y[ys, None] - cy)
    coverage = np.clip(0.5 + (tip / 2 - np.abs(dist - r)) / pixel, 0, 1)
    return (ys, xs), (coverage * opacity).astype(np.float32)


def plot_proof(svg, side=840):
    """Render our exported centerlines as nib footprints, in deposition order."""
    doc = ET.parse(svg).getroot()
    _, _, width, height = map(float, doc.get("viewBox").split())
    w, h = [max(1, round(side * v / max(width, height))) for v in (width, height)]
    x = (np.arange(w) + 0.5) * width / w
    y = (np.arange(h) + 0.5) * height / h
    paper = ImageColor.getrgb(doc.get("style").removeprefix("background-color:"))
    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[:] = paper
    for e in doc:
        area, alpha = nib_mask(
            x,
            y,
            (width / w + height / h) / 2,
            *(
                float(e.get(k))
                for k in ("cx", "cy", "r", "stroke-width", "stroke-opacity")
            ),
        )
        rgb[area] += alpha[:, :, None] * (
            ImageColor.getrgb(e.get("stroke")) - rgb[area]
        )
    return Image.fromarray(np.rint(rgb).astype(np.uint8))


class CircleStudy:
    def __init__(
        self, source, width, tip, paper="tone", opacity=0.62, seed=7, open_rings=False
    ):
        if (
            not all(math.isfinite(v) and v > 0 for v in (width, tip, opacity))
            or opacity > 1
        ):
            raise ValueError(
                "width and nib must be positive; ink deposit must be in (0, 1]"
            )
        self.width = width
        self.height = width * source.height / source.width
        self.limit = min(width, self.height)
        if tip > 0.45 * self.limit or min(source.size) / max(source.size) < 0.06:
            raise ValueError("sheet is too narrow for this study")
        self.tips = (tip, tip * 0.32)
        if paper not in PAPERS:
            raise ValueError("unknown paper profile")
        self.paper = paper
        self.opacity = opacity
        self.rng = np.random.default_rng(seed)
        self.open_rings = open_rings
        self.rings = []
        self.masks = []
        self.colors = [grey(c) for c in INKS[paper]]
        w, h = [max(2, round(96 * v / max(source.size))) for v in source.size]
        self.x = (np.arange(w) + 0.5) * width / w
        self.y = (np.arange(h) + 0.5) * self.height / h
        self.pixel = (self.width / w + self.height / h) / 2
        self.empty = np.full((h, w), grey(PAPERS[paper]), dtype=np.float32)
        self.canvas = self.empty.copy()
        src = (
            np.asarray(
                source.convert("L").resize((w, h), Image.Resampling.LANCZOS),
                dtype=np.float32,
            )
            / 255.0
        )
        lo, hi = np.percentile(src, (2, 98))
        # In a flat field the bare stock is already the entire composition.
        tone = np.clip((src - lo) / max(hi - lo, 0.15), 0, 1)
        values = [*self.colors, self.empty[0, 0]]
        self.target = (min(values) + (max(values) - min(values)) * tone).astype(
            np.float32
        )
        if hi - lo < 1e-5 and np.ptp(src) < 1e-5:
            self.target = self.empty.copy()
        z = self.target - gaussian_filter(self.target, 4)
        yy, xx = np.indices((h, w))
        weight = 0.25 + np.exp(
            -0.5 * (((xx / w - 0.5) / 0.32) ** 2 + ((yy / h - 0.45) / 0.34) ** 2)
        )
        self.weight = (weight * (1 + 2 * np.minimum(np.abs(z) / 0.14, 1))).astype(
            np.float32
        )
        self.coarse = gaussian_filter(self.target, 2.8)
        self.detail = self.target - gaussian_filter(self.target, 5)
        self.start_loss = self.loss(self.empty)

    def loss(self, img):
        return float(
            np.mean(
                self.weight
                * (
                    0.58 * (gaussian_filter(img, 2.8) - self.coarse) ** 2
                    + 0.22 * (img - self.target) ** 2
                    + 0.60 * (img - gaussian_filter(img, 5) - self.detail) ** 2
                )
            )
        )

    def fit_ring(self, x, y, r, nib, ink):
        # A loop with radius <= half the tip covers its center in one pen motion.
        # Limit the central hole in the default study so clear paper stays *between* marks.
        max_radius = (
            0.25 * self.limit
            if self.open_rings
            else min(0.25 * self.limit, 0.55 * self.tips[nib])
        )
        r = float(np.clip(r, 0.18 * self.tips[nib], max_radius))
        margin = r + self.tips[nib] / 2 + 0.001
        return Ring(
            float(np.clip(x, margin, self.width - margin)),
            float(np.clip(y, margin, self.height - margin)),
            r,
            nib,
            ink,
        )

    def footprint(self, g):
        return nib_mask(
            self.x,
            self.y,
            self.pixel,
            g.x,
            g.y,
            g.radius,
            self.tips[g.nib],
            self.opacity,
        )

    def deposit(self, img, ink, mask):
        area, alpha = mask
        img[area] += alpha * (self.colors[ink] - img[area])

    def propose(self, p):
        idx = self.rng.choice(self.target.size, p=p)
        y, x = np.unravel_index(idx, self.target.shape)
        ink = int(len(self.colors) > 1 and self.target[y, x] > self.canvas[y, x])
        nib = int(self.rng.random() < 0.35)
        r = self.limit * self.rng.uniform(0.015, 0.18)
        theta = self.rng.uniform(0, 2 * math.pi)
        return self.fit_ring(
            self.x[x] + r * math.cos(theta),
            self.y[y] + r * math.sin(theta),
            r,
            nib,
            ink,
        )

    def refine(self, index, trials):
        background = self.empty.copy()
        for g, m in zip(self.rings[:index], self.masks[:index]):
            self.deposit(background, g.ink, m)
        residual = (self.target - self.canvas) ** 2 * self.weight + 1e-7
        p = residual.ravel().astype(float)
        p /= p.sum()
        best = self.rings[index] if index < len(self.rings) else None
        best_score = self.loss(self.canvas)
        winner = None
        for _ in range(trials):
            if best is None or self.rng.random() < 0.28:
                g = self.propose(p)
            else:
                d = (
                    self.rng.normal(size=3)
                    * self.limit
                    * self.rng.choice([0.012, 0.04, 0.09])
                )
                nib = best.nib ^ int(self.rng.random() < 0.10)
                ink = best.ink ^ int(len(self.colors) > 1 and self.rng.random() < 0.06)
                g = self.fit_ring(
                    best.x + d[0], best.y + d[1], best.radius + d[2], nib, ink
                )
            out = background.copy()
            m = self.footprint(g)
            self.deposit(out, g.ink, m)
            for other, mask in zip(self.rings[index + 1 :], self.masks[index + 1 :]):
                self.deposit(out, other.ink, mask)
            score = self.loss(out)
            if score < best_score:
                best_score, best, winner = score, g, (m, out)
        if winner:
            mask, self.canvas = winner
            self.rings[index : index + 1] = [best]
            self.masks[index : index + 1] = [mask]

    def evolve(self, cap, trials):
        if cap < max(1, len(self.rings)) or trials < 1:
            raise ValueError("mark cap and proposal count must be positive")
        for _ in range(cap - len(self.rings)):
            self.refine(len(self.rings), trials)
            if self.rings:
                self.refine(self.rng.integers(len(self.rings)), max(1, trials // 2))
        for _ in range(2):
            for idx in self.rng.permutation(len(self.rings)):
                self.refine(idx, trials)

    def write(self, path):
        doc = ET.Element(
            "svg",
            xmlns="http://www.w3.org/2000/svg",
            attrib={
                "width": f"{self.width:g}mm",
                "height": f"{self.height:.4f}mm",
                "viewBox": f"0 0 {self.width:g} {self.height:.4f}",
                "style": f"background-color:{PAPERS[self.paper]}",
                "fill": "none",
            },
        )
        travel = 0
        for g in self.rings:
            ET.SubElement(
                doc,
                "circle",
                cx=f"{g.x:.4f}",
                cy=f"{g.y:.4f}",
                r=f"{g.radius:.4f}",
                stroke=INKS[self.paper][g.ink],
                attrib={
                    "stroke-width": f"{self.tips[g.nib]:g}",
                    "stroke-opacity": f"{self.opacity:g}",
                },
            )
            travel += 2 * math.pi * g.radius
        ET.indent(doc)
        ET.ElementTree(doc).write(path, encoding="utf-8", xml_declaration=True)
        return {
            "marks": len(self.rings),
            "travel_mm": round(travel, 1),
            "width_mm": self.width,
            "height_mm": round(self.height, 2),
            "nibs_mm": self.tips,
            "paper": self.paper,
            "deposit": self.opacity,
            "blank_loss": self.start_loss,
            "loss": self.loss(self.canvas),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("svg", type=Path)
    parser.add_argument(
        "--proof", type=Path, help="also write the modeled ink footprint as a PNG"
    )
    parser.add_argument("--marks", type=int, default=20)
    parser.add_argument("--trials", type=int, default=120)
    parser.add_argument("--width-mm", type=float, default=100)
    parser.add_argument("--tip-mm", type=float, default=10)
    parser.add_argument("--paper", choices=PAPERS, default="dark")
    parser.add_argument("--deposit", type=float, default=0.62)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--open-rings", action="store_true", help="allow larger loops with open centers"
    )
    args = parser.parse_args()
    if args.source.resolve() == args.svg.resolve():
        parser.error("choose a separate output path")
    if args.proof and args.proof.resolve() in (
        args.source.resolve(),
        args.svg.resolve(),
    ):
        parser.error("choose a separate PNG proof path")
    with Image.open(args.source) as image:
        src = ImageOps.exif_transpose(image).convert("RGBA")
        src = Image.alpha_composite(Image.new("RGBA", src.size, "white"), src)
    try:
        study = CircleStudy(
            src,
            args.width_mm,
            args.tip_mm,
            args.paper,
            args.deposit,
            args.seed,
            args.open_rings,
        )
        study.evolve(args.marks, args.trials)
        receipt = study.write(args.svg)
        if args.proof:
            plot_proof(args.svg).save(args.proof, format="PNG")
        print(
            json.dumps(
                {
                    **receipt,
                    "seed": args.seed,
                    "cap": args.marks,
                    "trials": args.trials,
                }
            )
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
