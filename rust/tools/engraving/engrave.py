"""Make an Orbit or Relief pen engraving from a photo and an optional Lisa composite."""

import argparse
import json
import math
import shutil
import subprocess
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET

import numpy as np
from contourpy import contour_generator
from PIL import Image, ImageFilter, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from skimage.measure import approximate_polygon


ANALYSIS_SIDE = 720
# Stock, midtone pen, key pen. Display swatches for unmeasured materials.
PALETTES = {
    "black": ("#0a0c0e", "#979995", "#f7f2e4"),
    "white": ("#faf6ec", "#757574", "#191a1d"),
}


@dataclass(frozen=True)
class Layer:
    name: str
    ink: str
    paths: list[np.ndarray]


def lightness(path):
    with Image.open(path) as original:
        rgba = ImageOps.exif_transpose(original).convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")


def sample(img, size, radius):
    img = img.convert("L").resize(size, Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(img, dtype=float) / 255


def ink_field(source, composition, size, paper):
    src = sample(source, size, 1.2)
    base = sample(composition if composition is not None else source, size, 1.8)
    if paper == "auto":
        paper = "black" if np.median(base) < 0.5 else "white"
    if paper == "white":
        src, base = 1 - src, 1 - base
    # Keep the evolved masses, with a limited contribution from the source's local edges.
    detail = src - gaussian_filter(src, 7, mode="nearest")
    tone = np.clip(0.66 * base + 0.34 * src + 0.50 * detail, 0, 1)
    low, high = np.percentile(tone, (2, 98))
    black_point = min(low, 0.12)
    tone = np.clip((tone - black_point) / max(high - black_point, 0.78), 0, 1)
    return gaussian_filter(tone ** 0.85, 1.8, mode="nearest"), paper


def visible_segments(points, strength, threshold):
    """Cut a path at interpolated shadow crossings. Preserve its wraparound segment."""
    keep = strength > threshold
    if keep.all():
        return [points]
    if not keep.any():
        return []
    if keep[0] and np.array_equal(points[0], points[-1]):
        cut = np.flatnonzero(~keep)[0]
        points = np.concatenate((points[cut:-1], points[:cut + 1]))
        strength = np.r_[strength[cut:-1], strength[:cut + 1]]
        keep = strength > threshold
    changes = np.flatnonzero(keep[1:] != keep[:-1])
    frac = (threshold - strength[changes]) / (strength[changes + 1] - strength[changes])
    crossings = points[changes] + frac[:, None] * (points[changes + 1] - points[changes])
    breaks = np.r_[-1, changes, len(keep) - 1]
    runs = []
    first = 0 if keep[0] else 1
    for i in range(first, len(breaks) - 1, 2):
        left, right = breaks[i:i + 2]
        entry = crossings[i - 1:i] if i else points[:0]
        runs.append(np.concatenate((entry, points[left + 1:right + 1], crossings[i:i + 1])))
    return runs


def wave_origins(tone):
    """Spread wave origins over distinct broad highlights, scaled to the whole image."""
    y, x = np.indices(tone.shape)
    h, w = tone.shape
    border = np.minimum.reduce((x + 1, y + 1, w - x, h - y))
    peaks = gaussian_filter(tone, 20, mode="nearest") * np.minimum(1, border / (0.1 * min(h, w)))
    seeds = []
    for _ in range(4):
        if peaks.max() <= 0:
            break
        cy, cx = np.unravel_index(peaks.argmax(), peaks.shape)
        seeds.append((cy, cx))
        peaks *= np.minimum(1, (np.hypot(x - cx, y - cy) / (0.32 * ANALYSIS_SIDE)) ** 3)
    return seeds


def travel_time(cost, seeds, step_mm):
    """Integrate local ink demand per mm along shortest paths in 32 directions."""
    h, w = cost.shape
    ids = np.arange(h * w, dtype=np.int32).reshape(h, w)
    starts, ends, weights = [], [], []
    for dy in range(min(4, h)):
        for dx in range(-min(3, w - 1), min(3, w - 1) + 1):
            if math.gcd(dy, abs(dx)) != 1 or (dy == 0 and dx <= 0):
                continue
            x0, x1 = max(0, -dx), min(w, w - dx)
            a = np.s_[:h - dy, x0:x1]
            b = np.s_[dy:, x0 + dx:x1 + dx]
            # Integrate along long links so they cannot jump over a narrow highlight.
            steps = max(dy, abs(dx))
            total = 0.5 * (cost[a] + cost[b])
            for k in range(1, steps):
                sy, sx = round(k * dy / steps), round(k * dx / steps)
                total += cost[sy:h - dy + sy, x0 + sx:x1 + sx]
            distance = math.hypot(dx * step_mm[0], dy * step_mm[1])
            weights.append((total * (distance / steps)).ravel())
            starts.append(ids[a].ravel())
            ends.append(ids[b].ravel())
    graph = csr_array((np.concatenate(weights), (np.concatenate(starts), np.concatenate(ends))),
                      shape=(w * h, w * h))
    return dijkstra(graph, directed=False, indices=[ids[y, x] for y, x in seeds],
                    min_only=True).reshape(h, w)


def path_length(points):
    return np.hypot(*np.diff(points, axis=0).T).sum()


def orbit(tone, step_mm, margin, pen, pens):
    midtone, key = [], []
    if tone.max() <= 0.052:
        return midtone, key
    cost = np.maximum(0.001, 0.85 * tone) / pen
    phase = gaussian_filter(travel_time(cost, wave_origins(tone), step_mm), 2.1, mode="nearest")
    curves = contour_generator(z=phase)
    for level in np.arange(0.55, phase.max(), 1):
        for points in curves.lines(level):
            strength = map_coordinates(tone, points.T[::-1], order=1, mode="nearest")
            for part in visible_segments(points, strength, 0.052):
                run = margin + part * step_mm
                lengths = np.hypot(*np.diff(run, axis=0).T)
                if lengths.sum() < 12 * pen:
                    continue
                samples = map_coordinates(tone, part.T[::-1], order=1, mode="nearest")
                mean = np.average((samples[1:] + samples[:-1]) / 2, weights=lengths)
                layer = midtone if pens == 2 and mean < 0.40 else key
                layer.append(approximate_polygon(run, 0.10 * pen))
    # A few long tonal boundaries keep silhouettes visible through open shadows.
    edges = contour_generator(z=tone)
    for level in (0.17, 0.40, 0.67):
        for points in edges.lines(level):
            run = margin + points * step_mm
            if path_length(run) >= 20 * pen:
                key.append(approximate_polygon(run, 0.10 * pen))
    return midtone, key


def relief(tone, step_mm, margin, pen, pens):
    midtone, key = [], []
    bands = ((0.09, 3.9), (0.285, 3.2), (0.515, 3.25), (0.765, 3.3))
    for i, (threshold, pitch_in_pens) in enumerate(bands):
        inside = tone >= threshold
        if not inside.any():
            continue
        if inside.all():
            y, x = np.indices(tone.shape)
            angle = i * 0.54 + 0.45
            dist = np.cos(angle) * x * step_mm[0] + np.sin(angle) * y * step_mm[1]
            dist -= dist.min()
        else:
            # Signed distance keeps the first inset smooth on both sides of a boundary.
            dist = distance_transform_edt(inside, sampling=step_mm[::-1])
            dist -= distance_transform_edt(~inside, sampling=step_mm[::-1])
            dist = gaussian_filter(dist, 2.6, mode="nearest")
        pitch = pen * pitch_in_pens
        if pens == 1 and i < 2:
            pitch /= 0.60
        layer = midtone if pens == 2 and i < 2 else key
        curves = contour_generator(z=dist)
        for level in np.arange(0.42 * pitch, dist.max(), pitch):
            for points in curves.lines(level):
                run = margin + points * step_mm
                if path_length(run) >= 14 * pen:
                    layer.append(approximate_polygon(run, 0.10 * pen))
    return midtone, key


def engraving(source, composition=None, *, width_mm=610.0, pen_mm=0.8, paper="auto",
              pens=2, style="orbit"):
    if not all(math.isfinite(v) and v > 0 for v in (width_mm, pen_mm)):
        raise ValueError("paper width and pen width must be finite and positive")
    if paper not in ("auto", *PALETTES) or pens not in (1, 2) or style not in ("orbit", "relief"):
        raise ValueError("invalid paper, pen count or engraving style")
    w, h = source.size
    if composition is not None and abs(composition.width * h / (composition.height * w) - 1) > 0.015:
        raise ValueError("composition and source must have the same aspect ratio")
    height = width_mm * h / w
    margin = 0.5 * pen_mm + 0.01  # Includes SVG rounding and the round pen cap.
    if 2 * margin >= min(width_mm, height):
        raise ValueError("pen is wider than the available paper")
    if max(width_mm, height) / pen_mm > 20000:
        raise ValueError("plot exceeds 20000 pen widths on the long side")
    scale = ANALYSIS_SIDE / max(w, h)
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    step_mm = np.array([(width_mm - 2 * margin) / (size[0] - 1),
                        (height - 2 * margin) / (size[1] - 1)])
    tone, paper = ink_field(source, composition, size, paper)
    make_paths = orbit if style == "orbit" else relief
    midtone, key = make_paths(tone, step_mm, margin, pen_mm, pens)
    stock, first, last = PALETTES[paper]
    layers = [Layer("midtone", first, midtone), Layer("key", last, key)] if pens == 2 else [
        Layer("ink", last, key)]
    return height, stock, layers


def write_svg(out, width, height, pen, stock, layers):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", attrib={
        "width": f"{width:.3f}mm", "height": f"{height:.3f}mm",
        "viewBox": f"0 0 {width:.3f} {height:.3f}", "style": f"background-color:{stock}"})
    stats = []
    for layer in layers:
        group = ET.SubElement(svg, "g", id=layer.name, fill="none", stroke=layer.ink, attrib={
            "stroke-width": f"{pen:g}", "stroke-linecap": "round", "stroke-linejoin": "round"})
        length = 0.0
        for path in layer.paths:
            points = path.round(2)
            length += path_length(points)
            closed = np.array_equal(points[0], points[-1])
            vertices = points[:-1] if closed else points
            d = "M" + " ".join(f"{x:.2f},{y:.2f}" for x, y in vertices)
            ET.SubElement(group, "path", d=d + ("Z" if closed else ""))
        stats.append({"pass": layer.name, "paths": len(layer.paths),
                      "pen_down_m": round(length / 1000, 3)})
    svg_tree = ET.ElementTree(svg)
    ET.indent(svg_tree)
    svg_tree.write(out, encoding="utf-8", xml_declaration=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="plot SVG")
    parser.add_argument("--composition", type=Path, help="Lisa best.png with the same crop")
    parser.add_argument("--style", choices=["orbit", "relief"], default="orbit")
    parser.add_argument("--paper", choices=["auto", "black", "white"], default="auto")
    parser.add_argument("--pens", type=int, choices=[1, 2], default=2)
    parser.add_argument("--width-mm", type=float, default=610)
    parser.add_argument("--pen-mm", type=float, default=0.8)
    parser.add_argument("--preview", type=Path, help="PNG proof from the exported SVG (librsvg)")
    args = parser.parse_args()
    outputs = [args.output] + ([args.preview] if args.preview else [])
    inputs = [args.source] + ([args.composition] if args.composition else [])
    if any(p.is_dir() for p in outputs):
        parser.error("SVG and preview outputs must be files")
    if len({p.resolve() for p in outputs}) != len(outputs) or any(
            p.resolve() == q.resolve() for p in outputs for q in inputs):
        parser.error("choose distinct input, SVG and preview paths")
    if args.preview and not shutil.which("rsvg-convert"):
        parser.error("SVG preview requires rsvg-convert (librsvg)")
    try:
        source = lightness(args.source)
        composition = lightness(args.composition) if args.composition else None
        height, stock, layers = engraving(source, composition, width_mm=args.width_mm,
                                          pen_mm=args.pen_mm, paper=args.paper,
                                          pens=args.pens, style=args.style)
        with ExitStack() as files:
            svg = files.enter_context(staged_output(args.output))
            stats = write_svg(svg, args.width_mm, height, args.pen_mm, stock, layers)
            if args.preview:
                proof = files.enter_context(staged_output(args.preview))
                side = "--width" if args.width_mm >= height else "--height"
                subprocess.run(["rsvg-convert", "--background-color", stock, side, "1800",
                                "--output", str(proof), str(svg)], check=True)
                proof.replace(args.preview)
            svg.replace(args.output)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"engrave: {exc}\n")
    print(json.dumps({"style": args.style, "width_mm": args.width_mm,
                      "height_mm": round(height, 3), "pen_mm": args.pen_mm,
                      "paper": stock, "layers": stats}))


@contextmanager
def staged_output(destination):
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
