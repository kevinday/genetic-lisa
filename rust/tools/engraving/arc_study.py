"""Evolve broken circles and sparse contour strokes for a single opaque pen."""

import argparse
import json
import math
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from contourpy import contour_generator
from engrave import (
    PALETTES,
    Layer,
    lightness,
    path_length,
    sample,
    staged_output,
    write_svg,
)
from numpy.linalg import norm
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.sparse import csr_matrix
from skimage.feature import canny
from skimage.measure import approximate_polygon


def fragments(field, rng):
    """Sample contour fragments at roughly equal distances, independent of direction."""
    for sigma in (1.2, 3.2, 6):
        gen = contour_generator(z=gaussian_filter(field, sigma))
        for level in np.arange(-3.2, 2.25, 0.155):
            for p in gen.lines(level):
                if len(p) < 21:
                    continue
                s = np.r_[0, np.cumsum(norm(np.diff(p, axis=0), axis=1))]
                if s[-1] <= 20:
                    continue
                pts = np.column_stack([np.interp(np.arange(s[-1]), s, u) for u in p.T])
                closed = np.array_equal(p[0], p[-1])
                pts = gaussian_filter1d(
                    pts, 2 + sigma * 0.65, axis=0, mode="wrap" if closed else "nearest"
                )
                if closed:
                    pts = np.vstack((pts, pts[0]))
                if len(pts) < 350:
                    yield pts
                for size in (38, 85, 155, 270):
                    if len(pts) > 1.13 * size:
                        for i in range(
                            rng.integers(size // 2), len(pts) - size, size // 2
                        ):
                            yield pts[i : i + size]


def outlines(src, extent, margin, count, rng):
    unit = max(extent) / 560
    w, h = np.rint(extent / unit).astype(int)
    a = np.log(0.035 + sample(src, (w, h), 0.45))
    delta = a - gaussian_filter(a, 19)
    field = gaussian_filter(
        delta / (0.13 + np.sqrt(gaussian_filter(delta**2, 17))) + 0.65 * a, 1.0
    )
    y, x = np.indices(a.shape)
    weight = 0.4 + np.exp(-((x / w - 0.5) ** 2 + (y / h - 0.46) ** 2) * 4)
    target = np.zeros_like(a)
    for sigma in (1.2, 2.4, 5.0):
        mag = np.hypot(*np.gradient(gaussian_filter(field, sigma)))
        edges = canny(
            field, sigma=sigma, low_threshold=0.025 / sigma, high_threshold=0.12 / sigma
        )
        target += (
            gaussian_filter(
                edges * np.minimum(1, mag * sigma / 0.38), sigma * 0.42 + 1.5
            )
            * sigma**0.45
        )
    if not target.any():
        return []
    cols = (w + 3) // 4
    ref = np.bincount(
        (y // 4 * cols + x // 4).ravel(), weights=(target * weight).ravel()
    )
    ref /= ref.max()
    # Sparse footprint per proposal: reward new evidence, discount already drawn cells.
    indices, ptr, values, curves = [], [0], [], []
    for raw in fragments(field, rng):
        p = gaussian_filter1d(raw, min(12, len(raw) * 0.058), axis=0, mode="nearest")
        xx, yy = np.rint(p).astype(int).T
        idx, inv = np.unique(yy // 4 * cols + xx // 4, return_inverse=True)
        vals = np.bincount(inv, weights=norm(np.gradient(p, axis=0), axis=1))
        if vals.sum() < 18:
            continue
        indices.extend(idx)
        ptr.append(len(indices))
        values.extend(vals)
        curves.append(p)
        if len(curves) >= 30000:
            break
    if not curves:
        return []
    bank = csr_matrix((values, indices, ptr), shape=(len(curves), len(ref)))
    cost = 0.14 * bank.sum(axis=1).A1 + 1.8
    used = np.zeros_like(ref)
    chosen = []
    for _ in range(count):
        score = bank @ (ref * np.exp(-used * 0.54)) - cost
        score[chosen] = -np.inf
        i = score.argmax()
        if score[i] <= 0:
            break
        used += bank[i].toarray()[0]
        chosen.append(i)
    return [curves[i] * unit + margin for i in chosen]


def intervals(mask):
    """Split a circular mask at a real gap; keep a closed circle as one stroke."""
    if mask.all():
        yield np.arange(len(mask) + 1) % len(mask)
        return
    cut = np.argmin(mask)
    shifted = np.roll(mask, -cut)
    for i, j in np.flatnonzero(np.diff(np.r_[False, shifted, False])).reshape(-1, 2):
        yield (np.arange(i, j) + cut) % len(mask)


def arc_bank(src, extent, margin, center, spacing, rng):
    w, h = np.rint(extent * (850 / max(extent))).astype(int)
    a = np.log(0.06 + sample(src, (w, h), 1.25))
    a += 0.95 * (a - gaussian_filter(a, 18))
    lo, hi = np.percentile(a, [15, 98.2])
    a = np.clip((a - lo) / max(hi - lo, 0.12), 0, 1)
    origin = extent * center
    reach = norm(np.maximum(origin, extent - origin))
    # Multiple endpoint choices per ring. Keep the same physical radius across mutations.
    for ring, r in enumerate(np.arange(spacing, reach, spacing)):
        theta = np.linspace(
            0,
            2 * np.pi,
            max(16, math.ceil(2 * np.pi * r / (spacing * 0.18))),
            endpoint=False,
        )
        p = origin + r * np.column_stack([np.sin(theta), np.cos(theta)])
        inside = ((p >= 0) & (p <= extent)).all(axis=1)
        if not inside.any():
            continue
        x, y = (p / extent * [w - 1, h - 1]).T
        tone = gaussian_filter1d(
            map_coordinates(a, [y, x], order=1), 0.44 / 0.18, mode="wrap"
        )
        threshold = 0.31 + 0.49 * ((ring * 0.618) % 1)
        for t in (threshold, threshold + rng.uniform(-0.11, 0.11), 0.48, 0.69):
            for idx in intervals(inside & (tone > t)):
                if len(idx) < 16:
                    continue
                yield p[idx] + margin, tone[idx], ring, idx


def evolve_arcs(candidates, shape, cell, cap, remaining, rng):
    if not candidates or cap <= 0 or remaining <= 0:
        return [], 0
    cols = math.ceil(shape[0] / cell) + 1
    used = np.zeros(cols * (math.ceil(shape[1] / cell) + 1))
    lengths = np.array([path_length(c[0]) for c in candidates])
    # Diminishing returns for concentrating all strokes on one highlight.
    footprints = []
    owners = {}
    for i, (p, tone, ring, idx) in enumerate(candidates):
        x, y = (p / cell).astype(int).T
        cells, inv = np.unique(y * cols + x, return_inverse=True)
        mass = np.bincount(inv, weights=tone**1.6) / len(tone)
        footprints.append((cells, mass * (lengths[i] / cell) ** 0.27))
        for j in idx:
            owners.setdefault((ring, j), []).append(i)
    conflicts = [set() for _ in candidates]
    for group in owners.values():
        for i in group:
            conflicts[i].update(group)
    blocked = np.zeros(len(candidates), int)
    first = np.cumsum([0] + [len(c) for c, _ in footprints[:-1]])
    cells_all = np.concatenate([c for c, _ in footprints])
    mass_all = np.concatenate([m for _, m in footprints])

    def delta(i, sign):
        nonlocal remaining
        cells, mass = footprints[i]
        change = np.sqrt(1 + used[cells] + sign * mass) - np.sqrt(1 + used[cells])
        used[cells] += sign * mass
        remaining -= sign * lengths[i]
        blocked[list(conflicts[i])] += sign
        return change.sum()

    def gains():
        base = 1 + used[cells_all]
        scores = np.add.reduceat(np.sqrt(base + mass_all) - np.sqrt(base), first)
        scores[(blocked != 0) | (lengths > remaining)] = -np.inf
        return scores

    selected = []
    for _ in range(cap):
        scores = gains()
        i = scores.argmax()
        if scores[i] <= 0:
            break
        selected.append(i)
        delta(i, 1)
    changes = 0
    for j in rng.permutation(len(selected)):
        old = selected[j]
        loss = -delta(old, -1)
        scores = gains()
        best = scores.argmax()
        if scores[best] > loss + 1e-9:
            selected[j] = best
            changes += 1
        delta(selected[j], 1)
    return [candidates[i][0] for i in selected], changes


def route(paths):
    # One ink, so reversing an open stroke does not change layer order.
    pending = list(paths)
    head = np.zeros(2)
    result = []
    while pending:
        ends = np.array([[p[0], p[-1]] for p in pending])
        i, reverse = divmod(int(norm(ends - head, axis=2).argmin()), 2)
        p = pending.pop(i)
        result.append(p[::-1] if reverse else p)
        head = result[-1][-1]
    return result


def validate(src, width, pen, marks, meters, center):
    shape = np.array([width, width * src.height / src.width])
    if not (
        np.isfinite(shape).all()
        and 0.1 <= pen <= min(shape) / 60
        and max(shape) / min(shape) <= 8
        and max(shape) / pen <= 20000
    ):
        raise ValueError("check sheet dimensions, aspect ratio and physical pen width")
    if not (
        1 <= marks <= 500
        and math.isfinite(meters)
        and meters > 0
        and len(center) == 2
        and all(0 <= v <= 1 for v in center)
    ):
        raise ValueError(
            "use 1..500 strokes, positive meters and normalized center coordinates"
        )
    return shape


def draw(src, width=610, pen=0.8, marks=96, meters=24, center=(0.27, 0.56), seed=7):
    shape = validate(src, width, pen, marks, meters, center)
    margin = 0.045 * min(shape)
    extent = shape - 2 * margin
    spacing = max(width / 112, 3.5 * pen)
    rng = np.random.default_rng(seed)
    lines = outlines(src, extent, margin, round(marks * 0.22), rng)
    bank = list(arc_bank(src, extent, margin, center, spacing, rng))
    remaining = meters * 1000
    paths = []
    for p in lines:
        length = path_length(p)
        if length <= remaining * 0.6:
            paths.append(p)
            remaining -= length
    n = len(paths)
    arcs, changes = evolve_arcs(bank, shape, spacing * 4, marks - n, remaining, rng)
    # Enforce the travel limit again on the actual rounded SVG coordinates.
    final = []
    left = meters * 1000
    for p in paths + arcs:
        p = approximate_polygon(p, tolerance=0.08 * pen).round(2)
        p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
        dist = path_length(p)
        if 3 * pen <= dist <= left:
            final.append(p)
            left -= dist
    return shape[1], route(final), changes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("svg", type=Path)
    cli.add_argument("--preview", type=Path)
    cli.add_argument("--width-mm", type=float, default=610)
    cli.add_argument("--pen-mm", type=float, default=0.8)
    cli.add_argument("--marks", type=int, default=96)
    cli.add_argument("--meters", type=float, default=24)
    geometry = cli.add_mutually_exclusive_group()
    geometry.add_argument("--center", type=float, nargs=2, default=(0.27, 0.56))
    geometry.add_argument(
        "--families",
        action="store_true",
        help="evolve independent arc groups instead of one fixed center",
    )
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--paper", choices=PALETTES, default="black")
    args = cli.parse_args()
    files = [args.source, args.svg] + ([args.preview] if args.preview else [])
    if len({p.resolve() for p in files}) != len(files):
        cli.error("choose distinct file paths")
    try:
        src = lightness(args.source)
        if args.paper == "white":
            src = src.point(lambda x: 255 - x)
        params = (src, args.width_mm, args.pen_mm, args.marks, args.meters)
        if args.families:
            from dataclasses import asdict

            from arc_families import Study

            shape = validate(*params, args.center)
            height = shape[1]
            search = Study(*params, args.seed)
            lines = outlines(
                src,
                shape - 2 * search.margin,
                search.margin,
                round(args.marks * 0.22),
                np.random.default_rng(args.seed),
            )
            paths = route(search.run(lines))
            details = {
                "families": [asdict(f) for f in search.rings],
                "loss": search.history,
                "contours": len(paths) - sum(f.count for f in search.rings),
                "seed": args.seed,
            }
        else:
            height, paths, changes = draw(*params, args.center, args.seed)
            details = {"swaps": changes}
        stock, _, ink = PALETTES[args.paper]
        with ExitStack() as stack:
            svg = stack.enter_context(staged_output(args.svg))
            report = write_svg(
                svg,
                args.width_mm,
                height,
                args.pen_mm,
                stock,
                [Layer("ink", ink, paths)],
            )
            if args.preview:
                png = stack.enter_context(staged_output(args.preview))
                subprocess.run(
                    [
                        "rsvg-convert",
                        "-b",
                        stock,
                        "-w" if height <= args.width_mm else "-h",
                        "3200",
                        "-o",
                        str(png),
                        str(svg),
                    ],
                    check=True,
                )
                png.replace(args.preview)
            svg.replace(args.svg)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        cli.exit(1, f"arc_study: {exc}\n")
    print(
        json.dumps(
            dict(
                width_mm=args.width_mm,
                height_mm=round(height, 3),
                pen_mm=args.pen_mm,
                **details,
                **report[0],
            )
        )
    )


if __name__ == "__main__":
    main()
