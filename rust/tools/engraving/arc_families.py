"""Seeded local evolution of curved line families, in millimeters."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from engrave import path_length, sample
from scipy.ndimage import gaussian_filter, map_coordinates


class Stamp(NamedTuple):
    cells: np.ndarray
    ink: np.ndarray
    length: float
    paths: list[np.ndarray]


@dataclass(frozen=True)
class Fan:
    """Anchor at the middle of the nominal arc; angular quantities in radians."""

    x: float
    y: float
    angle: float
    radius: float
    sweep: float
    spacing: float
    count: int
    shear: float
    taper: float

    def traces(self, n):
        u = np.linspace(-1, 1, n)
        k = np.arange(self.count)[:, None] - 0.5 * (self.count - 1)
        r = self.radius + k * self.spacing
        dr = k * self.spacing / self.radius
        t = k / max(1, (self.count - 1) * 0.5)
        theta = (
            self.angle
            + dr * self.shear
            + self.sweep * 0.5 * (1 - self.taper * t * t) * u
        )
        x = self.x - self.radius * math.cos(self.angle) + r * np.cos(theta)
        y = self.y - self.radius * math.sin(self.angle) + r * np.sin(theta)
        return x, y


class Study:
    def __init__(self, src, width=180, pen=0.8, cap=64, meters=7, seed=7):
        self.shape = np.array([width, width * src.height / src.width])
        self.pen = pen
        self.margin = min(self.shape) * 0.045
        self.rng = np.random.default_rng(seed)
        self.budget = meters * 1000
        self.scale = min(self.shape)
        self.cap = cap
        self.grid = max(self.shape) / 84
        w, h = np.ceil(self.shape / self.grid).astype(int) + 2
        self.w = w
        y, x = np.indices((h, w))
        self.importance = (
            0.09 + np.exp(-6.5 * ((x / w - 0.5) ** 2 + (y / h - 0.45) ** 2))
        ).ravel()
        # Track deposited line area per cell, including shared cells across fans.
        self.img = np.zeros(w * h)
        self.rings = []
        self.stamps = []
        self.travel = 0.0
        self.history = []
        shape = self.shape - 2 * self.margin
        w, h = np.rint(shape * (400 / shape.max())).astype(int)
        a = np.log(0.06 + sample(src, (w, h), 0.8))
        a += 0.7 * (a - gaussian_filter(a, 9))
        lo, hi = np.percentile(a, [12, 98])
        self.field = np.clip((a - lo) / max(hi - lo, 0.1), 0, 1)
        self.ratio = (np.array([w, h]) - 1) / shape
        a = sample(src, (self.w - 2, len(self.img) // self.w - 2), 0.48)
        a = np.log(0.065 + a)
        a += 0.9 * (a - gaussian_filter(a, 4))
        lo, hi = np.percentile(a, [12, 98])
        a = np.clip((a - lo) / max(hi - lo, 0.1), 0, 1)
        edge = np.hypot(*np.gradient(a))
        self.goal = np.pad(0.26 * a**1.6 + 0.29 * edge, 1).ravel()
        self.prob = self.goal * self.importance
        if self.prob.any():
            self.prob /= self.prob.sum()

    def fresh(self, n):
        rng = self.rng
        y, x = divmod(rng.choice(len(self.prob), p=self.prob), self.w)
        r = self.scale * rng.uniform(0.08, 0.62)
        return Fan(
            (x - 0.5) * self.grid,
            (y - 0.5) * self.grid,
            rng.uniform(0, 2 * math.pi),
            r,
            rng.uniform(0.34, 3.24),
            rng.uniform(2.15, 3.3) * self.pen,
            n,
            rng.uniform(-0.8, 0.8),
            rng.uniform(0.05, 0.6),
        )

    def mutate(self, f):
        rng = self.rng
        factor = rng.choice([0.15, 0.5, 1.0, 2.0])
        d = rng.normal(size=8) * factor * (rng.random(8) < 0.45)
        return Fan(
            f.x + d[0] * self.scale * 0.036,
            f.y + d[1] * self.scale * 0.036,
            f.angle + d[2] * 0.26,
            max(5 * self.pen, min(self.scale * 2, f.radius * math.exp(0.16 * d[3]))),
            max(0.1, min(4.9, f.sweep * math.exp(0.18 * d[4]))),
            max(
                2 * self.pen, min(self.scale * 0.12, f.spacing * math.exp(0.17 * d[5]))
            ),
            f.count,
            max(-1.6, min(1.6, f.shear + d[6] * 0.23)),
            max(-0.25, min(0.85, f.taper + d[7] * 0.22)),
        )

    def generate(self, f, n):
        x, y = f.traces(n)
        X = (x - self.margin) * self.ratio[0]
        Y = (y - self.margin) * self.ratio[1]
        a = map_coordinates(self.field, [Y, X], order=1)
        valid = (
            (a > 0.41 + 0.14 * np.abs(np.linspace(-1, 1, f.count)[:, None]))
            & (X >= 0)
            & (Y >= 0)
            & (X <= self.field.shape[1] - 1)
            & (Y <= self.field.shape[0] - 1)
        )
        # Longest contiguous illuminated run in each annulus
        rows = []
        for k, b in enumerate(valid):
            endpoints = np.flatnonzero(np.diff(np.r_[False, b, False]))
            if not len(endpoints):
                continue
            v = endpoints.reshape(-1, 2)
            i, j = v[(v[:, 1] - v[:, 0]).argmax()]
            if j - i < 3:
                continue
            p = np.column_stack((x[k, i:j], y[k, i:j]))
            if path_length(p) > 6 * self.pen:
                rows.append(p)
        return rows

    def stamp(self, f, limit):
        if f.radius - (f.count - 1) * 0.5 * f.spacing < 3 * self.pen:
            return
        size = (
            (f.radius + (f.count - 1) * 0.5 * f.spacing) * f.sweep * max(1, 1 - f.taper)
        )
        if size > self.scale * 3:
            return
        # Resolve both the fitness grid and the chord error on large sheets.
        steps = max(
            12,
            int(size / self.grid * 2) + 2,
            math.ceil(
                1.25
                * f.sweep
                * math.sqrt((f.radius + f.spacing * f.count) / (0.3 * self.pen))
            )
            + 1,
        )
        rows = self.generate(f, steps)
        if len(rows) < f.count:
            return
        return self.foot([p.round(2) for p in rows], limit)

    def foot(self, rows, limit):
        """Deposit each pen segment bilinearly, conserving length times tip width."""
        seg = []
        mid = []
        for p in rows:
            seg.extend(np.hypot(*np.diff(p, axis=0).T))
            mid.append((p[1:] + p[:-1]) * 0.5)
        seg = np.array(seg)
        length = seg.sum()
        if length > limit:
            return
        x, y = (np.vstack(mid) / self.grid + 0.5).T
        z = seg * self.pen / self.grid**2
        ix = x.astype(int)
        iy = y.astype(int)
        u = x - ix
        v = y - iy
        ids = iy * self.w + ix
        low = ids.min()
        m = np.bincount(
            np.concatenate([ids, ids + 1, ids + self.w, ids + self.w + 1]) - low,
            weights=np.concatenate(
                [z * (1 - u) * (1 - v), z * u * (1 - v), z * (1 - u) * v, z * u * v]
            ),
        )
        j = np.flatnonzero(m)
        return Stamp(low + j, m[j], length, rows)

    def apply(self, s, sign):
        self.img[s.cells] += sign * s.ink
        self.travel += sign * s.length

    def loss(self):
        return float(self.importance @ ((self.goal - self.img) ** 2))

    def refine(self, i, n, trials):
        # Remove the old footprint, then compare mutations against the same residual.
        replacing = i < len(self.rings)
        winner = self.stamps[i] if replacing else None
        best = self.rings[i] if replacing else None
        if replacing:
            self.apply(winner, -1)
        residual = 2 * (self.goal - self.img)

        def gain(s):
            j = s.cells
            return (self.importance[j] * s.ink) @ (residual[j] - s.ink)

        score = gain(winner) if replacing else 0.0
        for _ in range(trials):
            f = (
                self.fresh(n)
                if best is None or self.rng.random() < 0.19
                else self.mutate(best)
            )
            candidate = self.stamp(f, self.budget - self.travel)
            if candidate is not None and (value := gain(candidate)) > score:
                best, winner, score = f, candidate, value
        if winner is not None:
            self.rings[i : i + 1] = [best]
            self.stamps[i : i + 1] = [winner]
            self.apply(winner, 1)

    def run(self, lines, trials=150, passes=4):
        if self.history:
            raise ValueError("create a fresh study for each drawing")
        if not self.prob.any():
            return []
        contours = []
        for p in lines[: self.cap]:
            p = p.round(2)
            p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
            if (
                len(p) > 1
                and 3 * self.pen <= path_length(p) <= self.budget * 0.5 - self.travel
            ):
                contours.append(p)
                self.apply(self.foot([p], self.budget - self.travel), 1)
        remaining = self.cap - len(contours)
        while remaining and self.budget - self.travel > 6 * self.pen:
            i = len(self.rings)
            n = min(remaining, int(self.rng.integers(4, 10)))
            self.refine(i, n, trials * 2)
            if i == len(self.rings):
                for small in range(min(n - 1, 4), 0, -1):
                    self.refine(i, small, trials)
                    if i < len(self.rings):
                        break
                if i == len(self.rings):
                    break
            remaining -= self.rings[-1].count
        self.history.append(self.loss())
        for _ in range(passes):
            for i in self.rng.permutation(len(self.rings)):
                self.refine(i, self.rings[i].count, trials)
            self.history.append(self.loss())
        return contours + [p for s in self.stamps for p in s.paths]
