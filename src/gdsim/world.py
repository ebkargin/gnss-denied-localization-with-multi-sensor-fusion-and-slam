from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class World:
    name: str
    segments: np.ndarray
    bounds: tuple
    route: np.ndarray
    start_pose: np.ndarray
    obstacles: list = field(default_factory=list)

    def occupancy_raster(self, res: float, margin: float = 1.0):
        xmin, ymin, xmax, ymax = self.bounds
        origin = np.array([xmin - margin, ymin - margin])
        shape = (int(np.ceil((ymax - ymin + 2 * margin) / res)),
                 int(np.ceil((xmax - xmin + 2 * margin) / res)))
        grid = np.zeros(shape, dtype=bool)
        for x1, y1, x2, y2 in self.segments:
            n = max(2, int(np.hypot(x2 - x1, y2 - y1) / (0.5 * res)) + 1)
            xs = np.linspace(x1, x2, n)
            ys = np.linspace(y1, y2, n)
            ix = ((xs - origin[0]) / res).astype(int)
            iy = ((ys - origin[1]) / res).astype(int)
            grid[iy, ix] = True
        return grid, origin


def _rect(x0, y0, x1, y1):
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


def build_industrial_hall() -> World:
    segs: list[tuple] = []
    rects: list[tuple] = []

    segs += [(0, 0, 60, 0), (60, 0, 60, 18), (60, 22, 60, 40),
             (60, 40, 0, 40), (0, 40, 0, 0)]
    segs += [(60, 18, 100, 18), (60, 22, 100, 22)]
    segs += [(100, 18, 100, 12), (100, 12, 110, 12), (110, 12, 110, 28),
             (110, 28, 100, 28), (100, 28, 100, 22)]

    for x0 in (8.0, 22.0, 36.0):
        for y0 in (7.0, 11.0, 15.0, 23.8, 27.8, 31.8):
            rects.append((x0, y0, x0 + 10.0, y0 + 1.2))
    for x in (6.0, 20.0, 34.0, 48.0):
        rects.append((x - 0.3, 0.7, x + 0.3, 1.3))
        rects.append((x - 0.3, 38.7, x + 0.3, 39.3))
    rects.append((50.0, 26.0, 56.0, 33.0))
    rects.append((50.0, 6.0, 56.0, 9.0))
    rects.append((104.0, 23.0, 106.0, 25.5))
    rects.append((106.5, 14.0, 108.5, 15.5))

    for r in rects:
        segs += _rect(*r)

    route = np.array([
        [3.0, 3.5], [57.5, 3.5], [57.5, 36.5], [3.0, 36.5], [3.0, 3.5],
        [3.0, 9.6], [48.0, 9.6], [48.0, 20.0], [20.0, 20.0], [20.0, 30.4],
        [48.0, 30.4], [48.0, 20.0],
        [98.0, 20.0], [103.0, 20.0], [103.0, 16.5], [103.0, 20.0],
        [60.0, 20.0], [3.0, 20.0], [3.0, 3.5],
    ])
    return World(name="industrial_hall", segments=np.asarray(segs, dtype=float),
                 bounds=(0.0, 0.0, 110.0, 40.0), route=route,
                 start_pose=np.array([3.0, 3.5, 0.0]), obstacles=rects)


WORLDS = {"industrial_hall": build_industrial_hall}


def build_world(name: str) -> World:
    try:
        return WORLDS[name]()
    except KeyError as exc:
        raise ValueError(f"unknown world '{name}', choose from {list(WORLDS)}") from exc


def raycast(segments: np.ndarray, origin, angles: np.ndarray, max_range: float) -> np.ndarray:
    origin = np.asarray(origin, dtype=float)
    p1 = segments[:, :2]
    e = segments[:, 2:] - p1
    el2 = np.maximum((e ** 2).sum(1), 1e-12)
    proj = np.clip(((origin - p1) * e).sum(1) / el2, 0.0, 1.0)
    closest = p1 + proj[:, None] * e
    near = np.hypot(*(closest - origin).T) <= max_range
    p1, e = p1[near], e[near]
    out = np.full(angles.shape, np.inf)
    if len(p1) == 0:
        return out
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    w = p1 - origin
    denom = d[:, 0, None] * e[None, :, 1] - d[:, 1, None] * e[None, :, 0]
    t_num = w[None, :, 0] * e[None, :, 1] - w[None, :, 1] * e[None, :, 0]
    u_num = w[None, :, 0] * d[:, 1, None] - w[None, :, 1] * d[:, 0, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = t_num / denom
        u = u_num / denom
    ok = (np.abs(denom) > 1e-12) & (t > 1e-9) & (u >= 0.0) & (u <= 1.0)
    t = np.where(ok, t, np.inf).min(axis=1)
    t[t > max_range] = np.inf
    return t


def min_clearance(route: np.ndarray, segments: np.ndarray, step: float = 0.1) -> float:
    pts = []
    for a, b in zip(route[:-1], route[1:]):
        n = max(2, int(np.linalg.norm(b - a) / step))
        pts.append(np.linspace(a, b, n))
    pts = np.vstack(pts)
    p1 = segments[:, :2]
    e = segments[:, 2:] - p1
    el2 = np.maximum((e ** 2).sum(1), 1e-12)
    rel = pts[:, None, :] - p1[None]
    proj = np.clip((rel * e[None]).sum(2) / el2[None], 0.0, 1.0)
    diff = rel - proj[..., None] * e[None]
    return float(np.sqrt((diff ** 2).sum(2)).min())
