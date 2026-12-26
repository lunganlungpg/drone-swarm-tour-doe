"""Energy of a flight with wind, and short tours."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Drone:
    """A multicopter that flies at constant airspeed and hovers over each plot it measures."""

    speed: float = 8.0  # airspeed, m/s
    hover: float = 6.0  # seconds per measured plot, with braking and accelerating
    power_flight: float = 180.0  # W
    power_hover: float = 200.0  # W


@dataclass(frozen=True)
class Wind:
    speed: float = 0.0  # m/s
    towards: float = 0.0  # direction in degrees, 0 = +x, 90 = +y

    @property
    def vector(self) -> np.ndarray:
        a = np.deg2rad(self.towards)
        return self.speed * np.array([np.cos(a), np.sin(a)])


def leg_time(step, drone: Drone, wind: Wind = Wind()) -> np.ndarray:
    """True seconds for straight legs `step` (dx, dy): slow against the wind, fast with it."""
    step = np.asarray(step, float)
    if wind.speed >= drone.speed:
        raise ValueError("the wind is faster than the drone")
    d = np.hypot(step[..., 0], step[..., 1])
    u = step / np.maximum(d, 1e-12)[..., None]
    along = u @ wind.vector
    across2 = wind.speed**2 - along**2
    return d / (along + np.sqrt(drone.speed**2 - across2))


def tour_time(step, drone: Drone, wind: Wind = Wind()) -> np.ndarray:
    """Seconds of a leg as part of a closed tour. Symmetric: the direction does not matter.

    On a closed tour the head and tail wind along the legs cancel exactly. What remains is
    d sqrt(v^2 - across^2) / (v^2 - w^2). See docs/methods.md.
    """
    step = np.asarray(step, float)
    if wind.speed >= drone.speed:
        raise ValueError("the wind is faster than the drone")
    d2 = (step**2).sum(-1)
    along = step @ wind.vector
    across2 = np.maximum(d2 * wind.speed**2 - along**2, 0)
    return np.sqrt(np.maximum(d2 * drone.speed**2 - across2, 0)) / (drone.speed**2 - wind.speed**2)


def leg_energy(points, drone: Drone, wind: Wind = Wind()) -> np.ndarray:
    """Matrix of energies between points in Wh, valid for closed tours."""
    p = np.asarray(points, float)
    return tour_time(p[None] - p[:, None], drone, wind) * drone.power_flight / 3600


def length(tour, C) -> float:
    t = np.asarray(tour)
    return float(C[t, np.roll(t, -1)].sum())


def shorten(tour, C) -> list[int]:
    """2-opt and moves of one to three neighbouring stops until nothing helps. Start stays first."""
    t = np.asarray(tour)
    n = t.size
    if n < 4:
        return [int(x) for x in t]
    better = True
    while better:
        better = False
        # 2-opt: replace the legs (i, i+1) and (j, j+1)
        a, b = t, np.roll(t, -1)
        old = C[a, b]
        gain = old[:, None] + old[None] - C[a[:, None], a[None]] - C[b[:, None], b[None]]
        gain[np.tril_indices(n, 1)] = 0
        gain[0, n - 1] = 0
        i, j = np.unravel_index(np.argmax(gain), gain.shape)
        if gain[i, j] > 1e-9:
            t = np.concatenate([t[: i + 1], t[i + 1 : j + 1][::-1], t[j + 1 :]])
            better = True
            continue
        for size in (1, 2, 3):
            if n <= size + 2:
                break
            best = (1e-9, None)
            for s in range(1, n - size + 1):
                part = t[s : s + size]
                rest = np.concatenate([t[:s], t[s + size :]])
                before, after = rest[s - 1], rest[s % rest.size]
                saved = C[before, part[0]] + C[part[-1], after] - C[before, after]
                nxt = np.roll(rest, -1)
                for piece in (part, part[::-1]):
                    extra = C[rest, piece[0]] + C[piece[-1], nxt] - C[rest, nxt]
                    k = int(np.argmin(extra))
                    if saved - extra[k] > best[0]:
                        new = np.concatenate([rest[: k + 1], piece, rest[k + 1 :]])
                        best = (saved - extra[k], new)
            if best[1] is not None:
                t = best[1]
                better = True
                break
    k = int(np.flatnonzero(t == tour[0])[0])
    return [int(x) for x in np.roll(t, -k)]


def cheapest_by_subset(C) -> np.ndarray:
    """Length of the shortest closed tour from point 0 through every subset of the other points.

    Held and Karp's dynamic programme. Entry s: bit i set means that point i + 1 is visited.
    """
    n = len(C) - 1
    if n > 16:
        raise ValueError("at most 16 points besides the start")
    best = np.full((1 << n, n), np.inf)
    for i in range(n):
        best[1 << i, i] = C[0, i + 1]
    D = C[1:, 1:]
    members = [np.flatnonzero((s >> np.arange(n)) & 1) for s in range(1 << n)]
    for s in range(1, 1 << n):
        m = members[s]
        if m.size > 1:
            for i in m:
                r = m[m != i]
                best[s, i] = np.min(best[s ^ (1 << i), r] + D[r, i])
    out = np.min(best + C[1:, 0], axis=1)
    out[0] = 0
    return out
