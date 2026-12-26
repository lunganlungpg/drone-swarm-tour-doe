"""Four ways to use a battery."""

from dataclasses import dataclass

import numpy as np

from .field import Field, update
from .flight import Drone, Wind, leg_energy, length, shorten


@dataclass(frozen=True)
class Plan:
    """`tours` lists the plots of each drone in flying order, without the start point."""

    tours: tuple[tuple[int, ...], ...]
    energy: tuple[float, ...]  # Wh of each drone
    error: float  # root mean prediction variance
    information: float  # nats

    @property
    def plots(self) -> list[int]:
        return [p for t in self.tours for p in t]


class Problem:
    """A field, drones with one battery each, wind, and the point where they start and land."""

    def __init__(
        self,
        field: Field | None = None,
        battery: float = 20.0,
        drones: int = 1,
        drone: Drone | None = None,
        wind: Wind | None = None,
        start=(0.0, 0.0),
    ):
        self.field, self.drone, self.wind = field or Field(), drone or Drone(), wind or Wind()
        self.battery, self.drones = float(battery), drones
        self.points = np.vstack([np.asarray(start, float), self.field.points])
        self.C = leg_energy(self.points, self.drone, self.wind)  # index 0 is the start
        self.stop = self.drone.hover * self.drone.power_hover / 3600  # Wh per measured plot

    def energy(self, tour) -> float:
        """Wh of one drone. `tour`: plot numbers without the start."""
        if not len(tour):
            return 0.0
        return length([0, *(p + 1 for p in tour)], self.C) + self.stop * len(tour)

    def minutes(self, tour) -> float:
        """Time in the air of one drone."""
        air = (self.energy(tour) - self.stop * len(tour)) * 60 / self.drone.power_flight
        return air + self.drone.hover * len(tour) / 60

    def plan(self, tours) -> Plan:
        tours = tuple(tuple(int(p) for p in t) for t in tours)
        seen = [p for t in tours for p in t]
        return Plan(
            tours,
            tuple(self.energy(t) for t in tours),
            self.field.error(seen),
            self.field.information(seen),
        )

    def fits(self, tours) -> bool:
        return all(self.energy(t) <= self.battery + 1e-9 for t in tours)

    def _shorten(self, tour):
        return [i - 1 for i in shorten([0, *(p + 1 for p in tour)], self.C)[1:]]


def fill(p: Problem, tours=None, power: float = 1.0) -> list[list[int]]:
    """Greedy: always add the plot with the largest gain per extra energy, at the best place.

    `power` = 0 ignores the energy (but not the battery).
    """
    tours = [list(t) for t in (tours or [[] for _ in range(p.drones)])]
    S = p.field.after([x for t in tours for x in t])
    left = [p.battery - p.energy(t) for t in tours]
    n = len(p.points) - 1
    while True:
        gain = (S**2).sum(0) / (np.diag(S) + p.field.noise)
        gain[[x for t in tours for x in t]] = -np.inf
        options = []
        for k, t in enumerate(tours):
            a = np.array([0, *(x + 1 for x in t)])
            b = np.roll(a, -1)
            extra = p.C[a, 1:] + p.C[b, 1:] - p.C[a, b][:, None]
            place = np.argmin(extra, axis=0)
            cost = extra[place, np.arange(n)] + p.stop
            value = np.where(cost <= left[k] + 1e-9, gain / cost**power, -np.inf)
            j = int(np.argmax(value))
            options.append((value[j], k, j, int(place[j])))
        value, k, j, place = max(options)
        if value == -np.inf:
            shorter = [p._shorten(t) for t in tours]
            if sum(map(p.energy, shorter)) < sum(map(p.energy, tours)) - 1e-6:
                tours = shorter
                left = [p.battery - p.energy(t) for t in tours]
                continue
            return tours
        tours[k].insert(place, j)
        if len(tours[k]) % 5 == 0:
            tours[k] = p._shorten(tours[k])
        left[k] = p.battery - p.energy(tours[k])
        S = update(S, j, p.field.noise)


def together(p: Problem, rounds: int = 60, rng=None) -> Plan:
    """Choose plots and flight together: greedy filling, then tear out a part and refill."""
    rng = np.random.default_rng(rng)
    starts = [fill(p, power=a) for a in (0.7, 1.0, 1.4)]
    best = min((p.plan(t) for t in starts), key=lambda q: q.error)
    for _ in range(rounds):
        tours = [list(t) for t in best.tours]
        k = int(rng.integers(len(tours)))
        if not tours[k]:
            continue
        if rng.random() < 0.5:  # a piece of the flight
            m = int(rng.integers(1, max(2, len(tours[k]) // 3 + 1)))
            i = int(rng.integers(len(tours[k])))
            drop = {tours[k][(i + q) % len(tours[k])] for q in range(m)}
        else:  # a part of the field
            seen = [x for t in tours for x in t]
            centre = p.points[1 + seen[int(rng.integers(len(seen)))]]
            d = np.hypot(*(p.points[1:][seen] - centre).T)
            drop = set(np.array(seen)[d < rng.uniform(1, 5) * p.field.spacing].tolist())
        rest = [p._shorten([x for x in t if x not in drop]) for t in tours]
        new = p.plan(fill(p, rest, power=float(rng.uniform(0.5, 1.6))))
        if new.error < best.error - 1e-9:
            best = new
    return best


def _split(p: Problem, plots) -> list[list[int]]:
    """Give the plots to the drones by angle around the start, then shorten every tour."""
    if p.drones == 1:
        return [p._shorten(plots)]
    v = p.points[1:][plots] - p.points[0]
    order = np.argsort(np.arctan2(v[:, 1], v[:, 0]), kind="stable")
    parts = np.array_split(np.asarray(plots)[order], p.drones)
    return [p._shorten(list(map(int, x))) if len(x) else [] for x in parts]


def choose_then_fly(p: Problem) -> Plan:
    """The usual two steps: the most informative plots first, the shortest flight afterwards.

    It takes the longest list of best plots that the batteries can serve.
    """
    S, plots, best = p.field.covariance, [], [[] for _ in range(p.drones)]
    misses = 0
    while len(plots) < len(S) and misses < 6:
        gain = (S**2).sum(0) / (np.diag(S) + p.field.noise)
        gain[plots] = -np.inf
        plots.append(int(np.argmax(gain)))
        S = update(S, plots[-1], p.field.noise)
        tours = _split(p, plots)
        if p.fits(tours):
            best, misses = tours, 0
        else:
            misses += 1
    return p.plan(best)


def lawnmower(p: Problem) -> Plan:
    """Up and down in parallel lines, with the best spacing of lines and stops that fits."""
    R, C = p.field.rows, p.field.cols
    best = None
    for dr in range(1, R + 1):
        for dc in range(1, C + 1):
            rows = np.arange((R - 1) % dr // 2, R, dr)
            cols = np.arange((C - 1) % dc // 2, C, dc)
            for flip in (False, True):
                a, b = (cols, rows) if flip else (rows, cols)
                parts = np.array_split(a, p.drones)
                tours = []
                for part in parts:
                    t = []
                    for i, x in enumerate(part):
                        for y in b if i % 2 == 0 else b[::-1]:
                            t.append(int(y * C + x) if flip else int(x * C + y))
                    tours.append(t)
                if p.fits(tours):
                    q = p.plan(tours)
                    if best is None or q.error < best.error:
                        best = q
    return best or p.plan([[] for _ in range(p.drones)])


def random_plots(p: Problem, rng=None) -> Plan:
    """As many randomly chosen plots as the batteries can serve, on short tours."""
    order = np.random.default_rng(rng).permutation(p.field.rows * p.field.cols).tolist()
    lo, hi = 0, len(order)
    while lo < hi:
        m = (lo + hi + 1) // 2
        lo, hi = (m, hi) if p.fits(_split(p, order[:m])) else (lo, m - 1)
    return p.plan(_split(p, order[:lo]) if lo else [[] for _ in range(p.drones)])


def exact(p: Problem) -> Plan:
    """The true optimum for one drone and at most 16 plots, by dynamic programming."""
    from .flight import cheapest_by_subset

    n = len(p.points) - 1
    if p.drones != 1:
        raise ValueError("one drone only")
    cost = cheapest_by_subset(p.C)
    size = np.array([bin(s).count("1") for s in range(1 << n)])
    ok = np.flatnonzero(cost + p.stop * size <= p.battery + 1e-9)
    best = (np.inf, 0)
    for s in ok:
        # more plots never hurt, so a set with an affordable superset can be skipped
        grow = [s | (1 << i) for i in range(n) if not s >> i & 1]
        if any(cost[g] + p.stop * (size[s] + 1) <= p.battery + 1e-9 for g in grow):
            continue
        seen = np.flatnonzero((s >> np.arange(n)) & 1)
        best = min(best, (p.field.error(seen), int(s)))
    seen = np.flatnonzero((best[1] >> np.arange(n)) & 1)
    return p.plan([p._shorten(seen.tolist())])
