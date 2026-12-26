"""What is known about the field, before and after some plots have been measured."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class Field:
    """A grid of plots whose trait varies smoothly: Matérn 3/2 process plus measurement noise."""

    rows: int = 20
    cols: int = 20
    spacing: float = 10.0  # m between plot centres
    range_: float = 40.0  # m, distance at which the correlation has dropped to 0.48
    variance: float = 1.0
    noise: float = 0.15  # variance of one measurement of one plot

    @cached_property
    def points(self) -> np.ndarray:
        r, c = np.divmod(np.arange(self.rows * self.cols), self.cols)
        return self.spacing * np.column_stack([c + 0.5, r + 0.5])

    @cached_property
    def covariance(self) -> np.ndarray:
        p = self.points
        d = np.sqrt(((p[None] - p[:, None]) ** 2).sum(-1)) * np.sqrt(3) / self.range_
        return self.variance * (1 + d) * np.exp(-d)

    def after(self, seen) -> np.ndarray:
        """Posterior covariance of the trait in all plots after measuring the plots `seen`."""
        K = self.covariance
        seen = np.asarray(seen, int)
        if seen.size == 0:
            return K
        A = K[np.ix_(seen, seen)] + self.noise * np.eye(seen.size)
        return K - K[:, seen] @ np.linalg.solve(A, K[seen])

    def error(self, seen) -> float:
        """Root of the mean prediction variance over all plots."""
        return float(np.sqrt(np.trace(self.after(seen)) / (self.rows * self.cols)))

    def information(self, seen) -> float:
        """Expected information gain about the whole field, in nats."""
        seen = np.asarray(seen, int)
        if seen.size == 0:
            return 0.0
        K = self.covariance[np.ix_(seen, seen)]
        return float(0.5 * np.linalg.slogdet(np.eye(seen.size) + K / self.noise)[1])

    def draw(self, rng) -> np.ndarray:
        """One random field with this covariance."""
        n = self.rows * self.cols
        L = np.linalg.cholesky(self.covariance + 1e-9 * np.eye(n))
        return L @ np.random.default_rng(rng).normal(size=n)

    def predict(self, seen, values) -> np.ndarray:
        seen = np.asarray(seen, int)
        K = self.covariance
        A = K[np.ix_(seen, seen)] + self.noise * np.eye(seen.size)
        return K[:, seen] @ np.linalg.solve(A, np.asarray(values, float))


def update(S, j, noise):
    """Posterior covariance after one more measurement of plot j (rank one)."""
    c = S[:, j]
    return S - np.outer(c, c) / (c[j] + noise)
