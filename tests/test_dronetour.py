from itertools import permutations

import numpy as np
import pytest

import dronetour as D

rng = np.random.default_rng(0)


def test_ground_speed_solves_the_wind_triangle():
    drone, wind = D.Drone(speed=9), D.Wind(4, 70)
    step = rng.normal(size=(50, 2)) * 100
    t = D.leg_time(step, drone, wind)
    through_the_air = step / t[:, None] - wind.vector
    np.testing.assert_allclose(np.hypot(*through_the_air.T), 9)


def test_wind_cancels_on_closed_tours():
    """Both directions take the same time, and the symmetric legs give exactly this time."""
    drone = D.Drone()
    for _ in range(20):
        wind = D.Wind(rng.uniform(0, 7), rng.uniform(0, 360))
        p = rng.uniform(0, 300, (7, 2))
        steps = np.roll(p, -1, 0) - p
        there, back = D.leg_time(steps, drone, wind).sum(), D.leg_time(-steps, drone, wind).sum()
        assert there == pytest.approx(back)
        assert there == pytest.approx(D.tour_time(steps, drone, wind).sum())
        assert there >= np.hypot(*steps.T).sum() / drone.speed - 1e-9  # wind never helps


def test_too_much_wind():
    with pytest.raises(ValueError):
        D.tour_time([1.0, 0.0], D.Drone(speed=5), D.Wind(5))


def test_shortest_tours():
    """Held and Karp against all permutations; the heuristic against Held and Karp."""
    for _ in range(5):
        C = D.leg_energy(rng.uniform(0, 100, (7, 2)), D.Drone(), D.Wind(3, 20))
        brute = min(D.length([0, *q], C) for q in permutations(range(1, 7)))
        assert D.cheapest_by_subset(C)[-1] == pytest.approx(brute)
    gaps = []
    for _ in range(20):
        C = D.leg_energy(rng.uniform(0, 100, (12, 2)), D.Drone())
        t = D.shorten([0, *rng.permutation(np.arange(1, 12)).tolist()], C)
        assert sorted(t) == list(range(12)) and t[0] == 0
        gaps.append(D.length(t, C) / D.cheapest_by_subset(C)[-1] - 1)
    assert min(gaps) > -1e-9 and np.mean(gaps) < 0.03


def test_posterior_and_information():
    f = D.Field(4, 5, range_=25)
    seen = [3, 11, 7]
    S = f.covariance
    info = 0.0
    for j in seen:
        info += 0.5 * np.log1p(S[j, j] / f.noise)
        S = D.update(S, j, f.noise)
    np.testing.assert_allclose(S, f.after(seen), atol=1e-12)
    assert f.information(seen) == pytest.approx(info)  # chain rule
    n = 20
    both = 0.5 * np.linalg.slogdet(f.covariance + 1e-10 * np.eye(n))[1]
    both -= 0.5 * np.linalg.slogdet(f.after(seen) + 1e-10 * np.eye(n))[1]
    assert both == pytest.approx(info, rel=1e-3)  # information about the field = entropy drop


def test_information_has_diminishing_returns():
    f = D.Field(5, 5)
    for _ in range(50):
        big = rng.permutation(25)[:8].tolist()
        small, j = big[:3], int(rng.choice([x for x in range(25) if x not in big]))
        gain = lambda s, j=j: f.information([*s, j]) - f.information(s)  # noqa: E731
        assert gain(small) >= gain(big) - 1e-12


def test_predicted_error_is_the_real_error():
    f = D.Field(8, 8)
    seen = rng.permutation(64)[:12].tolist()
    out = []
    for s in range(400):
        z = f.draw(s)
        y = z[seen] + np.random.default_rng(s + 1000).normal(0, np.sqrt(f.noise), 12)
        out.append(np.mean((f.predict(seen, y) - z) ** 2))
    assert np.sqrt(np.mean(out)) == pytest.approx(f.error(seen), rel=0.04)


@pytest.mark.parametrize("drones", [1, 2])
def test_plans_respect_the_batteries(drones):
    p = D.Problem(D.Field(10, 10), battery=5, drones=drones, wind=D.Wind(4, 45))
    plans = [D.together(p, 10, 1), D.choose_then_fly(p), D.lawnmower(p), D.random_plots(p, 1)]
    for q in plans:
        assert len(q.tours) == drones and max(q.energy) <= 5 + 1e-9
        assert len(set(q.plots)) == len(q.plots) > 0
        assert q.error == pytest.approx(p.field.error(q.plots))
    assert plans[0].error <= min(q.error for q in plans[1:]) * 1.01


def test_close_to_the_true_optimum():
    gaps = []
    for s in range(6):
        r = np.random.default_rng(s)
        f = D.Field(3, 4, range_=r.uniform(15, 60))
        p = D.Problem(f, battery=r.uniform(1.0, 2.2), wind=D.Wind(r.uniform(0, 5), 30))
        best = D.exact(p)
        gaps.append(D.together(p, 40, 1).error / best.error - 1)
    assert min(gaps) > -1e-9 and max(gaps) < 0.02


def test_empty_battery():
    p = D.Problem(D.Field(4, 4), battery=0.1)
    q = D.together(p, 3)
    assert q.plots == [] and q.information == 0 and q.error == pytest.approx(1)
