"""Rebuild results/ and assets/: python examples/run.py [--quick]"""

import sys
from concurrent.futures import ProcessPoolExecutor

import figstyle as fs
import matplotlib.pyplot as plt
import numpy as np

import dronetour as D

QUICK = "--quick" in sys.argv
ROUNDS = 8 if QUICK else 200
SIDE = 10 if QUICK else 20

WAYS = {
    "together": lambda p: D.together(p, ROUNDS, 1),
    "choose, then fly": D.choose_then_fly,
    "lawnmower": D.lawnmower,
    "random plots": None,
}


def result(p):
    out = {}
    for name, go in WAYS.items():
        if go is None:
            q = [D.random_plots(p, s) for s in range(3 if QUICK else 30)]
            out[name] = [
                float(np.mean([getattr(x, a) for x in q])) for a in ("error", "information")
            ]
            out[name] += [float(np.mean([len(x.plots) for x in q]))]
        else:
            q = go(p)
            out[name] = [q.error, q.information, len(q.plots)]
    return out


def one(job):
    key, battery, drones, wind, hover = job
    p = D.Problem(D.Field(SIDE, SIDE), battery, drones, D.Drone(hover=hover), D.Wind(wind, 30))
    return key, result(p)


def rows_for(jobs, names):
    with ProcessPoolExecutor(2) as pool:
        out = []
        for key, r in pool.map(one, jobs):
            for way, (error, info, plots) in r.items():
                lead = dict(zip(names, key))
                out.append(
                    {
                        **lead,
                        "way": way,
                        "error": error,
                        "information": info,
                        "plots": plots,
                        "more_error_than_together": error / r["together"][0] - 1,
                    }
                )
    return out


def batteries():
    b = (5, 10) if QUICK else (5, 7.5, 10, 15, 20, 30, 40)
    jobs = [((x, w), x, 1, w, 6.0) for w in (0, 5) for x in b]
    rows = rows_for(jobs, ("battery_wh", "wind"))
    fs.table("battery", rows, 3)
    return rows


def saving(rows):
    """Battery with which planning together reaches the error of the other ways."""
    out = []
    for wind in (0, 5):
        own = sorted(
            (r["error"], r["battery_wh"])
            for r in rows
            if r["wind"] == wind and r["way"] == "together"
        )
        for r in rows:
            if (
                r["wind"] == wind
                and r["way"] in ("choose, then fly", "lawnmower")
                and r["battery_wh"] > own[-1][1]
            ):
                need = float(np.interp(r["error"], *zip(*own)))
                out.append(
                    {
                        "wind": wind,
                        "way": r["way"],
                        "battery_wh": r["battery_wh"],
                        "enough_wh": need,
                        "saved": 1 - need / r["battery_wh"],
                    }
                )
    fs.table("saving", out, 3)


def hovering():
    jobs = [((h,), 10, 1, 3, h) for h in (0.5, 2.0, 6.0, 20.0)]
    fs.table("hover", rows_for(jobs, ("hover_seconds",)), 3)


def swarm():
    rows = []
    for drones, battery in ((1, 20), (2, 10), (1, 40), (2, 20)):
        p = D.Problem(D.Field(SIDE, SIDE), battery, drones, wind=D.Wind(3, 30))
        q = D.together(p, ROUNDS, 1)
        rows.append(
            {
                "drones": drones,
                "battery_each_wh": battery,
                "plots": len(q.plots),
                "error": q.error,
                "minutes_until_done": max(p.minutes(t) for t in q.tours),
            }
        )
    fs.table("swarm", rows, 3)


def optimum():
    gaps = {"together": [], "choose, then fly": [], "lawnmower": []}
    for s in range(3 if QUICK else 40):
        r = np.random.default_rng(s)
        p = D.Problem(
            D.Field(3, 4, range_=r.uniform(15, 60)),
            r.uniform(0.9, 2.4),
            wind=D.Wind(r.uniform(0, 6), r.uniform(0, 360)),
        )
        best = D.exact(p).error
        for name in gaps:
            gaps[name].append(WAYS[name](p).error / best - 1)
    rows = [
        {
            "way": k,
            "mean_gap": float(np.mean(v)),
            "worst_gap": float(np.max(v)),
            "optimal": float(np.mean(np.array(v) < 1e-6)),
        }
        for k, v in gaps.items()
    ]
    fs.table("optimum", rows, 3)


def wrong_range():
    """Plan with a correlation range of 40 m, although another one is true."""
    rows = []
    for true in (15, 25, 40, 80):
        real = D.Problem(D.Field(SIDE, SIDE, range_=true), 15)
        guess = D.together(D.Problem(D.Field(SIDE, SIDE), 15), ROUNDS, 1)
        a, b = real.field.error(guess.plots), D.together(real, ROUNDS, 1).error
        rows.append(
            {"true_range_m": true, "error_with_guess": a, "error_if_known": b, "loss": a / b - 1}
        )
    fs.table("wrong_range", rows, 3)


def picture(rows):
    p = D.Problem(battery=10, wind=D.Wind(3, 30))
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.7), width_ratios=[1, 1, 1, 1.25])
    for a, name in zip(ax, ("lawnmower", "choose, then fly", "together")):
        q = WAYS[name](p)
        sd = np.sqrt(np.diag(p.field.after(q.plots))).reshape(20, 20)
        a.imshow(sd, origin="lower", extent=(0, 200, 0, 200), cmap="Oranges", vmin=0.2, vmax=1.3)
        path = np.vstack([p.points[0], p.points[1:][q.plots], p.points[0]])
        a.plot(*path.T, color=fs.BLUE, lw=1.5)
        a.plot(*path[1:-1].T, "o", color=fs.BLUE, ms=4)
        a.plot(0, 0, "s", color="#191919", ms=7, clip_on=False, zorder=5)
        a.set(
            title=f"{name}\n{len(q.plots)} plots, error {q.error:.2f}",
            xticks=[0, 100, 200],
            yticks=[0, 100, 200],
        )
        a.title.set_fontsize(10)
        a.grid(False)
    ax[0].set_ylabel("metres")
    for name, color in zip(WAYS, (fs.BLUE, fs.ORANGE, fs.GREEN, fs.GREY)):
        r = [(x["battery_wh"], x["error"]) for x in rows if x["way"] == name and x["wind"] == 0]
        ax[3].plot(*np.array(r).T, "o-", color=color, label=name, ms=4)
    ax[3].set(xlabel="battery, Wh", ylabel="prediction error, sd", title="No wind")
    ax[3].title.set_fontsize(10)
    ax[3].legend(fontsize=8)
    fs.save(fig, "flights")


if __name__ == "__main__":
    table = batteries()
    saving(table)
    hovering()
    swarm()
    optimum()
    wrong_range()
    if not QUICK:
        picture(table)
