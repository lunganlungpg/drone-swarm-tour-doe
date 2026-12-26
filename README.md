![drone-swarm-tour-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/drone-swarm-tour-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/drone-swarm-tour-doe/actions/workflows/tests.yml)

A drone with one battery can visit only some of the plots of a field. Which ones, and in which order? Spatial design chooses informative plots and forgets the flight. Route planning finds short flights and does not know what is worth measuring. This package decides both together, for one or several drones, with wind, and compares the result with the usual ways and with true optima.

**[Plan a flight in the browser](https://lunganlungpg.github.io/drone-swarm-tour-doe/)** · [Maths](docs/methods.md)

![Three flights with the same battery, and the error for different batteries](assets/flights.svg)

Orange: what is still uncertain after the flight. All three flights use the same battery (10 Wh, wind 3 m/s).

## Quick start

```bash
git clone https://github.com/lunganlungpg/drone-swarm-tour-doe
cd drone-swarm-tour-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/, about 2 minutes
```

```python
import dronetour as D

field = D.Field(rows=20, cols=20, spacing=10, range_=40, noise=0.15)
problem = D.Problem(field, battery=10, drones=2, wind=D.Wind(3, towards=30), start=(0, 0))

plan = D.together(problem, rounds=60, rng=1)
print(plan.tours)  # plot numbers in flying order, one list per drone
print(plan.energy, plan.error, plan.information)
print([round(problem.minutes(t), 1) for t in plan.tours], "minutes in the air")

old = D.choose_then_fly(problem)
print(f"choosing first: {old.error / plan.error - 1:+.1%} error")

# files for QGroundControl or Mission Planner: where is the corner of the field, where do rows run?
for k, text in enumerate(D.missions(problem, plan, lat=28.6370, lon=77.1580, bearing=90, altitude=15)):
    open(f"drone_{k + 1}.waypoints", "w").write(text)
```

## What came out

20 × 20 plots of 10 m, 6 seconds of hovering per plot, no wind. The error is the root mean variance of the predicted trait, in standard deviations ([all numbers](results/battery.csv)).

| Battery, Wh | Together | Choose, then fly | Lawnmower | Random plots |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 0.79 | 0.85 | 0.84 | 0.88 |
| 10 | 0.60 | 0.65 | 0.65 | 0.70 |
| 20 | 0.44 | 0.45 | 0.45 | 0.52 |
| 40 | 0.33 | 0.33 | 0.35 | 0.37 |

- **The gain is real but modest, and it is largest for small batteries.** With 7.5 to 10 Wh the same precision needs 9 to 20 % less energy than with the usual two steps. From 20 Wh on it is 1 to 4 %. Against the lawnmower it saves 5 to 20 %.
- **It matters more when a measurement is quick.** If a plot takes half a second instead of six, choosing first gives 14 % more error, because it does not see that plots on the way are almost free.
- **Informative plots are a good start anyway.** They spread evenly over the field, which already makes a decent tour. Random plots are much worse.
- **Two drones with half the battery each are not better than one**, because both must fly out and back. They are almost as precise (error 0.46 against 0.45) and finish in half the time.
- **Wind cancels on closed tours.** Head and tail wind add up to zero, so both directions take the same time, and wind always costs energy. This also makes the search simpler ([proof](docs/methods.md#2-the-energy)).
- **A wrong guess of the smoothness hardly matters.** Planning for a range of 40 m when 15 to 80 m is true costs less than 1 % in error.
- **Distance to the optimum:** in 40 small problems that can be solved exactly, the planner was 1.3 % above the optimum on average and 5.8 % at worst. Choosing first: 6.9 % and 24 %.

```mermaid
flowchart LR
  F[Field: how smooth, how noisy] --> G[Gain of each plot]
  W[Drone, battery, wind] --> E[Energy of each detour]
  G & E --> I[Insert the best plot per Wh]
  I --> S[Shorten the tour] --> I
  S --> R[Tear out a part, refill] --> I
  S --> P[Plan: tours, energy, error]
```

## Limits

- A simple energy model: constant airspeed, constant power, no climbing, no reserve. Leave a safety margin and follow the rules for drones where you fly.
- Drones do not avoid each other. Fly their tours at different heights or times.
- The field is a stationary Gaussian process. Known differences between zones are not used.
- Tested on synthetic fields only, not with a real drone.

## References

- Chao, I.-M., Golden, B. L. and Wasil, E. A. (1996). A fast and effective heuristic for the orienteering problem. *European Journal of Operational Research* 88, 475–489.
- Held, M. and Karp, R. M. (1962). A dynamic programming approach to sequencing problems. *Journal of the SIAM* 10, 196–210.
- Krause, A., Singh, A. and Guestrin, C. (2008). Near-optimal sensor placements in Gaussian processes. *Journal of Machine Learning Research* 9, 235–284.
- Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
