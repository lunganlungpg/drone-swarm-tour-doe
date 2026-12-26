# Methods

## 1. The field

The trait $f$ in the $n$ plots of a grid is a Gaussian process with Matérn 3/2 covariance

$$K_{ij} = \sigma^2 (1 + r_{ij}) e^{-r_{ij}}, \qquad r_{ij} = \sqrt 3\thinspace  d_{ij}/\rho ,$$

so the correlation at the range $\rho$ is 0.48. A visit to plot $i$ gives $y_i = f_i + \varepsilon_i$ with $\varepsilon_i \sim N(0, \nu)$. After measuring the set $A$ the covariance is

$$\Sigma_A = K - K_{\cdot A}(K_{AA} + \nu I)^{-1} K_{A \cdot} ,$$

which does not depend on the readings. That is why the flight can be planned in advance. One more plot $j$ changes it by a rank-one step, $\Sigma \leftarrow \Sigma - \Sigma_{\cdot j}\Sigma_{j \cdot}/(\Sigma_{jj} + \nu)$.

**Two measures of precision.**

- Prediction error $e(A) = \sqrt{\mathrm{tr}\thinspace \Sigma_A / n}$, the root of the mean prediction variance over all plots (A-optimality for the field). This is what the planner minimises. Plot $j$ lowers the trace by $\sum_i \Sigma_{ij}^2 / (\Sigma_{jj} + \nu)$.
- Information gain $I(A) = \tfrac12 \log\det(I + K_{AA}/\nu)$, in nats. It is submodular: a plot adds less, the more is known. The prediction error does not have this property in general, so the known guarantees for greedy algorithms do not apply to it. We compare with true optima instead (section 4).

## 2. The energy

A drone flies with constant airspeed $v$ and power $P_f$, and hovers $h$ seconds with power $P_h$ over each measured plot. The wind has speed $w < v$. For a leg of length $d$ let $w_\parallel$ be the wind along the leg and $w_\perp$ across it. The speed over ground is $w_\parallel + \sqrt{v^2 - w_\perp^2}$, so the leg takes

$$t = \frac{d}{w_\parallel + \sqrt{v^2 - w_\perp^2}} = \frac{d\sqrt{v^2 - w_\perp^2}}{v^2 - w^2} - \frac{d\thinspace  w_\parallel}{v^2 - w^2} .$$

**On a closed tour the second part vanishes**, because $\sum d\thinspace  w_\parallel = w \cdot \sum (\text{legs}) = 0$. The remaining cost is symmetric:

$$c_{ij} = P_f\thinspace  \frac{d\sqrt{v^2 - w_\perp^2}}{v^2 - w^2} .$$

Consequences: both directions of a tour cost the same; wind never helps; and the usual methods for symmetric tours, such as reversing a part, stay valid with wind. The energy of drone $k$ is $\sum c + |A_k| h P_h \le$ its battery.

## 3. The planners

**Together.** This is an orienteering problem: choose stops *and* tour under a budget.

1. *Greedy.* Among all plots, all drones and all places in their tours, insert the plot with the largest decrease of the trace per $(\text{extra energy})^a$. Shorten the tour every few steps by 2-opt and by moving pieces of one to three stops. Stop when nothing fits. Run with $a = 0.7, 1, 1.4$ and keep the best.
2. *Tear out and refill.* Remove a piece of a tour or all stops in a part of the field, fill up again with a random $a$, keep the result if the error is smaller.

**Choose, then fly.** Add plots by the decrease of the trace alone, and compute a short tour for each length of the list. Take the longest list that fits.

**Lawnmower.** Parallel lines with all spacings of lines and stops, in both orientations. Take the best that fits.

With several drones, the first planner decides who visits which plot. The second divides the plots by their angle seen from the start, the third by blocks of lines.

## 4. How good is the heuristic?

For up to 16 plots the optimum can be computed. Held and Karp's dynamic programme gives the shortest tour through every subset, and the best subset within the battery is found by enumeration. The tests also compare 2-opt with these exact tours, the programme with all permutations, the prediction error with simulated fields, and the closed-tour identity with the single legs.
