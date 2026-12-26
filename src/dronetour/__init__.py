"""Plots to measure and the flight between them, planned together."""

from .field import Field, update
from .flight import (
    Drone,
    Wind,
    cheapest_by_subset,
    leg_energy,
    leg_time,
    length,
    shorten,
    tour_time,
)
from .mission import missions, to_gps
from .plan import (
    Plan,
    Problem,
    choose_then_fly,
    exact,
    fill,
    lawnmower,
    random_plots,
    together,
)

__version__ = "0.1.0"
__all__ = [
    "Drone",
    "Field",
    "Plan",
    "Problem",
    "Wind",
    "cheapest_by_subset",
    "choose_then_fly",
    "exact",
    "fill",
    "lawnmower",
    "leg_energy",
    "leg_time",
    "length",
    "missions",
    "random_plots",
    "shorten",
    "to_gps",
    "together",
    "tour_time",
    "update",
]
