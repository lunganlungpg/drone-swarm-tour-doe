"""From plot numbers to a file that a ground station can load."""

from collections.abc import Sequence

import numpy as np

from .plan import Plan, Problem

A, E2 = 6378137.0, 6.69437999014e-3  # WGS 84: radius at the equator, squared eccentricity
WAYPOINT, HOME, TAKEOFF = 16, 20, 22  # MAV_CMD_NAV_WAYPOINT, _RETURN_TO_LAUNCH, _TAKEOFF
ABSOLUTE, ABOVE_START = 0, 3  # MAV_FRAME_GLOBAL, MAV_FRAME_GLOBAL_RELATIVE_ALT


def to_gps(xy, lat: float, lon: float, bearing: float = 90.0) -> np.ndarray:
    """Latitude and longitude of field positions in m (x along the rows, y across them).

    lat, lon: the corner of the field at (0, 0). bearing: compass direction in which x grows, 90 =
    east; y then grows to the north, and always 90 degrees to the left of x. Flat-earth formula
    with the radii of the ellipsoid: the error is below 1 cm for a field of 1 km.
    """
    if not -89 <= lat <= 89 or not -180 <= lon <= 180:
        raise ValueError("latitude and longitude in degrees, please")
    x, y = np.atleast_2d(np.asarray(xy, float)).T
    b, phi = np.deg2rad(bearing), np.deg2rad(lat)
    east = x * np.sin(b) - y * np.cos(b)
    north = x * np.cos(b) + y * np.sin(b)
    w = 1 - E2 * np.sin(phi) ** 2
    along, across = A * (1 - E2) / w**1.5, A / np.sqrt(w)
    return np.column_stack(
        [lat + np.rad2deg(north / along), lon + np.rad2deg(east / (across * np.cos(phi)))]
    )


def missions(
    p: Problem, plan: Plan, lat: float, lon: float, bearing: float = 90.0,
    altitude: float | Sequence[float] = 15.0,
) -> list[str]:  # fmt: skip
    """One mission per drone as text in the format 'QGC WPL 110'.

    QGroundControl, Mission Planner and MAVProxy load it. The drone takes off, hovers over its
    plots in flying order, and returns. altitude: m above the start point. One number means that
    every further drone flies 5 m higher, because tours may cross; or give one number per drone.
    The speed is set in the ground station. Always look at the mission on the map before a flight.
    """
    if np.isscalar(altitude):
        altitude = [float(altitude) + 5 * k for k in range(len(plan.tours))]
    if len(altitude) != len(plan.tours) or min(altitude) <= 0:
        raise ValueError("one positive altitude for each drone, please")
    gps = to_gps(p.points, lat, lon, bearing)  # row 0 is the start
    out = []
    for tour, high in zip(plan.tours, altitude):
        steps = [(ABSOLUTE, WAYPOINT, 0, *gps[0], 0), (ABOVE_START, TAKEOFF, 0, *gps[0], high)]
        steps += [(ABOVE_START, WAYPOINT, p.drone.hover, *gps[k + 1], high) for k in tour]
        steps.append((ABOVE_START, HOME, 0, 0, 0, 0))
        lines = ["QGC WPL 110"]
        for i, (frame, command, hold, y, x, z) in enumerate(steps):
            row = [i, int(i == 0), frame, command, f"{hold:g}", 0, 0, 0]
            lines.append("\t".join(map(str, [*row, f"{y:.8f}", f"{x:.8f}", f"{z:.2f}", 1])))
        out.append("\n".join(lines) + "\n")
    return out
