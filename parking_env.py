from dataclasses import dataclass
import numpy as np


@dataclass
class Obstacle:
    name: str
    x: float
    y: float
    heading: float
    length: float
    width: float
    kind: str = "car"


@dataclass
class ParkingSpot:
    x: float
    y: float
    heading: float
    length: float
    width: float


@dataclass
class ParkingEnv:
    road_x_min: float
    road_x_max: float
    road_y_min: float
    road_y_max: float
    bay_y_top: float
    lane_divider_y: float
    start_x: float
    start_y: float
    start_heading: float
    spot: ParkingSpot
    obstacles: list


def rect_corners(x, y, heading, length, width):
    """Returneaza cele 4 colturi ale unui dreptunghi rotit (in metri)"""

    c = np.cos(heading)
    s = np.sin(heading)
    fwd_x = c * length * 0.5
    fwd_y = s * length * 0.5
    left_x = -s * width * 0.5
    left_y = c * width * 0.5

    return np.array(
        [
            [x + fwd_x + left_x, y + fwd_y + left_y],
            [x + fwd_x - left_x, y + fwd_y - left_y],
            [x - fwd_x - left_x, y - fwd_y - left_y],
            [x - fwd_x + left_x, y - fwd_y + left_y],
        ],
        dtype=float,
    )


def obstacle_corners(obs):
    """Colturile unui obstacol in coordonatele scenei"""

    return rect_corners(obs.x, obs.y, obs.heading, obs.length, obs.width)


def spot_corners(spot):
    """Colturile locului de parcare tinta"""

    return rect_corners(spot.x, spot.y, spot.heading, spot.length, spot.width)


def build_parallel_parking_env(spot_length=6.8, spot_width=2.4, road_y_max=8.8):
    """Construieste scena clasica de parcare laterala intre doua masini"""

    if spot_length <= 4.6:
        raise ValueError("spot_length trebuie sa fie > 4.6 m")

    if spot_width <= 2.0:
        raise ValueError("spot_width trebuie sa fie > 2.0 m")

    if road_y_max <= spot_width + 3.5:
        raise ValueError("road_y_max trebuie sa lase suficient spatiu de manevra")

    parked_length = 4.4
    parked_width = 1.85
    parked_y = 1.25

    half_spot = spot_length * 0.5
    rear_car_x = -(half_spot + parked_length * 0.5)
    front_car_x = half_spot + parked_length * 0.5

    obstacles = [
        Obstacle(
            name="masina spate",
            x=rear_car_x,
            y=parked_y,
            heading=0.0,
            length=parked_length,
            width=parked_width,
            kind="car",
        ),
        Obstacle(
            name="masina fata",
            x=front_car_x,
            y=parked_y,
            heading=0.0,
            length=parked_length,
            width=parked_width,
            kind="car",
        ),
    ]

    spot = ParkingSpot(
        x=0.0,
        y=parked_y,
        heading=0.0,
        length=spot_length,
        width=spot_width,
    )

    # masina porneste paralela cu masina din fata, cu distanta laterala ~0.9 m
    start_x = front_car_x + 0.3
    start_y = 4.0
    lane_divider_y = spot_width + 0.5 * (road_y_max - spot_width)

    return ParkingEnv(
        road_x_min=-12.0,
        road_x_max=14.0,
        road_y_min=0.0,
        road_y_max=road_y_max,
        bay_y_top=spot_width,
        lane_divider_y=lane_divider_y,
        start_x=start_x,
        start_y=start_y,
        start_heading=0.0,
        spot=spot,
        obstacles=obstacles,
    )


if __name__ == "__main__":
    env = build_parallel_parking_env()
    print(f"drum x: [{env.road_x_min}, {env.road_x_max}] m, y: [{env.road_y_min}, {env.road_y_max}] m")
    print(f"loc parcare: centru=({env.spot.x:.2f}, {env.spot.y:.2f}), {env.spot.length:.2f} x {env.spot.width:.2f} m")
    print(f"start masina: ({env.start_x:.2f}, {env.start_y:.2f}), heading={np.rad2deg(env.start_heading):.1f} deg")
    for obs in env.obstacles:
        print(f"  obstacol '{obs.name}': ({obs.x:.2f}, {obs.y:.2f}), {obs.length:.2f} x {obs.width:.2f} m")